"""
Data processing module for the GNN Anomaly Detection Pipeline
Handles both time-series features (B1) and context vectors (B2)
"""

import os
import pandas as pd
import numpy as np
from tqdm import tqdm
from typing import Tuple, Dict, Optional, List
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from .config import DataConfig

class DataProcessor:
    """Main data processor for the dual-branch architecture"""
    
    def __init__(self, config: DataConfig):
        self.config = config
        self._setup_directories()
    
    def _setup_directories(self):
        """Create necessary directories"""
        os.makedirs(self.config.processed_data_dir, exist_ok=True)
        os.makedirs(self.config.extracted_data_dir, exist_ok=True)
    
    def process_dataset(self) -> Tuple[pd.DataFrame, Optional[Dict], Dict]:
        """
        Process the complete dataset for dual-branch architecture
        
        Returns:
            ts_features: Time-series features for STGNN branch
            context_vectors: Context vectors for Facade-style branch
            metadata: Processing metadata
        """
        print("Processing CERT dataset for dual-branch architecture...")
        
        # Load and process raw data
        raw_data = self._load_raw_data()
        if not raw_data:
            raise FileNotFoundError(f"No CSV files found in {self.config.raw_data_dir}")
        
        print(f"Found {len(raw_data)} CSV files")
        
        # Extract time-series features (B1 - STGNN branch)
        print("Extracting time-series features (B1)...")
        ts_features = self._extract_time_series_features(raw_data)
        
        # Extract context vectors (B2 - Facade-style branch)
        print("Extracting context vectors (B2)...")
        context_vectors = self._extract_context_vectors(ts_features)
        
        # Save processed data
        self._save_processed_data(ts_features, context_vectors)
        
        # Create metadata
        metadata = self._create_metadata(ts_features, context_vectors, len(raw_data))
        
        return ts_features, context_vectors, metadata
    
    def _load_raw_data(self) -> List[Tuple[str, pd.DataFrame]]:
        """Load raw CSV files from the dataset directory"""
        data_files = []
        
        for root, _, files in os.walk(self.config.raw_data_dir):
            for file in files:
                if file.endswith('.csv'):
                    file_path = os.path.join(root, file)
                    try:
                        df = pd.read_csv(file_path)
                        if len(df) > 0:
                            data_files.append((file_path, df))
                    except Exception as e:
                        print(f"Warning: Could not load {file_path}: {e}")
        
        return data_files
    
    def _extract_time_series_features(self, raw_data: List[Tuple[str, pd.DataFrame]]) -> pd.DataFrame:
        """Extract comprehensive time-series features for STGNN branch"""
        ts_data = []
        
        for file_path, df in tqdm(raw_data, desc="Processing time-series features"):
            filename = os.path.basename(file_path).split('.')[0].lower()
            
            # Find user and time columns
            user_col = self._find_user_column(df)
            time_col = self._find_time_column(df)
            
            if user_col and time_col:
                try:
                    if self.config.use_complex_features:
                        features = self._extract_complex_time_series_features(df, user_col, time_col, filename)
                    else:
                        features = self._extract_basic_time_series_features(df, user_col, time_col, filename)
                    
                    ts_data.append(features)
                except Exception as e:
                    print(f"Warning: Could not process {filename}: {e}")
        
        if not ts_data:
            raise ValueError("No valid time-series features could be extracted")
        
        # Merge all time-series features
        merged_ts = ts_data[0]
        for df in ts_data[1:]:
            merged_ts = pd.merge(merged_ts, df, on=["user_id", "timestamp"], how="outer")
        
        merged_ts = merged_ts.fillna(0)
        merged_ts = merged_ts.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
        
        return merged_ts
    
    def _extract_context_vectors(self, ts_features: pd.DataFrame) -> Optional[Dict]:
        """Extract context vectors for Facade-style branch"""
        if not self.config.use_complex_features:
            return None
        
        # Create context vectors for contrastive learning
        context_vectors = self._create_context_vectors(ts_features)
        
        if len(context_vectors) > 0:
            # Create temporal augmentations
            X1, X2 = self._create_temporal_augmentations(context_vectors)
            return {
                'X': context_vectors,
                'X1': X1,
                'X2': X2
            }
        
        return None
    
    def _extract_complex_time_series_features(self, df: pd.DataFrame, user_col: str, time_col: str, name: str) -> pd.DataFrame:
        """Extract complex time-series features with rolling windows and lag features"""
        df = df.dropna(subset=[user_col, time_col])
        df["timestamp"] = pd.to_datetime(df[time_col], errors="coerce")
        df = df.dropna(subset=["timestamp"])
        df["timestamp"] = df["timestamp"].dt.floor("1H")
        
        # Basic aggregation
        grouped = df.groupby([user_col, "timestamp"]).size().reset_index(name=f"{name}_count")
        
        # Add temporal features
        grouped['hour'] = grouped['timestamp'].dt.hour
        grouped['day_of_week'] = grouped['timestamp'].dt.dayofweek
        grouped['day_of_month'] = grouped['timestamp'].dt.day
        
        # Rolling statistics
        grouped = grouped.sort_values([user_col, 'timestamp'])
        grouped[f'{name}_count_24h_avg'] = grouped.groupby(user_col)[f'{name}_count'].rolling(24, min_periods=1).mean().values
        grouped[f'{name}_count_7d_avg'] = grouped.groupby(user_col)[f'{name}_count'].rolling(168, min_periods=1).mean().values
        grouped[f'{name}_count_24h_std'] = grouped.groupby(user_col)[f'{name}_count'].rolling(24, min_periods=1).std().values
        
        # Lag features
        grouped[f'{name}_count_lag1'] = grouped.groupby(user_col)[f'{name}_count'].shift(1)
        grouped[f'{name}_count_lag24'] = grouped.groupby(user_col)[f'{name}_count'].shift(24)
        
        # Difference features
        grouped[f'{name}_count_diff1'] = grouped.groupby(user_col)[f'{name}_count'].diff(1)
        grouped[f'{name}_count_diff24'] = grouped.groupby(user_col)[f'{name}_count'].diff(24)
        
        grouped.rename(columns={user_col: "user_id"}, inplace=True)
        return grouped
    
    def _extract_basic_time_series_features(self, df: pd.DataFrame, user_col: str, time_col: str, name: str) -> pd.DataFrame:
        """Extract basic time-series features for fast processing"""
        df = df.dropna(subset=[user_col, time_col])
        df["timestamp"] = pd.to_datetime(df[time_col], errors="coerce")
        df = df.dropna(subset=["timestamp"])
        df["timestamp"] = df["timestamp"].dt.floor("1H")
        
        # Basic aggregation only
        grouped = df.groupby([user_col, "timestamp"]).size().reset_index(name=f"{name}_count")
        grouped.rename(columns={user_col: "user_id"}, inplace=True)
        return grouped
    
    def _create_context_vectors(self, ts_features: pd.DataFrame) -> np.ndarray:
        """Create context vectors for contrastive learning"""
        # Sort by user and timestamp
        ts_features = ts_features.sort_values(['user_id', 'timestamp'])
        
        # Limit users for performance
        unique_users = ts_features['user_id'].unique()[:self.config.max_context_users]
        context_vectors = []
        
        for user in unique_users:
            user_data = ts_features[ts_features['user_id'] == user].copy()
            if len(user_data) < self.config.context_window_size:
                continue
            
            # Create sliding windows
            for i in range(0, len(user_data) - self.config.context_window_size + 1, 
                          self.config.context_window_size // 2):
                window_data = user_data.iloc[i:i + self.config.context_window_size]
                
                # Extract features for this window
                features = self._extract_window_features(window_data)
                context_vectors.append(features)
        
        return np.array(context_vectors)
    
    def _extract_window_features(self, window_data: pd.DataFrame) -> List[float]:
        """Extract features from a time window"""
        features = []
        
        # Count features
        count_cols = [col for col in window_data.columns if col.endswith('_count')]
        for col in count_cols:
            features.extend([
                window_data[col].sum(),
                window_data[col].mean(),
                window_data[col].std() if window_data[col].std() > 0 else 0,
                window_data[col].max(),
                window_data[col].min()
            ])
        
        # Temporal features
        if 'hour' in window_data.columns:
            features.extend([
                window_data['hour'].mean(),
                window_data['day_of_week'].mode().iloc[0] if len(window_data['day_of_week'].mode()) > 0 else 0,
                window_data['day_of_month'].mode().iloc[0] if len(window_data['day_of_month'].mode()) > 0 else 0
            ])
        
        return features
    
    def _create_temporal_augmentations(self, context_vectors: np.ndarray, noise_std: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
        """Create temporal augmentations for contrastive learning"""
        X1 = context_vectors.copy()
        X2 = context_vectors.copy()
        
        # Add noise augmentation
        X2 = X2 + np.random.normal(0, noise_std, X2.shape)
        
        # Time shift augmentation
        shift_amount = np.random.randint(1, min(6, X2.shape[1]//4), size=X2.shape[0])
        for i in range(X2.shape[0]):
            X2[i] = np.roll(X2[i], shift_amount[i])
        
        return X1, X2
    
    def _find_user_column(self, df: pd.DataFrame) -> Optional[str]:
        """Find user ID column in dataframe"""
        for col in df.columns:
            if "user" in col.lower() or "id" in col.lower():
                return col
        return None
    
    def _find_time_column(self, df: pd.DataFrame) -> Optional[str]:
        """Find timestamp column in dataframe"""
        for col in df.columns:
            if "time" in col.lower() or "date" in col.lower():
                return col
        return None
    
    def _save_processed_data(self, ts_features: pd.DataFrame, context_vectors: Optional[Dict]):
        """Save processed data to files"""
        # Save time-series features
        ts_path = os.path.join(self.config.extracted_data_dir, "user_features.csv")
        ts_features.to_csv(ts_path, index=False)
        print(f"Saved time-series features: {ts_path}")
        
        # Save context vectors if available
        if context_vectors is not None:
            context_path = os.path.join(self.config.processed_data_dir, "context_vectors.npz")
            np.savez(context_path, **context_vectors)
            print(f"Saved context vectors: {context_path}")
    
    def _create_metadata(self, ts_features: pd.DataFrame, context_vectors: Optional[Dict], num_files: int) -> Dict:
        """Create processing metadata"""
        metadata = {
            'num_csv_files': num_files,
            'time_series_shape': ts_features.shape,
            'context_vectors_created': context_vectors is not None,
            'processing_mode': 'complex' if self.config.use_complex_features else 'basic',
            'top_k_users': self.config.top_k_users,
            'time_agg': self.config.time_agg
        }
        
        if context_vectors is not None:
            metadata['context_vectors_shape'] = context_vectors['X'].shape
        
        return metadata

