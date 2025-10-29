"""
Enhanced preprocessing for CERT dataset with real feature engineering:
- B1: Time-series features (counts, statistics, temporal patterns)
- B2: Context vectors (action counts in windows, resource embeddings, categorical features)
"""

import os
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
import warnings
warnings.filterwarnings('ignore')

RAW_DIR = "data/cert1"  # <-- adjust if running from src/
OUTPUT_DIR = "data/ExtractedData"
PROCESSED_DIR = "data/processed"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)


def load_csvs_from_dir(base_dir):
    dfs = []
    for root, _, files in os.walk(base_dir):
        for f in files:
            if f.endswith(".csv"):
                path = os.path.join(root, f)
                try:
                    df = pd.read_csv(path)
                    if len(df) > 0:
                        dfs.append((path, df))
                except Exception as e:
                    print(f"⚠️ Skipping {path}: {e}")
    return dfs


def find_user_column(df):
    for col in df.columns:
        if "user" in col.lower() or "id" in col.lower():
            return col
    return None


def find_time_column(df):
    for col in df.columns:
        if "time" in col.lower() or "date" in col.lower():
            return col
    return None


def aggregate_events(df, user_col, time_col, name):
    df = df.dropna(subset=[user_col, time_col])
    df["timestamp"] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    df["timestamp"] = df["timestamp"].dt.floor("1H")  # hourly aggregation
    grouped = df.groupby([user_col, "timestamp"]).size().reset_index(name=f"{name}_count")
    grouped.rename(columns={user_col: "user_id"}, inplace=True)
    return grouped

def extract_time_series_features(df, user_col, time_col, name):
    """B1: Extract comprehensive time-series features"""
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
    
    # Rolling statistics (last 24h, 7d windows)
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

def extract_context_features(df, user_col, time_col, name):
    """B2: Extract context vectors for contrastive learning"""
    df = df.dropna(subset=[user_col, time_col])
    df["timestamp"] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    df["timestamp"] = df["timestamp"].dt.floor("1H")
    
    # Action counts in last k windows (k=1,3,7,14)
    grouped = df.groupby([user_col, "timestamp"]).size().reset_index(name=f"{name}_count")
    grouped = grouped.sort_values([user_col, 'timestamp'])
    
    for k in [1, 3, 7, 14]:
        grouped[f'{name}_last_{k}w'] = grouped.groupby(user_col)[f'{name}_count'].rolling(k*24, min_periods=1).sum().values
    
    # Resource embeddings (if resource columns exist)
    resource_cols = [col for col in df.columns if any(keyword in col.lower() for keyword in ['resource', 'target', 'object', 'file', 'computer'])]
    if resource_cols:
        for res_col in resource_cols[:3]:  # Limit to first 3 resource columns
            if df[res_col].dtype == 'object':
                # Create resource frequency features
                res_counts = df.groupby([user_col, res_col]).size().reset_index(name=f'{name}_{res_col}_freq')
                res_pivot = res_counts.pivot_table(index=user_col, columns=res_col, values=f'{name}_{res_col}_freq', fill_value=0)
                # Take top 10 most frequent resources
                top_resources = res_pivot.sum().nlargest(10).index
                res_pivot = res_pivot[top_resources]
                res_pivot.columns = [f'{name}_{res_col}_{col}' for col in res_pivot.columns]
                res_pivot = res_pivot.reset_index()
                grouped = grouped.merge(res_pivot, on=user_col, how='left')
    
    # Categorical one-hot encoding for action types
    if 'activity' in df.columns or 'action' in df.columns:
        cat_col = 'activity' if 'activity' in df.columns else 'action'
        cat_counts = df.groupby([user_col, cat_col]).size().reset_index(name=f'{name}_{cat_col}_count')
        cat_pivot = cat_counts.pivot_table(index=user_col, columns=cat_col, values=f'{name}_{cat_col}_count', fill_value=0)
        # Take top 20 most frequent categories
        top_cats = cat_pivot.sum().nlargest(20).index
        cat_pivot = cat_pivot[top_cats]
        cat_pivot.columns = [f'{name}_{cat_col}_{col}' for col in cat_pivot.columns]
        cat_pivot = cat_pivot.reset_index()
        grouped = grouped.merge(cat_pivot, on=user_col, how='left')
    
    grouped.rename(columns={user_col: "user_id"}, inplace=True)
    return grouped

def create_context_vectors_for_contrastive(df, window_size=24):
    """Create context vectors for contrastive learning with temporal augmentations"""
    # Sort by user and timestamp
    df = df.sort_values(['user_id', 'timestamp'])
    
    # Create sliding windows
    context_vectors = []
    for user in df['user_id'].unique():
        user_data = df[df['user_id'] == user].copy()
        if len(user_data) < window_size:
            continue
            
        # Create overlapping windows
        for i in range(0, len(user_data) - window_size + 1, window_size // 2):
            window_data = user_data.iloc[i:i+window_size]
            
            # Extract features for this window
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
            features.extend([
                window_data['hour'].mean(),
                window_data['day_of_week'].mode().iloc[0] if len(window_data['day_of_week'].mode()) > 0 else 0,
                window_data['day_of_month'].mode().iloc[0] if len(window_data['day_of_month'].mode()) > 0 else 0
            ])
            
            # Rolling features
            rolling_cols = [col for col in window_data.columns if 'rolling' in col or 'avg' in col]
            for col in rolling_cols:
                features.append(window_data[col].iloc[-1] if not pd.isna(window_data[col].iloc[-1]) else 0)
            
            context_vectors.append(features)
    
    return np.array(context_vectors)

def create_temporal_augmentations(context_vectors, noise_std=0.1):
    """Create temporal augmentations for contrastive learning"""
    X1 = context_vectors.copy()
    X2 = context_vectors.copy()
    
    # Add noise augmentation
    X2 = X2 + np.random.normal(0, noise_std, X2.shape)
    
    # Time shift augmentation (circular shift)
    shift_amount = np.random.randint(1, min(6, X2.shape[1]//4), size=X2.shape[0])
    for i in range(X2.shape[0]):
        X2[i] = np.roll(X2[i], shift_amount[i])
    
    return X1, X2


print("Loading CERT CSVs ...")
raw_data = load_csvs_from_dir(RAW_DIR)

if not raw_data:
    raise FileNotFoundError(f"No CSVs found under {RAW_DIR}")

print(f"Found {len(raw_data)} CSV files")

# Process each CSV type with enhanced features
print("Extracting time-series features (B1)...")
ts_data = []
context_data = []

for path, df in tqdm(raw_data, desc="Processing CSVs"):
    fname = os.path.basename(path).split(".")[0].lower()
    user_col = find_user_column(df)
    time_col = find_time_column(df)

    if user_col and time_col:
        try:
            # Extract time-series features
            ts_features = extract_time_series_features(df, user_col, time_col, fname)
            ts_data.append(ts_features)
            
            # Extract context features
            context_features = extract_context_features(df, user_col, time_col, fname)
            context_data.append(context_features)
            
        except Exception as e:
            print(f"WARN Skipping {path}: {e}")
    else:
        print(f"WARN Could not find user/time columns in {path}")

if not ts_data:
    raise ValueError("No valid dataframes could be processed. Check your CSV structure!")

print(f"Processed {len(ts_data)} event types")

# Merge time-series features
print("Merging time-series features...")
merged_ts = ts_data[0]
for df in ts_data[1:]:
    merged_ts = pd.merge(merged_ts, df, on=["user_id", "timestamp"], how="outer")

merged_ts = merged_ts.fillna(0)
merged_ts = merged_ts.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

# Save time-series features
output_path = os.path.join(OUTPUT_DIR, "user_features.csv")
merged_ts.to_csv(output_path, index=False)
print(f"Saved time-series features to: {output_path}")
print(f"Shape: {merged_ts.shape}")
print(f"Columns: {list(merged_ts.columns)}")

# Create context vectors for contrastive learning
print("Creating context vectors for contrastive learning (B2)...")
context_vectors = create_context_vectors_for_contrastive(merged_ts, window_size=24)

if len(context_vectors) > 0:
    # Create temporal augmentations
    X1, X2 = create_temporal_augmentations(context_vectors, noise_std=0.1)
    
    # Save context vectors
    context_path = os.path.join(PROCESSED_DIR, "context_vectors.npz")
    np.savez(context_path, X1=X1, X2=X2, X=context_vectors)
    print(f"Saved context vectors to: {context_path}")
    print(f"Context vectors shape: {context_vectors.shape}")
    print(f"Augmented pairs shape: X1={X1.shape}, X2={X2.shape}")
else:
    print("WARN No context vectors created - insufficient data")

print("Feature engineering complete!")
print("Files created:")
print(f"  - Time-series features: {output_path}")
print(f"  - Context vectors: {context_path if len(context_vectors) > 0 else 'None'}")
