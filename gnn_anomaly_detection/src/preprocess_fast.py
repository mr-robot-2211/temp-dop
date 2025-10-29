"""
Fast preprocessing for CERT dataset - streamlined version for quick results.
Focuses on essential features only to speed up processing.
"""

import os
import pandas as pd
import numpy as np
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

RAW_DIR = "data/cert1"
OUTPUT_DIR = "data/ExtractedData"
PROCESSED_DIR = "data/processed"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

def load_csvs_fast(base_dir):
    """Load only the main CSV files quickly"""
    main_files = ['device.csv', 'http.csv', 'logon.csv']
    dfs = []
    
    for filename in main_files:
        path = os.path.join(base_dir, filename)
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                if len(df) > 0:
                    dfs.append((filename, df))
                    print(f"Loaded {filename}: {len(df)} rows")
            except Exception as e:
                print(f"Warning: Could not load {filename}: {e}")
    
    return dfs

def extract_basic_features(df, user_col, time_col, name):
    """Extract only basic time-series features for speed"""
    df = df.dropna(subset=[user_col, time_col])
    df["timestamp"] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    df["timestamp"] = df["timestamp"].dt.floor("1H")  # hourly aggregation
    
    # Basic aggregation only
    grouped = df.groupby([user_col, "timestamp"]).size().reset_index(name=f"{name}_count")
    grouped.rename(columns={user_col: "user_id"}, inplace=True)
    return grouped

def create_simple_context_vectors(df, window_size=12):
    """Create simple context vectors for contrastive learning"""
    # Sort by user and timestamp
    df = df.sort_values(['user_id', 'timestamp'])
    
    # Create simple sliding windows
    context_vectors = []
    for user in df['user_id'].unique()[:100]:  # Limit to first 100 users for speed
        user_data = df[df['user_id'] == user].copy()
        if len(user_data) < window_size:
            continue
            
        # Create simple windows
        for i in range(0, len(user_data) - window_size + 1, window_size):
            window_data = user_data.iloc[i:i+window_size]
            
            # Extract basic features
            features = []
            count_cols = [col for col in window_data.columns if col.endswith('_count')]
            for col in count_cols:
                features.extend([
                    window_data[col].sum(),
                    window_data[col].mean(),
                    window_data[col].std() if window_data[col].std() > 0 else 0
                ])
            
            context_vectors.append(features)
    
    return np.array(context_vectors)

def create_simple_augmentations(context_vectors, noise_std=0.1):
    """Create simple augmentations"""
    X1 = context_vectors.copy()
    X2 = context_vectors.copy()
    
    # Add noise augmentation
    X2 = X2 + np.random.normal(0, noise_std, X2.shape)
    
    return X1, X2

print("Fast preprocessing starting...")
print("Loading main CSV files...")

# Load only main files
raw_data = load_csvs_fast(RAW_DIR)

if not raw_data:
    raise FileNotFoundError(f"No main CSV files found under {RAW_DIR}")

print(f"Found {len(raw_data)} main CSV files")

# Process each CSV with basic features only
print("Extracting basic time-series features...")
ts_data = []

for filename, df in tqdm(raw_data, desc="Processing main CSVs"):
    fname = filename.split(".")[0].lower()
    user_col = None
    time_col = None
    
    # Find user and time columns
    for col in df.columns:
        if "user" in col.lower() or "id" in col.lower():
            user_col = col
        if "time" in col.lower() or "date" in col.lower():
            time_col = col
    
    if user_col and time_col:
        try:
            # Extract only basic features
            ts_features = extract_basic_features(df, user_col, time_col, fname)
            ts_data.append(ts_features)
            print(f"Processed {filename}: {ts_features.shape}")
        except Exception as e:
            print(f"Warning: Skipping {filename}: {e}")
    else:
        print(f"Warning: Could not find user/time columns in {filename}")

if not ts_data:
    raise ValueError("No valid dataframes could be processed!")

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

# Create simple context vectors
print("Creating simple context vectors...")
context_vectors = create_simple_context_vectors(merged_ts, window_size=12)

if len(context_vectors) > 0:
    # Create simple augmentations
    X1, X2 = create_simple_augmentations(context_vectors, noise_std=0.1)
    
    # Save context vectors
    context_path = os.path.join(PROCESSED_DIR, "context_vectors.npz")
    np.savez(context_path, X1=X1, X2=X2, X=context_vectors)
    print(f"Saved context vectors to: {context_path}")
    print(f"Context vectors shape: {context_vectors.shape}")
else:
    print("Warning: No context vectors created")

print("Fast preprocessing complete!")
print("Files created:")
print(f"  - Time-series features: {output_path}")
print(f"  - Context vectors: {context_path if len(context_vectors) > 0 else 'None'}")

