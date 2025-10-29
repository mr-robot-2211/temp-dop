# src/data_loader.py
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

PROCESSED_DIR = "data/processed"

class TimeSeriesDataset(Dataset):
    def __init__(self, X_tensor, window=10, horizon=1):
        # X_tensor: np array shape (T, N, F)
        self.X = X_tensor
        self.window = window
        self.horizon = horizon
        T, N, F = X_tensor.shape
        self.samples = []
        # create sliding windows (non-overlapping or overlapping as needed)
        for i in range(0, T - window - horizon + 1):
            x = X_tensor[i:i+window]           # shape (window, N, F)
            y = X_tensor[i+window:i+window+horizon].mean(axis=0)  # predict horizon-mean -> shape (N,F)
            self.samples.append((x.astype(np.float32), y.astype(np.float32)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        # convert to torch: (time, nodes, features)
        return torch.from_numpy(x), torch.from_numpy(y)

def build_or_load_tensor(csv_path="data/ExtractedData/user_features.csv",
                         top_k_users=1000,
                         time_agg='D',   # 'H' for hourly, 'D' for daily
                         force_rebuild=False):
    """
    Reads the preprocessed CSV with columns: user_id, timestamp, <feature_count_cols...>
    Builds a tensor of shape (T, N, F) where N=top_k_users and saves to data/processed/.
    """
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(csv_path))[0]
    save_prefix = f"{PROCESSED_DIR}/{base_name}_tk{top_k_users}_agg{time_agg}"
    xfile = save_prefix + "_X.npy"
    meta_file = save_prefix + "_meta.npz"

    if (not force_rebuild) and os.path.exists(xfile) and os.path.exists(meta_file):
        print(f"Loading processed tensor from {xfile}")
        X = np.load(xfile)
        meta = np.load(meta_file, allow_pickle=True)
        users = meta['users']
        timestamps = meta['timestamps']
        return X, users, timestamps

    print(f"Building tensor from {csv_path} (this may take a moment)...")
    df = pd.read_csv(csv_path, parse_dates=['timestamp'])
    # ensure columns
    if 'user_id' not in df.columns:
        raise ValueError("CSV must have 'user_id' column")

    # choose top_k users by total activity
    user_counts = df['user_id'].value_counts()
    top_users = user_counts.head(top_k_users).index.tolist()
    print(f"Selected top_k_users={len(top_users)} (top activity users)")

    # keep only columns that look like counts (everything except user_id and timestamp)
    feature_cols = [c for c in df.columns if c not in ('user_id', 'timestamp')]
    if not feature_cols:
        # if CSV is only rows of events (no count columns), create a single 'event_count' col
        df['event_count'] = 1
        feature_cols = ['event_count']

    # filter to top users
    df = df[df['user_id'].isin(top_users)].copy()

    # resample by chosen time_agg per user
    df.set_index('timestamp', inplace=True)
    # create a timeseries index covering full range
    full_index = pd.date_range(start=df.index.min().floor('D'), end=df.index.max().ceil('D'), freq=time_agg)
    # for each user, compute aggregated timeseries
    per_user_ts = []
    for user in top_users:
        tmp = df[df['user_id'] == user][feature_cols].resample(time_agg).sum()
        # reindex to full_index and fill zeros
        tmp = tmp.reindex(full_index, fill_value=0)
        per_user_ts.append(tmp.values)  # shape (T, F)

    # stack to shape (N, T, F) then transpose to (T, N, F)
    per_user_ts = np.stack(per_user_ts, axis=1)  # (T, N, F) if tmp was (T,F) and stack axis=1
    # Confirm shape
    T, N, F = per_user_ts.shape
    print(f"Built tensor shape (T={T}, N={N}, F={F})")

    # Save
    np.save(xfile, per_user_ts)
    np.savez(meta_file, users=np.array(top_users), timestamps=full_index.astype('datetime64[ns]'))
    print(f"Saved processed tensor to {xfile}")
    return per_user_ts, top_users, full_index

def get_dataloaders(csv_path="data/ExtractedData/user_features.csv",
                    top_k_users=1000,
                    time_agg='D',
                    batch_size=8,
                    window=10,
                    horizon=1):
    X, users, timestamps = build_or_load_tensor(csv_path, top_k_users, time_agg)
    # Create dataset and split
    dataset = TimeSeriesDataset(X, window=window, horizon=horizon)
    n = len(dataset)
    if n < 3:
        raise RuntimeError("Not enough windows to create train/val/test splits. Decrease window or increase data.")
    train_size = int(0.7 * n)
    val_size = int(0.15 * n)
    test_size = n - train_size - val_size
    train_set, val_set, test_set = torch.utils.data.random_split(dataset, [train_size, val_size, test_size])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader, users, timestamps
