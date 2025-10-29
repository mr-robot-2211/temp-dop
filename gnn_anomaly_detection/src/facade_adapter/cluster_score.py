# src/facade_adapter/cluster_score.py
import numpy as np
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
import joblib
import tensorflow as tf
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = ROOT / "experiments" / "clustering"
EXP_DIR.mkdir(parents=True, exist_ok=True)

def load_encoder(path):
    return keras.models.load_model(path, compile=False)

def compute_embeddings(encoder, X, batch_size=1024):
    return encoder.predict(X, batch_size=batch_size)

def fit_kmeans(emb, n_clusters=100):
    k = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    k.fit(emb)
    joblib.dump(k, EXP_DIR / "kmeans.joblib")
    return k

def compute_scores(emb, kmeans):
    dists = pairwise_distances(emb, kmeans.cluster_centers_)
    min_dist = dists.min(axis=1)
    scores = (min_dist - min_dist.min()) / (min_dist.max() - min_dist.min() + 1e-9)
    return scores

if __name__ == "__main__":
    # Path to encoder saved earlier
    encoder_path = ROOT / "experiments" / "encoder" / "context_encoder.h5"
    # Path to context vectors from preprocessing
    data_path = ROOT / "data" / "processed" / "context_vectors.npz"

    if not encoder_path.exists():
        raise FileNotFoundError("Train encoder first: run contrastive_train.py")

    if not data_path.exists():
        raise FileNotFoundError(f"Context vectors not found at {data_path}. Run preprocess.py first.")

    enc = load_encoder(str(encoder_path))
    data = np.load(str(data_path))
    X_for_scoring = data['X']    # Single-view X for scoring

    print(f"✅ Loaded context vectors for scoring: {X_for_scoring.shape}")
    
    emb = compute_embeddings(enc, X_for_scoring)
    print(f"✅ Computed embeddings: {emb.shape}")
    
    kmeans = fit_kmeans(emb, n_clusters=100)
    scores = compute_scores(emb, kmeans)

    np.save(EXP_DIR / "context_scores.npy", scores)
    print(f"✅ Saved context scores: {EXP_DIR / 'context_scores.npy'}")
    print(f"📊 Score statistics: min={scores.min():.4f}, max={scores.max():.4f}, mean={scores.mean():.4f}")
