# src/facade_adapter/contrastive_train.py
"""
Train contrastive encoder using either:
- the original facade tower (if facade is present), or
- the fallback Keras encoder.
Saves encoder to experiments/encoder/context_encoder.h5
"""

import os
import numpy as np
from pathlib import Path
import tensorflow as tf
from tensorflow import keras

from .config_simple import SimpleConfig
from .facade_wrapper import build_facade_tower, FACADE_AVAILABLE

ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = ROOT / "experiments" / "encoder"
EXP_DIR.mkdir(parents=True, exist_ok=True)

def nt_xent_loss(z_i, z_j, temperature=0.1):
    # Reuse earlier InfoNCE implementation (stable)
    N = tf.shape(z_i)[0]
    z = tf.concat([z_i, z_j], axis=0)
    z = tf.math.l2_normalize(z, axis=1)
    logits = tf.matmul(z, z, transpose_b=True) / temperature
    labels = tf.concat([tf.range(N, 2*N), tf.range(0, N)], axis=0)
    # mask out diagonal
    mask = 1 - tf.eye(2*N)
    exp_logits = tf.exp(logits) * mask
    log_prob = logits - tf.math.log(tf.reduce_sum(exp_logits, axis=1, keepdims=True) + 1e-9)
    pos = tf.concat([tf.linalg.diag_part(log_prob, k=N), tf.linalg.diag_part(log_prob, k=-N)], axis=0)
    return -tf.reduce_mean(pos)

def load_context_views(path):
    """
    CURSOR: implement this loader to return X1, X2 numpy arrays (N x D).
    Acceptable formats:
      - .npz with 'X1','X2'
      - CSV with two augmentations saved separately
      - Or call preprocess.py to produce them.
    """
    if path.endswith(".npz"):
        data = np.load(path)
        return data['X1'].astype(np.float32), data['X2'].astype(np.float32)
    raise NotImplementedError("CURSOR: implement load_context_views for your format")

def build_fallback_encoder(input_dim, embedding_dim=128):
    inp = keras.Input(shape=(input_dim,), name='context_input')
    x = keras.layers.Dense(512, activation='relu')(inp)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Dense(256, activation='relu')(x)
    x = keras.layers.Dense(embedding_dim)(x)
    x = tf.math.l2_normalize(x, axis=1)
    return keras.Model(inp, x, name='fallback_encoder')

def train(encoder, X1, X2, cfg):
    opt = keras.optimizers.Adam(cfg.learning_rate)
    ds = tf.data.Dataset.from_tensor_slices((X1, X2)).shuffle(10000).batch(cfg.batch_size)
    for epoch in range(1, 1 + 10):  # CURSOR: tune epochs
        total_loss = 0.0; steps = 0
        for a, b in ds:
            with tf.GradientTape() as tape:
                za = encoder(a, training=True)
                zb = encoder(b, training=True)
                loss = nt_xent_loss(za, zb, temperature=cfg.temperature)
            grads = tape.gradient(loss, encoder.trainable_variables)
            opt.apply_gradients(zip(grads, encoder.trainable_variables))
            total_loss += float(loss); steps += 1
        print(f"Epoch {epoch} loss={total_loss/steps:.4f}")
    # save
    save_path = EXP_DIR / "context_encoder.h5"
    encoder.save(save_path)
    print("Saved encoder to", save_path)
    return str(save_path)

if __name__ == "__main__":
    # Load context vectors produced by enhanced preprocess.py (B2)
    CONTEXT_VECS = ROOT / "data" / "processed" / "context_vectors.npz"
    try:
        X1, X2 = load_context_views(str(CONTEXT_VECS))
        print(f"✅ Loaded context vectors: X1={X1.shape}, X2={X2.shape}")
    except Exception as e:
        print(f"⚠️ Could not load context vectors: {e}")
        print("Falling back to synthetic data...")
        N = 5000; D = 64
        X1 = np.random.randn(N, D).astype(np.float32)
        X2 = X1 + 0.01*np.random.randn(N, D).astype(np.float32)

    cfg = SimpleConfig()
    # CURSOR: choose whether to use facade tower or fallback
    if FACADE_AVAILABLE:
        try:
            encoder = build_facade_tower(cfg)
        except Exception as e:
            print("Failed to build facade tower, using fallback. Error:", e)
            encoder = build_fallback_encoder(X1.shape[1], cfg.embedding_dim)
    else:
        encoder = build_fallback_encoder(X1.shape[1], cfg.embedding_dim)

    train(encoder, X1, X2, cfg)
