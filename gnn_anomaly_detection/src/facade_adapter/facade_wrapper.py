# src/facade_adapter/facade_wrapper.py
"""
Wrapper that safely imports parts of the external facade repo and exposes
lightweight constructors you can call from your pipeline.
"""

import sys
from pathlib import Path

# Ensure external/facade is importable
ROOT = Path(__file__).resolve().parents[3]
FACADE_DIR = ROOT / "src" / "external" / "facade"
if str(FACADE_DIR) not in sys.path:
    sys.path.insert(0, str(FACADE_DIR))

# CURSOR: optional - verify presence of files
# print("Facade path:", FACADE_DIR.exists(), str(FACADE_DIR))

# Try to import architecture parts (wrap in try/except for safer failover)
try:
    from model.architectures import token_embeddings   # may raise if module layout differs
    from model.architectures import concatenate_then_snn
    from model.loss import facade_loss
    from model.layers import snn, stateless
    FACADE_AVAILABLE = True
except Exception as e:
    print("Warning: failed to import facade modules:", e)
    FACADE_AVAILABLE = False

# Provide factory functions
def build_facade_tower(config=None):
    """Return a Keras model/tower from facade components if available."""
    if not FACADE_AVAILABLE:
        raise RuntimeError("Facade modules not available. Clone the repo under src/external/facade")
    # CURSOR: adapt to the exact import signature in the cloned facade
    # Example placeholder — the real call depends on facade internals
    try:
        # some repos provide a builder function; otherwise build using token_embeddings classes
        tower = concatenate_then_snn.ConcatenateThenSNNTower(config)
    except Exception:
        # fallback simple encoder if builder signature differs
        from tensorflow import keras
        inp = keras.Input(shape=(config.input_dim,), name="context_input")
        x = keras.layers.Dense(256, activation="relu")(inp)
        x = keras.layers.Dense(config.embedding_dim)(x)
        import tensorflow as tf
        x = tf.math.l2_normalize(x, axis=1)
        tower = keras.Model(inp, x, name="fallback_tower")
    return tower
