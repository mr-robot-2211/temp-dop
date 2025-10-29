# src/facade_adapter/config_simple.py
"""
Simple configuration for facade adapter components.
"""

class SimpleConfig:
    def __init__(self):
        # Contrastive learning parameters
        self.learning_rate = 1e-3
        self.batch_size = 64
        self.embedding_dim = 128
        self.temperature = 0.1
        
        # Clustering parameters
        self.n_clusters = 100
        
        # Fusion parameters
        self.fusion_alpha = 0.6  # Weight for graph vs context scores
        
        # Model parameters
        self.hidden_dim = 64
        self.num_layers = 2
        self.dropout = 0.1