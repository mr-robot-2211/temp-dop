"""
Facade-style Branch Implementation
Contrastive learning and clustering for context-based anomaly detection
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

# Try to import TensorFlow, fallback to CPU if needed
try:
    import tensorflow as tf
    from tensorflow import keras
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("Warning: TensorFlow not available. Facade branch will use fallback methods.")

from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances

from .config import ModelConfig

class FacadeBranch:
    """Facade-style branch for context-based anomaly detection"""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.encoder = None
        self.kmeans_model = None
        self.context_embeddings = None
        
    def train(self, context_vectors: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """
        Train the Facade-style branch
        
        Args:
            context_vectors: Dictionary with 'X1', 'X2', 'X' keys
            
        Returns:
            Training results and model information
        """
        if context_vectors is None:
            print("Warning: No context vectors available. Skipping Facade branch.")
            return self._create_fallback_results()
        
        print("Training Facade-style branch...")
        
        # Step 1: Train contrastive encoder
        print("Training contrastive encoder...")
        encoder_path = self._train_contrastive_encoder(context_vectors)
        
        # Step 2: Compute embeddings
        print("Computing context embeddings...")
        embeddings = self._compute_embeddings(context_vectors['X'])
        
        # Step 3: Train clustering model
        print("Training clustering model...")
        kmeans_path = self._train_clustering_model(embeddings)
        
        # Step 4: Compute context-based anomaly scores
        print("Computing context-based anomaly scores...")
        context_scores = self._compute_context_scores(embeddings)
        
        # Create results
        results = {
            'encoder_path': encoder_path,
            'kmeans_path': kmeans_path,
            'embeddings': embeddings,
            'context_scores': context_scores,
            'num_clusters': self.config.n_clusters,
            'embedding_dim': self.config.contrastive_embedding_dim,
            'context_anomaly_rate': float(np.mean(context_scores > np.quantile(context_scores, 0.95)))
        }
        
        return results
    
    def _train_contrastive_encoder(self, context_vectors: Dict[str, np.ndarray]) -> str:
        """Train contrastive encoder using InfoNCE loss"""
        if not TF_AVAILABLE:
            return self._train_fallback_encoder(context_vectors)
        
        X1, X2 = context_vectors['X1'], context_vectors['X2']
        
        # Build encoder
        encoder = self._build_contrastive_encoder(X1.shape[1])
        
        # Train with InfoNCE loss
        training_losses = self._train_with_infonce(encoder, X1, X2)
        
        # Save encoder
        encoder_path = "context_encoder.h5"
        encoder.save(encoder_path)
        self.encoder = encoder
        
        print(f"Contrastive encoder trained and saved to {encoder_path}")
        return encoder_path
    
    def _build_contrastive_encoder(self, input_dim: int):
        """Build contrastive encoder architecture"""
        if not TF_AVAILABLE:
            return None
            
        inp = keras.Input(shape=(input_dim,), name='context_input')
        x = keras.layers.Dense(512, activation='relu')(inp)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Dropout(0.1)(x)
        x = keras.layers.Dense(256, activation='relu')(x)
        x = keras.layers.Dense(self.config.contrastive_embedding_dim)(x)
        x = tf.math.l2_normalize(x, axis=1)
        
        return keras.Model(inp, x, name='contrastive_encoder')
    
    def _train_with_infonce(self, encoder, X1: np.ndarray, X2: np.ndarray) -> list:
        """Train encoder with InfoNCE loss"""
        optimizer = keras.optimizers.Adam(self.config.learning_rate)
        
        # Create dataset
        dataset = tf.data.Dataset.from_tensor_slices((X1, X2))
        dataset = dataset.shuffle(10000).batch(self.config.contrastive_batch_size)
        
        training_losses = []
        
        for epoch in range(self.config.contrastive_epochs):
            total_loss = 0
            steps = 0
            
            for batch_x1, batch_x2 in dataset:
                with tf.GradientTape() as tape:
                    z1 = encoder(batch_x1, training=True)
                    z2 = encoder(batch_x2, training=True)
                    loss = self._infonce_loss(z1, z2)
                
                grads = tape.gradient(loss, encoder.trainable_variables)
                optimizer.apply_gradients(zip(grads, encoder.trainable_variables))
                
                total_loss += float(loss)
                steps += 1
            
            epoch_loss = total_loss / steps if steps > 0 else 0
            training_losses.append(epoch_loss)
            print(f"Contrastive Epoch {epoch+1}/{self.config.contrastive_epochs} - Loss: {epoch_loss:.4f}")
        
        return training_losses
    
    def _infonce_loss(self, z1, z2, temperature: float = 0.1):
        """InfoNCE loss for contrastive learning"""
        N = tf.shape(z1)[0]
        z = tf.concat([z1, z2], axis=0)
        z = tf.math.l2_normalize(z, axis=1)
        
        # Compute similarity matrix
        logits = tf.matmul(z, z, transpose_b=True) / temperature
        
        # Create labels for positive pairs
        labels = tf.concat([tf.range(N, 2*N), tf.range(0, N)], axis=0)
        
        # Mask out diagonal
        mask = 1 - tf.eye(2*N)
        exp_logits = tf.exp(logits) * mask
        
        # Compute InfoNCE loss
        log_prob = logits - tf.math.log(tf.reduce_sum(exp_logits, axis=1, keepdims=True) + 1e-9)
        pos_logits = tf.concat([
            tf.linalg.diag_part(log_prob, k=N),
            tf.linalg.diag_part(log_prob, k=-N)
        ], axis=0)
        
        return -tf.reduce_mean(pos_logits)
    
    def _train_fallback_encoder(self, context_vectors: Dict[str, np.ndarray]) -> str:
        """Fallback encoder training when TensorFlow is not available"""
        print("Using fallback encoder (no TensorFlow)")
        
        # Simple PCA-based encoder
        from sklearn.decomposition import PCA
        
        X = context_vectors['X']
        pca = PCA(n_components=self.config.contrastive_embedding_dim)
        embeddings = pca.fit_transform(X)
        
        # Save as numpy array
        encoder_path = "context_encoder_fallback.npy"
        np.save(encoder_path, embeddings)
        
        return encoder_path
    
    def _compute_embeddings(self, X: np.ndarray) -> np.ndarray:
        """Compute embeddings using trained encoder"""
        if self.encoder is not None:
            # Use trained encoder
            embeddings = self.encoder.predict(X, batch_size=1024)
        else:
            # Use fallback method
            from sklearn.decomposition import PCA
            pca = PCA(n_components=self.config.contrastive_embedding_dim)
            embeddings = pca.fit_transform(X)
        
        self.context_embeddings = embeddings
        return embeddings
    
    def _train_clustering_model(self, embeddings: np.ndarray) -> str:
        """Train K-means clustering model"""
        kmeans = KMeans(
            n_clusters=self.config.n_clusters,
            random_state=self.config.clustering_random_state,
            n_init=10
        )
        kmeans.fit(embeddings)
        
        # Save model
        kmeans_path = "kmeans_model.joblib"
        joblib.dump(kmeans, kmeans_path)
        self.kmeans_model = kmeans
        
        print(f"K-means model trained and saved to {kmeans_path}")
        return kmeans_path
    
    def _compute_context_scores(self, embeddings: np.ndarray) -> np.ndarray:
        """Compute context-based anomaly scores using clustering"""
        if self.kmeans_model is None:
            raise ValueError("K-means model not trained")
        
        # Compute distances to cluster centers
        distances = pairwise_distances(embeddings, self.kmeans_model.cluster_centers_)
        min_distances = distances.min(axis=1)
        
        # Normalize scores
        scores = (min_distances - min_distances.min()) / (min_distances.max() - min_distances.min() + 1e-9)
        
        return scores
    
    def _create_fallback_results(self) -> Dict[str, Any]:
        """Create fallback results when context vectors are not available"""
        return {
            'encoder_path': None,
            'kmeans_path': None,
            'embeddings': None,
            'context_scores': np.array([]),
            'num_clusters': 0,
            'embedding_dim': 0,
            'context_anomaly_rate': 0.0
        }
    
    def load_models(self, encoder_path: str, kmeans_path: str):
        """Load trained models"""
        if TF_AVAILABLE and encoder_path and encoder_path.endswith('.h5'):
            self.encoder = keras.models.load_model(encoder_path, compile=False)
        elif encoder_path and encoder_path.endswith('.npy'):
            # Fallback encoder
            self.context_embeddings = np.load(encoder_path)
        
        if kmeans_path:
            self.kmeans_model = joblib.load(kmeans_path)
    
    def predict_context_anomalies(self, context_vectors: np.ndarray) -> np.ndarray:
        """Predict context-based anomalies"""
        if self.encoder is None and self.context_embeddings is None:
            raise ValueError("No encoder available")
        
        # Compute embeddings
        if self.encoder is not None:
            embeddings = self.encoder.predict(context_vectors, batch_size=1024)
        else:
            # Use pre-computed embeddings
            embeddings = self.context_embeddings
        
        # Compute context scores
        return self._compute_context_scores(embeddings)
