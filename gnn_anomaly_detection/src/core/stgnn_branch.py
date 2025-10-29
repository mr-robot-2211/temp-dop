"""
STGNN Branch Implementation
Spatio-Temporal Graph Neural Network for anomaly detection
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, Dict, Any, Optional, List
from tqdm import tqdm
import os

from .config import ModelConfig
from ..model import STGNN
from ..graph_builder import build_similarity_graph
from ..data_loader import get_dataloaders
from ..utils import get_device

class STGNNBranch:
    """STGNN branch for spatio-temporal anomaly detection"""
    
    def __init__(self, model_config: ModelConfig, data_config=None):
        self.model_config = model_config
        self.data_config = data_config
        self.device = get_device()
        self.model = None
        self.edge_index = None
        self.edge_weight = None
        
    def train(self, csv_path: str) -> Dict[str, Any]:
        """
        Train the STGNN model
        
        Args:
            csv_path: Path to processed time-series features
            
        Returns:
            Training results and model information
        """
        print("Training STGNN branch...")
        
        # Load data
        top_k_users = self.data_config.top_k_users if self.data_config else 500
        train_loader, val_loader, test_loader, users, timestamps = get_dataloaders(
            csv_path=csv_path,
            top_k_users=top_k_users,
            time_agg='D',
            batch_size=self.model_config.batch_size,
            window=self.model_config.window_size,
            horizon=1
        )
        
        # Build similarity graph
        print("Building similarity graph...")
        for X_batch, _ in train_loader:
            X_np = X_batch.numpy()
            break
        
        self.edge_index, self.edge_weight = build_similarity_graph(X_np)
        self.edge_index = self.edge_index.to(self.device)
        self.edge_weight = self.edge_weight.to(self.device)
        
        # Initialize model
        N = X_np.shape[2]  # number of users
        F = X_np.shape[3]  # number of features
        
        self.model = STGNN(
            num_nodes=N,
            input_dim=F,
            hidden_dim=self.model_config.stgnn_hidden_dim
        ).to(self.device)
        
        # Train model
        train_losses, val_losses = self._train_model(train_loader, val_loader)
        
        # Evaluate model
        scores, predictions = self._evaluate_model(test_loader)
        
        # Save model
        if self.model_config.save_models:
            self._save_model()
        
        # Create results
        results = {
            'model': self.model,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'scores': scores,
            'predictions': predictions,
            'edge_index': self.edge_index,
            'edge_weight': self.edge_weight,
            'users': users,
            'timestamps': timestamps,
            'model_params': sum(p.numel() for p in self.model.parameters()),
            'final_train_loss': train_losses[-1] if train_losses else None,
            'final_val_loss': val_losses[-1] if val_losses else None,
            'anomaly_rate': float(np.mean(predictions)),
            'num_anomalies': int(np.sum(predictions)),
            'total_samples': len(predictions)
        }
        
        return results
    
    def _train_model(self, train_loader, val_loader) -> Tuple[List[float], List[float]]:
        """Train the STGNN model with early stopping"""
        optimizer = optim.Adam(self.model.parameters(), lr=self.model_config.learning_rate)
        criterion = nn.MSELoss()
        
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.model_config.num_epochs):
            # Training phase
            self.model.train()
            total_train_loss = 0
            
            for X, Y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.model_config.num_epochs}"):
                X, Y = X.to(self.device), Y.squeeze(1).to(self.device)
                
                optimizer.zero_grad()
                preds = self.model(X, self.edge_index, self.edge_weight)
                loss = criterion(preds, Y)
                loss.backward()
                optimizer.step()
                
                total_train_loss += loss.item()
            
            # Validation phase
            val_loss = self._evaluate_loss(val_loader, criterion)
            
            train_losses.append(total_train_loss)
            val_losses.append(val_loss)
            
            print(f"Epoch {epoch+1} | Train Loss: {total_train_loss:.4f} | Val Loss: {val_loss:.4f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), "best_model.pt")
                print("OK Saved best model.")
            else:
                patience_counter += 1
                if patience_counter >= self.model_config.early_stopping_patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        return train_losses, val_losses
    
    def _evaluate_loss(self, loader, criterion) -> float:
        """Evaluate model loss on validation set"""
        self.model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for X, Y in loader:
                X, Y = X.to(self.device), Y.squeeze(1).to(self.device)
                preds = self.model(X, self.edge_index, self.edge_weight)
                val_loss += criterion(preds, Y).item()
        
        return val_loss
    
    def _evaluate_model(self, test_loader) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate model and compute anomaly scores"""
        self.model.eval()
        all_scores = []
        
        with torch.no_grad():
            for X, Y in test_loader:
                X, Y = X.to(self.device), Y.squeeze(1).to(self.device)
                preds = self.model(X, self.edge_index, self.edge_weight)
                
                # Compute prediction errors as anomaly scores
                errors = (preds - Y).pow(2).mean(dim=[1, 2])
                all_scores.append(errors.cpu().numpy())
        
        scores = np.concatenate(all_scores)
        
        # Apply threshold for anomaly detection
        threshold = np.quantile(scores, 0.95)
        predictions = (scores > threshold).astype(int)
        
        print(f"Anomaly Detection Results:")
        print(f"Threshold (95th percentile): {threshold:.4f}")
        print(f"Number of anomalies detected: {predictions.sum()}")
        print(f"Total samples: {len(predictions)}")
        print(f"Anomaly rate: {predictions.mean():.3f}")
        
        return scores, predictions
    
    def _save_model(self):
        """Save the trained model"""
        if os.path.exists("best_model.pt"):
            # Model already saved during training
            pass
        else:
            torch.save(self.model.state_dict(), "best_model.pt")
    
    def load_model(self, model_path: str):
        """Load a trained model"""
        if self.model is None:
            raise ValueError("Model not initialized. Call train() first.")
        
        self.model.load_state_dict(torch.load(model_path))
        self.model.eval()
    
    def predict_anomalies(self, test_loader) -> Tuple[np.ndarray, np.ndarray]:
        """Predict anomalies using the trained model"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        return self._evaluate_model(test_loader)
