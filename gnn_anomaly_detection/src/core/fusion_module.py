"""
Fusion Module Implementation
Combines STGNN and Facade-style branch results
"""

import numpy as np
from typing import Dict, Any, Tuple, Optional
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

from .config import FusionConfig

class FusionModule:
    """Fusion module for combining anomaly scores from both branches"""
    
    def __init__(self, config: FusionConfig):
        self.config = config
        self.meta_classifier = None
        
    def fuse_scores(self, 
                    graph_scores: np.ndarray, 
                    context_scores: np.ndarray,
                    labels: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Fuse scores from both branches
        
        Args:
            graph_scores: STGNN-based anomaly scores
            context_scores: Context-based anomaly scores
            labels: Ground truth labels (optional, for meta-learning)
            
        Returns:
            Fusion results and final scores
        """
        print(f"Fusing scores using {self.config.fusion_method} method...")
        
        # Normalize scores to [0, 1] range
        graph_scores_norm = self._normalize_scores(graph_scores)
        
        # Handle case where context scores are empty
        if len(context_scores) == 0:
            print("Warning: No context scores available. Using graph scores only.")
            fused_scores = graph_scores_norm.copy()
            context_scores_norm = np.array([])
        else:
            context_scores_norm = self._normalize_scores(context_scores)
            
            if self.config.fusion_method == "weighted":
                fused_scores = self._weighted_fusion(graph_scores_norm, context_scores_norm)
                
            elif self.config.fusion_method == "meta":
                fused_scores, meta_performance = self._meta_learning_fusion(
                    graph_scores_norm, context_scores_norm, labels
                )
                
            elif self.config.fusion_method == "ensemble":
                fused_scores = self._ensemble_fusion(graph_scores_norm, context_scores_norm)
                
            else:
                raise ValueError(f"Unknown fusion method: {self.config.fusion_method}")
        
        # Create results
        results = {
            'graph_scores': graph_scores,
            'context_scores': context_scores,
            'graph_scores_norm': graph_scores_norm,
            'context_scores_norm': context_scores_norm,
            'fused_scores': fused_scores,
            'fusion_method': self.config.fusion_method,
            'fusion_parameters': {
                'alpha': self.config.fusion_alpha,
                'method': self.config.fusion_method
            }
        }
        
        # Add meta-learning performance if available
        if self.config.fusion_method == "meta" and 'meta_performance' in locals():
            results['meta_performance'] = meta_performance
        
        # Compute fusion statistics
        results['statistics'] = self._compute_fusion_statistics(
            graph_scores_norm, context_scores_norm, fused_scores
        )
        
        return results
    
    def _normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        """Normalize scores to [0, 1] range"""
        if len(scores) == 0:
            return scores
        
        min_score = np.min(scores)
        max_score = np.max(scores)
        
        if max_score - min_score == 0:
            return np.zeros_like(scores)
        
        return (scores - min_score) / (max_score - min_score)
    
    def _weighted_fusion(self, graph_scores: np.ndarray, context_scores: np.ndarray) -> np.ndarray:
        """Weighted fusion of scores"""
        alpha = self.config.fusion_alpha
        return alpha * graph_scores + (1 - alpha) * context_scores
    
    def _meta_learning_fusion(self, 
                             graph_scores: np.ndarray, 
                             context_scores: np.ndarray,
                             labels: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[Dict]]:
        """Meta-learning fusion using logistic regression"""
        if labels is None:
            print("Warning: No labels provided for meta-learning. Using weighted fusion instead.")
            return self._weighted_fusion(graph_scores, context_scores), None
        
        # Prepare features for meta-learning
        X = np.column_stack([graph_scores, context_scores])
        
        # Train meta-classifier
        self.meta_classifier = LogisticRegression(
            max_iter=self.config.meta_max_iter,
            random_state=42
        )
        self.meta_classifier.fit(X, labels)
        
        # Get fusion scores
        fused_scores = self.meta_classifier.predict_proba(X)[:, 1]
        
        # Compute performance metrics
        meta_performance = {
            'auc': roc_auc_score(labels, fused_scores),
            'accuracy': self.meta_classifier.score(X, labels)
        }
        
        print(f"Meta-learning fusion - AUC: {meta_performance['auc']:.4f}")
        
        return fused_scores, meta_performance
    
    def _ensemble_fusion(self, graph_scores: np.ndarray, context_scores: np.ndarray) -> np.ndarray:
        """Ensemble fusion using multiple methods"""
        ensemble_scores = []
        
        for method in self.config.ensemble_methods:
            if method == "weighted":
                scores = self._weighted_fusion(graph_scores, context_scores)
            elif method == "meta":
                # Use simple weighted fusion for meta in ensemble
                scores = self._weighted_fusion(graph_scores, context_scores)
            else:
                continue
            
            ensemble_scores.append(scores)
        
        # Average ensemble scores
        if ensemble_scores:
            return np.mean(ensemble_scores, axis=0)
        else:
            return self._weighted_fusion(graph_scores, context_scores)
    
    def _compute_fusion_statistics(self, 
                                 graph_scores: np.ndarray, 
                                 context_scores: np.ndarray, 
                                 fused_scores: np.ndarray) -> Dict[str, Any]:
        """Compute fusion statistics and correlations"""
        if len(graph_scores) == 0 or len(context_scores) == 0:
            return {}
        
        # Compute correlations
        correlations = {}
        if len(graph_scores) > 1 and len(context_scores) > 1:
            correlations['graph_context'] = float(np.corrcoef(graph_scores, context_scores)[0, 1])
        
        if len(graph_scores) > 1 and len(fused_scores) > 1:
            correlations['graph_fused'] = float(np.corrcoef(graph_scores, fused_scores)[0, 1])
        
        if len(context_scores) > 1 and len(fused_scores) > 1:
            correlations['context_fused'] = float(np.corrcoef(context_scores, fused_scores)[0, 1])
        
        # Compute score statistics
        statistics = {
            'correlations': correlations,
            'score_statistics': {
                'graph': {
                    'min': float(np.min(graph_scores)),
                    'max': float(np.max(graph_scores)),
                    'mean': float(np.mean(graph_scores)),
                    'std': float(np.std(graph_scores))
                },
                'context': {
                    'min': float(np.min(context_scores)),
                    'max': float(np.max(context_scores)),
                    'mean': float(np.mean(context_scores)),
                    'std': float(np.std(context_scores))
                },
                'fused': {
                    'min': float(np.min(fused_scores)),
                    'max': float(np.max(fused_scores)),
                    'mean': float(np.mean(fused_scores)),
                    'std': float(np.std(fused_scores))
                }
            }
        }
        
        return statistics
    
    def save_fusion_model(self, save_path: str):
        """Save fusion model (meta-classifier)"""
        if self.meta_classifier is not None:
            import joblib
            joblib.dump(self.meta_classifier, save_path)
            print(f"Fusion model saved to {save_path}")
    
    def load_fusion_model(self, model_path: str):
        """Load fusion model"""
        import joblib
        self.meta_classifier = joblib.load(model_path)
        print(f"Fusion model loaded from {model_path}")
    
    def predict_fusion_scores(self, graph_scores: np.ndarray, context_scores: np.ndarray) -> np.ndarray:
        """Predict fusion scores using trained model"""
        if self.meta_classifier is None:
            # Fallback to weighted fusion
            return self._weighted_fusion(
                self._normalize_scores(graph_scores),
                self._normalize_scores(context_scores)
            )
        
        # Use meta-classifier
        X = np.column_stack([
            self._normalize_scores(graph_scores),
            self._normalize_scores(context_scores)
        ])
        
        return self.meta_classifier.predict_proba(X)[:, 1]
