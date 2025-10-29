"""
Results Manager for GNN Anomaly Detection Pipeline
Stores all intermediate results in organized, easy-to-understand formats.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import pickle

class ResultsManager:
    def __init__(self, base_dir="results"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(exist_ok=True)
        
        # Create subdirectories for different steps
        self.dirs = {
            'preprocessing': self.base_dir / '01_preprocessing',
            'stgnn': self.base_dir / '02_stgnn_training',
            'contrastive': self.base_dir / '03_contrastive_learning',
            'clustering': self.base_dir / '04_clustering',
            'fusion': self.base_dir / '05_fusion',
            'final': self.base_dir / '06_final_results'
        }
        
        for dir_path in self.dirs.values():
            dir_path.mkdir(exist_ok=True)
        
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
    def save_preprocessing_results(self, ts_features, context_vectors, metadata):
        """Save preprocessing results with detailed information"""
        results = {
            'timestamp': self.timestamp,
            'step': 'preprocessing',
            'description': 'Time-series and context vector extraction from CERT dataset',
            'files_created': [],
            'statistics': {}
        }
        
        # Save time-series features
        ts_path = self.dirs['preprocessing'] / f'time_series_features_{self.timestamp}.csv'
        ts_features.to_csv(ts_path, index=False)
        results['files_created'].append(str(ts_path))
        results['statistics']['time_series'] = {
            'shape': ts_features.shape,
            'columns': list(ts_features.columns),
            'users': ts_features['user_id'].nunique(),
            'time_range': f"{ts_features['timestamp'].min()} to {ts_features['timestamp'].max()}"
        }
        
        # Save context vectors if available
        if context_vectors is not None and len(context_vectors) > 0:
            context_path = self.dirs['preprocessing'] / f'context_vectors_{self.timestamp}.npz'
            np.savez(context_path, **context_vectors)
            results['files_created'].append(str(context_path))
            results['statistics']['context_vectors'] = {
                'shape': context_vectors['X'].shape if 'X' in context_vectors else 'N/A',
                'augmented_pairs': context_vectors['X1'].shape if 'X1' in context_vectors else 'N/A'
            }
        
        # Save metadata
        metadata_path = self.dirs['preprocessing'] / f'preprocessing_metadata_{self.timestamp}.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        results['files_created'].append(str(metadata_path))
        
        # Save summary
        summary_path = self.dirs['preprocessing'] / f'preprocessing_summary_{self.timestamp}.json'
        with open(summary_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"Preprocessing results saved to: {self.dirs['preprocessing']}")
        return results
    
    def save_stgnn_results(self, model, train_losses, val_losses, scores, predictions, 
                          edge_index, edge_weight, users, timestamps):
        """Save STGNN training and evaluation results"""
        results = {
            'timestamp': self.timestamp,
            'step': 'stgnn_training',
            'description': 'Spatio-Temporal Graph Neural Network training and anomaly detection',
            'files_created': [],
            'statistics': {}
        }
        
        # Save model
        model_path = self.dirs['stgnn'] / f'stgnn_model_{self.timestamp}.pt'
        torch.save(model.state_dict(), model_path)
        results['files_created'].append(str(model_path))
        
        # Save training history
        training_history = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'epochs': len(train_losses)
        }
        history_path = self.dirs['stgnn'] / f'training_history_{self.timestamp}.json'
        with open(history_path, 'w') as f:
            json.dump(training_history, f, indent=2)
        results['files_created'].append(str(history_path))
        
        # Save anomaly scores
        scores_path = self.dirs['stgnn'] / f'anomaly_scores_{self.timestamp}.npy'
        np.save(scores_path, scores)
        results['files_created'].append(str(scores_path))
        
        # Save predictions
        preds_path = self.dirs['stgnn'] / f'anomaly_predictions_{self.timestamp}.npy'
        np.save(preds_path, predictions)
        results['files_created'].append(str(preds_path))
        
        # Save graph structure
        graph_data = {
            'edge_index': edge_index.cpu().numpy(),
            'edge_weight': edge_weight.cpu().numpy(),
            'num_nodes': len(users),
            'num_edges': edge_index.shape[1]
        }
        graph_path = self.dirs['stgnn'] / f'graph_structure_{self.timestamp}.npz'
        np.savez(graph_path, **graph_data)
        results['files_created'].append(str(graph_path))
        
        # Save user and timestamp info
        user_info = {
            'users': users.tolist() if hasattr(users, 'tolist') else list(users),
            'timestamps': [str(ts) for ts in timestamps]
        }
        user_path = self.dirs['stgnn'] / f'user_timestamp_info_{self.timestamp}.json'
        with open(user_path, 'w') as f:
            json.dump(user_info, f, indent=2)
        results['files_created'].append(str(user_path))
        
        # Calculate statistics
        results['statistics'] = {
            'model_parameters': sum(p.numel() for p in model.parameters()),
            'final_train_loss': train_losses[-1] if train_losses else 'N/A',
            'final_val_loss': val_losses[-1] if val_losses else 'N/A',
            'anomaly_rate': float(np.mean(predictions)),
            'num_anomalies': int(np.sum(predictions)),
            'total_samples': len(predictions),
            'score_statistics': {
                'min': float(np.min(scores)),
                'max': float(np.max(scores)),
                'mean': float(np.mean(scores)),
                'std': float(np.std(scores))
            }
        }
        
        # Save summary
        summary_path = self.dirs['stgnn'] / f'stgnn_summary_{self.timestamp}.json'
        with open(summary_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"STGNN results saved to: {self.dirs['stgnn']}")
        return results
    
    def save_contrastive_results(self, encoder_path, training_losses, embeddings):
        """Save contrastive learning results"""
        results = {
            'timestamp': self.timestamp,
            'step': 'contrastive_learning',
            'description': 'Contrastive encoder training for context embeddings',
            'files_created': [],
            'statistics': {}
        }
        
        # Save encoder path
        results['files_created'].append(encoder_path)
        
        # Save training losses
        if training_losses:
            losses_path = self.dirs['contrastive'] / f'training_losses_{self.timestamp}.json'
            with open(losses_path, 'w') as f:
                json.dump(training_losses, f, indent=2)
            results['files_created'].append(str(losses_path))
        
        # Save embeddings
        if embeddings is not None:
            emb_path = self.dirs['contrastive'] / f'context_embeddings_{self.timestamp}.npy'
            np.save(emb_path, embeddings)
            results['files_created'].append(str(emb_path))
            results['statistics']['embeddings'] = {
                'shape': embeddings.shape,
                'mean_norm': float(np.mean(np.linalg.norm(embeddings, axis=1)))
            }
        
        # Save summary
        summary_path = self.dirs['contrastive'] / f'contrastive_summary_{self.timestamp}.json'
        with open(summary_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"Contrastive learning results saved to: {self.dirs['contrastive']}")
        return results
    
    def save_clustering_results(self, kmeans_model, context_scores, embeddings):
        """Save clustering results"""
        results = {
            'timestamp': self.timestamp,
            'step': 'clustering',
            'description': 'K-means clustering of context embeddings for anomaly scoring',
            'files_created': [],
            'statistics': {}
        }
        
        # Save K-means model
        kmeans_path = self.dirs['clustering'] / f'kmeans_model_{self.timestamp}.joblib'
        import joblib
        joblib.dump(kmeans_model, kmeans_path)
        results['files_created'].append(str(kmeans_path))
        
        # Save context scores
        scores_path = self.dirs['clustering'] / f'context_scores_{self.timestamp}.npy'
        np.save(scores_path, context_scores)
        results['files_created'].append(str(scores_path))
        
        # Save embeddings
        if embeddings is not None:
            emb_path = self.dirs['clustering'] / f'clustering_embeddings_{self.timestamp}.npy'
            np.save(emb_path, embeddings)
            results['files_created'].append(str(emb_path))
        
        # Calculate statistics
        results['statistics'] = {
            'num_clusters': kmeans_model.n_clusters,
            'context_scores': {
                'min': float(np.min(context_scores)),
                'max': float(np.max(context_scores)),
                'mean': float(np.mean(context_scores)),
                'std': float(np.std(context_scores))
            }
        }
        
        # Save summary
        summary_path = self.dirs['clustering'] / f'clustering_summary_{self.timestamp}.json'
        with open(summary_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"Clustering results saved to: {self.dirs['clustering']}")
        return results
    
    def save_fusion_results(self, graph_scores, context_scores, fused_scores, 
                           fusion_method, fusion_params, performance_metrics=None):
        """Save fusion results"""
        results = {
            'timestamp': self.timestamp,
            'step': 'fusion',
            'description': 'Fusion of graph-based and context-based anomaly scores',
            'files_created': [],
            'statistics': {}
        }
        
        # Save individual score types
        graph_path = self.dirs['fusion'] / f'graph_scores_{self.timestamp}.npy'
        np.save(graph_path, graph_scores)
        results['files_created'].append(str(graph_path))
        
        context_path = self.dirs['fusion'] / f'context_scores_{self.timestamp}.npy'
        np.save(context_path, context_scores)
        results['files_created'].append(str(context_path))
        
        fused_path = self.dirs['fusion'] / f'fused_scores_{self.timestamp}.npy'
        np.save(fused_path, fused_scores)
        results['files_created'].append(str(fused_path))
        
        # Save fusion parameters
        fusion_info = {
            'method': fusion_method,
            'parameters': fusion_params,
            'performance_metrics': performance_metrics
        }
        fusion_path = self.dirs['fusion'] / f'fusion_info_{self.timestamp}.json'
        with open(fusion_path, 'w') as f:
            json.dump(fusion_info, f, indent=2, default=str)
        results['files_created'].append(str(fusion_path))
        
        # Calculate statistics
        results['statistics'] = {
            'fusion_method': fusion_method,
            'fusion_parameters': fusion_params,
            'score_correlations': {
                'graph_context': float(np.corrcoef(graph_scores, context_scores)[0, 1]),
                'graph_fused': float(np.corrcoef(graph_scores, fused_scores)[0, 1]),
                'context_fused': float(np.corrcoef(context_scores, fused_scores)[0, 1])
            },
            'score_statistics': {
                'graph': {
                    'min': float(np.min(graph_scores)),
                    'max': float(np.max(graph_scores)),
                    'mean': float(np.mean(graph_scores))
                },
                'context': {
                    'min': float(np.min(context_scores)),
                    'max': float(np.max(context_scores)),
                    'mean': float(np.mean(context_scores))
                },
                'fused': {
                    'min': float(np.min(fused_scores)),
                    'max': float(np.max(fused_scores)),
                    'mean': float(np.mean(fused_scores))
                }
            }
        }
        
        # Save summary
        summary_path = self.dirs['fusion'] / f'fusion_summary_{self.timestamp}.json'
        with open(summary_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"Fusion results saved to: {self.dirs['fusion']}")
        return results
    
    def save_final_results(self, all_results, pipeline_summary):
        """Save final pipeline results and summary"""
        results = {
            'timestamp': self.timestamp,
            'step': 'final_results',
            'description': 'Complete pipeline results and summary',
            'pipeline_summary': pipeline_summary,
            'all_steps': all_results,
            'files_created': []
        }
        
        # Create a comprehensive results file
        final_path = self.dirs['final'] / f'complete_pipeline_results_{self.timestamp}.json'
        with open(final_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        results['files_created'].append(str(final_path))
        
        # Create a human-readable summary
        summary_path = self.dirs['final'] / f'pipeline_summary_{self.timestamp}.txt'
        with open(summary_path, 'w') as f:
            f.write("GNN Anomaly Detection Pipeline - Final Results\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Timestamp: {self.timestamp}\n")
            f.write(f"Pipeline Status: {pipeline_summary.get('status', 'Unknown')}\n\n")
            
            f.write("Steps Completed:\n")
            for step, result in all_results.items():
                f.write(f"- {step}: {result.get('description', 'N/A')}\n")
                f.write(f"  Files: {len(result.get('files_created', []))}\n")
            
            f.write(f"\nResults Directory: {self.base_dir}\n")
            f.write("Check individual step directories for detailed results.\n")
        
        results['files_created'].append(str(summary_path))
        
        print(f"Final results saved to: {self.dirs['final']}")
        return results
    
    def create_readme(self):
        """Create a README file explaining the results structure"""
        readme_path = self.base_dir / 'README.md'
        with open(readme_path, 'w') as f:
            f.write("# GNN Anomaly Detection Pipeline Results\n\n")
            f.write("This directory contains all intermediate and final results from the GNN anomaly detection pipeline.\n\n")
            f.write("## Directory Structure\n\n")
            f.write("- `01_preprocessing/` - Time-series and context vector extraction\n")
            f.write("- `02_stgnn_training/` - Spatio-temporal graph neural network training\n")
            f.write("- `03_contrastive_learning/` - Contrastive encoder training\n")
            f.write("- `04_clustering/` - K-means clustering of embeddings\n")
            f.write("- `05_fusion/` - Score fusion results\n")
            f.write("- `06_final_results/` - Complete pipeline summary\n\n")
            f.write("## File Formats\n\n")
            f.write("- `.json` - Metadata, parameters, and summaries\n")
            f.write("- `.npy` - NumPy arrays (scores, embeddings, etc.)\n")
            f.write("- `.csv` - Tabular data (time-series features)\n")
            f.write("- `.pt` - PyTorch model weights\n")
            f.write("- `.joblib` - Scikit-learn models\n")
            f.write("- `.npz` - Multiple NumPy arrays\n\n")
            f.write("## Usage\n\n")
            f.write("Each step directory contains a `*_summary_*.json` file with detailed information about that step's results.\n")
        
        print(f"README created at: {readme_path}")

# Import torch for model saving
import torch
