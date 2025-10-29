"""
Main Pipeline Implementation
Complete dual-branch GNN anomaly detection pipeline
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from .config import PipelineConfig
from .data_processor import DataProcessor
from .stgnn_branch import STGNNBranch
from .facade_branch import FacadeBranch
from .fusion_module import FusionModule

class GNNAnomalyDetectionPipeline:
    """Complete dual-branch GNN anomaly detection pipeline"""
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.results_dir = self.config.get_results_dir()
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.data_processor = DataProcessor(self.config.data)
        self.stgnn_branch = STGNNBranch(self.config.model, self.config.data)
        self.facade_branch = FacadeBranch(self.config.model)
        self.fusion_module = FusionModule(self.config.fusion)
        
        # Results storage
        self.results = {}
        self.pipeline_summary = {
            'status': 'initialized',
            'timestamp': datetime.now().isoformat(),
            'config': self.config.__dict__
        }
    
    def run(self) -> Dict[str, Any]:
        """
        Run the complete dual-branch pipeline
        
        Returns:
            Complete pipeline results
        """
        print("Starting GNN Anomaly Detection Pipeline")
        print("=" * 60)
        print(f"Results will be saved to: {self.results_dir}")
        
        try:
            # Step 1: Data Processing
            print("\n" + "="*60)
            print("Step 1: Data Processing")
            print("="*60)
            
            ts_features, context_vectors, metadata = self.data_processor.process_dataset()
            self.results['preprocessing'] = {
                'ts_features': ts_features,
                'context_vectors': context_vectors,
                'metadata': metadata
            }
            
            # Save preprocessing results
            self._save_preprocessing_results(ts_features, context_vectors, metadata)
            
            # Step 2: STGNN Branch
            print("\n" + "="*60)
            print("Step 2: STGNN Branch Training")
            print("="*60)
            
            csv_path = os.path.join(self.config.data.extracted_data_dir, "user_features.csv")
            stgnn_results = self.stgnn_branch.train(csv_path)
            self.results['stgnn'] = stgnn_results
            
            # Save STGNN results
            self._save_stgnn_results(stgnn_results)
            
            # Step 3: Facade Branch
            print("\n" + "="*60)
            print("Step 3: Facade-style Branch Training")
            print("="*60)
            
            facade_results = self.facade_branch.train(context_vectors)
            self.results['facade'] = facade_results
            
            # Save Facade results
            self._save_facade_results(facade_results)
            
            # Step 4: Fusion
            print("\n" + "="*60)
            print("Step 4: Score Fusion")
            print("="*60)
            
            fusion_results = self.fusion_module.fuse_scores(
                graph_scores=stgnn_results['scores'],
                context_scores=facade_results['context_scores']
            )
            self.results['fusion'] = fusion_results
            
            # Save fusion results
            self._save_fusion_results(fusion_results)
            
            # Step 5: Final Results
            print("\n" + "="*60)
            print("Step 5: Final Results")
            print("="*60)
            
            final_results = self._create_final_results()
            self.results['final'] = final_results
            
            # Save final results
            self._save_final_results(final_results)
            
            # Update pipeline summary
            self.pipeline_summary.update({
                'status': 'completed',
                'completion_time': datetime.now().isoformat(),
                'steps_completed': 5,
                'total_steps': 5
            })
            
            print("\n" + "="*60)
            print("Pipeline Completed Successfully!")
            print("="*60)
            print(f"Results saved to: {self.results_dir}")
            print(f"Anomaly Detection Summary:")
            print(f"  - STGNN Anomalies: {stgnn_results['num_anomalies']}/{stgnn_results['total_samples']} ({stgnn_results['anomaly_rate']:.1%})")
            print(f"  - Context Anomalies: {facade_results.get('context_anomaly_rate', 0):.1%}")
            print(f"  - Fusion Method: {fusion_results['fusion_method']}")
            
            return self.results
            
        except Exception as e:
            self.pipeline_summary.update({
                'status': 'failed',
                'error': str(e),
                'failure_time': datetime.now().isoformat()
            })
            print(f"\nPipeline failed: {e}")
            raise
    
    def _save_preprocessing_results(self, ts_features: pd.DataFrame, context_vectors: Optional[Dict], metadata: Dict):
        """Save preprocessing results"""
        # Save time-series features
        ts_path = self.results_dir / "01_preprocessing" / "time_series_features.csv"
        ts_path.parent.mkdir(exist_ok=True)
        ts_features.to_csv(ts_path, index=False)
        
        # Save context vectors if available
        if context_vectors is not None:
            context_path = self.results_dir / "01_preprocessing" / "context_vectors.npz"
            np.savez(context_path, **context_vectors)
        
        # Save metadata
        metadata_path = self.results_dir / "01_preprocessing" / "preprocessing_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        print(f"Preprocessing results saved to: {self.results_dir / '01_preprocessing'}")
    
    def _save_stgnn_results(self, stgnn_results: Dict):
        """Save STGNN results"""
        stgnn_dir = self.results_dir / "02_stgnn_training"
        stgnn_dir.mkdir(exist_ok=True)
        
        # Save model
        if self.config.experiment.save_models:
            model_path = stgnn_dir / "stgnn_model.pt"
            torch.save(stgnn_results['model'].state_dict(), model_path)
        
        # Save scores and predictions
        np.save(stgnn_dir / "anomaly_scores.npy", stgnn_results['scores'])
        np.save(stgnn_dir / "anomaly_predictions.npy", stgnn_results['predictions'])
        
        # Save training history
        training_history = {
            'train_losses': stgnn_results['train_losses'],
            'val_losses': stgnn_results['val_losses']
        }
        with open(stgnn_dir / "training_history.json", 'w') as f:
            json.dump(training_history, f, indent=2)
        
        # Save graph structure
        graph_data = {
            'edge_index': stgnn_results['edge_index'].cpu().numpy(),
            'edge_weight': stgnn_results['edge_weight'].cpu().numpy(),
            'num_nodes': len(stgnn_results['users']),
            'num_edges': stgnn_results['edge_index'].shape[1]
        }
        np.savez(stgnn_dir / "graph_structure.npz", **graph_data)
        
        # Save summary
        summary = {
            'model_parameters': stgnn_results['model_params'],
            'final_train_loss': stgnn_results['final_train_loss'],
            'final_val_loss': stgnn_results['final_val_loss'],
            'anomaly_rate': stgnn_results['anomaly_rate'],
            'num_anomalies': stgnn_results['num_anomalies'],
            'total_samples': stgnn_results['total_samples']
        }
        with open(stgnn_dir / "stgnn_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"STGNN results saved to: {stgnn_dir}")
    
    def _save_facade_results(self, facade_results: Dict):
        """Save Facade branch results"""
        facade_dir = self.results_dir / "03_facade_training"
        facade_dir.mkdir(exist_ok=True)
        
        # Save embeddings if available
        if facade_results.get('embeddings') is not None and self.config.experiment.save_embeddings:
            np.save(facade_dir / "context_embeddings.npy", facade_results['embeddings'])
        
        # Save context scores
        np.save(facade_dir / "context_scores.npy", facade_results['context_scores'])
        
        # Save summary
        summary = {
            'num_clusters': facade_results['num_clusters'],
            'embedding_dim': facade_results['embedding_dim'],
            'context_anomaly_rate': facade_results['context_anomaly_rate']
        }
        with open(facade_dir / "facade_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"Facade results saved to: {facade_dir}")
    
    def _save_fusion_results(self, fusion_results: Dict):
        """Save fusion results"""
        fusion_dir = self.results_dir / "04_fusion"
        fusion_dir.mkdir(exist_ok=True)
        
        # Save all score types
        np.save(fusion_dir / "graph_scores.npy", fusion_results['graph_scores'])
        np.save(fusion_dir / "context_scores.npy", fusion_results['context_scores'])
        np.save(fusion_dir / "fused_scores.npy", fusion_results['fused_scores'])
        
        # Save fusion information
        fusion_info = {
            'fusion_method': fusion_results['fusion_method'],
            'fusion_parameters': fusion_results['fusion_parameters']
        }
        with open(fusion_dir / "fusion_info.json", 'w') as f:
            json.dump(fusion_info, f, indent=2)
        
        # Save statistics
        with open(fusion_dir / "fusion_statistics.json", 'w') as f:
            json.dump(fusion_results['statistics'], f, indent=2)
        
        print(f"Fusion results saved to: {fusion_dir}")
    
    def _create_final_results(self) -> Dict[str, Any]:
        """Create final pipeline results"""
        return {
            'pipeline_summary': self.pipeline_summary,
            'stgnn_anomaly_rate': self.results['stgnn']['anomaly_rate'],
            'context_anomaly_rate': self.results['facade']['context_anomaly_rate'],
            'fusion_method': self.results['fusion']['fusion_method'],
            'total_processing_time': 'See pipeline_summary for details'
        }
    
    def _save_final_results(self, final_results: Dict):
        """Save final results"""
        final_dir = self.results_dir / "05_final_results"
        final_dir.mkdir(exist_ok=True)
        
        # Save complete results
        with open(final_dir / "complete_pipeline_results.json", 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        # Save pipeline summary
        with open(final_dir / "pipeline_summary.json", 'w') as f:
            json.dump(self.pipeline_summary, f, indent=2, default=str)
        
        # Create human-readable summary
        summary_text = f"""
GNN Anomaly Detection Pipeline - Final Results
{'='*50}

Timestamp: {self.pipeline_summary['timestamp']}
Status: {self.pipeline_summary['status']}

Pipeline Results:
- STGNN Anomaly Rate: {final_results['stgnn_anomaly_rate']:.1%}
- Context Anomaly Rate: {final_results['context_anomaly_rate']:.1%}
- Fusion Method: {final_results['fusion_method']}

Results Directory: {self.results_dir}
Check individual step directories for detailed results.
"""
        
        with open(final_dir / "pipeline_summary.txt", 'w') as f:
            f.write(summary_text)
        
        print(f"Final results saved to: {final_dir}")
    
    def load_results(self, results_dir: str) -> Dict[str, Any]:
        """Load results from a previous run"""
        results_path = Path(results_dir) / "05_final_results" / "complete_pipeline_results.json"
        
        if not results_path.exists():
            raise FileNotFoundError(f"Results not found at {results_path}")
        
        with open(results_path, 'r') as f:
            return json.load(f)
    
    def get_results_summary(self) -> Dict[str, Any]:
        """Get a summary of the pipeline results"""
        if not self.results:
            return {"status": "No results available"}
        
        return {
            'pipeline_status': self.pipeline_summary['status'],
            'stgnn_anomalies': self.results.get('stgnn', {}).get('num_anomalies', 0),
            'context_anomalies': len(self.results.get('facade', {}).get('context_scores', [])),
            'fusion_method': self.results.get('fusion', {}).get('fusion_method', 'unknown'),
            'results_directory': str(self.results_dir)
        }

# Import torch for model saving
import torch
