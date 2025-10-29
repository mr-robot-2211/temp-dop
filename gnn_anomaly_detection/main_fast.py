"""
Fast version of the GNN Anomaly Detection Pipeline.
Uses streamlined preprocessing and reduced complexity for quick results.
"""

import subprocess
import sys
import os
from pathlib import Path
import numpy as np
import torch
from src.data_loader import get_dataloaders
from src.graph_builder import build_similarity_graph
from src.model import STGNN
from src.train_eval import train_with_tracking, anomaly_detection
from src.utils import get_device
from src.results_manager import ResultsManager

def main():
    """Fast main orchestration function"""
    print("Starting FAST GNN Anomaly Detection Pipeline")
    print("=" * 60)
    
    # Change to the correct directory
    os.chdir(Path(__file__).parent)
    
    # Initialize results manager
    results_manager = ResultsManager("results_fast")
    all_results = {}
    pipeline_summary = {'status': 'running', 'steps_completed': 0, 'total_steps': 3}
    
    # Step 1: Fast preprocessing
    print(f"\n{'='*60}")
    print("Running Step: Fast Preprocessing")
    print(f"{'='*60}")
    
    try:
        # Run fast preprocessing
        result = subprocess.run(["python", "src/preprocess_fast.py"], check=True, capture_output=True, text=True)
        print("OK Fast preprocessing completed successfully")
        
        # Load and save preprocessing results
        import pandas as pd
        ts_features = pd.read_csv("data/ExtractedData/user_features.csv")
        
        context_vectors = None
        context_path = "data/processed/context_vectors.npz"
        if os.path.exists(context_path):
            context_vectors = dict(np.load(context_path))
        
        metadata = {
            'csv_files_processed': 3,  # Only main files
            'time_series_shape': ts_features.shape,
            'context_vectors_created': context_vectors is not None,
            'processing_mode': 'fast'
        }
        
        preprocessing_results = results_manager.save_preprocessing_results(
            ts_features=ts_features,
            context_vectors=context_vectors,
            metadata=metadata
        )
        all_results['preprocessing'] = preprocessing_results
        pipeline_summary['steps_completed'] += 1
        
    except subprocess.CalledProcessError as e:
        print(f"FAIL Fast preprocessing failed: {e.stderr}")
        pipeline_summary['status'] = 'failed'
        pipeline_summary['error'] = str(e)
        return False
    except Exception as e:
        print(f"FAIL Fast preprocessing failed with exception: {e}")
        pipeline_summary['status'] = 'failed'
        pipeline_summary['error'] = str(e)
        return False
    
    # Step 2: Fast STGNN training
    print(f"\n{'='*60}")
    print("Running Step: Fast STGNN Training")
    print(f"{'='*60}")
    
    try:
        device = get_device()
        print(f"Using device: {device}")
        
        # Load data with reduced parameters for speed
        csv_path = "data/ExtractedData/user_features.csv"
        train_loader, val_loader, test_loader, users, timestamps = get_dataloaders(
            csv_path=csv_path,
            top_k_users=500,  # Reduced from 1000
            time_agg='D',
            batch_size=16,    # Increased batch size
            window=5,         # Reduced window size
            horizon=1
        )
        
        # Build similarity graph
        print("Building similarity graph...")
        for X_batch, _ in train_loader:
            X_np = X_batch.numpy()
            break
        edge_index, edge_weight = build_similarity_graph(X_np)
        edge_index, edge_weight = edge_index.to(device), edge_weight.to(device)
        
        # Train model with reduced epochs
        N = X_np.shape[2]  # number of users
        F = X_np.shape[3]  # number of features
        model = STGNN(num_nodes=N, input_dim=F, hidden_dim=32).to(device)  # Reduced hidden dim
        
        # Train with fewer epochs
        train_losses, val_losses = train_with_tracking(model, train_loader, val_loader, 
                                                     edge_index, edge_weight, device, epochs=5)  # Reduced epochs
        
        # Load best model and get predictions (handle file access issues)
        try:
            if os.path.exists("best_model.pt"):
                model.load_state_dict(torch.load("best_model.pt"))
            else:
                print("Warning: No saved model found, using current model")
        except Exception as e:
            print(f"Warning: Could not load saved model: {e}, using current model")
        
        scores, preds = anomaly_detection(model, test_loader, edge_index, edge_weight, device)
        
        # Save STGNN results
        stgnn_results = results_manager.save_stgnn_results(
            model=model,
            train_losses=train_losses,
            val_losses=val_losses,
            scores=scores,
            predictions=preds,
            edge_index=edge_index,
            edge_weight=edge_weight,
            users=users,
            timestamps=timestamps
        )
        all_results['stgnn'] = stgnn_results
        pipeline_summary['steps_completed'] += 1
        
        # Save graph scores for fusion
        os.makedirs("experiments/graph", exist_ok=True)
        np.save("experiments/graph/graph_scores.npy", scores)
        print("OK Fast STGNN training completed successfully")
        
    except Exception as e:
        print(f"FAIL Fast STGNN training failed: {e}")
        pipeline_summary['status'] = 'failed'
        pipeline_summary['error'] = str(e)
        return False
    
    # Step 3: Simple fusion (skip contrastive learning for speed)
    print(f"\n{'='*60}")
    print("Running Step: Simple Score Processing")
    print(f"{'='*60}")
    
    try:
        # Use only graph scores (skip context scores for speed)
        graph_scores = scores
        
        # Create simple "fusion" results
        fusion_results = results_manager.save_fusion_results(
            graph_scores=graph_scores,
            context_scores=np.zeros_like(graph_scores),  # Dummy context scores
            fused_scores=graph_scores,  # Use graph scores as final
            fusion_method="graph_only_fast",
            fusion_params={"reason": "fast_mode_no_context"}
        )
        all_results['fusion'] = fusion_results
        pipeline_summary['steps_completed'] += 1
        
        print("OK Simple score processing completed")
        
    except Exception as e:
        print(f"WARN Simple fusion failed: {e}")
        # Create minimal fusion results
        fusion_results = results_manager.save_fusion_results(
            graph_scores=graph_scores,
            context_scores=np.zeros_like(graph_scores),
            fused_scores=graph_scores,
            fusion_method="failed_fast",
            fusion_params={"error": str(e)}
        )
        all_results['fusion'] = fusion_results
        pipeline_summary['steps_completed'] += 1
    
    # Save final results
    pipeline_summary['status'] = 'completed'
    pipeline_summary['mode'] = 'fast'
    final_results = results_manager.save_final_results(all_results, pipeline_summary)
    results_manager.create_readme()
    
    print(f"\n{'='*60}")
    print("FAST Pipeline completed!")
    print(f"Results saved to: {results_manager.base_dir}")
    print("Check the following directories for results:")
    print("  - 01_preprocessing/ - Time-series and context features")
    print("  - 02_stgnn_training/ - STGNN model and anomaly scores")
    print("  - 05_fusion/ - Score processing results")
    print("  - 06_final_results/ - Complete pipeline summary")
    print(f"{'='*60}")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
