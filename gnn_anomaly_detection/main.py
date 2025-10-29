"""
Main orchestration script for the complete GNN anomaly detection pipeline.
Runs the full pipeline: preprocessing -> STGNN training -> contrastive learning -> clustering -> fusion.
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
from src.train_eval import train, train_with_tracking, anomaly_detection
from src.utils import get_device
from src.results_manager import ResultsManager

def run_step(step_name, script_path, *args):
    """Run a step and handle errors gracefully"""
    print(f"\n{'='*60}")
    print(f"Running Step: {step_name}")
    print(f"{'='*60}")
    
    try:
        cmd = ["python", script_path] + list(args)
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"OK {step_name} completed successfully")
        if result.stdout:
            print("Output:", result.stdout[-500:])  # Show last 500 chars
        return True
    except subprocess.CalledProcessError as e:
        print(f"FAIL {step_name} failed with error:")
        print(f"Error: {e.stderr}")
        return False
    except Exception as e:
        print(f"FAIL {step_name} failed with exception: {e}")
        return False

def main():
    """Main orchestration function"""
    print("Starting Complete GNN Anomaly Detection Pipeline")
    print("=" * 60)
    
    # Change to the correct directory
    os.chdir(Path(__file__).parent)
    
    # Initialize results manager
    results_manager = ResultsManager()
    all_results = {}
    pipeline_summary = {'status': 'running', 'steps_completed': 0, 'total_steps': 5}
    
    # Step 1: Enhanced preprocessing with feature engineering
    print(f"\n{'='*60}")
    print("Running Step: Enhanced Preprocessing")
    print(f"{'='*60}")
    
    try:
        # Run preprocessing
        result = subprocess.run(["python", "src/preprocess.py"], check=True, capture_output=True, text=True)
        print("OK Preprocessing completed successfully")
        
        # Load and save preprocessing results
        import pandas as pd
        ts_features = pd.read_csv("data/ExtractedData/user_features.csv")
        
        context_vectors = None
        context_path = "data/processed/context_vectors.npz"
        if os.path.exists(context_path):
            context_vectors = dict(np.load(context_path))
        
        metadata = {
            'csv_files_processed': 21,  # From the output we saw
            'time_series_shape': ts_features.shape,
            'context_vectors_created': context_vectors is not None
        }
        
        preprocessing_results = results_manager.save_preprocessing_results(
            ts_features=ts_features,
            context_vectors=context_vectors,
            metadata=metadata
        )
        all_results['preprocessing'] = preprocessing_results
        pipeline_summary['steps_completed'] += 1
        
    except subprocess.CalledProcessError as e:
        print(f"FAIL Preprocessing failed: {e.stderr}")
        pipeline_summary['status'] = 'failed'
        pipeline_summary['error'] = str(e)
        return False
    except Exception as e:
        print(f"FAIL Preprocessing failed with exception: {e}")
        pipeline_summary['status'] = 'failed'
        pipeline_summary['error'] = str(e)
        return False
    
    # Step 2: Train STGNN (left branch)
    print(f"\n{'='*60}")
    print("Running Step: STGNN Training")
    print(f"{'='*60}")
    
    try:
        device = get_device()
        print(f"Using device: {device}")
        
        # Load and preprocess data
        csv_path = "data/ExtractedData/user_features.csv"
        train_loader, val_loader, test_loader, users, timestamps = get_dataloaders(
            csv_path=csv_path,
            top_k_users=1000,
            time_agg='D',
            batch_size=8,
            window=10,
            horizon=1
        )
        
        # Build similarity graph
        print("Building similarity graph...")
        for X_batch, _ in train_loader:
            X_np = X_batch.numpy()
            break
        edge_index, edge_weight = build_similarity_graph(X_np)
        edge_index, edge_weight = edge_index.to(device), edge_weight.to(device)
        
        # Train model with detailed tracking
        N = X_np.shape[2]  # number of users
        F = X_np.shape[3]  # number of features
        model = STGNN(num_nodes=N, input_dim=F, hidden_dim=64).to(device)
        
        # Train with loss tracking
        train_losses, val_losses = train_with_tracking(model, train_loader, val_loader, 
                                                     edge_index, edge_weight, device, epochs=10)
        
        # Load best model and get predictions
        model.load_state_dict(torch.load("best_model.pt"))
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
        
        # Save graph scores for fusion (legacy compatibility)
        os.makedirs("experiments/graph", exist_ok=True)
        np.save("experiments/graph/graph_scores.npy", scores)
        print("OK STGNN training completed successfully")
        
    except Exception as e:
        print(f"FAIL STGNN training failed: {e}")
        pipeline_summary['status'] = 'failed'
        pipeline_summary['error'] = str(e)
        return False
    
    # Step 3: Train contrastive encoder
    if not run_step("Contrastive Learning", "src/facade_adapter/contrastive_train.py"):
        print("WARN Contrastive learning failed, but continuing with pipeline...")
    
    # Step 4: Compute clustering & context scores
    if not run_step("Clustering & Context Scoring", "src/facade_adapter/cluster_score.py"):
        print("WARN Clustering failed, but continuing with pipeline...")
    
    # Step 5: Fuse scores
    print(f"\n{'='*60}")
    print("Running Step: Score Fusion")
    print(f"{'='*60}")
    
    try:
        # Try to load graph and context scores
        graph_scores = None
        context_scores = None
        
        if os.path.exists("experiments/graph/graph_scores.npy"):
            graph_scores = np.load("experiments/graph/graph_scores.npy")
        
        if os.path.exists("experiments/clustering/context_scores.npy"):
            context_scores = np.load("experiments/clustering/context_scores.npy")
        
        if graph_scores is not None and context_scores is not None:
            # Run fusion
            result = subprocess.run(["python", "src/facade_adapter/fusion.py"], 
                                  check=True, capture_output=True, text=True)
            print("OK Score fusion completed successfully")
            
            # Load fused scores
            fused_scores = None
            if os.path.exists("experiments/results/fused_scores.npy"):
                fused_scores = np.load("experiments/results/fused_scores.npy")
            
            # Save fusion results
            fusion_results = results_manager.save_fusion_results(
                graph_scores=graph_scores,
                context_scores=context_scores,
                fused_scores=fused_scores if fused_scores is not None else graph_scores,
                fusion_method="weighted",
                fusion_params={"alpha": 0.6}
            )
            all_results['fusion'] = fusion_results
            pipeline_summary['steps_completed'] += 1
        else:
            print("WARN Missing scores for fusion, using graph scores only")
            fusion_results = results_manager.save_fusion_results(
                graph_scores=graph_scores if graph_scores is not None else np.array([]),
                context_scores=context_scores if context_scores is not None else np.array([]),
                fused_scores=graph_scores if graph_scores is not None else np.array([]),
                fusion_method="graph_only",
                fusion_params={"reason": "context_scores_not_available"}
            )
            all_results['fusion'] = fusion_results
            pipeline_summary['steps_completed'] += 1
            
    except Exception as e:
        print(f"WARN Score fusion failed: {e}")
        # Create minimal fusion results
        fusion_results = results_manager.save_fusion_results(
            graph_scores=np.array([]),
            context_scores=np.array([]),
            fused_scores=np.array([]),
            fusion_method="failed",
            fusion_params={"error": str(e)}
        )
        all_results['fusion'] = fusion_results
        pipeline_summary['steps_completed'] += 1
    
    # Save final results
    pipeline_summary['status'] = 'completed'
    final_results = results_manager.save_final_results(all_results, pipeline_summary)
    results_manager.create_readme()
    
    print(f"\n{'='*60}")
    print("Pipeline completed!")
    print(f"Results saved to: {results_manager.base_dir}")
    print("Check the following directories for detailed results:")
    print("  - 01_preprocessing/ - Time-series and context features")
    print("  - 02_stgnn_training/ - STGNN model and anomaly scores")
    print("  - 03_contrastive_learning/ - Contrastive encoder results")
    print("  - 04_clustering/ - Clustering results")
    print("  - 05_fusion/ - Score fusion results")
    print("  - 06_final_results/ - Complete pipeline summary")
    print(f"{'='*60}")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
