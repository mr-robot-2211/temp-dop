#!/usr/bin/env python3
"""
View Results Script for GNN Anomaly Detection Pipeline
Displays all intermediate results in an easy-to-understand format.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path

def view_results(base_dir="results"):
    """View all pipeline results in an organized format"""
    base_path = Path(base_dir)
    
    if not base_path.exists():
        print(f"Results directory not found: {base_path}")
        print("Run the pipeline first: python main.py")
        return
    
    print("GNN Anomaly Detection Pipeline - Results Viewer")
    print("=" * 60)
    
    # Find the most recent timestamp
    timestamps = []
    for step_dir in base_path.iterdir():
        if step_dir.is_dir() and step_dir.name.startswith(('01_', '02_', '03_', '04_', '05_', '06_')):
            for file in step_dir.glob("*_summary_*.json"):
                timestamp = file.stem.split('_')[-1]
                if timestamp not in timestamps:
                    timestamps.append(timestamp)
    
    if not timestamps:
        print("No results found. Run the pipeline first.")
        return
    
    latest_timestamp = sorted(timestamps)[-1]
    print(f"Latest run: {latest_timestamp}")
    print()
    
    # View each step
    steps = [
        ("01_preprocessing", "Preprocessing Results"),
        ("02_stgnn_training", "STGNN Training Results"),
        ("03_contrastive_learning", "Contrastive Learning Results"),
        ("04_clustering", "Clustering Results"),
        ("05_fusion", "Fusion Results"),
        ("06_final_results", "Final Pipeline Summary")
    ]
    
    for step_dir, step_name in steps:
        step_path = base_path / step_dir
        if step_path.exists():
            print(f"\n{step_name}")
            print("-" * 40)
            
            # Find summary file
            summary_files = list(step_path.glob(f"*_summary_{latest_timestamp}.json"))
            if summary_files:
                with open(summary_files[0], 'r') as f:
                    summary = json.load(f)
                
                print(f"Description: {summary.get('description', 'N/A')}")
                print(f"Files created: {len(summary.get('files_created', []))}")
                
                # Show key statistics
                stats = summary.get('statistics', {})
                if stats:
                    print("Key Statistics:")
                    for key, value in stats.items():
                        if isinstance(value, dict):
                            print(f"  {key}:")
                            for subkey, subvalue in value.items():
                                print(f"    {subkey}: {subvalue}")
                        else:
                            print(f"  {key}: {value}")
                
                # List files
                files = summary.get('files_created', [])
                if files:
                    print("Files created:")
                    for file_path in files:
                        file_name = Path(file_path).name
                        print(f"  - {file_name}")
            else:
                print("No summary file found")
        else:
            print(f"\n{step_name}")
            print("-" * 40)
            print("Step not completed or failed")
    
    # Show final summary
    final_dir = base_path / "06_final_results"
    if final_dir.exists():
        final_files = list(final_dir.glob(f"*_pipeline_summary_{latest_timestamp}.txt"))
        if final_files:
            print(f"\nFinal Pipeline Summary")
            print("=" * 40)
            with open(final_files[0], 'r') as f:
                print(f.read())

def view_specific_results(step_name, base_dir="results"):
    """View results for a specific step in detail"""
    base_path = Path(base_dir)
    step_path = base_path / step_name
    
    if not step_path.exists():
        print(f"Step directory not found: {step_path}")
        return
    
    print(f"Detailed Results for: {step_name}")
    print("=" * 50)
    
    # Find the most recent summary
    summary_files = list(step_path.glob("*_summary_*.json"))
    if not summary_files:
        print("No summary files found")
        return
    
    latest_summary = sorted(summary_files)[-1]
    
    with open(latest_summary, 'r') as f:
        summary = json.load(f)
    
    print(f"Timestamp: {summary.get('timestamp', 'N/A')}")
    print(f"Description: {summary.get('description', 'N/A')}")
    print()
    
    # Show all files
    files = summary.get('files_created', [])
    if files:
        print("Files created:")
        for file_path in files:
            file_name = Path(file_path).name
            file_size = Path(file_path).stat().st_size if Path(file_path).exists() else 0
            print(f"  - {file_name} ({file_size} bytes)")
    
    # Show detailed statistics
    stats = summary.get('statistics', {})
    if stats:
        print(f"\nDetailed Statistics:")
        print(json.dumps(stats, indent=2, default=str))

def main():
    """Main function for results viewer"""
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] in ['01_preprocessing', '02_stgnn_training', '03_contrastive_learning', 
                           '04_clustering', '05_fusion', '06_final_results']:
            step_name = sys.argv[1]
            view_specific_results(step_name)
        else:
            # Treat as base directory
            view_results(sys.argv[1])
    else:
        view_results()

if __name__ == "__main__":
    main()
