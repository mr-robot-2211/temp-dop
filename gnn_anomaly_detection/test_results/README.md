# GNN Anomaly Detection Pipeline Results

This directory contains all intermediate and final results from the GNN anomaly detection pipeline.

## Directory Structure

- `01_preprocessing/` - Time-series and context vector extraction
- `02_stgnn_training/` - Spatio-temporal graph neural network training
- `03_contrastive_learning/` - Contrastive encoder training
- `04_clustering/` - K-means clustering of embeddings
- `05_fusion/` - Score fusion results
- `06_final_results/` - Complete pipeline summary

## File Formats

- `.json` - Metadata, parameters, and summaries
- `.npy` - NumPy arrays (scores, embeddings, etc.)
- `.csv` - Tabular data (time-series features)
- `.pt` - PyTorch model weights
- `.joblib` - Scikit-learn models
- `.npz` - Multiple NumPy arrays

## Usage

Each step directory contains a `*_summary_*.json` file with detailed information about that step's results.
