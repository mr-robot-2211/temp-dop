# Quick Demo Guide - GNN Anomaly Detection

## Overview
This is a **Dual-Branch GNN Pipeline** that detects anomalous user behavior using:
- **Left Branch (STGNN)**: Spatio-temporal graph neural networks
- **Right Branch (Facade)**: Contrastive learning with context vectors

---

## Step-by-Step Demo (5 minutes)

### Step 1: Install Dependencies
```bash
pip install torch numpy pandas scikit-learn tqdm
```

### Step 2: Run Fast Demo
```bash
cd gnn_anomaly_detection
python main_fast.py
```

**What happens:**
1. **Preprocessing** (30 sec): Processes CERT dataset, extracts features
2. **STGNN Training** (2-3 min): Trains graph neural network on user behavior
3. **Score Generation**: Produces anomaly scores
4. **Results Saved**: All outputs in `results_fast/`

### Step 3: View Results
```bash
python view_results.py
```

---

## Understanding the Output

### Key Files Created:
```
results_fast/
├── 01_preprocessing/           # Feature engineering
│   ├── time_series_features.csv
│   └── preprocessing_metadata.json
├── 02_stgnn_training/         # STGNN branch results
│   ├── anomaly_scores.npy
│   ├── anomaly_predictions.npy
│   └── stgnn_summary.json
├── 05_fusion/                 # Combined scores
│   └── fused_scores.npy
└── 06_final_results/          # Summary
    └── complete_pipeline_results.json
```

### What to Look For:
- **Anomaly Rate**: ~5-10% of users flagged as anomalous
- **Training Loss**: Decreases over epochs (shows learning)
- **Scores**: Higher score = more anomalous

---

## What the System Does

### Input Data:
- Raw CERT logs (device, http, logon events)
- User behavior over time

### Processing:
1. **Feature Extraction**: 
   - Time-series features (counts, statistics)
   - Context vectors (behavioral patterns)

2. **Graph Construction**:
   - Builds similarity graph between users
   - Connects similar users based on behavior

3. **STGNN Training**:
   - Learns normal behavior patterns
   - Predicts expected user behavior

4. **Anomaly Detection**:
   - Computes prediction errors
   - Flags users with unexpected behavior

### Output:
- **Anomaly scores** for each user
- **Visualizations** of detected anomalies
- **Statistical summaries**

---

## Running Complete Pipeline (10-15 min)

For more comprehensive results:

```bash
python main.py
```

This includes:
- Contrastive learning branch
- Clustering analysis
- Advanced fusion methods

---

## Quick Troubleshooting

**Issue**: "No data found"
- Ensure `data/cert1/` contains CSV files

**Issue**: "CUDA out of memory"
- Reduce batch size in `main_fast.py` (line 92): `batch_size=8`

**Issue**: "Missing dependencies"
- Run: `pip install -r requirements.txt`

---

## Summary

**What it does**: Detects insider threats by analyzing user behavior patterns
**How it works**: Dual-branch GNN architecture combining graph learning + contrastive learning
**Time**: 5 min (fast mode) or 15 min (complete mode)
**Output**: Anomaly scores indicating suspicious users
