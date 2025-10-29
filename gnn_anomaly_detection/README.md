# Spatio-Temporal GNN for User Anomaly Detection (CERT Dataset)

This project implements a Spatio-Temporal Graph Neural Network (STGNN) pipeline for detecting anomalous user behaviors using the CMU-CERT insider threat dataset.

## 🎯 Project Overview

The system detects insider threats by:
1. **Processing** raw CERT logs into user behavioral time-series
2. **Building** similarity graphs between users based on behavioral patterns
3. **Training** an STGNN to predict normal user behaviors
4. **Detecting** anomalies using prediction residuals

## 🏗️ Architecture

### Data Flow
```
Raw CERT Logs → User Features → Time-Series Tensor → Graph Construction → STGNN Training → Anomaly Detection
```

### Model Components
- **Temporal Modeling**: GRU for learning time-series patterns
- **Spatial Modeling**: Graph Convolution for user relationships
- **Node Embeddings**: Learnable user representations
- **Anomaly Scoring**: Prediction residuals as anomaly indicators

## 📊 Dataset

- **Source**: CMU-CERT insider threat dataset
- **Users**: 1000 most active users
- **Features**: Device usage, logon events
- **Time Range**: Daily aggregation over multiple months
- **Format**: Time-series tensor (T, N, F)

## 🚀 Quick Start

### Prerequisites
```bash
pip install torch numpy pandas scikit-learn tqdm
```

### Fast Demo (5 minutes)
```bash
# Run the fast pipeline
python main_fast.py

# View results
python view_results.py
```

### Complete Pipeline (10-15 minutes)
```bash
python main.py
```

### Expected Output
```
Loading processed tensor from data/processed/user_features_tk1000_aggD_X.npy
Building similarity graph...
Epoch 1/10: 100%|██████████████████████████████| 43/43 [00:01<00:00, 25.97it/s]
Epoch 1 | Train Loss: 0.0568 | Val Loss: 0.0095
✅ Saved best model.
...
Training finished.
Anomaly Detection Results:
Threshold (95th percentile): 0.0027
Number of anomalies detected: 4
Total samples: 74
Anomaly rate: 0.054
```

### View Results Without Running
If you want to see the results without executing the code:
- **`RESULTS.md`**: Complete terminal output and analysis
- **`DEMO_RESULTS.md`**: Comprehensive demo execution results

## 📁 Project Structure

```
gnn_anomaly_detection/
├── main.py                 # Main execution script
├── demo.py                 # Comprehensive demo with visualizations
├── requirements.txt        # Dependencies
├── README.md              # This file
├── data/
│   ├── cert1/             # Raw CERT dataset
│   └── ExtractedData/     # Preprocessed user features
└── src/
    ├── data_loader.py     # Data loading and preprocessing
    ├── graph_builder.py   # User similarity graph construction
    ├── model.py           # STGNN architecture
    ├── train_eval.py      # Training and evaluation
    └── utils.py           # Utility functions
```

## 🔧 Key Features

### 1. Data Preprocessing
- Aggregates raw logs into hourly user activity features
- Creates time-series datasets with sliding windows
- Handles missing data and normalization

### 2. Graph Construction
- Builds similarity graphs using Gaussian similarity
- Computes pairwise distances between user profiles
- Creates sparse edge representations

### 3. STGNN Model
- **Encoder**: Linear transformation of input features
- **Node Embeddings**: Learnable user representations
- **GRU**: Temporal modeling of user behavior sequences
- **GCN**: Spatial modeling of user relationships
- **Decoder**: Output prediction layer

### 4. Anomaly Detection
- Uses prediction residuals as anomaly scores
- Applies 95th percentile threshold for classification
- Provides detailed statistics and visualizations

## 📈 Performance

The model achieves:
- **Training Loss**: ~0.044 (MSE)
- **Validation Loss**: ~0.0095 (MSE)
- **Anomaly Detection**: 5.4% anomaly rate on test set
- **Efficiency**: Fast training and inference

## 🎓 Educational Value

This project demonstrates:
- **Graph Neural Networks**: Spatial relationship modeling
- **Time-Series Analysis**: Temporal pattern recognition
- **Anomaly Detection**: Unsupervised learning approaches
- **Real-World Data**: Practical cybersecurity application

## 🔬 Technical Details

### Model Architecture
```python
class STGNN(nn.Module):
    def __init__(self, num_nodes, input_dim, hidden_dim):
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.node_emb = NodeEmbedding(num_nodes, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.gcn = SimpleGCN(hidden_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, input_dim)
```

### Training Process
1. **Forward Pass**: Encode → Add embeddings → GRU → GCN → Decode
2. **Loss Computation**: MSE between predictions and targets
3. **Backpropagation**: Adam optimizer with learning rate 1e-3
4. **Model Selection**: Best validation loss checkpointing

## 🎯 Demo for Professor

Run the comprehensive demo:
```bash
python demo.py
```

This will:
- Load and analyze the dataset
- Train the STGNN model
- Detect anomalies
- Generate visualizations
- Provide detailed statistics

## 📝 Files Generated

- `best_model.pt`: Trained model weights
- `anomaly_detection_results.png`: Visualization plots
- `data/processed/`: Cached preprocessed data
- `RESULTS.md`: Complete execution results
- `DEMO_RESULTS.md`: Comprehensive demo output

## 🤝 Contributing

This is a demonstration project for educational purposes. The code is designed to be:
- **Readable**: Clear structure and comments
- **Modular**: Separate components for different tasks
- **Extensible**: Easy to modify and enhance
- **Educational**: Demonstrates key ML concepts

## 📚 References

- CMU-CERT Insider Threat Dataset
- Graph Neural Networks for Anomaly Detection
- Spatio-Temporal Deep Learning
- Cybersecurity Applications of ML