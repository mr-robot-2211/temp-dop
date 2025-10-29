"""
Configuration management for the GNN Anomaly Detection Pipeline
Centralized configuration for all components
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional
import json
from pathlib import Path

@dataclass
class DataConfig:
    """Data processing configuration"""
    # Dataset parameters
    top_k_users: int = 1000
    time_agg: str = 'D'  # 'H' for hourly, 'D' for daily
    window_size: int = 10
    horizon: int = 1
    
    # Feature engineering
    use_complex_features: bool = True
    context_window_size: int = 24
    max_context_users: int = 1000
    
    # Data paths
    raw_data_dir: str = "data/cert1"
    processed_data_dir: str = "data/processed"
    extracted_data_dir: str = "data/ExtractedData"

@dataclass
class ModelConfig:
    """Model architecture configuration"""
    # STGNN parameters
    stgnn_hidden_dim: int = 64
    stgnn_num_layers: int = 1
    stgnn_dropout: float = 0.1
    
    # Training parameters
    batch_size: int = 8
    learning_rate: float = 1e-3
    num_epochs: int = 10
    early_stopping_patience: int = 5
    window_size: int = 10
    horizon: int = 1
    
    # Contrastive learning parameters
    contrastive_embedding_dim: int = 128
    contrastive_temperature: float = 0.1
    contrastive_batch_size: int = 64
    contrastive_epochs: int = 10
    
    # Clustering parameters
    n_clusters: int = 100
    clustering_random_state: int = 42
    
    # Model saving
    save_models: bool = True

@dataclass
class FusionConfig:
    """Score fusion configuration"""
    # Fusion methods
    fusion_method: str = "weighted"  # "weighted", "meta", "ensemble"
    fusion_alpha: float = 0.6  # Weight for graph vs context scores
    
    # Meta-learning parameters
    meta_learning_rate: float = 1e-3
    meta_max_iter: int = 1000
    
    # Ensemble parameters
    ensemble_methods: list = None
    
    def __post_init__(self):
        if self.ensemble_methods is None:
            self.ensemble_methods = ["weighted", "meta"]

@dataclass
class ExperimentConfig:
    """Experiment configuration"""
    # Experiment tracking
    experiment_name: str = "gnn_anomaly_detection"
    results_dir: str = "results"
    save_models: bool = True
    save_embeddings: bool = True
    
    # Evaluation parameters
    anomaly_threshold_percentile: float = 0.95
    evaluation_metrics: list = None
    
    def __post_init__(self):
        if self.evaluation_metrics is None:
            self.evaluation_metrics = ["auc", "precision", "recall", "f1"]

@dataclass
class PipelineConfig:
    """Complete pipeline configuration"""
    data: DataConfig = None
    model: ModelConfig = None
    fusion: FusionConfig = None
    experiment: ExperimentConfig = None
    
    def __post_init__(self):
        if self.data is None:
            self.data = DataConfig()
        if self.model is None:
            self.model = ModelConfig()
        if self.fusion is None:
            self.fusion = FusionConfig()
        if self.experiment is None:
            self.experiment = ExperimentConfig()
    
    @classmethod
    def from_file(cls, config_path: str) -> 'PipelineConfig':
        """Load configuration from JSON file"""
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        
        # Create nested configs
        data_config = DataConfig(**config_dict.get('data', {}))
        model_config = ModelConfig(**config_dict.get('model', {}))
        fusion_config = FusionConfig(**config_dict.get('fusion', {}))
        experiment_config = ExperimentConfig(**config_dict.get('experiment', {}))
        
        return cls(
            data=data_config,
            model=model_config,
            fusion=fusion_config,
            experiment=experiment_config
        )
    
    def to_file(self, config_path: str):
        """Save configuration to JSON file"""
        config_dict = {
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'fusion': self.fusion.__dict__,
            'experiment': self.experiment.__dict__
        }
        
        with open(config_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
    
    def get_results_dir(self) -> Path:
        """Get results directory with timestamp"""
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return Path(self.experiment.results_dir) / f"{self.experiment.experiment_name}_{timestamp}"

# Default configuration
DEFAULT_CONFIG = PipelineConfig()

# Configuration presets for different use cases
FAST_CONFIG = PipelineConfig(
    data=DataConfig(
        top_k_users=500,
        use_complex_features=False,
        max_context_users=100
    ),
    model=ModelConfig(
        stgnn_hidden_dim=32,
        num_epochs=5,
        batch_size=16
    ),
    experiment=ExperimentConfig(
        experiment_name="gnn_anomaly_detection_fast"
    )
)

PUBLICATION_CONFIG = PipelineConfig(
    data=DataConfig(
        top_k_users=1000,
        use_complex_features=True,
        max_context_users=1000
    ),
    model=ModelConfig(
        stgnn_hidden_dim=64,
        num_epochs=15,
        batch_size=8
    ),
    fusion=FusionConfig(
        fusion_method="ensemble",
        fusion_alpha=0.6
    ),
    experiment=ExperimentConfig(
        experiment_name="gnn_anomaly_detection_publication"
    )
)
