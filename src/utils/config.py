"""
Configuration dataclasses for DPA experiments.
"""

from dataclasses import dataclass, field
from typing import List, Optional
import yaml
from pathlib import Path


@dataclass
class DataConfig:
    """Configuration for data generation."""
    n_samples: int = 1000
    d_z: int = 8
    d_cont: int = 15
    d_cat: int = 5
    K_list: List[int] = field(default_factory=lambda: [4] * 5)
    sigma_noise: float = 1.0
    dgp_type: str = 'nonlinear'   # 'nonlinear' (with sin) or 'linear' (without sin)
    
    # GMM parameters
    K_z: int = 3
    cluster_separation: float = 5.0
    cluster_variance: float = 1.0
    mixing_proportions: Optional[List[float]] = field(default_factory=lambda: [0.1, 0.2, 0.7])


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""
    n_permutations: int = 1000  # Number of permutations for hypothesis testing


@dataclass
class ModelConfig:
    """Configuration for model architecture."""
    # Latent dimensions
    d_latent: int = 8
    d_epsilon: int = 64
    
    # Encoder architecture
    encoder_hidden: List[int] = field(default_factory=lambda: [64, 64, 64])
    
    # For split decoder methods (CI-regularized and split-no-CI)
    embed_dim: int = 2  # Embedding dimension for categorical variables
    decoder_cont_hidden: List[int] = field(default_factory=lambda: [64, 64, 64, 64])
    decoder_cat_hidden: List[int] = field(default_factory=lambda: [64, 64])
    
    # For single decoder method (Shen)
    decoder_hidden: List[int] = field(default_factory=lambda: [64, 64, 64, 64])
    
    # Auditor networks (only for CI-regularized)
    q_theta_hidden: List[int] = field(default_factory=lambda: [64, 64])
    q_psi_hidden: List[int] = field(default_factory=lambda: [64, 64, 64, 64])


@dataclass
class TrainingConfig:
    """Configuration for training."""
    # Loss parameters
    beta: float = 1.0
    lambda_cont: float = 0.12
    lambda_cat: float = 0.08
    lambda_cind: float = 0.8
    
    # Training parameters
    m_diversity: int = 100
    batch_size: int = 128
    learning_rate: float = 0.001
    auditor_lr: float = 0.001
    n_epochs: int = 200
    n_auditor_steps: int = 100  # Set to 1 for split-no-CI
    grad_clip: float = 5.0
    
    # Early stopping
    patience: int = 20
    min_delta: float = 0.0001
    
    # Logging
    report_interval: int = 20
    
    # Generation
    n_samples_for_generation: int = 1000
    n_generate_per_sample: int = 1


@dataclass
class ExperimentConfig:
    """Overall experiment configuration."""
    # Method selection: 'ae', 'vae', 'ci_regularized', 'ci_regularized_oracle', 'split_no_ci', 'shen_single'
    method: str = 'ci_regularized'
    
    # Random seed
    seed: int = 42
    
    # Device
    device: str = 'auto'
    
    # Configs
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    # Output directories
    results_dir: Path = field(default_factory=lambda: Path('results'))
    save_models: bool = True
    save_synthetic_data: bool = True,
    save_training_data: bool = False,
    save_test_data: bool = False

    def __post_init__(self):
        """Adjust configuration based on method."""
        if self.method == 'split_no_ci':
            # Disable CI regularization
            self.training.lambda_cind = 0.0
            self.training.n_auditor_steps = 1
            # Renormalize lambda_cont and lambda_cat
            total = self.training.lambda_cont + self.training.lambda_cat
            self.training.lambda_cont = self.training.lambda_cont / total
            self.training.lambda_cat = self.training.lambda_cat / total
        elif self.method == 'shen_single':
            # Single decoder doesn't use CI regularization or categorical embeddings
            self.training.lambda_cind = 0.0
            self.training.lambda_cat = 0.0
            self.training.lambda_cont = 1.0
            self.training.n_auditor_steps = 1
        elif self.method == 'ci_regularized_oracle':
            # Oracle model uses true latent dimension (d_latent = d_z)
            # d_latent will be overridden in run_scenarios.py to match d_z
            # Everything else same as ci_regularized (CI regularization enabled)
            pass
        elif self.method in ['ae', 'vae']:
            # Vanilla AE/VAE don't use CI regularization
            self.training.lambda_cind = 0.0
            self.training.n_auditor_steps = 1
    
    @classmethod
    def from_yaml(cls, yaml_file: Path) -> 'ExperimentConfig':
        """Load configuration from YAML file."""
        with open(yaml_file, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        # Parse nested configs
        data_config = DataConfig(**config_dict.get('data', {}))
        model_config = ModelConfig(**config_dict.get('model', {}))
        training_config = TrainingConfig(**config_dict.get('training', {}))
        evaluation_config = EvaluationConfig(**config_dict.get('evaluation', {}))

        # Parse top-level config
        exp_config = cls(
            method=config_dict.get('method', 'ci_regularized'),
            seed=config_dict.get('seed', 42),
            device=config_dict.get('device', 'auto'),
            data=data_config,
            model=model_config,
            training=training_config,
            evaluation=evaluation_config,
            results_dir=Path(config_dict.get('results_dir', 'results')),
            save_models=config_dict.get('save_models', True),
            save_synthetic_data=config_dict.get('save_synthetic_data', True),
            save_training_data=config_dict.get('save_training_data', False),
            save_test_data=config_dict.get('save_test_data', False)
        )
        
        return exp_config
    
    def to_yaml(self, yaml_file: Path):
        """Save configuration to YAML file."""
        config_dict = {
            'method': self.method,
            'seed': self.seed,
            'device': self.device,
            'results_dir': str(self.results_dir),
            'save_models': self.save_models,
            'save_synthetic_data': self.save_synthetic_data,
            'save_training_data': self.save_training_data,
            'save_test_data': self.save_test_data,
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'training': self.training.__dict__,
            'evaluation': self.evaluation.__dict__
        }
        
        with open(yaml_file, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)
    
    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        return {
            'method': self.method,
            'seed': self.seed,
            'device': self.device,
            'results_dir': str(self.results_dir),
            'save_models': self.save_models,
            'save_synthetic_data': self.save_synthetic_data,
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'training': self.training.__dict__,
            'evaluation': self.evaluation.__dict__
        }