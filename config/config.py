"""
Configuration file for Mini AlphaFold RL Drug Discovery
Optimized for hackathon constraints
"""

import torch
from dataclasses import dataclass
from typing import List, Dict

@dataclass
class ModelConfig:
    """Model architecture configuration"""
    # Pre-trained protein encoder
    protein_model_name: str = "facebook/esm2_t12_35M_UR50D"
    protein_embed_dim: int = 480
    
    # Molecular encoding
    mol_fingerprint_size: int = 256
    mol_embed_dim: int = 128
    
    # RL Agent architecture (keep small for hackathon)
    state_dim: int = 608  # protein_embed + mol_embed
    action_dim: int = 6   # 3D translation + rotation
    hidden_dim: int = 128
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    
    # Training constraints
    max_params: int = 15_000_000  # 15M param limit
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

@dataclass
class TrainingConfig:
    """Training pipeline configuration"""
    # Imitation learning phase
    imitation_epochs: int = 50
    imitation_batch_size: int = 32
    
    # RL fine-tuning phase  
    rl_episodes: int = 200
    max_episode_steps: int = 20
    gamma: float = 0.99  # Discount factor
    
    # Curriculum learning
    difficulty_levels: List[str] = None
    
    def __post_init__(self):
        if self.difficulty_levels is None:
            self.difficulty_levels = [
                "rigid_docking",      # Level 1: Fixed conformations
                "flexible_ligand",    # Level 2: Ligand flexibility
                "pocket_flexibility"  # Level 3: Pocket adaptation
            ]

@dataclass
class DataConfig:
    """Dataset configuration"""
    # Target proteins (focus on 2-3 well-studied targets)
    target_proteins: List[str] = None
    
    # Data sources
    pdb_data_path: str = "./data/pdb_structures/"
    chembl_data_path: str = "./data/chembl_compounds/"
    binding_data_path: str = "./data/binding_affinities/"
    
    # Dataset sizes (keep manageable for hackathon)
    max_proteins: int = 5
    max_ligands_per_protein: int = 100
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    
    def __post_init__(self):
        if self.target_proteins is None:
            self.target_proteins = [
                "1hsg",  # HIV protease - well studied
                "1h1w",  # CDK2 kinase - drug target
                "1hvh"   # HIV protease variant
            ]

@dataclass
class EnvironmentConfig:
    """Docking environment configuration"""
    # Scoring components
    geometric_weight: float = 0.4
    affinity_weight: float = 0.3
    interaction_weight: float = 0.2
    penalty_weight: float = 0.1
    
    # Physical constraints
    max_translation: float = 5.0  # Angstroms
    max_rotation: float = 3.14159  # Radians
    clash_threshold: float = 2.0  # Angstroms
    
    # Environment dynamics
    action_scale: float = 0.5
    reward_scale: float = 1.0
    
    # Reference data
    use_crystal_references: bool = True
    similarity_threshold: float = 2.0  # RMSD threshold

@dataclass
class DemoConfig:
    """Demo interface configuration"""
    # Streamlit app
    app_title: str = "🧬💊 Mini AlphaFold RL Drug Discovery"
    app_description: str = "Reinforcement Learning for Molecular Docking"
    
    # Visualization
    mol_viewer_height: int = 400
    plot_height: int = 300
    animation_delay: float = 0.1
    
    # Demo molecules (for quick testing)
    demo_proteins: Dict[str, str] = None
    demo_ligands: Dict[str, str] = None
    
    def __post_init__(self):
        if self.demo_proteins is None:
            self.demo_proteins = {
                "HIV Protease": "1hsg",
                "CDK2 Kinase": "1h1w"
            }
        
        if self.demo_ligands is None:
            self.demo_ligands = {
                "Indinavir (HIV drug)": "CC(C)(C)NC(=O)[C@H]1CN(CC2=CC=CC=C2)C[C@H]1O",
                "Roscovitine (CDK2 inhibitor)": "CC1=C2C(=NC(=N1)NCCC(C)C)N(C(=N2)[C@H]3CCCO3)C",
                "Caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
            }

# Global configuration instance
class Config:
    """Main configuration class"""
    
    def __init__(self):
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.data = DataConfig()
        self.environment = EnvironmentConfig()
        self.demo = DemoConfig()
        
        # Validate configuration
        self._validate()
    
    def _validate(self):
        """Validate configuration consistency"""
        # Check parameter budget
        estimated_params = (
            self.model.state_dim * self.model.hidden_dim +  # First layer
            self.model.hidden_dim * self.model.hidden_dim + # Hidden layer
            self.model.hidden_dim * self.model.action_dim +  # Actor output
            self.model.hidden_dim * 1  # Critic output
        ) * 2  # Actor + Critic
        
        if estimated_params > self.model.max_params:
            print(f" Warning: Estimated params ({estimated_params:,}) > limit ({self.model.max_params:,})")
        
        # Check data splits
        total_split = self.data.train_split + self.data.val_split + self.data.test_split
        if abs(total_split - 1.0) > 1e-6:
            raise ValueError(f"Data splits must sum to 1.0, got {total_split}")
    
    def save(self, path: str):
        """Save configuration to file"""
        import json
        from dataclasses import asdict
        
        config_dict = {
            'model': asdict(self.model),
            'training': asdict(self.training),
            'data': asdict(self.data),
            'environment': asdict(self.environment),
            'demo': asdict(self.demo)
        }
        
        with open(path, 'w') as f:
            json.dump(config_dict, f, indent=2)
    
    @classmethod
    def load(cls, path: str):
        """Load configuration from file"""
        import json
        
        with open(path, 'r') as f:
            config_dict = json.load(f)
        
        config = cls()
        # Update with loaded values
        for section, values in config_dict.items():
            section_config = getattr(config, section)
            for key, value in values.items():
                setattr(section_config, key, value)
        
        return config

# Create global config instance
config = Config()

# Quick access to common configurations
MODEL_CONFIG = config.model
TRAINING_CONFIG = config.training
DATA_CONFIG = config.data
ENV_CONFIG = config.environment
DEMO_CONFIG = config.demo

if __name__ == "__main__":
    print(" Mini AlphaFold RL Configuration")
    print(f"Device: {MODEL_CONFIG.device}")
    print(f"Max Parameters: {MODEL_CONFIG.max_params:,}")
    print(f"Target Proteins: {DATA_CONFIG.target_proteins}")
    print(f"Estimated Model Size: ~{MODEL_CONFIG.state_dim * MODEL_CONFIG.hidden_dim * 4:,} parameters")
    print(" Configuration validated!")