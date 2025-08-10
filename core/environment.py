"""
Molecular Docking Environment for RL Training
Simplified but realistic docking simulation optimized for hackathon
"""

import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Tuple, Optional, List, Any
from dataclasses import dataclass
import json
import os

@dataclass
class MolecularComplex:
    """Data structure for protein-ligand complex"""
    protein_sequence: str
    ligand_smiles: str
    pocket_residues: Optional[List[int]] = None
    reference_pose: Optional[np.ndarray] = None
    reference_affinity: Optional[float] = None
    binding_site_center: Optional[np.ndarray] = None

class DockingScorer:
    """
    Simplified docking scoring function
    Combines geometric, energetic, and learned components
    """
    
    def __init__(self, scoring_weights: Dict[str, float] = None):
        if scoring_weights is None:
            self.weights = {
                'geometric': 0.3,
                'affinity': 0.3,
                'interaction': 0.2,
                'penalty': 0.2
            }
        else:
            self.weights = scoring_weights
        
        # Load reference binding data (simplified)
        self.reference_database = self._load_reference_data()
    
    def _load_reference_data(self) -> Dict[str, Dict]:
        """Load reference binding poses and affinities"""
        # In a real implementation, this would load from PDBBind database
        # For hackathon, using simplified mock data
        return {
            "1hsg_indinavir": {
                "pose": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                "affinity": 8.5,  # pKd
                "interactions": ["H-bond", "hydrophobic", "van_der_waals"]
            },
            "1h1w_roscovitine": {
                "pose": np.array([1.2, -0.5, 2.1, 0.3, -0.2, 0.8]),
                "affinity": 6.8,
                "interactions": ["H-bond", "pi-stacking"]
            }
        }
    
    def calculate_geometric_score(self, current_pose: np.ndarray, 
                                 reference_pose: Optional[np.ndarray] = None) -> float:
        """Calculate geometric complementarity score"""
        if reference_pose is None:
            # Default scoring based on distance from binding site center
            distance_from_center = np.linalg.norm(current_pose[:3])
            geometric_score = np.exp(-distance_from_center / 5.0)  # Gaussian falloff
        else:
            # RMSD-based scoring against reference
            rmsd = np.sqrt(np.mean((current_pose - reference_pose) ** 2))
            geometric_score = np.exp(-rmsd / 2.0)  # Lower RMSD = higher score
        
        return geometric_score
    
    def calculate_affinity_score(self, protein_features: torch.Tensor, 
                               ligand_features: torch.Tensor, 
                               pose: np.ndarray) -> float:
        """Estimate binding affinity using simplified ML model"""
        # Simplified affinity prediction (in real implementation, use trained model)
        
        # Distance-based affinity approximation
        distance = np.linalg.norm(pose[:3])
        
        # Mock features interaction (simplified)
        protein_norm = torch.norm(protein_features).item()
        ligand_norm = torch.norm(ligand_features).item()
        feature_interaction = protein_norm * ligand_norm / 1000.0
        
        # Combine distance and feature interaction
        affinity_score = feature_interaction * np.exp(-distance / 3.0)
        
        # Normalize to [0, 1] range
        affinity_score = np.clip(affinity_score / 10.0, 0, 1)
        
        return affinity_score
    
    def calculate_interaction_score(self, pose: np.ndarray) -> float:
        """Calculate molecular interaction score"""
        # Simplified interaction scoring
        # In reality, this would analyze H-bonds, hydrophobic contacts, etc.
        
        # Favor poses closer to binding site
        distance = np.linalg.norm(pose[:3])
        proximity_score = np.exp(-distance / 4.0)
        
        # Penalize extreme orientations
        rotation_magnitude = np.linalg.norm(pose[3:])
        orientation_score = np.exp(-rotation_magnitude / np.pi)
        
        interaction_score = 0.6 * proximity_score + 0.4 * orientation_score
        return interaction_score
    
    def calculate_penalty_score(self, pose: np.ndarray, 
                              bounds: Dict[str, float]) -> float:
        """Calculate penalty for constraint violations"""
        penalty = 0.0
        
        # Translation bounds penalty
        for i, coord in enumerate(pose[:3]):
            if abs(coord) > bounds.get('max_translation', 10.0):
                penalty += (abs(coord) - bounds['max_translation']) ** 2
        
        # Rotation bounds penalty
        for i, angle in enumerate(pose[3:]):
            if abs(angle) > bounds.get('max_rotation', np.pi):
                penalty += (abs(angle) - bounds['max_rotation']) ** 2
        
        # Convert penalty to score (lower penalty = higher score)
        penalty_score = np.exp(-penalty)
        return penalty_score
    
    def score_pose(self, current_pose: np.ndarray, 
                  protein_features: torch.Tensor,
                  ligand_features: torch.Tensor,
                  reference_pose: Optional[np.ndarray] = None,
                  bounds: Dict[str, float] = None) -> Dict[str, float]:
        """
        Comprehensive pose scoring
        
        Returns:
            Dictionary with individual scores and total score
        """
        if bounds is None:
            bounds = {'max_translation': 10.0, 'max_rotation': np.pi}
        
        # Calculate individual score components
        geometric = self.calculate_geometric_score(current_pose, reference_pose)
        affinity = self.calculate_affinity_score(protein_features, ligand_features, current_pose)
        interaction = self.calculate_interaction_score(current_pose)
        penalty = self.calculate_penalty_score(current_pose, bounds)
        
        # Weighted total score
        total_score = (
            self.weights['geometric'] * geometric +
            self.weights['affinity'] * affinity +
            self.weights['interaction'] * interaction +
            self.weights['penalty'] * penalty
        )
        
        return {
            'geometric': geometric,
            'affinity': affinity,
            'interaction': interaction,
            'penalty': penalty,
            'total': total_score
        }

class DockingEnvironment(gym.Env):
    """
    OpenAI Gym environment for molecular docking optimization
    """
    
    def __init__(self, config, state_encoder=None):
        super().__init__()
        
        self.config = config
        self.state_encoder = state_encoder
        self.scorer = DockingScorer()
        
        # Environment parameters
        self.max_steps = config.training.max_episode_steps
        self.action_scale = config.environment.action_scale
        
        # Action space: [dx, dy, dz, drx, dry, drz]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(config.model.action_dim,),
            dtype=np.float32
        )
        
        # State space (will be encoded by state_encoder)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(config.model.state_dim,),
            dtype=np.float32
        )
        
        # Episode tracking
        self.current_complex = None
        self.current_pose = None
        self.step_count = 0
        self.episode_rewards = []
        self.best_score = -np.inf
        self.best_pose = None
        
        # Load training complexes
        self.training_complexes = self._load_training_complexes()
        
        print(f"🎮 Docking Environment initialized")
        print(f"   Action space: {self.action_space}")
        print(f"   Max steps: {self.max_steps}")
        print(f"   Training complexes: {len(self.training_complexes)}")
    
    def _load_training_complexes(self) -> List[MolecularComplex]:
        """Load training protein-ligand complexes"""
        complexes = []
        
        # Add known complexes (simplified for hackathon)
        known_complexes = [
            {
                "name": "HIV Protease - Indinavir",
                "protein": "PQITLWQRPLVTIKIGGQLKEALLDTGADDTVLEEMSLPGRWKPKMIGGIGGFIKVRQYDQILIEICGHKAIGTVLVGPTPVNIIGRNLLTQIGCTLNF",
                "ligand": "CC(C)(C)NC(=O)[C@H]1CN(CC2=CC=CC=C2)C[C@H]1O",
                "pocket_residues": [25, 27, 29, 47, 48, 50, 82, 84],
                "reference_pose": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                "affinity": 8.5
            },
            {
                "name": "CDK2 - Roscovitine",
                "protein": "MENFQKVEKIGEGTYGVVYKARNKLTGEVVALKKIRLDTETEGVPSTAIREISLLKELKDDNIVRLYDIVHSDAHKLYLVFEFLDLDLKRYMEGIPKDQPLGADIVKKFMMQLCKGIAYCHSHRILHRDLKPQNLLINTEGAIKLADFGLARAFGVPVRTYTHEVVTLWYRAPEILLGCKYYSTAVDIWSLGCIFAEMVTRRALFPGDSEIDQLFRIFRTLGTPDEVVWPGVTSMPDYKPSFPKWARQDFSKVVPPLDEDGRSLLSQMLHYDPNKRISAKAALAHPFFQDVTKPVPHLRL",
                "ligand": "CC1=C2C(=NC(=N1)NCCC(C)C)N(C(=N2)[C@H]3CCCO3)C",
                "pocket_residues": [10, 12, 14, 33, 80, 83, 145],
                "reference_pose": np.array([1.2, -0.5, 2.1, 0.3, -0.2, 0.8]),
                "affinity": 6.8
            }
        ]
        
        for complex_data in known_complexes:
            complex_obj = MolecularComplex(
                protein_sequence=complex_data["protein"],
                ligand_smiles=complex_data["ligand"],
                pocket_residues=complex_data["pocket_residues"],
                reference_pose=complex_data["reference_pose"],
                reference_affinity=complex_data["affinity"],
                binding_site_center=complex_data["reference_pose"][:3]
            )
            complexes.append(complex_obj)
        
        return complexes
    
    def reset(self, seed: Optional[int] = None, 
              options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """
        Reset environment for new episode
        
        Returns:
            Initial state and info dictionary
        """
        super().reset(seed=seed)
        
        # Select random complex for this episode
        self.current_complex = np.random.choice(self.training_complexes)
        
        # Initialize random pose near binding site
        if self.current_complex.binding_site_center is not None:
            center = self.current_complex.binding_site_center
            # Add random perturbation around binding site
            random_offset = np.random.normal(0, 2.0, 3)
            initial_translation = center + random_offset
        else:
            initial_translation = np.random.uniform(-5, 5, 3)
        
        initial_rotation = np.random.uniform(-0.5, 0.5, 3)
        self.current_pose = np.concatenate([initial_translation, initial_rotation])
        
        # Reset episode tracking
        self.step_count = 0
        self.episode_rewards = []
        self.best_score = -np.inf
        self.best_pose = self.current_pose.copy()
        
        # Get initial state
        state = self._get_state()
        
        info = {
            'complex_name': f"{self.current_complex.protein_sequence[:10]}...",
            'initial_pose': self.current_pose.copy(),
            'binding_site_center': self.current_complex.binding_site_center
        }
        
        return state, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute action and return new state, reward, done, truncated, info
        
        Args:
            action: 6D action vector [dx, dy, dz, drx, dry, drz]
            
        Returns:
            Tuple of (next_state, reward, terminated, truncated, info)
        """
        # Apply action to current pose
        scaled_action = action * self.action_scale
        self.current_pose += scaled_action
        
        # Calculate reward
        reward, reward_components = self._calculate_reward()
        
        # Update episode tracking
        self.step_count += 1
        self.episode_rewards.append(reward)
        
        # Track best pose in episode
        if reward > self.best_score:
            self.best_score = reward
            self.best_pose = self.current_pose.copy()
        
        # Check termination conditions
        terminated = self._check_termination()
        truncated = self.step_count >= self.max_steps
        
        # Get new state
        next_state = self._get_state()
        
        # Info dictionary
        info = {
            'reward_components': reward_components,
            'step_count': self.step_count,
            'current_pose': self.current_pose.copy(),
            'best_score': self.best_score,
            'episode_length': self.step_count if (terminated or truncated) else None
        }
        
        return next_state, reward, terminated, truncated, info
    
    def _get_state(self) -> np.ndarray:
        """Get current state representation"""
        if self.state_encoder is None:
            # Fallback: simple concatenation of features
            state = np.concatenate([
                self.current_pose,  # Current pose
                [len(self.current_complex.protein_sequence)],  # Protein size
                [len(self.current_complex.ligand_smiles)],     # Ligand size
                self.current_complex.binding_site_center or [0, 0, 0],  # Binding site
                [self.step_count / self.max_steps]  # Progress
            ])
            # Pad to match expected state dimension
            if len(state) < self.observation_space.shape[0]:
                padding = np.zeros(self.observation_space.shape[0] - len(state))
                state = np.concatenate([state, padding])
            return state[:self.observation_space.shape[0]]
        else:
            # Use proper state encoder
            state_tensor = self.state_encoder(
                protein_sequence=self.current_complex.protein_sequence,
                ligand_smiles=self.current_complex.ligand_smiles,
                current_pose=self.current_pose,
                pocket_residues=self.current_complex.pocket_residues
            )
            return state_tensor.detach().numpy()
    
    def _calculate_reward(self) -> Tuple[float, Dict[str, float]]:
        """Calculate reward for current pose"""
        # Get dummy protein and ligand features for scoring
        # In real implementation, these would come from state encoder
        protein_features = torch.randn(self.config.model.protein_embed_dim)
        ligand_features = torch.randn(self.config.model.mol_embed_dim)
        
        # Score current pose
        scores = self.scorer.score_pose(
            current_pose=self.current_pose,
            protein_features=protein_features,
            ligand_features=ligand_features,
            reference_pose=self.current_complex.reference_pose
        )
        
        # Base reward from total score
        reward = scores['total']
        
        # Add bonus for improvement
        if hasattr(self, '_previous_score'):
            improvement = scores['total'] - self._previous_score
            reward += 0.1 * improvement  # Small bonus for improvement
        
        self._previous_score = scores['total']
        
        # Add step penalty to encourage efficiency
        step_penalty = -0.01 * (self.step_count / self.max_steps)
        reward += step_penalty
        
        # Success bonus for good docking
        if scores['total'] > 0.8:
            reward += 1.0  # Big bonus for successful docking
        
        return reward, scores
    
    def _check_termination(self) -> bool:
        """Check if episode should terminate early"""
        # Terminate if very good docking achieved
        if self.best_score > 0.9:
            return True
        
        # Terminate if pose goes too far from binding site
        if self.current_complex.binding_site_center is not None:
            distance = np.linalg.norm(
                self.current_pose[:3] - self.current_complex.binding_site_center
            )
            if distance > 15.0:  # Too far from binding site
                return True
        
        return False
    
    def render(self, mode: str = 'human') -> Optional[np.ndarray]:
        """Render environment (simplified for hackathon)"""
        if mode == 'human':
            print(f"Step {self.step_count}: Pose {self.current_pose}, Score {self.best_score:.3f}")
        
        return None
    
    def get_episode_stats(self) -> Dict[str, Any]:
        """Get statistics for completed episode"""
        return {
            'total_steps': self.step_count,
            'total_reward': sum(self.episode_rewards),
            'average_reward': np.mean(self.episode_rewards) if self.episode_rewards else 0,
            'best_score': self.best_score,
            'best_pose': self.best_pose.copy() if self.best_pose is not None else None,
            'success': self.best_score > 0.8
        }

# Test function
def test_environment():
    """Test docking environment"""
    print(" Testing Docking Environment...")
    
    from config.config import config
    
    # Create environment
    env = DockingEnvironment(config)
    
    # Test reset
    state, info = env.reset()
    print(f"Initial state shape: {state.shape}")
    print(f"Initial info: {info}")
    
    # Test episode
    total_reward = 0
    for step in range(10):
        action = env.action_space.sample()
        next_state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        print(f"Step {step}: reward={reward:.3f}, terminated={terminated}")
        
        if terminated or truncated:
            break
    
    # Get episode statistics
    stats = env.get_episode_stats()
    print(f"Episode stats: {stats}")
    
    print(" Environment test completed!")

if __name__ == "__main__":
    test_environment()