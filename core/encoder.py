"""
Protein and Ligand Encoders for Mini AlphaFold RL
Optimized for hackathon constraints with pre-trained models
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple
from transformers import EsmModel, EsmTokenizer
import warnings
warnings.filterwarnings('ignore')

class ProteinEncoder(nn.Module):
    """
    Protein encoder using pre-trained ESM-2 model
    Focuses on binding pocket representation
    """
    
    def __init__(self, model_name: str = "facebook/esm2_t12_35M_UR50D", 
                 output_dim: int = 480, freeze_encoder: bool = True):
        super().__init__()
        
        print(f"🧬 Loading protein encoder: {model_name}")
        
        # Load pre-trained ESM-2 model
        self.tokenizer = EsmTokenizer.from_pretrained(model_name)
        self.esm_model = EsmModel.from_pretrained(model_name)
        
        # Freeze pre-trained weights to save compute
        if freeze_encoder:
            for param in self.esm_model.parameters():
                param.requires_grad = False
            print("❄️  ESM-2 weights frozen")
        
        self.output_dim = output_dim
        self.max_length = 512  # ESM-2 limit
        
        # Pocket-specific attention layer (learnable)
        self.pocket_attention = nn.MultiheadAttention(
            embed_dim=output_dim,
            num_heads=8,
            batch_first=True
        )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.LayerNorm(output_dim),
            nn.Linear(output_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
    
    def forward(self, protein_sequence: str, pocket_residue_indices: Optional[List[int]] = None) -> torch.Tensor:
        """
        Encode protein sequence with focus on binding pocket
        
        Args:
            protein_sequence: Amino acid sequence
            pocket_residue_indices: Indices of pocket residues (if known)
            
        Returns:
            Protein embedding tensor
        """
        # Tokenize sequence
        if len(protein_sequence) > self.max_length - 2:  # Account for special tokens
            protein_sequence = protein_sequence[:self.max_length - 2]
            print(f"Protein truncated to {len(protein_sequence)} residues")
        
        tokens = self.tokenizer(
            protein_sequence,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=self.max_length
        )
        
        # Get ESM-2 embeddings
        with torch.no_grad():
            outputs = self.esm_model(**tokens)
            sequence_embeddings = outputs.last_hidden_state  # [1, seq_len, embed_dim]
        
        # Focus on pocket residues if provided
        if pocket_residue_indices is not None:
            # Extract pocket residue embeddings
            pocket_indices = torch.tensor(pocket_residue_indices) + 1  # Account for CLS token
            pocket_indices = pocket_indices[pocket_indices < sequence_embeddings.size(1)]
            
            if len(pocket_indices) > 0:
                pocket_embeddings = sequence_embeddings[:, pocket_indices, :]
                
                # Apply attention to pocket residues
                attended_embeddings, _ = self.pocket_attention(
                    pocket_embeddings, pocket_embeddings, pocket_embeddings
                )
                
                # Pool pocket representations
                protein_repr = attended_embeddings.mean(dim=1)  # [1, embed_dim]
            else:
                # Fallback to global pooling
                protein_repr = sequence_embeddings.mean(dim=1)
        else:
            # Global average pooling (excluding special tokens)
            protein_repr = sequence_embeddings[:, 1:-1, :].mean(dim=1)  # [1, embed_dim]
        
        # Final projection
        output = self.output_proj(protein_repr)
        
        return output.squeeze(0)  # [embed_dim]

class LigandEncoder(nn.Module):
    """
    Ligand encoder using molecular fingerprints and 3D coordinates
    Lightweight and fast for hackathon constraints
    """
    
    def __init__(self, fingerprint_size: int = 256, coord_dim: int = 3, 
                 output_dim: int = 128):
        super().__init__()
        
        self.fingerprint_size = fingerprint_size
        self.coord_dim = coord_dim
        self.output_dim = output_dim
        
        # Molecular fingerprint encoder
        self.fingerprint_encoder = nn.Sequential(
            nn.Linear(fingerprint_size, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64)
        )
        
        # 3D coordinate encoder (center of mass)
        self.coord_encoder = nn.Sequential(
            nn.Linear(coord_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32)
        )
        
        # Orientation encoder (quaternion)
        self.orientation_encoder = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 16)
        )
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(64 + 32 + 16, output_dim),
            nn.ReLU(),
            nn.LayerNorm(output_dim)
        )
    
    def forward(self, smiles: str, coordinates: Optional[np.ndarray] = None, 
                orientation: Optional[np.ndarray] = None) -> torch.Tensor:
        """
        Encode ligand from SMILES string and optional 3D info
        
        Args:
            smiles: SMILES string representation
            coordinates: 3D center of mass coordinates [x, y, z]
            orientation: Quaternion orientation [w, x, y, z]
            
        Returns:
            Ligand embedding tensor
        """
        # Generate molecular fingerprint
        fingerprint = self._smiles_to_fingerprint(smiles)
        fp_features = self.fingerprint_encoder(fingerprint)
        
        # Encode 3D coordinates (default to origin if not provided)
        if coordinates is None:
            coordinates = np.array([0.0, 0.0, 0.0])
        coord_tensor = torch.tensor(coordinates, dtype=torch.float32)
        coord_features = self.coord_encoder(coord_tensor)
        
        # Encode orientation (default to identity if not provided)
        if orientation is None:
            orientation = np.array([1.0, 0.0, 0.0, 0.0])  # Identity quaternion
        orient_tensor = torch.tensor(orientation, dtype=torch.float32)
        orient_features = self.orientation_encoder(orient_tensor)
        
        # Fuse all features
        combined_features = torch.cat([fp_features, coord_features, orient_features], dim=0)
        output = self.fusion(combined_features)
        
        return output
    
    def _smiles_to_fingerprint(self, smiles: str) -> torch.Tensor:
        """
        Convert SMILES to molecular fingerprint
        Uses RDKit Morgan fingerprints
        """
        try:
            from rdkit import Chem
            from rdkit.Chem import rdMolDescriptors
            
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                print(f"  Invalid SMILES: {smiles}")
                return torch.zeros(self.fingerprint_size)
            
            # Generate Morgan fingerprint (ECFP)
            fingerprint = rdMolDescriptors.GetMorganFingerprintAsBitVect(
                mol, radius=2, nBits=self.fingerprint_size
            )
            
            # Convert to tensor
            fp_array = np.array(list(fingerprint))
            return torch.tensor(fp_array, dtype=torch.float32)
            
        except ImportError:
            print("  RDKit not available, using dummy fingerprint")
            # Dummy fingerprint based on SMILES hash (for testing)
            hash_val = hash(smiles) % (2**32)
            np.random.seed(hash_val)
            dummy_fp = np.random.randint(0, 2, self.fingerprint_size)
            return torch.tensor(dummy_fp, dtype=torch.float32)

class StateEncoder(nn.Module):
    """
    Combined protein-ligand state encoder for RL agent
    Merges protein and ligand representations with pose information
    """
    
    def __init__(self, protein_encoder: ProteinEncoder, ligand_encoder: LigandEncoder,
                 pose_dim: int = 6, output_dim: int = 512):
        super().__init__()
        
        self.protein_encoder = protein_encoder
        self.ligand_encoder = ligand_encoder
        self.pose_dim = pose_dim
        self.output_dim = output_dim
        
        # Pose encoder (translation + rotation)
        self.pose_encoder = nn.Sequential(
            nn.Linear(pose_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32)
        )
        
        # Cross-attention between protein and ligand
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=128,  # Will project to this size
            num_heads=4,
            batch_first=True
        )
        
        # Projection layers
        self.protein_proj = nn.Linear(protein_encoder.output_dim, 128)
        self.ligand_proj = nn.Linear(ligand_encoder.output_dim, 128)
        
        # Final state representation
        self.state_fusion = nn.Sequential(
            nn.Linear(128 + 128 + 32, output_dim),  # protein + ligand + pose
            nn.ReLU(),
            nn.LayerNorm(output_dim),
            nn.Dropout(0.1)
        )
    
    def forward(self, protein_sequence: str, ligand_smiles: str, 
                current_pose: np.ndarray, pocket_residues: Optional[List[int]] = None) -> torch.Tensor:
        """
        Encode complete protein-ligand-pose state
        
        Args:
            protein_sequence: Target protein sequence
            ligand_smiles: Ligand SMILES string
            current_pose: Current pose [tx, ty, tz, rx, ry, rz]
            pocket_residues: Binding pocket residue indices
            
        Returns:
            Combined state representation
        """
        # Encode protein
        protein_features = self.protein_encoder(protein_sequence, pocket_residues)
        protein_projected = self.protein_proj(protein_features).unsqueeze(0)  # [1, 128]
        
        # Encode ligand (extract coordinates and orientation from pose)
        ligand_coords = current_pose[:3]
        ligand_orient = self._rotation_to_quaternion(current_pose[3:])
        ligand_features = self.ligand_encoder(ligand_smiles, ligand_coords, ligand_orient)
        ligand_projected = self.ligand_proj(ligand_features).unsqueeze(0)  # [1, 128]
        
        # Cross-attention between protein and ligand
        attended_ligand, attention_weights = self.cross_attention(
            ligand_projected, protein_projected, protein_projected
        )
        
        # Encode pose
        pose_tensor = torch.tensor(current_pose, dtype=torch.float32)
        pose_features = self.pose_encoder(pose_tensor)
        
        # Combine all features
        combined_state = torch.cat([
            protein_projected.squeeze(0),  # [128]
            attended_ligand.squeeze(0),    # [128]
            pose_features                  # [32]
        ], dim=0)  # [288]
        
        # Final state representation
        state_repr = self.state_fusion(combined_state)
        
        return state_repr
    
    def _rotation_to_quaternion(self, rotation_angles: np.ndarray) -> np.ndarray:
        """Convert Euler angles to quaternion"""
        rx, ry, rz = rotation_angles
        
        # Simplified conversion (for hackathon - not production quality)
        qw = np.cos(rx/2) * np.cos(ry/2) * np.cos(rz/2) + np.sin(rx/2) * np.sin(ry/2) * np.sin(rz/2)
        qx = np.sin(rx/2) * np.cos(ry/2) * np.cos(rz/2) - np.cos(rx/2) * np.sin(ry/2) * np.sin(rz/2)
        qy = np.cos(rx/2) * np.sin(ry/2) * np.cos(rz/2) + np.sin(rx/2) * np.cos(ry/2) * np.sin(rz/2)
        qz = np.cos(rx/2) * np.cos(ry/2) * np.sin(rz/2) - np.sin(rx/2) * np.sin(ry/2) * np.cos(rz/2)
        
        return np.array([qw, qx, qy, qz])

def create_encoders(config) -> Tuple[ProteinEncoder, LigandEncoder, StateEncoder]:
    """
    Factory function to create all encoders
    
    Args:
        config: Configuration object
        
    Returns:
        Tuple of (protein_encoder, ligand_encoder, state_encoder)
    """
    print(" Creating encoders...")
    
    # Create individual encoders
    protein_encoder = ProteinEncoder(
        model_name=config.model.protein_model_name,
        output_dim=config.model.protein_embed_dim,
        freeze_encoder=True
    )
    
    ligand_encoder = LigandEncoder(
        fingerprint_size=config.model.mol_fingerprint_size,
        output_dim=config.model.mol_embed_dim
    )
    
    # Create combined state encoder
    state_encoder = StateEncoder(
        protein_encoder=protein_encoder,
        ligand_encoder=ligand_encoder,
        pose_dim=config.model.action_dim,
        output_dim=config.model.state_dim
    )
    
    print(" Encoders created successfully!")
    return protein_encoder, ligand_encoder, state_encoder

# Test function
def test_encoders():
    """Test encoders with dummy data"""
    print(" Testing encoders...")
    
    from config.config import config
    
    # Test data
    test_protein = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
    test_ligand = "CC(C)(C)NC(=O)C1=CC=CC=C1"
    test_pose = np.array([1.0, 2.0, 3.0, 0.1, 0.2, 0.3])
    test_pocket = [10, 15, 20, 25, 30]
    
    # Create encoders
    protein_enc, ligand_enc, state_enc = create_encoders(config)
    
    # Test protein encoder
    protein_repr = protein_enc(test_protein, test_pocket)
    print(f"Protein representation shape: {protein_repr.shape}")
    
    # Test ligand encoder
    ligand_repr = ligand_enc(test_ligand)
    print(f"Ligand representation shape: {ligand_repr.shape}")
    
    # Test state encoder
    state_repr = state_enc(test_protein, test_ligand, test_pose, test_pocket)
    print(f"State representation shape: {state_repr.shape}")
    
    print(" All encoders working!")

if __name__ == "__main__":
    test_encoders()