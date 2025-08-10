"""
Dataset management for Mini AlphaFold RL Drug Discovery
Handles protein structures, ligand molecules, and binding data
"""

import os
import json
import pickle
import requests
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ProteinData:
    """Data structure for protein information"""
    pdb_id: str
    sequence: str
    structure_path: Optional[str] = None
    binding_sites: Optional[List[List[int]]] = None
    family: Optional[str] = None
    organism: Optional[str] = None

@dataclass
class LigandData:
    """Data structure for ligand information"""
    molecule_id: str
    smiles: str
    name: Optional[str] = None
    molecular_weight: Optional[float] = None
    drug_likeness: Optional[float] = None
    target_activity: Optional[Dict[str, float]] = None

@dataclass
class BindingData:
    """Data structure for protein-ligand binding information"""
    protein_id: str
    ligand_id: str
    binding_affinity: float  # pKd, pIC50, etc.
    binding_pose: Optional[np.ndarray] = None  # 6D pose
    experimental_structure: Optional[str] = None
    assay_type: Optional[str] = None

class DrugDiscoveryDataset:
    """
    Main dataset class for drug discovery data
    Manages proteins, ligands, and binding interactions
    """
    
    def __init__(self, data_dir: str = "./data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # Initialize data storage
        self.proteins: Dict[str, ProteinData] = {}
        self.ligands: Dict[str, LigandData] = {}
        self.binding_pairs: List[BindingData] = []
        
        # Create subdirectories
        for subdir in ['proteins', 'ligands', 'binding', 'cache']:
            (self.data_dir / subdir).mkdir(exist_ok=True)
        
        logger.info(f"Dataset initialized at {data_dir}")
    
    def add_protein(self, protein_data: ProteinData):
        """Add protein to dataset"""
        self.proteins[protein_data.pdb_id] = protein_data
        logger.info(f"Added protein {protein_data.pdb_id}")
    
    def add_ligand(self, ligand_data: LigandData):
        """Add ligand to dataset"""
        self.ligands[ligand_data.molecule_id] = ligand_data
        logger.info(f"Added ligand {ligand_data.molecule_id}")
    
    def add_binding_pair(self, binding_data: BindingData):
        """Add binding interaction to dataset"""
        if (binding_data.protein_id in self.proteins and 
            binding_data.ligand_id in self.ligands):
            self.binding_pairs.append(binding_data)
            logger.info(f"Added binding pair {binding_data.protein_id}-{binding_data.ligand_id}")
        else:
            logger.warning(f"Protein or ligand not found for binding pair")
    
    def get_protein_ligand_pairs(self, min_affinity: float = 5.0) -> List[Tuple[ProteinData, LigandData, BindingData]]:
        """
        Get protein-ligand pairs with sufficient binding affinity
        
        Args:
            min_affinity: Minimum binding affinity (pKd)
            
        Returns:
            List of (protein, ligand, binding) tuples
        """
        pairs = []
        
        for binding in self.binding_pairs:
            if binding.binding_affinity >= min_affinity:
                protein = self.proteins.get(binding.protein_id)
                ligand = self.ligands.get(binding.ligand_id)
                
                if protein and ligand:
                    pairs.append((protein, ligand, binding))
        
        logger.info(f"Found {len(pairs)} pairs with affinity >= {min_affinity}")
        return pairs
    
    def get_training_data(self, test_split: float = 0.2, val_split: float = 0.1) -> Dict[str, List]:
        """
        Split dataset into train/validation/test sets
        
        Args:
            test_split: Fraction for test set
            val_split: Fraction for validation set
            
        Returns:
            Dictionary with train/val/test splits
        """
        pairs = self.get_protein_ligand_pairs()
        n_pairs = len(pairs)
        
        # Shuffle pairs
        np.random.shuffle(pairs)
        
        # Calculate split indices
        test_idx = int(n_pairs * (1 - test_split))
        val_idx = int(test_idx * (1 - val_split))
        
        # Split data
        train_pairs = pairs[:val_idx]
        val_pairs = pairs[val_idx:test_idx]
        test_pairs = pairs[test_idx:]
        
        logger.info(f"Data split: {len(train_pairs)} train, {len(val_pairs)} val, {len(test_pairs)} test")
        
        return {
            'train': train_pairs,
            'validation': val_pairs,
            'test': test_pairs
        }
    
    def save_dataset(self, filepath: str):
        """Save dataset to file"""
        dataset_dict = {
            'proteins': {pid: self._protein_to_dict(pdata) for pid, pdata in self.proteins.items()},
            'ligands': {lid: self._ligand_to_dict(ldata) for lid, ldata in self.ligands.items()},
            'binding_pairs': [self._binding_to_dict(bdata) for bdata in self.binding_pairs]
        }
        
        with open(filepath, 'w') as f:
            json.dump(dataset_dict, f, indent=2, default=self._json_serializer)
        
        logger.info(f"Dataset saved to {filepath}")
    
    def load_dataset(self, filepath: str):
        """Load dataset from file"""
        with open(filepath, 'r') as f:
            dataset_dict = json.load(f)
        
        # Load proteins
        self.proteins = {
            pid: self._dict_to_protein(pdata) 
            for pid, pdata in dataset_dict['proteins'].items()
        }
        
        # Load ligands
        self.ligands = {
            lid: self._dict_to_ligand(ldata) 
            for lid, ldata in dataset_dict['ligands'].items()
        }
        
        # Load binding pairs
        self.binding_pairs = [
            self._dict_to_binding(bdata) 
            for bdata in dataset_dict['binding_pairs']
        ]
        
        logger.info(f"Dataset loaded from {filepath}")
    
    def _protein_to_dict(self, protein: ProteinData) -> Dict:
        """Convert ProteinData to dictionary"""
        return {
            'pdb_id': protein.pdb_id,
            'sequence': protein.sequence,
            'structure_path': protein.structure_path,
            'binding_sites': protein.binding_sites,
            'family': protein.family,
            'organism': protein.organism
        }
    
    def _dict_to_protein(self, data: Dict) -> ProteinData:
        """Convert dictionary to ProteinData"""
        return ProteinData(**data)
    
    def _ligand_to_dict(self, ligand: LigandData) -> Dict:
        """Convert LigandData to dictionary"""
        return {
            'molecule_id': ligand.molecule_id,
            'smiles': ligand.smiles,
            'name': ligand.name,
            'molecular_weight': ligand.molecular_weight,
            'drug_likeness': ligand.drug_likeness,
            'target_activity': ligand.target_activity
        }
    
    def _dict_to_ligand(self, data: Dict) -> LigandData:
        """Convert dictionary to LigandData"""
        return LigandData(**data)
    
    def _binding_to_dict(self, binding: BindingData) -> Dict:
        """Convert BindingData to dictionary"""
        return {
            'protein_id': binding.protein_id,
            'ligand_id': binding.ligand_id,
            'binding_affinity': binding.binding_affinity,
            'binding_pose': binding.binding_pose.tolist() if binding.binding_pose is not None else None,
            'experimental_structure': binding.experimental_structure,
            'assay_type': binding.assay_type
        }
    
    def _dict_to_binding(self, data: Dict) -> BindingData:
        """Convert dictionary to BindingData"""
        if data['binding_pose'] is not None:
            data['binding_pose'] = np.array(data['binding_pose'])
        return BindingData(**data)
    
    def _json_serializer(self, obj):
        """JSON serializer for numpy arrays"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics"""
        return {
            'num_proteins': len(self.proteins),
            'num_ligands': len(self.ligands),
            'num_binding_pairs': len(self.binding_pairs),
            'protein_families': list(set(p.family for p in self.proteins.values() if p.family)),
            'affinity_stats': {
                'mean': np.mean([b.binding_affinity for b in self.binding_pairs]),
                'std': np.std([b.binding_affinity for b in self.binding_pairs]),
                'min': np.min([b.binding_affinity for b in self.binding_pairs]),
                'max': np.max([b.binding_affinity for b in self.binding_pairs])
            } if self.binding_pairs else None
        }

class PDBDataLoader:
    """
    Loader for PDB protein structures
    Downloads and processes PDB files
    """
    
    def __init__(self, cache_dir: str = "./data/cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.pdb_base_url = "https://files.rcsb.org/download/"
    
    def download_pdb(self, pdb_id: str) -> Optional[str]:
        """
        Download PDB file
        
        Args:
            pdb_id: PDB identifier (e.g., '1hsg')
            
        Returns:
            Path to downloaded PDB file or None if failed
        """
        pdb_id = pdb_id.lower()
        pdb_file = self.cache_dir / f"{pdb_id}.pdb"
        
        # Check if already downloaded
        if pdb_file.exists():
            logger.info(f"PDB {pdb_id} already cached")
            return str(pdb_file)
        
        # Download PDB file
        url = f"{self.pdb_base_url}{pdb_id}.pdb"
        
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            with open(pdb_file, 'w') as f:
                f.write(response.text)
            
            logger.info(f"Downloaded PDB {pdb_id}")
            return str(pdb_file)
            
        except Exception as e:
            logger.error(f"Failed to download PDB {pdb_id}: {e}")
            return None
    
    def parse_pdb_sequence(self, pdb_file: str) -> str:
        """
        Extract amino acid sequence from PDB file
        
        Args:
            pdb_file: Path to PDB file
            
        Returns:
            Amino acid sequence
        """
        sequence = ""
        
        try:
            with open(pdb_file, 'r') as f:
                for line in f:
                    if line.startswith('SEQRES'):
                        # Extract amino acids from SEQRES records
                        parts = line.split()
                        if len(parts) >= 4:
                            sequence += ''.join(parts[4:])
            
            # Convert three-letter codes to one-letter codes
            sequence = self._convert_to_single_letter(sequence)
            
        except Exception as e:
            logger.error(f"Failed to parse PDB sequence: {e}")
        
        return sequence
    
    def _convert_to_single_letter(self, three_letter_sequence: str) -> str:
        """Convert three-letter amino acid codes to single-letter"""
        three_to_one = {
            'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
            'GLU': 'E', 'GLN': 'Q', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
            'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
            'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'
        }
        
        # Split into three-letter codes and convert
        sequence = ""
        for i in range(0, len(three_letter_sequence), 3):
            code = three_letter_sequence[i:i+3].upper()
            sequence += three_to_one.get(code, 'X')  # X for unknown
        
        return sequence

def create_demo_dataset() -> DrugDiscoveryDataset:
    """
    Create a demo dataset with known protein-ligand pairs
    Optimized for hackathon demonstration
    """
    dataset = DrugDiscoveryDataset()
    
    # Add demo proteins
    proteins = [
        ProteinData(
            pdb_id="1hsg",
            sequence="PQITLWQRPLVTIKIGGQLKEALLDTGADDTVLEEMSLPGRWKPKMIGGIGGFIKVRQYDQILIEICGHKAIGTVLVGPTPVNIIGRNLLTQIGCTLNF",
            binding_sites=[[25, 27, 29, 47, 48, 50, 82, 84]],
            family="protease",
            organism="HIV-1"
        ),
        ProteinData(
            pdb_id="1h1w",
            sequence="MENFQKVEKIGEGTYGVVYKARNKLTGEVVALKKIRLDTETEGVPSTAIREISLLKELKDDNIVRLYDIVHSDAHKLYLVFEFLDLDLKRYMEGIPKDQPLGADIVKKFMMQLCKGIAYCHSHRILHRDLKPQNLLINTEGAIKLADFGLARAFGVPVRTYTHEVVTLWYRAPEILLGCKYYSTAVDIWSLGCIFAEMVTRRALFPGDSEIDQLFRIFRTLGTPDEVVWPGVTSMPDYKPSFPKWARQDFSKVVPPLDEDGRSLLSQMLHYDPNKRISAKAALAHPFFQDVTKPVPHLRL",
            binding_sites=[[10, 12, 14, 33, 80, 83, 145]],
            family="kinase",
            organism="Human"
        )
    ]
    
    for protein in proteins:
        dataset.add_protein(protein)
    
    # Add demo ligands
    ligands = [
        LigandData(
            molecule_id="indinavir",
            smiles="CC(C)(C)NC(=O)[C@H]1CN(CC2=CC=CC=C2)C[C@H]1O",
            name="Indinavir",
            molecular_weight=613.79,
            drug_likeness=0.8,
            target_activity={"1hsg": 8.5}
        ),
        LigandData(
            molecule_id="roscovitine",
            smiles="CC1=C2C(=NC(=N1)NCCC(C)C)N(C(=N2)[C@H]3CCCO3)C",
            name="Roscovitine",
            molecular_weight=354.44,
            drug_likeness=0.7,
            target_activity={"1h1w": 6.8}
        ),
        LigandData(
            molecule_id="caffeine",
            smiles="CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
            name="Caffeine",
            molecular_weight=194.19,
            drug_likeness=0.3,
            target_activity={}
        )
    ]
    
    for ligand in ligands:
        dataset.add_ligand(ligand)
    
    # Add binding pairs
    binding_pairs = [
        BindingData(
            protein_id="1hsg",
            ligand_id="indinavir",
            binding_affinity=8.5,
            binding_pose=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            assay_type="Ki"
        ),
        BindingData(
            protein_id="1h1w",
            ligand_id="roscovitine",
            binding_affinity=6.8,
            binding_pose=np.array([1.2, -0.5, 2.1, 0.3, -0.2, 0.8]),
            assay_type="IC50"
        ),
        BindingData(
            protein_id="1hsg",
            ligand_id="caffeine",
            binding_affinity=3.2,
            binding_pose=np.array([2.0, 1.0, -1.0, 0.5, -0.3, 0.1]),
            assay_type="Ki"
        )
    ]
    
    for binding in binding_pairs:
        dataset.add_binding_pair(binding)
    
    logger.info("Demo dataset created with 2 proteins, 3 ligands, 3 binding pairs")
    return dataset

def test_dataset():
    """Test dataset functionality"""
    print(" Testing dataset functionality...")
    
    # Create demo dataset
    dataset = create_demo_dataset()
    
    # Get statistics
    stats = dataset.get_statistics()
    print(f"Dataset stats: {stats}")
    
    # Get training data
    train_data = dataset.get_training_data()
    print(f"Training splits: {len(train_data['train'])} train, {len(train_data['validation'])} val, {len(train_data['test'])} test")
    
    # Save and load
    dataset.save_dataset("test_dataset.json")
    
    new_dataset = DrugDiscoveryDataset()
    new_dataset.load_dataset("test_dataset.json")
    
    print(f"Loaded dataset: {len(new_dataset.proteins)} proteins, {len(new_dataset.ligands)} ligands")
    
    # Test PDB loader
    pdb_loader = PDBDataLoader()
    pdb_file = pdb_loader.download_pdb("1hsg")
    if pdb_file:
        sequence = pdb_loader.parse_pdb_sequence(pdb_file)
        print(f"PDB sequence length: {len(sequence)}")
    
    print(" Dataset tests completed!")

if __name__ == "__main__":
    test_dataset()