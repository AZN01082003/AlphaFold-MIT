"""
Data utilities for Mini AlphaFold RL Drug Discovery
Helper functions for data processing, molecular calculations, and file I/O
"""

import numpy as np
import pandas as pd
import json
import pickle
import gzip
from typing import List, Dict, Tuple, Optional, Any, Union
import os
import hashlib
import requests
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# Amino acid properties
AMINO_ACID_PROPERTIES = {
    'A': {'hydrophobic': True, 'aromatic': False, 'polar': False, 'charged': False, 'mw': 89.1},
    'R': {'hydrophobic': False, 'aromatic': False, 'polar': True, 'charged': True, 'mw': 174.2},
    'N': {'hydrophobic': False, 'aromatic': False, 'polar': True, 'charged': False, 'mw': 132.1},
    'D': {'hydrophobic': False, 'aromatic': False, 'polar': True, 'charged': True, 'mw': 133.1},
    'C': {'hydrophobic': False, 'aromatic': False, 'polar': False, 'charged': False, 'mw': 121.2},
    'Q': {'hydrophobic': False, 'aromatic': False, 'polar': True, 'charged': False, 'mw': 146.1},
    'E': {'hydrophobic': False, 'aromatic': False, 'polar': True, 'charged': True, 'mw': 147.1},
    'G': {'hydrophobic': False, 'aromatic': False, 'polar': False, 'charged': False, 'mw': 75.1},
    'H': {'hydrophobic': False, 'aromatic': True, 'polar': True, 'charged': True, 'mw': 155.2},
    'I': {'hydrophobic': True, 'aromatic': False, 'polar': False, 'charged': False, 'mw': 131.2},
    'L': {'hydrophobic': True, 'aromatic': False, 'polar': False, 'charged': False, 'mw': 131.2},
    'K': {'hydrophobic': False, 'aromatic': False, 'polar': True, 'charged': True, 'mw': 146.2},
    'M': {'hydrophobic': True, 'aromatic': False, 'polar': False, 'charged': False, 'mw': 149.2},
    'F': {'hydrophobic': True, 'aromatic': True, 'polar': False, 'charged': False, 'mw': 165.2},
    'P': {'hydrophobic': False, 'aromatic': False, 'polar': False, 'charged': False, 'mw': 115.1},
    'S': {'hydrophobic': False, 'aromatic': False, 'polar': True, 'charged': False, 'mw': 105.1},
    'T': {'hydrophobic': False, 'aromatic': False, 'polar': True, 'charged': False, 'mw': 119.1},
    'W': {'hydrophobic': True, 'aromatic': True, 'polar': False, 'charged': False, 'mw': 204.2},
    'Y': {'hydrophobic': True, 'aromatic': True, 'polar': True, 'charged': False, 'mw': 181.2},
    'V': {'hydrophobic': True, 'aromatic': False, 'polar': False, 'charged': False, 'mw': 117.1}
}

def calculate_protein_properties(sequence: str) -> Dict[str, float]:
    """
    Calculate basic properties of protein sequence
    
    Args:
        sequence: Amino acid sequence
        
    Returns:
        Dictionary with protein properties
    """
    if not sequence:
        return {}
    
    sequence = sequence.upper()
    n_residues = len(sequence)
    
    # Count properties
    hydrophobic_count = sum(1 for aa in sequence if AMINO_ACID_PROPERTIES.get(aa, {}).get('hydrophobic', False))
    aromatic_count = sum(1 for aa in sequence if AMINO_ACID_PROPERTIES.get(aa, {}).get('aromatic', False))
    polar_count = sum(1 for aa in sequence if AMINO_ACID_PROPERTIES.get(aa, {}).get('polar', False))
    charged_count = sum(1 for aa in sequence if AMINO_ACID_PROPERTIES.get(aa, {}).get('charged', False))
    
    # Calculate molecular weight
    molecular_weight = sum(AMINO_ACID_PROPERTIES.get(aa, {}).get('mw', 0) for aa in sequence)
    
    # Calculate fractions
    properties = {
        'length': n_residues,
        'molecular_weight': molecular_weight,
        'hydrophobic_fraction': hydrophobic_count / n_residues if n_residues > 0 else 0,
        'aromatic_fraction': aromatic_count / n_residues if n_residues > 0 else 0,
        'polar_fraction': polar_count / n_residues if n_residues > 0 else 0,
        'charged_fraction': charged_count / n_residues if n_residues > 0 else 0
    }
    
    return properties

def calculate_sequence_similarity(seq1: str, seq2: str) -> float:
    """
    Calculate sequence similarity using simple alignment
    
    Args:
        seq1: First sequence
        seq2: Second sequence
        
    Returns:
        Similarity score (0-1)
    """
    if not seq1 or not seq2:
        return 0.0
    
    # Simple alignment (no gaps)
    min_len = min(len(seq1), len(seq2))
    matches = sum(1 for i in range(min_len) if seq1[i] == seq2[i])
    
    return matches / min_len

def validate_smiles(smiles: str) -> bool:
    """
    Validate SMILES string
    
    Args:
        smiles: SMILES string
        
    Returns:
        True if valid, False otherwise
    """
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        return mol is not None
    except ImportError:
        # Fallback validation without RDKit
        # Very basic check
        if not smiles or len(smiles) < 2:
            return False
        
        # Check for basic SMILES characters
        valid_chars = set('CNOPSFClBrI()[]=#-+0123456789@/\\')
        return all(c in valid_chars for c in smiles)

def calculate_molecular_descriptors(smiles: str) -> Dict[str, float]:
    """
    Calculate molecular descriptors from SMILES
    
    Args:
        smiles: SMILES string
        
    Returns:
        Dictionary with molecular descriptors
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, Crippen
        
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {}
        
        descriptors = {
            'molecular_weight': Descriptors.MolWt(mol),
            'logp': Crippen.MolLogP(mol),
            'hbd': Descriptors.NumHDonors(mol),
            'hba': Descriptors.NumHAcceptors(mol),
            'rotatable_bonds': Descriptors.NumRotatableBonds(mol),
            'tpsa': Descriptors.TPSA(mol),
            'aromatic_rings': Descriptors.NumAromaticRings(mol),
            'heavy_atoms': Descriptors.HeavyAtomCount(mol)
        }
        
        return descriptors
        
    except ImportError:
        # Fallback without RDKit
        return {
            'molecular_weight': len(smiles) * 10,  # Very rough estimate
            'logp': 0.0,
            'hbd': smiles.count('O') + smiles.count('N'),
            'hba': smiles.count('O') + smiles.count('N'),
            'rotatable_bonds': smiles.count('-'),
            'tpsa': 50.0,
            'aromatic_rings': smiles.count('c'),
            'heavy_atoms': len([c for c in smiles if c.isupper()])
        }

def check_lipinski_rule_of_five(descriptors: Dict[str, float]) -> Dict[str, bool]:
    """
    Check Lipinski's Rule of Five for drug-likeness
    
    Args:
        descriptors: Molecular descriptors
        
    Returns:
        Dictionary with rule compliance
    """
    rules = {
        'mw_rule': descriptors.get('molecular_weight', 0) <= 500,
        'logp_rule': descriptors.get('logp', 0) <= 5,
        'hbd_rule': descriptors.get('hbd', 0) <= 5,
        'hba_rule': descriptors.get('hba', 0) <= 10
    }
    
    rules['passes_all'] = all(rules.values())
    rules['violations'] = sum(1 for passed in rules.values() if not passed) - 1  # Exclude 'passes_all'
    
    return rules

def generate_fingerprint_from_smiles(smiles: str, n_bits: int = 256) -> np.ndarray:
    """
    Generate molecular fingerprint from SMILES
    
    Args:
        smiles: SMILES string
        n_bits: Number of bits in fingerprint
        
    Returns:
        Binary fingerprint array
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
        
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(n_bits, dtype=np.int32)
        
        fingerprint = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
        return np.array(list(fingerprint), dtype=np.int32)
        
    except ImportError:
        # Fallback fingerprint based on hash
        hash_value = int(hashlib.md5(smiles.encode()).hexdigest(), 16)
        np.random.seed(hash_value % (2**32))
        return np.random.randint(0, 2, n_bits, dtype=np.int32)

def normalize_binding_affinity(affinity: float, assay_type: str = "Ki") -> float:
    """
    Normalize binding affinity to standard scale
    
    Args:
        affinity: Binding affinity value
        assay_type: Type of assay (Ki, IC50, Kd, etc.)
        
    Returns:
        Normalized affinity (pKd scale)
    """
    # Convert different assay types to pKd scale
    if assay_type.upper() in ["KI", "IC50", "KD"]:
        # Assume input is in nM, convert to pKd
        if affinity > 0:
            return -np.log10(affinity * 1e-9)
        else:
            return 0.0
    elif assay_type.upper() in ["PKI", "PIC50", "PKD"]:
        # Already in pK scale
        return affinity
    else:
        # Unknown assay type, return as is
        return affinity

def calculate_pose_rmsd(pose1: np.ndarray, pose2: np.ndarray) -> float:
    """
    Calculate RMSD between two molecular poses
    
    Args:
        pose1: First pose [x, y, z, rx, ry, rz]
        pose2: Second pose [x, y, z, rx, ry, rz]
        
    Returns:
        RMSD value
    """
    if len(pose1) != 6 or len(pose2) != 6:
        raise ValueError("Poses must be 6D vectors")
    
    # Calculate translation RMSD
    translation_rmsd = np.sqrt(np.mean((pose1[:3] - pose2[:3])**2))
    
    # Calculate rotation difference (simplified)
    rotation_diff = np.sqrt(np.mean((pose1[3:] - pose2[3:])**2))
    
    # Combined RMSD (weighted)
    total_rmsd = np.sqrt(0.7 * translation_rmsd**2 + 0.3 * rotation_diff**2)
    
    return total_rmsd

def cache_data(data: Any, cache_file: str, use_compression: bool = True):
    """
    Cache data to file with optional compression
    
    Args:
        data: Data to cache
        cache_file: Cache file path
        use_compression: Whether to use gzip compression
    """
    cache_path = Path(cache_file)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    
    if use_compression:
        with gzip.open(f"{cache_file}.gz", 'wb') as f:
            pickle.dump(data, f)
    else:
        with open(cache_file, 'wb') as f:
            pickle.dump(data, f)
    
    logger.info(f"Data cached to {cache_file}")

def load_cached_data(cache_file: str, use_compression: bool = True) -> Any:
    """
    Load cached data from file
    
    Args:
        cache_file: Cache file path
        use_compression: Whether file is compressed
        
    Returns:
        Loaded data or None if not found
    """
    if use_compression:
        cache_path = f"{cache_file}.gz"
    else:
        cache_path = cache_file
    
    if not os.path.exists(cache_path):
        return None
    
    try:
        if use_compression:
            with gzip.open(cache_path, 'rb') as f:
                data = pickle.load(f)
        else:
            with open(cache_path, 'rb') as f:
                data = pickle.load(f)
        
        logger.info(f"Data loaded from cache {cache_path}")
        return data
        
    except Exception as e:
        logger.error(f"Failed to load cached data: {e}")
        return None

def download_file_with_progress(url: str, filepath: str, chunk_size: int = 8192) -> bool:
    """
    Download file with progress tracking
    
    Args:
        url: URL to download
        filepath: Local file path
        chunk_size: Download chunk size
        
    Returns:
        True if successful, False otherwise
    """
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(filepath, 'wb') as f:
            downloaded = 0
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    
                    if total_size > 0:
                        progress = (downloaded / total_size) * 100
                        print(f"\rDownloading: {progress:.1f}%", end='', flush=True)
        
        print()  # New line after progress
        logger.info(f"Downloaded {filepath}")
        return True
        
    except Exception as e:
        logger.error(f"Download failed: {e}")
        return False

def create_data_splits(data: List[Any], train_ratio: float = 0.7, 
                      val_ratio: float = 0.15, test_ratio: float = 0.15,
                      random_seed: int = 42) -> Dict[str, List[Any]]:
    """
    Create train/validation/test splits
    
    Args:
        data: List of data items
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        random_seed: Random seed for reproducibility
        
    Returns:
        Dictionary with data splits
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Ratios must sum to 1.0")
    
    np.random.seed(random_seed)
    shuffled_data = data.copy()
    np.random.shuffle(shuffled_data)
    
    n_total = len(shuffled_data)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    splits = {
        'train': shuffled_data[:n_train],
        'validation': shuffled_data[n_train:n_train + n_val],
        'test': shuffled_data[n_train + n_val:]
    }
    
    logger.info(f"Data splits: {len(splits['train'])} train, "
                f"{len(splits['validation'])} val, {len(splits['test'])} test")
    
    return splits

def sanitize_filename(filename: str) -> str:
    """
    Sanitize filename for cross-platform compatibility
    
    Args:
        filename: Original filename
        
    Returns:
        Sanitized filename
    """
    # Remove or replace invalid characters
    invalid_chars = '<>:"|?*'
    for char in invalid_chars:
        filename = filename.replace(char, '_')
    
    # Remove leading/trailing dots and spaces
    filename = filename.strip('. ')
    
    # Limit length
    if len(filename) > 255:
        name, ext = os.path.splitext(filename)
        filename = name[:255-len(ext)] + ext
    
    return filename

def calculate_data_hash(data: Any) -> str:
    """
    Calculate hash of data for cache validation
    
    Args:
        data: Data to hash
        
    Returns:
        Hash string
    """
    if isinstance(data, (str, bytes)):
        content = data if isinstance(data, bytes) else data.encode()
    else:
        content = str(data).encode()
    
    return hashlib.md5(content).hexdigest()

def merge_datasets(*datasets) -> Dict[str, List]:
    """
    Merge multiple datasets
    
    Args:
        datasets: List of dataset dictionaries
        
    Returns:
        Merged dataset
    """
    merged = {}
    
    for dataset in datasets:
        for split_name, split_data in dataset.items():
            if split_name not in merged:
                merged[split_name] = []
            merged[split_name].extend(split_data)
    
    return merged

# Statistics and analysis functions
def calculate_dataset_statistics(binding_affinities: List[float]) -> Dict[str, float]:
    """Calculate statistics for binding affinities"""
    if not binding_affinities:
        return {}
    
    affinities = np.array(binding_affinities)
    
    return {
        'count': len(affinities),
        'mean': np.mean(affinities),
        'median': np.median(affinities),
        'std': np.std(affinities),
        'min': np.min(affinities),
        'max': np.max(affinities),
        'q25': np.percentile(affinities, 25),
        'q75': np.percentile(affinities, 75)
    }

def filter_by_quality(data: List[Dict], quality_threshold: float = 0.5) -> List[Dict]:
    """Filter data based on quality metrics"""
    filtered = []
    
    for item in data:
        quality_score = item.get('quality_score', 1.0)
        if quality_score >= quality_threshold:
            filtered.append(item)
    
    logger.info(f"Filtered {len(filtered)}/{len(data)} items above quality threshold {quality_threshold}")
    return filtered

def test_utils():
    """Test utility functions"""
    print(" Testing data utilities...")
    
    # Test protein properties
    sequence = "MKIFLVLLGGLGLLLLLLLLLL"
    props = calculate_protein_properties(sequence)
    print(f"Protein properties: {props}")
    
    # Test SMILES validation
    valid_smiles = "CCO"
    invalid_smiles = "XYZ123"
    print(f"SMILES validation: {validate_smiles(valid_smiles)}, {validate_smiles(invalid_smiles)}")
    
    # Test molecular descriptors
    descriptors = calculate_molecular_descriptors("CCO")
    print(f"Molecular descriptors: {descriptors}")
    
    # Test Lipinski rules
    lipinski = check_lipinski_rule_of_five(descriptors)
    print(f"Lipinski rules: {lipinski}")
    
    # Test fingerprint generation
    fingerprint = generate_fingerprint_from_smiles("CCO", n_bits=64)
    print(f"Fingerprint shape: {fingerprint.shape}, bits set: {np.sum(fingerprint)}")
    
    # Test RMSD calculation
    pose1 = np.array([0, 0, 0, 0, 0, 0])
    pose2 = np.array([1, 1, 1, 0.1, 0.1, 0.1])
    rmsd = calculate_pose_rmsd(pose1, pose2)
    print(f"RMSD: {rmsd:.3f}")
    
    # Test data splits
    dummy_data = list(range(100))
    splits = create_data_splits(dummy_data)
    print(f"Data splits: {len(splits['train'])}, {len(splits['validation'])}, {len(splits['test'])}")
    
    print(" Utility tests completed!")

if __name__ == "__main__":
    test_utils()