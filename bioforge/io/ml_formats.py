"""
Export utilities for ML-ready formats.
"""

import numpy as np
from pathlib import Path
from typing import Union, Optional, Dict, Any

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False

try:
    import torch
    from torch.utils.data import Dataset, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def to_numpy(
    sequences: np.ndarray,
    filepath: Union[str, Path],
    labels: Optional[np.ndarray] = None,
    metadata: Optional[Dict[str, Any]] = None,
    compressed: bool = True
) -> None:
    """
    Save sequences to NumPy format.
    
    Parameters
    ----------
    sequences : np.ndarray
        Sequence data (index or one-hot encoded).
    filepath : str or Path
        Output file path (.npy or .npz).
    labels : np.ndarray, optional
        Labels for supervised learning.
    metadata : dict, optional
        Additional metadata to store.
    compressed : bool
        Use compressed .npz format.
    """
    filepath = Path(filepath)
    
    data = {'sequences': sequences}
    if labels is not None:
        data['labels'] = labels
    if metadata is not None:
        for key, value in metadata.items():
            data[f'meta_{key}'] = np.array(value)
    
    if compressed:
        np.savez_compressed(filepath, **data)
    else:
        np.savez(filepath, **data)


def to_hdf5(
    sequences: np.ndarray,
    filepath: Union[str, Path],
    labels: Optional[np.ndarray] = None,
    metadata: Optional[Dict[str, Any]] = None,
    chunk_size: Optional[int] = None,
    compression: str = "gzip"
) -> None:
    """
    Save sequences to HDF5 format (good for large datasets).
    
    Parameters
    ----------
    sequences : np.ndarray
        Sequence data.
    filepath : str or Path
        Output file path (.h5 or .hdf5).
    labels : np.ndarray, optional
        Labels array.
    metadata : dict, optional
        Metadata to store as attributes.
    chunk_size : int, optional
        Chunk size for compression. Auto-determined if None.
    compression : str
        Compression algorithm ("gzip", "lzf", or None).
    """
    if not HAS_H5PY:
        raise ImportError("h5py not installed. Run: pip install h5py")
    
    filepath = Path(filepath)
    
    # Auto chunk size
    if chunk_size is None:
        chunk_size = min(1000, sequences.shape[0])
    
    chunks = (chunk_size,) + sequences.shape[1:]
    
    with h5py.File(filepath, 'w') as f:
        f.create_dataset(
            'sequences',
            data=sequences,
            chunks=chunks,
            compression=compression
        )
        
        if labels is not None:
            f.create_dataset(
                'labels',
                data=labels,
                compression=compression
            )
        
        if metadata is not None:
            for key, value in metadata.items():
                f.attrs[key] = value


def load_hdf5(
    filepath: Union[str, Path],
    load_labels: bool = True
) -> Dict[str, np.ndarray]:
    """
    Load sequences from HDF5 format.
    
    Parameters
    ----------
    filepath : str or Path
        Input HDF5 file.
    load_labels : bool
        Whether to load labels if present.
        
    Returns
    -------
    data : dict
        Dictionary with 'sequences', optional 'labels', and metadata.
    """
    if not HAS_H5PY:
        raise ImportError("h5py not installed. Run: pip install h5py")
    
    data = {}
    
    with h5py.File(filepath, 'r') as f:
        data['sequences'] = f['sequences'][:]
        
        if load_labels and 'labels' in f:
            data['labels'] = f['labels'][:]
        
        # Load metadata
        for key, value in f.attrs.items():
            data[f'meta_{key}'] = value
    
    return data


def to_torch_dataset(
    sequences: np.ndarray,
    labels: Optional[np.ndarray] = None
) -> "Dataset":
    """
    Create a PyTorch Dataset from sequences.
    
    Parameters
    ----------
    sequences : np.ndarray
        Sequence data.
    labels : np.ndarray, optional
        Labels for supervised learning.
        
    Returns
    -------
    dataset : torch.utils.data.Dataset
        PyTorch dataset ready for DataLoader.
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch not installed. Run: pip install torch")
    
    seq_tensor = torch.from_numpy(sequences)
    
    if labels is not None:
        label_tensor = torch.from_numpy(labels)
        return TensorDataset(seq_tensor, label_tensor)
    
    return TensorDataset(seq_tensor)


class SequenceDataset(Dataset if HAS_TORCH else object):
    """
    PyTorch Dataset for sequences with on-the-fly encoding.
    
    Useful for large datasets that don't fit in memory as one-hot.
    
    Parameters
    ----------
    sequences : np.ndarray
        Index-encoded sequences (n, length).
    labels : np.ndarray, optional
        Labels array.
    encoding : str
        Output encoding: "index" or "onehot".
    num_classes : int
        Number of classes for one-hot (4 for DNA, 20 for protein).
    """
    
    def __init__(
        self,
        sequences: np.ndarray,
        labels: Optional[np.ndarray] = None,
        encoding: str = "onehot",
        num_classes: int = 4
    ):
        if not HAS_TORCH:
            raise ImportError("PyTorch not installed. Run: pip install torch")
        
        self.sequences = sequences
        self.labels = labels
        self.encoding = encoding
        self.num_classes = num_classes
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        
        if self.encoding == "onehot":
            # Use uint8 for 75% memory savings (0/1 values don't need float32)
            # PyTorch will convert to float in forward pass if needed
            onehot = np.zeros((len(seq), self.num_classes), dtype=np.uint8)
            onehot[np.arange(len(seq)), seq] = 1
            seq = torch.from_numpy(onehot)
        else:
            # Use int8 for index encoding (values 0-19 for protein, 0-3 for DNA)
            seq = torch.from_numpy(seq.astype(np.int8))
        
        if self.labels is not None:
            label = self.labels[idx]
            if isinstance(label, np.ndarray):
                label = torch.from_numpy(label)
            else:
                label = torch.tensor(label)
            return seq, label
        
        return seq
