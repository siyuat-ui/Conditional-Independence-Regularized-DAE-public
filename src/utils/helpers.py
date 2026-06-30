"""
Utility functions for device detection, seeding, and general helpers.
"""

import torch
import numpy as np
import random
import os
from pathlib import Path
from typing import Optional


def get_device(device: str = 'auto') -> torch.device:
    """
    Automatically detect and return the best available device.
    
    Parameters:
    -----------
    device : str
        'auto', 'cuda', 'mps', or 'cpu'
    
    Returns:
    --------
    torch.device
        The selected device
    """
    if device == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif torch.backends.mps.is_available():
            return torch.device('mps')
        else:
            return torch.device('cpu')
    else:
        return torch.device(device)


def set_seed(seed: int = 42):
    """
    Set random seeds for reproducibility.
    
    Parameters:
    -----------
    seed : int
        Random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # For deterministic behavior (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(directory: Path):
    """
    Create directory if it doesn't exist.
    
    Parameters:
    -----------
    directory : Path
        Path to directory
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def count_parameters(model: torch.nn.Module) -> int:
    """
    Count the total number of trainable parameters in a model.
    
    Parameters:
    -----------
    model : torch.nn.Module
        PyTorch model
    
    Returns:
    --------
    int
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def move_to_device(data, device: torch.device):
    """
    Recursively move data to device.
    
    Parameters:
    -----------
    data : torch.Tensor, dict, list, or tuple
        Data to move
    device : torch.device
        Target device
    
    Returns:
    --------
    Data on the specified device
    """
    if isinstance(data, torch.Tensor):
        return data.to(device)
    elif isinstance(data, dict):
        return {k: move_to_device(v, device) for k, v in data.items()}
    elif isinstance(data, list):
        return [move_to_device(v, device) for v in data]
    elif isinstance(data, tuple):
        return tuple(move_to_device(v, device) for v in data)
    else:
        return data


def format_time(seconds: float) -> str:
    """
    Format time in seconds to human-readable string.
    
    Parameters:
    -----------
    seconds : float
        Time in seconds
    
    Returns:
    --------
    str
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        mins = int(seconds // 60)
        secs = seconds % 60
        return f"{mins}m {secs:.2f}s"
    else:
        hours = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}h {mins}m {secs:.2f}s"


def save_checkpoint(state: dict, filepath: Path):
    """
    Save model checkpoint.
    
    Parameters:
    -----------
    state : dict
        Dictionary containing model state, optimizer state, etc.
    filepath : Path
        Path to save checkpoint
    """
    filepath = Path(filepath)
    ensure_dir(filepath.parent)
    torch.save(state, filepath)


def load_checkpoint(filepath: Path, device: torch.device) -> dict:
    """
    Load model checkpoint.
    
    Parameters:
    -----------
    filepath : Path
        Path to checkpoint file
    device : torch.device
        Device to load checkpoint to
    
    Returns:
    --------
    dict
        Checkpoint dictionary
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")
    
    checkpoint = torch.load(filepath, map_location=device)
    return checkpoint
