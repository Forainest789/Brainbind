"""Utility functions for data loading and preprocessing."""

import torch
import numpy as np
from typing import Dict, Any, Optional


def seed_worker(worker_id: int) -> None:
    """Set seed for dataloader workers to ensure reproducibility."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)


def collate_multimodal_batch(batch: list) -> Dict[str, Any]:
    """
    Collate function for multi-modal batches.

    Args:
        batch: List of dictionaries with modality keys

    Returns:
        Dictionary with batched tensors for each modality
    """
    if not batch:
        return {}

    # Get all unique keys from all samples
    all_keys = set()
    for sample in batch:
        all_keys.update(sample.keys())

    collated = {}
    for key in all_keys:
        # Collect values for this key (might be None in some samples)
        values = [sample.get(key) for sample in batch if sample.get(key) is not None]

        if not values:
            continue

        # Stack tensors
        if isinstance(values[0], torch.Tensor):
            collated[key] = torch.stack(values)
        elif isinstance(values[0], np.ndarray):
            collated[key] = torch.from_numpy(np.stack(values))
        elif isinstance(values[0], (int, float)):
            collated[key] = torch.tensor(values)
        elif isinstance(values[0], str):
            collated[key] = values  # Keep strings as list
        else:
            # For other types (dict, list), keep as list
            collated[key] = values

    return collated


def normalize_eeg(eeg: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    Normalize EEG data (z-score normalization).

    Args:
        eeg: EEG data array
        axis: Axis along which to normalize (default: time dimension)

    Returns:
        Normalized EEG data
    """
    mean = eeg.mean(axis=axis, keepdims=True)
    std = eeg.std(axis=axis, keepdims=True)
    std = np.where(std == 0, 1.0, std)  # Avoid division by zero
    return (eeg - mean) / std


def normalize_fmri(fmri: np.ndarray, method: str = "zscore") -> np.ndarray:
    """
    Normalize fMRI data.

    Args:
        fmri: fMRI data array
        method: Normalization method ('zscore', 'minmax', 'percent')

    Returns:
        Normalized fMRI data
    """
    if method == "zscore":
        mean = fmri.mean()
        std = fmri.std()
        return (fmri - mean) / (std + 1e-8)
    elif method == "minmax":
        fmin, fmax = fmri.min(), fmri.max()
        return (fmri - fmin) / (fmax - fmin + 1e-8)
    elif method == "percent":
        # Percent signal change
        mean = fmri.mean()
        return (fmri - mean) / (mean + 1e-8) * 100
    else:
        raise ValueError(f"Unknown normalization method: {method}")
