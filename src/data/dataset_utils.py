"""Shared utilities for dataset loaders."""

from __future__ import annotations

import csv
import json
import os
import pickle
import random
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


def episode_disjoint_split(
    group_keys: List[str],
    ratios: List[float],
    seed: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    """Partition sample indices into (train, val, test) so that no group (e.g.
    a video *episode*) is split across partitions.

    This removes episode-level leakage: with a plain per-sample random split,
    segments of the same long-form episode (repeated characters, scenes,
    narrative context) land in both train and test. Here every sample sharing a
    ``group_keys`` value is forced into the same partition.

    Whole episodes are assigned largest-first to whichever partition is furthest
    below its target sample count (multiway longest-processing-time heuristic),
    so proportions approximate ``ratios`` and — given >= 3 episodes and three
    positive ratios — every partition is non-empty. Deterministic for a fixed
    ``seed``.

    Returns three lists of integer indices into ``group_keys``.
    """
    groups: "OrderedDict[str, List[int]]" = OrderedDict()
    for i, k in enumerate(group_keys):
        groups.setdefault(k, []).append(i)

    keys = list(groups.keys())
    random.Random(seed).shuffle(keys)  # tie-break determinism before the size sort

    total = len(group_keys)
    weights = [r / sum(ratios) for r in ratios]
    targets = [w * total for w in weights]  # desired #samples per partition
    filled = [0.0, 0.0, 0.0]
    buckets: List[List[int]] = [[], [], []]

    for k in sorted(keys, key=lambda k: -len(groups[k])):  # largest episode first
        b = max(
            (j for j in range(3) if targets[j] > 0),
            key=lambda j: (targets[j] - filled[j]) / targets[j],  # relative deficit
        )
        buckets[b].extend(groups[k])
        filled[b] += len(groups[k])

    return buckets[0], buckets[1], buckets[2]


def resolve_path(root: str, path: str) -> str:
    """Resolve path relative to root if not absolute."""
    if os.path.isabs(path):
        return path
    return os.path.join(root, path)


def safe_load_npy(path: str, *, allow_pickle: bool = False, mmap_mode: Optional[str] = None) -> Optional[np.ndarray]:
    """Safely load npy/npz arrays. Returns None on failure."""
    try:
        return np.load(path, allow_pickle=allow_pickle, mmap_mode=mmap_mode)
    except Exception:
        return None


def ensure_eeg_2d(eeg: np.ndarray, *, max_channels: Optional[int] = None) -> np.ndarray:
    """Ensure EEG is 2D (channels, time) and optionally trim channels."""
    if eeg.ndim == 1:
        eeg = eeg.reshape(1, -1)
    elif eeg.ndim > 2:
        eeg = eeg.reshape(eeg.shape[0], -1)
    if max_channels is not None and eeg.shape[0] > max_channels:
        eeg = eeg[:max_channels, :]
    return eeg


def flatten_fmri(fmri: np.ndarray) -> np.ndarray:
    """Flatten fMRI arrays to 1D."""
    return np.asarray(fmri).reshape(-1)


def load_image(image_path: str, image_transform, image_size: Tuple[int, int]) -> torch.Tensor:
    """Load image with transform. Returns zero tensor on failure."""
    try:
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        return image_transform(image)
    except Exception:
        return torch.zeros(3, *image_size)


def scan_directory(root: str, file_type: str = "npy") -> Dict[str, str]:
    """Scan directory once and map base filename to full path."""
    path_map: Dict[str, str] = {}
    ext = f".{file_type}" if file_type else ""

    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if ext and not fname.endswith(ext):
                continue
            base = os.path.splitext(fname)[0]
            path_map[base] = os.path.join(dirpath, fname)
    return path_map


def load_json(path: str) -> Optional[Dict[str, Any]]:
    """Load JSON file. Returns None on failure."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    """Load JSONL file as list of dicts. Returns empty list on failure."""
    results = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    results.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except Exception:
        pass
    return results


def load_csv_as_dicts(path: str) -> Optional[List[Dict[str, str]]]:
    """Load CSV file as list of dicts. Returns None on failure."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            return [row for row in reader]
    except Exception:
        return None


def save_cache(data: Dict[str, Any], path: str) -> bool:
    """Save data to pickle cache. Returns success status."""
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(data, f)
        return True
    except Exception:
        return False


def load_cache(path: str) -> Optional[Dict[str, Any]]:
    """Load data from pickle cache. Returns None on failure."""
    try:
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None
