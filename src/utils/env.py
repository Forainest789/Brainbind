"""Utility functions for reproducibility and environment setup."""

import os
import random
import numpy as np
import torch
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def seed_everything(seed: int = 42, deterministic: bool = False):
    """
    Set random seeds for reproducibility.

    Args:
        seed: Random seed
        deterministic: If True, forces deterministic algorithms (may impact performance)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Set environment variable for PyTorch
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    else:
        torch.backends.cudnn.benchmark = True

    logger.info(f"Set random seed to {seed}, deterministic={deterministic}")


def get_git_commit() -> Optional[str]:
    """Get current git commit hash."""
    try:
        import subprocess

        commit = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("ascii").strip()
        return commit
    except Exception:
        return None


def get_env_info() -> dict:
    """Get environment information for reproducibility."""
    import torch
    import platform

    info = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "git_commit": get_git_commit(),
    }

    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda
        info["cudnn_version"] = torch.backends.cudnn.version()
        info["gpu_count"] = torch.cuda.device_count()
        info["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]

    return info


def log_env_info():
    """Log environment information."""
    info = get_env_info()
    logger.info("=" * 50)
    logger.info("Environment Information:")
    for key, value in info.items():
        logger.info(f"  {key}: {value}")
    logger.info("=" * 50)
