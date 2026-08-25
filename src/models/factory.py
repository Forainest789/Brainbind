"""Model factory and building functions."""

from typing import Dict, Any
from omegaconf import DictConfig, OmegaConf
import hydra
import logging

logger = logging.getLogger(__name__)


def build_model(cfg: DictConfig) -> Dict[str, Any]:
    """
    Build model components from configuration.

    Args:
        cfg: Model configuration (from configs/model/*.yaml)

    Returns:
        Dictionary containing:
            - backbone: Main encoder network
            - contrastive_loss: Loss function for contrastive learning
            - reconstruction_loss: Loss function for reconstruction
            - training_mode: str indicating training mode
            - weights: Loss weights
    """
    logger.info(f"Building model with training mode: {cfg.training_mode}")

    # Disable struct mode for config access
    OmegaConf.set_struct(cfg, False)

    # Build backbone
    backbone = hydra.utils.instantiate(cfg.backbone)
    backbone_target = OmegaConf.select(cfg.backbone, "_target_", default="Unknown")
    logger.info(f"Backbone: {backbone_target}")

    components = {
        "backbone": backbone,
        "training_mode": cfg.training_mode,
        "contrastive_weight": cfg.contrastive_weight,
        "reconstruction_weight": cfg.reconstruction_weight,
    }

    # Build contrastive components if needed
    if cfg.training_mode in ["contrastive_only", "joint"]:
        # Contrastive loss (always needed for contrastive training)
        if OmegaConf.select(cfg, "contrastive_loss") is not None:
            components["contrastive_loss"] = hydra.utils.instantiate(cfg.contrastive_loss)
            logger.info("Added contrastive loss")
        else:
            logger.warning("contrastive_loss not found in config")

    # Build reconstruction components if needed
    if cfg.training_mode in ["reconstruction_only", "joint"]:
        # Reconstruction loss (always needed for reconstruction training)
        if OmegaConf.select(cfg, "reconstruction_loss") is not None:
            components["reconstruction_loss"] = hydra.utils.instantiate(cfg.reconstruction_loss)
            logger.info("Added reconstruction loss")
        else:
            logger.warning("reconstruction_loss not found in config")

    return components
