"""Reconstruction loss functions."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple
import logging

logger = logging.getLogger(__name__)


class ReconstructionLoss(nn.Module):
    """
    Multi-modal reconstruction loss.

    Supports different loss types and per-modality weighting.
    """

    def __init__(
        self,
        loss_type: str = "mse",
        modality_weights: Dict[str, float] = None,
    ):
        super().__init__()

        self.loss_type = loss_type
        self.modality_weights = modality_weights or {}

        # Select loss function
        if loss_type == "mse":
            self.criterion = nn.MSELoss(reduction="mean")
        elif loss_type == "l1":
            self.criterion = nn.L1Loss(reduction="mean")
        elif loss_type == "smooth_l1":
            self.criterion = nn.SmoothL1Loss(reduction="mean")
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

        logger.info(f"Reconstruction Loss: {loss_type}, weights={modality_weights}")

    def forward(
        self,
        reconstructions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute reconstruction loss.

        Args:
            reconstructions: Dictionary of reconstructed outputs per modality
            targets: Dictionary of target values per modality

        Returns:
            loss: Weighted total loss
            logs: Dictionary of per-modality losses
        """
        total_loss = 0.0
        logs = {}
        num_modalities = 0

        for modality, reconstruction in reconstructions.items():
            if modality not in targets:
                logger.warning(f"Target for {modality} not found, skipping")
                continue

            target = targets[modality]

            # Reshape if needed
            if reconstruction.shape != target.shape:
                r_dim, t_dim = reconstruction.dim(), target.dim()
                logger.debug(
                    f"Reconstruction shape mismatch [{modality}]: "
                    f"rec={list(reconstruction.shape)} vs target={list(target.shape)}"
                )
                if r_dim == 3 and t_dim == 2:
                    # rec (B, S, D) → average over sequence
                    reconstruction = reconstruction.mean(dim=1)
                elif r_dim == 2 and t_dim == 3:
                    # rec (B, D), target (B, C, L)
                    # Average target over temporal dim to get (B, C)
                    target = target.mean(dim=-1)
                    if reconstruction.shape[-1] != target.shape[-1]:
                        logger.warning(
                            f"Reconstruction dim mismatch [{modality}]: "
                            f"rec dim={reconstruction.shape[-1]} vs target channels={target.shape[-1]}. "
                            f"Skipping this modality."
                        )
                        continue
                elif r_dim == 3 and t_dim == 3:
                    if reconstruction.shape != target.shape:
                        # Try transpose first
                        if reconstruction.shape[1] == target.shape[2] and reconstruction.shape[2] == target.shape[1]:
                            target = target.transpose(1, 2)
                        else:
                            logger.warning(
                                f"Cannot align 3D shapes [{modality}]: "
                                f"rec={list(reconstruction.shape)} vs target={list(target.shape)}. Skipping."
                            )
                            continue
                else:
                    logger.warning(
                        f"Unhandled dim combination [{modality}]: " f"rec ndim={r_dim} vs target ndim={t_dim}. Skipping."
                    )
                    continue

            # Final shape check before loss
            if reconstruction.shape != target.shape:
                logger.warning(
                    f"Shapes still mismatched after alignment [{modality}]: "
                    f"rec={list(reconstruction.shape)} vs target={list(target.shape)}. Skipping."
                )
                continue

            # Compute loss
            loss = self.criterion(reconstruction, target)

            # Weight by modality
            weight = self.modality_weights.get(modality, 1.0)
            weighted_loss = loss * weight

            total_loss += weighted_loss
            logs[f"reconstruction/{modality}_loss"] = loss.item()
            logs[f"reconstruction/{modality}_weighted"] = weighted_loss.item()

            num_modalities += 1

        if num_modalities == 0:
            logger.warning("No valid modality for reconstruction")
            return torch.tensor(0.0, device=next(iter(reconstructions.values())).device), logs

        # Average over modalities
        total_loss = total_loss / num_modalities
        logs["reconstruction/total_loss"] = total_loss.item()

        return total_loss, logs
