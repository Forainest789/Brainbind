"""
Joint Dual Backbone — EEG and fMRI mapped *simultaneously* to a SHARED
video feature space under an InfoNCE objective.

Design philosophy (BrainBind-style anchor binding):
    - EEG encoder    : eeg  → z_eeg   ∈ R^embed_dim
    - fMRI encoder   : fmri → z_fmri  ∈ R^embed_dim
    - Both share the SAME video anchor for InfoNCE → each modality alone is
      decodable AND fused embedding is decodable.

At inference:
    - EEG only        : use z_eeg
    - fMRI only       : use z_fmri
    - Both available  : use fused z = (z_eeg + z_fmri) / 2   (or concat-MLP)

Loss returned by the module (BrainBindModule handles per-modality + joint InfoNCE
when training_mode = "contrastive_only" and the backbone is JointDualBackbone).

Config reference: configs/model/joint_dual.yaml
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import hydra
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


class JointDualBackbone(nn.Module):
    """
    Two independent modality encoders projecting to a shared video-feature space.

    Args:
        eeg_encoder:   Sub-config for the EEG encoder (instantiated via Hydra).
                       Must expose an output of [B, embed_dim] in its `embedding`
                       key when given {"eeg": ...}.
        fmri_encoder:  Sub-config for the fMRI encoder (instantiated via Hydra).
                       Same contract but takes {"fmri": ...}.
        embed_dim:     Common output dimension (must match video feature dim:
                       2048 for Omni, 1024 for ImageBind).
        fuse_mode:     How to fuse when both modalities are present.
                         "mean"   - average of the two embeddings
                         "concat" - concat then MLP back to embed_dim
                         "weighted" - learnable scalar gate
        return_per_modality:  If True, ALWAYS expose eeg_embedding /
                              fmri_embedding even when joint embedding is the
                              primary output — required for per-modality InfoNCE
                              in BrainBindModule.
    """

    def __init__(
        self,
        eeg_encoder: Dict[str, Any],
        fmri_encoder: Dict[str, Any],
        embed_dim: int = 2048,
        fuse_mode: str = "mean",
        return_per_modality: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__()

        self.embed_dim = embed_dim
        self.fuse_mode = fuse_mode
        self.return_per_modality = return_per_modality

        # Instantiate the two encoders via Hydra so any backbone can plug in.
        # If they are already nn.Module instances (passed directly), use as-is.
        self.eeg_encoder: nn.Module = self._maybe_instantiate(eeg_encoder)
        self.fmri_encoder: nn.Module = self._maybe_instantiate(fmri_encoder)

        # Fusion module
        if fuse_mode == "mean":
            self.fuse = None
        elif fuse_mode == "concat":
            self.fuse = nn.Sequential(
                nn.Linear(2 * embed_dim, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(embed_dim, embed_dim),
            )
        elif fuse_mode == "weighted":
            # learnable scalar weights, softmaxed
            self.fuse_logits = nn.Parameter(torch.zeros(2))
        else:
            raise ValueError(f"Unknown fuse_mode: {fuse_mode}")

        n_eeg = sum(p.numel() for p in self.eeg_encoder.parameters())
        n_fmri = sum(p.numel() for p in self.fmri_encoder.parameters())
        logger.info(
            f"JointDualBackbone: eeg_enc={n_eeg/1e6:.2f}M  "
            f"fmri_enc={n_fmri/1e6:.2f}M  embed_dim={embed_dim}  fuse={fuse_mode}"
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _maybe_instantiate(spec):
        """Allow either a Hydra dict-spec or an already-built nn.Module."""
        if isinstance(spec, nn.Module):
            return spec
        return hydra.utils.instantiate(spec)

    # ------------------------------------------------------------------
    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """
        Returns:
            embedding:       [B, embed_dim]  — joint (fused) embedding
            eeg_embedding:   [B, embed_dim]  — per-modality (if eeg present)
            fmri_embedding:  [B, embed_dim]  — per-modality (if fmri present)
            reconstruction:  dict per modality (passed through if encoder returns one)
            modality:        "both" | "eeg" | "fmri"
        """
        out: Dict[str, Any] = {}
        recons: Dict[str, torch.Tensor] = {}
        targets: Dict[str, torch.Tensor] = {}

        # --- EEG branch ---
        eeg_emb: Optional[torch.Tensor] = None
        if "eeg" in batch:
            eeg_out = self.eeg_encoder({"eeg": batch["eeg"]})
            if not isinstance(eeg_out, dict):
                # plain tensor backbone returning [B, D]
                eeg_emb = eeg_out
            else:
                eeg_emb = eeg_out["embedding"]
                if "reconstruction" in eeg_out:
                    rec = eeg_out["reconstruction"]
                    if isinstance(rec, dict):
                        recons.update(rec)
                        targets.update(eeg_out.get("reconstruction_targets", {}))
                    else:
                        # tensor reconstruction → tagged as 'eeg'
                        recons["eeg"] = rec
                        targets["eeg"] = batch["eeg"]
            out["eeg_embedding"] = eeg_emb

        # --- fMRI branch ---
        fmri_emb: Optional[torch.Tensor] = None
        if "fmri" in batch:
            fmri_out = self.fmri_encoder({"fmri": batch["fmri"]})
            if not isinstance(fmri_out, dict):
                fmri_emb = fmri_out
            else:
                fmri_emb = fmri_out["embedding"]
                if "reconstruction" in fmri_out:
                    rec = fmri_out["reconstruction"]
                    if isinstance(rec, dict):
                        recons.update(rec)
                        targets.update(fmri_out.get("reconstruction_targets", {}))
                    else:
                        recons["fmri"] = rec
                        targets["fmri"] = batch["fmri"]
            out["fmri_embedding"] = fmri_emb

        # --- Joint (fused) embedding ---
        if eeg_emb is not None and fmri_emb is not None:
            if self.fuse_mode == "mean":
                joint = 0.5 * (eeg_emb + fmri_emb)
            elif self.fuse_mode == "concat":
                joint = self.fuse(torch.cat([eeg_emb, fmri_emb], dim=-1))
            elif self.fuse_mode == "weighted":
                w = torch.softmax(self.fuse_logits, dim=0)
                joint = w[0] * eeg_emb + w[1] * fmri_emb
            out["embedding"] = joint
            out["modality"] = "both"
        elif eeg_emb is not None:
            out["embedding"] = eeg_emb
            out["modality"] = "eeg"
        elif fmri_emb is not None:
            out["embedding"] = fmri_emb
            out["modality"] = "fmri"
        else:
            raise ValueError(f"No modality in batch: {list(batch.keys())}")

        if recons:
            out["reconstruction"] = recons
            if targets:
                out["reconstruction_targets"] = targets

        return out

    # ------------------------------------------------------------------
    def encode(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.forward(batch)["embedding"]
