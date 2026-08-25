"""Dual Transformer Backbone."""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class DualTransformerBackbone(nn.Module):
    """
    Dual Transformer for EEG and fMRI with cross-modal fusion.

    Input conventions (both follow [B, S, C] principle):
        EEG:   [B, channels, time]     e.g. [B, 64, 4000]  → transpose to [B, time, channels]
        fMRI:  [B, num_tr, voxels]     e.g. [B, 5, 18926]  → already [B, seq, features]
    """

    def __init__(
        self,
        eeg_transformer: Dict[str, Any],
        fmri_transformer: Dict[str, Any],
        fusion: Dict[str, Any],
        embed_dim: int = 512,
        modality: str = "auto",
        **kwargs,
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.modality = modality

        # Determine d_model from transformer configs
        eeg_d_model = eeg_transformer["d_model"]
        fmri_d_model = fmri_transformer["d_model"]
        # Use EEG d_model as the fusion output dimension
        d_model = eeg_d_model

        # Projection head: d_model → embed_dim (matches BRIANBIND)
        # This ensures backbone output matches video embedding dim (e.g. 2048)
        if embed_dim != d_model:
            self.embed_proj = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(d_model, embed_dim),
            )
        else:
            self.embed_proj = nn.Identity()

        # Reverse projection for reconstruction (embed_dim → d_model)
        if embed_dim != d_model:
            self.reverse_proj = nn.Linear(embed_dim, d_model)
        else:
            self.reverse_proj = nn.Identity()

        # EEG Transformer
        eeg_cfg = eeg_transformer
        self.eeg_proj = nn.Linear(eeg_cfg["input_channels"], eeg_cfg["d_model"])

        # Temporal downsampling for EEG (reduce seq_len before transformer)
        # EEG has 4000-7500 timesteps → self-attention O(n²) causes OOM
        eeg_temp_stride = eeg_cfg.get("temporal_stride", 1)
        if eeg_temp_stride > 1:
            self.eeg_temporal_downsample = nn.Sequential(
                nn.Conv1d(eeg_cfg["d_model"], eeg_cfg["d_model"], kernel_size=eeg_temp_stride, stride=eeg_temp_stride),
                nn.GELU(),
            )
        else:
            self.eeg_temporal_downsample = None

        self.eeg_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=eeg_cfg["d_model"],
                nhead=eeg_cfg["nhead"],
                dim_feedforward=eeg_cfg["dim_feedforward"],
                dropout=eeg_cfg["dropout"],
                activation=eeg_cfg["activation"],
                norm_first=eeg_cfg["norm_first"],
                batch_first=True,
            ),
            num_layers=eeg_cfg["num_layers"],
        )

        # fMRI Transformer
        # fMRI input: [B, num_tr, voxels] → project voxels → d_model
        fmri_cfg = fmri_transformer
        fmri_input_dim = fmri_cfg.get("input_dim") or fmri_cfg.get("input_channels", 1000)
        self.fmri_proj = nn.Linear(fmri_input_dim, fmri_cfg["d_model"])
        self.fmri_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=fmri_cfg["d_model"],
                nhead=fmri_cfg["nhead"],
                dim_feedforward=fmri_cfg["dim_feedforward"],
                dropout=fmri_cfg["dropout"],
                activation=fmri_cfg["activation"],
                norm_first=fmri_cfg["norm_first"],
                batch_first=True,
            ),
            num_layers=fmri_cfg["num_layers"],
        )

        # Fusion
        fusion_type = fusion["fusion_type"]
        if fusion_type == "cross_attention":
            self.fusion_layer = nn.MultiheadAttention(
                embed_dim=fusion["d_model"],
                num_heads=fusion["nhead"],
                dropout=0.1,
                batch_first=True,
            )
        elif fusion_type == "concat":
            # Map to d_model; embed_proj handles d_model → embed_dim
            self.fusion_layer = nn.Linear(eeg_cfg["d_model"] + fmri_cfg["d_model"], d_model)
        else:  # add
            self.fusion_layer = nn.Linear(eeg_cfg["d_model"], d_model)

        self.fusion_type = fusion_type

        # ── Lightweight decoder for reconstruction ──
        # Decodes from embed_dim back to d_model, then per-modality linear
        # reconstructs the *projected* input (after eeg_proj / fmri_proj),
        # averaged over the sequence dimension → target shape [B, d_model].
        # This avoids needing a huge MLP for raw-input reconstruction.
        self.has_decoder = True
        self.decoder = nn.Sequential(
            nn.Linear(embed_dim, d_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 2, d_model),
        )
        # Per-modality reconstruction projections [d_model → d_model]
        # Target is the mean-pooled projected input (before transformer)
        self.rec_proj_eeg = nn.Linear(d_model, d_model)
        self.rec_proj_fmri = nn.Linear(d_model, d_model)

        logger.info(f"DualTransformer initialized with {fusion_type} fusion, " f"fmri_input_dim={fmri_input_dim}, decoder=True")

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            batch: Dictionary with 'eeg' [B,C,T] and/or 'fmri' [B,S,V] keys
                   EEG:  [B, channels, time]   e.g. [B, 64, 4000]
                   fMRI: [B, num_tr, voxels]   e.g. [B, 5, 18926]

        Returns:
            Dictionary with embeddings, latents, and modality info
        """
        outputs = {}
        modality_used = []
        proj_targets = {}  # store mean-pooled projected inputs for reconstruction

        # Determine which modalities to process
        modality = self.modality
        process_eeg = ("eeg" in batch) and (modality in ("auto", "eeg", "both"))
        process_fmri = ("fmri" in batch) and (modality in ("auto", "fmri", "both"))

        # Process EEG: [B, C, T] → transpose → [B, T, C] → project → transformer
        if process_eeg:
            eeg = batch["eeg"]  # [B, channels, time]
            eeg = eeg.transpose(1, 2)  # [B, time, channels]
            eeg = self.eeg_proj(eeg)  # [B, time, d_model]

            # Save projected input mean for reconstruction target
            proj_targets["eeg"] = eeg.mean(dim=1).detach()  # [B, d_model]

            # Temporal downsampling to reduce sequence length
            if self.eeg_temporal_downsample is not None:
                eeg = eeg.transpose(1, 2)  # [B, d_model, time]
                eeg = self.eeg_temporal_downsample(eeg)  # [B, d_model, time//stride]
                eeg = eeg.transpose(1, 2)  # [B, time//stride, d_model]

            eeg_feat = self.eeg_transformer(eeg)  # [B, time', d_model]
            eeg_embed = eeg_feat.mean(dim=1)  # [B, d_model]

            outputs["eeg_latent"] = eeg_feat
            outputs["eeg_embedding"] = eeg_embed
            modality_used.append("eeg")

        # Process fMRI: [B, num_tr, voxels] → project voxels → transformer
        if process_fmri:
            fmri = batch["fmri"]  # [B, num_tr, voxels] e.g. [B, 5, 18926]
            # fMRI is already [B, seq, features] — no transpose needed
            fmri = self.fmri_proj(fmri)  # [B, num_tr, d_model]

            # Save projected input mean for reconstruction target
            proj_targets["fmri"] = fmri.mean(dim=1).detach()  # [B, d_model]

            fmri_feat = self.fmri_transformer(fmri)  # [B, num_tr, d_model]
            fmri_embed = fmri_feat.mean(dim=1)  # [B, d_model]

            outputs["fmri_latent"] = fmri_feat
            outputs["fmri_embedding"] = fmri_embed
            modality_used.append("fmri")

        if not modality_used:
            raise ValueError(f"No modality processed. batch keys={list(batch.keys())}, " f"modality config='{self.modality}'")

        # Fusion
        if "eeg_embedding" in outputs and "fmri_embedding" in outputs:
            if self.fusion_type == "cross_attention":
                fused, _ = self.fusion_layer(
                    outputs["eeg_embedding"].unsqueeze(1),
                    outputs["fmri_embedding"].unsqueeze(1),
                    outputs["fmri_embedding"].unsqueeze(1),
                )
                embedding = fused.squeeze(1)
            elif self.fusion_type == "concat":
                concat = torch.cat([outputs["eeg_embedding"], outputs["fmri_embedding"]], dim=-1)
                embedding = self.fusion_layer(concat)
            else:  # add
                embedding = self.fusion_layer(outputs["eeg_embedding"] + outputs["fmri_embedding"])
        elif "eeg_embedding" in outputs:
            embedding = outputs["eeg_embedding"]
        elif "fmri_embedding" in outputs:
            embedding = outputs["fmri_embedding"]
        else:
            raise ValueError("No modality in batch")

        # Project to final embedding dim (matching video embed dim)
        embedding = self.embed_proj(embedding)  # [B, embed_dim]

        outputs["embedding"] = embedding
        outputs["modality"] = modality_used[0] if len(modality_used) == 1 else "both"

        # ── Reconstruction: decode from embedding back to projected-input space ──
        if self.has_decoder:
            decoded = self.decoder(embedding)  # [B, d_model]
            rec_dict = {}
            rec_targets = {}
            for mod in modality_used:
                if mod == "eeg":
                    rec_dict["eeg"] = self.rec_proj_eeg(decoded)  # [B, d_model]
                    rec_targets["eeg"] = proj_targets["eeg"]  # [B, d_model]
                elif mod == "fmri":
                    rec_dict["fmri"] = self.rec_proj_fmri(decoded)  # [B, d_model]
                    rec_targets["fmri"] = proj_targets["fmri"]  # [B, d_model]
            outputs["reconstruction"] = rec_dict
            outputs["reconstruction_targets"] = rec_targets

        return outputs

    def encode(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        outputs = self.forward(batch)
        return outputs["embedding"]
