"""
S4AE (State Space Autoencoder) Backbone — migrated from BRIANBIND.

Core components:
  AutoEncoderBlock  — S4-based residual block  (FFTConv time-mixer + MLP channel-mixer + adaLN)
  TemporalMLP1D     — shared-weight MLP along time dimension  (L_in → L_out)
  AutoEncoder       — encoder/decoder with S4 blocks + bottleneck + projection
  AutoEncoderTemp   — AutoEncoder with optional temporal-MLP resizing

  S4AEBackbone      — thin wrapper that takes a `batch` dict and returns
                       {"embedding": Tensor, "latent": Tensor, "reconstruction": Tensor}
                       compatible with BrainBindModule / factory.py.
"""

import math
import logging
from typing import Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange

# Real S4/S4D structured state-space kernels
from src.models.backbones.s4 import FFTConv

logger = logging.getLogger(__name__)

__all__ = [
    "AutoEncoderBlock",
    "TemporalMLP1D",
    "AutoEncoder",
    "AutoEncoderTemp",
    "S4AEBackbone",
]


# ======================================================================
#  AutoEncoderBlock  (identical to BRIANBIND/models/blocks.py)
# ======================================================================
class AutoEncoderBlock(nn.Module):
    def __init__(
        self,
        C: int,
        L: int,
        kernel: str = "s4d",
        bidirectional: bool = True,
        kernel_params: Optional[dict] = None,
        num_lin_per_mlp: int = 2,
        use_act2: bool = False,
    ):
        super().__init__()
        self.C = C
        self.L = L
        self.bidirectional = bidirectional
        self.kernel_params = kernel_params

        self.time_mixer = self._build_time_mixer()
        self.post_tm_scale = nn.Conv1d(C, C, 1, bias=True, groups=C, padding="same")
        self.channel_mixer = self._build_channel_mixer(num_lin_per_mlp)
        self.norm1 = nn.InstanceNorm1d(C, affine=False)
        self.norm2 = nn.InstanceNorm1d(C, affine=False)
        self.act1 = nn.GELU()
        self.act2 = nn.GELU() if use_act2 else nn.Identity()

        # adaLN: 6 components (shift/scale/gate for each mixer)
        self.ada_ln = nn.Parameter(torch.zeros(1, C * 6, 1), requires_grad=True)
        self.output_layer = nn.Linear(C, C)

    # helpers --------------------------------------------------------
    @staticmethod
    def affine_op(x_, shift, scale):
        assert len(x_.shape) == len(shift.shape), f"{x_.shape} != {shift.shape}"
        return x_ * (1 + scale) + shift

    def _build_time_mixer(self):
        return FFTConv(self.C, bidirectional=self.bidirectional, activation=None)

    def _build_channel_mixer(self, num_lin_per_mlp: int = 2):
        layers = [
            Rearrange("b c l -> b l c"),
            nn.Linear(self.C, self.C * 2, bias=False),
        ]
        for _ in range(max(num_lin_per_mlp - 2, 0)):
            layers.extend([nn.GELU(), nn.Linear(self.C * 2, self.C * 2, bias=False)])
        layers.extend([nn.GELU(), nn.Linear(self.C * 2, self.C, bias=False)])
        layers.append(Rearrange("b l c -> b c l"))
        return nn.Sequential(*layers)

    # forward --------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, C, L]"""
        y = self.norm1(x)
        ada_ln = repeat(self.ada_ln, "1 d c -> b d c", b=x.shape[0])
        shift_tm, scale_tm, _gate_tm, shift_cm, scale_cm, _gate_cm = ada_ln.chunk(6, dim=1)

        y = self.affine_op(y, shift_tm, scale_tm)
        y = self.time_mixer(y)
        y = y[0]  # FFTConv returns (output, state)
        y = x + self.post_tm_scale(self.act1(y))

        x = y
        y = self.norm2(y)
        y = self.affine_op(y, shift_cm, scale_cm)
        y = x + self.act2(self.channel_mixer(y))
        return y


# ======================================================================
#  TemporalMLP1D  (identical to BRIANBIND/models/blocks.py)
# ======================================================================
class TemporalMLP1D(nn.Module):
    """Shared-weight MLP on the time dimension: [B, C, L_in] → [B, C, L_out]."""

    def __init__(
        self,
        L_in: int,
        L_out: int,
        hidden: Optional[int] = None,
        layers: int = 2,
        dropout: float = 0.1,
        use_ln: bool = True,
    ):
        super().__init__()
        self.L_in = L_in
        self.L_out = L_out
        self.use_ln = use_ln

        if hidden is None:
            hidden = max(64, min(1024, (L_in + L_out) // 2))

        mlp = []
        dims = [L_in] + [hidden] * (layers - 1) + [L_out]
        for i in range(len(dims) - 1):
            mlp.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                mlp += [nn.GELU(), nn.Dropout(dropout)]
        self.mlp = nn.Sequential(*mlp)
        self.ln = nn.LayerNorm(L_in) if use_ln else nn.Identity()
        self._init_weights()

    def _init_weights(self):
        for i, module in enumerate(self.mlp):
            if isinstance(module, nn.Linear):
                is_last = i == len(self.mlp) - 1
                nn.init.xavier_uniform_(module.weight, gain=0.01 if is_last else 1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        if self.use_ln and hasattr(self.ln, "weight"):
            nn.init.ones_(self.ln.weight)
            nn.init.zeros_(self.ln.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        assert L == self.L_in, f"TemporalMLP1D expects last dim={self.L_in}, got {L}"
        h = self.ln(x) if self.use_ln else x
        h = h.reshape(B * C, L)
        h = self.mlp(h)
        h = h.reshape(B, C, self.L_out)
        return h


# ======================================================================
#  AutoEncoder  (identical to BRIANBIND/models/blocks.py)
# ======================================================================
class AutoEncoder(nn.Module):
    def __init__(
        self,
        C_in: int,
        C: int,
        C_latent: int,
        L: int,
        kernel: str = "s4",
        bidirectional: bool = True,
        kernel_params: Optional[dict] = None,
        in_groups: Optional[int] = None,
        bottleneck_groups: Optional[int] = None,
        num_blocks: int = 4,
        num_blocks_decoder: Optional[int] = None,
        num_lin_per_mlp: int = 2,
        use_act_bottleneck: bool = False,
    ):
        super().__init__()
        self.C_in = C_in
        self.C = C
        self.C_latent = C_latent
        self.L = L
        self.bidirectional = bidirectional

        if in_groups is None:
            in_groups = C_in if (C % C_in == 0 and C > C_in) else 1
        if bottleneck_groups is None:
            bottleneck_groups = C_latent if (C % C_latent == 0 and C > C_latent) else 1

        self.encoder_in = nn.Conv1d(C_in, C, 1)
        self.encoder = nn.ModuleList(
            [AutoEncoderBlock(C, L, kernel, bidirectional, kernel_params, num_lin_per_mlp) for _ in range(num_blocks)]
        )

        self.bottleneck = nn.Conv1d(C, C_latent, 1, groups=bottleneck_groups)
        self.act_bottleneck = nn.GELU() if use_act_bottleneck else nn.Identity()
        self.unbottleneck = nn.Conv1d(C_latent, C, 1, groups=bottleneck_groups)

        n_dec = num_blocks if num_blocks_decoder is None else num_blocks_decoder
        if n_dec == 0:
            self.decoder = nn.ModuleList([nn.GELU()])
        else:
            self.decoder = nn.ModuleList(
                [AutoEncoderBlock(C, L, kernel, bidirectional, kernel_params, num_lin_per_mlp) for _ in range(n_dec)]
            )

        self.proj = nn.Sequential(
            nn.Conv1d(L, 1024, kernel_size=1),
            nn.AdaptiveAvgPool1d(1),
        )
        self.de_proj = nn.Linear(1024, C_latent * L)
        self.decoder_out = nn.Conv1d(C, C_in, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """[B, C_in, L] → [B, 1024]"""
        z = self.encoder_in(x)
        for block in self.encoder:
            z = block(z)
        z = self.bottleneck(z)
        z = z.permute(0, 2, 1)
        z = self.proj(z).squeeze(-1)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """[B, 1024] → [B, C_in, L]"""
        z = self.de_proj(z)
        z = z.view(z.size(0), self.C_latent, self.L)
        xhat = self.act_bottleneck(z)
        xhat = self.unbottleneck(xhat)
        for block in self.decoder:
            xhat = block(xhat)
        xhat = self.decoder_out(xhat)
        return xhat

    def forward(self, x: torch.Tensor):
        """Returns (reconstruction, embedding)."""
        z = self.encode(x)
        xhat = self.decode(z)
        return xhat, z


# ======================================================================
#  AutoEncoderTemp  (identical to BRIANBIND/models/blocks.py)
#  Added temporal-MLP for L ↔ L_norm resizing
# ======================================================================
class AutoEncoderTemp(nn.Module):
    def __init__(
        self,
        C_in: int,
        C: int,
        C_latent: int,
        L: int,
        L_norm: Optional[int] = None,
        kernel: str = "s4",
        bidirectional: bool = True,
        kernel_params: Optional[dict] = None,
        in_groups: Optional[int] = None,
        bottleneck_groups: Optional[int] = None,
        num_blocks: int = 4,
        num_blocks_decoder: Optional[int] = None,
        num_lin_per_mlp: int = 2,
        use_act_bottleneck: bool = False,
        # Temporal-MLP config
        use_temporal_mlp: bool = True,
        tmlp_layers: int = 2,
        tmlp_hidden: Optional[int] = None,
        tmlp_dropout: float = 0.1,
        tmlp_use_ln: bool = True,
        embedding_dim: int = 1024,
    ):
        super().__init__()
        self.C_in = C_in
        self.C = C
        self.C_latent = C_latent
        self.L_orig = L
        self.Ln = L if L_norm is None else L_norm
        self.embedding_dim = embedding_dim
        self.bidirectional = bidirectional

        if in_groups is None:
            in_groups = C_in if (C % C_in == 0 and C > C_in) else 1
        if bottleneck_groups is None:
            bottleneck_groups = C_latent if (C % C_latent == 0 and C > C_latent) else 1

        # (A) temporal resize L → Ln
        self.use_temporal_mlp = use_temporal_mlp and (self.Ln != self.L_orig)
        if self.use_temporal_mlp:
            self.temporal_in = TemporalMLP1D(self.L_orig, self.Ln, tmlp_hidden, tmlp_layers, tmlp_dropout, tmlp_use_ln)
        else:
            self.temporal_in = nn.Identity()

        # (B) channel align
        self.encoder_in = nn.Conv1d(C_in, C, kernel_size=1)

        # (C) encoder stack
        self.encoder = nn.ModuleList(
            [AutoEncoderBlock(C, self.Ln, kernel, bidirectional, kernel_params, num_lin_per_mlp) for _ in range(num_blocks)]
        )

        # (D) bottleneck
        self.bottleneck = nn.Conv1d(C, C_latent, 1, groups=bottleneck_groups)
        self.act_bottleneck = nn.GELU() if use_act_bottleneck else nn.Identity()
        self.unbottleneck = nn.Conv1d(C_latent, C, 1, groups=bottleneck_groups)

        # (E) decoder stack
        n_dec = num_blocks if num_blocks_decoder is None else num_blocks_decoder
        if n_dec == 0:
            self.decoder = nn.ModuleList([nn.GELU()])
        else:
            self.decoder = nn.ModuleList(
                [AutoEncoderBlock(C, self.Ln, kernel, bidirectional, kernel_params, num_lin_per_mlp) for _ in range(n_dec)]
            )

        # (F) projection head  Ln → embedding_dim
        self.proj = nn.Sequential(
            nn.Conv1d(self.Ln, self.embedding_dim, kernel_size=1),
            nn.AdaptiveAvgPool1d(1),
        )
        self.de_proj = nn.Linear(self.embedding_dim, self.C_latent * self.Ln)

        self.decoder_out = nn.Conv1d(C, C_in, kernel_size=1)

        # (G) temporal restore Ln → L
        if self.use_temporal_mlp:
            self.temporal_out = TemporalMLP1D(self.Ln, self.L_orig, tmlp_hidden, tmlp_layers, tmlp_dropout, tmlp_use_ln)
        else:
            self.temporal_out = nn.Identity()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """[B, C_in, L_orig] → [B, embedding_dim]"""
        x = self.temporal_in(x)  # [B, C_in, Ln]
        z = self.encoder_in(x)  # [B, C, Ln]
        for block in self.encoder:
            z = block(z)
        z = self.bottleneck(z)  # [B, C_latent, Ln]
        z = z.permute(0, 2, 1)  # [B, Ln, C_latent]
        z = self.proj(z).squeeze(-1)  # [B, embedding_dim]
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """[B, embedding_dim] → [B, C_in, L_orig]"""
        z = self.de_proj(z)
        z = z.view(z.size(0), self.C_latent, self.Ln)
        xhat = self.act_bottleneck(z)
        xhat = self.unbottleneck(xhat)
        for block in self.decoder:
            xhat = block(xhat)
        xhat = self.decoder_out(xhat)  # [B, C_in, Ln]
        xhat = self.temporal_out(xhat)  # [B, C_in, L_orig]
        return xhat

    def forward(self, x: torch.Tensor):
        """Returns (reconstruction, embedding)."""
        z = self.encode(x)
        xhat = self.decode(z)
        return xhat, z


# ======================================================================
#  S4AEBackbone  — adapter for BrainBindModule / factory.py
# ======================================================================
class S4AEBackbone(nn.Module):
    """
    Wrapper around AutoEncoderTemp (or AutoEncoder) that:
      1. Accepts a batch dict  {"eeg": [B,C,T], "fmri": [B,S,C], "video": ...}
         - EEG:  [B, channels, time]          e.g. [B, 64, 4000]
         - fMRI: [B, num_tr, voxels]           e.g. [B, 5, 18926]
      2. Runs the S4AE encoder/decoder on the chosen modality
      3. Returns {"embedding": [B,D], "latent": [B,D],
                  "reconstruction": [B,C_in,L], "modality": str}

    For S4AE the convention is  [B, C_in, L]:
      - EEG:   C_in = eeg_channels (64),   L = num_tr*tr_length (4000)
      - fMRI:  C_in = num_tr (5),           L = voxels (18926)

    Config keys mirror AutoEncoderTemp constructor for easy Hydra instantiation.
    """

    def __init__(
        self,
        # Which modality to encode  ("eeg" | "fmri" | "auto")
        modality: str = "eeg",
        # AutoEncoderTemp params
        C_in: int = 64,
        C: int = 256,
        C_latent: int = 128,
        L: int = 4000,
        L_norm: Optional[int] = 1,
        kernel: str = "s4d",
        bidirectional: bool = False,
        num_blocks: int = 4,
        num_blocks_decoder: int = 2,
        num_lin_per_mlp: int = 2,
        embedding_dim: int = 1024,
        use_act_bottleneck: bool = False,
        use_temporal_mlp: bool = True,
        tmlp_layers: int = 2,
        tmlp_hidden: Optional[int] = None,
        tmlp_dropout: float = 0.1,
        tmlp_use_ln: bool = True,
        capacity_adapter_hidden_dim: Optional[int] = None,
        # fMRI specific (ignored when modality != fmri)
        fmri_C_in: Optional[int] = None,
        fmri_L: Optional[int] = None,
        **kwargs,
    ):
        super().__init__()
        self.modality = modality
        self.embedding_dim = embedding_dim
        if capacity_adapter_hidden_dim is not None and capacity_adapter_hidden_dim <= 0:
            raise ValueError("capacity_adapter_hidden_dim must be positive")
        self.capacity_adapter = (
            nn.Sequential(
                nn.Linear(embedding_dim, capacity_adapter_hidden_dim),
                nn.GELU(),
                nn.Linear(capacity_adapter_hidden_dim, embedding_dim),
            )
            if capacity_adapter_hidden_dim is not None
            else None
        )

        # Primary  (EEG or single-modality)
        self.ae = AutoEncoderTemp(
            C_in=C_in,
            C=C,
            C_latent=C_latent,
            L=L,
            L_norm=L_norm,
            kernel=kernel,
            bidirectional=bidirectional,
            num_blocks=num_blocks,
            num_blocks_decoder=num_blocks_decoder,
            num_lin_per_mlp=num_lin_per_mlp,
            use_act_bottleneck=use_act_bottleneck,
            use_temporal_mlp=use_temporal_mlp,
            tmlp_layers=tmlp_layers,
            tmlp_hidden=tmlp_hidden,
            tmlp_dropout=tmlp_dropout,
            tmlp_use_ln=tmlp_use_ln,
            embedding_dim=embedding_dim,
        )

        # Optional separate fMRI AE
        self.fmri_ae: Optional[AutoEncoderTemp] = None
        if fmri_C_in is not None and fmri_L is not None:
            self.fmri_ae = AutoEncoderTemp(
                C_in=fmri_C_in,
                C=C,
                C_latent=C_latent,
                L=fmri_L,
                L_norm=L_norm,
                kernel=kernel,
                bidirectional=bidirectional,
                num_blocks=num_blocks,
                num_blocks_decoder=num_blocks_decoder,
                num_lin_per_mlp=num_lin_per_mlp,
                use_act_bottleneck=use_act_bottleneck,
                use_temporal_mlp=use_temporal_mlp,
                tmlp_layers=tmlp_layers,
                tmlp_hidden=tmlp_hidden,
                tmlp_dropout=tmlp_dropout,
                tmlp_use_ln=tmlp_use_ln,
                embedding_dim=embedding_dim,
            )

        logger.info(
            f"S4AEBackbone  modality={modality}  "
            f"C_in={C_in}  C={C}  C_latent={C_latent}  L={L}  L_norm={L_norm}  "
            f"embed_dim={embedding_dim}  kernel={kernel}  blocks={num_blocks}"
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """
        Args:
            batch: {"eeg": [B,C,T], "fmri": [B,S,C], "video": [B,D], ...}
                   fMRI is [B, num_tr, voxels] = [B, S, C]
        Returns:
            {"embedding": [B,D], "latent": [B,D],
             "reconstruction": [B,C_in,L], "modality": str}
        """
        modality = self.modality

        # Auto-detect: prefer whichever modality is present
        if modality == "auto":
            if "eeg" in batch:
                modality = "eeg"
            elif "fmri" in batch:
                modality = "fmri"
            else:
                raise ValueError(f"No supported modality in batch keys: {list(batch.keys())}")

        if modality == "eeg":
            signal = batch["eeg"]  # [B, C_in=channels, L=time]
            xhat, z = self.ae(signal)
        elif modality == "fmri":
            signal = batch["fmri"]  # [B, C_in=num_tr, L=voxels]
            ae = self.fmri_ae if self.fmri_ae is not None else self.ae
            xhat, z = ae(signal)
        else:
            raise ValueError(f"Unknown modality: {modality}")

        if self.capacity_adapter is not None:
            z = z + self.capacity_adapter(z)

        return {
            "embedding": z,  # [B, embedding_dim]
            "latent": z,  # same (no separate latent space)
            "reconstruction": xhat,  # [B, C_in, L]
            "modality": modality,  # which modality was processed
        }
