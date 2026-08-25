"""
MLP Baseline Backbone.

A simple multi-layer perceptron encoder/decoder with no temporal modeling.
Used as a paper baseline to quantify the contribution of S4AE / DualTransformer
over a structure-free encoder.

Interface is identical to S4AEBackbone:
    forward(batch) → {"embedding": [B,D], "reconstruction": [B,C,L], "modality": str}

Config reference: configs/model/mlp_baseline.yaml
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class _MLPEncoder(nn.Module):
    """Flatten → stack of Linear + (optional LN) + GELU + Dropout → embed_dim."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        embed_dim: int,
        dropout: float = 0.1,
        use_ln: bool = True,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = [nn.Flatten()]
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            if use_ln:
                layers.append(nn.LayerNorm(h))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, embed_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _MLPDecoder(nn.Module):
    """embed_dim → reverse hidden stack → output_dim; reshape to original input shape."""

    def __init__(
        self,
        embed_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        dropout: float = 0.1,
        use_ln: bool = True,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        prev = embed_dim
        for h in reversed(hidden_dims):
            layers.append(nn.Linear(prev, h))
            if use_ln:
                layers.append(nn.LayerNorm(h))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
        out = self.net(z)             # [B, output_dim]
        return out.view(target_shape) # [B, C, T] or [B, num_tr, V]


class MLPBaseline(nn.Module):
    """
    Simple MLP encoder + decoder for brain signal encoding.

    Supports EEG or fMRI (single modality per instance).

    Args:
        input_channels: Number of input channels (EEG: 16/64, fMRI: num_tr).
        input_length:   Sequence length per channel (EEG: 4000, fMRI: num_voxels).
        hidden_dims:    List of hidden layer widths (e.g. [2048, 1024]).
        embed_dim:      Output embedding dimension (must match video feature dim).
        dropout:        Dropout probability.
        use_ln:         Use LayerNorm after each hidden layer (recommended).
        modality:       "eeg" | "fmri" | "auto" (auto prefers EEG).
    """

    def __init__(
        self,
        input_channels: int,
        input_length: int,
        hidden_dims: List[int],
        embed_dim: int = 2048,
        dropout: float = 0.1,
        use_ln: bool = True,
        modality: str = "eeg",
        **kwargs: Any,          # absorb extra Hydra keys gracefully
    ) -> None:
        super().__init__()

        self.modality = modality
        self.input_channels = input_channels
        self.input_length = input_length
        self.embed_dim = embed_dim

        flat_dim = input_channels * input_length
        self.encoder = _MLPEncoder(flat_dim, hidden_dims, embed_dim, dropout, use_ln)
        self.decoder = _MLPDecoder(embed_dim, hidden_dims, flat_dim, dropout, use_ln)

        n_params = sum(p.numel() for p in self.parameters())
        logger.info(
            f"MLPBaseline: {input_channels}ch × {input_length}t → "
            f"flatten({flat_dim}) → {hidden_dims} → embed({embed_dim}) | "
            f"params={n_params:,}"
        )

    # ------------------------------------------------------------------
    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """
        Returns:
            embedding:      [B, embed_dim]
            reconstruction: [B, input_channels, input_length]
            modality:       str ("eeg" or "fmri")
        """
        mod = self._pick_modality(batch)
        x = batch[mod]              # [B, C, T]  or  [B, num_tr, V]
        orig_shape = x.shape

        embedding = self.encoder(x)                         # [B, embed_dim]
        reconstruction = self.decoder(embedding, orig_shape)  # restored shape

        return {
            "embedding": embedding,
            "reconstruction": reconstruction,
            "modality": mod,
        }

    def encode(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.forward(batch)["embedding"]

    # ------------------------------------------------------------------
    def _pick_modality(self, batch: Dict[str, torch.Tensor]) -> str:
        if self.modality == "auto":
            if "eeg" in batch:
                return "eeg"
            if "fmri" in batch:
                return "fmri"
            raise ValueError(f"MLPBaseline(auto): no 'eeg' or 'fmri' in batch keys {list(batch.keys())}")
        if self.modality not in batch:
            raise ValueError(
                f"MLPBaseline: modality='{self.modality}' not found in batch. "
                f"Batch keys: {list(batch.keys())}"
            )
        return self.modality
