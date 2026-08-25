"""
BrainToPromptMapper — maps a brain embedding to SDXL prompt-embedding space.

SDXL conditioning shape recap:
    prompt_embeds:        [B, 77, 2048]   (concat of OpenCLIP-G [1280] + CLIP-L [768])
    pooled_prompt_embeds: [B, 1280]       (OpenCLIP-G pooled output)

We learn two small MLPs:
    f_seq:   brain_embed → [77, 2048]
    f_pool:  brain_embed → [1280]

Supervised by CLIP / OpenCLIP image-encoder features of the ground truth video
key frames (the original SDXL text-encoder output of the *caption* would work
too, but image features are higher-fidelity and stimulus-aligned).

This module is dataset / brain-backbone agnostic — only depends on the
brain-embedding dimension.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class BrainToPromptMapper(nn.Module):
    """
    Map a brain embedding to SDXL conditioning vectors.

    Args:
        brain_dim:       Dimensionality of the input brain embedding (2048 for
                         Omni, 1024 for ImageBind).
        hidden_dim:      Width of the shared MLP trunk.
        n_tokens:        Number of prompt tokens (SDXL uses 77).
        token_dim:       Per-token prompt embedding dim (SDXL uses 2048).
        pooled_dim:      Pooled prompt embedding dim (SDXL uses 1280).
        n_trunk_layers:  Depth of the shared trunk.
        dropout:         Dropout rate.
    """

    def __init__(
        self,
        brain_dim: int = 2048,
        hidden_dim: int = 1024,
        n_tokens: int = 77,
        token_dim: int = 2048,
        pooled_dim: int = 1280,
        n_trunk_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.brain_dim = brain_dim
        self.n_tokens = n_tokens
        self.token_dim = token_dim
        self.pooled_dim = pooled_dim

        # Shared trunk
        trunk = []
        prev = brain_dim
        for _ in range(n_trunk_layers):
            trunk += [
                nn.Linear(prev, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            prev = hidden_dim
        self.trunk = nn.Sequential(*trunk)

        # Sequence head: hidden → n_tokens * token_dim   then reshape
        self.seq_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, n_tokens * token_dim),
        )
        # Pooled head: hidden → pooled_dim
        self.pool_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, pooled_dim),
        )

    def forward(
        self, brain_embed: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            brain_embed: [B, brain_dim]

        Returns:
            prompt_embeds:        [B, n_tokens, token_dim]
            pooled_prompt_embeds: [B, pooled_dim]
        """
        h = self.trunk(brain_embed)                              # [B, H]
        seq = self.seq_head(h).view(
            -1, self.n_tokens, self.token_dim
        )                                                         # [B, 77, 2048]
        pooled = self.pool_head(h)                                # [B, 1280]
        return seq, pooled
