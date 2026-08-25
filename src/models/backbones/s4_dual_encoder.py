"""S4 dual encoder backbone for EEG/fMRI shared-video alignment.

This module makes the intended S4 design explicit: EEG and fMRI are encoded by
two independent S4AE branches, then fused in the same contract used by
JointDualBackbone. It is a convenience wrapper around S4AEBackbone rather than a
new training path.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from src.models.backbones.joint_dual import JointDualBackbone
from src.models.backbones.s4ae import S4AEBackbone

logger = logging.getLogger(__name__)


class S4DualEncoderBackbone(JointDualBackbone):
    """Two independent S4AE encoders for EEG and fMRI.

    Input/output contract:
        - EEG input:  batch["eeg"]  shaped [B, eeg_C_in, eeg_L]
        - fMRI input: batch["fmri"] shaped [B, fmri_C_in, fmri_L]
        - Returns embedding, eeg_embedding, fmri_embedding, reconstruction dict,
          reconstruction_targets dict, and modality, matching BrainBindModule.
    """

    def __init__(
        self,
        embed_dim: int = 2048,
        fuse_mode: str = "mean",
        return_per_modality: bool = True,
        eeg_C_in: int = 64,
        eeg_L: int = 4000,
        fmri_C_in: int = 5,
        fmri_L: int = 18926,
        C: int = 32,
        C_latent: int = 64,
        L_norm: Optional[int] = 512,
        kernel: str = "s4d",
        bidirectional: bool = False,
        num_blocks: int = 4,
        num_blocks_decoder: int = 2,
        num_lin_per_mlp: int = 2,
        use_act_bottleneck: bool = False,
        use_temporal_mlp: bool = True,
        tmlp_layers: int = 2,
        tmlp_hidden: Optional[int] = None,
        tmlp_dropout: float = 0.1,
        tmlp_use_ln: bool = True,
        eeg_C: Optional[int] = None,
        eeg_C_latent: Optional[int] = None,
        fmri_C: Optional[int] = None,
        fmri_C_latent: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        eeg_encoder = S4AEBackbone(
            modality="eeg",
            C_in=eeg_C_in,
            C=C if eeg_C is None else eeg_C,
            C_latent=C_latent if eeg_C_latent is None else eeg_C_latent,
            L=eeg_L,
            L_norm=L_norm,
            kernel=kernel,
            bidirectional=bidirectional,
            num_blocks=num_blocks,
            num_blocks_decoder=num_blocks_decoder,
            num_lin_per_mlp=num_lin_per_mlp,
            embedding_dim=embed_dim,
            use_act_bottleneck=use_act_bottleneck,
            use_temporal_mlp=use_temporal_mlp,
            tmlp_layers=tmlp_layers,
            tmlp_hidden=tmlp_hidden,
            tmlp_dropout=tmlp_dropout,
            tmlp_use_ln=tmlp_use_ln,
        )

        fmri_encoder = S4AEBackbone(
            modality="fmri",
            C_in=fmri_C_in,
            C=C if fmri_C is None else fmri_C,
            C_latent=C_latent if fmri_C_latent is None else fmri_C_latent,
            L=fmri_L,
            L_norm=L_norm,
            kernel=kernel,
            bidirectional=bidirectional,
            num_blocks=num_blocks,
            num_blocks_decoder=num_blocks_decoder,
            num_lin_per_mlp=num_lin_per_mlp,
            embedding_dim=embed_dim,
            use_act_bottleneck=use_act_bottleneck,
            fmri_C_in=fmri_C_in,
            fmri_L=fmri_L,
            use_temporal_mlp=use_temporal_mlp,
            tmlp_layers=tmlp_layers,
            tmlp_hidden=tmlp_hidden,
            tmlp_dropout=tmlp_dropout,
            tmlp_use_ln=tmlp_use_ln,
        )

        super().__init__(
            eeg_encoder=eeg_encoder,
            fmri_encoder=fmri_encoder,
            embed_dim=embed_dim,
            fuse_mode=fuse_mode,
            return_per_modality=return_per_modality,
            **kwargs,
        )

        logger.info(
            "S4DualEncoderBackbone: eeg=[C_in=%s,L=%s] fmri=[C_in=%s,L=%s] "
            "C=%s C_latent=%s L_norm=%s embed_dim=%s fuse=%s",
            eeg_C_in,
            eeg_L,
            fmri_C_in,
            fmri_L,
            C,
            C_latent,
            L_norm,
            embed_dim,
            fuse_mode,
        )
