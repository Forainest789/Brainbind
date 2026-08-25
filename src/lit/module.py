"""BrainBind model wrapper (plain nn.Module, used with HuggingFace Accelerate)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from typing import Dict, Any, Optional, Tuple, List
import logging

from src.models.factory import build_model
from src.lit.metrics import RetrievalMetrics, AlignmentMetrics, ReconstructionMetrics

logger = logging.getLogger(__name__)


def _zscore(x: torch.Tensor) -> torch.Tensor:
    """Per-sample, per-channel z-score along the last dimension.
    Matches BRIANBIND's normalize_brain_signal(mode='target').

    Works for any shape where the last dim is the "data" dimension:
      EEG:  [B, channels, time]       → z-score along time  (dim=-1)
      fMRI: [B, num_tr, voxels]       → z-score along voxels (dim=-1)
    """
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True)
    return (x - mean) / (std + 1e-6)


class BrainBindModule(nn.Module):
    """
    Unified nn.Module wrapper for BrainBind experiments.
    Used with HuggingFace Accelerate (no Lightning Trainer dependency).

    Supports:
        - Contrastive learning only
        - Reconstruction only
        - Joint training (contrastive + reconstruction)
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg

        # Build model components via factory
        components = build_model(cfg.model)

        self.backbone = components["backbone"]
        self.training_mode = components["training_mode"]
        self.contrastive_weight = components["contrastive_weight"]
        self.reconstruction_weight = components["reconstruction_weight"]

        self.contrastive_loss_fn = components.get("contrastive_loss", None)

        self.reconstruction_loss_fn = components.get("reconstruction_loss", None)

        # Non-parameter metric helpers
        self.retrieval_metrics = RetrievalMetrics()
        self.alignment_metrics = AlignmentMetrics()
        self.reconstruction_metrics = ReconstructionMetrics()

        # EEG ROI channel selection (matching BRIANBIND visual cortex ROI)
        roi = cfg.model.get("eeg_roi_indices", None)
        self.eeg_roi_indices = list(roi) if roi is not None else None

        # Input normalization before backbone (BRIANBIND: norm_input=true)
        self.norm_input = bool(cfg.model.get("norm_input", False))

        # Label mode for contrastive loss (controlled via experiment config)
        #   "stim_label" - use globally-consistent integer labels pre-computed by dataset
        #   "video_id"   - per-batch on-the-fly encoding from video_id strings
        self.label_mode = str(cfg.model.get("label_mode", "stim_label"))

        # Per-modality InfoNCE for JointDualBackbone:
        #   When the backbone exposes eeg_embedding / fmri_embedding (e.g.
        #   JointDualBackbone), align EACH modality independently to the same
        #   video anchor → at inference, either modality alone is decodable.
        # Weights default to 0 → off (preserves existing behavior); set them
        # to e.g. 0.5 in the experiment yaml to activate.
        self.per_modality_contrastive_weight = float(
            cfg.model.get("per_modality_contrastive_weight", 0.0)
        )

        # Print parameter summary (like train_brainbind.py)
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info("=" * 60)
        logger.info("Model Parameters:")
        logger.info(f"  Total:       {total:,}")
        logger.info(f"  Trainable:   {trainable:,}")
        logger.info(f"  Frozen:      {total - trainable:,}")
        logger.info(f"  Mode:        {self.training_mode}")
        logger.info(f"  Label mode:  {self.label_mode}")
        logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Forward  (goes through DDP when wrapped by Accelerate)
    # Matches BRIANBIND train_brainbind.py logic:
    #   1. ROI channel selection
    #   2. Input z-score normalization
    #   3. Backbone forward
    #   4. Contrastive: brain_embed ↔ video_embed (NOT batch-split)
    #   5. Reconstruction: L1(model_output, normalized_input)
    # ------------------------------------------------------------------
    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        batch = dict(batch)  # shallow copy — never mutate DataLoader's dict
        device = next(self.parameters()).device

        # ── 1. EEG ROI channel selection ──
        if self.eeg_roi_indices is not None and "eeg" in batch:
            idx = self.eeg_roi_indices
            batch["eeg"] = batch["eeg"][:, idx, :]

        # ── 2. Input z-score normalization (BRIANBIND: norm_input=true) ──
        if self.norm_input:
            if "eeg" in batch:
                batch["eeg"] = _zscore(batch["eeg"])
            if "fmri" in batch:
                batch["fmri"] = _zscore(batch["fmri"])

        # ── 3. Backbone forward ──
        outputs = self.backbone(batch)

        losses: List[torch.Tensor] = []
        logs: Dict[str, float] = {}
        emb_a = emb_b = None

        # ── 4. Contrastive: brain ↔ video ──
        # (BRIANBIND: loss_fn(F.normalize(latent), F.normalize(video), labels))
        if self.contrastive_weight > 0 and self.contrastive_loss_fn is not None and "video" in batch:
            brain_embed = outputs["embedding"]  # [B, embed_dim]
            video_embed = batch["video"]  # [B, video_dim]

            # L2 normalize (matches BRIANBIND)
            brain_norm = F.normalize(brain_embed, dim=-1)
            video_norm = F.normalize(video_embed, dim=-1)

            # ── Build stimulus labels from video_id ──
            # Multiple subjects viewing the same stimulus share the same video_id.
            # Convert video_id strings to integer labels so that SupConLoss
            # treats same-stimulus samples as positives (many-to-one).
            #
            # Prefer pre-computed stim_label (globally consistent across all
            # batches) over per-batch on-the-fly conversion.
            stim_labels = None
            if self.label_mode == "stim_label":
                # Use globally-consistent integer labels pre-computed by the dataset
                if "stim_label" in batch:
                    stim_labels = batch["stim_label"].to(device=device, dtype=torch.long)
                elif "video_id" in batch:
                    # Fallback if stim_label not present in batch
                    video_ids = batch["video_id"]  # list of strings
                    unique_ids = list(dict.fromkeys(video_ids))  # preserve order, deduplicate
                    id_to_label = {vid: i for i, vid in enumerate(unique_ids)}
                    stim_labels = torch.tensor(
                        [id_to_label[vid] for vid in video_ids],
                        device=device,
                        dtype=torch.long,
                    )
            elif self.label_mode == "video_id" and "video_id" in batch:
                # Per-batch on-the-fly encoding from video_id strings (legacy / debug)
                video_ids = batch["video_id"]  # list of strings
                unique_ids = list(dict.fromkeys(video_ids))  # preserve order, deduplicate
                id_to_label = {vid: i for i, vid in enumerate(unique_ids)}
                stim_labels = torch.tensor(
                    [id_to_label[vid] for vid in video_ids],
                    device=device,
                    dtype=torch.long,
                )

            vc_loss, vc_logs = self.contrastive_loss_fn(
                brain_norm,
                video_norm,
                labels=stim_labels,
            )
            losses.append(self.contrastive_weight * vc_loss)
            logs["vc"] = vc_loss.item()
            logs["vc_acc"] = vc_logs.get("contrastive/acc", 0.0)
            # Stimulus grouping info (always present for both InfoNCE and SupCon)
            logs["n_stim"] = vc_logs.get("contrastive/n_unique_stimuli", 0)
            logs["avg_pos"] = vc_logs.get("contrastive/avg_positives", 0.0)

            emb_a = brain_norm
            emb_b = video_norm

            # ── 4b. Per-modality InfoNCE (Joint-Dual style) ──
            # Align EEG-alone and fMRI-alone embeddings to the SAME video anchor
            # so that at inference either modality is independently decodable.
            if self.per_modality_contrastive_weight > 0:
                for mod_key in ("eeg_embedding", "fmri_embedding"):
                    if mod_key in outputs:
                        mod_emb = outputs[mod_key]
                        mod_norm = F.normalize(mod_emb, dim=-1)
                        mod_loss, mod_logs = self.contrastive_loss_fn(
                            mod_norm, video_norm, labels=stim_labels
                        )
                        tag = mod_key.replace("_embedding", "")  # eeg / fmri
                        losses.append(
                            self.per_modality_contrastive_weight * mod_loss
                        )
                        logs[f"vc_{tag}"] = mod_loss.item()
                        logs[f"vc_{tag}_acc"] = mod_logs.get(
                            "contrastive/acc", 0.0
                        )

        # ── 5. Reconstruction ──
        has_rec_loss = self.reconstruction_loss_fn is not None
        has_rec_weight = self.reconstruction_weight > 0

        if has_rec_loss and has_rec_weight:
            recons, targets = {}, {}

            # Case A: DualTransformer-style — backbone returns dict of per-modality
            # reconstructions AND explicit reconstruction targets (projected-input space)
            if isinstance(outputs.get("reconstruction"), dict):
                recons = outputs["reconstruction"]
                targets = outputs.get("reconstruction_targets", {})
                # If targets not provided by backbone, fall back to batch
                if not targets:
                    for mod in recons:
                        if mod in batch:
                            targets[mod] = batch[mod]

            # Case B: S4AE-style — backbone returns a single reconstruction tensor
            elif "reconstruction" in outputs:
                backbone_rec = outputs["reconstruction"]  # [B, C_in, L]
                rec_mod = outputs.get("modality", None)
                if rec_mod and rec_mod in batch:
                    recons[rec_mod] = backbone_rec
                    targets[rec_mod] = batch[rec_mod]
                elif "eeg" in batch:
                    recons["eeg"] = backbone_rec
                    targets["eeg"] = batch["eeg"]
                elif "fmri" in batch:
                    recons["fmri"] = backbone_rec
                    targets["fmri"] = batch["fmri"]

            # When norm_input=True the batch signals are already z-scored;
            # the model reconstructs the z-scored version → compare directly.
            # When norm_input=False, z-score both sides for a fair loss.
            # Skip z-scoring if reconstruction targets are NOT raw brain data
            # (e.g. DualTransformer's projected-input targets are already processed).
            is_projected_target = isinstance(outputs.get("reconstruction"), dict)
            if not self.norm_input and not is_projected_target:
                for k in list(recons.keys()):
                    recons[k] = _zscore(recons[k])
                    targets[k] = _zscore(targets[k])

            if recons:
                try:
                    rec_loss, rec_logs = self.reconstruction_loss_fn(recons, targets)
                    if rec_loss.item() > 0:
                        losses.append(self.reconstruction_weight * rec_loss)
                    logs["rec"] = rec_loss.item()
                    for rk, rv in rec_logs.items():
                        logs[rk] = rv
                except RuntimeError as e:
                    logger.warning(f"Reconstruction loss failed: {e}. Skipping rec loss this step.")

        # ── total ──
        if losses:
            total_loss = sum(losses)
        else:
            total_loss = torch.tensor(0.0, device=device, requires_grad=True)
        logs["total"] = total_loss.item()

        return {
            "loss": total_loss,
            "logs": logs,
            "emb_a": emb_a.detach() if emb_a is not None else None,
            "emb_b": emb_b.detach() if emb_b is not None else None,
        }

    # ------------------------------------------------------------------
    # Convenience: backbone-only forward (for embedding extraction)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def encode(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Return raw backbone outputs without loss computation."""
        return self.backbone(batch)
