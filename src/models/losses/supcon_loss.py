"""Supervised Contrastive Loss (SupCon) for multi-subject brain-image alignment.

Reference:
    Khosla et al., "Supervised Contrastive Learning", NeurIPS 2020.

Core idea for BrainBind:
    Multiple subjects watch the same video/image. In a batch, samples sharing
    the same stimulus (video_id) should be treated as POSITIVES, not negatives.
    InfoNCE treats every non-diagonal pair as negative — this penalises the
    model for correctly mapping two subjects' brain signals to the same video.

    SupCon fixes this by using stimulus labels to build a proper positive mask:
    all (brain_i, video_j) pairs where stimulus_i == stimulus_j are positives.

Usage:
    loss, logs = supcon(brain_embeddings, video_embeddings, labels=stimulus_ids)

    labels: [B] integer tensor — samples with the same label are positives.
    When labels=None, falls back to InfoNCE-style pair mode.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from typing import Optional, Tuple
import logging

from .contrastive_loss import all_gather_with_grad

logger = logging.getLogger(__name__)


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss with multi-subject positive grouping.

    When labels are provided, all samples sharing the same label (stimulus)
    form a positive group. The loss encourages all brain signals from
    different subjects viewing the same stimulus to cluster together,
    and all corresponding video embeddings to align with them.

    Args:
        temperature:  Scaling temperature (default 0.05, matching InfoNCE).
        base_temperature: Denominator temperature for loss scaling.
        gather_distributed: Gather embeddings across GPUs for more negatives.
        contrast_mode: 'all' — both views act as anchor. 'one' — only brain view.
    """

    def __init__(
        self,
        temperature: float = 0.05,
        base_temperature: float = 0.05,
        gather_distributed: bool = True,
        contrast_mode: str = "all",
        **kwargs,
    ):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature
        self.gather_distributed = gather_distributed
        self.contrast_mode = contrast_mode

        if kwargs:
            logger.debug(f"SupConLoss: ignoring extra kwargs: {list(kwargs.keys())}")

        logger.info(
            f"SupConLoss: temperature={temperature}, base_temperature={base_temperature}, "
            f"distributed={gather_distributed}, mode={contrast_mode}"
        )

    # -----------------------------------------------------------------
    @staticmethod
    def gather_embeddings(embeddings: torch.Tensor) -> torch.Tensor:
        """Gather embeddings across all distributed processes with gradient flow."""
        return all_gather_with_grad(embeddings)

    @staticmethod
    def gather_labels(labels: torch.Tensor) -> torch.Tensor:
        """Gather integer label tensors across all distributed processes (no grad needed)."""
        if not dist.is_initialized() or dist.get_world_size() == 1:
            return labels
        gathered = [torch.zeros_like(labels) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, labels.contiguous())
        return torch.cat(gathered, dim=0)

    # -----------------------------------------------------------------
    def forward(
        self,
        embeddings_a: torch.Tensor,
        embeddings_b: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """Compute SupCon loss.

        Args:
            embeddings_a: [B, D] L2-normalised brain embeddings.
            embeddings_b: [B, D] L2-normalised video/image embeddings.
            labels:       [B]    integer stimulus labels (same label = same stimulus).
                          If None, each pair (a_i, b_i) is a unique class (InfoNCE mode).

        Returns:
            loss:  scalar loss.
            logs:  dict with 'contrastive/loss', 'contrastive/acc', etc.
        """
        device = embeddings_a.device
        batch_size = embeddings_a.size(0)

        # ── Gather across GPUs (gradient-preserving via GatherLayer) ──
        if self.gather_distributed and dist.is_initialized() and dist.get_world_size() > 1:
            a_all = self.gather_embeddings(embeddings_a)
            b_all = self.gather_embeddings(embeddings_b)
            if labels is not None:
                labels_all = self.gather_labels(labels)
            else:
                labels_all = None
            offset = dist.get_rank() * batch_size
        else:
            a_all = embeddings_a
            b_all = embeddings_b
            labels_all = labels
            offset = 0

        N = a_all.size(0)  # total samples across GPUs

        # ── Stack two views: [2N, D] ──
        # View 0..N-1 = brain embeddings, View N..2N-1 = video embeddings
        features = torch.cat([a_all, b_all], dim=0)

        # ── Build positive mask [2N, 2N] ──
        # mask[i,j] = 1 iff sample i and j share the same stimulus
        if labels_all is not None:
            # Same stimulus → positive pair (across both views)
            lbl = labels_all.unsqueeze(1)  # [N, 1]
            eq = (lbl == lbl.T).float()  # [N, N]
            mask = eq.repeat(2, 2)  # [2N, 2N]
        else:
            # Pair-mode fallback: only (i, i+N) are positives
            mask = torch.eye(N, device=device).repeat(2, 2)

        # Remove self-contrast (diagonal)
        logits_mask = torch.ones(2 * N, 2 * N, device=device)
        logits_mask.fill_diagonal_(0)
        mask = mask * logits_mask  # positives excluding self

        # ── Anchor selection ──
        if self.contrast_mode == "one":
            # Only brain embeddings (first N) as anchors
            anchor_features = features[:N]
            mask = mask[:N]
            logits_mask = logits_mask[:N]
        else:
            anchor_features = features

        # ── Compute logits [anchors, 2N] ──
        sim = torch.matmul(anchor_features, features.T) / self.temperature

        # Numerical stability: subtract max
        logits_max, _ = sim.max(dim=1, keepdim=True)
        logits = sim - logits_max.detach()

        # Zero out self-connections
        logits = logits * logits_mask

        # ── SupCon loss: mean log-prob over positives ──
        exp_logits = torch.exp(logits) * logits_mask
        log_sum_exp = torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

        log_prob = logits - log_sum_exp
        n_positives = mask.sum(dim=1).clamp(min=1.0)
        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / n_positives

        loss = -(self.base_temperature / self.temperature) * mean_log_prob_pos
        loss = loss.mean()

        # ── Metrics ──
        with torch.no_grad():
            # Brain→Video retrieval accuracy
            # For each brain embedding, find the most similar video embedding
            sim_ab = (
                torch.matmul(
                    a_all[offset : offset + batch_size],
                    b_all.T,
                )
                / self.temperature
            )

            if labels_all is not None:
                # "Correct" = predicted video has same stimulus label as the brain
                local_labels = labels_all[offset : offset + batch_size]  # [B]
                preds = sim_ab.argmax(dim=1)  # indices into b_all
                pred_labels = labels_all[preds]
                acc = (pred_labels == local_labels).float().mean()

                # Count unique stimuli and avg positives per sample
                n_unique = len(labels_all.unique())
                avg_pos = (labels_all.unsqueeze(0) == labels_all.unsqueeze(1)).float().sum(1).mean()
            else:
                preds = sim_ab.argmax(dim=1)
                targets = torch.arange(offset, offset + batch_size, device=device)
                acc = (preds == targets).float().mean()
                n_unique = N
                avg_pos = 1.0

        logs = {
            "contrastive/loss": loss.item(),
            "contrastive/acc": acc.item(),
            "contrastive/temperature": self.temperature,
            "contrastive/n_unique_stimuli": int(n_unique) if labels_all is not None else N,
            "contrastive/avg_positives": float(avg_pos),
        }

        return loss, logs
