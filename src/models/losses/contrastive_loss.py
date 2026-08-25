"""Contrastive loss functions."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


class GatherLayer(torch.autograd.Function):
    """all_gather with gradient flow preserved for the local rank.

    Standard dist.all_gather() fills pre-allocated zero tensors in-place and
    returns None, so gathered tensors have no grad_fn.  This breaks backward
    when the loss is built entirely from gathered features (e.g. SupCon).

    This implementation follows the SimCLR / CLIP convention:
    - Forward:  gather tensors from all ranks (same as dist.all_gather)
    - Backward: gradient for rank i's input = grads[i] (each rank only
                receives its own gradient slice, sum-reduced from all ranks).
    """

    @staticmethod
    def forward(ctx, tensor: torch.Tensor):
        ctx.save_for_backward(tensor)
        gathered = [torch.zeros_like(tensor) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, tensor.contiguous())
        return tuple(gathered)

    @staticmethod
    def backward(ctx, *grads):
        # grads[i] is the upstream gradient for gathered[i]
        # Only the gradient for our own rank's input flows back
        (tensor,) = ctx.saved_tensors
        grad = grads[dist.get_rank()]
        # All-reduce so every rank updates correctly when loss is averaged
        dist.all_reduce(grad)
        return grad


def all_gather_with_grad(tensor: torch.Tensor) -> torch.Tensor:
    """Gather tensor across all ranks, preserving gradient for autograd."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return tensor
    return torch.cat(GatherLayer.apply(tensor), dim=0)


class InfoNCELoss(nn.Module):
    """
    InfoNCE loss for contrastive learning.

    Supports distributed training with cross-GPU negatives.
    Uses GatherLayer so gradients flow correctly through gathered embeddings.
    """

    def __init__(
        self,
        temperature: float = 0.07,
        gather_distributed: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.temperature = temperature
        self.gather_distributed = gather_distributed

        if kwargs:
            logger.debug(f"InfoNCE Loss: ignoring extra kwargs: {list(kwargs.keys())}")

        logger.info(f"InfoNCE Loss: temperature={temperature}, distributed={gather_distributed}")

    @staticmethod
    def gather_embeddings(embeddings: torch.Tensor) -> torch.Tensor:
        """Gather embeddings from all GPUs with gradient flow."""
        return all_gather_with_grad(embeddings)

    def forward(
        self,
        embeddings_a: torch.Tensor,
        embeddings_b: torch.Tensor,
        labels: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute InfoNCE loss.

        Args:
            embeddings_a: (batch, dim) normalized embeddings from modality A
            embeddings_b: (batch, dim) normalized embeddings from modality B
            labels: (batch,) IGNORED — accepted for interface compatibility with SupConLoss

        Returns:
            loss: Scalar loss value
            logs: Dictionary of metrics for logging
        """
        batch_size = embeddings_a.size(0)
        device = embeddings_a.device

        # Gather embeddings from all GPUs if distributed (gradient-preserving)
        if self.gather_distributed and dist.is_initialized() and dist.get_world_size() > 1:
            embeddings_a_all = self.gather_embeddings(embeddings_a)
            embeddings_b_all = self.gather_embeddings(embeddings_b)

            global_batch_size = embeddings_a_all.size(0)
            offset = dist.get_rank() * batch_size
        else:
            embeddings_a_all = embeddings_a
            embeddings_b_all = embeddings_b
            global_batch_size = batch_size
            offset = 0

        # Compute similarity matrix
        logits = torch.matmul(embeddings_a, embeddings_b_all.T) / self.temperature

        # Labels: diagonal elements are positives
        labels = torch.arange(offset, offset + batch_size, device=device)

        # Compute cross-entropy loss
        loss_a = F.cross_entropy(logits, labels)

        # Symmetric loss (b -> a)
        logits_t = torch.matmul(embeddings_b, embeddings_a_all.T) / self.temperature
        loss_b = F.cross_entropy(logits_t, labels)

        loss = (loss_a + loss_b) / 2

        # Compute accuracy
        with torch.no_grad():
            pred_a = logits.argmax(dim=1)
            acc_a = (pred_a == labels).float().mean()

            pred_b = logits_t.argmax(dim=1)
            acc_b = (pred_b == labels).float().mean()

            acc = (acc_a + acc_b) / 2

        logs = {
            "contrastive/loss": loss.item(),
            "contrastive/acc": acc.item(),
            "contrastive/temperature": self.temperature,
            "contrastive/n_unique_stimuli": global_batch_size,
            "contrastive/avg_positives": 1.0,
        }

        return loss, logs


class NTXentLoss(nn.Module):
    """Alias for InfoNCE (NT-Xent is same as InfoNCE)."""

    def __init__(self, **kwargs):
        super().__init__()
        self.infonce = InfoNCELoss(**kwargs)

    def forward(self, embeddings_a: torch.Tensor, embeddings_b: torch.Tensor):
        return self.infonce(embeddings_a, embeddings_b)
