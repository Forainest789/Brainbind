"""Metrics for evaluation."""

import torch
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class RetrievalMetrics:
    """Metrics for retrieval tasks (contrastive learning evaluation)."""

    @staticmethod
    def _similarity_and_positives(
        embeddings_a: torch.Tensor,
        embeddings_b: torch.Tensor,
        query_labels: Optional[torch.Tensor] = None,
        target_labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build similarity matrix and binary relevance mask."""
        sim_matrix = torch.matmul(embeddings_a, embeddings_b.T)  # (N, M)

        N, M = sim_matrix.shape
        if query_labels is not None and target_labels is not None:
            query_labels = query_labels.to(sim_matrix.device).view(-1)
            target_labels = target_labels.to(sim_matrix.device).view(-1)
            if query_labels.numel() != N or target_labels.numel() != M:
                raise ValueError(
                    "Label lengths must match embedding counts: "
                    f"query_labels={query_labels.numel()} N={N}, "
                    f"target_labels={target_labels.numel()} M={M}"
                )
            positives = query_labels[:, None] == target_labels[None, :]
        else:
            if N != M:
                raise ValueError(
                    "One-to-one retrieval requires equal query/target counts. "
                    "Pass query_labels and target_labels for label-aware retrieval."
                )
            positives = torch.eye(N, dtype=torch.bool, device=sim_matrix.device)

        return sim_matrix, positives

    @staticmethod
    def recall_at_k(
        embeddings_a: torch.Tensor,
        embeddings_b: torch.Tensor,
        k_values: list = [1, 5, 10],
        query_labels: Optional[torch.Tensor] = None,
        target_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """
        Compute Recall@K for retrieval.

        Args:
            embeddings_a: (N, D) query embeddings
            embeddings_b: (N, D) target embeddings
            k_values: List of K values
            query_labels: optional (N,) labels for query embeddings.
            target_labels: optional (N,) labels for target embeddings.
                If both are provided, any retrieved target with the same label
                is counted as correct. If omitted, the diagonal i->i pair is
                the only positive, preserving one-to-one retrieval behavior.

        Returns:
            Dictionary of Recall@K metrics
        """
        sim_matrix, positives = RetrievalMetrics._similarity_and_positives(
            embeddings_a,
            embeddings_b,
            query_labels=query_labels,
            target_labels=target_labels,
        )

        M = sim_matrix.shape[1]

        metrics = {}

        # For each query
        for k in k_values:
            k_eff = min(int(k), M)
            # Get top-K indices
            _, top_k_indices = sim_matrix.topk(k_eff, dim=1)  # (N, K)

            # Check if any positive target is in top-K
            hits = positives.gather(1, top_k_indices).any(dim=1)  # (N,)

            recall = hits.float().mean().item()
            metrics[f"recall@{k}"] = recall

        return metrics

    @staticmethod
    def ranking_metrics(
        embeddings_a: torch.Tensor,
        embeddings_b: torch.Tensor,
        ndcg_k_values: list = [10],
        query_labels: Optional[torch.Tensor] = None,
        target_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """
        Compute ranking metrics for retrieval.

        Metrics:
            - MRR: reciprocal rank of the first positive target.
            - mAP: mean average precision over all positive targets.
            - nDCG@K: normalized discounted cumulative gain with binary
              relevance. Label-aware retrieval treats all same-label targets
              as positives; otherwise the diagonal pair is the only positive.

        Args:
            embeddings_a: (N, D) query embeddings
            embeddings_b: (N, D) target embeddings
            ndcg_k_values: K values for nDCG@K

        Returns:
            Dictionary with mrr, map, and ndcg@K entries.
        """
        sim_matrix, positives = RetrievalMetrics._similarity_and_positives(
            embeddings_a,
            embeddings_b,
            query_labels=query_labels,
            target_labels=target_labels,
        )

        N, M = sim_matrix.shape
        sorted_indices = torch.argsort(sim_matrix, dim=1, descending=True)
        ranked_relevance = positives.gather(1, sorted_indices).float()
        positive_counts = positives.sum(dim=1).float()
        has_positive = positive_counts > 0

        rank_positions = torch.arange(1, M + 1, device=sim_matrix.device).float()

        # MRR
        positive_rank_mask = ranked_relevance.bool()
        first_positive = torch.where(
            positive_rank_mask.any(dim=1),
            positive_rank_mask.float().argmax(dim=1).float() + 1.0,
            torch.zeros(N, device=sim_matrix.device),
        )
        reciprocal_rank = torch.where(
            has_positive,
            1.0 / first_positive.clamp_min(1.0),
            torch.zeros_like(first_positive),
        )

        # Average precision
        cumulative_hits = ranked_relevance.cumsum(dim=1)
        precision_at_rank = cumulative_hits / rank_positions.view(1, -1)
        ap = (precision_at_rank * ranked_relevance).sum(dim=1)
        ap = torch.where(
            has_positive,
            ap / positive_counts.clamp_min(1.0),
            torch.zeros_like(ap),
        )

        metrics = {
            "mrr": reciprocal_rank.mean().item(),
            "map": ap.mean().item(),
        }

        for k in ndcg_k_values:
            k_eff = min(int(k), M)
            gains = ranked_relevance[:, :k_eff]
            discounts = 1.0 / torch.log2(
                torch.arange(2, k_eff + 2, device=sim_matrix.device).float()
            )
            dcg = (gains * discounts.view(1, -1)).sum(dim=1)

            ideal_counts = torch.minimum(
                positive_counts.long(),
                torch.full_like(positive_counts.long(), k_eff),
            )
            ideal = torch.zeros_like(dcg)
            for n_pos in ideal_counts.unique():
                n_int = int(n_pos.item())
                if n_int <= 0:
                    continue
                mask = ideal_counts == n_pos
                ideal[mask] = discounts[:n_int].sum()

            ndcg = torch.where(ideal > 0, dcg / ideal, torch.zeros_like(dcg))
            metrics[f"ndcg@{k}"] = ndcg.mean().item()

        return metrics

    @staticmethod
    def mean_reciprocal_rank(
        embeddings_a: torch.Tensor,
        embeddings_b: torch.Tensor,
        query_labels: Optional[torch.Tensor] = None,
        target_labels: Optional[torch.Tensor] = None,
    ) -> float:
        """Compute Mean Reciprocal Rank (MRR)."""
        return RetrievalMetrics.ranking_metrics(
            embeddings_a,
            embeddings_b,
            ndcg_k_values=[],
            query_labels=query_labels,
            target_labels=target_labels,
        )["mrr"]


class AlignmentMetrics:
    """Metrics for representation quality (alignment and uniformity)."""

    @staticmethod
    def alignment(
        embeddings_a: torch.Tensor,
        embeddings_b: torch.Tensor,
        alpha: float = 2.0,
    ) -> float:
        """
        Compute alignment metric (lower is better).

        Measures how close positive pairs are.
        """
        # Normalize
        embeddings_a = F.normalize(embeddings_a, p=2, dim=-1)
        embeddings_b = F.normalize(embeddings_b, p=2, dim=-1)

        # Compute pairwise distances for positive pairs (diagonal)
        distances = (embeddings_a - embeddings_b).norm(p=2, dim=-1).pow(alpha)
        alignment = distances.mean().item()

        return alignment

    @staticmethod
    def uniformity(embeddings: torch.Tensor, t: float = 2.0) -> float:
        """
        Compute uniformity metric (lower is better).

        Measures how uniformly embeddings are distributed on hypersphere.
        """
        # Normalize
        embeddings = F.normalize(embeddings, p=2, dim=-1)

        # Compute pairwise similarities
        sim_matrix = torch.matmul(embeddings, embeddings.T)

        # Exclude diagonal
        N = sim_matrix.size(0)
        mask = ~torch.eye(N, dtype=torch.bool, device=sim_matrix.device)
        similarities = sim_matrix[mask]

        # Uniformity
        uniformity = torch.log(torch.exp(t * similarities).mean()).item()

        return uniformity


class ReconstructionMetrics:
    """Metrics for reconstruction quality."""

    @staticmethod
    def mse(prediction: torch.Tensor, target: torch.Tensor) -> float:
        """Mean Squared Error."""
        return F.mse_loss(prediction, target).item()

    @staticmethod
    def mae(prediction: torch.Tensor, target: torch.Tensor) -> float:
        """Mean Absolute Error."""
        return F.l1_loss(prediction, target).item()

    @staticmethod
    def correlation(prediction: torch.Tensor, target: torch.Tensor) -> float:
        """Pearson correlation coefficient."""
        # Flatten
        pred = prediction.flatten()
        tgt = target.flatten()

        # Compute correlation
        pred_mean = pred.mean()
        tgt_mean = tgt.mean()

        numerator = ((pred - pred_mean) * (tgt - tgt_mean)).sum()
        denominator = torch.sqrt(((pred - pred_mean) ** 2).sum() * ((tgt - tgt_mean) ** 2).sum())

        corr = (numerator / (denominator + 1e-8)).item()
        return corr
