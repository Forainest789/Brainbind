#!/usr/bin/env python
"""
Compute random / chance baselines for retrieval Recall@K and ranking metrics.

These are the lower-bound numbers a paper MUST report alongside its trained
results — without them, a reader cannot judge whether the model "actually
works" or is just exploiting trivial statistics.

Four baselines are computed on the test split for the given dataset config:

  1. Theoretical chance   — analytical 1/N, K/N upper bounds for a pool of N
                            unique stimuli.
  2. Random brain (untrained)
                          — replace brain embeddings with random Gaussian
                            vectors of the right dim. Tests whether ANY
                            embedding can fool the retrieval pipeline.
  3. Shuffled labels      — keep trained brain embeddings, but shuffle
                            stimulus assignments before evaluating.  If a
                            trained model still scores high here, there is a
                            data leak somewhere.
                            (Requires --ckpt_path of a trained BrainBind.)
  4. Shuffled video       — keep video features, but pair each brain signal
                            with a random video. Tests whether the contrastive
                            loss merely memorises trivial co-occurrences.

Outputs results to <output_dir>/chance_baseline.json.  The original one-to-one
metrics are kept for backward compatibility; when stim_label is available, the
script also emits label-aware control blocks that match tools/test.py.

Usage examples:
    # Pure chance + random embeddings (no trained model needed)
    python tools/eval_chance_baseline.py \\
        experiment=v1_infonce_cinebrain_eeg_omni \\
        +output_dir=outputs/baselines/cinebrain_omni

    # Plus shuffled-label control (needs a trained checkpoint)
    python tools/eval_chance_baseline.py \\
        experiment=v1_infonce_cinebrain_eeg_omni \\
        ckpt_path=outputs/.../best_model.pt \\
        +output_dir=outputs/baselines/cinebrain_omni
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from accelerate.utils import set_seed
from omegaconf import DictConfig

from src.lit.metrics import RetrievalMetrics

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
def _collect_video_embeddings(dataloader, device: torch.device, brain_dim_hint: int):
    """Iterate the dataloader once and gather video features + stim labels."""
    videos = []
    stim_labels = []
    n = 0
    for batch in dataloader:
        if "video" not in batch:
            continue
        v = batch["video"].to(device)
        videos.append(v.cpu())
        if "stim_label" in batch:
            stim_labels.append(batch["stim_label"].cpu())
        n += v.shape[0]
    if not videos:
        raise RuntimeError("Dataloader produced no 'video' features.")
    V = torch.cat(videos, dim=0)
    S = torch.cat(stim_labels, dim=0).view(-1) if stim_labels else None
    logger.info(f"Collected {n} video samples, dim={V.shape[1]}")
    return V, S


def _recall_at_k(query: torch.Tensor, gallery: torch.Tensor, ks=(1, 5, 10, 20)) -> Dict[str, float]:
    """Bidirectional recall is not needed here — we compute query→gallery only,
    treating each row as both query and gallery (standard CLIP-style)."""
    rm = RetrievalMetrics()
    q = F.normalize(query, dim=-1)
    g = F.normalize(gallery, dim=-1)
    return rm.recall_at_k(q, g, list(ks))


def _theoretical_chance(n_pool: int, ks=(1, 5, 10, 20)) -> Dict[str, float]:
    return {f"recall@{k}": min(k / n_pool, 1.0) for k in ks}


def _theoretical_ranking_chance(
    n_pool: int,
    ks=(1, 5, 10, 20),
    ndcg_ks=(10,),
) -> Dict[str, float]:
    """One-to-one random-ranking chance with one positive per query."""
    metrics: Dict[str, float] = _theoretical_chance(n_pool, ks=ks)
    ranks = torch.arange(1, n_pool + 1, dtype=torch.float64)
    expected_rr = (1.0 / ranks).mean().item()
    metrics["mrr"] = expected_rr
    metrics["map"] = expected_rr
    for k in ndcg_ks:
        k_eff = min(int(k), n_pool)
        discounts = 1.0 / torch.log2(torch.arange(2, k_eff + 2, dtype=torch.float64))
        metrics[f"ndcg@{k}"] = (discounts.sum() / n_pool).item()
    return metrics


def _hypergeom_no_hit_probability(total: int, positives: int, draws: int) -> float:
    """Probability of drawing no positive items without replacement."""
    if draws <= 0:
        return 1.0
    if positives <= 0:
        return 1.0
    if draws > total - positives:
        return 0.0
    log_prob = 0.0
    for i in range(draws):
        log_prob += math.log((total - positives - i) / (total - i))
    return float(math.exp(log_prob))


def _expected_label_aware_ranking(
    positive_counts: torch.Tensor,
    n_pool: int,
    ks=(1, 5, 10, 20),
    ndcg_ks=(10,),
) -> Dict[str, float]:
    """Analytic random-ranking expectation with one or more positives/query.

    The formulas assume a uniformly random permutation of the gallery for each
    query and use each query's number of label-aware positives.  This matches
    the positive-set definition used by RetrievalMetrics.
    """
    positive_counts = positive_counts.to(torch.long).view(-1).cpu()
    out: Dict[str, float] = {}

    recall_vals: Dict[int, List[float]] = {int(k): [] for k in ks}
    mrr_vals: List[float] = []
    map_vals: List[float] = []
    ndcg_vals: Dict[int, List[float]] = {int(k): [] for k in ndcg_ks}

    rank_positions = torch.arange(1, n_pool + 1, dtype=torch.float64)
    reciprocal_ranks = 1.0 / rank_positions
    harmonic = reciprocal_ranks.sum().item()
    cache: Dict[int, Dict[str, object]] = {}

    for p_raw in positive_counts.tolist():
        p = int(p_raw)
        if p in cache:
            cached = cache[p]
            for k, value in cached["recall"].items():
                recall_vals[k].append(value)
            mrr_vals.append(cached["mrr"])
            map_vals.append(cached["map"])
            for k, value in cached["ndcg"].items():
                ndcg_vals[k].append(value)
            continue

        if p <= 0:
            cache[p] = {
                "recall": {k: 0.0 for k in recall_vals},
                "mrr": 0.0,
                "map": 0.0,
                "ndcg": {k: 0.0 for k in ndcg_vals},
            }
            for k in recall_vals:
                recall_vals[k].append(0.0)
            mrr_vals.append(0.0)
            map_vals.append(0.0)
            for k in ndcg_vals:
                ndcg_vals[k].append(0.0)
            continue

        recall_for_p = {}
        for k in recall_vals:
            k_eff = min(k, n_pool)
            recall_for_p[k] = 1.0 - _hypergeom_no_hit_probability(n_pool, p, k_eff)
            recall_vals[k].append(recall_for_p[k])

        # P(first positive at rank r) = C(M-r, P-1) / C(M, P).
        # Compute recursively to avoid huge combinatorial terms.
        max_first_rank = n_pool - p + 1
        prob = p / n_pool
        expected_rr = prob
        for r in range(2, max_first_rank + 1):
            prob *= (n_pool - r - p + 2) / (n_pool - r + 1)
            expected_rr += prob / r
        mrr_vals.append(float(expected_rr))

        if n_pool == 1:
            expected_ap = 1.0
        else:
            expected_ap = (
                harmonic
                + ((p - 1) / (n_pool - 1)) * (n_pool - harmonic)
            ) / n_pool
        map_vals.append(float(expected_ap))

        ndcg_for_p = {}
        for k in ndcg_vals:
            k_eff = min(k, n_pool)
            discounts = 1.0 / torch.log2(torch.arange(2, k_eff + 2, dtype=torch.float64))
            expected_dcg = (p / n_pool) * discounts.sum().item()
            ideal = discounts[: min(p, k_eff)].sum().item()
            ndcg_for_p[k] = float(expected_dcg / ideal) if ideal > 0 else 0.0
            ndcg_vals[k].append(ndcg_for_p[k])

        cache[p] = {
            "recall": recall_for_p,
            "mrr": float(expected_rr),
            "map": float(expected_ap),
            "ndcg": ndcg_for_p,
        }

    for k, vals in recall_vals.items():
        out[f"recall@{k}"] = float(np.mean(vals))
    out["mrr"] = float(np.mean(mrr_vals))
    out["map"] = float(np.mean(map_vals))
    for k, vals in ndcg_vals.items():
        out[f"ndcg@{k}"] = float(np.mean(vals))
    return out


def _label_aware_theoretical_chance(
    query_labels: torch.Tensor,
    target_labels: torch.Tensor,
    ks=(1, 5, 10, 20),
    ndcg_ks=(10,),
) -> Dict[str, float]:
    query_labels = query_labels.view(-1).cpu()
    target_labels = target_labels.view(-1).cpu()
    n_pool = int(target_labels.numel())

    target_unique, target_count_values = torch.unique(target_labels, return_counts=True)
    query_unique, query_count_values = torch.unique(query_labels, return_counts=True)
    target_count_map = dict(zip(target_unique.tolist(), target_count_values.tolist()))
    query_count_map = dict(zip(query_unique.tolist(), query_count_values.tolist()))
    target_counts = torch.tensor(
        [target_count_map.get(label, 0) for label in query_labels.tolist()],
        dtype=torch.long,
    )
    query_counts = torch.tensor(
        [query_count_map.get(label, 0) for label in target_labels.tolist()],
        dtype=torch.long,
    )
    s2v = _expected_label_aware_ranking(target_counts, n_pool, ks=ks, ndcg_ks=ndcg_ks)
    v2s = _expected_label_aware_ranking(query_counts, int(query_labels.numel()), ks=ks, ndcg_ks=ndcg_ks)

    out: Dict[str, float] = {}
    out.update(_prefixed(s2v, "s2v"))
    out.update(_prefixed(v2s, "v2s"))
    for k in ks:
        out[f"mean_recall@{k}"] = (
            s2v.get(f"recall@{k}", 0.0) + v2s.get(f"recall@{k}", 0.0)
        ) / 2.0
    out["mean_mrr"] = (s2v.get("mrr", 0.0) + v2s.get("mrr", 0.0)) / 2.0
    out["mean_map"] = (s2v.get("map", 0.0) + v2s.get("map", 0.0)) / 2.0
    for k in ndcg_ks:
        out[f"mean_ndcg@{k}"] = (
            s2v.get(f"ndcg@{k}", 0.0) + v2s.get(f"ndcg@{k}", 0.0)
        ) / 2.0
    return out


def _directional_metrics(
    query: torch.Tensor,
    gallery: torch.Tensor,
    ks=(1, 5, 10, 20),
    ndcg_ks=(10,),
    query_labels: Optional[torch.Tensor] = None,
    target_labels: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Compute Recall@K, MRR, mAP, and nDCG for one retrieval direction."""
    rm = RetrievalMetrics()
    q = F.normalize(query, dim=-1)
    g = F.normalize(gallery, dim=-1)
    label_kwargs = {}
    if query_labels is not None and target_labels is not None:
        label_kwargs = {
            "query_labels": query_labels.view(-1),
            "target_labels": target_labels.view(-1),
        }
    metrics = rm.recall_at_k(q, g, list(ks), **label_kwargs)
    metrics.update(
        rm.ranking_metrics(
            q,
            g,
            ndcg_k_values=list(ndcg_ks),
            **label_kwargs,
        )
    )
    return metrics


def _prefixed(metrics: Dict[str, float], prefix: str) -> Dict[str, float]:
    return {f"{prefix}_{key}": float(value) for key, value in metrics.items()}


def _bidirectional_metrics(
    brain: torch.Tensor,
    video: torch.Tensor,
    ks=(1, 5, 10, 20),
    ndcg_ks=(10,),
    brain_labels: Optional[torch.Tensor] = None,
    video_labels: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    s2v = _directional_metrics(
        brain,
        video,
        ks=ks,
        ndcg_ks=ndcg_ks,
        query_labels=brain_labels,
        target_labels=video_labels,
    )
    v2s = _directional_metrics(
        video,
        brain,
        ks=ks,
        ndcg_ks=ndcg_ks,
        query_labels=video_labels,
        target_labels=brain_labels,
    )

    out: Dict[str, float] = {}
    out.update(_prefixed(s2v, "s2v"))
    out.update(_prefixed(v2s, "v2s"))
    for k in ks:
        out[f"mean_recall@{k}"] = (
            s2v.get(f"recall@{k}", 0.0) + v2s.get(f"recall@{k}", 0.0)
        ) / 2.0
    out["mean_mrr"] = (s2v.get("mrr", 0.0) + v2s.get("mrr", 0.0)) / 2.0
    out["mean_map"] = (s2v.get("map", 0.0) + v2s.get("map", 0.0)) / 2.0
    for k in ndcg_ks:
        out[f"mean_ndcg@{k}"] = (
            s2v.get(f"ndcg@{k}", 0.0) + v2s.get(f"ndcg@{k}", 0.0)
        ) / 2.0
    return out


# ---------------------------------------------------------------------------
@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(cfg.get("output_dir", "outputs/baselines"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── data ──
    logger.info(f"Instantiating datamodule: {cfg.data._target_}")
    datamodule = hydra.utils.instantiate(cfg.data)
    try:
        datamodule.setup("test")
        loader = datamodule.test_dataloader()
        split = "test"
    except Exception:
        datamodule.setup("fit")
        loader = datamodule.val_dataloader()
        split = "val"
    logger.info(f"Evaluating on {split} split")

    embed_dim = int(cfg.get("embed_dim", 2048))
    videos, stim_labels = _collect_video_embeddings(loader, device, embed_dim)
    N = videos.shape[0]
    recall_ks = list(cfg.get("recall_ks", [1, 5, 10, 20]))
    ndcg_ks = list(cfg.get("ndcg_ks", [10]))

    results: Dict[str, Dict[str, float]] = {}

    # ── 1. theoretical chance ──
    results["theoretical_chance"] = _theoretical_ranking_chance(
        N,
        ks=recall_ks,
        ndcg_ks=ndcg_ks,
    )
    logger.info(f"[1/4] theoretical chance (pool={N}): {results['theoretical_chance']}")

    # ── 2. random brain (untrained Gaussian) ──
    rng = np.random.default_rng(seed)
    rand_brain = torch.from_numpy(
        rng.standard_normal((N, embed_dim)).astype(np.float32)
    )
    results["random_brain_embedding"] = {
        **_bidirectional_metrics(rand_brain, videos, ks=recall_ks, ndcg_ks=ndcg_ks),
        "note": "Random Gaussian brain embeddings vs real video features.",
    }
    logger.info(f"[2/4] random brain: {results['random_brain_embedding']}")

    # ── 3. shuffled video ──
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(seed))
    shuffled_video = videos[perm]
    # 'Brain' here is the (already-aligned) video features — using true alignment
    # then shuffling tells us how far retrieval drops when targets are permuted.
    results["shuffled_video_features"] = {
        **_bidirectional_metrics(videos, shuffled_video, ks=recall_ks, ndcg_ks=ndcg_ks),
        "note": "Brain = real video features; gallery = same features shuffled. "
                "Pure empirical chance (depends on intrinsic structure of video features).",
    }
    logger.info(f"[3/4] shuffled video: {results['shuffled_video_features']}")

    if stim_labels is not None:
        shuffled_labels = stim_labels[perm]
        results["label_aware_theoretical_chance"] = {
            **_label_aware_theoretical_chance(
                stim_labels,
                stim_labels,
                ks=recall_ks,
                ndcg_ks=ndcg_ks,
            ),
            "note": "Analytic random-ranking chance with label-aware positives.",
        }
        results["label_aware_random_brain_embedding"] = {
            **_bidirectional_metrics(
                rand_brain,
                videos,
                ks=recall_ks,
                ndcg_ks=ndcg_ks,
                brain_labels=stim_labels,
                video_labels=stim_labels,
            ),
            "note": "Label-aware random Gaussian brain embeddings vs real video features.",
        }
        results["label_aware_shuffled_video_features"] = {
            **_bidirectional_metrics(
                videos,
                shuffled_video,
                ks=recall_ks,
                ndcg_ks=ndcg_ks,
                brain_labels=stim_labels,
                video_labels=shuffled_labels,
            ),
            "note": "Label-aware brain = real video features; gallery = same features shuffled.",
        }
        logger.info(
            "[3/4] label-aware random brain: "
            f"{results['label_aware_random_brain_embedding']}"
        )
        logger.info(
            "[3/4] label-aware shuffled video: "
            f"{results['label_aware_shuffled_video_features']}"
        )

    # ── 4. shuffled labels (needs trained ckpt) ──
    ckpt_path = cfg.get("ckpt_path", None)
    if ckpt_path and os.path.exists(ckpt_path):
        from src.lit.module import BrainBindModule

        logger.info(f"[4/4] running shuffled-label control with ckpt={ckpt_path}")
        model = BrainBindModule(cfg).to(device)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt.get("model_state_dict"))
        model.load_state_dict(state, strict=False)
        model.eval()

        brain_embs = []
        video_embs = []
        trained_labels = []
        with torch.no_grad():
            for batch in loader:
                tb = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                      for k, v in batch.items()}
                r = model(tb)
                if r["emb_a"] is None:
                    continue
                brain_embs.append(r["emb_a"].cpu())
                video_embs.append(r["emb_b"].cpu())
                if "stim_label" in batch:
                    trained_labels.append(batch["stim_label"].detach().cpu())

        Z_b = torch.cat(brain_embs, dim=0)
        Z_v = torch.cat(video_embs, dim=0)
        Z_labels = torch.cat(trained_labels, dim=0).view(-1) if trained_labels else None
        perm2 = torch.randperm(Z_v.shape[0], generator=torch.Generator().manual_seed(seed + 1))
        Z_v_shuf = Z_v[perm2]
        results["trained_with_shuffled_eval_labels"] = {
            **_bidirectional_metrics(Z_b, Z_v_shuf, ks=recall_ks, ndcg_ks=ndcg_ks),
            "note": "Trained brain emb vs SHUFFLED video gallery. High score here = leak.",
        }
        if Z_labels is not None:
            results["label_aware_trained_with_shuffled_eval_labels"] = {
                **_bidirectional_metrics(
                    Z_b,
                    Z_v_shuf,
                    ks=recall_ks,
                    ndcg_ks=ndcg_ks,
                    brain_labels=Z_labels,
                    video_labels=Z_labels[perm2],
                ),
                "note": "Label-aware trained brain emb vs SHUFFLED video gallery.",
            }
        logger.info(f"[4/4] shuffled-label control: {results['trained_with_shuffled_eval_labels']}")
    else:
        results["trained_with_shuffled_eval_labels"] = {
            "skipped": True,
            "reason": "ckpt_path not provided",
        }
        logger.info("[4/4] skipped — no ckpt_path")

    # ── save ──
    out_file = output_dir / "chance_baseline.json"
    payload = {
        "dataset": cfg.data._target_.split(".")[-1],
        "split": split,
        "pool_size": int(N),
        "embed_dim": embed_dim,
        "seed": seed,
        "recall_ks": recall_ks,
        "ndcg_ks": ndcg_ks,
        "label_aware_available": bool(stim_labels is not None),
        "results": results,
    }
    out_file.write_text(json.dumps(payload, indent=2))
    logger.info("=" * 60)
    logger.info(f"Wrote {out_file}")
    logger.info("=" * 60)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
