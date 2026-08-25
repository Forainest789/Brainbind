#!/usr/bin/env python
"""
Testing / evaluation script for BrainBind.

Loads a checkpoint produced by tools/train.py and evaluates bidirectional
Recall@K on the test (or val) split.  Works with any dataset config —
pass a *different* data config to do cross-dataset evaluation.

Usage:
    # Same dataset as training
    python tools/test.py \
        experiment=brainbind_eeg_trans_supcon_omni \
        ckpt_path=/path/to/outputs/checkpoints/best_model.pt

    # Cross-dataset evaluation (train on CineBrain, test on NATVIEW)
    python tools/test.py \
        experiment=brainbind_natview_eeg_trans_omni \
        ckpt_path=/path/to/cinebrain_checkpoint/best_model.pt \
        +test_cross_dataset=true

    # Specify K values
    python tools/test.py experiment=... ckpt_path=... +recall_ks=[1,5,10,20]
"""

import json
import logging
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

import hydra
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from accelerate.utils import set_seed

from src.lit.module import BrainBindModule
from src.lit.metrics import RetrievalMetrics
from src.models.factory import build_model

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_checkpoint(ckpt_path: str, model: BrainBindModule, device: torch.device) -> dict:
    """Load checkpoint saved by train.py.

    train.py saves:
        {
            "model":       state_dict,
            "optimizer":   ...,
            "scheduler":   ...,
            "epoch":       int,
            "best_loss":   float,
            "global_step": int,
            "cfg":         dict,   # OmegaConf resolved container
        }

    Returns the raw checkpoint dict so callers can inspect metadata.
    """
    logger.info(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # Support both key names (old scripts used "model_state_dict")
    state_key = "model" if "model" in ckpt else "model_state_dict"
    if state_key not in ckpt:
        raise KeyError(
            f"Checkpoint does not contain a model state dict. "
            f"Available keys: {list(ckpt.keys())}"
        )

    missing, unexpected = model.load_state_dict(ckpt[state_key], strict=False)
    if missing:
        logger.warning(f"Missing keys in checkpoint ({len(missing)}): {missing[:5]}{'...' if len(missing)>5 else ''}")
    if unexpected:
        logger.warning(f"Unexpected keys in checkpoint ({len(unexpected)}): {unexpected[:5]}{'...' if len(unexpected)>5 else ''}")

    epoch = ckpt.get("epoch", "?")
    best_loss = ckpt.get("best_loss", float("nan"))
    best_recall = ckpt.get("best_recall", None)
    monitor = ckpt.get("monitor", None)
    monitor_value = ckpt.get("monitor_value", None)
    logger.info(
        f"  epoch={epoch}  best_val_loss={best_loss:.4f}  "
        f"best_recall={best_recall if best_recall is not None else 'n/a'}  "
        f"monitor={monitor if monitor is not None else 'n/a'}  "
        f"monitor_value={monitor_value if monitor_value is not None else 'n/a'}"
    )
    return ckpt


@torch.no_grad()
def _evaluate(
    model: BrainBindModule,
    dataloader,
    device: torch.device,
    recall_ks=(1, 5, 10, 20),
    ndcg_ks=(10,),
    max_samples: int = 0,
) -> dict:
    """Run evaluation loop, return bidirectional retrieval metrics."""
    model.eval()
    retrieval_metrics = RetrievalMetrics()

    all_a, all_b, all_labels = [], [], []
    n_seen = 0

    for batch in dataloader:
        batch = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        result = model(batch)
        if result["emb_a"] is not None and result["emb_b"] is not None:
            all_a.append(result["emb_a"].cpu())
            all_b.append(result["emb_b"].cpu())
            if "stim_label" in batch:
                all_labels.append(batch["stim_label"].detach().cpu())
            n_seen += result["emb_a"].shape[0]

        if max_samples > 0 and n_seen >= max_samples:
            break

    if not all_a:
        logger.warning("No embeddings collected — check that contrastive loss is enabled.")
        return {}

    cat_a = F.normalize(torch.cat(all_a, dim=0), dim=-1)
    cat_b = F.normalize(torch.cat(all_b, dim=0), dim=-1)
    labels = torch.cat(all_labels, dim=0) if all_labels else None
    logger.info(f"Collected {cat_a.shape[0]} embedding pairs for evaluation.")
    logger.info(f"Label-aware retrieval: {labels is not None}")

    ks = list(recall_ks)
    label_kwargs = {}
    if labels is not None:
        label_kwargs = {"query_labels": labels, "target_labels": labels}
    s2v = retrieval_metrics.recall_at_k(cat_a, cat_b, ks, **label_kwargs)
    v2s = retrieval_metrics.recall_at_k(cat_b, cat_a, ks, **label_kwargs)
    s2v_rank = retrieval_metrics.ranking_metrics(
        cat_a,
        cat_b,
        ndcg_k_values=list(ndcg_ks),
        **label_kwargs,
    )
    v2s_rank = retrieval_metrics.ranking_metrics(
        cat_b,
        cat_a,
        ndcg_k_values=list(ndcg_ks),
        **label_kwargs,
    )

    recalls = {f"s2v_{k}": v for k, v in s2v.items()}
    recalls.update({f"v2s_{k}": v for k, v in v2s.items()})
    recalls.update({f"s2v_{k}": v for k, v in s2v_rank.items()})
    recalls.update({f"v2s_{k}": v for k, v in v2s_rank.items()})
    for k in ks:
        recalls[f"mean_recall@{k}"] = (
            s2v.get(f"recall@{k}", 0.0) + v2s.get(f"recall@{k}", 0.0)
        ) / 2.0
    for key in ("mrr", "map"):
        recalls[f"mean_{key}"] = (s2v_rank.get(key, 0.0) + v2s_rank.get(key, 0.0)) / 2.0
    for k in ndcg_ks:
        recalls[f"mean_ndcg@{k}"] = (
            s2v_rank.get(f"ndcg@{k}", 0.0) + v2s_rank.get(f"ndcg@{k}", 0.0)
        ) / 2.0
    recalls["label_aware"] = bool(labels is not None)
    recalls["num_pairs"] = int(cat_a.shape[0])
    return recalls


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    """Main evaluation entry point."""

    # ── validate ckpt_path ──
    ckpt_path = cfg.get("ckpt_path", None)
    if not ckpt_path:
        raise ValueError(
            "Please provide ckpt_path, e.g.:\n"
            "  python tools/test.py ckpt_path=/path/to/best_model.pt"
        )
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # ── seed ──
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    logger.info("=" * 70)
    logger.info("  BRAINBIND EVALUATION")
    logger.info("=" * 70)
    logger.info(OmegaConf.to_yaml(cfg))

    # ── device ──
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ── datamodule ──
    logger.info(f"Instantiating datamodule: {cfg.data._target_}")
    datamodule = hydra.utils.instantiate(cfg.data)

    # ── model ──
    logger.info("Building model from config...")
    model = BrainBindModule(cfg)
    model = model.to(device)

    # ── load checkpoint ──
    ckpt = _load_checkpoint(str(ckpt_path), model, device)

    # ── test dataloader (fall back to val if test unavailable) ──
    try:
        datamodule.setup("test")
        test_dl = datamodule.test_dataloader()
        split_name = "test"
    except Exception as e:
        logger.warning(f"test split unavailable ({e}), falling back to val split.")
        datamodule.setup("fit")
        test_dl = datamodule.val_dataloader()
        split_name = "val"

    logger.info(f"Evaluating on {split_name} split...")

    # ── recall K values ──
    recall_ks = list(cfg.get("recall_ks", [1, 5, 10, 20]))
    ndcg_ks = list(cfg.get("ndcg_ks", [10]))

    # ── evaluate ──
    recalls = _evaluate(model, test_dl, device, recall_ks=recall_ks, ndcg_ks=ndcg_ks)

    # ── report ──
    n_pairs = len(recalls)
    summary = f"{n_pairs} metrics" if recalls else "no embeddings collected"
    logger.info("=" * 70)
    logger.info(f"Results ({split_name} split, {summary}):")
    for k in sorted(recalls):
        v = recalls[k]
        if isinstance(v, bool):
            logger.info(f"  {k}: {v}")
        elif isinstance(v, int):
            logger.info(f"  {k}: {v}")
        else:
            logger.info(f"  {k}: {v:.4f}  ({v*100:.2f}%)")
    logger.info("=" * 70)

    # ── save ──
    output_dir = Path(cfg.paths.get("output_dir", "outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "test_results.json"

    payload = {
        "ckpt_path": str(ckpt_path),
        "split": split_name,
        "epoch": ckpt.get("epoch", None),
        "best_val_loss": ckpt.get("best_loss", None),
        "best_val_recall": ckpt.get("best_recall", None),
        "monitor": ckpt.get("monitor", None),
        "monitor_value": ckpt.get("monitor_value", None),
        "checkpoint_val_metrics": ckpt.get("val_metrics", None),
        "recall_ks": recall_ks,
        "ndcg_ks": ndcg_ks,
        "results": recalls,
        "cross_dataset": bool(cfg.get("test_cross_dataset", False)),
    }
    with open(results_path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"Results saved to: {results_path}")

    return recalls


if __name__ == "__main__":
    main()
