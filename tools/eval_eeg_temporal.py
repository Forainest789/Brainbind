#!/usr/bin/env python
"""EEG temporal-perturbation probe (reviewers YPkm-W1 / uE68: "little insight
into EEG's temporal nature").

Question: does the trained EEG encoder actually use the *order* of the EEG time
axis, or only static / summary features? This is an EVAL-TIME intervention -- no
retraining. We take a trained EEG->video checkpoint and, at test time, perturb
the EEG time axis before the forward pass, then measure the retrieval drop.

EEG tensor is [B, C, T] with T = num_tr * eeg_tr_length (time = last dim).
Conditions:
  intact          - baseline
  reverse         - flip the whole time axis (tests global temporal order)
  roll_half       - circular shift by T/2 (tests absolute phase)
  block_shuffle   - permute the num_tr TR-blocks (tests coarse temporal order)
  within_tr_rev   - reverse each TR internally (tests fine temporal order)

A large drop under perturbation => the encoder relies on temporal structure
(EEG contributes temporal evidence). Little drop => it does not.

Run on a checkpoint that is clearly ABOVE chance (i.e. the random-split EEG-Omni
model, R@1 ~1.91%); on the episode-disjoint split EEG is already at the floor,
so the probe is uninformative there.

Usage:
    python tools/eval_eeg_temporal.py \\
        experiment=v1_infonce_cinebrain_eeg_omni \\
        ckpt_path=outputs/v1/v1_infonce_cinebrain_eeg_omni_seed42/checkpoints/best_val_recall.pt \\
        +output_dir=outputs/baselines/eeg_temporal_omni
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

import hydra
import torch
import torch.nn.functional as F
from accelerate.utils import set_seed
from omegaconf import DictConfig

from src.lit.metrics import RetrievalMetrics

logger = logging.getLogger(__name__)


def _make_perturbations(num_tr: int, tr_len: int) -> Dict[str, Callable[[torch.Tensor], torch.Tensor]]:
    """Return name -> fn, each mapping EEG [B, C, T] -> perturbed [B, C, T]."""

    def block_shuffle(x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        if num_tr <= 1 or T != num_tr * tr_len:
            return x  # cannot form TR blocks -> no-op (reported as such)
        xb = x.view(B, C, num_tr, tr_len)
        # fixed non-identity permutation of the TR axis (deterministic)
        perm = torch.roll(torch.arange(num_tr), shifts=1)
        return xb[:, :, perm, :].reshape(B, C, T)

    def within_tr_rev(x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        if num_tr <= 0 or T != num_tr * tr_len:
            return x.flip(-1)
        return x.view(B, C, num_tr, tr_len).flip(-1).reshape(B, C, T)

    return {
        "intact": lambda x: x,
        "reverse": lambda x: x.flip(-1),
        "roll_half": lambda x: torch.roll(x, shifts=x.shape[-1] // 2, dims=-1),
        "block_shuffle": block_shuffle,
        "within_tr_rev": within_tr_rev,
    }


def _mean_recall(
    brain: torch.Tensor,
    video: torch.Tensor,
    labels: Optional[torch.Tensor],
    ks: List[int],
) -> Dict[str, float]:
    rm = RetrievalMetrics()
    b = F.normalize(brain, dim=-1)
    v = F.normalize(video, dim=-1)
    kw = {}
    if labels is not None:
        kw = {"query_labels": labels, "target_labels": labels}
    s2v = rm.recall_at_k(b, v, ks, **kw)
    v2s = rm.recall_at_k(v, b, ks, **kw)
    return {
        f"mean_recall@{k}": 100.0 * (s2v[f"recall@{k}"] + v2s[f"recall@{k}"]) / 2.0
        for k in ks
    }


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = cfg.get("ckpt_path", None)
    if not ckpt_path or not Path(ckpt_path).exists():
        raise SystemExit(f"ckpt_path is required and must exist (got {ckpt_path!r})")

    output_dir = Path(cfg.get("output_dir", "outputs/baselines/eeg_temporal"))
    output_dir.mkdir(parents=True, exist_ok=True)
    ks = list(cfg.get("recall_ks", [1, 5, 10, 20]))
    num_tr = int(cfg.data.get("num_tr", 5))
    tr_len = int(cfg.data.get("eeg_tr_length", 800))

    datamodule = hydra.utils.instantiate(cfg.data)
    datamodule.setup("test")
    loader = datamodule.test_dataloader()

    from src.lit.module import BrainBindModule

    model = BrainBindModule(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt.get("model_state_dict"))
    model.load_state_dict(state, strict=False)
    model.eval()

    perturbations = _make_perturbations(num_tr, tr_len)

    def encode(perturb: Callable[[torch.Tensor], torch.Tensor]):
        Bs, Vs, Ls = [], [], []
        with torch.no_grad():
            for batch in loader:
                tb = {
                    k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch.items()
                }
                if "eeg" in tb:
                    tb["eeg"] = perturb(tb["eeg"])
                r = model(tb)
                if r.get("emb_a") is None:
                    continue
                Bs.append(r["emb_a"].cpu())
                Vs.append(r["emb_b"].cpu())
                if "stim_label" in batch:
                    Ls.append(batch["stim_label"].detach().cpu())
        B = torch.cat(Bs, dim=0)
        V = torch.cat(Vs, dim=0)
        L = torch.cat(Ls, dim=0).view(-1) if Ls else None
        return B, V, L

    results: Dict[str, Dict[str, float]] = {}
    base = None
    for name, fn in perturbations.items():
        brain, video, labels = encode(fn)
        m = _mean_recall(brain, video, labels, ks)
        if name == "intact":
            base = m
        # report drop relative to intact
        if base is not None and name != "intact":
            m = {**m, **{f"drop_recall@{k}": base[f"mean_recall@{k}"] - m[f"mean_recall@{k}"] for k in ks}}
        results[name] = m
        logger.info(f"[{name}] {m}")

    payload = {
        "ckpt_path": str(ckpt_path),
        "pool_size": int(video.shape[0]),
        "num_tr": num_tr,
        "eeg_tr_length": tr_len,
        "recall_ks": ks,
        "note": "mean R@K in %; drop = intact - perturbed. Large drop => encoder uses EEG temporal order.",
        "results": results,
    }
    out_file = output_dir / "eeg_temporal.json"
    out_file.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))
    logger.info(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
