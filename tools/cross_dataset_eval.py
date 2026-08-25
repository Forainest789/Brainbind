#!/usr/bin/env python
"""
Cross-dataset zero-shot evaluation:
    train a model on dataset A (e.g. CineBrain), evaluate retrieval on
    dataset B (e.g. NATVIEW) WITHOUT any fine-tuning.

Why this matters:
    Cross-dataset transfer is the single strongest evidence that a model
    has learnt brain → video alignment rather than dataset-specific
    artefacts.  Every credible brain-decoding paper since MindEye-2 reports
    at least one such number.

Critical caveat — input-shape mismatch:
    CineBrain  EEG : 64 channels × 4000 samples
                fMRI: 5 TRs × 18 926 voxels
    NATVIEW    EEG : 60 channels × 7 500 samples
                fMRI: 5 TRs × 271 633 voxels

    The CineBrain-trained model's first layer has fixed shapes.  We adapt
    the NATVIEW batch on-the-fly with one of three strategies (pickable
    via +adapter=<strategy>):

        - "crop":     truncate every leading dim down to the model's
                      expected size.  Lossy but deterministic.
        - "pad":      zero-pad to the model's expected size when smaller,
                      crop when larger.  Default — preserves all NATVIEW
                      information when possible.
        - "resample": linear-interpolate the time axis to the expected
                      length AND linear-project the channel axis with a
                      *fixed* random Gaussian matrix (seed-controlled).
                      Best for paper-style "input-adapted transfer".

    fMRI voxel dim is *always* cropped/padded (no spatial atlas mapping
    available in v1 — would need MNI registration to do better).

The script also computes:
    - "video-only" sanity baseline: retrieve NATVIEW video features against
      themselves (no brain involved).  Upper bound for any brain → video
      method on NATVIEW.
    - "chance" floor: same theoretical 1/N curve as eval_chance_baseline.

Usage:
    # 1. simplest — uses everything from the source-CineBrain experiment cfg,
    #    swaps in NATVIEW data
    python tools/cross_dataset_eval.py \\
        experiment=v1_infonce_cinebrain_both_omni \\
        ckpt_path=outputs/v1/v1_infonce_cinebrain_both_omni_seed42/checkpoints/best_model.pt \\
        +target_data=natview_eegfmri \\
        +output_dir=outputs/v1/_cross/cb_both_omni_to_nv

    # 2. with explicit adapter strategy
    python tools/cross_dataset_eval.py \\
        experiment=v1_infonce_cinebrain_jdual_omni \\
        ckpt_path=outputs/v1/v1_infonce_cinebrain_jdual_omni_seed42/checkpoints/best_model.pt \\
        +target_data=natview_eegfmri \\
        +adapter=resample \\
        +output_dir=outputs/v1/_cross/cb_jdual_omni_resample

    # 3. ImageBind target (data root → segment_data_ib)
    python tools/cross_dataset_eval.py \\
        experiment=v1_infonce_cinebrain_both_imagebind \\
        ckpt_path=.../seed42/checkpoints/best_model.pt \\
        +target_data=natview_eegfmri_ib \\
        +output_dir=outputs/v1/_cross/cb_both_ib_to_nv
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from accelerate.utils import set_seed
from omegaconf import DictConfig, OmegaConf

from src.lit.module import BrainBindModule
from src.lit.metrics import RetrievalMetrics

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Input-shape adapters
# ---------------------------------------------------------------------------

def _crop_or_pad(tensor: torch.Tensor, target_shape: Tuple[int, ...], pad_value: float = 0.0) -> torch.Tensor:
    """Crop / zero-pad each non-batch dim of ``tensor`` to ``target_shape``."""
    out = tensor
    for d in range(len(target_shape)):
        # dim+1 because batch is dim 0
        cur = out.shape[d + 1]
        tgt = target_shape[d]
        if cur == tgt:
            continue
        if cur > tgt:
            # crop
            slicer = [slice(None)] * out.dim()
            slicer[d + 1] = slice(0, tgt)
            out = out[tuple(slicer)]
        else:
            # pad with pad_value
            pad_shape = list(out.shape)
            pad_shape[d + 1] = tgt - cur
            pad_tensor = torch.full(pad_shape, pad_value, dtype=out.dtype, device=out.device)
            out = torch.cat([out, pad_tensor], dim=d + 1)
    return out


def _resample_eeg(eeg: torch.Tensor, target_channels: int, target_time: int,
                  proj_cache: Dict, seed: int = 42) -> torch.Tensor:
    """Linear interp time axis + fixed random projection on channel axis.

    eeg shape: [B, C_src, T_src] → [B, C_tgt, T_tgt]
    proj_cache is mutated to cache the random projection matrix.
    """
    B, C_src, T_src = eeg.shape
    # time axis: F.interpolate expects [B, C, T]
    if T_src != target_time:
        eeg = F.interpolate(eeg, size=target_time, mode="linear", align_corners=False)
    # channel axis: random projection
    if C_src != target_channels:
        key = (C_src, target_channels)
        if key not in proj_cache:
            g = torch.Generator(device=eeg.device).manual_seed(seed)
            P = torch.randn(target_channels, C_src, generator=g,
                            device=eeg.device, dtype=eeg.dtype)
            P = P / (C_src ** 0.5)   # variance-preserving
            proj_cache[key] = P
        P = proj_cache[key]
        eeg = torch.einsum("oc,bct->bot", P, eeg)
    return eeg


def adapt_batch(
    batch: Dict[str, torch.Tensor],
    expected_eeg_shape: Optional[Tuple[int, int]],   # (channels, time) or None
    expected_fmri_shape: Optional[Tuple[int, int]],  # (num_tr, voxels) or None
    strategy: str = "pad",
    proj_cache: Optional[Dict] = None,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Return a NEW batch dict with eeg/fmri reshaped to match the model.

    strategy ∈ {"crop", "pad", "resample"}.
    fMRI voxel dim is always crop/pad (no resample available).
    """
    if proj_cache is None:
        proj_cache = {}
    out = dict(batch)

    # ── EEG ──
    if expected_eeg_shape is not None and "eeg" in batch:
        tgt_C, tgt_T = expected_eeg_shape
        eeg = batch["eeg"]
        if strategy == "resample":
            out["eeg"] = _resample_eeg(eeg, tgt_C, tgt_T, proj_cache, seed)
        else:
            # "crop" and "pad" both implemented by _crop_or_pad (it picks
            # automatically based on cur vs tgt; "crop" would refuse to pad —
            # we handle that case by zero-filling so the model still runs).
            out["eeg"] = _crop_or_pad(eeg, (tgt_C, tgt_T))

    # ── fMRI ──
    if expected_fmri_shape is not None and "fmri" in batch:
        tgt_TR, tgt_V = expected_fmri_shape
        out["fmri"] = _crop_or_pad(batch["fmri"], (tgt_TR, tgt_V))

    return out


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _load_brainbind_with_ckpt(cfg: DictConfig, ckpt_path: str, device: torch.device) -> Tuple[BrainBindModule, dict]:
    """Build BrainBindModule from cfg, then overwrite weights from ckpt.

    The cfg here MUST match the model trained for ckpt (architecture, embed_dim,
    backbone class).  We rely on the experiment= flag pointing to the same
    cell that was trained, not the target_data cell.
    """
    model = BrainBindModule(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt.get("model_state_dict"))
    if state is None:
        raise KeyError(f"Checkpoint at {ckpt_path} has no model state dict. Keys: {list(ckpt.keys())}")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        logger.warning(f"Missing keys ({len(missing)}): {missing[:5]}{'...' if len(missing)>5 else ''}")
    if unexpected:
        logger.warning(f"Unexpected keys ({len(unexpected)}): {unexpected[:5]}{'...' if len(unexpected)>5 else ''}")
    model.eval()
    return model, ckpt


def _infer_expected_shapes(source_data_cfg: DictConfig) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    """From the source (training) data cfg, infer (eeg_C, eeg_T) and (fmri_TR, fmri_V)."""
    eeg_shape = None
    fmri_shape = None
    if "eeg_channels" in source_data_cfg and "eeg_tr_length" in source_data_cfg and "num_tr" in source_data_cfg:
        eeg_shape = (int(source_data_cfg.eeg_channels),
                     int(source_data_cfg.num_tr) * int(source_data_cfg.eeg_tr_length))
    if "fmri_num_voxels" in source_data_cfg and "num_tr" in source_data_cfg:
        fmri_shape = (int(source_data_cfg.num_tr), int(source_data_cfg.fmri_num_voxels))
    return eeg_shape, fmri_shape


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def _run_eval(
    model: BrainBindModule,
    dataloader,
    device: torch.device,
    expected_eeg_shape,
    expected_fmri_shape,
    strategy: str,
    seed: int,
    max_samples: int = 0,
    recall_ks=(1, 5, 10, 20),
) -> Dict[str, float]:
    """Iterate dataloader, adapt batch, gather embeddings, compute recall."""
    rm = RetrievalMetrics()
    proj_cache: Dict = {}

    brain_embs: List[torch.Tensor] = []
    video_embs: List[torch.Tensor] = []
    n = 0

    for batch in dataloader:
        # Move to device
        tb = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        # Adapt brain signal shape to the model's expected shape
        tb = adapt_batch(tb, expected_eeg_shape, expected_fmri_shape, strategy, proj_cache, seed)
        # Forward
        result = model(tb)
        if result["emb_a"] is None or result["emb_b"] is None:
            continue
        brain_embs.append(result["emb_a"].cpu())
        video_embs.append(result["emb_b"].cpu())
        n += result["emb_a"].shape[0]
        if max_samples > 0 and n >= max_samples:
            break

    if not brain_embs:
        return {}

    Z_b = F.normalize(torch.cat(brain_embs, dim=0), dim=-1)
    Z_v = F.normalize(torch.cat(video_embs, dim=0), dim=-1)
    logger.info(f"Collected {Z_b.shape[0]} brain↔video pairs for evaluation.")

    s2v = rm.recall_at_k(Z_b, Z_v, list(recall_ks))
    v2s = rm.recall_at_k(Z_v, Z_b, list(recall_ks))
    out = {f"s2v_recall@{k}": v for k, v in s2v.items()}
    out.update({f"v2s_recall@{k}": v for k, v in v2s.items()})
    out["pool_size"] = float(Z_b.shape[0])
    return out


@torch.no_grad()
def _video_only_sanity(dataloader, device: torch.device, max_samples: int = 0,
                       recall_ks=(1, 5, 10, 20)) -> Dict[str, float]:
    """Upper bound: NATVIEW video features retrieved against themselves
    (chance + intrinsic structure of the feature space)."""
    rm = RetrievalMetrics()
    vs: List[torch.Tensor] = []
    n = 0
    for batch in dataloader:
        if "video" not in batch:
            continue
        v = batch["video"]
        if not isinstance(v, torch.Tensor):
            continue
        vs.append(v.cpu())
        n += v.shape[0]
        if max_samples > 0 and n >= max_samples:
            break
    if not vs:
        return {}
    V = F.normalize(torch.cat(vs, dim=0).float(), dim=-1)
    r = rm.recall_at_k(V, V, list(recall_ks))
    return {f"video_self_recall@{k}": v for k, v in r.items()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    # ── required inputs ──
    ckpt_path = cfg.get("ckpt_path")
    if not ckpt_path or not os.path.exists(ckpt_path):
        raise ValueError(f"Need a valid ckpt_path. Got: {ckpt_path}")

    target_data_name = cfg.get("target_data")
    if not target_data_name:
        raise ValueError(
            "Need +target_data=<name>, e.g. natview_eegfmri or natview_eegfmri_ib"
        )

    adapter = str(cfg.get("adapter", "pad")).lower()
    if adapter not in {"crop", "pad", "resample"}:
        raise ValueError(f"+adapter must be crop|pad|resample (got {adapter})")

    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_samples = int(cfg.get("max_samples", 0))

    output_dir = Path(cfg.get("output_dir", "outputs/v1/_cross_dataset"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. SOURCE: build model from current cfg (= the training cell), load ckpt ──
    logger.info(f"[1/4] Building source model from experiment cfg...")
    model, ckpt_meta = _load_brainbind_with_ckpt(cfg, str(ckpt_path), device)

    # Expected input shapes come from the SOURCE data cfg (cinebrain.yaml's
    # eeg_channels/eeg_tr_length/num_tr/fmri_num_voxels).
    expected_eeg, expected_fmri = _infer_expected_shapes(cfg.data)
    logger.info(f"  Source-model expects EEG shape (C, T) = {expected_eeg}")
    logger.info(f"  Source-model expects fMRI shape (TR, V) = {expected_fmri}")

    # ── 2. TARGET: load the target /data config directly via OmegaConf ──
    # We can't call hydra.initialize/compose here — @hydra.main already owns
    # the GlobalHydra singleton.  Instead, load the target data yaml directly
    # and resolve its ${paths.*} / ${oc.env:*} interpolations against the
    # paths block from the current cfg (same machine, same env).
    logger.info(f"[2/4] Loading TARGET datamodule: data={target_data_name}")
    target_yaml = (ROOT_DIR / "configs" / "data" / f"{target_data_name}.yaml").resolve()
    if not target_yaml.is_file():
        raise FileNotFoundError(
            f"Target data config not found: {target_yaml}\n"
            f"Available: {[p.stem for p in (ROOT_DIR/'configs'/'data').glob('*.yaml')]}"
        )

    raw_target = OmegaConf.load(str(target_yaml))

    # Resolve a Hydra-style "defaults" list manually (the data yamls
    # occasionally inherit from another file via `defaults: [cinebrain]`).
    if isinstance(raw_target, DictConfig) and "defaults" in raw_target:
        merged = OmegaConf.create({})
        for entry in raw_target.defaults:
            if isinstance(entry, str):
                parent_path = (target_yaml.parent / f"{entry}.yaml").resolve()
                if parent_path.is_file():
                    merged = OmegaConf.merge(merged, OmegaConf.load(str(parent_path)))
            elif isinstance(entry, DictConfig):
                for k, v in entry.items():
                    if v is None:
                        continue
                    parent_path = (target_yaml.parent / f"{v}.yaml").resolve()
                    if parent_path.is_file():
                        merged = OmegaConf.merge(merged, OmegaConf.load(str(parent_path)))
        del raw_target["defaults"]
        raw_target = OmegaConf.merge(merged, raw_target)

    # Stitch `paths` from the active cfg so ${paths.cinebrain_dir} etc resolve.
    composed = OmegaConf.create({"paths": cfg.paths, "data": raw_target})
    # Use struct=False so we can read interpolated values freely.
    OmegaConf.set_struct(composed, False)

    target_data_cfg = composed.data
    logger.info(f"  Instantiating: {target_data_cfg._target_}")
    target_dm = hydra.utils.instantiate(target_data_cfg)
    try:
        target_dm.setup("test")
        target_loader = target_dm.test_dataloader()
        target_split = "test"
    except Exception as e:
        logger.warning(f"  target test split unavailable ({e}); falling back to val")
        target_dm.setup("fit")
        target_loader = target_dm.val_dataloader()
        target_split = "val"
    logger.info(f"  Using TARGET {target_split} split.")

    # ── 3. Run the actual cross-dataset retrieval ──
    logger.info(f"[3/4] Running cross-dataset retrieval (adapter={adapter}) ...")
    cross_results = _run_eval(
        model=model,
        dataloader=target_loader,
        device=device,
        expected_eeg_shape=expected_eeg,
        expected_fmri_shape=expected_fmri,
        strategy=adapter,
        seed=seed,
        max_samples=max_samples,
    )
    if not cross_results:
        raise RuntimeError("No embeddings collected — is the source cfg a contrastive cell?")

    # ── 4. Sanity references: video-only self-retrieval + theoretical chance ──
    logger.info("[4/4] Computing video-self sanity + theoretical chance ...")
    video_self = _video_only_sanity(target_loader, device, max_samples=max_samples)
    pool = int(cross_results["pool_size"])
    chance = {f"chance_recall@{k}": min(k / pool, 1.0) for k in (1, 5, 10, 20)}

    # ── Report ──
    logger.info("=" * 72)
    logger.info(f"  CROSS-DATASET RESULTS")
    logger.info(f"  Source ckpt : {ckpt_path}")
    logger.info(f"  Source cell : {cfg.get('task_name', '?')}")
    logger.info(f"  Target data : {target_data_name}  (split={target_split}, pool={pool})")
    logger.info(f"  Adapter     : {adapter}")
    logger.info("-" * 72)
    for k in sorted(cross_results):
        if k == "pool_size":
            continue
        v = cross_results[k]
        logger.info(f"  {k:>22s} = {v:.4f}  ({v*100:.2f}%)")
    logger.info("-" * 72)
    logger.info("  Sanity refs (NATVIEW intrinsic):")
    for k in sorted(video_self):
        logger.info(f"  {k:>22s} = {video_self[k]:.4f}  ({video_self[k]*100:.2f}%)")
    logger.info("  Theoretical chance:")
    for k in sorted(chance):
        logger.info(f"  {k:>22s} = {chance[k]:.4f}  ({chance[k]*100:.2f}%)")
    logger.info("=" * 72)

    # ── Save ──
    payload = {
        "source_ckpt": str(ckpt_path),
        "source_experiment": cfg.get("task_name", None),
        "source_data": cfg.data._target_,
        "expected_eeg_shape": list(expected_eeg) if expected_eeg else None,
        "expected_fmri_shape": list(expected_fmri) if expected_fmri else None,
        "target_data": target_data_name,
        "target_data_target": target_data_cfg._target_,
        "target_split": target_split,
        "adapter": adapter,
        "seed": seed,
        "pool_size": pool,
        "cross_dataset_results": {k: v for k, v in cross_results.items() if k != "pool_size"},
        "video_self_sanity": video_self,
        "theoretical_chance": chance,
        "source_ckpt_meta": {
            "epoch": ckpt_meta.get("epoch", None),
            "best_loss": ckpt_meta.get("best_loss", None),
            "global_step": ckpt_meta.get("global_step", None),
        },
    }
    out_file = output_dir / "cross_dataset_results.json"
    out_file.write_text(json.dumps(payload, indent=2))
    logger.info(f"Saved → {out_file}")


if __name__ == "__main__":
    main()
