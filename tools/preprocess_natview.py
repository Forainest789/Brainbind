#!/usr/bin/env python
"""
Unified preprocessing pipeline for NATVIEW_EEGFMRI dataset.

Generates CineBrain-compatible segment JSON files from the processed per-TR data,
so the existing CineBrain data-loading pipeline can be reused directly.

Steps
-----
1. Scan ``processed/`` for all subject / session / task / TR data.
2. Group consecutive TRs into segments (window = num_tr, stride = stride).
3. *For each segment* create a ``segment_NNNNNN.json`` that matches CineBrain's
   format (``video``, ``subjects[].eeg_tr``, ``subjects[].fmri_tr``).
4. Optionally extract video embeddings using one or both of:
   - **NVIDIA omni-embed-nemotron-3b** (2048-d)
   - **ImageBind** (1024-d)
   selected via ``--feature-backends``.

Output layout (under ``--output_root``)::

    <output_root>/
        task-inscapes_run-01/
            segment_000000.json
            segment_000001.json
            ...
            video_feat/
                omni/
                    000000.npy
                ib/
                    000000.npy

Usage
-----
::

    python tools/preprocess_natview.py \\
        --processed_root /path/to/datasets/NATVIEW_EEGFMRI/processed \\
        --output_root    /path/to/datasets/NATVIEW_EEGFMRI/segment_data \\
        --num_tr 5 --stride 1

    # Also extract video embeddings (both backends):
    python tools/preprocess_natview.py \\
        --processed_root ... --output_root ... \\
        --extract_video_feat --feature-backends omni ib

    # ImageBind only:
    python tools/preprocess_natview.py \\
        --processed_root ... --output_root ... \\
        --extract_video_feat --feature-backends ib
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Scanning helpers
# ---------------------------------------------------------------------------


def scan_processed_root(
    processed_root: str,
) -> Dict[str, Dict[str, Dict[str, List[int]]]]:
    """Scan the processed directory and return available TR indices.

    Returns a nested dict::

        {task: {subject_id: {modality: [sorted tr indices]}}}

    where *modality* ∈ {"eeg", "fmri", "video"}.
    """
    result: Dict[str, Dict[str, Dict[str, List[int]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    base = Path(processed_root)
    for sub_dir in sorted(base.iterdir()):
        if not sub_dir.is_dir() or not sub_dir.name.startswith("sub-"):
            continue
        subject_id = sub_dir.name  # e.g. "sub-01"
        for ses_dir in sorted(sub_dir.iterdir()):
            if not ses_dir.is_dir():
                continue
            for task_dir in sorted(ses_dir.iterdir()):
                if not task_dir.is_dir():
                    continue
                task_key = f"{ses_dir.name}/{task_dir.name}"  # e.g. "ses-01/task-inscapes_run-01"
                for modality in ("eeg", "fmri", "video_clips"):
                    mod_dir = task_dir / modality
                    if not mod_dir.is_dir():
                        continue
                    mod_name = "video" if modality == "video_clips" else modality
                    for f in mod_dir.iterdir():
                        # e.g. tr_0003_eeg.npy  or  tr_0003.mp4
                        stem = f.stem  # tr_0003_eeg  or  tr_0003
                        try:
                            tr_idx = int(stem.split("_")[1])  # "0003" -> 3
                        except (IndexError, ValueError):
                            continue
                        result[task_key][subject_id][mod_name].append(tr_idx)
    # Sort TR indices
    for task in result:
        for subj in result[task]:
            for mod in result[task][subj]:
                result[task][subj][mod] = sorted(set(result[task][subj][mod]))
    return dict(result)


def _common_tr_indices(
    task_data: Dict[str, Dict[str, List[int]]],
    require_video: bool = True,
) -> Tuple[List[int], List[str]]:
    """Return sorted TR indices common to ALL subjects (eeg ∩ fmri ∩ video)
    and the list of valid subjects."""
    valid_subjects = []
    per_subject_sets = []
    for subj, mods in sorted(task_data.items()):
        eeg_set = set(mods.get("eeg", []))
        fmri_set = set(mods.get("fmri", []))
        vid_set = set(mods.get("video", [])) if require_video else eeg_set
        common = eeg_set & fmri_set & vid_set
        if not common:
            continue
        valid_subjects.append(subj)
        per_subject_sets.append(common)
    if not per_subject_sets:
        return [], []
    # Intersection across all subjects
    global_common = per_subject_sets[0]
    for s in per_subject_sets[1:]:
        global_common &= s
    return sorted(global_common), valid_subjects


# ---------------------------------------------------------------------------
# Segment JSON generation
# ---------------------------------------------------------------------------


def _tr_eeg_path(processed_root: str, subject: str, ses_task: str, tr: int) -> str:
    """Return **absolute** path to EEG npy for a given TR."""
    return os.path.join(processed_root, subject, ses_task, "eeg", f"tr_{tr:04d}_eeg.npy")


def _tr_fmri_path(processed_root: str, subject: str, ses_task: str, tr: int) -> str:
    return os.path.join(processed_root, subject, ses_task, "fmri", f"tr_{tr:04d}_fmri.npy")


def _tr_video_clip_path(processed_root: str, subject: str, ses_task: str, tr: int) -> str:
    """Video clips are shared across subjects; use first subject's path."""
    return os.path.join(processed_root, subject, ses_task, "video_clips", f"tr_{tr:04d}.mp4")


def generate_segment_jsons(
    processed_root: str,
    output_root: str,
    num_tr: int = 5,
    stride: int = 1,
    require_video: bool = True,
) -> int:
    """Generate CineBrain-compatible ``segment_*.json`` files.

    Returns the total number of segment JSONs created.
    """
    scan = scan_processed_root(processed_root)
    total = 0

    for ses_task, task_data in sorted(scan.items()):
        common_trs, subjects = _common_tr_indices(task_data, require_video)
        if not common_trs or not subjects:
            print(f"[SKIP] {ses_task}: no common TRs or subjects")
            continue

        # Use the task name (without session prefix) for output dir
        task_name = ses_task.replace("/", "_")  # "ses-01_task-inscapes_run-01"
        task_out = os.path.join(output_root, task_name)
        os.makedirs(task_out, exist_ok=True)
        video_feat_dir = os.path.join(task_out, "video_feat")
        os.makedirs(video_feat_dir, exist_ok=True)

        # Build segments using sliding window
        seg_idx = 0
        for start in range(0, len(common_trs) - num_tr + 1, stride):
            window_trs = common_trs[start : start + num_tr]
            mid_tr = window_trs[len(window_trs) // 2]

            # Video feature paths per backend (relative to JSON location)
            features: Dict[str, str] = {}
            for backend in ("omni", "ib"):
                features[backend] = f"video_feat/{backend}/{seg_idx:06d}.npy"

            # Primary video feature for backward compat (prefer omni)
            video_feat_rel = features.get("omni", features.get("ib", ""))

            # Video clip path (for embedding extraction later)
            # Use first subject's video clip (they all see the same video)
            ref_subj = subjects[0]
            video_clip_abs = _tr_video_clip_path(processed_root, ref_subj, ses_task, mid_tr)

            # Build subjects list
            subj_list = []
            for subj in subjects:
                eeg_trs = [_tr_eeg_path(processed_root, subj, ses_task, t) for t in window_trs]
                fmri_trs = [_tr_fmri_path(processed_root, subj, ses_task, t) for t in window_trs]
                # Verify all paths exist
                all_exist = all(os.path.isfile(p) for p in eeg_trs + fmri_trs)
                if not all_exist:
                    continue
                subj_list.append(
                    {
                        "subject": subj,
                        "eeg_tr": eeg_trs,
                        "fmri_tr": fmri_trs,
                    }
                )

            if not subj_list:
                continue

            # Build segment JSON (CineBrain-compatible)
            segment = {
                "dataset": "natview_eegfmri",
                "task": ses_task.split("/")[-1] if "/" in ses_task else ses_task,
                "session": ses_task.split("/")[0] if "/" in ses_task else "ses-01",
                "segment_idx": seg_idx,
                "stimulus_type": "video",
                "tr_start": window_trs[0],
                "tr_end": window_trs[-1],
                "video": video_feat_rel,
                "features": features,
                "video_clip_path": video_clip_abs,
                "subjects": subj_list,
            }

            json_path = os.path.join(task_out, f"segment_{seg_idx:06d}.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(segment, f, ensure_ascii=False, indent=2)

            seg_idx += 1

        total += seg_idx
        print(
            f"[OK] {ses_task}: {seg_idx} segments "
            f"(from {len(common_trs)} TRs, {len(subjects)} subjects, "
            f"window={num_tr}, stride={stride})"
        )

    return total


# ---------------------------------------------------------------------------
# Video embedding extraction (Omni + ImageBind)
# ---------------------------------------------------------------------------

# Lazy-loaded model singletons
_OMNI_MODEL = None
_OMNI_PROC = None
_IB_MODEL = None


def _load_omni(model_name: str, device: str):
    global _OMNI_MODEL, _OMNI_PROC
    if _OMNI_MODEL is not None:
        return _OMNI_MODEL, _OMNI_PROC
    from transformers import AutoModel, AutoProcessor

    print(f"[INFO] Loading omni model: {model_name} ...")
    import torch

    dtype = torch.float16 if device == "cuda" else torch.float32
    _OMNI_PROC = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    _OMNI_MODEL = AutoModel.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto",
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    _OMNI_MODEL.eval()
    print("[INFO] Omni model loaded.")
    return _OMNI_MODEL, _OMNI_PROC


def _load_ib(device: str):
    global _IB_MODEL
    if _IB_MODEL is not None:
        return _IB_MODEL
    import torch
    from imagebind.models import imagebind_model

    print("[INFO] Loading ImageBind model ...")
    m = imagebind_model.imagebind_huge(pretrained=True)
    m.eval()
    m.to(device)
    _IB_MODEL = m
    print("[INFO] ImageBind model loaded.")
    return _IB_MODEL


def _omni_embed(clip_path: str, model_name: str, device: str, num_frames: int = 8) -> Optional[np.ndarray]:
    """Embed a video clip using NV-QwenOmni-Embed (2048-d)."""
    import torch
    import torch.nn.functional as F

    model, processor = _load_omni(model_name, device)

    docs = [{"role": "user", "content": [{"type": "video", "video": clip_path}]}]
    texts_tmpl = processor.apply_chat_template(docs, add_generation_prompt=False, tokenize=False)

    try:
        from qwen_omni_utils import process_mm_info
        _audio, _images, _videos = process_mm_info(docs, use_audio_in_video=False)
    except Exception:
        _audio, _images, _videos = None, None, [clip_path]

    fps_val = max(1, num_frames // 8)
    batch = processor(
        text=texts_tmpl,
        images=_images,
        videos=_videos,
        audio=_audio,
        return_tensors="pt",
        text_kwargs=dict(truncation=True, padding=True, max_length=16384),
        videos_kwargs=dict(fps=fps_val, use_audio_in_video=False),
    )
    batch = {k: v.to(device) for k, v in batch.items()}

    with torch.no_grad():
        out = model(**batch, output_hidden_states=True)
        last = out.hidden_states[-1].float()
        mask = batch["attention_mask"].bool()
        last = last.masked_fill(~mask[..., None], 0.0)
        emb = last.sum(dim=1) / mask.sum(dim=1)[..., None]
        emb = F.normalize(emb, dim=-1)
    return emb[0].cpu().numpy().astype(np.float32)


def _ib_embed(clip_path: str, device: str, num_frames: int = 8) -> Optional[np.ndarray]:
    """Embed a video clip using ImageBind (1024-d)."""
    import torch
    from imagebind import data as imagebind_data
    from imagebind.models.imagebind_model import ModalityType

    model = _load_ib(device)
    try:
        inputs = {
            ModalityType.VISION: imagebind_data.load_and_transform_video_data(
                [clip_path], device, clip_duration=2, clips_per_video=1,
            )
        }
        with torch.no_grad():
            embs = model(inputs)
        return embs[ModalityType.VISION][0].cpu().numpy().astype(np.float32)
    except Exception as e:
        print(f"  [WARN] ImageBind failed for {clip_path}: {e}")
        return None


def extract_video_embeddings(
    output_root: str,
    feature_backends: List[str],
    model_name: str = "nvidia/omni-embed-nemotron-3b",
    num_frames: int = 8,
    device: str = "cuda",
    skip_existing: bool = True,
) -> int:
    """Extract video embeddings for all segment JSONs under *output_root*.

    Reads ``video_clip_path`` from each JSON and writes embeddings to
    ``video_feat/{backend}/{idx:06d}.npy``.

    Returns the number of embeddings extracted.
    """
    count = 0
    for root, dirs, files in os.walk(output_root):
        for fname in sorted(files):
            if not (fname.startswith("segment_") and fname.endswith(".json")):
                continue
            json_path = os.path.join(root, fname)
            with open(json_path, "r") as f:
                seg = json.load(f)

            video_clip_path = seg.get("video_clip_path")
            if not video_clip_path or not os.path.isfile(video_clip_path):
                continue

            seg_idx = seg.get("segment_idx", 0)

            for backend in feature_backends:
                feat_rel = f"video_feat/{backend}/{seg_idx:06d}.npy"
                feat_abs = os.path.join(root, feat_rel)

                if skip_existing and os.path.isfile(feat_abs):
                    arr = np.load(feat_abs)
                    if not np.all(arr == 0):
                        continue

                os.makedirs(os.path.dirname(feat_abs), exist_ok=True)

                emb = None
                if backend == "omni":
                    emb = _omni_embed(video_clip_path, model_name, device, num_frames)
                elif backend == "ib":
                    emb = _ib_embed(video_clip_path, device, num_frames)

                if emb is not None:
                    np.save(feat_abs, emb)
                    count += 1
                    if count % 50 == 0:
                        print(f"  [{backend}] extracted {count} embeddings ...")

    print(f"Extracted {count} video embeddings total.")
    return count


def create_placeholder_embeddings(
    output_root: str,
    feature_backends: List[str],
) -> int:
    """Create zero-vector placeholder embeddings for segments missing them.

    Uses the appropriate dimension per backend: omni=2048, ib=1024.
    """
    dims = {"omni": 2048, "ib": 1024}
    count = 0
    for root, dirs, files in os.walk(output_root):
        for fname in sorted(files):
            if not (fname.startswith("segment_") and fname.endswith(".json")):
                continue
            json_path = os.path.join(root, fname)
            with open(json_path, "r") as f:
                seg = json.load(f)

            seg_idx = seg.get("segment_idx", 0)
            for backend in feature_backends:
                feat_rel = f"video_feat/{backend}/{seg_idx:06d}.npy"
                feat_abs = os.path.join(root, feat_rel)
                if os.path.isfile(feat_abs):
                    continue
                os.makedirs(os.path.dirname(feat_abs), exist_ok=True)
                np.save(feat_abs, np.zeros(dims.get(backend, 2048), dtype=np.float32))
                count += 1
    print(f"Created {count} placeholder video embeddings.")
    return count


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Preprocess NATVIEW_EEGFMRI into CineBrain-compatible segment JSONs.")
    parser.add_argument(
        "--processed_root",
        type=str,
        required=True,
        help="Root of the processed per-TR data (e.g. …/NATVIEW_EEGFMRI/processed)",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        required=True,
        help="Directory where segment JSON files will be written.",
    )
    parser.add_argument("--num_tr", type=int, default=5, help="TRs per segment (default: 5)")
    parser.add_argument("--stride", type=int, default=1, help="Sliding window stride (default: 1)")
    parser.add_argument(
        "--no_require_video", action="store_true", help="Don't require video clips to exist for a TR to be valid"
    )
    parser.add_argument(
        "--extract_video_feat", action="store_true", help="Also extract video embeddings (requires GPU)"
    )
    parser.add_argument(
        "--feature-backends",
        nargs="+",
        default=["omni", "ib"],
        choices=["omni", "ib"],
        help="Feature backends to extract/placeholder (default: omni ib)",
    )
    parser.add_argument("--video_model", type=str, default="nvidia/omni-embed-nemotron-3b")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--placeholder",
        action="store_true",
        default=True,
        help="Create zero placeholder embeddings if real ones are missing (default: True)",
    )
    parser.add_argument("--no_placeholder", action="store_true", help="Do NOT create placeholder embeddings")

    args = parser.parse_args()

    print(f"Processed root   : {args.processed_root}")
    print(f"Output root      : {args.output_root}")
    print(f"num_tr={args.num_tr}  stride={args.stride}")
    print(f"Feature backends : {args.feature_backends}")
    print()

    # Step 1: Generate segment JSONs
    n_segs = generate_segment_jsons(
        processed_root=args.processed_root,
        output_root=args.output_root,
        num_tr=args.num_tr,
        stride=args.stride,
        require_video=not args.no_require_video,
    )
    print(f"\nTotal segment JSONs created: {n_segs}")

    # Step 2: Video embeddings
    if args.extract_video_feat:
        extract_video_embeddings(
            output_root=args.output_root,
            feature_backends=args.feature_backends,
            model_name=args.video_model,
            device=args.device,
        )
    elif not args.no_placeholder:
        create_placeholder_embeddings(
            output_root=args.output_root,
            feature_backends=args.feature_backends,
        )

    print("\nDone!")


if __name__ == "__main__":
    main()
