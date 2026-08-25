#!/usr/bin/env python3
"""
Extract video features for NATVIEW_EEGFMRI segment JSONs.

For each segment JSON under ``--segment_data_root``, reads ``video_clip_path``
and extracts:
  1. **NVIDIA omni-embed-nemotron-3b** (2048-dim) →
         segment_data/{task}/video_feat/{idx:06d}.npy   (in-place, replaces zeros)
  2. **ImageBind** (1024-dim) →
         segment_data_ib/{task}/video_feat/{idx:06d}.npy
     Segment JSONs are also copied to segment_data_ib/ with their ``"video"``
     field updated to the IB feature path.

Usage::

    # Omni only (replace zero placeholders):
    python tools/extract_natview_video_features.py \\
        --segment_data_root …/NATVIEW_EEGFMRI/segment_data \\
        --mode omni

    # ImageBind only:
    python tools/extract_natview_video_features.py \\
        --segment_data_root …/NATVIEW_EEGFMRI/segment_data \\
        --ib_root …/NATVIEW_EEGFMRI/segment_data_ib \\
        --mode ib

    # Both:
    python tools/extract_natview_video_features.py \\
        --segment_data_root …/NATVIEW_EEGFMRI/segment_data \\
        --ib_root …/NATVIEW_EEGFMRI/segment_data_ib \\
        --mode both
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------


def _extract_frames(clip_path: str, num_frames: int = 8) -> Optional[List]:
    """Extract *num_frames* uniformly-sampled RGB frames from a video clip."""
    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        print(f"  [WARN] cannot open: {clip_path}")
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None
    indices = np.linspace(0, max(0, total - 1), num_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames if frames else None


# ---------------------------------------------------------------------------
# Omni model
# ---------------------------------------------------------------------------

_OMNI_MODEL = None
_OMNI_PROC = None


def _load_omni(model_name: str, device: str):
    global _OMNI_MODEL, _OMNI_PROC
    if _OMNI_MODEL is not None:
        return _OMNI_MODEL, _OMNI_PROC
    from transformers import AutoModel, AutoProcessor

    print(f"[INFO] Loading omni model: {model_name} ...")
    dtype = torch.float16 if device == "cuda" else torch.float32
    # trust_remote_code required for NV-QwenOmni tokenizer/processor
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


def _omni_embed(clip_path: str, model_name: str, device: str, num_frames: int = 8) -> Optional[np.ndarray]:
    """Embed a video clip using NV-QwenOmni-Embed via chat-template API."""
    import torch.nn.functional as F

    model, processor = _load_omni(model_name, device)

    # Build chat-template message
    docs = [{"role": "user", "content": [{"type": "video", "video": clip_path}]}]
    texts_tmpl = processor.apply_chat_template(docs, add_generation_prompt=False, tokenize=False)

    # Try official qwen_omni_utils helper; fall back to raw path
    try:
        from qwen_omni_utils import process_mm_info

        _audio, _images, _videos = process_mm_info(docs, use_audio_in_video=False)
    except Exception:
        _audio, _images, _videos = None, None, [clip_path]

    fps_val = max(1, num_frames // 8)  # rough fps from desired frame count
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
        last = out.hidden_states[-1].float()  # (1, L, H)
        mask = batch["attention_mask"].bool()  # (1, L)
        last = last.masked_fill(~mask[..., None], 0.0)
        emb = last.sum(dim=1) / mask.sum(dim=1)[..., None]  # mean pooling
        emb = F.normalize(emb, dim=-1)
    return emb[0].cpu().numpy().astype(np.float32)  # (2048,)


# ---------------------------------------------------------------------------
# ImageBind model
# ---------------------------------------------------------------------------

_IB_MODEL = None


def _load_ib(device: str):
    global _IB_MODEL
    if _IB_MODEL is not None:
        return _IB_MODEL
    from imagebind.models import imagebind_model

    print("[INFO] Loading ImageBind model ...")
    m = imagebind_model.imagebind_huge(pretrained=True)
    m.eval()
    m.to(device)
    _IB_MODEL = m
    print("[INFO] ImageBind model loaded.")
    return _IB_MODEL


def _ib_embed(clip_path: str, device: str, num_frames: int = 8) -> Optional[np.ndarray]:
    from imagebind import data as imagebind_data
    from imagebind.models.imagebind_model import ModalityType

    model = _load_ib(device)
    try:
        inputs = {
            ModalityType.VISION: imagebind_data.load_and_transform_video_data(
                [clip_path],
                device,
                clip_duration=2,
                clips_per_video=1,
            )
        }
        with torch.no_grad():
            embs = model(inputs)
        emb = embs[ModalityType.VISION][0].cpu().numpy()  # shape (1024,)
        return emb.astype(np.float32)
    except Exception as e:
        print(f"  [WARN] IB failed for {clip_path}: {e}")
        return None


# ---------------------------------------------------------------------------
# Main extraction logic
# ---------------------------------------------------------------------------


def _collect_segments(segment_data_root: str):
    """Return list of (task_name, seg_idx, json_path) sorted by task/seg."""
    items = []
    root = Path(segment_data_root)
    for task_dir in sorted(root.iterdir()):
        if not task_dir.is_dir():
            continue
        for jf in sorted(task_dir.glob("segment_*.json")):
            try:
                seg_idx = int(jf.stem.split("_")[1])
            except (IndexError, ValueError):
                continue
            items.append((task_dir.name, seg_idx, str(jf)))
    return items


def run_extraction(
    segment_data_root: str,
    ib_root: Optional[str],
    mode: str,
    omni_model_name: str,
    device: str,
    num_frames: int,
    skip_existing: bool,
):
    segments = _collect_segments(segment_data_root)
    print(f"Found {len(segments)} segments to process (mode={mode}).")

    omni_done = omni_skip = omni_fail = 0
    ib_done = ib_skip = ib_fail = 0

    for task_name, seg_idx, json_path in segments:
        seg = json.load(open(json_path))
        clip_path = seg.get("video_clip_path", "")
        if not clip_path or not os.path.isfile(clip_path):
            print(f"  [WARN] clip missing for {json_path}: {clip_path}")
            continue

        # ── Omni ────────────────────────────────────────────────────────────
        if mode in ("omni", "both"):
            out_dir_omni = os.path.join(segment_data_root, task_name, "video_feat")
            os.makedirs(out_dir_omni, exist_ok=True)
            out_path_omni = os.path.join(out_dir_omni, f"{seg_idx:06d}.npy")

            is_placeholder = os.path.isfile(out_path_omni) and np.all(np.load(out_path_omni) == 0)
            already_real = os.path.isfile(out_path_omni) and not np.all(np.load(out_path_omni) == 0)

            if already_real and skip_existing:
                omni_skip += 1
            else:
                emb = _omni_embed(clip_path, omni_model_name, device, num_frames)
                if emb is not None:
                    np.save(out_path_omni, emb)
                    omni_done += 1
                    if (omni_done) % 50 == 0:
                        print(f"  [omni] extracted {omni_done} embeddings ...")
                else:
                    omni_fail += 1

        # ── ImageBind ────────────────────────────────────────────────────────
        if mode in ("ib", "both") and ib_root is not None:
            out_dir_ib = os.path.join(ib_root, task_name, "video_feat")
            os.makedirs(out_dir_ib, exist_ok=True)
            out_path_ib = os.path.join(out_dir_ib, f"{seg_idx:06d}.npy")

            if os.path.isfile(out_path_ib) and skip_existing:
                ib_skip += 1
            else:
                emb = _ib_embed(clip_path, device, num_frames)
                if emb is not None:
                    np.save(out_path_ib, emb)
                    ib_done += 1
                    if (ib_done) % 50 == 0:
                        print(f"  [ib] extracted {ib_done} embeddings ...")
                else:
                    ib_fail += 1

            # Copy / update segment JSON into ib_root
            ib_json_dir = os.path.join(ib_root, task_name)
            os.makedirs(ib_json_dir, exist_ok=True)
            ib_json_path = os.path.join(ib_json_dir, os.path.basename(json_path))
            if not os.path.isfile(ib_json_path) or not skip_existing:
                ib_seg = copy.deepcopy(seg)
                ib_seg["video"] = f"video_feat/{seg_idx:06d}.npy"  # same relative path
                with open(ib_json_path, "w") as f:
                    json.dump(ib_seg, f, ensure_ascii=False, indent=2)

    print("\n=== Extraction summary ===")
    if mode in ("omni", "both"):
        print(f"  Omni: done={omni_done}  skipped={omni_skip}  failed={omni_fail}")
    if mode in ("ib", "both"):
        print(f"  IB:   done={ib_done}   skipped={ib_skip}   failed={ib_fail}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description="Extract omni + ImageBind video features for NATVIEW segment JSONs.")
    ap.add_argument(
        "--segment_data_root",
        required=True,
        help="Root dir containing {task}/segment_*.json (e.g. .../segment_data)",
    )
    ap.add_argument(
        "--ib_root",
        default=None,
        help="Output root for IB features (e.g. .../segment_data_ib). " "Defaults to <segment_data_root>_ib.",
    )
    ap.add_argument(
        "--mode",
        choices=["omni", "ib", "both"],
        default="both",
        help="Which models to run (default: both).",
    )
    ap.add_argument(
        "--omni_model",
        default="nvidia/omni-embed-nemotron-3b",
        help="HuggingFace model id for omni embed.",
    )
    ap.add_argument(
        "--device",
        default="cuda",
        help="Torch device (default: cuda).",
    )
    ap.add_argument(
        "--num_frames",
        type=int,
        default=8,
        help="Frames to sample per clip (default: 8).",
    )
    ap.add_argument(
        "--no_skip",
        action="store_true",
        help="Re-extract even if .npy already exists (and is non-zero).",
    )
    args = ap.parse_args()

    if args.ib_root is None:
        args.ib_root = args.segment_data_root.rstrip("/") + "_ib"

    print(f"segment_data_root : {args.segment_data_root}")
    print(f"ib_root           : {args.ib_root}")
    print(f"mode              : {args.mode}")
    print(f"device            : {args.device}")
    print(f"num_frames        : {args.num_frames}")
    print(f"skip_existing     : {not args.no_skip}")
    print()

    run_extraction(
        segment_data_root=args.segment_data_root,
        ib_root=args.ib_root if args.mode in ("ib", "both") else None,
        mode=args.mode,
        omni_model_name=args.omni_model,
        device=args.device,
        num_frames=args.num_frames,
        skip_existing=not args.no_skip,
    )


if __name__ == "__main__":
    main()
