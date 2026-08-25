#!/usr/bin/env python
"""BrainBind -> Omni retrieval -> dataset text comparison -> Wan T2V video.

This qualitative pipeline is intentionally conservative:

1. Load a trained EEG/fMRI/Both/J-Dual Omni BrainBind checkpoint.
2. Encode neural samples and retrieve nearest Omni video-anchor features.
3. Convert retrieved video IDs into prompts using the dataset segment JSON
   text/metadata.
4. Compare the retrieved prompt/metadata with the target sample's JSON fields.
5. Optionally call a Wan text-to-video pipeline through diffusers.

The default mode is metadata-only, so it can be run on the server even before
Wan weights/dependencies are installed.  When video generation is enabled, the
default model is the smaller Wan2.1 1.3B T2V checkpoint rather than the much
larger Wan2.2 14B model.

Example:
    python tools/brain_omni_to_wan_video.py \
        experiment=v1_infonce_cinebrain_fmri_omni \
        ckpt_path=outputs/v1/v1_infonce_cinebrain_fmri_omni_seed42/checkpoints/best_val_recall.pt \
        +output_dir=outputs/qualitative/fmri_omni_wan_seed42 \
        +max_samples=16 \
        +top_k=5 \
        +generate_videos=false
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from accelerate.utils import set_seed
from omegaconf import DictConfig, OmegaConf

from src.data.datamodules.cinebrain_dm import _find_segment_jsons, _infer_video_id
from src.lit.module import BrainBindModule

logger = logging.getLogger(__name__)


TEXT_FIELDS = (
    "text",
    "caption",
    "description",
    "summary",
    "narration",
    "sentence",
    "prompt",
)

META_FIELDS = ("season", "episode", "segment_idx", "start", "end", "duration")


def _safe_name(value: str, max_len: int = 120) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value[:max_len] if len(value) > max_len else value


def _load_checkpoint(ckpt_path: str, model: BrainBindModule) -> dict:
    logger.info("Loading checkpoint: %s", ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_key = "model" if "model" in ckpt else "model_state_dict"
    if state_key not in ckpt:
        raise KeyError(f"Checkpoint has no model state dict. Keys: {list(ckpt.keys())}")
    missing, unexpected = model.load_state_dict(ckpt[state_key], strict=False)
    if missing:
        logger.warning("Missing checkpoint keys (%d): %s", len(missing), missing[:8])
    if unexpected:
        logger.warning("Unexpected checkpoint keys (%d): %s", len(unexpected), unexpected[:8])
    return ckpt


def _read_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _safe_join(json_path: str | Path, maybe_relative: str | None) -> Optional[str]:
    if not maybe_relative:
        return None
    p = Path(str(maybe_relative))
    if p.is_absolute():
        return str(p)
    return str((Path(json_path).parent / p).resolve())


def _extract_text(data: Dict[str, Any]) -> str:
    for field in TEXT_FIELDS:
        value = data.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _default_prompt(video_id: str, meta: Dict[str, Any]) -> str:
    bits = [f"retrieved naturalistic video segment {video_id}"]
    season = meta.get("season")
    episode = meta.get("episode")
    segment = meta.get("segment_idx")
    if season is not None or episode is not None or segment is not None:
        bits.append(f"season {season}, episode {episode}, segment {segment}")
    return (
        "A realistic cinematic naturalistic video clip, "
        + ", ".join(bits)
        + ". Natural lighting, coherent motion, no text overlays."
    )


def _prompt_from_meta(video_id: str, meta: Dict[str, Any]) -> str:
    text = str(meta.get("text", "")).strip()
    if text:
        return (
            "A realistic cinematic video clip matching this scene description: "
            f"{text}. Natural motion, coherent temporal continuity, no text overlays."
        )
    return _default_prompt(video_id, meta)


def _token_jaccard(a: str, b: str) -> float:
    def toks(x: str) -> set[str]:
        return set(re.findall(r"[A-Za-z0-9]+", x.lower()))

    ta, tb = toks(a), toks(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(len(ta | tb), 1)


def _segment_metadata(root: str) -> Dict[str, Dict[str, Any]]:
    """Build video_id -> JSON text/metadata map from segment_*.json files."""
    out: Dict[str, Dict[str, Any]] = {}
    for rel_path, json_path in _find_segment_jsons(root).items():
        data = _read_json(json_path)
        video_id = _infer_video_id(data, rel_path)
        meta = {k: data.get(k) for k in META_FIELDS if k in data}
        text = _extract_text(data)
        meta.update(
            {
                "video_id": video_id,
                "json_rel_path": rel_path,
                "json_path": str(json_path),
                "text": text,
                "video_clip_path": _safe_join(json_path, data.get("video_clip_path")),
                "video_feature": _safe_join(json_path, data.get("video")),
            }
        )
        out[str(video_id)] = meta
    return out


def _as_str_list(value: Any, n: int) -> List[str]:
    if value is None:
        return ["unknown"] * n
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value]
    return [str(x) for x in list(value)]


@torch.no_grad()
def _collect_embeddings(
    model: BrainBindModule,
    dataloader,
    device: torch.device,
    max_samples: int,
) -> Tuple[torch.Tensor, torch.Tensor, List[str], List[str], List[int]]:
    model.eval()
    brain_chunks: List[torch.Tensor] = []
    video_chunks: List[torch.Tensor] = []
    video_ids: List[str] = []
    subject_ids: List[str] = []
    stim_labels: List[int] = []
    n_seen = 0

    for batch in dataloader:
        batch_dev = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        result = model(batch_dev)
        if result.get("emb_a") is None or result.get("emb_b") is None:
            raise RuntimeError("Model did not produce contrastive embeddings.")

        a = result["emb_a"].detach().cpu()
        b = result["emb_b"].detach().cpu()
        n = a.shape[0]
        brain_chunks.append(a)
        video_chunks.append(b)
        video_ids.extend(_as_str_list(batch.get("video_id"), n))
        subject_ids.extend(_as_str_list(batch.get("subject_id"), n))
        if "stim_label" in batch:
            stim_labels.extend([int(x) for x in batch["stim_label"].view(-1).tolist()])
        else:
            stim_labels.extend([-1] * n)

        n_seen += n
        if max_samples > 0 and n_seen >= max_samples:
            break

    brain = F.normalize(torch.cat(brain_chunks, dim=0), dim=-1)
    video = F.normalize(torch.cat(video_chunks, dim=0), dim=-1)
    if max_samples > 0:
        brain = brain[:max_samples]
        video = video[:max_samples]
        video_ids = video_ids[:max_samples]
        subject_ids = subject_ids[:max_samples]
        stim_labels = stim_labels[:max_samples]
    return brain, video, video_ids, subject_ids, stim_labels


def _build_rows(
    brain: torch.Tensor,
    video: torch.Tensor,
    video_ids: List[str],
    subject_ids: List[str],
    stim_labels: List[int],
    metadata: Dict[str, Dict[str, Any]],
    top_k: int,
    prompt_manifest: Dict[str, str],
) -> List[Dict[str, Any]]:
    sim = brain @ video.T
    top_scores, top_indices = torch.topk(sim, k=min(top_k, sim.shape[1]), dim=1)
    rows: List[Dict[str, Any]] = []

    for i in range(sim.shape[0]):
        target_id = video_ids[i]
        target_meta = metadata.get(target_id, {"video_id": target_id, "text": ""})
        target_text = str(target_meta.get("text", ""))
        retrieved: List[Dict[str, Any]] = []

        for rank, (score, j) in enumerate(
            zip(top_scores[i].tolist(), top_indices[i].tolist()), start=1
        ):
            ret_id = video_ids[int(j)]
            ret_meta = metadata.get(ret_id, {"video_id": ret_id, "text": ""})
            ret_text = str(ret_meta.get("text", ""))
            prompt = prompt_manifest.get(ret_id, _prompt_from_meta(ret_id, ret_meta))
            retrieved.append(
                {
                    "rank": rank,
                    "retrieved_video_id": ret_id,
                    "retrieval_score": float(score),
                    "exact_video_match": ret_id == target_id,
                    "same_stim_label": stim_labels[int(j)] == stim_labels[i],
                    "text_jaccard_with_target": _token_jaccard(target_text, ret_text),
                    "prompt": prompt,
                    "json_metadata": ret_meta,
                }
            )

        rows.append(
            {
                "query_index": i,
                "query_subject_id": subject_ids[i],
                "target_video_id": target_id,
                "target_stim_label": stim_labels[i],
                "target_text": target_text,
                "target_json_metadata": target_meta,
                "top_retrievals": retrieved,
                "best_prompt": retrieved[0]["prompt"] if retrieved else "",
            }
        )
    return rows


def _load_prompt_manifest(path: str | None) -> Dict[str, str]:
    if not path:
        return {}
    payload = _read_json(path)
    if not isinstance(payload, dict):
        raise ValueError("prompt_manifest must be {video_id: prompt}.")
    return {str(k): str(v) for k, v in payload.items()}


def _summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    best = [r["top_retrievals"][0] for r in rows if r["top_retrievals"]]
    return {
        "num_queries": len(rows),
        "top1_exact_video_match": sum(x["exact_video_match"] for x in best) / len(best),
        "top1_same_stim_label": sum(x["same_stim_label"] for x in best) / len(best),
        "top1_mean_text_jaccard": sum(x["text_jaccard_with_target"] for x in best)
        / len(best),
    }


def _build_wan_pipeline(cfg: DictConfig, device: torch.device):
    if not bool(cfg.get("generate_videos", False)):
        return None
    try:
        import diffusers
    except ImportError as exc:
        raise ImportError(
            "diffusers is required for Wan generation. Run with "
            "+generate_videos=false to export retrieval prompts only."
        ) from exc

    class_name = str(cfg.get("wan_pipeline_class", "DiffusionPipeline"))
    if class_name.lower() in {"auto", "diffusionpipeline"}:
        pipeline_cls = diffusers.DiffusionPipeline
    elif hasattr(diffusers, class_name):
        pipeline_cls = getattr(diffusers, class_name)
    else:
        available = [x for x in dir(diffusers) if "Wan" in x or "Video" in x or x == "DiffusionPipeline"]
        raise AttributeError(
            f"diffusers has no {class_name}. Available likely classes: {available}. "
            "For Wan2.1, prefer +wan_pipeline_class=DiffusionPipeline. If that also fails, "
            "upgrade the server environment with: pip install -U 'diffusers>=0.34.0' "
            "transformers accelerate ftfy imageio imageio-ffmpeg"
        )

    model_id = str(cfg.get("wan_model_id", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    try:
        pipe = pipeline_cls.from_pretrained(model_id, torch_dtype=dtype)
    except TypeError:
        # Newer Diffusers model cards use dtype=..., while many installed
        # releases still expect torch_dtype=....
        pipe = pipeline_cls.from_pretrained(model_id, dtype=dtype)
    except (AttributeError, ImportError, ValueError) as exc:
        raise RuntimeError(
            "Failed to load the Wan Diffusers pipeline. The model card uses "
            "DiffusionPipeline.from_pretrained(...), but older diffusers builds "
            "do not include the Wan components required by this checkpoint. "
            "Upgrade with: pip install -U 'diffusers>=0.34.0' transformers "
            "accelerate ftfy imageio imageio-ffmpeg"
        ) from exc

    if hasattr(pipe, "to"):
        pipe = pipe.to(device)
    if bool(cfg.get("enable_model_cpu_offload", False)) and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
    if bool(cfg.get("enable_attention_slicing", True)) and hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    return pipe


def _as_video_array(frames_or_video: Any) -> np.ndarray:
    """Convert common diffusers video outputs to [T, H, W, C] uint8."""
    try:
        from PIL import Image
    except Exception:  # pragma: no cover - PIL should normally exist.
        Image = None

    x = frames_or_video
    if isinstance(x, torch.Tensor):
        x = x.detach().float().cpu().numpy()

    if isinstance(x, list):
        # Common forms: List[PIL.Image], List[np.ndarray], or [List[PIL.Image]]
        # when a pipeline returns a batch of one video.
        if len(x) == 1 and isinstance(x[0], list):
            x = x[0]
        if Image is not None and x and isinstance(x[0], Image.Image):
            x = np.stack([np.asarray(frame.convert("RGB")) for frame in x], axis=0)
        else:
            x = np.asarray(x)

    arr = np.asarray(x)
    if arr.ndim == 5:
        # Batch dimension plus one of:
        #   [B, T, H, W, C], [B, C, T, H, W], [B, T, C, H, W]
        arr = arr[0]
        if arr.ndim != 4:
            raise ValueError(f"Unsupported video shape after batch squeeze: {arr.shape}")

    if arr.ndim == 4:
        if arr.shape[-1] in (1, 3, 4):
            # [T, H, W, C]
            pass
        elif arr.shape[1] in (1, 3, 4):
            # [T, C, H, W]
            arr = np.transpose(arr, (0, 2, 3, 1))
        elif arr.shape[0] in (1, 3, 4):
            # [C, T, H, W]
            arr = np.transpose(arr, (1, 2, 3, 0))
        else:
            raise ValueError(
                "Could not infer channel dimension for video array with "
                f"shape {arr.shape}; expected [T,H,W,C], [T,C,H,W], or [C,T,H,W]."
            )
    elif arr.ndim == 3:
        # [T, H, W] grayscale video is acceptable after adding a channel.
        arr = arr[..., None]
    else:
        raise ValueError(f"Unsupported video output shape: {arr.shape}")

    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]

    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if float(arr.min()) < 0.0 and float(arr.max()) <= 1.0:
            arr = (arr + 1.0) / 2.0
        if float(arr.max()) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).round().astype(np.uint8)
    return arr


def _export_video(frames_or_video: Any, path: Path, fps: int) -> None:
    import imageio.v3 as iio

    frames = _as_video_array(frames_or_video)
    if frames.ndim != 4 or frames.shape[-1] not in (1, 3, 4):
        raise ValueError(
            f"Video export expects [T,H,W,C] with 1/3/4 channels; got {frames.shape}"
        )
    iio.imwrite(path, frames, fps=fps)


def _generate_wan_videos(
    pipe,
    rows: List[Dict[str, Any]],
    output_dir: Path,
    cfg: DictConfig,
    device: torch.device,
) -> None:
    if pipe is None:
        return

    video_dir = output_dir / "wan2p2_videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    n_generate = int(cfg.get("num_generate", min(4, len(rows))))
    seed = int(cfg.get("generation_seed", 1234))
    generator = torch.Generator(device=device.type).manual_seed(seed)
    fps = int(cfg.get("fps", 16))
    kwargs = {
        "num_inference_steps": int(cfg.get("num_inference_steps", 30)),
        "guidance_scale": float(cfg.get("guidance_scale", 5.0)),
        "height": int(cfg.get("height", 480)),
        "width": int(cfg.get("width", 832)),
        "num_frames": int(cfg.get("num_frames", 81)),
        "generator": generator,
    }
    negative_prompt = str(
        cfg.get(
            "negative_prompt",
            "low quality, blurry, distorted anatomy, text, watermark, logo, flicker",
        )
    )

    for row in rows[:n_generate]:
        prompt = row["best_prompt"]
        try:
            result = pipe(prompt=prompt, negative_prompt=negative_prompt, **kwargs)
        except TypeError:
            # Some Wan/diffusers versions may not expose negative_prompt.
            result = pipe(prompt=prompt, **kwargs)

        video_obj = None
        if hasattr(result, "frames"):
            video_obj = result.frames[0] if isinstance(result.frames, list) else result.frames
        elif hasattr(result, "videos"):
            video_obj = result.videos[0] if isinstance(result.videos, list) else result.videos
        else:
            video_obj = result[0]

        out_path = video_dir / f"{row['query_index']:04d}_{_safe_name(row['target_video_id'])}.mp4"
        try:
            _export_video(video_obj, out_path, fps=fps)
            row["wan_video_path"] = str(out_path)
            logger.info("Saved Wan video: %s", out_path)
        except Exception as exc:
            row["wan_generation_error"] = f"{type(exc).__name__}: {exc}"
            logger.exception("Failed to export Wan video for query %s", row["query_index"])


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> Dict[str, Any]:
    logging.basicConfig(level=logging.INFO)
    logger.info("Resolved config:\n%s", OmegaConf.to_yaml(cfg))

    ckpt_path = cfg.get("ckpt_path", None)
    if not ckpt_path:
        raise ValueError("Provide ckpt_path=/path/to/checkpoint.pt")
    if not os.path.exists(str(ckpt_path)):
        raise FileNotFoundError(str(ckpt_path))

    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    datamodule = hydra.utils.instantiate(cfg.data)
    try:
        datamodule.setup("test")
        dataloader = datamodule.test_dataloader()
        split = "test"
    except Exception as exc:
        logger.warning("Test split unavailable (%s); falling back to validation split.", exc)
        datamodule.setup("fit")
        dataloader = datamodule.val_dataloader()
        split = "val"

    model = BrainBindModule(cfg).to(device)
    ckpt = _load_checkpoint(str(ckpt_path), model)

    root_for_metadata = str(cfg.get("segment_json_root", cfg.data.root1))
    metadata = _segment_metadata(root_for_metadata)
    logger.info("Loaded %d segment JSON metadata entries from %s", len(metadata), root_for_metadata)

    max_samples = int(cfg.get("max_samples", 16))
    top_k = int(cfg.get("top_k", 5))
    brain, video, video_ids, subject_ids, stim_labels = _collect_embeddings(
        model, dataloader, device, max_samples=max_samples
    )
    prompt_manifest = _load_prompt_manifest(cfg.get("prompt_manifest", None))
    rows = _build_rows(
        brain=brain,
        video=video,
        video_ids=video_ids,
        subject_ids=subject_ids,
        stim_labels=stim_labels,
        metadata=metadata,
        top_k=top_k,
        prompt_manifest=prompt_manifest,
    )

    output_dir = Path(str(cfg.get("output_dir", "outputs/brain_omni_wan_video")))
    output_dir.mkdir(parents=True, exist_ok=True)

    pipe = _build_wan_pipeline(cfg, device)
    _generate_wan_videos(pipe, rows, output_dir, cfg, device)

    payload = {
        "experiment": str(cfg.get("task_name", "")),
        "ckpt_path": str(ckpt_path),
        "epoch": ckpt.get("epoch"),
        "split": split,
        "max_samples": max_samples,
        "top_k": top_k,
        "segment_json_root": root_for_metadata,
        "summary": _summarize(rows),
        "generate_videos": bool(cfg.get("generate_videos", False)),
        "wan_model_id": str(cfg.get("wan_model_id", "")),
        "rows": rows,
    }
    out_path = output_dir / "brain_omni_to_wan_metadata.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    prompt_path = output_dir / "wan_prompts.jsonl"
    with open(prompt_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(
                json.dumps(
                    {
                        "query_index": row["query_index"],
                        "target_video_id": row["target_video_id"],
                        "prompt": row["best_prompt"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    logger.info("Wrote metadata: %s", out_path)
    logger.info("Wrote prompts:  %s", prompt_path)
    return payload


if __name__ == "__main__":
    main()
