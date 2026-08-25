#!/usr/bin/env python
"""Retrieval-conditioned SDXL reconstruction test for BrainBind v1.

This is a qualitative evaluation tool:
  1. Load a trained BrainBind checkpoint.
  2. Encode test brain signals into the shared video-feature space.
  3. Retrieve nearest gallery video feature for each brain query.
  4. Convert the retrieved video_id to a text prompt with a JSON manifest.
  5. Optionally generate SDXL images from those prompts.

The script does not train or modify BrainBind. It is meant to test whether the
learned InfoNCE space retrieves visually meaningful targets that can condition a
generative reconstruction pipeline.

Example:
    python tools/sdxl_reconstruction_eval.py \\
        experiment=v1_infonce_cinebrain_both_imagebind \\
        ckpt_path=/path/to/best_model.pt \\
        +prompt_manifest=/path/to/video_id_to_prompt.json \\
        +recon_output_dir=outputs/sdxl_recon/cinebrain_both_ib \\
        +max_samples=32
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

import hydra
import torch
import torch.nn.functional as F
from accelerate.utils import set_seed
from omegaconf import DictConfig, OmegaConf

from src.lit.module import BrainBindModule

logger = logging.getLogger(__name__)


def _load_checkpoint(ckpt_path: str, model: BrainBindModule) -> dict:
    logger.info("Loading checkpoint: %s", ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_key = "model" if "model" in ckpt else "model_state_dict"
    if state_key not in ckpt:
        raise KeyError(f"Checkpoint has no model state dict. Keys: {list(ckpt.keys())}")

    missing, unexpected = model.load_state_dict(ckpt[state_key], strict=False)
    if missing:
        logger.warning("Missing keys (%d): %s", len(missing), missing[:8])
    if unexpected:
        logger.warning("Unexpected keys (%d): %s", len(unexpected), unexpected[:8])
    return ckpt


def _load_prompt_manifest(path: str | None) -> Dict[str, str]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError("prompt_manifest must be a JSON object: {video_id: prompt}")
    return {str(k): str(v) for k, v in payload.items()}


def _safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value[:120] if len(value) > 120 else value


def _default_prompt(video_id: str) -> str:
    return (
        "a naturalistic video frame reconstruction, realistic photographic style, "
        f"retrieved segment identifier {video_id}"
    )


@torch.no_grad()
def _collect_embeddings(
    model: BrainBindModule,
    dataloader,
    device: torch.device,
    max_samples: int,
) -> Tuple[torch.Tensor, torch.Tensor, List[str], List[str]]:
    model.eval()
    brain_embs: List[torch.Tensor] = []
    video_embs: List[torch.Tensor] = []
    video_ids: List[str] = []
    subject_ids: List[str] = []
    n_seen = 0

    for batch in dataloader:
        batch_on_device = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        result = model(batch_on_device)
        if result["emb_a"] is None or result["emb_b"] is None:
            raise RuntimeError(
                "No contrastive embeddings were produced. Use an InfoNCE/SupCon experiment with video features."
            )

        a = result["emb_a"].detach().cpu()
        b = result["emb_b"].detach().cpu()
        brain_embs.append(a)
        video_embs.append(b)

        ids = batch.get("video_id", ["unknown"] * a.shape[0])
        subs = batch.get("subject_id", ["unknown"] * a.shape[0])
        video_ids.extend([str(x) for x in ids])
        subject_ids.extend([str(x) for x in subs])

        n_seen += a.shape[0]
        if max_samples > 0 and n_seen >= max_samples:
            break

    brain = F.normalize(torch.cat(brain_embs, dim=0), dim=-1)
    video = F.normalize(torch.cat(video_embs, dim=0), dim=-1)
    if max_samples > 0:
        brain = brain[:max_samples]
        video = video[:max_samples]
        video_ids = video_ids[:max_samples]
        subject_ids = subject_ids[:max_samples]
    return brain, video, video_ids, subject_ids


def _maybe_build_sdxl_pipeline(cfg: DictConfig, device: torch.device):
    metadata_only = bool(cfg.get("metadata_only", False))
    if metadata_only:
        return None

    try:
        from diffusers import StableDiffusionXLPipeline
    except ImportError as exc:
        raise ImportError(
            "diffusers is required for SDXL generation. Install it or run with +metadata_only=true."
        ) from exc

    model_id = str(cfg.get("sdxl_model_id", "stabilityai/stable-diffusion-xl-base-1.0"))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    pipe = StableDiffusionXLPipeline.from_pretrained(model_id, torch_dtype=dtype, use_safetensors=True)
    pipe = pipe.to(device)
    if bool(cfg.get("enable_attention_slicing", True)):
        pipe.enable_attention_slicing()
    return pipe


def _generate_images(
    pipe,
    rows: List[Dict[str, Any]],
    output_dir: Path,
    cfg: DictConfig,
    device: torch.device,
) -> None:
    if pipe is None:
        return

    seed = int(cfg.get("generation_seed", 1234))
    generator = torch.Generator(device=device.type).manual_seed(seed)
    steps = int(cfg.get("num_inference_steps", 30))
    guidance = float(cfg.get("guidance_scale", 6.0))
    height = int(cfg.get("height", 768))
    width = int(cfg.get("width", 768))
    negative_prompt = str(
        cfg.get(
            "negative_prompt",
            "low quality, blurry, distorted, text, watermark, logo, duplicate objects",
        )
    )

    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    for row in rows:
        prompt = row["prompt"]
        image = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=steps,
            guidance_scale=guidance,
            height=height,
            width=width,
            generator=generator,
        ).images[0]
        image_path = image_dir / f"{row['rank']:04d}_{_safe_name(row['retrieved_video_id'])}.png"
        image.save(image_path)
        row["image_path"] = str(image_path)


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    logging.basicConfig(level=logging.INFO)
    logger.info("Resolved config:\n%s", OmegaConf.to_yaml(cfg))

    ckpt_path = cfg.get("ckpt_path")
    if not ckpt_path:
        raise ValueError("Provide ckpt_path=/path/to/best_model.pt")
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
        logger.warning("Test split unavailable (%s); falling back to val.", exc)
        datamodule.setup("fit")
        dataloader = datamodule.val_dataloader()
        split = "val"

    model = BrainBindModule(cfg).to(device)
    ckpt = _load_checkpoint(str(ckpt_path), model)

    max_samples = int(cfg.get("max_samples", 32))
    brain, video, video_ids, subject_ids = _collect_embeddings(model, dataloader, device, max_samples)
    sim = brain @ video.T
    top_scores, top_indices = sim.max(dim=1)

    prompts = _load_prompt_manifest(cfg.get("prompt_manifest"))
    rows: List[Dict[str, Any]] = []
    for i, (score, j) in enumerate(zip(top_scores.tolist(), top_indices.tolist())):
        target_video_id = video_ids[i]
        retrieved_video_id = video_ids[j]
        prompt = prompts.get(retrieved_video_id, _default_prompt(retrieved_video_id))
        rows.append(
            {
                "rank": i,
                "split": split,
                "query_subject_id": subject_ids[i],
                "target_video_id": target_video_id,
                "retrieved_video_id": retrieved_video_id,
                "retrieval_score": float(score),
                "is_exact_video_match": target_video_id == retrieved_video_id,
                "prompt": prompt,
            }
        )

    output_dir = Path(str(cfg.get("recon_output_dir", "outputs/sdxl_reconstruction")))
    output_dir.mkdir(parents=True, exist_ok=True)

    pipe = _maybe_build_sdxl_pipeline(cfg, device)
    _generate_images(pipe, rows, output_dir, cfg, device)

    payload = {
        "ckpt_path": str(ckpt_path),
        "epoch": ckpt.get("epoch"),
        "best_val_loss": ckpt.get("best_loss"),
        "experiment": cfg.get("task_name", ""),
        "split": split,
        "max_samples": max_samples,
        "metadata_only": bool(cfg.get("metadata_only", False)),
        "rows": rows,
    }
    out_path = output_dir / "sdxl_reconstruction_metadata.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    logger.info("Saved reconstruction metadata to %s", out_path)


if __name__ == "__main__":
    main()
