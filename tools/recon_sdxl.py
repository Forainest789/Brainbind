#!/usr/bin/env python
"""
Run SDXL reconstruction on the test split.

Pipeline at inference:
    brain_signal  →  [frozen BrainBind]  →  z_b
    z_b           →  [trained BrainToPromptMapper]  →  (prompt_embeds, pooled)
    (prompt_embeds, pooled)  →  [SDXL UNet+VAE]  →  reconstructed image

Evaluation metrics (computed against ground truth video key frame):
    - CLIP similarity        (semantic)
    - SSIM                   (structural)
    - LPIPS                  (perceptual)
    - PixCorr                (pixel correlation)

Output:
    outputs/<task>/recon/
        gt_<i>.png            ground-truth video frame
        pred_<i>.png          SDXL reconstruction
        metrics.json          per-sample + aggregate metrics

Usage:
    python tools/recon_sdxl.py \\
        experiment=infonce_matrix/cb_jdual_omni \\
        ckpt_path=outputs/.../best_model.pt \\
        mapper_path=outputs/.../brain_to_prompt.pt \\
        +sdxl.num_samples=50 \\
        +sdxl.num_inference_steps=30
"""

import json
import logging
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from accelerate.utils import set_seed

from src.lit.module import BrainBindModule
from src.models.recon.brain_to_prompt import BrainToPromptMapper

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Image utilities
# ---------------------------------------------------------------------------

def _video_clip_to_keyframe(video_clip_path: str, target_size: int = 1024) -> Image.Image:
    """Extract the middle frame of a video clip as a PIL Image.
    Falls back to a black image if the file is missing or decode fails."""
    if not os.path.isfile(video_clip_path):
        return Image.new("RGB", (target_size, target_size), color=(0, 0, 0))
    try:
        import imageio.v3 as iio
        frames = iio.imread(video_clip_path)            # [T, H, W, C]
        if frames.ndim == 3:
            frames = frames[None]
        mid = frames[len(frames) // 2]
        img = Image.fromarray(mid).convert("RGB").resize((target_size, target_size))
        return img
    except Exception as e:
        logger.warning(f"Failed to decode {video_clip_path}: {e}")
        return Image.new("RGB", (target_size, target_size), color=(0, 0, 0))


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.array(img).astype(np.float32) / 255.0       # H W 3
    return torch.from_numpy(arr).permute(2, 0, 1)        # 3 H W


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@torch.no_grad()
def _clip_score(clip_model, clip_preprocess, img_a: Image.Image, img_b: Image.Image,
                device: torch.device) -> float:
    a = clip_preprocess(img_a).unsqueeze(0).to(device)
    b = clip_preprocess(img_b).unsqueeze(0).to(device)
    fa = clip_model.encode_image(a)
    fb = clip_model.encode_image(b)
    return F.cosine_similarity(fa, fb, dim=-1).item()


def _ssim(img_a: Image.Image, img_b: Image.Image) -> float:
    try:
        from skimage.metrics import structural_similarity as ssim
    except ImportError:
        return float("nan")
    a = np.array(img_a.convert("L"))
    b = np.array(img_b.convert("L"))
    if a.shape != b.shape:
        b = np.array(img_b.resize(img_a.size).convert("L"))
    return float(ssim(a, b, data_range=255))


def _pixcorr(img_a: Image.Image, img_b: Image.Image) -> float:
    a = np.array(img_a.convert("RGB"), dtype=np.float32).ravel()
    if img_b.size != img_a.size:
        img_b = img_b.resize(img_a.size)
    b = np.array(img_b.convert("RGB"), dtype=np.float32).ravel()
    a = (a - a.mean()) / (a.std() + 1e-6)
    b = (b - b.mean()) / (b.std() + 1e-6)
    return float(np.mean(a * b))


@torch.no_grad()
def _lpips(lpips_model, img_a: Image.Image, img_b: Image.Image, device: torch.device) -> float:
    if lpips_model is None:
        return float("nan")
    a = _pil_to_tensor(img_a.resize((256, 256))).unsqueeze(0).to(device) * 2 - 1
    b = _pil_to_tensor(img_b.resize((256, 256))).unsqueeze(0).to(device) * 2 - 1
    return float(lpips_model(a, b).item())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    ckpt_path = cfg.get("ckpt_path", None)
    mapper_path = cfg.get("mapper_path", None)
    if not ckpt_path or not os.path.exists(ckpt_path):
        raise ValueError(f"Need valid ckpt_path. Got: {ckpt_path}")
    if not mapper_path or not os.path.exists(mapper_path):
        raise ValueError(f"Need valid mapper_path. Got: {mapper_path}")

    sdxl_cfg = cfg.get("sdxl", OmegaConf.create({}))
    model_id = sdxl_cfg.get("model_id", "stabilityai/stable-diffusion-xl-base-1.0")
    num_samples = int(sdxl_cfg.get("num_samples", 50))
    num_steps = int(sdxl_cfg.get("num_inference_steps", 30))
    guidance = float(sdxl_cfg.get("guidance_scale", 5.0))

    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    # ── 1. data ──
    datamodule = hydra.utils.instantiate(cfg.data)
    try:
        datamodule.setup("test")
        test_loader = datamodule.test_dataloader()
    except Exception:
        datamodule.setup("fit")
        test_loader = datamodule.val_dataloader()

    # ── 2. BrainBind (frozen) ──
    brainbind = BrainBindModule(cfg).to(device)
    bb_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    brainbind.load_state_dict(bb_ckpt.get("model", bb_ckpt.get("model_state_dict")), strict=False)
    brainbind.eval()

    # ── 3. Mapper ──
    brain_dim = int(cfg.get("embed_dim", 2048))
    mapper = BrainToPromptMapper(brain_dim=brain_dim).to(device).to(torch.float32)
    map_ckpt = torch.load(mapper_path, map_location="cpu", weights_only=False)
    mapper.load_state_dict(map_ckpt["mapper"])
    mapper.eval()

    # ── 4. SDXL ──
    from diffusers import StableDiffusionXLPipeline
    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        use_safetensors=True,
        variant="fp16" if dtype == torch.float16 else None,
    ).to(device)

    # ── 5. Metric models ──
    try:
        import clip                                            # OpenAI CLIP
        clip_model, clip_pre = clip.load("ViT-B/32", device=device)
        clip_model.eval()
    except Exception as e:
        logger.warning(f"OpenAI CLIP not available ({e}); CLIP score disabled.")
        clip_model = clip_pre = None

    try:
        import lpips
        lpips_model = lpips.LPIPS(net="alex").to(device).eval()
    except Exception as e:
        logger.warning(f"lpips not available ({e}); LPIPS disabled.")
        lpips_model = None

    # ── 6. Generation + metrics ──
    out_dir = Path(cfg.paths.get("output_dir", "outputs")) / "recon"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_sample = []
    n_done = 0
    for batch in test_loader:
        if n_done >= num_samples:
            break

        tensor_batch = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }

        # 6a. brain → embedding → prompt embeds
        with torch.no_grad():
            bb_out = brainbind.encode(tensor_batch)
            z_b = bb_out["embedding"].float()

            prompt_embeds, pooled = mapper(z_b)

            # SDXL needs the negative branch too — use zeros
            neg_prompt = torch.zeros_like(prompt_embeds)
            neg_pooled = torch.zeros_like(pooled)

            images = pipe(
                prompt_embeds=prompt_embeds.to(dtype),
                negative_prompt_embeds=neg_prompt.to(dtype),
                pooled_prompt_embeds=pooled.to(dtype),
                negative_pooled_prompt_embeds=neg_pooled.to(dtype),
                num_inference_steps=num_steps,
                guidance_scale=guidance,
            ).images                                            # list of PIL

        # 6b. per-sample compare with ground-truth
        for i, gen_img in enumerate(images):
            if n_done >= num_samples:
                break
            video_id = batch.get("video_id", ["?"] * len(images))[i]
            video_clip = (batch.get("video_clip_path", [None] * len(images)) or [None] * len(images))[i]
            gt_img = _video_clip_to_keyframe(str(video_clip), target_size=gen_img.size[0]) \
                     if video_clip else Image.new("RGB", gen_img.size, color=(0, 0, 0))

            # Save
            gt_img.save(out_dir / f"gt_{n_done:04d}_{video_id}.png")
            gen_img.save(out_dir / f"pred_{n_done:04d}_{video_id}.png")

            # Metrics
            m = {
                "idx": n_done,
                "video_id": str(video_id),
                "clip_sim": (
                    _clip_score(clip_model, clip_pre, gt_img, gen_img, device)
                    if clip_model is not None else float("nan")
                ),
                "ssim": _ssim(gt_img, gen_img),
                "pixcorr": _pixcorr(gt_img, gen_img),
                "lpips": _lpips(lpips_model, gt_img, gen_img, device),
            }
            per_sample.append(m)
            n_done += 1
            logger.info(
                f"[{n_done}/{num_samples}] {video_id}  "
                f"CLIP={m['clip_sim']:.3f}  SSIM={m['ssim']:.3f}  "
                f"PixCorr={m['pixcorr']:.3f}  LPIPS={m['lpips']:.3f}"
            )

    # ── 7. Aggregate ──
    def _mean(key):
        vals = [s[key] for s in per_sample if not np.isnan(s[key])]
        return float(np.mean(vals)) if vals else float("nan")

    aggregate = {k: _mean(k) for k in ["clip_sim", "ssim", "pixcorr", "lpips"]}
    aggregate["n_samples"] = len(per_sample)

    with open(out_dir / "metrics.json", "w") as f:
        json.dump({"aggregate": aggregate, "per_sample": per_sample}, f, indent=2)

    logger.info("=" * 60)
    logger.info("Reconstruction metrics (aggregate):")
    for k, v in aggregate.items():
        logger.info(f"  {k}: {v}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
