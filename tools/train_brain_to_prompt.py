#!/usr/bin/env python
"""
Train the BrainToPromptMapper on top of a frozen BrainBind backbone.

Pipeline:
    1. Load a trained BrainBind checkpoint (frozen).
    2. Extract brain embeddings z_b for the train split.
    3. Extract SDXL prompt-embedding TARGETS by:
         - encoding ground-truth video key frame via SDXL's text encoders, OR
         - using a saved (prompt_embeds, pooled) pair if available.
       Default path uses the *image* features → projected as a stand-in for
       prompt embeddings (recommended: also train with SDXL.text_encoder
       outputs for the original caption, see --caption_supervision).
    4. Train BrainToPromptMapper to regress (prompt_embeds, pooled) from z_b.

Usage:
    python tools/train_brain_to_prompt.py \\
        experiment=infonce_matrix/cb_jdual_omni \\
        ckpt_path=outputs/.../best_model.pt \\
        +sdxl.model_id=stabilityai/stable-diffusion-xl-base-1.0 \\
        +sdxl.num_epochs=20

Output:
    outputs/<task>/brain_to_prompt.pt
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
from torch.utils.data import DataLoader
from tqdm import tqdm
from accelerate.utils import set_seed

from src.lit.module import BrainBindModule
from src.models.recon.brain_to_prompt import BrainToPromptMapper

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
def _load_brainbind(ckpt_path: str, cfg: DictConfig, device: torch.device) -> BrainBindModule:
    """Load and freeze BrainBind model."""
    model = BrainBindModule(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt.get("model_state_dict"))
    model.load_state_dict(state, strict=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    logger.info(f"Loaded frozen BrainBind from {ckpt_path}")
    return model


def _load_sdxl_pipeline(model_id: str, device: torch.device, dtype=torch.float16):
    """Load SDXL pipeline; we only need its text encoders here."""
    try:
        from diffusers import StableDiffusionXLPipeline
    except ImportError as e:
        raise ImportError(
            "diffusers is required for SDXL reconstruction. "
            "Install with: pip install diffusers transformers accelerate safetensors"
        ) from e

    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        use_safetensors=True,
        variant="fp16" if dtype == torch.float16 else None,
    )
    pipe = pipe.to(device)
    pipe.unet.eval()
    pipe.vae.eval()
    pipe.text_encoder.eval()
    pipe.text_encoder_2.eval()
    return pipe


@torch.no_grad()
def _encode_text_targets(pipe, prompts, device, dtype):
    """Run SDXL text encoders on a list of caption strings → target embeds."""
    (
        prompt_embeds,
        negative_prompt_embeds,
        pooled_prompt_embeds,
        negative_pooled_prompt_embeds,
    ) = pipe.encode_prompt(
        prompt=prompts,
        device=device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=False,
    )
    return prompt_embeds.to(dtype), pooled_prompt_embeds.to(dtype)


# ---------------------------------------------------------------------------
@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    ckpt_path = cfg.get("ckpt_path", None)
    if not ckpt_path or not os.path.exists(ckpt_path):
        raise ValueError(f"Need a valid ckpt_path. Got: {ckpt_path}")

    sdxl_cfg = cfg.get("sdxl", OmegaConf.create({}))
    model_id = sdxl_cfg.get("model_id", "stabilityai/stable-diffusion-xl-base-1.0")
    num_epochs = int(sdxl_cfg.get("num_epochs", 20))
    lr = float(sdxl_cfg.get("lr", 1e-4))
    caption_field = sdxl_cfg.get("caption_field", "text")  # JSON key holding the stim caption

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    # ── 1. data ──
    logger.info(f"Instantiating datamodule: {cfg.data._target_}")
    datamodule = hydra.utils.instantiate(cfg.data)
    datamodule.setup("fit")
    train_loader = datamodule.train_dataloader()

    # ── 2. brain backbone (frozen) ──
    brainbind = _load_brainbind(ckpt_path, cfg, device)

    # ── 3. SDXL pipeline (text encoders only) ──
    logger.info(f"Loading SDXL pipeline: {model_id}")
    pipe = _load_sdxl_pipeline(model_id, device, dtype=dtype)

    # Determine brain_dim from the loaded model
    brain_dim = int(cfg.get("embed_dim", 2048))

    # ── 4. mapper ──
    mapper = BrainToPromptMapper(brain_dim=brain_dim).to(device).to(torch.float32)
    optim = torch.optim.AdamW(mapper.parameters(), lr=lr, weight_decay=1e-4)

    # ── 5. training loop ──
    global_step = 0
    out_dir = Path(cfg.paths.get("output_dir", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(num_epochs):
        mapper.train()
        ep_loss = 0.0
        n_batches = 0

        for batch in tqdm(train_loader, desc=f"epoch {epoch+1}/{num_epochs}"):
            # Move tensors to device
            tensor_batch = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }

            # 5a. extract frozen brain embedding
            with torch.no_grad():
                bb_out = brainbind.encode(tensor_batch)
                z_b = bb_out["embedding"].float()        # [B, brain_dim]

            # 5b. extract SDXL target prompt embedding from caption text
            #     Caption is per-sample. If caption_field not in batch, fall back to
            #     a generic prompt using video_id.
            if caption_field in batch:
                captions = batch[caption_field]
                if isinstance(captions, torch.Tensor):
                    captions = [str(c) for c in captions.tolist()]
            else:
                # Stand-in: encode the video_id as the caption (degrades quality
                # but lets the pipeline run end-to-end for testing).
                captions = [str(v) for v in batch.get("video_id", [""] * z_b.shape[0])]

            with torch.no_grad():
                prompt_t, pooled_t = _encode_text_targets(pipe, captions, device, torch.float32)

            # 5c. predict and loss (cosine + mse)
            pred_prompt, pred_pooled = mapper(z_b)
            loss_prompt = F.mse_loss(pred_prompt, prompt_t)
            loss_pooled = F.mse_loss(pred_pooled, pooled_t)
            loss_cos = 1.0 - F.cosine_similarity(
                pred_pooled, pooled_t, dim=-1
            ).mean()
            loss = loss_prompt + loss_pooled + 0.5 * loss_cos

            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.0)
            optim.step()

            ep_loss += loss.item()
            n_batches += 1
            global_step += 1

        logger.info(
            f"Epoch {epoch+1}: avg_loss={ep_loss/max(1,n_batches):.4f}"
        )

        # Save every epoch
        save_path = out_dir / "brain_to_prompt.pt"
        torch.save(
            {
                "mapper": mapper.state_dict(),
                "brain_dim": brain_dim,
                "epoch": epoch,
                "ckpt_brain": str(ckpt_path),
                "sdxl_model_id": model_id,
            },
            save_path,
        )

    logger.info(f"Done. Mapper saved to {save_path}")


if __name__ == "__main__":
    main()
