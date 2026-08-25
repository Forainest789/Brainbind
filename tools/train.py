#!/usr/bin/env python
"""
Training script for BrainBind using HuggingFace Accelerate + Hydra.

Usage:
    python tools/train.py                                    # Default config
    python tools/train.py experiment=contrastive_s4ae        # Experiment config
    accelerate launch tools/train.py experiment=...          # Multi-GPU
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Optional
from functools import partial

# Project root
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

import hydra
import torch
import torch.distributed as dist
import torch.nn.functional as F
import wandb
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed

from src.lit.module import BrainBindModule
from src.lit.metrics import RetrievalMetrics

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def extras(cfg: DictConfig) -> None:
    """Print config, suppress warnings, etc."""
    if cfg.get("print_config"):
        logger.info("Resolved config:\n%s", OmegaConf.to_yaml(cfg, resolve=True))
    if cfg.get("ignore_warnings"):
        import warnings

        warnings.filterwarnings("ignore")


def _map_precision(cfg: DictConfig) -> str:
    """Convert Lightning-style precision string to Accelerate mixed_precision."""
    p = str(cfg.trainer.get("precision", "32-true"))
    if p in ("16-mixed", "16"):
        return "fp16"
    if p in ("bf16-mixed", "bf16"):
        return "bf16"
    return "no"


def _as_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _resolve_batch_limit(value, loader_len: int):
    if value in (None, False, "null", "None", ""):
        return None
    if value is True:
        return 1
    # Lightning convention: a float is a fraction (1.0 == 100% == all batches),
    # an int is an absolute batch count. YAML "1.0" parses to float, "1" to int.
    # Without this type split, the config default limit_*_batches: 1.0 was read
    # as int(1.0) == 1, silently limiting every run to a single batch.
    if isinstance(value, float):
        if value <= 0 or value >= 1.0:
            return None
        return max(1, int(loader_len * value + 0.999))
    numeric = int(value)
    return None if numeric <= 0 else numeric


def _is_better(value: float, best: float, mode: str, min_delta: float = 0.0) -> bool:
    if mode == "max":
        return value > best + min_delta
    return value < best - min_delta


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> Optional[float]:
    extras(cfg)

    # ── seed ──
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    # ── accelerator (find_unused_parameters=True like original train_brainbind) ──
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        mixed_precision=_map_precision(cfg),
        gradient_accumulation_steps=int(cfg.trainer.get("accumulate_grad_batches", 1)),
        kwargs_handlers=[ddp_kwargs],
    )

    # Performance
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("medium")

    if accelerator.is_main_process:
        logger.info("=" * 60)
        logger.info("  BRAINBIND TRAINING  (Accelerate)")
        logger.info("=" * 60)

    # ── datamodule ──
    logger.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule = hydra.utils.instantiate(cfg.data)
    datamodule.setup("fit")
    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()

    fast_dev_run = bool(cfg.trainer.get("fast_dev_run", False))
    limit_train_batches = _resolve_batch_limit(cfg.trainer.get("limit_train_batches", None), len(train_loader))
    limit_val_batches = _resolve_batch_limit(cfg.trainer.get("limit_val_batches", None), len(val_loader))
    limit_test_batches = _resolve_batch_limit(cfg.trainer.get("limit_test_batches", None), len(val_loader))
    if fast_dev_run:
        limit_train_batches = limit_train_batches or 2
        limit_val_batches = limit_val_batches or 2
        limit_test_batches = limit_test_batches or 2

    if accelerator.is_main_process:
        logger.info(f"  Train batches : {len(train_loader)}")
        logger.info(f"  Val   batches : {len(val_loader)}")
        logger.info(
            "  Smoke limits  : fast_dev_run=%s train=%s val=%s test=%s",
            fast_dev_run,
            limit_train_batches,
            limit_val_batches,
            limit_test_batches,
        )

    # ── model ──
    logger.info("Instantiating BrainBindModule")
    model = BrainBindModule(cfg)

    # ── env info ──
    if accelerator.is_main_process:
        from src.utils.env import log_env_info

        log_env_info()

    # ── optimizer  (_partial_: true → functools.partial) ──
    optim_fn = hydra.utils.instantiate(cfg.optim)
    if isinstance(optim_fn, partial):
        optimizer = optim_fn(params=model.parameters())
    elif isinstance(optim_fn, torch.optim.Optimizer):
        optimizer = optim_fn
    else:
        optimizer = optim_fn(model.parameters())

    # ── scheduler (CosineAnnealingLR matching BRIANBIND, or Hydra fallback) ──
    max_epochs = int(cfg.trainer.get("max_epochs", 200))
    if fast_dev_run:
        max_epochs = 1
    sched_cfg = cfg.get("scheduler", {})
    sched_type = str(sched_cfg.get("type", ""))

    if sched_type.startswith("cosine_annealing"):
        # Dynamic CosineAnnealingLR — T_max computed from actual data
        effective_train_batches = limit_train_batches or len(train_loader)
        total_iters = max_epochs * effective_train_batches
        lr_base = optimizer.param_groups[0]["lr"]
        lr_min_factor = float(sched_cfg.get("lr_min_factor", 0.01))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_iters, eta_min=lr_base * lr_min_factor)
        if accelerator.is_main_process:
            logger.info(f"Scheduler: CosineAnnealingLR  T_max={total_iters}  " f"eta_min={lr_base * lr_min_factor:.2e}")
    else:
        # Hydra instantiation fallback (e.g. cosine_with_warmup)
        sched_fn = hydra.utils.instantiate(cfg.scheduler)
        if isinstance(sched_fn, partial):
            scheduler = sched_fn(optimizer=optimizer)
        else:
            scheduler = sched_fn

    # ── prepare with accelerate ──
    model, optimizer, scheduler, train_loader, val_loader = accelerator.prepare(
        model,
        optimizer,
        scheduler,
        train_loader,
        val_loader,
    )

    # ── wandb ──
    use_wandb = False
    if accelerator.is_main_process and cfg.get("logger"):
        wcfg = cfg.logger.get("wandb", {})
        if wcfg:
            from datetime import datetime

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            exp_name = cfg.get("task_name", "default")
            run_name = f"{exp_name}_{timestamp}"
            wandb.init(
                project=str(wcfg.get("project", "brainbind")),
                name=run_name,
                group=str(wcfg.get("group", "")) or None,
                tags=list(wcfg.get("tags", [])) or None,
                notes=str(wcfg.get("notes", "")) or None,
                config=OmegaConf.to_container(cfg, resolve=True),
            )
            use_wandb = True
            wandb.define_metric("epoch")
            wandb.define_metric("train/*", step_metric="global_step")
            wandb.define_metric("val/*", step_metric="global_step")
            wandb.define_metric("val/retrieval/*", step_metric="global_step")
            wandb.define_metric("test/*", step_metric="global_step")
            logger.info(f"W&B run: {run_name}  (project={wcfg.get('project', 'brainbind')})")

    # ── training hyper-params ──
    # max_epochs already set above (for scheduler)
    grad_clip = float(cfg.trainer.get("gradient_clip_val", 1.0))
    val_every = int(cfg.trainer.get("check_val_every_n_epoch", 1))
    log_every = int(cfg.trainer.get("log_every_n_steps", 1))

    # early stopping / model selection
    patience = 20
    monitor = "val/mean_recall@1"
    monitor_mode = "max"
    min_delta = 0.0
    if cfg.get("callbacks") and cfg.callbacks.get("early_stopping"):
        es_cfg = cfg.callbacks.early_stopping
        patience = int(es_cfg.get("patience", 20))
        monitor = str(es_cfg.get("monitor", monitor))
        monitor_mode = str(es_cfg.get("mode", monitor_mode))
        min_delta = float(es_cfg.get("min_delta", min_delta))
    if accelerator.is_main_process:
        logger.info(
            f"Model selection / early stopping: monitor={monitor} "
            f"mode={monitor_mode} patience={patience} min_delta={min_delta}"
        )

    # output dirs
    output_dir = Path(cfg.paths.get("output_dir", "outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    best_loss = float("inf")
    best_recall = -float("inf")
    best_monitor = -float("inf") if monitor_mode == "max" else float("inf")
    early_stop_counter = 0
    global_step = 0
    retrieval_metrics = RetrievalMetrics()
    # ==================================================================
    #  Training loop
    # ==================================================================
    for epoch in range(max_epochs):
        model.train()
        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{max_epochs}",
            disable=not accelerator.is_main_process,
        )

        for batch_idx, batch in enumerate(pbar):
            if limit_train_batches is not None and batch_idx >= limit_train_batches:
                break
            with accelerator.accumulate(model):
                result = model(batch)  # DDP forward
                loss = result["loss"]
                logs = result["logs"]

                accelerator.backward(loss)

                if grad_clip > 0 and accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), grad_clip)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            global_step += 1
            current_lr = optimizer.param_groups[0]["lr"]

            # ── per-step progress bar ──
            pbar.set_postfix(
                loss=f"{logs.get('total', 0):.4f}",
                vc=f"{logs.get('vc', 0):.4f}",
                acc=f"{logs.get('vc_acc', 0) * 100:.1f}%",
                rec=f"{logs.get('rec', 0):.4f}",
                stim=f"{logs.get('n_stim', 0)}",
                avgp=f"{logs.get('avg_pos', 0):.1f}",
                lr=f"{current_lr:.2e}",
            )

            # ── per-step logging ──
            if accelerator.is_main_process:
                step_log = {f"train/{k}": v for k, v in logs.items()}
                step_log["lr"] = current_lr

                # Console print every log_every steps
                if global_step % log_every == 0:
                    logger.info(
                        f"[Epoch {epoch+1} Step {batch_idx+1}/{len(train_loader)}] "
                        f"loss={logs.get('total',0):.4f}  "
                        f"vc={logs.get('vc',0):.4f}  "
                        f"acc={logs.get('vc_acc',0)*100:.1f}%  "
                        f"rec={logs.get('rec',0):.4f}  "
                        f"stim={logs.get('n_stim',0)}  "
                        f"avgpos={logs.get('avg_pos',0):.1f}  "
                        f"lr={current_lr:.2e}"
                    )

                # wandb every step
                if use_wandb:
                    step_log["global_step"] = global_step
                    step_log["epoch"] = epoch + (batch_idx + 1) / max(len(train_loader), 1)
                    wandb.log(step_log, step=global_step)

        # ==============================================================
        #  Validation  (gather across GPUs, bidirectional recall)
        # ==============================================================
        if (epoch + 1) % val_every == 0:
            model.eval()
            unwrapped = accelerator.unwrap_model(model)
            val_loss_sum = 0.0
            val_vc_sum = 0.0
            val_rec_sum = 0.0
            val_acc_sum = 0.0
            val_count = 0
            all_a, all_b, all_labels = [], [], []

            with torch.no_grad():
                for vbatch_idx, vbatch in enumerate(val_loader):
                    if limit_val_batches is not None and vbatch_idx >= limit_val_batches:
                        break
                    vresult = unwrapped(vbatch)
                    vlogs = vresult["logs"]
                    val_loss_sum += vlogs.get("total", 0)
                    val_vc_sum += vlogs.get("vc", 0)
                    val_rec_sum += vlogs.get("rec", 0)
                    val_acc_sum += vlogs.get("vc_acc", 0)
                    val_count += 1
                    if vresult["emb_a"] is not None:
                        all_a.append(vresult["emb_a"])
                        all_b.append(vresult["emb_b"])
                        if "stim_label" in vbatch:
                            all_labels.append(vbatch["stim_label"].detach())

            avg_vl = val_loss_sum / max(val_count, 1)
            avg_vc = val_vc_sum / max(val_count, 1)
            avg_rec = val_rec_sum / max(val_count, 1)
            avg_acc = val_acc_sum / max(val_count, 1)

            val_log = {
                "val/loss": avg_vl,
                "val/vc": avg_vc,
                "val/acc": avg_acc,
                "val/rec": avg_rec,
            }

            # Gather embeddings from all GPUs and compute bidirectional recall
            if all_a:
                local_a = torch.cat(all_a, dim=0)
                local_b = torch.cat(all_b, dim=0)
                local_labels = torch.cat(all_labels, dim=0) if all_labels else None
                # Gather across all processes (BRIANBIND: accelerator.gather)
                cat_a = accelerator.gather(local_a).cpu()
                cat_b = accelerator.gather(local_b).cpu()
                cat_labels = accelerator.gather(local_labels).cpu() if local_labels is not None else None
                cat_a = F.normalize(cat_a, dim=-1)
                cat_b = F.normalize(cat_b, dim=-1)
                if cat_a.size(0) > 2000:
                    idx = torch.randperm(cat_a.size(0))[:2000]
                    cat_a, cat_b = cat_a[idx], cat_b[idx]
                    if cat_labels is not None:
                        cat_labels = cat_labels[idx]
                # Bidirectional recall. When stim_label is available, use
                # label-aware positives so cross-subject samples of the same
                # video segment are not counted as false negatives.
                label_kwargs = {}
                if cat_labels is not None:
                    label_kwargs = {
                        "query_labels": cat_labels,
                        "target_labels": cat_labels,
                    }
                s2v = retrieval_metrics.recall_at_k(cat_a, cat_b, [1, 5, 10], **label_kwargs)
                v2s = retrieval_metrics.recall_at_k(cat_b, cat_a, [1, 5, 10], **label_kwargs)
                for k, v in s2v.items():
                    val_log[f"val_recalls/s2v_{k}"] = v
                    val_log[f"val/retrieval/s2v_{k}"] = v
                for k, v in v2s.items():
                    val_log[f"val_recalls/v2s_{k}"] = v
                    val_log[f"val/retrieval/v2s_{k}"] = v
                val_log["val/mean_recall@1"] = (s2v.get("recall@1", 0.0) + v2s.get("recall@1", 0.0)) / 2.0
                val_log["val/mean_recall@5"] = (s2v.get("recall@5", 0.0) + v2s.get("recall@5", 0.0)) / 2.0
                val_log["val/mean_recall@10"] = (s2v.get("recall@10", 0.0) + v2s.get("recall@10", 0.0)) / 2.0
                val_log["val/retrieval/num_pairs"] = int(cat_a.size(0))
                val_log["val/retrieval/label_aware"] = float(cat_labels is not None)

            if accelerator.is_main_process:
                logger.info(
                    f"\nEpoch {epoch+1}  val/loss={avg_vl:.4f}  " f"vc={avg_vc:.4f}  acc={avg_acc*100:.1f}%  rec={avg_rec:.4f}"
                )
                for k, v in sorted(val_log.items()):
                    if "recalls" in k:
                        logger.info(f"  {k}: {v:.4f}")

                if use_wandb:
                    val_log["global_step"] = global_step
                    val_log["epoch"] = epoch + 1
                    wandb.log(val_log, step=global_step)

                # ── checkpoint ──
                checkpoint_payload = {
                    "model": unwrapped.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch,
                    "best_loss": best_loss,
                    "best_recall": best_recall,
                    "monitor": monitor,
                    "monitor_mode": monitor_mode,
                    "monitor_value": _as_float(val_log.get(monitor), avg_vl),
                    "global_step": global_step,
                    "cfg": OmegaConf.to_container(cfg, resolve=True),
                    "val_metrics": dict(val_log),
                }

                torch.save(checkpoint_payload, ckpt_dir / "last_model.pt")

                if avg_vl < best_loss:
                    best_loss = avg_vl
                    checkpoint_payload["best_loss"] = best_loss
                    torch.save(checkpoint_payload, ckpt_dir / "best_val_loss.pt")
                    logger.info(f"  Saved best-by-loss model (val/loss={best_loss:.4f})")
                    if use_wandb:
                        wandb.run.summary["best/val_loss"] = best_loss
                        wandb.run.summary["best/val_loss_epoch"] = epoch + 1

                mean_r1 = _as_float(val_log.get("val/mean_recall@1"), 0.0)
                if mean_r1 > best_recall:
                    best_recall = mean_r1
                    checkpoint_payload["best_recall"] = best_recall
                    torch.save(checkpoint_payload, ckpt_dir / "best_val_recall.pt")
                    logger.info(f"  Saved best-by-recall model (val/mean_recall@1={best_recall:.4f})")
                    if use_wandb:
                        wandb.run.summary["best/mean_recall@1"] = best_recall
                        wandb.run.summary["best/mean_recall@1_epoch"] = epoch + 1
                        for key, value in val_log.items():
                            if key.startswith("val/retrieval/") or key.startswith("val/mean_recall"):
                                wandb.run.summary[f"best_recall_checkpoint/{key}"] = value

                monitor_value = _as_float(val_log.get(monitor), avg_vl)
                if _is_better(monitor_value, best_monitor, monitor_mode, min_delta):
                    best_monitor = monitor_value
                    checkpoint_payload["monitor_value"] = monitor_value
                    checkpoint_payload["best_monitor"] = best_monitor
                    torch.save(checkpoint_payload, ckpt_dir / "best_model.pt")
                    early_stop_counter = 0
                    logger.info(f"  Saved monitored best model ({monitor}={best_monitor:.4f})")
                    if use_wandb:
                        wandb.run.summary["best/monitor"] = best_monitor
                        wandb.run.summary["best/monitor_name"] = monitor
                        wandb.run.summary["best/monitor_epoch"] = epoch + 1
                else:
                    early_stop_counter += 1
                    logger.info(
                        f"  Early-stop counter: {early_stop_counter}/{patience} "
                        f"({monitor}={monitor_value:.4f}, best={best_monitor:.4f})"
                    )

            # ── early stopping (broadcast from rank 0 to all ranks) ──
            stop_flag = torch.tensor(
                [1 if early_stop_counter >= patience else 0],
                device=accelerator.device,
            )
            if dist.is_initialized():
                dist.broadcast(stop_flag, src=0)

            accelerator.wait_for_everyone()

            if stop_flag.item():
                if accelerator.is_main_process:
                    logger.info("  Early stopping triggered!")
                break

    # ==================================================================
    #  Final evaluation  (rank 0 only, other ranks wait)
    # ==================================================================
    if cfg.get("test", True):
        accelerator.wait_for_everyone()

        if accelerator.is_main_process:
            logger.info("\n" + "=" * 60)
            logger.info("  FINAL EVALUATION")
            logger.info("=" * 60)

            unwrapped = accelerator.unwrap_model(model)
            best_path = ckpt_dir / "best_model.pt"
            if best_path.exists():
                ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
                unwrapped.load_state_dict(ckpt["model"])
                logger.info(f"Loaded best model from {best_path}")

            unwrapped.eval()
            device = accelerator.device
            unwrapped = unwrapped.to(device)

            # test dataloader (falls back to val)
            try:
                datamodule.setup("test")
                test_dl = datamodule.test_dataloader()
            except Exception:
                test_dl = datamodule.val_dataloader()

            all_a, all_b, all_labels = [], [], []
            with torch.no_grad():
                for batch_idx, batch in enumerate(test_dl):
                    if limit_test_batches is not None and batch_idx >= limit_test_batches:
                        break
                    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                    r = unwrapped(batch)
                    if r["emb_a"] is not None:
                        all_a.append(r["emb_a"].cpu())
                        all_b.append(r["emb_b"].cpu())
                        if "stim_label" in batch:
                            all_labels.append(batch["stim_label"].detach().cpu())

            recalls = {}
            if all_a:
                cat_a = F.normalize(torch.cat(all_a), dim=-1)
                cat_b = F.normalize(torch.cat(all_b), dim=-1)
                labels = torch.cat(all_labels, dim=0) if all_labels else None
                label_kwargs = {}
                if labels is not None:
                    label_kwargs = {"query_labels": labels, "target_labels": labels}

                # Bidirectional recall (S2V + V2S)
                s2v = retrieval_metrics.recall_at_k(cat_a, cat_b, [1, 5, 10, 20], **label_kwargs)
                v2s = retrieval_metrics.recall_at_k(cat_b, cat_a, [1, 5, 10, 20], **label_kwargs)
                recalls = {f"s2v_{k}": v for k, v in s2v.items()}
                recalls.update({f"v2s_{k}": v for k, v in v2s.items()})
                recalls["mean_recall@1"] = (s2v.get("recall@1", 0.0) + v2s.get("recall@1", 0.0)) / 2.0
                recalls["mean_recall@5"] = (s2v.get("recall@5", 0.0) + v2s.get("recall@5", 0.0)) / 2.0
                recalls["mean_recall@10"] = (s2v.get("recall@10", 0.0) + v2s.get("recall@10", 0.0)) / 2.0
                recalls["mean_recall@20"] = (s2v.get("recall@20", 0.0) + v2s.get("recall@20", 0.0)) / 2.0
                recalls["label_aware"] = bool(labels is not None)

                logger.info("=" * 60)
                logger.info("Test results (Signal→Video / Video→Signal):")
                for k, v in sorted(recalls.items()):
                    logger.info(f"  {k}: {v}" if isinstance(v, bool) else f"  {k}: {v:.4f}")
                    if use_wandb:
                        wandb.log({f"test/{k}": v})
                logger.info("=" * 60)

            # Save results
            with open(output_dir / "test_results.json", "w") as f:
                json.dump(recalls, f, indent=2)

        # All ranks must wait for rank 0 to finish test evaluation
        accelerator.wait_for_everyone()

    # ── cleanup ──
    if accelerator.is_main_process and use_wandb:
        wandb.finish()

    # All ranks must synchronise before exit to avoid NCCL watchdog timeouts
    accelerator.wait_for_everyone()
    logger.info("All done!")

    if dist.is_initialized():
        dist.destroy_process_group()

    return best_loss if best_loss < float("inf") else None


if __name__ == "__main__":
    main()
