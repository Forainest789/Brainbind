#!/usr/bin/env python
"""
Visualize BrainBind embedding geometry with t-SNE/UMAP.

The script loads one or more trained checkpoints, collects brain/video
embeddings on the test split, and creates two diagnostic figures:

  1. embeddings_by_subject.png
     UMAP/t-SNE panels colored by subject_id.  This checks whether embeddings
     are dominated by subject identity.

  2. embeddings_by_retrieval_correctness.png
     UMAP/t-SNE panels colored by label-aware brain-to-video retrieval outcome
     (Top-1, Top-5 only, Top-10 only, Miss).  This is useful for diagnosing
     whether a high R@1 model is supported by broad ranking quality or by a
     small number of local clusters.

Example:
    python tools/visualize_embedding_geometry.py \
      --run fmri_omni:v1_infonce_cinebrain_fmri_omni:outputs/v1/v1_infonce_cinebrain_fmri_omni_seed42/checkpoints/best_val_recall.pt \
      --run jdual_omni:v1_infonce_cinebrain_jdual_omni:outputs/v1/v1_infonce_cinebrain_jdual_omni_seed42/checkpoints/best_val_recall.pt \
      --output-dir outputs/figures/embedding_geometry \
      --data-root /path/to/CineBrain/processd_data \
      --cache-dir outputs/cache/embedding_geometry

If UMAP is unavailable, the script still produces t-SNE panels.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

try:
    import hydra
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import torch.nn.functional as F
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
except ImportError as exc:  # pragma: no cover - user-facing dependency guard
    raise SystemExit(
        "Missing visualization dependency. Install in the active environment:\n"
        "  pip install scikit-learn matplotlib umap-learn\n"
        "Hydra/Torch must also be available from the BrainBind training env.\n"
        f"Original import error: {exc}"
    ) from exc

try:
    import umap  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    umap = None


@dataclass
class RunSpec:
    name: str
    experiment: str
    ckpt_path: str


@dataclass
class NpzSpec:
    name: str
    path: str
    experiment: str = "saved_npz"


@dataclass
class RunEmbeddings:
    name: str
    experiment: str
    split: str
    brain: np.ndarray
    video: np.ndarray
    stim_labels: np.ndarray
    subject_ids: np.ndarray
    video_ids: np.ndarray
    correctness: np.ndarray
    first_positive_rank: np.ndarray
    metrics: Dict[str, float]
    diagnostics: Dict[str, float]


def _parse_run(value: str) -> RunSpec:
    parts = value.split(":", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "--run must have format name:experiment:ckpt_path"
        )
    return RunSpec(name=parts[0], experiment=parts[1], ckpt_path=parts[2])


def _parse_named_path(value: str) -> NpzSpec:
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            "NPZ specs must have format name=/path/to/file.npz"
        )
    name, path = value.split("=", 1)
    name = name.strip()
    path = path.strip()
    if not name or not path:
        raise argparse.ArgumentTypeError(
            "NPZ specs must have non-empty name and path: name=/path/to/file.npz"
        )
    return NpzSpec(name=name, path=path)


def _load_checkpoint(ckpt_path: str, model: torch.nn.Module) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_key = "model" if "model" in ckpt else "model_state_dict"
    if state_key not in ckpt:
        raise KeyError(f"No model state dict in checkpoint. Keys={list(ckpt)}")
    missing, unexpected = model.load_state_dict(ckpt[state_key], strict=False)
    if missing:
        print(f"[warn] {ckpt_path}: missing keys ({len(missing)}), e.g. {missing[:5]}")
    if unexpected:
        print(
            f"[warn] {ckpt_path}: unexpected keys ({len(unexpected)}), "
            f"e.g. {unexpected[:5]}"
        )
    return ckpt


def _compose_cfg(
    spec: RunSpec,
    args: argparse.Namespace,
    output_dir: Path,
) -> object:
    overrides = [
        f"experiment={spec.experiment}",
        f"ckpt_path={spec.ckpt_path}",
        f"paths.root_dir={ROOT_DIR.as_posix()}",
        f"paths.work_dir={ROOT_DIR.as_posix()}",
        f"paths.output_dir={output_dir.as_posix()}",
        f"data.batch_size={args.batch_size}",
        f"data.num_workers={args.num_workers}",
        "data.persistent_workers=false",
        "test=false",
    ]
    if args.seed is not None:
        overrides.append(f"seed={args.seed}")
    if args.embed_dim is not None:
        overrides.append(f"embed_dim={args.embed_dim}")
    if args.data_root is not None:
        overrides.append(f"data.root1={args.data_root}")
    if args.cache_dir is not None:
        overrides.append(f"data.cache_dir={args.cache_dir}")
    if args.extra_override:
        overrides.extend(args.extra_override)

    config_dir = str((ROOT_DIR / "configs").resolve())
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(config_name="config", overrides=overrides)
    return cfg


def _setup_loader(cfg) -> Tuple[object, str]:
    datamodule = hydra.utils.instantiate(cfg.data)
    try:
        datamodule.setup("test")
        return datamodule.test_dataloader(), "test"
    except Exception as exc:
        print(f"[warn] test split unavailable ({exc}); falling back to val split")
        datamodule.setup("fit")
        return datamodule.val_dataloader(), "val"


def _as_str_list(values, n: int, default: str = "unknown") -> List[str]:
    if values is None:
        return [default] * n
    if isinstance(values, torch.Tensor):
        return [str(x.item()) for x in values.detach().cpu().view(-1)]
    if isinstance(values, (list, tuple)):
        return [str(x) for x in values]
    return [str(values)] * n


@torch.no_grad()
def _collect_run(spec: RunSpec, args: argparse.Namespace, device: torch.device) -> RunEmbeddings:
    from src.lit.module import BrainBindModule

    run_out = Path(args.output_dir) / spec.name
    run_out.mkdir(parents=True, exist_ok=True)
    cfg = _compose_cfg(spec, args, run_out)
    print(f"[run] {spec.name}: {spec.experiment}")
    print(OmegaConf.to_yaml(cfg, resolve=False))

    model = BrainBindModule(cfg).to(device)
    _load_checkpoint(spec.ckpt_path, model)
    model.eval()

    loader, split = _setup_loader(cfg)
    brain_chunks: List[torch.Tensor] = []
    video_chunks: List[torch.Tensor] = []
    label_chunks: List[torch.Tensor] = []
    subject_ids: List[str] = []
    video_ids: List[str] = []
    n_seen = 0

    for batch in loader:
        moved = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }
        result = model(moved)
        if result["emb_a"] is None or result["emb_b"] is None:
            continue

        a = result["emb_a"].detach().cpu()
        b = result["emb_b"].detach().cpu()
        n = a.shape[0]
        brain_chunks.append(a)
        video_chunks.append(b)

        if "stim_label" in batch:
            label_chunks.append(batch["stim_label"].detach().cpu().view(-1))
        else:
            label_chunks.append(torch.arange(n_seen, n_seen + n))

        subject_ids.extend(_as_str_list(batch.get("subject_id"), n))
        video_ids.extend(_as_str_list(batch.get("video_id"), n))

        n_seen += n
        if args.max_samples > 0 and n_seen >= args.max_samples:
            break

    if not brain_chunks:
        raise RuntimeError(f"No embeddings collected for {spec.name}")

    brain = F.normalize(torch.cat(brain_chunks, dim=0), dim=-1)
    video = F.normalize(torch.cat(video_chunks, dim=0), dim=-1)
    labels = torch.cat(label_chunks, dim=0).long()

    if args.max_samples > 0 and brain.shape[0] > args.max_samples:
        n = args.max_samples
        brain = brain[:n]
        video = video[:n]
        labels = labels[:n]
        subject_ids = subject_ids[:n]
        video_ids = video_ids[:n]

    correctness, first_rank, metrics = _retrieval_correctness(brain, video, labels)
    diagnostics = _embedding_diagnostics(brain)

    payload = RunEmbeddings(
        name=spec.name,
        experiment=spec.experiment,
        split=split,
        brain=brain.numpy(),
        video=video.numpy(),
        stim_labels=labels.numpy(),
        subject_ids=np.asarray(subject_ids, dtype=object),
        video_ids=np.asarray(video_ids, dtype=object),
        correctness=correctness,
        first_positive_rank=first_rank,
        metrics=metrics,
        diagnostics=diagnostics,
    )

    np.savez_compressed(
        run_out / "embeddings.npz",
        brain=payload.brain,
        video=payload.video,
        stim_labels=payload.stim_labels,
        subject_ids=payload.subject_ids,
        video_ids=payload.video_ids,
        correctness=payload.correctness,
        first_positive_rank=payload.first_positive_rank,
    )
    return payload


def _load_run_from_npz(spec: NpzSpec, args: argparse.Namespace) -> RunEmbeddings:
    path = Path(spec.path)
    if not path.exists():
        raise FileNotFoundError(f"Embedding NPZ not found: {path}")
    data = np.load(path, allow_pickle=True)
    required = {"brain", "video", "stim_labels"}
    missing = sorted(required - set(data.files))
    if missing:
        raise KeyError(f"{path} is missing required arrays: {missing}")

    brain_np = np.asarray(data["brain"], dtype=np.float32)
    video_np = np.asarray(data["video"], dtype=np.float32)
    labels_np = np.asarray(data["stim_labels"]).astype(np.int64)
    if args.max_samples > 0 and brain_np.shape[0] > args.max_samples:
        n = args.max_samples
        brain_np = brain_np[:n]
        video_np = video_np[:n]
        labels_np = labels_np[:n]

    brain_t = F.normalize(torch.from_numpy(brain_np), dim=-1)
    video_t = F.normalize(torch.from_numpy(video_np), dim=-1)
    labels_t = torch.from_numpy(labels_np).long()

    if "correctness" in data.files and "first_positive_rank" in data.files:
        correctness = np.asarray(data["correctness"], dtype=object)
        first_rank = np.asarray(data["first_positive_rank"])
        _, _, metrics = _retrieval_correctness(brain_t, video_t, labels_t)
    else:
        correctness, first_rank, metrics = _retrieval_correctness(
            brain_t, video_t, labels_t
        )

    subject_ids = (
        np.asarray(data["subject_ids"], dtype=object)[: brain_np.shape[0]]
        if "subject_ids" in data.files
        else np.asarray(["unknown"] * brain_np.shape[0], dtype=object)
    )
    video_ids = (
        np.asarray(data["video_ids"], dtype=object)[: brain_np.shape[0]]
        if "video_ids" in data.files
        else np.asarray([str(i) for i in range(brain_np.shape[0])], dtype=object)
    )

    return RunEmbeddings(
        name=spec.name,
        experiment=spec.experiment,
        split="saved_npz",
        brain=brain_t.numpy(),
        video=video_t.numpy(),
        stim_labels=labels_np,
        subject_ids=subject_ids,
        video_ids=video_ids,
        correctness=correctness,
        first_positive_rank=first_rank,
        metrics=metrics,
        diagnostics=_embedding_diagnostics(brain_t),
    )


def _retrieval_correctness(
    brain: torch.Tensor,
    video: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    sim = brain @ video.T
    positives = labels[:, None] == labels[None, :]
    order = torch.argsort(sim, dim=1, descending=True)
    ranked_pos = positives.gather(1, order)
    first_rank = ranked_pos.float().argmax(dim=1) + 1

    hit1 = ranked_pos[:, :1].any(dim=1)
    hit5 = ranked_pos[:, :5].any(dim=1)
    hit10 = ranked_pos[:, :10].any(dim=1)
    hit20 = ranked_pos[:, :20].any(dim=1)

    correctness = np.full(brain.shape[0], "miss", dtype=object)
    correctness[hit20.cpu().numpy()] = "top20"
    correctness[hit10.cpu().numpy()] = "top10"
    correctness[hit5.cpu().numpy()] = "top5"
    correctness[hit1.cpu().numpy()] = "top1"

    metrics = {
        "s2v_recall@1": float(hit1.float().mean().item()),
        "s2v_recall@5": float(hit5.float().mean().item()),
        "s2v_recall@10": float(hit10.float().mean().item()),
        "s2v_recall@20": float(hit20.float().mean().item()),
        "median_first_positive_rank": float(first_rank.float().median().item()),
        "mean_first_positive_rank": float(first_rank.float().mean().item()),
    }
    return correctness, first_rank.cpu().numpy(), metrics


def _embedding_diagnostics(x: torch.Tensor, max_pairwise: int = 2500) -> Dict[str, float]:
    x = F.normalize(x, dim=-1)
    n = x.shape[0]
    if n > max_pairwise:
        g = torch.Generator().manual_seed(0)
        idx = torch.randperm(n, generator=g)[:max_pairwise]
        xs = x[idx]
    else:
        xs = x
    sim = xs @ xs.T
    mask = ~torch.eye(sim.shape[0], dtype=torch.bool)
    offdiag = sim[mask]

    # Effective rank of covariance eigenvalues.
    xc = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(xc)
    p = (s.square() / s.square().sum().clamp_min(1e-12)).clamp_min(1e-12)
    eff_rank = torch.exp(-(p * p.log()).sum())

    return {
        "n": float(n),
        "dim": float(x.shape[1]),
        "offdiag_cosine_mean": float(offdiag.mean().item()),
        "offdiag_cosine_std": float(offdiag.std().item()),
        "effective_rank": float(eff_rank.item()),
    }


def _fit_reductions(
    x: np.ndarray,
    args: argparse.Namespace,
) -> Dict[str, np.ndarray]:
    x = x.astype(np.float32, copy=False)
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
    n_components = min(args.pca_dim, x.shape[1], x.shape[0] - 1)
    if n_components >= 2:
        print(
            f"[reduce] PCA start: n={x.shape[0]} dim={x.shape[1]} -> {n_components}",
            flush=True,
        )
        x_red = PCA(n_components=n_components, random_state=args.random_state).fit_transform(x)
        print(f"[reduce] PCA done: shape={x_red.shape}", flush=True)
    else:
        x_red = x

    perplexity = min(args.perplexity, max(5, (x_red.shape[0] - 1) // 3))
    tsne_kwargs = dict(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        metric="cosine",
        random_state=args.random_state,
        verbose=1,
    )
    reductions = {}
    if args.methods in ("both", "tsne"):
        print(
            f"[reduce] t-SNE start: n={x_red.shape[0]} dim={x_red.shape[1]} "
            f"perplexity={perplexity} iter={args.tsne_iter}",
            flush=True,
        )
        try:
            z_tsne = TSNE(max_iter=args.tsne_iter, **tsne_kwargs).fit_transform(x_red)
        except TypeError:
            z_tsne = TSNE(n_iter=args.tsne_iter, **tsne_kwargs).fit_transform(x_red)
        reductions["t-SNE"] = z_tsne
        print("[reduce] t-SNE done", flush=True)

    if args.methods in ("both", "umap") and umap is not None:
        print(
            f"[reduce] UMAP start: n={x_red.shape[0]} dim={x_red.shape[1]} "
            f"neighbors={args.umap_neighbors} min_dist={args.umap_min_dist}",
            flush=True,
        )
        z_umap = umap.UMAP(
            n_neighbors=args.umap_neighbors,
            min_dist=args.umap_min_dist,
            metric="cosine",
            random_state=args.random_state,
            verbose=True,
        ).fit_transform(x_red)
        reductions = {"UMAP": z_umap, **reductions}
        print("[reduce] UMAP done", flush=True)
    if not reductions:
        raise RuntimeError(
            "No reductions were computed. Install umap-learn or use --methods tsne."
        )
    return reductions


def _load_coords_npz(path: str) -> Dict[str, np.ndarray]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Coordinate NPZ not found: {p}")
    data = np.load(p, allow_pickle=True)
    coords: Dict[str, np.ndarray] = {}
    for key in data.files:
        z = np.asarray(data[key])
        if z.ndim != 2 or z.shape[1] != 2:
            continue
        label = key.replace("_", "-")
        if label.lower() == "t-sne":
            label = "t-SNE"
        elif label.lower() == "umap":
            label = "UMAP"
        coords[label] = z
    if not coords:
        raise KeyError(f"No 2D coordinate arrays found in {p}")
    return coords


def _plot_panel_grid(
    runs: Sequence[RunEmbeddings],
    coords: Dict[str, Dict[str, np.ndarray]],
    color_mode: str,
    out_file: Path,
) -> None:
    methods = list(next(iter(coords.values())).keys())
    fig, axes = plt.subplots(
        len(runs),
        len(methods),
        figsize=(4.2 * len(methods), 3.6 * len(runs)),
        squeeze=False,
        dpi=300,
    )

    if color_mode == "subject":
        all_labels = sorted({str(s) for r in runs for s in r.subject_ids})
        cmap = plt.get_cmap("tab20")
        color_map = {lab: cmap(i % 20) for i, lab in enumerate(all_labels)}
    else:
        all_labels = ["top1", "top5", "top10", "top20", "miss"]
        color_map = {
            "top1": "#1a9850",
            "top5": "#2c7bb6",
            "top10": "#7b3294",
            "top20": "#fdae61",
            "miss": "#bdbdbd",
        }

    for i, run in enumerate(runs):
        labels = run.subject_ids if color_mode == "subject" else run.correctness
        for j, method in enumerate(methods):
            ax = axes[i][j]
            z = coords[run.name][method]
            for lab in all_labels:
                mask = np.asarray(labels, dtype=object) == lab
                if not mask.any():
                    continue
                ax.scatter(
                    z[mask, 0],
                    z[mask, 1],
                    s=4,
                    alpha=0.82 if lab != "miss" else 0.35,
                    linewidths=0,
                    color=color_map[lab],
                    label=str(lab),
                )
            ax.set_title(f"{run.name} | {method}", fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.6)

            if color_mode == "correctness":
                subtitle = (
                    f"R@1={run.metrics['s2v_recall@1']*100:.2f}%  "
                    f"R@5={run.metrics['s2v_recall@5']*100:.2f}%  "
                    f"rank~{run.metrics['median_first_positive_rank']:.0f}"
                )
                ax.text(
                    0.02,
                    0.02,
                    subtitle,
                    transform=ax.transAxes,
                    fontsize=7,
                    va="bottom",
                    ha="left",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.75),
                )

    handles, labels = axes[0][-1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center right",
        frameon=False,
        markerscale=3,
        fontsize=8,
    )
    fig.suptitle(
        "Brain embedding geometry colored by "
        + ("subject" if color_mode == "subject" else "label-aware retrieval outcome"),
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 0.88, 0.96))
    fig.savefig(out_file, dpi=600)
    plt.close(fig)


def _write_report(runs: Sequence[RunEmbeddings], out_file: Path) -> None:
    payload = {}
    for run in runs:
        payload[run.name] = {
            "experiment": run.experiment,
            "split": run.split,
            "num_samples": int(run.brain.shape[0]),
            "num_subjects": int(len(set(map(str, run.subject_ids)))),
            "num_stim_labels": int(len(set(map(int, run.stim_labels)))),
            "metrics": run.metrics,
            "diagnostics": run.diagnostics,
        }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        type=_parse_run,
        default=[],
        help="Run spec: name:experiment:ckpt_path. Can be passed multiple times.",
    )
    parser.add_argument(
        "--embedding-npz",
        action="append",
        type=_parse_named_path,
        default=[],
        help=(
            "Load saved embeddings instead of a checkpoint. Format: "
            "name=/path/to/embeddings.npz. Can be passed multiple times."
        ),
    )
    parser.add_argument(
        "--coords-npz",
        action="append",
        type=_parse_named_path,
        default=[],
        help=(
            "Reuse saved 2D coordinates and skip dimensionality reduction for "
            "that run. Format: name=/path/to/name_coords.npz."
        ),
    )
    parser.add_argument("--output-dir", default="outputs/figures/embedding_geometry")
    parser.add_argument("--data-root", default=None, help="Override data.root1.")
    parser.add_argument("--cache-dir", default=None, help="Override data.cache_dir.")
    parser.add_argument("--embed-dim", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--pca-dim", type=int, default=50)
    parser.add_argument(
        "--methods",
        choices=("both", "umap", "tsne"),
        default="both",
        help="Dimensionality reductions to compute when coords are not reused.",
    )
    parser.add_argument("--perplexity", type=float, default=50.0)
    parser.add_argument("--tsne-iter", type=int, default=2000)
    parser.add_argument("--umap-neighbors", type=int, default=30)
    parser.add_argument("--umap-min-dist", type=float, default=0.1)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--extra-override",
        action="append",
        default=[],
        help="Additional Hydra override. Can be repeated.",
    )
    args = parser.parse_args(argv)
    if not args.run and not args.embedding_npz:
        parser.error("Pass at least one --run or --embedding-npz.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = [_collect_run(spec, args, device) for spec in args.run]
    runs.extend(_load_run_from_npz(spec, args) for spec in args.embedding_npz)

    coords: Dict[str, Dict[str, np.ndarray]] = {}
    coords_from_npz = {spec.name: spec.path for spec in args.coords_npz}
    for run in runs:
        if run.name in coords_from_npz:
            print(f"[coords] {run.name}: {coords_from_npz[run.name]}")
            coords[run.name] = _load_coords_npz(coords_from_npz[run.name])
        else:
            print(f"[reduce] {run.name}")
            coords[run.name] = _fit_reductions(run.brain, args)
            np.savez_compressed(
                out_dir / f"{run.name}_coords.npz",
                **{k.replace("-", "_"): v for k, v in coords[run.name].items()},
            )

    _plot_panel_grid(runs, coords, "subject", out_dir / "embeddings_by_subject.png")
    _plot_panel_grid(
        runs,
        coords,
        "correctness",
        out_dir / "embeddings_by_retrieval_correctness.png",
    )
    _write_report(runs, out_dir / "embedding_geometry_report.json")

    print(f"Wrote figures and report to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
