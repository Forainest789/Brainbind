#!/usr/bin/env python
"""
Create a publication-style embedding geometry diagnostic panel.

The script consumes cached 2D coordinates from ``visualize_embedding_geometry.py``
and high-dimensional density CSVs from ``analyze_embedding_density.py``.  It does
not recompute UMAP/t-SNE, so it is intended for rapid figure iteration after the
expensive embedding collection/reduction step has finished.

Example:
    python tools/plot_embedding_diagnostic_panel.py \
      --run "fmri_omni|fMRI--Omni|embedding_geometry_from_npz/fmri_omni_coords.npz|embedding_geometry_tsne_fast/fmri_omni_coords.npz|embedding_density_seed42/fmri_omni_density_points.csv" \
      --run "jdual_omni|J-Dual--Omni|embedding_geometry_from_npz/jdual_omni_coords.npz|embedding_geometry_tsne_fast/jdual_omni_coords.npz|embedding_density_seed42/jdual_omni_density_points.csv" \
      --output-dir figures/embedding_diagnostics
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np


CORRECTNESS_COLORS = {
    "Top-1": "#1B9E77",
    "Top-5": "#377EB8",
    "Top-10": "#984EA3",
    "Top-20": "#F28E2B",
    "Miss": "#BDBDBD",
}

MODEL_COLORS = ["#2E86AB", "#C73E1D", "#009988", "#A23B72", "#F18F01"]


@dataclass
class RunInput:
    name: str
    label: str
    umap_npz: Path
    tsne_npz: Path
    density_csv: Path


@dataclass
class RunData:
    spec: RunInput
    umap: np.ndarray
    tsne: np.ndarray
    ranks: np.ndarray
    knn20: np.ndarray
    subjects: np.ndarray
    stim_labels: np.ndarray


def _parse_run(value: str) -> RunInput:
    parts = value.split("|")
    if len(parts) != 5:
        raise argparse.ArgumentTypeError(
            "--run must have format "
            "'name|Display label|umap_coords.npz|tsne_coords.npz|density_points.csv'"
        )
    name, label, umap_npz, tsne_npz, density_csv = [p.strip() for p in parts]
    if not all(parts):
        raise argparse.ArgumentTypeError("--run fields must be non-empty")
    return RunInput(
        name=name,
        label=label,
        umap_npz=Path(umap_npz),
        tsne_npz=Path(tsne_npz),
        density_csv=Path(density_csv),
    )


def _load_coords(path: Path, preferred_key: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Coordinate NPZ not found: {path}")
    data = np.load(path)
    if preferred_key in data.files:
        return np.asarray(data[preferred_key], dtype=np.float32)
    if len(data.files) == 1:
        return np.asarray(data[data.files[0]], dtype=np.float32)
    raise KeyError(f"{path} does not contain {preferred_key}; keys={data.files}")


def _load_density_points(path: Path) -> Dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Density CSV not found: {path}")
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    if not rows:
        raise ValueError(f"Density CSV has no rows: {path}")
    rows.sort(key=lambda r: int(r["index"]))
    if "mean_knn_distance_k20" not in rows[0]:
        raise KeyError(f"{path} is missing mean_knn_distance_k20")
    return {
        "rank": np.asarray([int(r["first_positive_rank"]) for r in rows], dtype=np.int64),
        "knn20": np.asarray(
            [float(r["mean_knn_distance_k20"]) for r in rows], dtype=np.float64
        ),
        "subject": np.asarray([r.get("subject_id", "unknown") for r in rows], dtype=object),
        "stim": np.asarray([int(r["stim_label"]) for r in rows], dtype=np.int64),
    }


def _load_run(spec: RunInput) -> RunData:
    density = _load_density_points(spec.density_csv)
    umap = _load_coords(spec.umap_npz, "UMAP")
    tsne = _load_coords(spec.tsne_npz, "t_SNE")
    n = density["rank"].shape[0]
    if umap.shape[0] != n or tsne.shape[0] != n:
        raise ValueError(
            f"Row mismatch for {spec.name}: density={n}, "
            f"UMAP={umap.shape[0]}, t-SNE={tsne.shape[0]}"
        )
    return RunData(
        spec=spec,
        umap=umap,
        tsne=tsne,
        ranks=density["rank"],
        knn20=density["knn20"],
        subjects=density["subject"],
        stim_labels=density["stim"],
    )


def _correctness_labels(ranks: np.ndarray) -> np.ndarray:
    labels = np.full(ranks.shape, "Miss", dtype=object)
    labels[ranks <= 20] = "Top-20"
    labels[ranks <= 10] = "Top-10"
    labels[ranks <= 5] = "Top-5"
    labels[ranks <= 1] = "Top-1"
    return labels


def _gini(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x - min(0.0, float(x.min()))
    denom = float(x.sum())
    if denom < 1e-12:
        return 0.0
    x = np.sort(x)
    n = x.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x) / (n * denom)) - ((n + 1.0) / n))


def _densest_median_rank(knn20: np.ndarray, ranks: np.ndarray, fraction: float = 0.01) -> float:
    n = max(1, int(math.ceil(knn20.shape[0] * fraction)))
    idx = np.argsort(knn20)[:n]
    return float(np.median(ranks[idx]))


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, color="#E6EAF0", linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)


def _scatter_embedding(ax: plt.Axes, coords: np.ndarray, ranks: np.ndarray, title: str) -> None:
    labels = _correctness_labels(ranks)
    for label in ["Miss", "Top-20", "Top-10", "Top-5", "Top-1"]:
        mask = labels == label
        if not np.any(mask):
            continue
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=4.5 if label != "Miss" else 3.0,
            color=CORRECTNESS_COLORS[label],
            alpha=0.85 if label != "Miss" else 0.22,
            linewidths=0,
            rasterized=True,
            label=label,
        )
    ax.set_title(title, fontsize=8.8, fontweight="semibold", pad=3)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#AAB2BD")
        spine.set_linewidth(0.6)


def _rank_ecdf(ax: plt.Axes, runs: Sequence[RunData]) -> None:
    for i, run in enumerate(runs):
        ranks = np.sort(run.ranks.astype(np.float64))
        y = np.arange(1, ranks.size + 1, dtype=np.float64) / ranks.size
        color = MODEL_COLORS[i % len(MODEL_COLORS)]
        ax.step(ranks, y, where="post", color=color, linewidth=1.8, label=run.spec.label)
        median = float(np.median(ranks))
        ax.axvline(median, color=color, linestyle="--", linewidth=1.0, alpha=0.75)
        ax.text(
            median,
            0.08 + 0.08 * (i % 4),
            f"median={median:g}",
            rotation=90,
            va="bottom",
            ha="right",
            color=color,
            fontsize=7,
        )
    ax.set_xscale("log")
    ax.set_xlabel("First-positive rank (log scale)", fontsize=8)
    ax.set_ylabel("Cumulative fraction", fontsize=8)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    _style_axes(ax)


def _knn_distribution(ax: plt.Axes, runs: Sequence[RunData]) -> None:
    bins = np.linspace(
        min(float(run.knn20.min()) for run in runs),
        max(float(run.knn20.max()) for run in runs),
        42,
    )
    for i, run in enumerate(runs):
        color = MODEL_COLORS[i % len(MODEL_COLORS)]
        ax.hist(
            run.knn20,
            bins=bins,
            density=True,
            histtype="stepfilled",
            alpha=0.22,
            color=color,
            edgecolor=color,
            linewidth=1.2,
            label=f"{run.spec.label} (mean={run.knn20.mean():.3f})",
        )
        ax.axvline(run.knn20.mean(), color=color, linestyle="-", linewidth=1.2)
    ax.set_xlabel("Mean cosine distance to 20-NN", fontsize=8)
    ax.set_ylabel("Density", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    _style_axes(ax)


def _summary_bars(axes: Sequence[plt.Axes], runs: Sequence[RunData]) -> None:
    labels = [run.spec.label for run in runs]
    x = np.arange(len(runs))
    colors = [MODEL_COLORS[i % len(MODEL_COLORS)] for i in range(len(runs))]
    metrics = [
        (
            "Mean 20-NN distance",
            [float(run.knn20.mean()) for run in runs],
            "lower is locally tighter",
        ),
        (
            "Density Gini",
            [_gini(1.0 / (run.knn20 + 1e-8)) for run in runs],
            "higher means more uneven",
        ),
        (
            "Densest 1% median rank",
            [_densest_median_rank(run.knn20, run.ranks) for run in runs],
            "lower is better",
        ),
    ]
    for ax, (title, values, subtitle) in zip(axes, metrics):
        ax.bar(x, values, color=colors, width=0.62, edgecolor="white", linewidth=0.8)
        ax.set_title(title, fontsize=8.2, fontweight="semibold", pad=3)
        ax.text(0.5, 0.98, subtitle, transform=ax.transAxes, ha="center", va="top", fontsize=6.7)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
        for xi, yi in zip(x, values):
            ax.text(xi, yi, f"{yi:.3g}", ha="center", va="bottom", fontsize=7)
        _style_axes(ax)


def _make_panel(runs: Sequence[RunData], output_dir: Path, stem: str) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 450,
        }
    )
    n = len(runs)
    fig_height = max(8.2, 5.8 + 1.75 * n)
    fig = plt.figure(figsize=(7.25, fig_height), constrained_layout=False)
    outer = fig.add_gridspec(
        nrows=4,
        ncols=1,
        height_ratios=[max(2.2, 1.55 * n), 1.35, 1.35, 1.25],
        hspace=0.38,
    )

    # Panel A
    gs_a = outer[0].subgridspec(n, 2, wspace=0.06, hspace=0.22)
    axes_a: List[plt.Axes] = []
    for i, run in enumerate(runs):
        ax_umap = fig.add_subplot(gs_a[i, 0])
        ax_tsne = fig.add_subplot(gs_a[i, 1])
        _scatter_embedding(ax_umap, run.umap, run.ranks, f"{run.spec.label} | UMAP")
        _scatter_embedding(ax_tsne, run.tsne, run.ranks, f"{run.spec.label} | t-SNE")
        axes_a.extend([ax_umap, ax_tsne])
    handles, labels = axes_a[-1].get_legend_handles_labels()
    order = ["Top-1", "Top-5", "Top-10", "Top-20", "Miss"]
    handle_map = dict(zip(labels, handles))
    fig.legend(
        [handle_map[o] for o in order if o in handle_map],
        [o for o in order if o in handle_map],
        loc="upper center",
        bbox_to_anchor=(0.52, 0.962),
        ncol=5,
        frameon=False,
        fontsize=7.2,
        handletextpad=0.25,
        columnspacing=0.85,
    )

    # Panel B
    ax_b = fig.add_subplot(outer[1])
    _rank_ecdf(ax_b, runs)

    # Panel C
    ax_c = fig.add_subplot(outer[2])
    _knn_distribution(ax_c, runs)

    # Panel D
    gs_d = outer[3].subgridspec(1, 3, wspace=0.36)
    axes_d = [fig.add_subplot(gs_d[0, i]) for i in range(3)]
    _summary_bars(axes_d, runs)

    fig.text(0.015, 0.975, "A", fontsize=12, fontweight="bold", va="top")
    fig.text(0.015, 0.505, "B", fontsize=12, fontweight="bold", va="top")
    fig.text(0.015, 0.335, "C", fontsize=12, fontweight="bold", va="top")
    fig.text(0.015, 0.165, "D", fontsize=12, fontweight="bold", va="top")
    fig.suptitle(
        "Embedding geometry and high-dimensional neighborhood diagnostics",
        fontsize=11,
        fontweight="bold",
        y=0.992,
    )
    fig.text(
        0.5,
        0.016,
        "Brain embeddings are colored by label-aware brain-to-video retrieval outcome. "
        "Density is computed in the original embedding space, not in the 2D projection.",
        ha="center",
        va="bottom",
        fontsize=7.3,
        color="#30343B",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(output_dir / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        type=_parse_run,
        required=True,
        help=(
            "Run spec: 'name|Display label|umap_coords.npz|tsne_coords.npz|"
            "density_points.csv'. Can be repeated."
        ),
    )
    parser.add_argument("--output-dir", default="figures/embedding_diagnostics")
    parser.add_argument("--stem", default="embedding_diagnostic_panel")
    args = parser.parse_args(argv)

    runs = [_load_run(spec) for spec in args.run]
    _make_panel(runs, Path(args.output_dir), args.stem)
    print(f"Wrote {args.stem}.png/.pdf/.svg to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
