#!/usr/bin/env python
"""
High-dimensional embedding density diagnostics for BrainBind.

This script reads saved ``embeddings.npz`` files produced by
``tools/visualize_embedding_geometry.py`` and computes k-nearest-neighbor
cosine-distance statistics directly in the original embedding space.  It is
intended to test whether 2D UMAP/t-SNE cluster concentration reflects a real
high-dimensional density non-uniformity rather than only a projection artifact.

Example:
    python tools/analyze_embedding_density.py \
      --embedding-npz fmri_omni=outputs/figures/embedding_geometry_seed42/fmri_omni/embeddings.npz \
      --embedding-npz jdual_omni=outputs/figures/embedding_geometry_seed42/jdual_omni/embeddings.npz \
      --output-dir outputs/figures/embedding_density \
      --ks 10,20,50
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np


@dataclass
class NpzSpec:
    name: str
    path: str


def _parse_named_path(value: str) -> NpzSpec:
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            "NPZ specs must have format name=/path/to/embeddings.npz"
        )
    name, path = value.split("=", 1)
    name = name.strip()
    path = path.strip()
    if not name or not path:
        raise argparse.ArgumentTypeError(
            "NPZ specs must have non-empty name and path: name=/path/to/embeddings.npz"
        )
    return NpzSpec(name=name, path=path)


def _parse_ks(value: str) -> List[int]:
    ks = [int(x.strip()) for x in value.split(",") if x.strip()]
    if not ks or any(k <= 0 for k in ks):
        raise argparse.ArgumentTypeError("--ks must contain positive integers")
    return sorted(set(ks))


def _normalize(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def _skewness(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    std = float(x.std())
    if std < 1e-12:
        return 0.0
    z = (x - float(x.mean())) / std
    return float(np.mean(z**3))


def _gini(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return 0.0
    x = x - min(0.0, float(x.min()))
    denom = float(x.sum())
    if denom < 1e-12:
        return 0.0
    x = np.sort(x)
    n = x.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x) / (n * denom)) - ((n + 1.0) / n))


def _load_run(spec: NpzSpec, max_samples: int) -> Dict[str, np.ndarray]:
    path = Path(spec.path)
    if not path.exists():
        raise FileNotFoundError(f"Embedding NPZ not found: {path}")
    data = np.load(path, allow_pickle=True)
    required = {"brain", "video", "stim_labels"}
    missing = sorted(required - set(data.files))
    if missing:
        raise KeyError(f"{path} is missing required arrays: {missing}")

    n = int(data["brain"].shape[0])
    if max_samples > 0:
        n = min(n, max_samples)
    payload = {
        "brain": _normalize(np.asarray(data["brain"][:n])),
        "video": _normalize(np.asarray(data["video"][:n])),
        "stim_labels": np.asarray(data["stim_labels"][:n]).astype(np.int64),
        "subject_ids": (
            np.asarray(data["subject_ids"][:n], dtype=object)
            if "subject_ids" in data.files
            else np.asarray(["unknown"] * n, dtype=object)
        ),
        "video_ids": (
            np.asarray(data["video_ids"][:n], dtype=object)
            if "video_ids" in data.files
            else np.asarray([str(i) for i in range(n)], dtype=object)
        ),
    }
    return payload


def _first_positive_ranks(
    brain: np.ndarray,
    video: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    n = brain.shape[0]
    ranks = np.empty(n, dtype=np.int64)
    positives = labels[None, :] == labels[:, None]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sim = brain[start:end] @ video.T
        order = np.argsort(-sim, axis=1)
        ranked_pos = np.take_along_axis(positives[start:end], order, axis=1)
        ranks[start:end] = np.argmax(ranked_pos, axis=1) + 1
    return ranks


def _knn_mean_distances(
    x: np.ndarray,
    ks: Sequence[int],
    batch_size: int,
) -> Dict[int, np.ndarray]:
    n = x.shape[0]
    max_k = max(ks)
    if max_k >= n:
        raise ValueError(f"max k={max_k} must be smaller than n={n}")
    out = {k: np.empty(n, dtype=np.float32) for k in ks}
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sim = x[start:end] @ x.T
        rows = np.arange(end - start)
        sim[rows, start + rows] = -np.inf
        # Top-k largest cosine similarities are nearest on the unit sphere.
        top = np.argpartition(-sim, kth=max_k - 1, axis=1)[:, :max_k]
        top_sim = np.take_along_axis(sim, top, axis=1)
        top_sim.sort(axis=1)
        top_sim = top_sim[:, ::-1]
        top_dist = 1.0 - top_sim
        for k in ks:
            out[k][start:end] = top_dist[:, :k].mean(axis=1)
    return out


def _bucket_counts(values: Iterable[object]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for value in values:
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def _top_label_counts(labels: np.ndarray, limit: int = 10) -> Dict[str, int]:
    counts = _bucket_counts(labels.tolist())
    return dict(list(counts.items())[:limit])


def _summarize_distances(
    dist: np.ndarray,
    density: np.ndarray,
    ranks: np.ndarray,
    subject_ids: np.ndarray,
    stim_labels: np.ndarray,
    top_fraction: float,
) -> Dict[str, object]:
    top_n = max(1, int(math.ceil(dist.shape[0] * top_fraction)))
    densest_idx = np.argsort(dist)[:top_n]
    top_ranks = ranks[densest_idx]
    top_subjects = subject_ids[densest_idx]
    top_stims = stim_labels[densest_idx]
    mean = float(dist.mean())
    std = float(dist.std())
    return {
        "n": int(dist.shape[0]),
        "mean_knn_cosine_distance": mean,
        "std_knn_cosine_distance": std,
        "cv_knn_cosine_distance": float(std / mean) if mean > 1e-12 else 0.0,
        "skewness_knn_cosine_distance": _skewness(dist),
        "mean_local_density": float(density.mean()),
        "std_local_density": float(density.std()),
        "cv_local_density": float(density.std() / density.mean())
        if float(density.mean()) > 1e-12
        else 0.0,
        "skewness_local_density": _skewness(density),
        "gini_local_density": _gini(density),
        "top_fraction": float(top_fraction),
        "top_n": int(top_n),
        "top1_rate_in_densest": float(np.mean(top_ranks <= 1)),
        "top5_rate_in_densest": float(np.mean(top_ranks <= 5)),
        "top10_rate_in_densest": float(np.mean(top_ranks <= 10)),
        "top20_rate_in_densest": float(np.mean(top_ranks <= 20)),
        "median_rank_in_densest": float(np.median(top_ranks)),
        "mean_rank_in_densest": float(np.mean(top_ranks)),
        "subject_counts_in_densest": _bucket_counts(top_subjects),
        "stim_label_counts_top10_in_densest": _top_label_counts(top_stims, limit=10),
        "unique_subjects_in_densest": int(len(set(map(str, top_subjects)))),
        "unique_stim_labels_in_densest": int(len(set(map(int, top_stims)))),
    }


def _write_point_csv(
    path: Path,
    run_name: str,
    subject_ids: np.ndarray,
    stim_labels: np.ndarray,
    ranks: np.ndarray,
    distances: Dict[int, np.ndarray],
    top_fraction: float,
) -> None:
    ks = sorted(distances)
    densest_masks = {
        k: np.zeros_like(ranks, dtype=bool)
        for k in ks
    }
    for k in ks:
        top_n = max(1, int(math.ceil(ranks.shape[0] * top_fraction)))
        densest_masks[k][np.argsort(distances[k])[:top_n]] = True

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["run", "index", "subject_id", "stim_label", "first_positive_rank"]
        for k in ks:
            header.append(f"mean_knn_distance_k{k}")
            header.append(f"in_top_density_1pct_k{k}")
        writer.writerow(header)
        for i in range(ranks.shape[0]):
            row = [run_name, i, str(subject_ids[i]), int(stim_labels[i]), int(ranks[i])]
            for k in ks:
                row.append(float(distances[k][i]))
                row.append(bool(densest_masks[k][i]))
            writer.writerow(row)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embedding-npz",
        action="append",
        type=_parse_named_path,
        required=True,
        help="Run spec: name=/path/to/embeddings.npz. Can be repeated.",
    )
    parser.add_argument("--output-dir", default="outputs/figures/embedding_density")
    parser.add_argument("--ks", type=_parse_ks, default=[10, 20, 50])
    parser.add_argument("--top-fraction", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args(argv)

    if not (0.0 < args.top_fraction < 1.0):
        parser.error("--top-fraction must be between 0 and 1")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, object] = {}
    csv_rows: List[Dict[str, object]] = []

    for spec in args.embedding_npz:
        print(f"[load] {spec.name}: {spec.path}")
        run = _load_run(spec, max_samples=args.max_samples)
        brain = run["brain"]
        video = run["video"]
        labels = run["stim_labels"]
        subjects = run["subject_ids"]
        print(f"[rank] {spec.name}: n={brain.shape[0]} dim={brain.shape[1]}")
        ranks = _first_positive_ranks(brain, video, labels, batch_size=args.batch_size)
        print(f"[knn] {spec.name}: ks={args.ks}")
        distances = _knn_mean_distances(brain, args.ks, batch_size=args.batch_size)

        run_summary: Dict[str, object] = {
            "source": spec.path,
            "num_samples": int(brain.shape[0]),
            "embedding_dim": int(brain.shape[1]),
            "num_subjects": int(len(set(map(str, subjects)))),
            "num_stim_labels": int(len(set(map(int, labels)))),
            "global_retrieval": {
                "top1": float(np.mean(ranks <= 1)),
                "top5": float(np.mean(ranks <= 5)),
                "top10": float(np.mean(ranks <= 10)),
                "top20": float(np.mean(ranks <= 20)),
                "median_first_positive_rank": float(np.median(ranks)),
                "mean_first_positive_rank": float(np.mean(ranks)),
            },
            "knn": {},
        }
        for k, dist in distances.items():
            density = 1.0 / (dist + 1e-8)
            stats = _summarize_distances(
                dist,
                density,
                ranks,
                subjects,
                labels,
                top_fraction=args.top_fraction,
            )
            run_summary["knn"][f"k{k}"] = stats
            csv_rows.append(
                {
                    "run": spec.name,
                    "k": k,
                    "mean_distance": stats["mean_knn_cosine_distance"],
                    "std_distance": stats["std_knn_cosine_distance"],
                    "cv_distance": stats["cv_knn_cosine_distance"],
                    "skew_distance": stats["skewness_knn_cosine_distance"],
                    "cv_density": stats["cv_local_density"],
                    "skew_density": stats["skewness_local_density"],
                    "gini_density": stats["gini_local_density"],
                    "top_n": stats["top_n"],
                    "top1_in_densest": stats["top1_rate_in_densest"],
                    "top5_in_densest": stats["top5_rate_in_densest"],
                    "median_rank_in_densest": stats["median_rank_in_densest"],
                    "unique_subjects_in_densest": stats["unique_subjects_in_densest"],
                    "unique_stim_labels_in_densest": stats[
                        "unique_stim_labels_in_densest"
                    ],
                }
            )

        _write_point_csv(
            out_dir / f"{spec.name}_density_points.csv",
            spec.name,
            subjects,
            labels,
            ranks,
            distances,
            args.top_fraction,
        )
        summary[spec.name] = run_summary

    with (out_dir / "density_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with (out_dir / "density_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Wrote density diagnostics to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
