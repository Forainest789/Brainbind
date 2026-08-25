#!/usr/bin/env python
"""
Aggregate cross-dataset (CineBrain → NATVIEW) evaluation results.

Walks the output of scripts/run_cross_dataset_eval.sh and produces a single
CSV plus a console preview that includes:
    - Mean / std of s2v Recall@K per (source-cell, adapter, target-data)
    - The intrinsic NATVIEW video-self upper bound
    - The theoretical chance floor for context

Usage:
    python tools/aggregate_cross_dataset.py \\
        --root outputs/v1/_cross \\
        --out  outputs/v1/_cross/_cross_summary.csv
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Parse the directory name we wrote out:
#   <src_run_name>__to__<target>/<adapter>/cross_dataset_results.json
# where src_run_name = v1_infonce_cinebrain_<mod>[_s4matched]_<feat>_seed<N>
# ---------------------------------------------------------------------------

SRC_RE = re.compile(
    r"^v1_infonce_cinebrain_(?P<mod>eeg|fmri|both|jdual)"
    r"(?P<s4tag>_s4matched)?_(?P<feat>omni|imagebind)_seed(?P<seed>\d+)$"
)


def parse_src(name: str):
    m = SRC_RE.match(name)
    if not m:
        return None
    return {
        "modality": m["mod"],
        "backbone": "s4" if m["s4tag"] else "transformer",
        "feature": m["feat"],
        "seed": int(m["seed"]),
    }


def discover(root: Path):
    """Yield dicts: {src, adapter, target, payload}."""
    for results_file in root.rglob("cross_dataset_results.json"):
        # results_file = root / <src>__to__<target> / <adapter> / cross_dataset_results.json
        parts = results_file.parts
        try:
            adapter_dir = parts[-2]
            src_to_dir = parts[-3]
        except IndexError:
            continue
        if "__to__" not in src_to_dir:
            continue
        src_run, target = src_to_dir.split("__to__", 1)
        src = parse_src(src_run)
        if src is None:
            continue
        try:
            payload = json.loads(results_file.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"WARN: {results_file}: {e}", file=sys.stderr)
            continue
        yield {
            "src": src,
            "adapter": adapter_dir,
            "target": target,
            "src_run": src_run,
            "payload": payload,
        }


def _safe_metric(d: Dict, key: str) -> float:
    if key in d:
        try:
            return float(d[key])
        except (TypeError, ValueError):
            return float("nan")
    return float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--metrics", nargs="+",
                    default=["s2v_recall@1", "s2v_recall@5", "s2v_recall@10",
                             "v2s_recall@1", "v2s_recall@5", "v2s_recall@10"])
    args = ap.parse_args()

    if not args.root.exists():
        print(f"ERROR: --root does not exist: {args.root}", file=sys.stderr)
        sys.exit(1)

    # group_key = (target, adapter, backbone, modality, feature)
    table: Dict[Tuple, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    seeds_seen: Dict[Tuple, set] = defaultdict(set)
    # also track ref metrics (video-self + chance), per target only
    refs_by_target: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    n_runs = 0
    for r in discover(args.root):
        src = r["src"]
        key = (r["target"], r["adapter"],
               src["backbone"], src["modality"], src["feature"])
        seeds_seen[key].add(src["seed"])
        cross = r["payload"].get("cross_dataset_results", {})
        for mk in args.metrics:
            v = _safe_metric(cross, mk)
            if not np.isnan(v):
                table[key][mk].append(v)
        # refs
        video_self = r["payload"].get("video_self_sanity", {})
        for k, v in video_self.items():
            refs_by_target[r["target"]][k].append(float(v))
        chance = r["payload"].get("theoretical_chance", {})
        for k, v in chance.items():
            refs_by_target[r["target"]][k].append(float(v))
        n_runs += 1

    if not table:
        print(f"WARN: no cross-dataset results found under {args.root}", file=sys.stderr)
        sys.exit(0)

    # ── CSV ──
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["target", "adapter", "backbone", "modality", "feature", "n_seeds"]
    for mk in args.metrics:
        cols += [f"{mk}_mean", f"{mk}_std"]
    rows = [",".join(cols)]
    for key in sorted(table):
        target, adapter, bb, mod, feat = key
        n = len(seeds_seen[key])
        row = [target, adapter, bb, mod, feat, str(n)]
        for mk in args.metrics:
            vals = table[key].get(mk, [])
            if vals:
                row += [f"{np.mean(vals):.4f}", f"{np.std(vals):.4f}"]
            else:
                row += ["", ""]
        rows.append(",".join(row))
    args.out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)-1} group rows from {n_runs} runs → {args.out}")

    # ── Console preview ──
    print("\nPreview — s2v Recall@1 / @5 / @10 (mean ± std across seeds, %):")
    print(f"  {'target':<22} {'adapter':<8} {'bb':<11} {'mod':<6} {'feat':<10} {'n':>2}"
          f"   {'s2v@1':>10} {'s2v@5':>10} {'s2v@10':>10}")
    print("  " + "-" * 100)
    for key in sorted(table):
        target, adapter, bb, mod, feat = key
        n = len(seeds_seen[key])

        def _fmt(mk):
            vals = table[key].get(mk, [])
            if not vals:
                return "    --   "
            m, s = np.mean(vals) * 100, np.std(vals) * 100
            return f"{m:5.2f}±{s:4.2f}%"

        print(f"  {target:<22} {adapter:<8} {bb:<11} {mod:<6} {feat:<10} {n:>2}"
              f"   {_fmt('s2v_recall@1')} {_fmt('s2v_recall@5')} {_fmt('s2v_recall@10')}")

    # ── Reference floor / ceiling ──
    print("\nReference per target dataset (intrinsic floor / ceiling):")
    for target in sorted(refs_by_target):
        print(f"  [{target}]")
        for k in sorted(refs_by_target[target]):
            vals = refs_by_target[target][k]
            print(f"    {k:>22} = {np.mean(vals)*100:6.2f}%  "
                  f"(n={len(vals)}, std={np.std(vals)*100:.2f}%)")


if __name__ == "__main__":
    main()
