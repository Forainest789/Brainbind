#!/usr/bin/env python
"""
Aggregate BrainBind v1 InfoNCE matrix results into a single CSV.

Auto-discovers every run directory whose ``test_results.json`` belongs to the
``v1_infonce_<dataset>_<modality>_<feature>`` family and reports mean ± std
across seeds per (dataset, modality, feature) cell.

Discovery rules — a run dir is matched when ANY of the following holds:
    1. The dir name itself parses as v1_infonce_<ds>_<mod>_<feat>.
    2. Its parent dir name parses (e.g. seeded layout
       ``v1_infonce_<...>/seed0/test_results.json``).
    3. The JSON payload contains a ``task_name``/``experiment`` key that parses.

So this script works for BOTH layouts:
    outputs/v1_infonce_cinebrain_jdual_omni/test_results.json
    outputs/v1_infonce_cinebrain_jdual_omni/seed0/test_results.json
    outputs/cb_jdual_omni/seed0/test_results.json     (legacy infonce_matrix layout)

Usage:
    python tools/aggregate_v1_results.py \\
        --root outputs \\
        --out  outputs/v1_infonce_summary.csv

Optional:
    --metrics  s2v_recall@1 s2v_recall@5 v2s_recall@1 ...
    --legacy-prefix-map cb=cinebrain nv=natview ib=imagebind
        (apply to legacy infonce_matrix dir names)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Path parsing
# ---------------------------------------------------------------------------

CANON_RE = re.compile(
    r"^v1_infonce_(?P<ds>cinebrain|natview)_(?P<mod>eeg|fmri|both|jdual)"
    r"(?P<s4tag>_s4matched)?_(?P<feat>omni|imagebind)$"
)
LEGACY_RE = re.compile(
    r"^(?P<ds>cb|nv)_(?P<mod>eeg|fmri|both|jdual)_(?P<feat>omni|ib)$"
)

LEGACY_DS = {"cb": "cinebrain", "nv": "natview"}
LEGACY_FEAT = {"ib": "imagebind", "omni": "omni"}


def _parse_cell(name: str) -> Optional[Tuple[str, str, str, str]]:
    """Return (dataset, modality, backbone, feature) in CANONICAL names, or None.

    backbone is "transformer" by default, or "s4" when the cell name ends
    in ``_s4matched_<feat>``.  Legacy infonce_matrix names are always
    treated as transformer (the legacy layout had no s4 variant).
    """
    m = CANON_RE.match(name)
    if m:
        backbone = "s4" if m["s4tag"] else "transformer"
        return m["ds"], m["mod"], backbone, m["feat"]
    m = LEGACY_RE.match(name)
    if m:
        return LEGACY_DS[m["ds"]], m["mod"], "transformer", LEGACY_FEAT[m["feat"]]
    return None


def _parse_seed(name: str) -> Optional[int]:
    """Recognise seed-shard subdir names like 'seed0' or 'seed42'."""
    m = re.match(r"^seed(\d+)$", name)
    return int(m.group(1)) if m else None


def _parse_cell_with_optional_seed(name: str) -> Tuple[Optional[Tuple[str, str, str, str]], Optional[int]]:
    """Try to parse a directory name that may have a trailing _seedN suffix.

    Phase-1 layout used names like ``v1_infonce_cinebrain_both_omni_seed42``
    (no per-seed subdir).  Detect and split that suffix here.
    """
    m = re.match(r"^(?P<base>v1_infonce_.+?)_seed(?P<seed>\d+)$", name)
    if m:
        cell = _parse_cell(m["base"])
        if cell is not None:
            return cell, int(m["seed"])
    return _parse_cell(name), None


def _discover_results(root: Path) -> Iterator[Tuple[str, str, str, str, Optional[int], Dict]]:
    """Yield (dataset, modality, backbone, feature, seed_or_None, results_dict)."""
    for res_file in root.rglob("test_results.json"):
        try:
            payload = json.loads(res_file.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"WARN: could not read {res_file}: {e}", file=sys.stderr)
            continue

        # Most train.py outputs put metrics at the top level.  test.py wraps
        # them under "results". Handle both.
        results = payload.get("results", payload)
        if not isinstance(results, dict):
            continue

        # Try parsing cell from progressively wider scopes
        parts = res_file.parts
        cell: Optional[Tuple[str, str, str, str]] = None
        seed: Optional[int] = None

        # Walk parent chain looking for a canonical / legacy cell name.
        # Each component may also carry a trailing _seedN suffix (phase-1).
        for i in range(len(parts) - 2, -1, -1):
            comp = parts[i]
            seed_here = _parse_seed(comp)
            if seed_here is not None and seed is None:
                seed = seed_here
                continue
            parsed_cell, parsed_seed = _parse_cell_with_optional_seed(comp)
            if parsed_cell is not None:
                cell = parsed_cell
                if seed is None and parsed_seed is not None:
                    seed = parsed_seed
                break

        # Fall back to task_name in payload
        if cell is None:
            for key in ("task_name", "experiment", "task"):
                val = payload.get(key)
                if isinstance(val, str):
                    cell, parsed_seed = _parse_cell_with_optional_seed(val)
                    if cell is None:
                        cell = _parse_cell(val)
                    if seed is None and parsed_seed is not None:
                        seed = parsed_seed
                    if cell is not None:
                        break

        if cell is None:
            continue

        ds, mod, backbone, feat = cell
        yield ds, mod, backbone, feat, seed, results


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _normalize_metric_key(k: str) -> str:
    """Allow either 's2v_recall@1' or 's2v_recall_1' or 's2v_1'."""
    k = k.strip().lower().replace(" ", "")
    k = k.replace("recall@", "")        # 's2v_1' / 'v2s_5' / ...
    k = k.replace("@", "_")
    return k


def _maybe_metric(results: Dict, want: str) -> Optional[float]:
    """Look up a metric tolerantly across key variants."""
    norm_want = _normalize_metric_key(want)
    for k, v in results.items():
        if _normalize_metric_key(k) == norm_want:
            try:
                return float(v)
            except (TypeError, ValueError):
                return None
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", required=True, type=Path,
                    help="Search root (e.g. outputs/).")
    ap.add_argument("--out", required=True, type=Path,
                    help="Output CSV path.")
    ap.add_argument("--metrics", nargs="+",
                    default=["s2v_recall@1", "s2v_recall@5", "s2v_recall@10",
                             "v2s_recall@1", "v2s_recall@5", "v2s_recall@10"],
                    help="Metric keys to report (default: bidirectional R@1/5/10).")
    args = ap.parse_args()

    if not args.root.exists():
        print(f"ERROR: --root does not exist: {args.root}", file=sys.stderr)
        sys.exit(1)

    # cell -> metric -> list[float] (one per seed)
    # cell key = (dataset, modality, backbone, feature)
    Cell = Tuple[str, str, str, str]
    table: Dict[Cell, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    seeds_seen: Dict[Cell, set] = defaultdict(set)

    n_runs = 0
    for ds, mod, backbone, feat, seed, results in _discover_results(args.root):
        cell: Cell = (ds, mod, backbone, feat)
        seeds_seen[cell].add(seed if seed is not None else -1)
        for mk in args.metrics:
            val = _maybe_metric(results, mk)
            if val is not None:
                table[cell][mk].append(val)
        n_runs += 1

    if not table:
        print(f"WARN: no v1_infonce_* runs found under {args.root}", file=sys.stderr)
        sys.exit(0)

    # ── Write CSV ──
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["dataset", "modality", "backbone", "feature", "n_seeds"]
    for mk in args.metrics:
        cols += [f"{mk}_mean", f"{mk}_std"]

    rows: List[str] = [",".join(cols)]
    for cell in sorted(table):
        ds, mod, backbone, feat = cell
        m_dict = table[cell]
        n_seeds = len(seeds_seen[cell])
        row = [ds, mod, backbone, feat, str(n_seeds)]
        for mk in args.metrics:
            vals = m_dict.get(mk, [])
            if vals:
                row += [f"{np.mean(vals):.4f}", f"{np.std(vals):.4f}"]
            else:
                row += ["", ""]
        rows.append(",".join(row))

    args.out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows) - 1} cells from {n_runs} runs → {args.out}")

    # ── Console preview ──
    print("\nPreview (mean R@1 / R@5 / R@10, both directions, %):")
    header = (
        f"  {'dataset':<10} {'mod':<6} {'bb':<11} {'feat':<10} {'n_seeds':>8}"
        f"   {'s2v@1':>7} {'s2v@5':>7} {'s2v@10':>7}"
        f"   {'v2s@1':>7} {'v2s@5':>7} {'v2s@10':>7}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for cell in sorted(table):
        ds, mod, backbone, feat = cell
        m_dict = table[cell]
        n_seeds = len(seeds_seen[cell])

        def _fmt(mk):
            vals = m_dict.get(mk, [])
            return f"{np.mean(vals) * 100:>6.2f}%" if vals else "    -- "

        print(
            f"  {ds:<10} {mod:<6} {backbone:<11} {feat:<10} {n_seeds:>8}"
            f"   {_fmt('s2v_recall@1')} {_fmt('s2v_recall@5')} {_fmt('s2v_recall@10')}"
            f"   {_fmt('v2s_recall@1')} {_fmt('v2s_recall@5')} {_fmt('v2s_recall@10')}"
        )

    # ── S4 vs Transformer delta (per modality × feature × dataset) ──
    print("\nS4 vs Transformer, Δ R@1 (s2v, percentage points):")
    print(f"  {'dataset':<10} {'modality':<8} {'feature':<10} {'trans R@1':>11} {'s4 R@1':>10} {'Δ':>8}")
    print("  " + "-" * 64)
    cells_set = set(table.keys())
    for ds in sorted({c[0] for c in cells_set}):
        for feat in sorted({c[3] for c in cells_set if c[0] == ds}):
            for mod in ("eeg", "fmri", "both", "jdual"):
                t_vals = table.get((ds, mod, "transformer", feat), {}).get("s2v_recall@1", [])
                # For S4 lookup, both/jdual share the same s4 cell (jdual_s4matched)
                s4_mod = "jdual" if mod in ("both", "jdual") else mod
                s4_vals = table.get((ds, s4_mod, "s4", feat), {}).get("s2v_recall@1", [])
                if not t_vals or not s4_vals:
                    continue
                t = np.mean(t_vals) * 100
                s = np.mean(s4_vals) * 100
                d = s - t
                sign = "+" if d >= 0 else ""
                print(
                    f"  {ds:<10} {mod:<8} {feat:<10} {t:>10.2f}% {s:>9.2f}% {sign}{d:>6.2f}pp"
                )

    # ── Joint-Dual vs Both delta (Transformer family only) ──
    print("\nJoint-Dual (Transformer) vs Both (Transformer), Δ R@1 (s2v, pp):")
    print(f"  {'dataset':<10} {'feature':<10} {'both R@1':>10} {'jdual R@1':>10} {'Δ':>8}")
    print("  " + "-" * 52)
    for ds in sorted({c[0] for c in cells_set}):
        for feat in sorted({c[3] for c in cells_set if c[0] == ds}):
            both_vals = table.get((ds, "both", "transformer", feat), {}).get("s2v_recall@1", [])
            jdual_vals = table.get((ds, "jdual", "transformer", feat), {}).get("s2v_recall@1", [])
            if not both_vals or not jdual_vals:
                continue
            b = np.mean(both_vals) * 100
            j = np.mean(jdual_vals) * 100
            d = j - b
            sign = "+" if d >= 0 else ""
            print(f"  {ds:<10} {feat:<10} {b:>9.2f}% {j:>9.2f}% {sign}{d:>6.2f}pp")


if __name__ == "__main__":
    main()
