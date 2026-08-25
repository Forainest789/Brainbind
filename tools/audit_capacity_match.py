#!/usr/bin/env python
"""Audit the BMVC fMRI-only capacity control against Joint-Dual."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.factory import build_model


DEFAULT_MATCHED = "v1_infonce_cinebrain_fmri_s4_capacity_matched_omni"
DEFAULT_REFERENCE = "v1_infonce_cinebrain_jdual_omni"


def count_backbone_parameters(experiment: str) -> int:
    """Compose an experiment and return its backbone parameter count."""
    with initialize_config_dir(
        version_base="1.3", config_dir=str(PROJECT_ROOT / "configs")
    ):
        cfg = compose(config_name="config", overrides=[f"experiment={experiment}"])
    backbone = build_model(cfg.model)["backbone"]
    count = sum(parameter.numel() for parameter in backbone.parameters())
    del backbone, cfg
    gc.collect()
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched", default=DEFAULT_MATCHED)
    parser.add_argument("--reference", default=DEFAULT_REFERENCE)
    parser.add_argument("--tolerance", type=float, default=0.0001)
    args = parser.parse_args()

    matched = count_backbone_parameters(args.matched)
    reference = count_backbone_parameters(args.reference)
    relative_difference = abs(matched - reference) / reference

    print(f"matched   {args.matched}: {matched:,}")
    print(f"reference {args.reference}: {reference:,}")
    print(f"relative difference: {relative_difference:.6%}")
    if relative_difference > args.tolerance:
        print(f"capacity mismatch exceeds tolerance {args.tolerance:.6%}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
