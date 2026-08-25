#!/usr/bin/env python
"""Run the resumable BMVC 2026 supplementary experiment matrix."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]


EXPERIMENTS = {
    "capacity": (
        "v1_infonce_cinebrain_fmri_s4_capacity_matched_omni",
        "v1_infonce_cinebrain_jdual_omni",
    ),
    "loss": (
        "ablation_cinebrain_eeg_infonce",
        "ablation_cinebrain_eeg_supcon",
        "ablation_cinebrain_eeg_joint_infonce",
        "ablation_cinebrain_eeg_joint_supcon",
    ),
    "temperature": (
        "ablation_cinebrain_eeg_temp_001",
        "ablation_cinebrain_eeg_temp_005",
        "ablation_cinebrain_eeg_temp_01",
        "ablation_cinebrain_eeg_temp_02",
    ),
    "loso": (
        "v1_infonce_cinebrain_eeg_omni",
        "v1_infonce_cinebrain_fmri_omni",
        "v1_infonce_cinebrain_both_omni",
        "v1_infonce_cinebrain_jdual_omni",
    ),
}
DEFAULT_SEEDS = (42, 123, 456)
DEFAULT_SUBJECTS = tuple(f"sub-{index:04d}" for index in range(1, 7))


@dataclass(frozen=True)
class Job:
    group: str
    experiment: str
    seed: int
    split: str
    subject: str | None = None


@dataclass(frozen=True)
class RunnerOptions:
    output_root: Path
    cinebrain_dir: Path | None = None
    dry_run: bool = False
    force: bool = False
    num_workers: int = 4
    test_batch_size: int = 8
    test_num_workers: int = 2
    project_root: Path = PROJECT_ROOT


def build_jobs(
    groups: Sequence[str],
    seeds: Sequence[int],
    subjects: Sequence[str],
    loso_experiments: Sequence[str] | None = None,
) -> list[Job]:
    jobs = []
    for group in groups:
        if group not in EXPERIMENTS:
            raise ValueError(f"unknown experiment group: {group}")
        experiments = EXPERIMENTS[group]
        if group == "loso" and loso_experiments is not None:
            unknown = set(loso_experiments) - set(experiments)
            if unknown:
                raise ValueError(f"unknown LOSO experiments: {sorted(unknown)}")
            experiments = tuple(loso_experiments)
        for experiment in experiments:
            for seed in seeds:
                if group == "loso":
                    invalid = [
                        subject
                        for subject in subjects
                        if not re.fullmatch(r"sub-\d{4}", subject)
                    ]
                    if invalid:
                        raise ValueError(f"invalid LOSO subjects: {invalid}")
                    jobs.extend(
                        Job(group, experiment, seed, "loso", subject)
                        for subject in subjects
                    )
                else:
                    jobs.append(Job(group, experiment, seed, "episode"))
    return jobs


def output_dir(root: Path, job: Job) -> Path:
    suffix = (
        f"subject_{job.subject}/seed_{job.seed}"
        if job.split == "loso"
        else f"seed_{job.seed}_split_{job.seed}"
    )
    return root / job.group / job.experiment / suffix


def is_complete(run_dir: Path) -> bool:
    try:
        results = json.loads((run_dir / "test_results.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return False
    return isinstance(results, dict) and bool(results)


def validate_cinebrain_dir(cinebrain_dir: Path) -> Path:
    """Return an absolute CineBrain root or fail before launching training."""
    root = cinebrain_dir.expanduser().resolve()
    processed = root / "processd_data"
    if not processed.is_dir() or next(processed.rglob("segment_*.json"), None) is None:
        raise FileNotFoundError(
            "CineBrain segments were not found. Expected "
            f"{processed}/**/segment_*.json. Set CINEBRAIN_DIR to the directory "
            "containing processd_data, or pass --cinebrain-dir PATH."
        )
    return root


def _split_overrides(job: Job) -> list[str]:
    if job.split == "episode":
        return ["data=cinebrain_episode", f"data.split_seed={job.seed}"]
    if job.split == "loso" and job.subject:
        return ["data=cinebrain_loso", f"data.test_subject={job.subject}"]
    raise ValueError(f"invalid split job: {job}")


def build_train_command(
    job: Job,
    run_dir: Path,
    num_workers: int,
    cinebrain_dir: Path | None = None,
) -> list[str]:
    command = [
        sys.executable,
        "tools/train.py",
        f"experiment={job.experiment}",
        *_split_overrides(job),
        f"seed={job.seed}",
        f"paths.output_dir={run_dir}",
        "test=false",
        f"data.num_workers={num_workers}",
        "data.persistent_workers=false",
        "model.contrastive_loss.gather_distributed=false",
    ]
    if cinebrain_dir is not None:
        command.append(f"paths.cinebrain_dir={cinebrain_dir}")
    return command


def build_test_command(
    job: Job,
    run_dir: Path,
    checkpoint: Path,
    test_batch_size: int,
    num_workers: int,
    cinebrain_dir: Path | None = None,
) -> list[str]:
    command = [
        sys.executable,
        "tools/test.py",
        f"experiment={job.experiment}",
        *_split_overrides(job),
        f"seed={job.seed}",
        f"ckpt_path={checkpoint}",
        f"paths.output_dir={run_dir}",
        f"data.batch_size={test_batch_size}",
        f"data.num_workers={num_workers}",
        "data.persistent_workers=false",
        "+recall_ks=[1,5,10,20]",
    ]
    if cinebrain_dir is not None:
        command.append(f"paths.cinebrain_dir={cinebrain_dir}")
    return command


def _find_checkpoint(run_dir: Path) -> Path | None:
    for name in ("best_val_recall.pt", "best_model.pt"):
        path = run_dir / "checkpoints" / name
        if path.is_file():
            return path
    return None


def _write_manifest(run_dir: Path, job: Job, commands: list[list[str]]) -> None:
    payload = {
        "group": job.group,
        "experiment": job.experiment,
        "seed": job.seed,
        "split": job.split,
        "subject": job.subject,
        "commands": commands,
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def run_job(job: Job, options: RunnerOptions, env: dict[str, str]) -> str:
    run_dir = output_dir(options.output_root, job)
    if is_complete(run_dir) and not options.force:
        print(f"[skip] {job.experiment} seed={job.seed} subject={job.subject}")
        return "skipped"

    checkpoint = _find_checkpoint(run_dir)
    if options.dry_run:
        dry_commands = []
        if checkpoint is None:
            dry_commands.append(
                build_train_command(
                    job, run_dir, options.num_workers, options.cinebrain_dir
                )
            )
            checkpoint = run_dir / "checkpoints" / "best_val_recall.pt"
        dry_commands.append(
            build_test_command(
                job,
                run_dir,
                checkpoint,
                options.test_batch_size,
                options.test_num_workers,
                options.cinebrain_dir,
            )
        )
        for command in dry_commands:
            print(f"[dry-run] {shlex.join(command)}")
        return "dry_run"

    run_dir.mkdir(parents=True, exist_ok=True)
    commands = []
    if checkpoint is None:
        train_command = build_train_command(
            job, run_dir, options.num_workers, options.cinebrain_dir
        )
        commands.append(train_command)
        _write_manifest(run_dir, job, commands)
        subprocess.run(
            train_command,
            check=True,
            cwd=options.project_root,
            env=env,
        )
        checkpoint = _find_checkpoint(run_dir)
        if checkpoint is None:
            raise FileNotFoundError(f"training produced no checkpoint in {run_dir}")

    test_command = build_test_command(
        job,
        run_dir,
        checkpoint,
        options.test_batch_size,
        options.test_num_workers,
        options.cinebrain_dir,
    )
    commands.append(test_command)
    _write_manifest(run_dir, job, commands)
    subprocess.run(
        test_command,
        check=True,
        cwd=options.project_root,
        env=env,
    )
    if not is_complete(run_dir):
        raise RuntimeError(f"evaluation produced no valid test_results.json in {run_dir}")
    return "evaluated" if len(commands) == 1 else "trained_and_evaluated"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=tuple(EXPERIMENTS),
        default=tuple(EXPERIMENTS),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--subjects", nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument(
        "--loso-experiments",
        nargs="+",
        choices=EXPERIMENTS["loso"],
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "bmvc2026_supplementary",
    )
    parser.add_argument(
        "--cinebrain-dir",
        type=Path,
        help="Directory containing processd_data (or set CINEBRAIN_DIR).",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--test-batch-size", type=int, default=8)
    parser.add_argument("--test-num-workers", type=int, default=2)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if any(seed < 0 for seed in args.seeds):
        raise ValueError("seeds must be non-negative")

    env = os.environ.copy()
    requested_data_root = args.cinebrain_dir or env.get("CINEBRAIN_DIR")
    cinebrain_dir = Path(
        requested_data_root
        if requested_data_root is not None
        else PROJECT_ROOT.parent / "datasets" / "CineBrain"
    ).expanduser().resolve()
    if not args.dry_run:
        cinebrain_dir = validate_cinebrain_dir(cinebrain_dir)
    env["CINEBRAIN_DIR"] = str(cinebrain_dir)
    env.setdefault("WANDB_MODE", "offline")
    print(f"[data] CINEBRAIN_DIR={cinebrain_dir}")

    jobs = build_jobs(
        args.groups,
        args.seeds,
        args.subjects,
        args.loso_experiments,
    )
    options = RunnerOptions(
        output_root=args.output_root,
        cinebrain_dir=cinebrain_dir,
        dry_run=args.dry_run,
        force=args.force,
        num_workers=args.num_workers,
        test_batch_size=args.test_batch_size,
        test_num_workers=args.test_num_workers,
    )
    counts: dict[str, int] = {}
    for job in jobs:
        status = run_job(job, options, env)
        counts[status] = counts.get(status, 0) + 1
    print(f"Completed {len(jobs)} jobs: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
