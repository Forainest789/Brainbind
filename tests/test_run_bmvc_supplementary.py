import json

import pytest
import tools.run_bmvc_supplementary as runner
from tools.run_bmvc_supplementary import (
    Job,
    RunnerOptions,
    build_jobs,
    build_test_command,
    build_train_command,
    is_complete,
    main,
    output_dir,
    run_job,
    validate_cinebrain_dir,
)


def test_capacity_matrix_has_two_experiments_and_three_seeds(tmp_path):
    jobs = build_jobs(["capacity"], [42, 123, 456], [])

    assert len(jobs) == 6
    assert {job.seed for job in jobs} == {42, 123, 456}
    assert all(job.split == "episode" for job in jobs)
    assert len({output_dir(tmp_path, job) for job in jobs}) == 6


def test_only_valid_nonempty_results_are_complete(tmp_path):
    result = tmp_path / "test_results.json"
    result.write_text(json.dumps({"mean_recall@1": 0.1}), encoding="utf-8")
    assert is_complete(tmp_path)

    result.write_text("{}", encoding="utf-8")
    assert not is_complete(tmp_path)

    result.write_text("broken", encoding="utf-8")
    assert not is_complete(tmp_path)


def test_full_matrix_expands_episode_and_loso_jobs(tmp_path):
    subjects = [f"sub-{index:04d}" for index in range(1, 7)]
    jobs = build_jobs(
        ["capacity", "loss", "temperature", "loso"],
        [42, 123, 456],
        subjects,
    )

    assert len(jobs) == 102
    loso_jobs = [job for job in jobs if job.group == "loso"]
    assert len(loso_jobs) == 72
    assert all(job.split == "loso" and job.subject in subjects for job in loso_jobs)
    assert len({output_dir(tmp_path, job) for job in jobs}) == 102


def test_commands_apply_the_selected_split_and_seed(tmp_path):
    episode = Job("loss", "ablation_cinebrain_eeg_infonce", 123, "episode")
    train = build_train_command(episode, tmp_path, num_workers=4)
    test = build_test_command(
        episode,
        tmp_path,
        tmp_path / "checkpoints" / "best_val_recall.pt",
        test_batch_size=8,
        num_workers=2,
    )

    for command in (train, test):
        assert "data=cinebrain_episode" in command
        assert "seed=123" in command
        assert "data.split_seed=123" in command
    assert "test=false" in train

    loso = Job(
        "loso", "v1_infonce_cinebrain_fmri_omni", 42, "loso", "sub-0003"
    )
    command = build_train_command(loso, tmp_path, num_workers=4)
    assert "data=cinebrain_loso" in command
    assert "data.test_subject=sub-0003" in command


def test_existing_checkpoint_resumes_with_evaluation_only(tmp_path, monkeypatch):
    job = Job("capacity", "capacity_exp", 42, "episode")
    run_dir = output_dir(tmp_path, job)
    checkpoint = run_dir / "checkpoints" / "best_val_recall.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        (run_dir / "test_results.json").write_text(
            json.dumps({"mean_recall@1": 0.1}), encoding="utf-8"
        )

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    options = RunnerOptions(output_root=tmp_path)
    assert run_job(job, options, env={}) == "evaluated"

    assert len(calls) == 1
    assert calls[0][1] == "tools/test.py"


def test_dry_run_prints_train_and_test_without_writing(tmp_path, capsys):
    job = Job("loss", "ablation_cinebrain_eeg_supcon", 456, "episode")
    options = RunnerOptions(output_root=tmp_path, dry_run=True)

    assert run_job(job, options, env={}) == "dry_run"

    output = capsys.readouterr().out
    assert "tools/train.py" in output
    assert "tools/test.py" in output
    assert not output_dir(tmp_path, job).exists()


def test_cli_capacity_dry_run_expands_six_jobs_without_writes(tmp_path, capsys):
    exit_code = main(
        [
            "--groups",
            "capacity",
            "--seeds",
            "42",
            "123",
            "456",
            "--output-root",
            str(tmp_path),
            "--dry-run",
        ]
    )

    assert exit_code == 0
    assert capsys.readouterr().out.count("tools/train.py") == 6
    assert not any(tmp_path.iterdir())


def test_cinebrain_root_requires_segment_jsons(tmp_path):
    with pytest.raises(FileNotFoundError, match="CINEBRAIN_DIR"):
        validate_cinebrain_dir(tmp_path)

    segment = tmp_path / "processd_data" / "sub-0001" / "segment_0001.json"
    segment.parent.mkdir(parents=True)
    segment.write_text("{}", encoding="utf-8")

    assert validate_cinebrain_dir(tmp_path) == tmp_path.resolve()


def test_cli_cinebrain_dir_is_written_into_dry_run_commands(tmp_path, capsys):
    data_root = tmp_path / "CineBrain"
    exit_code = main(
        [
            "--groups",
            "capacity",
            "--seeds",
            "42",
            "--cinebrain-dir",
            str(data_root),
            "--output-root",
            str(tmp_path / "outputs"),
            "--dry-run",
        ]
    )

    assert exit_code == 0
    assert f"paths.cinebrain_dir={data_root.resolve()}" in capsys.readouterr().out


def test_cli_fails_before_training_when_cinebrain_dir_is_invalid(tmp_path):
    output_root = tmp_path / "outputs"
    with pytest.raises(FileNotFoundError, match=r"segment_\*\.json"):
        main(
            [
                "--groups",
                "capacity",
                "--seeds",
                "42",
                "--cinebrain-dir",
                str(tmp_path / "missing"),
                "--output-root",
                str(output_root),
            ]
        )

    assert not output_root.exists()
