from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from tools.run_bmvc_supplementary import EXPERIMENTS


def test_temperature_005_composes_with_episode_split():
    config_dir = str(Path(__file__).parents[1] / "configs")
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(
            config_name="config",
            overrides=[
                "experiment=ablation_cinebrain_eeg_temp_005",
                "data=cinebrain_episode",
                "seed=123",
                "data.split_seed=123",
            ],
        )

    assert cfg.model.contrastive_loss.temperature == 0.05
    assert cfg.model.contrastive_loss.base_temperature == 0.05
    assert cfg.data.split_mode == "episode"


@pytest.mark.parametrize(
    "experiment",
    EXPERIMENTS["capacity"] + EXPERIMENTS["loss"] + EXPERIMENTS["temperature"],
)
def test_every_episode_experiment_composes(experiment):
    config_dir = str(Path(__file__).parents[1] / "configs")
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(
            config_name="config",
            overrides=[
                f"experiment={experiment}",
                "data=cinebrain_episode",
                "seed=42",
                "data.split_seed=42",
            ],
        )

    assert cfg.data.split_mode == "episode"


@pytest.mark.parametrize("experiment", EXPERIMENTS["loso"])
def test_every_loso_experiment_composes(experiment):
    config_dir = str(Path(__file__).parents[1] / "configs")
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(
            config_name="config",
            overrides=[
                f"experiment={experiment}",
                "data=cinebrain_loso",
                "seed=42",
                "data.test_subject=sub-0001",
            ],
        )

    assert cfg.data.split_mode == "loso"
    assert cfg.data.test_subject == "sub-0001"
