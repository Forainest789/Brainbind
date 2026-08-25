from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from hydra import compose, initialize_config_dir

from src.lit.module import BrainBindModule


def test_primary_eeg_config_constructs_and_runs_forward():
    with initialize_config_dir(version_base=None, config_dir=str(Path("configs").resolve())):
        cfg = compose(
            config_name="config",
            overrides=[
                "experiment=v1_infonce_cinebrain_eeg_omni",
                "model.contrastive_loss.gather_distributed=false",
            ],
        )

    model = BrainBindModule(cfg).eval()
    result = model(
        {
            "eeg": torch.randn(1, 64, 4000),
            "video": torch.randn(1, 2048),
            "stim_label": torch.zeros(1, dtype=torch.long),
        }
    )

    assert result["loss"].isfinite()
    assert result["emb_a"].shape == (1, 2048)
