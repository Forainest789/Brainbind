import json
import sys
import types

import numpy as np
import torch

try:
    import pytorch_lightning  # noqa: F401
except ModuleNotFoundError:
    lightning = types.ModuleType("pytorch_lightning")

    class LightningDataModule:
        def save_hyperparameters(self):
            pass

    lightning.LightningDataModule = LightningDataModule
    sys.modules["pytorch_lightning"] = lightning

from src.data.datamodules.cinebrain_dm import CineBrainEEGfMRIDataset


def test_cached_absolute_paths_relocate_to_current_cinebrain_root(tmp_path):
    cinebrain_root = tmp_path / "CineBrain"
    processed = cinebrain_root / "processd_data"
    segment = processed / "segments" / "segment_0001.json"
    video = cinebrain_root / "omni_feats" / "video" / "000001.npy"
    eeg = processed / "signals" / "eeg.npy"
    fmri = processed / "signals" / "fmri.npy"
    for path in (segment, video, eeg, fmri):
        path.parent.mkdir(parents=True, exist_ok=True)

    segment.write_text("{}", encoding="utf-8")
    np.save(video, np.arange(6, dtype=np.float32))
    np.save(eeg, np.arange(6, dtype=np.float32).reshape(2, 3))
    np.save(fmri, np.arange(4, dtype=np.float32))

    old_root = "/old/storage/CineBrain"
    cache = cinebrain_root / "cache" / "full_index.json"
    cache.parent.mkdir(parents=True)
    cache.write_text(
        json.dumps(
            {
                "index": [
                    {
                        "video_id": "S01E01_seg001",
                        "subject_id": "sub-0001",
                        "json_rel_path": "segments/segment_0001.json",
                        "json_path_root1": f"{old_root}/processd_data/segments/segment_0001.json",
                        "json_path_root2": None,
                        "video_feat_path1": f"{old_root}/omni_feats/video/000001.npy",
                        "video_feat_path2": None,
                        "eeg_tr_paths": [f"{old_root}/processd_data/signals/eeg.npy"],
                        "fmri_tr_paths": [f"{old_root}/processd_data/signals/fmri.npy"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    dataset = CineBrainEEGfMRIDataset(
        root1=str(processed),
        num_tr=1,
        eeg_channels=2,
        eeg_tr_length=3,
        fmri_num_voxels=4,
        save_index_json=str(cache),
    )
    sample = dataset[0]

    assert torch.equal(sample["video"], torch.arange(6, dtype=torch.float32))
    assert sample["eeg"].shape == (2, 3)
    assert sample["fmri"].shape == (1, 4)
