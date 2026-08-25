"""
NATVIEW_EEGFMRI DataModule.

Wraps the **same** ``CineBrainEEGfMRIDataset`` class (from
``src.data.datamodules.cinebrain_dm``) to load NATVIEW data that has been
converted to CineBrain-compatible ``segment_*.json`` format by
``tools/preprocess_natview.py``.

The data paths and shapes differ from CineBrain:
    - EEG:  60 channels × 1500 samples / TR  (CineBrain: 64 × 800)
    - fMRI: 10 163 visual ROI voxels / TR  (CineBrain: 18 926, was 271 633)
    - Video embeddings: same dim (2048) after feature extraction
    - TR duration: 2.1 s (CineBrain: 1.5 s)
    - HRF delay: 4 s ≈ 2 TRs  (fMRI shifted forward to align with EEG/video)

Split strategy is identical to ``CineBrainDataModule``:
    - ``random``  (default): pool all subjects, ``random_split`` 0.6/0.2/0.2.
    - ``subject``: per-subject lists (legacy).

Typical Hydra config (``configs/data/natview_eegfmri.yaml``)::

    _target_: src.data.datamodules.natview_eegfmri_dm.NATVIEWEEGfMRIDataModule
    root1:    …/NATVIEW_EEGFMRI/segment_data
    eeg_channels: 60
    eeg_tr_length: 1500
    fmri_num_voxels: 10163
    hrf_delay_tr: 2        # 4 s / 2.1 s ≈ 2 TRs
    split_mode: random
    ...
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader
from pytorch_lightning import LightningDataModule

from src.data.datamodules.cinebrain_dm import CineBrainEEGfMRIDataset

logger = logging.getLogger(__name__)


class NATVIEWEEGfMRIDataModule(LightningDataModule):
    """LightningDataModule for NATVIEW_EEGFMRI.

    Reuses :class:`CineBrainEEGfMRIDataset` under the hood — the segment JSON
    files produced by ``tools/preprocess_natview.py`` are fully compatible.

    Parameters mirror :class:`CineBrainDataModule` with NATVIEW-specific defaults.
    """

    # NATVIEW-specific defaults
    DEFAULT_EEG_CHANNELS = 60
    DEFAULT_EEG_TR_LENGTH = 1500
    DEFAULT_FMRI_NUM_VOXELS = 10163  # Visual ROI filtered (was 271633)
    DEFAULT_HRF_DELAY_TR = 2  # 4 s HRF delay / 2.1 s TR ≈ 2 TRs

    def __init__(
        self,
        root1: str,
        root2: Optional[str] = None,
        num_tr: int = 5,
        eeg_channels: int = DEFAULT_EEG_CHANNELS,
        eeg_tr_length: int = DEFAULT_EEG_TR_LENGTH,
        fmri_num_voxels: int = DEFAULT_FMRI_NUM_VOXELS,
        hrf_delay_tr: int = DEFAULT_HRF_DELAY_TR,
        # ---- split config ----
        split_mode: str = "random",  # "random" | "subject" | "loso" | "overfit"
        split_ratios: Optional[List[float]] = None,  # [train, val, test]
        split_seed: int = 42,
        # Legacy subject-based split (used when split_mode="subject")
        train_subjects: Optional[List[str]] = None,
        val_subjects: Optional[List[str]] = None,
        test_subjects: Optional[List[str]] = None,
        # LOSO-specific (used when split_mode="loso")
        test_subject: Optional[str] = None,     # held-out subject ID
        loso_val_ratio: float = 0.2,            # fraction of held-out used for val
        # ---- general ----
        cache_dir: Optional[str] = None,
        batch_size: int = 32,
        num_workers: int = 4,
        pin_memory: bool = True,
        persistent_workers: bool = True,
        drop_last: bool = True,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.root1 = root1
        self.root2 = root2
        self.num_tr = num_tr
        self.eeg_channels = eeg_channels
        self.eeg_tr_length = eeg_tr_length
        self.fmri_num_voxels = fmri_num_voxels
        self.hrf_delay_tr = hrf_delay_tr

        self.split_mode = split_mode
        self.split_ratios = list(split_ratios or [0.6, 0.2, 0.2])
        self.split_seed = split_seed

        self.train_subjects = train_subjects
        self.val_subjects = val_subjects
        self.test_subjects = test_subjects

        # LOSO
        self.test_subject = test_subject
        self.loso_val_ratio = float(loso_val_ratio)

        self.cache_dir = cache_dir

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers
        self.drop_last = drop_last

    # ---- helpers ----

    def _make_dataset(
        self,
        subjects: Optional[List[str]],
        split_name: str,
        excluded_subjects: Optional[List[str]] = None,
    ) -> CineBrainEEGfMRIDataset:
        """Create a dataset instance, optionally filtering by subject list."""
        cache_path = None
        if self.cache_dir is not None:
            os.makedirs(self.cache_dir, exist_ok=True)
            hrf_suffix = f"_hrf{self.hrf_delay_tr}" if self.hrf_delay_tr > 0 else ""
            cache_path = os.path.join(self.cache_dir, f"natview_{split_name}{hrf_suffix}_index.json")

        # Label JSON: auto-derive path from cache_dir
        label_json = None
        if self.cache_dir is not None:
            label_json = os.path.join(self.cache_dir, "natview_video_ids.json")

        return CineBrainEEGfMRIDataset(
            root1=self.root1,
            root2=self.root2,
            num_tr=self.num_tr,
            eeg_channels=self.eeg_channels,
            eeg_tr_length=self.eeg_tr_length,
            fmri_num_voxels=self.fmri_num_voxels,
            hrf_delay_tr=self.hrf_delay_tr,
            allowed_subjects=subjects,
            excluded_subjects=excluded_subjects,
            save_index_json=cache_path,
            label_json=label_json,
        )

    @staticmethod
    def _ratio_to_lengths(ratios: List[float], total: int) -> List[int]:
        """Convert float ratios to integer lengths that sum to *total*."""
        s = sum(ratios)
        normed = [r / s for r in ratios]
        lengths = [int(total * r) for r in normed]
        diff = total - sum(lengths)
        for i in range(diff):
            lengths[i % len(lengths)] += 1
        return lengths

    # ---- setup ----

    def setup(self, stage: Optional[str] = None):
        if self.split_mode == "overfit":
            self._setup_overfit(stage)
        elif self.split_mode == "random":
            self._setup_random(stage)
        elif self.split_mode == "loso":
            self._setup_loso(stage)
        else:
            self._setup_subject(stage)

    def _setup_overfit(self, stage: Optional[str] = None):
        """Overfit mode: train = val = test = full dataset (sanity check)."""
        if not hasattr(self, "_full_dataset"):
            self._full_dataset = self._make_dataset(None, "full")
        logger.info(f"[OVERFIT] train = val = test = full dataset  ({len(self._full_dataset)} samples)")
        if stage == "fit" or stage is None:
            self.train_dataset = self._full_dataset
            self.val_dataset = self._full_dataset
        if stage == "test" or stage is None:
            self.test_dataset = self._full_dataset

    def _setup_random(self, stage: Optional[str] = None):
        """Build ONE full dataset (all subjects), then ``random_split``."""
        from torch.utils.data import random_split

        if not hasattr(self, "_full_dataset"):
            self._full_dataset = self._make_dataset(None, "full")

        N = len(self._full_dataset)
        lengths = self._ratio_to_lengths(self.split_ratios, N)
        gen = torch.Generator().manual_seed(self.split_seed)
        splits = random_split(self._full_dataset, lengths, generator=gen)

        logger.info(
            f"NATVIEW random split (seed={self.split_seed}): "
            f"total={N}  train={lengths[0]}  val={lengths[1]}  test={lengths[2]}"
        )

        if stage == "fit" or stage is None:
            self.train_dataset = splits[0]
            self.val_dataset = splits[1]
        if stage == "test" or stage is None:
            self.test_dataset = splits[2]

    def _setup_loso(self, stage: Optional[str] = None):
        """Leave-One-Subject-Out split.

        - train: all subjects except ``self.test_subject``
        - val:   ``loso_val_ratio`` fraction of ``test_subject``'s samples
        - test:  remaining ``(1 - loso_val_ratio)`` of ``test_subject``'s samples
        """
        from torch.utils.data import random_split

        if self.test_subject is None:
            raise ValueError(
                "split_mode='loso' requires test_subject to be set. "
                "Pass data.test_subject=<subject_id> or set it in the data config."
            )

        if not hasattr(self, "_loso_train_dataset"):
            self._loso_train_dataset = self._make_dataset(
                subjects=None,
                split_name=f"loso_train_excl_{self.test_subject}",
                excluded_subjects=[self.test_subject],
            )

        if not hasattr(self, "_loso_held_out_dataset"):
            self._loso_held_out_dataset = self._make_dataset(
                subjects=[self.test_subject],
                split_name=f"loso_heldout_{self.test_subject}",
            )

        N = len(self._loso_held_out_dataset)
        n_val = max(1, int(round(N * self.loso_val_ratio)))
        n_test = N - n_val
        gen = torch.Generator().manual_seed(self.split_seed)
        val_ds, test_ds = random_split(
            self._loso_held_out_dataset, [n_val, n_test], generator=gen
        )

        logger.info(
            f"NATVIEW LOSO split (test_subject={self.test_subject}, seed={self.split_seed}): "
            f"train={len(self._loso_train_dataset)}  "
            f"val={n_val}  test={n_test}  (from {N} held-out samples)"
        )

        if stage == "fit" or stage is None:
            self.train_dataset = self._loso_train_dataset
            self.val_dataset = val_ds
        if stage == "test" or stage is None:
            self.test_dataset = test_ds

    def _setup_subject(self, stage: Optional[str] = None):
        """Legacy: one dataset per subject list."""
        if stage == "fit" or stage is None:
            self.train_dataset = self._make_dataset(self.train_subjects, "train")
            self.val_dataset = self._make_dataset(self.val_subjects, "val")
        if stage == "test" or stage is None:
            self.test_dataset = self._make_dataset(self.test_subjects, "test")

    # ---- dataloaders ----

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers and self.num_workers > 0,
            drop_last=self.drop_last,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers and self.num_workers > 0,
            drop_last=False,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers and self.num_workers > 0,
            drop_last=False,
        )


# ===========================================================================
#  Quick verification
# ===========================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    print("=" * 70)
    print("  NATVIEW_EEGFMRI DataModule  —  standalone verification")
    print("=" * 70)

    ROOT1 = "/path/to/NATVIEW_EEGFMRI/segment_data"
    EEG_CH   = 60
    EEG_TRL  = 1500
    FMRI_V   = 10163  # Visual ROI (was 271633)
    HRF_TR   = 2      # 4s HRF / 2.1s TR ≈ 2 TRs

    # ---------- 1. Dataset-level check ----------
    print(f"\n[Dataset] root1 = {ROOT1}  hrf_delay_tr = {HRF_TR}")
    ds = CineBrainEEGfMRIDataset(
        root1=ROOT1,
        num_tr=5,
        eeg_channels=EEG_CH,
        eeg_tr_length=EEG_TRL,
        fmri_num_voxels=FMRI_V,
        hrf_delay_tr=HRF_TR,
    )
    print(f"  len(dataset) = {len(ds)}")

    for i in range(3):
        sample = ds[i]
        print(f"\n  --- sample[{i}] ---")
        for k, v in sample.items():
            if isinstance(v, torch.Tensor):
                print(
                    f"    {k:12s}  shape={str(v.shape):24s}  dtype={v.dtype}  "
                    f"min={v.min().item():.4f}  max={v.max().item():.4f}  mean={v.mean().item():.4f}"
                )
            else:
                print(f"    {k:12s}  = {v}")

    vid_set, sub_set = set(), set()
    for i in range(3):
        entry = ds._index[i]
        vid_set.add(entry.video_id)
        sub_set.add(entry.subject_id)
    print(f"\n  unique video_ids  : {len(vid_set)}  (examples: {sorted(vid_set)[:5]})")
    print(f"  unique subject_ids: {len(sub_set)}  (all: {sorted(sub_set)})")

    # ---------- 2. DataModule-level check ----------
    print("\n" + "-" * 70)
    print("[DataModule] random split  (0.6 / 0.2 / 0.2)")
    dm = NATVIEWEEGfMRIDataModule(
        root1=ROOT1,
        num_tr=5,
        eeg_channels=EEG_CH,
        eeg_tr_length=EEG_TRL,
        fmri_num_voxels=FMRI_V,
        hrf_delay_tr=HRF_TR,
        split_mode="random",
        split_ratios=[0.6, 0.2, 0.2],
        batch_size=4,
        num_workers=0,
        persistent_workers=False,
    )
    dm.setup()
    print(f"  train={len(dm.train_dataset)}  val={len(dm.val_dataset)}  test={len(dm.test_dataset)}")

    loader = dm.train_dataloader()
    batch = next(iter(loader))
    print("\n  --- first train batch ---")
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            print(f"    {k:12s}  shape={str(v.shape):30s}  dtype={v.dtype}")
        elif isinstance(v, (list, tuple)):
            print(f"    {k:12s}  len={len(v)}  examples={v[:3]}")
        else:
            print(f"    {k:12s}  = {v}")

    print("\n✓ NATVIEW_EEGFMRI verification done.")
