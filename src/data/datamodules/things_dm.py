"""
THINGS Unified DataModule.

Loads EEG (63ch × 101tp) and/or fMRI (211339 voxels) paired with
pre-extracted image features (omni/clip/imagebind).

Supports three modality modes:
  - "eeg":  batch = {video, eeg}
  - "fmri": batch = {video, fmri}
  - "both": batch = {video, eeg, fmri}  (matched by stimulus image,
            EEG and fMRI come from *different* subjects)

Returns batch dict compatible with BrainBindModule:
  video: [B, feature_dim]        (omni=2048, clip=1024, ib=1024)
  eeg:   [B, 63, 101]            (channels, timepoints)
  fmri:  [B, 1, 211339]          (1 TR, voxels)  — reshaped for S4AE/DualTransformer
"""

from __future__ import annotations

import csv
import json
import logging
import os
import pickle
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pytorch_lightning import LightningDataModule

logger = logging.getLogger(__name__)


# ======================================================================
#  Helper functions
# ======================================================================


def _load_npy_safe(path: str, mmap_mode: str | None = None) -> Optional[np.ndarray]:
    """Load .npy file safely. Returns None on failure."""
    try:
        return np.load(path, mmap_mode=mmap_mode)
    except Exception:
        return None


def _image_base_from_stimulus(stim: str) -> str:
    """Extract image_base from fMRI stimulus name.
    e.g. 'dog_12s.jpg' → 'dog_12s'
    """
    return stim.rsplit(".", 1)[0] if "." in stim else stim


def _concept_from_image_base(image_base: str) -> str:
    """Extract concept name from image_base.
    e.g. 'carousel_11s' → 'carousel'
    """
    parts = image_base.split("_")
    return "_".join(parts[:-1]) if len(parts) > 1 else image_base


def _scan_feature_paths(feature_dir: str, feature_source: str) -> Dict[str, str]:
    """Scan feature_dir/{feature_source}/ and build {image_base: path} map."""
    root = os.path.join(feature_dir, feature_source)
    feat_map: Dict[str, str] = {}
    if not os.path.isdir(root):
        return feat_map
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if fname.endswith(".npy"):
                base = fname.rsplit(".", 1)[0]
                feat_map[base] = os.path.join(dirpath, fname)
    return feat_map


# ======================================================================
#  ThingsDataset
# ======================================================================


class ThingsDataset(Dataset):
    """Unified THINGS dataset returning {video, eeg, fmri} dicts.

    Parameters
    ----------
    modality : str
        "eeg", "fmri", or "both".
    eeg_dir : str
        Path to ``epochs_npy/`` containing per-subject EEG files.
    fmri_dir : str
        Path to ``trial_betas/`` containing per-subject fMRI npy files.
    fmri_metadata_dir : str
        Path to ``preprocessed/betas_csv/`` with StimulusMetadata CSVs.
    feature_dir : str
        Path to ``image_feature/`` root.
    feature_source : str
        "omni", "clip", or "imagebind".
    eeg_subjects : list[str]
        List of EEG subject IDs, e.g. ["sub-01", ..., "sub-50"].
    fmri_subjects : list[str]
        List of fMRI subject IDs, e.g. ["sub-01", "sub-02", "sub-03"].
    eeg_channels : int
        Number of EEG channels to keep (first N).
    fmri_num_voxels : int
        Target fMRI voxel dimension (pad/crop).
    normalize_eeg : bool
        Whether to z-score EEG per-channel.
    normalize_fmri : bool
        Whether to z-score fMRI.
    """

    def __init__(
        self,
        modality: str = "eeg",
        eeg_dir: Optional[str] = None,
        fmri_dir: Optional[str] = None,
        fmri_metadata_dir: Optional[str] = None,
        feature_dir: Optional[str] = None,
        feature_source: str = "omni",
        eeg_subjects: Optional[List[str]] = None,
        fmri_subjects: Optional[List[str]] = None,
        eeg_channels: int = 63,
        fmri_num_voxels: int = 211339,
        normalize_eeg: bool = True,
        normalize_fmri: bool = True,
        label_json: Optional[str] = None,
    ):
        super().__init__()
        self.modality = modality.lower()
        self.eeg_dir = eeg_dir
        self.fmri_dir = fmri_dir
        self.fmri_metadata_dir = fmri_metadata_dir
        self.feature_dir = feature_dir
        self.feature_source = feature_source
        self.eeg_subjects = eeg_subjects or []
        self.fmri_subjects = fmri_subjects or []
        self.eeg_channels = eeg_channels
        self.fmri_num_voxels = fmri_num_voxels
        self.normalize_eeg = normalize_eeg
        self.normalize_fmri = normalize_fmri

        # Feature path index
        self._feat_map: Dict[str, str] = {}
        if feature_dir and feature_source:
            logger.info(f"Scanning feature paths: {feature_source}")
            self._feat_map = _scan_feature_paths(feature_dir, feature_source)
            logger.info(f"  Found {len(self._feat_map)} feature files")

        # Build sample index
        self.samples: List[Dict[str, Any]] = []
        self._build_samples()

        # ── Build global image_base → integer label mapping ──
        unique_vids = sorted(set(s["image_base"] for s in self.samples))
        self._vid2label: Dict[str, int] = {vid: i for i, vid in enumerate(unique_vids)}
        self._label2vid: List[str] = unique_vids
        logger.info(f"ThingsDataset: {len(self.samples)} samples, mode={self.modality}, " f"{len(unique_vids)} unique stimuli")

        # Save label mapping JSON
        if label_json:
            self._save_label_json(label_json)

    def _save_label_json(self, path: str) -> None:
        """Save image_base ↔ integer label mapping as JSON."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "dataset": "things",
            "modality": self.modality,
            "num_labels": len(self._vid2label),
            "video_id_to_label": self._vid2label,
            "label_to_video_id": self._label2vid,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved label mapping → {path} ({len(self._vid2label)} labels)")

    # ------------------------------------------------------------------
    #  Index building
    # ------------------------------------------------------------------

    def _build_eeg_index(self) -> Dict[str, List[Dict]]:
        """Build {image_base: [eeg_trial_info, ...]} from per-subject CSVs."""
        eeg_by_image: Dict[str, List[Dict]] = {}
        if not self.eeg_dir:
            return eeg_by_image

        for sub in self.eeg_subjects:
            sub_dir = os.path.join(self.eeg_dir, sub)
            if not os.path.isdir(sub_dir):
                continue
            # Find all CSV files
            for root, _, files in os.walk(sub_dir):
                for f in files:
                    if f.endswith("_eeg_imageid_pairs.csv"):
                        self._parse_eeg_csv(os.path.join(root, f), sub, eeg_by_image)
        return eeg_by_image

    def _parse_eeg_csv(self, csv_path: str, subject: str, eeg_by_image: Dict[str, List[Dict]]) -> None:
        """Parse a single EEG CSV and populate eeg_by_image."""
        try:
            with open(csv_path, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    subj = row.get("subj", subject)
                    image_base = row.get("image_base", "")
                    eeg_npy = row.get("eeg_npy", "")
                    if not image_base or not eeg_npy:
                        continue
                    # Resolve path
                    if not os.path.isabs(eeg_npy):
                        eeg_path = os.path.join(self.eeg_dir, subj, os.path.basename(eeg_npy))
                    else:
                        eeg_path = eeg_npy

                    trial = {
                        "subject": subj,
                        "eeg_path": eeg_path,
                        "image_base": image_base,
                    }
                    eeg_by_image.setdefault(image_base, []).append(trial)
        except Exception as e:
            logger.warning(f"Error parsing EEG CSV {csv_path}: {e}")

    def _build_fmri_index(self) -> Dict[str, List[Dict]]:
        """Build {image_base: [fmri_trial_info, ...]} from fMRI metadata."""
        fmri_by_image: Dict[str, List[Dict]] = {}
        if not self.fmri_dir or not self.fmri_metadata_dir:
            return fmri_by_image

        for sub in self.fmri_subjects:
            csv_path = os.path.join(self.fmri_metadata_dir, f"{sub}_StimulusMetadata.csv")
            if not os.path.isfile(csv_path):
                logger.warning(f"fMRI metadata not found: {csv_path}")
                continue
            sub_fmri_dir = os.path.join(self.fmri_dir, sub)
            if not os.path.isdir(sub_fmri_dir):
                continue
            self._parse_fmri_csv(csv_path, sub, sub_fmri_dir, fmri_by_image)
        return fmri_by_image

    def _parse_fmri_csv(self, csv_path: str, subject: str, sub_fmri_dir: str, fmri_by_image: Dict[str, List[Dict]]) -> None:
        """Parse fMRI StimulusMetadata CSV."""
        try:
            with open(csv_path, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    trial_type = row["trial_type"]
                    sess = int(row["session"])
                    run = int(row["run"])
                    trial_id = int(row["trial_id"])
                    stimulus = row["stimulus"]
                    image_base = _image_base_from_stimulus(stimulus)

                    # Construct fMRI npy path
                    stim_base = stimulus.rsplit(".", 1)[0]
                    fmri_file = f"{subject}_sess-{sess}_run-{run}_" f"trial-{trial_id:05d}_{trial_type}_{stim_base}.npy"
                    fmri_path = os.path.join(sub_fmri_dir, fmri_file)
                    if not os.path.isfile(fmri_path):
                        continue

                    trial = {
                        "subject": subject,
                        "fmri_path": fmri_path,
                        "image_base": image_base,
                        "trial_type": trial_type,
                    }
                    fmri_by_image.setdefault(image_base, []).append(trial)
        except Exception as e:
            logger.warning(f"Error parsing fMRI CSV {csv_path}: {e}")

    def _build_samples(self) -> None:
        """Build the final sample list depending on modality mode."""
        need_eeg = self.modality in ("eeg", "both")
        need_fmri = self.modality in ("fmri", "both")

        eeg_by_image = self._build_eeg_index() if need_eeg else {}
        fmri_by_image = self._build_fmri_index() if need_fmri else {}

        if self.modality == "eeg":
            for ib, trials in eeg_by_image.items():
                if ib not in self._feat_map:
                    continue
                for t in trials:
                    self.samples.append(
                        {
                            "image_base": ib,
                            "eeg_path": t["eeg_path"],
                            "eeg_subject": t["subject"],
                            "feat_path": self._feat_map[ib],
                        }
                    )

        elif self.modality == "fmri":
            for ib, trials in fmri_by_image.items():
                if ib not in self._feat_map:
                    continue
                for t in trials:
                    self.samples.append(
                        {
                            "image_base": ib,
                            "fmri_path": t["fmri_path"],
                            "fmri_subject": t["subject"],
                            "feat_path": self._feat_map[ib],
                        }
                    )

        elif self.modality == "both":
            # Match by image_base — EEG and fMRI from different subjects
            common = set(eeg_by_image) & set(fmri_by_image) & set(self._feat_map)
            logger.info(
                f"'both' mode: {len(common)} common images "
                f"(EEG images: {len(eeg_by_image)}, "
                f"fMRI images: {len(fmri_by_image)})"
            )
            for ib in sorted(common):
                eeg_trials = eeg_by_image[ib]
                fmri_trials = fmri_by_image[ib]
                # Cross-product pairs — limit to ≤3 per modality so each
                # image contributes up to 9 samples, giving SupCon the
                # multiple same-stimulus samples it needs per batch.
                # ([:1]×[:1] would give 1 sample/image → zero SupCon positives)
                for et in eeg_trials[:3]:
                    for ft in fmri_trials[:3]:
                        self.samples.append(
                            {
                                "image_base": ib,
                                "eeg_path": et["eeg_path"],
                                "eeg_subject": et["subject"],
                                "fmri_path": ft["fmri_path"],
                                "fmri_subject": ft["subject"],
                                "feat_path": self._feat_map[ib],
                            }
                        )

    # ------------------------------------------------------------------
    #  Loading helpers
    # ------------------------------------------------------------------

    def _load_eeg(self, path: str) -> torch.Tensor:
        """Load EEG [C, T] and ensure shape [eeg_channels, 101]."""
        arr = _load_npy_safe(path)
        if arr is None:
            return torch.zeros(self.eeg_channels, 101)
        arr = np.array(arr, dtype=np.float32)
        # Trim channels
        if arr.shape[0] > self.eeg_channels:
            arr = arr[: self.eeg_channels, :]
        elif arr.shape[0] < self.eeg_channels:
            pad = np.zeros((self.eeg_channels - arr.shape[0], arr.shape[1]), dtype=np.float32)
            arr = np.concatenate([arr, pad], axis=0)
        # Z-score per channel
        if self.normalize_eeg:
            mean = arr.mean(axis=-1, keepdims=True)
            std = arr.std(axis=-1, keepdims=True) + 1e-8
            arr = (arr - mean) / std
        return torch.from_numpy(arr)

    def _load_fmri(self, path: str) -> torch.Tensor:
        """Load fMRI [V] → [1, fmri_num_voxels]."""
        arr = _load_npy_safe(path)
        if arr is None:
            return torch.zeros(1, self.fmri_num_voxels)
        arr = np.array(arr, dtype=np.float32).ravel()
        # Pad or crop to target voxels
        if arr.shape[0] < self.fmri_num_voxels:
            pad = np.zeros(self.fmri_num_voxels - arr.shape[0], dtype=np.float32)
            arr = np.concatenate([arr, pad])
        elif arr.shape[0] > self.fmri_num_voxels:
            arr = arr[: self.fmri_num_voxels]
        # Z-score
        if self.normalize_fmri:
            m = arr.mean()
            s = arr.std() + 1e-8
            arr = (arr - m) / s
        # Reshape to [1, V] for S4AE (C_in=1) / DualTransformer (seq_len=1)
        arr = arr.reshape(1, -1)
        return torch.from_numpy(arr)

    def _load_feature(self, path: str) -> torch.Tensor:
        """Load image feature [D]."""
        arr = _load_npy_safe(path)
        if arr is None:
            return torch.zeros(2048)  # fallback
        return torch.from_numpy(np.array(arr, dtype=np.float32).ravel())

    # ------------------------------------------------------------------
    #  Dataset API
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        out: Dict[str, Any] = {}

        # Image features → "video" key (matches CineBrain convention)
        out["video"] = self._load_feature(s["feat_path"])

        if "eeg_path" in s:
            out["eeg"] = self._load_eeg(s["eeg_path"])

        if "fmri_path" in s:
            out["fmri"] = self._load_fmri(s["fmri_path"])

        out["video_id"] = s["image_base"]
        out["subject_id"] = s.get("eeg_subject", s.get("fmri_subject", ""))
        out["stim_label"] = self._vid2label[s["image_base"]]

        return out


# ======================================================================
#  ThingsDataModule  (Hydra-instantiable LightningDataModule)
# ======================================================================


class ThingsDataModule(LightningDataModule):
    """LightningDataModule for THINGS dataset.

    Split strategy:
      - ``random``: pool all samples, ``random_split`` with ``split_ratios``.
      - ``trial_type``: use fMRI trial_type (train/test) for fMRI split;
        random split for EEG.
    """

    def __init__(
        self,
        modality: str = "eeg",
        # ---- data paths ----
        eeg_dir: Optional[str] = None,
        fmri_dir: Optional[str] = None,
        fmri_metadata_dir: Optional[str] = None,
        feature_dir: Optional[str] = None,
        feature_source: str = "omni",
        # ---- subjects ----
        eeg_subjects: Optional[List[str]] = None,
        fmri_subjects: Optional[List[str]] = None,
        # ---- shape params ----
        eeg_channels: int = 63,
        eeg_timepoints: int = 101,
        fmri_num_voxels: int = 211339,
        num_tr: int = 1,
        # ---- normalization ----
        normalize_eeg: bool = True,
        normalize_fmri: bool = True,
        # ---- split config ----
        split_mode: str = "random",
        split_ratios: Optional[List[float]] = None,
        split_seed: int = 42,
        # ---- label mapping cache ----
        cache_dir: Optional[str] = None,
        # ---- loader config ----
        batch_size: int = 64,
        num_workers: int = 4,
        pin_memory: bool = True,
        persistent_workers: bool = True,
        drop_last: bool = True,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.modality = modality
        self.eeg_dir = eeg_dir
        self.fmri_dir = fmri_dir
        self.fmri_metadata_dir = fmri_metadata_dir
        self.feature_dir = feature_dir
        self.feature_source = feature_source
        self.eeg_subjects = eeg_subjects or []
        self.fmri_subjects = fmri_subjects or []
        self.eeg_channels = eeg_channels
        self.eeg_timepoints = eeg_timepoints
        self.fmri_num_voxels = fmri_num_voxels
        self.num_tr = num_tr
        self.normalize_eeg = normalize_eeg
        self.normalize_fmri = normalize_fmri
        self.split_mode = split_mode
        self.split_ratios = list(split_ratios or [0.8, 0.1, 0.1])
        self.split_seed = split_seed
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers
        self.drop_last = drop_last

    def _make_dataset(self) -> ThingsDataset:
        label_json = None
        if self.cache_dir is not None:
            os.makedirs(self.cache_dir, exist_ok=True)
            label_json = os.path.join(self.cache_dir, f"things_{self.modality}_video_ids.json")

        return ThingsDataset(
            modality=self.modality,
            eeg_dir=self.eeg_dir,
            fmri_dir=self.fmri_dir,
            fmri_metadata_dir=self.fmri_metadata_dir,
            feature_dir=self.feature_dir,
            feature_source=self.feature_source,
            eeg_subjects=self.eeg_subjects,
            fmri_subjects=self.fmri_subjects,
            eeg_channels=self.eeg_channels,
            fmri_num_voxels=self.fmri_num_voxels,
            normalize_eeg=self.normalize_eeg,
            normalize_fmri=self.normalize_fmri,
            label_json=label_json,
        )

    @staticmethod
    def _ratio_to_lengths(ratios: List[float], total: int) -> List[int]:
        s = sum(ratios)
        normed = [r / s for r in ratios]
        lengths = [int(total * r) for r in normed]
        diff = total - sum(lengths)
        for i in range(diff):
            lengths[i % len(lengths)] += 1
        return lengths

    def setup(self, stage: Optional[str] = None):
        if not hasattr(self, "_full_dataset"):
            self._full_dataset = self._make_dataset()

        # Overfit mode: train = val = test = full dataset
        if self.split_mode == "overfit":
            logger.info(f"[OVERFIT] train = val = test = full dataset  ({len(self._full_dataset)} samples)")
            if stage == "fit" or stage is None:
                self.train_dataset = self._full_dataset
                self.val_dataset = self._full_dataset
            if stage == "test" or stage is None:
                self.test_dataset = self._full_dataset
            return

        from torch.utils.data import random_split

        N = len(self._full_dataset)
        lengths = self._ratio_to_lengths(self.split_ratios, N)
        gen = torch.Generator().manual_seed(self.split_seed)
        splits = random_split(self._full_dataset, lengths, generator=gen)

        logger.info(
            f"THINGS split (seed={self.split_seed}): " f"total={N}  train={lengths[0]}  val={lengths[1]}  test={lengths[2]}"
        )

        if stage == "fit" or stage is None:
            self.train_dataset = splits[0]
            self.val_dataset = splits[1]
        if stage == "test" or stage is None:
            self.test_dataset = splits[2]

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
    print("  THINGS DataModule  —  standalone verification")
    print("=" * 70)

    EEG_DIR = "/path/to/things/things-eeg/epochs_npy"
    FMRI_DIR = "/path/to/things/things-fmri/trial_betas"
    FMRI_META = "/path/to/things/things-fmri/preprocessed/betas_csv"
    FEATURE_DIR = "/path/to/things/image_feature"
    FEAT_SRC = "omni"
    EEG_SUBS = [f"sub-{i:02d}" for i in range(1, 4)]  # small subset for speed
    FMRI_SUBS = ["sub-01", "sub-02", "sub-03"]

    for mode in ("eeg", "fmri", "both"):
        print(f"\n{'=' * 70}")
        print(f"  modality = {mode!r}")
        print("=" * 70)

        # ---------- 1. Dataset-level check ----------
        ds = ThingsDataset(
            modality=mode,
            eeg_dir=EEG_DIR,
            fmri_dir=FMRI_DIR,
            fmri_metadata_dir=FMRI_META,
            feature_dir=FEATURE_DIR,
            feature_source=FEAT_SRC,
            eeg_subjects=EEG_SUBS,
            fmri_subjects=FMRI_SUBS,
            eeg_channels=63,
            fmri_num_voxels=211339,
        )
        print(f"  len(dataset) = {len(ds)}")
        if len(ds) == 0:
            print("  ⚠ empty dataset — skipping")
            continue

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

        # Unique video_ids / subject_ids
        vids = {s["image_base"] for s in ds.samples}
        subs = {s.get("eeg_subject", s.get("fmri_subject", "")) for s in ds.samples}
        print(f"\n  unique image_bases : {len(vids)}  (examples: {sorted(vids)[:5]})")
        print(f"  unique subject_ids : {len(subs)}  (all: {sorted(subs)})")

        # ---------- 2. DataModule-level check ----------
        print(f"\n  [DataModule] random split (0.8/0.1/0.1)")
        dm = ThingsDataModule(
            modality=mode,
            eeg_dir=EEG_DIR,
            fmri_dir=FMRI_DIR,
            fmri_metadata_dir=FMRI_META,
            feature_dir=FEATURE_DIR,
            feature_source=FEAT_SRC,
            eeg_subjects=EEG_SUBS,
            fmri_subjects=FMRI_SUBS,
            eeg_channels=63,
            fmri_num_voxels=211339,
            split_mode="random",
            split_ratios=[0.8, 0.1, 0.1],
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

    print("\n✓ THINGS verification done.")
