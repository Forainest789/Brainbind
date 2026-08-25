"""
CineBrain DataModule.

Wraps CineBrainEEGfMRIDataset (from BRIANBIND/brdatasets/eegfmridataset.py)
as a LightningDataModule so it can be instantiated by Hydra and used with
pytorch_lightning.Trainer.

JSON format (segment_*.json):
    {
        "season": 7, "episode": 1, "segment_idx": 0,
        "text": "...",
        "text_feat": ".../text/000000.npy",
        "video": ".../video/000000.npy",
        "video_clip_path": ".../clips/000000.mp4",
        "subjects": [
            {"subject": "sub-0001", "eeg_tr": [...], "fmri_tr": [...]},
            ...
        ]
    }

Each sample = (video_segment, subject) pair → {"video", "eeg", "fmri", "video_id", "subject_id"}.
"""

import os
import re
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pytorch_lightning import LightningDataModule

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper functions (ported from eegfmridataset.py)
# ---------------------------------------------------------------------------


def _find_segment_jsons(root: str) -> Dict[str, str]:
    """Recursively find all segment_*.json under *root*.

    Returns ``{relative_path: absolute_path}``.
    """
    root = os.path.abspath(root)
    mapping: Dict[str, str] = {}
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if fname.startswith("segment_") and fname.endswith(".json"):
                abs_path = os.path.join(dirpath, fname)
                rel_path = os.path.relpath(abs_path, root)
                mapping[rel_path] = abs_path
    return mapping


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _safe_join(base_json_path: str, path: str) -> str:
    """Resolve *path* relative to the directory containing *base_json_path*."""
    if path.startswith("data/CineBrain/"):
        return path
    if os.path.isabs(path):
        if os.path.exists(path):
            return path
        # ponytail: CineBrain is the portable anchor in legacy absolute paths;
        # add cache root metadata if another on-disk layout must be supported.
        current_root = next(
            (
                parent.parent
                for parent in Path(base_json_path).resolve().parents
                if parent.name in {"processd_data", "processd_cog", "processd_data_ib"}
            ),
            None,
        )
        old_parts = Path(path).parts
        anchor = next(
            (index for index, part in enumerate(old_parts) if part.casefold() == "cinebrain"),
            None,
        )
        if current_root is not None and anchor is not None:
            candidate = current_root.joinpath(*old_parts[anchor + 1 :])
            if candidate.exists():
                return str(candidate)
        return path
    base_dir = os.path.dirname(base_json_path)
    return os.path.abspath(os.path.join(base_dir, path))


def _load_array(path: str) -> torch.Tensor:
    """Load a ``.pt``, ``.pth``, or ``.npy`` file as a float tensor.

    If *path* is a directory, the first supported file inside is loaded.
    """
    if os.path.isdir(path):
        for fname in sorted(os.listdir(path)):
            fpath = os.path.join(path, fname)
            if os.path.isfile(fpath):
                ext = os.path.splitext(fname)[1].lower()
                if ext in (".pt", ".pth", ".npy"):
                    path = fpath
                    break
        else:
            raise ValueError(f"No .pt/.pth/.npy file found in directory: {path}")

    ext = os.path.splitext(path)[1].lower()
    if ext in (".pt", ".pth"):
        arr = torch.load(path, map_location="cpu")
        if not isinstance(arr, torch.Tensor):
            arr = torch.as_tensor(arr)
        return arr.float()
    elif ext == ".npy":
        arr = np.load(path)
        return torch.from_numpy(arr).float()
    else:
        raise ValueError(f"Unsupported feature file extension: {ext} ({path})")


def _ensure_eeg_tr_shape(tr: torch.Tensor, eeg_channels: int, eeg_tr_length: int) -> torch.Tensor:
    """Reshape / pad / truncate a single EEG TR to ``[eeg_channels, eeg_tr_length]``."""
    if tr.dim() == 1:
        if tr.numel() % eeg_channels != 0:
            raise ValueError(f"EEG TR tensor has 1D shape {tr.shape}, cannot reshape to [{eeg_channels}, -1].")
        tr = tr.view(eeg_channels, -1)
    elif tr.dim() == 2:
        if tr.shape[0] != eeg_channels and tr.shape[1] == eeg_channels:
            tr = tr.transpose(0, 1)
    else:
        raise ValueError(f"EEG TR tensor must be 1D or 2D, got shape {tr.shape}")

    c = tr.shape[0]
    if c > eeg_channels:
        tr = tr[:eeg_channels, :]
    elif c < eeg_channels:
        pad = torch.zeros(eeg_channels - c, tr.shape[1], dtype=tr.dtype)
        tr = torch.cat([tr, pad], dim=0)

    t = tr.shape[1]
    if t == eeg_tr_length:
        return tr
    elif t > eeg_tr_length:
        return tr[:, :eeg_tr_length]
    else:
        pad = torch.zeros(eeg_channels, eeg_tr_length - t, dtype=tr.dtype)
        return torch.cat([tr, pad], dim=1)


def _ensure_fmri_tr_shape(tr: torch.Tensor, fmri_num_voxels: int) -> torch.Tensor:
    """Flatten and pad / truncate a single fMRI TR to ``[fmri_num_voxels]``."""
    tr = tr.view(-1)
    n = tr.numel()
    if n == fmri_num_voxels:
        return tr
    elif n > fmri_num_voxels:
        return tr[:fmri_num_voxels]
    else:
        pad = torch.zeros(fmri_num_voxels - n, dtype=tr.dtype)
        return torch.cat([tr, pad], dim=0)


def _episode_key(video_id: str) -> str:
    """CineBrain ``video_id`` ``"S07E01_seg000"`` -> episode ``"S07E01"``.

    Strips the trailing ``_seg<idx>`` so all segments of one episode group
    together for episode-disjoint splitting. Falls back to the full id when no
    segment suffix is present.
    """
    import re

    return re.sub(r"_seg\d+$", "", video_id)


def _infer_video_id(json_data: Dict[str, Any], rel_path: str) -> str:
    if "video_id" in json_data:
        return str(json_data["video_id"])
    season = json_data.get("season")
    episode = json_data.get("episode")
    seg_idx = json_data.get("segment_idx")
    if season is not None and episode is not None and seg_idx is not None:
        return f"S{int(season):02d}E{int(episode):02d}_seg{int(seg_idx):03d}"
    return rel_path.replace(os.sep, "_").replace(".json", "")


def _is_npy_or_dir_with_npy(abs_path: str) -> bool:
    if os.path.isdir(abs_path):
        for fn in sorted(os.listdir(abs_path)):
            p = os.path.join(abs_path, fn)
            if os.path.isfile(p) and os.path.splitext(fn)[1].lower() == ".npy":
                return True
        return False
    return os.path.isfile(abs_path) and os.path.splitext(abs_path)[1].lower() == ".npy"


def _shift_fmri_tr_path(path: str, offset: int) -> str:
    """Shift the TR index in an fMRI path by *offset* TRs.

    Example:  ``tr_0003_fmri.npy`` with offset=2 → ``tr_0005_fmri.npy``.
    """
    dirname = os.path.dirname(path)
    basename = os.path.basename(path)
    m = re.search(r'tr_(\d+)', basename)
    if m is None:
        return path  # cannot parse, return as-is
    old_tr = int(m.group(1))
    new_tr = old_tr + offset
    new_basename = basename[:m.start()] + f'tr_{new_tr:04d}' + basename[m.end():]
    return os.path.join(dirname, new_basename)


# ---------------------------------------------------------------------------
# Index entry
# ---------------------------------------------------------------------------


@dataclass
class SampleIndexEntry:
    video_id: str
    subject_id: str
    json_rel_path: str
    json_path_root1: str
    json_path_root2: Optional[str]
    video_feat_path1: str
    video_feat_path2: Optional[str]
    eeg_tr_paths: List[str]
    fmri_tr_paths: List[str]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class CineBrainEEGfMRIDataset(Dataset):
    """CineBrain dataset that loads per-TR EEG/fMRI + video features from
    ``segment_*.json`` files.

    Each sample returns::

        {
            "video": Tensor,      # [D]  (or [2D] when root2 is set)
            "eeg":   Tensor,      # [eeg_channels, num_tr * eeg_tr_length]
            "fmri":  Tensor,      # [num_tr, fmri_num_voxels]
            "video_id":   str,
            "subject_id": str,
        }
    """

    def __init__(
        self,
        root1: str,
        root2: Optional[str] = None,
        num_tr: int = 5,
        eeg_channels: int = 64,
        eeg_tr_length: int = 800,
        fmri_num_voxels: int = 18926,
        hrf_delay_tr: int = 0,
        allowed_subjects: Optional[List[str]] = None,
        excluded_subjects: Optional[List[str]] = None,
        save_index_json: Optional[str] = None,
        label_json: Optional[str] = None,
        split_part: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.root1 = os.path.abspath(root1)
        self.root2 = os.path.abspath(root2) if root2 is not None else None
        self.num_tr = num_tr
        self.eeg_channels = eeg_channels
        self.eeg_tr_length = eeg_tr_length
        self.fmri_num_voxels = fmri_num_voxels
        self.hrf_delay_tr = hrf_delay_tr

        # Try loading from cached index first
        loaded_from_cache = False
        cached_index: Optional[List[SampleIndexEntry]] = None
        if save_index_json is not None and os.path.isfile(save_index_json):
            cached_index = self._load_index_from_json(
                save_index_json, root1=self.root1, root2=self.root2
            )
            loaded_from_cache = True

        allowed_set = set(allowed_subjects or [])
        excluded_set = set(excluded_subjects or [])

        # --- discover segment JSONs ---
        map1 = _find_segment_jsons(self.root1)
        if not map1:
            raise RuntimeError(f"No segment_*.json found under root1: {self.root1}")

        if self.root2 is not None:
            map2 = _find_segment_jsons(self.root2)
            if not map2:
                raise RuntimeError(f"No segment_*.json found under root2: {self.root2}")
            common_keys = sorted(set(map1.keys()) & set(map2.keys()))
            if not common_keys:
                raise RuntimeError(
                    "No common segment_*.json found between root1 and root2.\n" f"root1: {self.root1}\nroot2: {self.root2}"
                )
        else:
            common_keys = sorted(map1.keys())
            map2 = {}

        # --- build index ---
        if cached_index is None:
            index = self._build_index(common_keys, map1, map2, allowed_set, excluded_set)
        else:
            index = cached_index

        # --- optional three-way split ---
        if split_part is not None:
            if split_part not in (0, 1, 2):
                raise ValueError(f"split_part must be 0, 1, or 2; got {split_part}")
            N = len(index)
            base = N // 3
            rem = N - base * 3
            sizes = [base + (1 if i < rem else 0) for i in range(3)]
            starts = [0, sizes[0], sizes[0] + sizes[1]]
            s = starts[split_part]
            index = index[s : s + sizes[split_part]]

        self._index = index

        if not loaded_from_cache and save_index_json is not None:
            self._save_index_to_json(save_index_json)

        if not index:
            raise RuntimeError(
                "No valid (video, subject) pairs found. "
                "Check json format, subject filters, and that eeg_tr/fmri_tr are non-empty."
            )

        self.memory_cache: Dict[int, Dict[str, Any]] = {}

        # ── Build global video_id → integer label mapping ──
        unique_vids = sorted(set(e.video_id for e in self._index))
        self._vid2label: Dict[str, int] = {vid: i for i, vid in enumerate(unique_vids)}
        self._label2vid: List[str] = unique_vids
        logger.info(f"CineBrainEEGfMRIDataset: {len(self._index)} samples, " f"{len(unique_vids)} unique stimuli")

        # Save label mapping JSON (for later reuse / inspection)
        if label_json is not None:
            self._save_label_json(label_json)

    # ---- build index from JSON files ----

    def _build_index(
        self,
        common_keys: List[str],
        map1: Dict[str, str],
        map2: Dict[str, str],
        allowed_set: set,
        excluded_set: set,
    ) -> List[SampleIndexEntry]:
        index: List[SampleIndexEntry] = []
        for rel_path in common_keys:
            json_path1 = map1[rel_path]
            json_path2 = map2.get(rel_path)
            video_feat_path2 = None

            data1 = _load_json(json_path1)
            video_id = _infer_video_id(data1, rel_path)

            video_feat_path1 = data1.get("video")
            if video_feat_path1 is None:
                logger.warning(f"Skipping {json_path1}: no 'video' field")
                continue

            subjects = data1.get("subjects", [])
            if not isinstance(subjects, list):
                continue

            if self.root2 is not None and json_path2 is not None:
                data2 = _load_json(json_path2)
                video_feat_path2 = data2.get("video")
                if video_feat_path2 is None:
                    logger.warning(f"Skipping {json_path2}: no 'video' field")
                    continue

            for subj in subjects:
                subject_id = str(subj.get("subject", "")).strip()
                if not subject_id:
                    continue
                if allowed_set and subject_id not in allowed_set:
                    continue
                if excluded_set and subject_id in excluded_set:
                    continue

                eeg_trs = subj.get("eeg_tr", [])
                fmri_trs = subj.get("fmri_tr", [])
                if not eeg_trs or not fmri_trs:
                    continue

                # Apply HRF delay: shift fMRI TR paths forward
                if self.hrf_delay_tr > 0:
                    fmri_trs = [_shift_fmri_tr_path(str(p), self.hrf_delay_tr)
                                for p in fmri_trs]

                # validate paths
                video_abs1 = _safe_join(json_path1, video_feat_path1)
                if not _is_npy_or_dir_with_npy(video_abs1):
                    continue
                if json_path2 is not None and video_feat_path2 is not None:
                    video_abs2 = _safe_join(json_path2, video_feat_path2)
                    if not _is_npy_or_dir_with_npy(video_abs2):
                        continue

                bad = False
                for p in eeg_trs:
                    if not _is_npy_or_dir_with_npy(_safe_join(json_path1, str(p))):
                        bad = True
                        break
                if bad:
                    continue
                for p in fmri_trs:
                    if not _is_npy_or_dir_with_npy(_safe_join(json_path1, str(p))):
                        bad = True
                        break
                if bad:
                    continue

                index.append(
                    SampleIndexEntry(
                        video_id=video_id,
                        subject_id=subject_id,
                        json_rel_path=rel_path,
                        json_path_root1=json_path1,
                        json_path_root2=json_path2,
                        video_feat_path1=str(video_feat_path1),
                        video_feat_path2=str(video_feat_path2) if video_feat_path2 is not None else None,
                        eeg_tr_paths=[str(p) for p in eeg_trs],
                        fmri_tr_paths=[str(p) for p in fmri_trs],
                    )
                )
        return index

    # ---- Dataset interface ----

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if idx in self.memory_cache:
            return self.memory_cache[idx]

        entry = self._index[idx]
        video = self._load_video(entry)
        eeg = self._load_eeg(entry)
        fmri = self._load_fmri(entry)

        sample = {
            "video": video,
            "eeg": eeg,
            "fmri": fmri,
            "video_id": entry.video_id,
            "subject_id": entry.subject_id,
            "stim_label": self._vid2label[entry.video_id],
        }
        self.memory_cache[idx] = sample
        return sample

    # ---- loading helpers ----

    def _load_video(self, entry: SampleIndexEntry) -> torch.Tensor:
        v1 = _load_array(_safe_join(entry.json_path_root1, entry.video_feat_path1)).view(-1)
        if entry.json_path_root2 is None or entry.video_feat_path2 is None:
            return v1
        v2 = _load_array(_safe_join(entry.json_path_root2, entry.video_feat_path2)).view(-1)
        return torch.cat([v1, v2], dim=0)

    def _load_eeg(self, entry: SampleIndexEntry) -> torch.Tensor:
        trs: List[torch.Tensor] = []
        for p in entry.eeg_tr_paths:
            tr = _load_array(_safe_join(entry.json_path_root1, p))
            trs.append(_ensure_eeg_tr_shape(tr, self.eeg_channels, self.eeg_tr_length))

        # pad / truncate to num_tr
        if len(trs) >= self.num_tr:
            trs = trs[: self.num_tr]
        else:
            pad_tr = torch.zeros(self.eeg_channels, self.eeg_tr_length, dtype=trs[0].dtype)
            trs.extend(pad_tr.clone() for _ in range(self.num_tr - len(trs)))

        return torch.cat(trs, dim=1)  # [C, num_tr * T]

    def _load_fmri(self, entry: SampleIndexEntry) -> torch.Tensor:
        trs: List[torch.Tensor] = []
        for p in entry.fmri_tr_paths:
            tr = _load_array(_safe_join(entry.json_path_root1, p))
            trs.append(_ensure_fmri_tr_shape(tr, self.fmri_num_voxels))

        if len(trs) >= self.num_tr:
            trs = trs[: self.num_tr]
        else:
            pad_tr = torch.zeros(self.fmri_num_voxels, dtype=trs[0].dtype)
            trs.extend(pad_tr.clone() for _ in range(self.num_tr - len(trs)))

        return torch.stack(trs, dim=0)  # [num_tr, V]

    # ---- index persistence ----

    @staticmethod
    def _entry_to_dict(e: SampleIndexEntry) -> Dict[str, Any]:
        return {
            "video_id": e.video_id,
            "subject_id": e.subject_id,
            "json_rel_path": e.json_rel_path,
            "json_path_root1": e.json_path_root1,
            "json_path_root2": e.json_path_root2,
            "video_feat_path1": e.video_feat_path1,
            "video_feat_path2": e.video_feat_path2,
            "eeg_tr_paths": list(e.eeg_tr_paths),
            "fmri_tr_paths": list(e.fmri_tr_paths),
        }

    @classmethod
    def _dict_to_entry(cls, d: Dict[str, Any]) -> SampleIndexEntry:
        return SampleIndexEntry(
            video_id=d["video_id"],
            subject_id=d["subject_id"],
            json_rel_path=d["json_rel_path"],
            json_path_root1=d["json_path_root1"],
            json_path_root2=d.get("json_path_root2"),
            video_feat_path1=d["video_feat_path1"],
            video_feat_path2=d.get("video_feat_path2"),
            eeg_tr_paths=list(d["eeg_tr_paths"]),
            fmri_tr_paths=list(d["fmri_tr_paths"]),
        )

    def _save_label_json(self, path: str) -> None:
        """Save video_id ↔ integer label mapping as JSON."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        # Derive dataset name from filename (e.g. "natview_video_ids.json" → "natview")
        dataset_name = os.path.basename(path).replace("_video_ids.json", "")
        payload = {
            "dataset": dataset_name,
            "num_labels": len(self._vid2label),
            "video_id_to_label": self._vid2label,
            "label_to_video_id": self._label2vid,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved label mapping → {path} ({len(self._vid2label)} labels)")

    def _save_index_to_json(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {"index": [self._entry_to_dict(e) for e in self._index]}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        logger.info(f"Saved index to {path} ({len(self._index)} entries)")

    @classmethod
    def _load_index_from_json(
        cls,
        path: str,
        root1: Optional[str] = None,
        root2: Optional[str] = None,
    ) -> List[SampleIndexEntry]:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        entries = [cls._dict_to_entry(d) for d in payload.get("index", [])]
        if root1 is not None:
            for entry in entries:
                entry.json_path_root1 = os.path.join(root1, entry.json_rel_path)
                entry.json_path_root2 = (
                    os.path.join(root2, entry.json_rel_path)
                    if root2 is not None and entry.json_path_root2 is not None
                    else None
                )
        logger.info(f"Loaded index from {path} ({len(entries)} entries)")
        return entries


# ---------------------------------------------------------------------------
# DataModule
# ---------------------------------------------------------------------------


class CineBrainDataModule(LightningDataModule):
    """Lightning DataModule wrapping :class:`CineBrainEEGfMRIDataset`.

    Hydra instantiates this class directly via ``_target_``.

    Split strategy (controlled by ``split_mode``):
        - ``"random"`` (default): build one dataset with ALL subjects, then
          ``torch.utils.data.random_split`` with ratios ``split_ratios``
          (default 0.6/0.2/0.2). Matching BRIANBIND train_brainbind.py.
        - ``"subject"``: legacy mode — use ``train_subjects`` / ``val_subjects``
          / ``test_subjects`` to create per-subject datasets.
        - ``"loso"``: Leave-One-Subject-Out — train on all subjects except
          ``test_subject``; val/test split from ``test_subject``'s data
          using ``loso_val_ratio``.
        - ``"episode"``: episode-disjoint — no episode (season+episode) appears
          in more than one split, removing episode-level leakage from repeated
          characters/scenes/narrative across long-form video segments.
        - ``"overfit"``: train = val = test = full dataset (sanity check).
    """

    def __init__(
        self,
        root1: str,
        root2: Optional[str] = None,
        num_tr: int = 5,
        eeg_channels: int = 64,
        eeg_tr_length: int = 800,
        fmri_num_voxels: int = 18926,
        # ---- split config ----
        split_mode: str = "random",  # "random" | "subject" | "loso" | "overfit"
        split_ratios: Optional[List[float]] = None,  # [train, val, test]
        split_seed: int = 42,
        # Legacy subject-based split (used when split_mode="subject")
        train_subjects: Optional[List[str]] = None,
        val_subjects: Optional[List[str]] = None,
        test_subjects: Optional[List[str]] = None,
        # LOSO-specific (used when split_mode="loso")
        test_subject: Optional[str] = None,        # held-out subject ID
        loso_val_ratio: float = 0.2,               # fraction of held-out data used for val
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
        cache_path = None
        if self.cache_dir is not None:
            os.makedirs(self.cache_dir, exist_ok=True)
            cache_path = os.path.join(self.cache_dir, f"{split_name}_index.json")

        # Label JSON: auto-derive path from cache_dir
        label_json = None
        if self.cache_dir is not None:
            label_json = os.path.join(self.cache_dir, "cinebrain_video_ids.json")

        return CineBrainEEGfMRIDataset(
            root1=self.root1,
            root2=self.root2,
            num_tr=self.num_tr,
            eeg_channels=self.eeg_channels,
            eeg_tr_length=self.eeg_tr_length,
            fmri_num_voxels=self.fmri_num_voxels,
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
        # distribute remainder one-by-one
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
        elif self.split_mode == "episode":
            self._setup_episode(stage)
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
        """Build ONE full dataset (all subjects), then random_split."""
        from torch.utils.data import random_split

        # Build full dataset once (use cache name "full")
        if not hasattr(self, "_full_dataset"):
            self._full_dataset = self._make_dataset(None, "full")

        N = len(self._full_dataset)
        lengths = self._ratio_to_lengths(self.split_ratios, N)
        gen = torch.Generator().manual_seed(self.split_seed)
        splits = random_split(self._full_dataset, lengths, generator=gen)

        n_splits = len(lengths)
        if n_splits == 2:
            logger.info(
                f"Random split (seed={self.split_seed}): total={N}  train={lengths[0]}  val={lengths[1]}"
            )
            if stage == "fit" or stage is None:
                self.train_dataset = splits[0]
                self.val_dataset = splits[1]
            if stage == "test" or stage is None:
                self.test_dataset = splits[1]
        else:
            logger.info(
                f"Random split (seed={self.split_seed}): "
                f"total={N}  train={lengths[0]}  val={lengths[1]}  test={lengths[2]}"
            )
            if stage == "fit" or stage is None:
                self.train_dataset = splits[0]
                self.val_dataset = splits[1]
            if stage == "test" or stage is None:
                self.test_dataset = splits[2]

    def _setup_episode(self, stage: Optional[str] = None):
        """Episode-disjoint split (no episode shared across train/val/test)."""
        from torch.utils.data import Subset

        from src.data.dataset_utils import episode_disjoint_split

        if not hasattr(self, "_full_dataset"):
            self._full_dataset = self._make_dataset(None, "full")

        keys = [_episode_key(e.video_id) for e in self._full_dataset._index]
        train_idx, val_idx, test_idx = episode_disjoint_split(keys, self.split_ratios, self.split_seed)

        logger.info(
            f"Episode-disjoint split (seed={self.split_seed}): {len(set(keys))} episodes → "
            f"train={len(train_idx)}  val={len(val_idx)}  test={len(test_idx)} samples"
        )

        if stage == "fit" or stage is None:
            self.train_dataset = Subset(self._full_dataset, train_idx)
            self.val_dataset = Subset(self._full_dataset, val_idx)
        if stage == "test" or stage is None:
            self.test_dataset = Subset(self._full_dataset, test_idx)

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

        # Training set: everything except the held-out subject
        if not hasattr(self, "_loso_train_dataset"):
            self._loso_train_dataset = self._make_dataset(
                subjects=None,
                split_name=f"loso_train_excl_{self.test_subject}",
                excluded_subjects=[self.test_subject],
            )

        # Held-out subject's data: split into val + test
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
            f"LOSO split (test_subject={self.test_subject}, seed={self.split_seed}): "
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
    print("  CineBrain DataModule  —  standalone verification")
    print("=" * 70)

    # ---------- 1. Dataset-level check ----------
    ROOT1 = "/path/to/CineBrain/processd_data"
    print(f"\n[Dataset] root1 = {ROOT1}")
    ds = CineBrainEEGfMRIDataset(
        root1=ROOT1,
        num_tr=5,
        eeg_channels=64,
        eeg_tr_length=800,
        fmri_num_voxels=18926,
    )
    print(f"  len(dataset) = {len(ds)}")

    # Print first 3 samples
    for i in range(3):
        sample = ds[i]
        print(f"\n  --- sample[{i}] ---")
        for k, v in sample.items():
            print(k, ":", end=" ")
            print(f"shape={str(v.shape):30s}  dtype={v.dtype}" if isinstance(v, torch.Tensor) else v)

            # if isinstance(v, torch.Tensor):
            #     print(f"    {k:12s}  shape={str(v.shape):24s}  dtype={v.dtype}  "
            #           f"min={v.min().item():.4f}  max={v.max().item():.4f}  mean={v.mean().item():.4f}")
            # else:
            #     print(f"    {k:12s}  = {v}")

    # Collect unique video_ids and subject_ids
    vid_set, sub_set = set(), set()
    for i in range(3):
        entry = ds._index[i]
        vid_set.add(entry.video_id)
        sub_set.add(entry.subject_id)
    print(f"\n  unique video_ids  : {len(vid_set)}  (examples: {sorted(vid_set)[:5]})")
    print(f"  unique subject_ids: {len(sub_set)}  (all: {sorted(sub_set)})")
    print(f"  stim_label range  : 0 ~ {len(ds._vid2label)-1}  ({len(ds._vid2label)} unique)")

    # ---------- 2. DataModule-level check ----------
    print("\n" + "-" * 70)
    print("[DataModule] random split  (0.6 / 0.2 / 0.2)")
    dm = CineBrainDataModule(
        root1=ROOT1,
        num_tr=5,
        eeg_channels=64,
        eeg_tr_length=800,
        fmri_num_voxels=18926,
        split_mode="random",
        split_ratios=[0.6, 0.2, 0.2],
        batch_size=4,
        num_workers=0,
        persistent_workers=False,
    )
    dm.setup()
    print(f"  train={len(dm.train_dataset)}  val={len(dm.val_dataset)}  test={len(dm.test_dataset)}")

    # Print one batch from train_dataloader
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

    print("\n✓ CineBrain verification done.")
