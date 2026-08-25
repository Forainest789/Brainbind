"""Runnable self-check for episode-disjoint splitting.

Uses synthetic video_ids (no EEG/fMRI files needed), so it runs anywhere:

    python tests/test_episode_split.py        # or: pytest tests/test_episode_split.py
"""

import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.dataset_utils import episode_disjoint_split  # light: numpy/torch only


def _episode_key(video_id: str) -> str:
    # mirrors cinebrain_dm._episode_key without importing pytorch_lightning
    return re.sub(r"_seg\d+$", "", video_id)


def _synthetic_keys():
    # 10 episodes × varying #segments × 6 subjects; key groups seg+subject.
    keys = []
    for ep in range(10):
        for seg in range(3 + ep % 4):
            for subj in range(6):
                keys.append(_episode_key(f"S01E{ep:02d}_seg{seg:03d}"))
    return keys


def test_episode_disjoint_split():
    keys = _synthetic_keys()
    tr, va, te = episode_disjoint_split(keys, [0.6, 0.2, 0.2], seed=42)

    # 1. exact partition: covers all indices once, no overlap
    assert sorted(tr + va + te) == list(range(len(keys)))

    # 2. episodes are disjoint across the three splits
    eps = lambda idx: {keys[i] for i in idx}
    assert eps(tr).isdisjoint(eps(va))
    assert eps(tr).isdisjoint(eps(te))
    assert eps(va).isdisjoint(eps(te))

    # 3. no split is empty (10 episodes, three positive ratios)
    assert tr and va and te

    # 4. proportions are in the right ballpark
    assert 0.45 < len(tr) / len(keys) < 0.75

    # 5. deterministic for a fixed seed
    assert (tr, va, te) == episode_disjoint_split(keys, [0.6, 0.2, 0.2], seed=42)


def test_episode_key():
    assert _episode_key("S07E01_seg000") == "S07E01"
    assert _episode_key("S07E01_seg123") == "S07E01"
    assert _episode_key("no_segment_suffix") == "no_segment_suffix"


if __name__ == "__main__":
    test_episode_disjoint_split()
    test_episode_key()
    print("OK: episode-disjoint split verified")
