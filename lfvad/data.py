"""Canonical dataset layout and helpers.

Canonical layout produced by ``python -m lfvad.prepare``::

    DATA_ROOT/<ds>/meta.json                 {"name": ds, "train_stride": int}
    DATA_ROOT/<ds>/train/<vid>/00000.jpg ...
    DATA_ROOT/<ds>/test/<vid>/00000.jpg ...
    DATA_ROOT/<ds>/labels/<vid>.npy          uint8, one entry per test frame (1 = abnormal)

Dataset short names: ``ped2``, ``avenue``, ``stc`` (ShanghaiTech Campus).
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

import numpy as np

DATASETS = ("ped2", "avenue", "stc")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")

# Every method is evaluated on the same frames: the first EVAL_SKIP frames of each
# test video are excluded (they lack a full temporal context for the predictors).
EVAL_SKIP = 16


def scene_of(ds: str, vid: str) -> str:
    """Scene id of a video. Only ShanghaiTech has several scenes (e.g. '01_0014' -> '01')."""
    if ds == "stc":
        return vid.split("_")[0]
    return "all"


def load_meta(data_root: str, ds: str) -> dict:
    with open(os.path.join(data_root, ds, "meta.json")) as f:
        return json.load(f)


@lru_cache(maxsize=None)
def list_videos(data_root: str, ds: str, split: str) -> tuple:
    d = os.path.join(data_root, ds, split)
    return tuple(sorted(v for v in os.listdir(d) if os.path.isdir(os.path.join(d, v))))


def frame_paths(data_root: str, ds: str, split: str, vid: str) -> list:
    d = os.path.join(data_root, ds, split, vid)
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith(IMG_EXTS)]


def load_labels(data_root: str, ds: str, vid: str) -> np.ndarray:
    return np.load(os.path.join(data_root, ds, "labels", f"{vid}.npy")).astype(np.uint8)


def scenes(data_root: str, ds: str, split: str = "test") -> list:
    return sorted({scene_of(ds, v) for v in list_videos(data_root, ds, split)})


def select_videos(data_root: str, ds: str, split: str, include_scene=None, exclude_scene=None,
                  frac: float = 1.0, seed: int = 0) -> list:
    vids = list(list_videos(data_root, ds, split))
    if include_scene is not None:
        vids = [v for v in vids if scene_of(ds, v) == include_scene]
    if exclude_scene is not None:
        vids = [v for v in vids if scene_of(ds, v) != exclude_scene]
    if frac < 1.0:
        rng = np.random.RandomState(seed)
        k = max(1, int(round(frac * len(vids))))
        vids = sorted(rng.choice(vids, size=k, replace=False).tolist())
    return vids


# ---------------------------------------------------------------- feature store
def feat_dir(feat_root: str, tag: str, ds: str, split: str) -> str:
    return os.path.join(feat_root, tag, ds, split)


def feat_path(feat_root: str, tag: str, ds: str, split: str, vid: str) -> str:
    return os.path.join(feat_dir(feat_root, tag, ds, split), f"{vid}.npy")


_MMAP_CACHE: dict = {}


def load_array(path: str) -> np.ndarray:
    """Memory-mapped load, cached per process (page cache is shared between processes)."""
    a = _MMAP_CACHE.get(path)
    if a is None:
        a = np.load(path, mmap_mode="r")
        _MMAP_CACHE[path] = a
    return a
