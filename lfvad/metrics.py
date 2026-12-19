"""Score post-processing and frame-level AUC."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import roc_auc_score

from .data import EVAL_SKIP, scene_of


def postprocess(s: np.ndarray, norm: bool = True, sigma: float = 0.0) -> np.ndarray:
    """s: per-frame anomaly scores (NaN for frames without a score). Returns a copy."""
    s = np.asarray(s, dtype=np.float64).copy()
    valid = ~np.isnan(s)
    if valid.sum() == 0:
        return s
    v = s[valid]
    if sigma > 0:
        v = gaussian_filter1d(v, sigma, mode="nearest")
    if norm:
        lo, hi = v.min(), v.max()
        v = (v - lo) / (hi - lo + 1e-12)
    s[valid] = v
    return s


def frame_auc(scores: dict, labels: dict, vids=None, norm=True, sigma=0.0, skip=EVAL_SKIP) -> dict:
    """scores/labels: vid -> array. Micro AUC = all frames pooled; macro = mean per-video AUC."""
    vids = sorted(scores) if vids is None else vids
    ys, ss, per_vid = [], [], []
    for v in vids:
        s = postprocess(scores[v], norm, sigma)[skip:]
        y = np.asarray(labels[v])[skip:]
        m = ~np.isnan(s)
        s, y = s[m], y[m]
        ys.append(y)
        ss.append(s)
        if 0 < y.sum() < len(y):
            per_vid.append(roc_auc_score(y, s))
    y, s = np.concatenate(ys), np.concatenate(ss)
    micro = float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")
    macro = float(np.mean(per_vid)) if per_vid else float("nan")
    return {"micro": micro, "macro": macro, "n_frames": int(len(y)), "n_abnormal": int(y.sum())}


def per_scene_auc(ds: str, scores: dict, labels: dict, **kw) -> dict:
    out = {}
    for sc in sorted({scene_of(ds, v) for v in scores}):
        vids = [v for v in sorted(scores) if scene_of(ds, v) == sc]
        out[sc] = frame_auc(scores, labels, vids, **kw)
    return out
