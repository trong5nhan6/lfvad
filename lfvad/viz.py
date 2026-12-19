"""Qualitative figure: abnormal test frames with patch-level anomaly maps of each method.

    python -m lfvad.viz --runs R1 R2 --data_root D --out paper_out/figs
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import cv2
import numpy as np

from . import data as D
from .report import NAMES

ORDER = ["latent", "knn", "unet", "ae"]


def find_maps(runs, ds):
    """method -> npz path with maps for the in-domain, seed-0 main job on ``ds``."""
    out = {}
    for r in runs:
        for p in glob.glob(os.path.join(r, "results", "*.json")):
            j = json.load(open(p))
            if j["group"] == "main" and j["seed"] == 0 and j["train"]["ds"] == ds and j["keep_map"] \
                    and j["feat"] in ("dinov2_s_g8", "pix128"):
                z = os.path.join(r, "scores", j["id"], f"{ds}.npz")
                if os.path.exists(z):
                    out[j["method"]] = z
    return out


def overlay(img, m):
    g = int(round(len(m) ** 0.5))
    m = np.asarray(m, np.float32).reshape(g, g)
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
    heat = cv2.applyColorMap((255 * np.clip(m, 0, 1)).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(img, 0.55, heat, 0.45, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for ds in D.DATASETS:
        maps = find_maps(a.runs, ds)
        if "latent" not in maps:
            ref = next(iter(maps), None)
        else:
            ref = "latent"
        if ref is None:
            continue
        zs = {m: np.load(p) for m, p in maps.items()}
        z = zs[ref]
        vids = sorted({k.split("::")[0] for k in z.files})
        # one abnormal frame per video: the frame with the highest reference score, spread over videos
        cands = []
        for v in vids:
            lab = z[f"{v}::label"]
            key = "l2_max" if ref == "latent" else ("cos_max" if ref == "knn" else "psnr")
            s = z[f"{v}::{key}"].astype(np.float64)
            s[np.isnan(s)] = -np.inf
            s[lab == 0] = -np.inf
            s[:D.EVAL_SKIP] = -np.inf
            if np.isfinite(s).any():
                t = int(np.argmax(s))
                cands.append((v, t))
        rng = np.random.RandomState(0)
        if len(cands) > a.n:
            cands = [cands[i] for i in sorted(rng.choice(len(cands), a.n, replace=False))]
        methods = [m for m in ORDER if m in zs]
        fig, axs = plt.subplots(len(cands), 1 + len(methods), figsize=(2.2 * (1 + len(methods)), 1.9 * len(cands)),
                                squeeze=False)
        for r, (v, t) in enumerate(cands):
            img = cv2.imread(D.frame_paths(a.data_root, ds, "test", v)[t])
            img = cv2.resize(img, (256, int(256 * img.shape[0] / img.shape[1])))
            axs[r, 0].imshow(img[..., ::-1])
            axs[r, 0].set_title(f"{v} #{t}", fontsize=7)
            for c, m in enumerate(methods):
                mp = zs[m][f"{v}::map"][t] if f"{v}::map" in zs[m].files else None
                if mp is None or np.isnan(mp.astype(np.float32)).any():
                    axs[r, c + 1].axis("off")
                    continue
                axs[r, c + 1].imshow(overlay(img, mp)[..., ::-1])
                if r == 0:
                    axs[r, c + 1].set_title(NAMES[m], fontsize=7)
        for ax in axs.flat:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"qualitative_{ds}.pdf"))
        fig.savefig(os.path.join(a.out, f"qualitative_{ds}.png"), dpi=200)
        plt.close(fig)
        print("saved", ds, cands)


if __name__ == "__main__":
    main()
