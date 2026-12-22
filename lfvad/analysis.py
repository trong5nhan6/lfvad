"""Offline diagnostics on saved per-frame 8x8 error maps (seed-0 main jobs). No GPU, no frames needed.

For every (method, train dataset, eval dataset) it reports
  auc        frame AUC of the map max (per-video min-max, as in the main tables)
  hotspot    mean over videos of the share of frames whose max-error patch is the video's most frequent one
             (high = the score is driven by one fixed image location, i.e. by the scene, not by events)
  static     share of the map's variance explained by the per-patch temporal mean (scene-fixed error)
  pc_auc     AUC after per-video patch calibration: z[t,n] = (e[t,n] - median_t e[:,n]) / MAD_t e[:,n],
             score = max_n z   (transductive, label-free; diagnostic for target-domain calibration)
and the AUC of late fusion latent + pixel U-Net (mean of per-video min-max scores).

usage: python -m lfvad.analysis --runs OUT_LATENT OUT_PIXEL --out DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from .metrics import frame_auc, postprocess

DS = ("ped2", "avenue", "stc")
NAMES = {"latent": "Latent forecast", "knn": "Feature kNN", "unet": "Pixel forecast (U-Net)", "ae": "Pixel recon. (AE)"}


def load_maps(npz_path):
    z = np.load(npz_path)
    vids = sorted({k.split("::")[0] for k in z.keys()})
    maps, labels = {}, {}
    for v in vids:
        if f"{v}::map" in z:
            maps[v] = z[f"{v}::map"].astype(np.float32)
            labels[v] = z[f"{v}::label"]
    return maps, labels


def map_max(m):
    s = np.full(len(m), np.nan)
    ok = ~np.isnan(m).any(1)
    s[ok] = m[ok].max(1)
    return s


def calibrated(m):
    ok = ~np.isnan(m).any(1)
    e = m[ok]
    med = np.median(e, 0)
    mad = np.median(np.abs(e - med), 0) + 1e-6
    s = np.full(len(m), np.nan)
    s[ok] = ((e - med) / mad).max(1)
    return s


def hotspot_static(m):
    e = m[~np.isnan(m).any(1)]
    if len(e) < 2:
        return np.nan, np.nan
    am = e.argmax(1)
    hot = np.bincount(am, minlength=e.shape[1]).max() / len(am)
    mu = e.mean(0)
    tot = e.var()
    static = float(((mu - e.mean()) ** 2).mean() / (tot + 1e-12))
    return hot, static


def find_jobs(runs):
    jobs = {}
    for r in runs:
        for d in glob.glob(os.path.join(r, "scores", "*__default__s0")):
            jid = os.path.basename(d)
            method, feat, train = jid.split("__")[:3]
            if train not in DS or (method in ("latent", "knn") and feat != "dinov2_s_g8"):
                continue
            jobs[(method, train)] = d
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = find_jobs(a.runs)
    rows, fused = [], {}
    cache = {}
    for (method, train), d in sorted(jobs.items()):
        for ev in DS:
            p = os.path.join(d, f"{ev}.npz")
            if not os.path.exists(p):
                continue
            maps, labels = load_maps(p)
            if not maps:
                continue
            base = {v: map_max(m) for v, m in maps.items()}
            cal = {v: calibrated(m) for v, m in maps.items()}
            hs = np.array([hotspot_static(m) for m in maps.values()])
            cache[(method, train, ev)] = (base, labels)
            rows.append(dict(method=method, train=train, eval=ev, in_domain=train == ev,
                             auc=frame_auc(base, labels)["micro"], pc_auc=frame_auc(cal, labels)["micro"],
                             hotspot=float(np.nanmean(hs[:, 0])), static=float(np.nanmean(hs[:, 1]))))
    for train in DS:
        for ev in DS:
            if ("latent", train, ev) in cache and ("unet", train, ev) in cache:
                (bl, lab), (bu, _) = cache[("latent", train, ev)], cache[("unet", train, ev)]
                f = {v: np.nanmean([postprocess(bl[v]), postprocess(bu[v])], 0) for v in bl if v in bu}
                fused[(train, ev)] = frame_auc(f, lab)["micro"]

    with open(os.path.join(a.out, "analysis.json"), "w") as fh:
        json.dump({"rows": rows, "fusion": {f"{k[0]}->{k[1]}": v for k, v in fused.items()}}, fh, indent=1)
    L = ["### Diagnostics on 8x8 error maps (seed 0). AUC %, shares in %.", "",
         "| Method | Setting | AUC (map max) | AUC (patch-calibrated) | Δ | Hotspot share | Static variance |",
         "|---|---|---|---|---|---|---|"]
    for m in ("latent", "knn", "unet", "ae"):
        for dom in (True, False):
            rr = [r for r in rows if r["method"] == m and r["in_domain"] == dom]
            if not rr:
                continue
            g = lambda k: 100 * np.mean([r[k] for r in rr])
            L.append(f"| {NAMES[m]} | {'in-domain' if dom else 'cross-dataset'} | {g('auc'):.1f} | {g('pc_auc'):.1f} | "
                     f"{g('pc_auc') - g('auc'):+.1f} | {g('hotspot'):.1f} | {g('static'):.1f} |")
    L += ["", "| Train→Eval | " + " | ".join(NAMES[m] for m in ("latent", "knn", "unet", "ae")) + " | Fusion latent+U-Net |",
          "|---|---|---|---|---|---|"]
    for train in DS:
        for ev in DS:
            cell = []
            for m in ("latent", "knn", "unet", "ae"):
                r = [x for x in rows if x["method"] == m and x["train"] == train and x["eval"] == ev]
                cell.append(f"{100 * r[0]['auc']:.1f} → {100 * r[0]['pc_auc']:.1f}" if r else "--")
            fu = fused.get((train, ev))
            L.append(f"| {train}→{ev} | " + " | ".join(cell) + f" | {100 * fu:.1f} |" if fu is not None else " | -- |")
    open(os.path.join(a.out, "analysis.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
