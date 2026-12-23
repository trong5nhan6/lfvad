"""Suite v3 report: feature-difference reference, calibration variants and pixel+feature score fusion,
all computed from the saved per-frame scores / maps / calibration statistics.

    python -m lfvad.report_v3 --runs OUT [OUT2 ...] --out DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from .adapt import KS
from .data import scene_of
from .metrics import frame_auc, postprocess

K = KS[-1]
NAMES = {"latent": "Latent forecast", "unet": "Pixel forecast (U-Net)", "knn": "Feature kNN",
         "featdiff": "Feature difference (no training)"}


def load_npz(p):
    z = np.load(p)
    d = defaultdict(dict)
    for key in z.files:
        parts = key.split("::")
        d[parts[0]]["::".join(parts[1:])] = z[key]
    return d


def calib_scores(d, ds, tag, k, mode):
    out = {}
    for v, e in d.items():
        if f"{tag}::map" not in e:
            continue
        g = scene_of(ds, v)
        mu, sd = d[g][f"{tag}::k{k}::mu"], d[g][f"{tag}::k{k}::sd"]
        m = e[f"{tag}::map"].astype(np.float64)
        if mode == "z":
            z = (m - mu) / sd
        elif mode == "shrink":   # std shrunk towards the median patch std: low-variance patches are not amplified
            z = (m - mu) / np.sqrt(sd ** 2 + np.median(sd) ** 2)
        elif mode == "center":   # mean subtraction only
            z = m - mu
        elif mode == "ratio":
            z = m / (mu + 1e-12)
        s = np.full(len(m), np.nan)
        ok = ~np.isnan(z).any(1)
        s[ok] = z[ok].max(1)
        out[v] = s
    return out


def labels_of(d):
    return {v: e["label"] for v, e in d.items() if "label" in e}


def fuse(a, b):
    out = {}
    for v in a:
        if v in b:
            x, y = postprocess(a[v]), postprocess(b[v])
            s = np.where(np.isnan(x) | np.isnan(y), np.nan, (x + y) / 2)
            out[v] = s
    return out


def auc(sc, lab):
    vids = [v for v in sc if v in lab]
    return frame_auc({v: sc[v] for v in vids}, lab, vids)["micro"]


def ms(v):
    v = np.array([x for x in v if x == x]) * 100
    return "--" if not len(v) else f"{v.mean():.1f}" + (f"±{v.std():.1f}" if len(v) > 1 else "")


def table(title, header, rows):
    return "\n".join([f"### {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)] +
                     ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res, sdirs = {}, {}
    for r in a.runs:
        for p in glob.glob(os.path.join(r, "results", "v3__*.json")):
            d = json.load(open(p))
            res[d["id"]] = d
            sdirs[d["id"]] = os.path.join(r, "scores", d["id"])
    print(len(res), "v3 results")
    md = []

    # index: (group, method, seed, train, eval) -> npz path
    idx = {}
    for jid, r in res.items():
        tr = r["train"]["ds"]
        for name in r["evals_out"]:
            p = os.path.join(sdirs[jid], name + ".npz")
            if os.path.exists(p):
                idx[(r["group"], r["method"], r["seed"], tr, name)] = p

    # ---------------- 1) calibration variants, every method, zero-shot maps and adapted maps
    acc = defaultdict(list)          # (method, dom, setting) -> [auc]
    cache = {}
    for (grp, m, s, tr, ev), p in idx.items():
        d = load_npz(p)
        cache[(grp, m, s, tr, ev)] = d
        lab = labels_of(d)
        ds = ev.split("@")[0]
        dom = "loso" if grp == "v3_loso" else ("in" if tr == ev else "cross")
        zs = {v: e["zs::score"] for v, e in d.items() if "zs::score" in e}
        acc[(m, dom, "zero-shot")].append(auc(zs, lab))
        for mode in ("z", "shrink", "center", "ratio"):
            acc[(m, dom, f"TNC-{mode}({K})")].append(auc(calib_scores(d, ds, "zs", K, mode), lab))
        if dom != "in":
            ad = {v: e[f"ad{K}::score"] for v, e in d.items() if f"ad{K}::score" in e}
            acc[(m, dom, f"Adapt({K})")].append(auc(ad, lab))
            for mode in ("z", "shrink"):
                acc[(m, dom, f"Adapt+TNC-{mode}({K})")].append(auc(calib_scores(d, ds, f"ad{K}", K, mode), lab))
    settings = ["zero-shot"] + [f"TNC-{x}({K})" for x in ("z", "shrink", "center", "ratio")] + \
               [f"Adapt({K})", f"Adapt+TNC-z({K})", f"Adapt+TNC-shrink({K})"]
    for dom, ttl in (("in", "In-domain"), ("cross", "Cross-dataset (6 pairs)"), ("loso", "ShanghaiTech LOSO (12 scenes)")):
        rows = []
        for m in ("latent", "unet", "knn", "featdiff"):
            if any(acc.get((m, dom, st)) for st in settings):
                rows.append([NAMES[m]] + [ms(acc.get((m, dom, st), [])) for st in settings])
        md.append(table(f"{ttl}: calibration variants, AUC % (mean±std over seeds/pairs or scenes).",
                        ["Method"] + settings, rows))

    # ---------------- 2) late fusion pixel U-Net + feature method
    fus = defaultdict(list)
    for (grp, m, s, tr, ev), d in cache.items():
        if m != "unet":
            continue
        dom = "loso" if grp == "v3_loso" else ("in" if tr == ev else "cross")
        lab = labels_of(d)
        u = {v: e["zs::score"] for v, e in d.items() if "zs::score" in e}
        fus[("U-Net alone", dom)].append(auc(u, lab))
        for other in ("knn", "latent", "featdiff"):
            od = cache.get((grp, other, s if other == "latent" else 0, tr, ev))
            if od is None:
                continue
            zs = {v: e["zs::score"] for v, e in od.items() if "zs::score" in e}
            fus[(f"U-Net + {NAMES[other]} (zero-shot)", dom)].append(auc(fuse(u, zs), lab))
            if dom != "in":
                ad = {v: e[f"ad{K}::score"] for v, e in od.items() if f"ad{K}::score" in e}
                fus[(f"U-Net + {NAMES[other]} (Adapt({K}))", dom)].append(auc(fuse(u, ad), lab))
    keys = sorted({k for k, _ in fus}, key=lambda x: (x != "U-Net alone", x))
    rows = [[k] + [ms(fus.get((k, dom), [])) for dom in ("in", "cross", "loso")] for k in keys]
    md.append(table("Late fusion (mean of per-video min-max scores), AUC %.", ["Scores", "In-domain", "Cross-dataset",
                                                                               "LOSO"], rows))

    # per pair for the best fusion
    rows = []
    for tr in ("ped2", "avenue", "stc"):
        for ev in ("ped2", "avenue", "stc"):
            u, f = [], []
            for s in (0, 1, 2):
                du, dk = cache.get(("v3_main", "unet", s, tr, ev)), cache.get(("v3_main", "knn", 0, tr, ev))
                if du is None or dk is None:
                    continue
                lab = labels_of(du)
                us = {v: e["zs::score"] for v, e in du.items() if "zs::score" in e}
                tag = "zs" if tr == ev else f"ad{K}"
                ks = {v: e[f"{tag}::score"] for v, e in dk.items() if f"{tag}::score" in e}
                u.append(auc(us, lab)); f.append(auc(fuse(us, ks), lab))
            rows.append([f"{tr}→{ev}", ms(u), ms(f)])
    md.append(table(f"Per pair: U-Net vs U-Net + kNN (cross: kNN with Adapt({K})), AUC %.",
                    ["Train→Test", "U-Net", "U-Net + kNN"], rows))

    open(os.path.join(a.out, "tables_v3.md"), "w", encoding="utf-8").write("\n".join(md))
    json.dump({"calib": {"|".join(k): v for k, v in acc.items()}, "fusion": {"|".join(k): v for k, v in fus.items()}},
              open(os.path.join(a.out, "summary_v3.json"), "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
