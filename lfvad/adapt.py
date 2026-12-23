"""Suite v2: closing the cross-scene gap with a few normal clips of the target scene (no labels).

Two ideas, evaluated for every method (latent, latent-centred, pixel U-Net, feature kNN):

  TNC   Target-Normal Calibration (training-free). Per-patch error statistics (mean, std) are measured on k normal
        videos of the target scene; test errors are z-scored per patch, frame score = max_n z.  It removes the
        scene-fixed error that dominates cross-scene maps (see lfvad.analysis: 60-70 % of the map variance is static).
  ADAPT Few-shot test-time adaptation: the source model is fine-tuned (latent / U-Net, `adapt_steps` steps) or its
        memory bank is extended (kNN) with the same k videos; optionally followed by TNC.
  center (latent only, a training-time change): context-centred features, i.e. the model forecasts the deviation of
        frame t from the mean of its context, which removes absolute scene appearance from input and target.

Protocols: v2_main = 3x3 cross-dataset (ShanghaiTech: k videos per test scene, calibration per scene);
           v2_loso = ShanghaiTech leave-one-scene-out, k videos of the held-out scene (a "new camera" installation).
Temporal spacing: for source stride s and target train stride t, the context spacing is t * max(1, round(s / t))
real frames on test videos and max(1, round(s / t)) array steps on target training arrays, so calibration,
adaptation and test windows always see the same frame rate.
"""
from __future__ import annotations

import time

import numpy as np

from . import data as D
from .metrics import frame_auc, per_scene_auc

KS = (1, 3, 6)                  # number of normal target videos (STC: per scene; every test scene has >= 6)
DEFAULT_VARIANT = {"latent": "l2_max", "knn": "cos_max", "unet": "psnr", "ae": "psnr", "featdiff": "l2_max"}


def build_v2(data_root: str, job) -> list:
    has_stc = __import__("os").path.isdir(__import__("os").path.join(data_root, "stc", "test"))
    stc_scenes = D.scenes(data_root, "stc", "test") if has_stc else []
    all_ds = [{"ds": d} for d in D.DATASETS]
    methods = [("latent", "dinov2_s_g8", {}), ("latent", "dinov2_s_g8", {"center": True}),
               ("unet", "pix128", {}), ("knn", "dinov2_s_g8", {})]
    jobs = []
    for m, feat, prm in methods:
        for s in ((0,) if m == "knn" else (0, 1, 2)):
            for tr in D.DATASETS:
                jobs.append(job(m, feat, {"ds": tr}, all_ds, "v2_main", s, prm))
    for sc in stc_scenes:
        for m, feat, prm in methods:
            jobs.append(job(m, feat, {"ds": "stc", "exclude_scene": sc}, [{"ds": "stc", "scene": sc}], "v2_loso", 0, prm,
                            tags={"scene": sc}))
    for j in jobs:
        j["id"] = "v2__" + j["id"]
        j["v2"] = True
    return jobs


def build_v3(data_root: str, job) -> list:
    """v3: same protocol as v2 plus saved per-frame scores / maps / calibration statistics (offline fusion and
    calibration variants) and the training-free feature-difference reference. Latent-centred is not repeated."""
    import os
    has_stc = os.path.isdir(os.path.join(data_root, "stc", "test"))
    stc_scenes = D.scenes(data_root, "stc", "test") if has_stc else []
    all_ds = [{"ds": d} for d in D.DATASETS]
    jobs = []
    main = [("latent", "dinov2_s_g8", (0, 1, 2)), ("unet", "pix128", (0, 1, 2)), ("knn", "dinov2_s_g8", (0,)),
            ("featdiff", "dinov2_s_g8", (0,))]
    for m, feat, seeds in main:
        for s in seeds:
            for tr in D.DATASETS:
                jobs.append(job(m, feat, {"ds": tr}, all_ds, "v3_main", s))
    for sc in stc_scenes:
        for m, feat in (("unet", "pix128"), ("knn", "dinov2_s_g8"), ("featdiff", "dinov2_s_g8")):
            jobs.append(job(m, feat, {"ds": "stc", "exclude_scene": sc}, [{"ds": "stc", "scene": sc}], "v3_loso", 0,
                            tags={"scene": sc}))
    for j in jobs:
        j["id"] = "v3__" + j["id"]
        j["v2"] = True
        j["save"] = True
    return jobs


def _valid_maps(maps):
    return np.concatenate([m[~np.isnan(m).any(1)] for m in maps]).astype(np.float64)


def tnc_scores(test_maps: dict, calib: dict) -> dict:
    """test_maps: vid -> [T, N] error map; calib: vid -> (mu [N], sd [N]). Returns vid -> max_n z."""
    out = {}
    for v, m in test_maps.items():
        mu, sd = calib[v]
        z = (m.astype(np.float64) - mu) / sd
        s = np.full(len(m), np.nan)
        ok = ~np.isnan(z).any(1)
        s[ok] = z[ok].max(1)
        out[v] = s
    return out


def map_max(maps: dict) -> dict:
    out = {}
    for v, m in maps.items():
        s = np.full(len(m), np.nan)
        ok = ~np.isnan(m).any(1)
        s[ok] = m[ok].astype(np.float64).max(1)
        out[v] = s
    return out


def aucs(scores, labels, ds):
    r = {"auc": frame_auc(scores, labels, norm=True), "auc_nonorm": frame_auc(scores, labels, norm=False)}
    if ds == "stc":
        r["per_scene"] = {k: v["micro"] for k, v in per_scene_auc("stc", scores, labels, norm=True).items()}
    return r


def run_job_v2(ctx, j: dict, override: dict, load_video_array, make_method, log=print) -> dict:
    t0 = time.time()
    tr, seed = j["train"], j["seed"]
    vids = D.select_videos(ctx.data_root, tr["ds"], "train", exclude_scene=tr.get("exclude_scene"), seed=seed)
    arrays = [load_video_array(ctx, j["method"], j["feat"], tr["ds"], "train", v) for v in vids]
    src_stride = D.load_meta(ctx.data_root, tr["ds"])["train_stride"]
    m = make_method(j["method"], {**j["params"], **override}, ctx.device)
    log(f"  train on {tr} ({len(vids)} videos, {sum(len(a) for a in arrays)} frames)")
    fit_info = m.fit(arrays, seed, log=log)
    snap = m.snapshot()
    variant = DEFAULT_VARIANT[j["method"]]
    res = {**j, "fit": fit_info, "evals_out": {}, "override": override}
    for ev in j["evals"]:
        ds = ev["ds"]
        te0 = time.time()
        t_stride = D.load_meta(ctx.data_root, ds)["train_stride"]
        a_step = max(1, int(round(src_stride / t_stride)))      # spacing in target training-array steps
        test_stride = a_step * t_stride                          # spacing in real (test) frames
        tvids = D.select_videos(ctx.data_root, ds, "test", include_scene=ev.get("scene"))
        labels = {v: D.load_labels(ctx.data_root, ds, v) for v in tvids}
        test_arr = {v: load_video_array(ctx, j["method"], j["feat"], ds, "test", v) for v in tvids}
        groups = sorted({D.scene_of(ds, v) for v in tvids})
        rng = np.random.RandomState(1000 + seed)
        pool = {}
        for g in groups:   # normal target videos of the same scene, fixed random order (k-shot = first k)
            cand = D.select_videos(ctx.data_root, ds, "train", include_scene=g if ds == "stc" else None)
            pool[g] = [cand[i] for i in rng.permutation(len(cand))]
        cal_arr = {(g, v): load_video_array(ctx, j["method"], j["feat"], ds, "train", v)
                   for g in groups for v in pool[g][:max(KS)]}

        def score_test():
            sc, mp = {}, {}
            for v in tvids:
                s, mm = m.score_video(test_arr[v], test_stride, keep_map=True)
                sc[v], mp[v] = s[variant], mm
            return sc, mp

        def calib_stats(k):
            """per test video -> (mu, sd) of the error map on the first k normal videos of its scene."""
            st = {}
            for g in groups:
                maps = [m.score_video(cal_arr[(g, v)], a_step, keep_map=True)[1] for v in pool[g][:k]]
                e = _valid_maps(maps)
                st[g] = (e.mean(0), e.std(0) + 1e-6 * (np.abs(e).mean() + 1e-12))
            return {v: st[D.scene_of(ds, v)] for v in tvids}

        out = {"variant": variant, "test_stride": test_stride, "k_avail": {g: len(pool[g]) for g in groups}}
        blob = {}

        def keep(tag, scores, maps, stats):
            if not j.get("save"):
                return
            for v in tvids:
                blob[f"{v}::{tag}::score"] = np.asarray(scores[v], np.float32)
                blob[f"{v}::{tag}::map"] = np.asarray(maps[v], np.float16)
            for k, st in stats.items():
                for g in groups:
                    v0 = next(v for v in tvids if D.scene_of(ds, v) == g)
                    blob[f"{g}::{tag}::k{k}::mu"] = st[v0][0].astype(np.float32)
                    blob[f"{g}::{tag}::k{k}::sd"] = st[v0][1].astype(np.float32)

        sc, mp = score_test()
        out["zs"] = aucs(sc, labels, ds)
        out["zs_map"] = aucs(map_max(mp), labels, ds)
        out["tnc"] = {}
        zst = {}
        for k in KS:
            zst[k] = calib_stats(k)
            out["tnc"][str(k)] = aucs(tnc_scores(mp, zst[k]), labels, ds)
        keep("zs", sc, mp, zst)
        cross = ds != tr["ds"] or bool(ev.get("scene"))
        if cross:
            out["adapt"], out["adapt_tnc"], out["adapt_s"] = {}, {}, {}
            for k in KS:
                m.restore(snap)
                ad_arr = [cal_arr[(g, v)] for g in groups for v in pool[g][:k]]
                a0 = time.time()
                m.adapt(ad_arr, seed, dilation=a_step, log=lambda s: None)
                out["adapt_s"][str(k)] = time.time() - a0
                sc2, mp2 = score_test()
                st2 = calib_stats(k)
                out["adapt"][str(k)] = aucs(sc2, labels, ds)
                out["adapt_tnc"][str(k)] = aucs(tnc_scores(mp2, st2), labels, ds)
                if k == KS[-1]:
                    keep(f"ad{k}", sc2, mp2, {k: st2})
            m.restore(snap)
        out["eval_s"] = time.time() - te0
        name = ds + (f"@{ev['scene']}" if ev.get("scene") else "")
        if blob:
            import os
            for v in tvids:
                blob[f"{v}::label"] = labels[v]
            sdir = os.path.join(ctx.out, "scores", j["id"])
            os.makedirs(sdir, exist_ok=True)
            np.savez_compressed(os.path.join(sdir, name + ".npz"), **blob)
        res["evals_out"][name] = out
        best = max(out["tnc"].values(), key=lambda r: r["auc"]["micro"])["auc"]["micro"]
        msg = f"  eval {name}: zero-shot {out['zs']['auc']['micro']:.4f}  TNC(best k) {best:.4f}"
        if cross:
            msg += f"  adapt k={KS[-1]} {out['adapt'][str(KS[-1])]['auc']['micro']:.4f}" \
                   f"  adapt+TNC {out['adapt_tnc'][str(KS[-1])]['auc']['micro']:.4f}"
        log(msg + f" ({out['eval_s']:.0f}s)")
    res["total_s"] = time.time() - t0
    return res
