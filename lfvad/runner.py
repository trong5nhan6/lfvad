"""Experiment suites, sharded across GPUs, resumable (finished jobs are skipped).

    python -m lfvad.runner --suite latent --data_root D --feat_root F --out R --shard 0 --num_shards 2
    python -m lfvad.runner --suite pixel  --data_root D --cache_root C --out R --shard 1 --num_shards 2
    python -m lfvad.runner --suite latent ... --list          # print the job list only
    python -m lfvad.runner --suite v2 --data_root D --feat_root F --cache_root C --out R --groups v2_main   # see adapt.py

Outputs (per job):  R/results/<job>.json,  R/scores/<job>/<eval>.npz,  R/ckpt/<job>.pt (main jobs, seed 0)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import traceback

import numpy as np
import torch

from . import data as D
from .metrics import frame_auc, per_scene_auc

FEAT_MAIN = "dinov2_s_g8"
SEEDS = (0, 1, 2)
DEFAULT_VARIANT = {"latent": "l2_max", "knn": "cos_max", "unet": "psnr", "ae": "psnr"}
LOW_FRACS = (0.1, 0.25, 0.5)


def job(method, feat, train, evals, group, seed=0, params=None, keep_map=False, tags=None):
    params = params or {}
    tr = f"{train['ds']}" + (f"-x{train['exclude_scene']}" if train.get("exclude_scene") else "") \
        + (f"-f{train['frac']}" if train.get("frac", 1.0) < 1.0 else "")
    ps = ",".join(f"{k}={v}" for k, v in sorted(params.items()))
    jid = f"{method}__{feat}__{tr}__{ps or 'default'}__s{seed}"
    jid = re.sub(r"[^A-Za-z0-9_.,=\-]", "", jid)
    return dict(id=jid, method=method, feat=feat, train=train, evals=evals, group=group, seed=seed,
                params=params, keep_map=keep_map, tags=tags or {})


def build_suite(suite: str, data_root: str) -> list:
    if suite == "v2":
        from .adapt import build_v2
        return build_v2(data_root, job)
    if suite == "v3":
        from .adapt import build_v3
        return build_v3(data_root, job)
    all_ds = [{"ds": d} for d in D.DATASETS]
    has_stc = os.path.isdir(os.path.join(data_root, "stc", "test"))
    stc_scenes = D.scenes(data_root, "stc", "test") if has_stc else []
    jobs = []
    methods = {"latent": ["latent", "knn"], "pixel": ["unet", "ae"]}[suite]
    for m in methods:
        feat = FEAT_MAIN if m in ("latent", "knn") else "pix128"
        seeds = SEEDS if m in ("latent", "unet", "ae") else (0,)
        # 1) in-domain + cross-dataset (one model per training set, evaluated on all test sets)
        for tr in D.DATASETS:
            for s in seeds:
                jobs.append(job(m, feat, {"ds": tr}, all_ds, "main", s, keep_map=(s == 0)))
        # 2) leave-one-scene-out on ShanghaiTech
        loso_seeds = seeds if m in ("latent", "knn") else (0,)
        for sc in stc_scenes:
            for s in loso_seeds:
                jobs.append(job(m, feat, {"ds": "stc", "exclude_scene": sc}, [{"ds": "stc", "scene": sc}],
                                "loso", s, tags={"scene": sc}))
        # 3) low-data regime
        if m in ("latent", "knn", "unet"):
            low_seeds = seeds if m == "latent" else (0,)
            for ds in ("avenue", "stc"):
                for fr in LOW_FRACS:
                    for s in low_seeds:
                        jobs.append(job(m, feat, {"ds": ds, "frac": fr}, [{"ds": ds}], "lowdata", s,
                                        tags={"frac": fr}))
    if suite == "latent":
        abl_tr = ("ped2", "avenue")
        abl_ev = [{"ds": "ped2"}, {"ds": "avenue"}]
        abls = [("context", {"context": c}) for c in (1, 2, 8)]
        abls += [("size", {"d_model": 128, "depth": 2}), ("size", {"d_model": 384, "depth": 6, "heads": 6})]
        abls += [("pool", {"pool_to": g}) for g in (1, 4)]
        for tr in abl_tr:
            for s in SEEDS:
                for name, prm in abls:
                    jobs.append(job("latent", FEAT_MAIN, {"ds": tr}, abl_ev, "abl_" + name, s, prm))
                for fb in ("dinov2_b_g8", "clip_b16_g8", "resnet50_g8"):
                    jobs.append(job("latent", fb, {"ds": tr}, abl_ev, "abl_backbone", s))
            for fb in ("dinov2_b_g8", "clip_b16_g8", "resnet50_g8"):
                jobs.append(job("knn", fb, {"ds": tr}, abl_ev, "abl_backbone", 0))
            for g in (1, 4):
                jobs.append(job("knn", FEAT_MAIN, {"ds": tr}, abl_ev, "abl_pool", 0, {"pool_to": g}))
    ids = [j["id"] for j in jobs]
    assert len(ids) == len(set(ids)), "duplicate job ids"
    return jobs


# ------------------------------------------------------------------ execution
class Ctx:
    def __init__(self, a):
        self.data_root, self.feat_root, self.cache_root = a.data_root, a.feat_root, a.cache_root
        self.out, self.device = a.out, a.device


def load_video_array(ctx: Ctx, method: str, feat: str, ds: str, split: str, vid: str):
    if method in ("latent", "knn", "featdiff"):
        return D.load_array(D.feat_path(ctx.feat_root, feat, ds, split, vid))
    size = int(feat.replace("pix", ""))
    from .pixel import cache_path
    return D.load_array(cache_path(ctx.cache_root, ds, split, vid, size))


def make_method(method: str, params: dict, device: str):
    if method == "latent":
        from .latent import LatentMethod
        return LatentMethod(params, device)
    if method == "featdiff":
        from .latent import FeatDiffMethod
        return FeatDiffMethod(params, device)
    if method == "knn":
        from .knn import KNNMethod
        return KNNMethod(params, device)
    from .pixel import PixelMethod
    return PixelMethod(method, params, device)


def eval_name(ev: dict) -> str:
    return ev["ds"] + (f"@{ev['scene']}" if ev.get("scene") else "")


def run_job(ctx: Ctx, j: dict, override: dict, log=print) -> dict:
    t0 = time.time()
    tr = j["train"]
    vids = D.select_videos(ctx.data_root, tr["ds"], "train", exclude_scene=tr.get("exclude_scene"),
                           frac=tr.get("frac", 1.0), seed=j["seed"])
    arrays = [load_video_array(ctx, j["method"], j["feat"], tr["ds"], "train", v) for v in vids]
    stride = D.load_meta(ctx.data_root, tr["ds"])["train_stride"]
    m = make_method(j["method"], {**j["params"], **override}, ctx.device)
    log(f"  train on {tr} ({len(vids)} videos, {sum(len(a) for a in arrays)} frames, context stride {stride})")
    fit_info = m.fit(arrays, j["seed"], log=log)
    res = {**j, "fit": fit_info, "evals_out": {}, "override": override}
    variant = DEFAULT_VARIANT[j["method"]]
    for ev in j["evals"]:
        te0 = time.time()
        tvids = D.select_videos(ctx.data_root, ev["ds"], "test", include_scene=ev.get("scene"))
        scores, labels, maps = {}, {}, {}
        for v in tvids:
            arr = load_video_array(ctx, j["method"], j["feat"], ev["ds"], "test", v)
            sc, mp = m.score_video(arr, stride, keep_map=j["keep_map"])
            scores[v], labels[v] = sc, D.load_labels(ctx.data_root, ev["ds"], v)
            if mp is not None:
                maps[v] = mp
        infer_s = time.time() - te0
        n_frames = sum(len(l) for l in labels.values())
        # save raw scores for later re-scoring (ablations on score aggregation / post-processing)
        sdir = os.path.join(ctx.out, "scores", j["id"])
        os.makedirs(sdir, exist_ok=True)
        blob = {}
        for v in tvids:
            blob[f"{v}::label"] = labels[v]
            for k, a in scores[v].items():
                blob[f"{v}::{k}"] = a
            if v in maps:
                blob[f"{v}::map"] = maps[v]
        np.savez_compressed(os.path.join(sdir, eval_name(ev) + ".npz"), **blob)
        main = {v: scores[v][variant] for v in tvids}
        out = {"auc": frame_auc(main, labels, norm=True), "auc_nonorm": frame_auc(main, labels, norm=False),
               "infer_s": infer_s, "infer_fps": n_frames / max(infer_s, 1e-6), "variant": variant}
        if ev["ds"] == "stc" and not ev.get("scene"):
            out["per_scene"] = {k: v["micro"] for k, v in per_scene_auc("stc", main, labels, norm=True).items()}
        res["evals_out"][eval_name(ev)] = out
        log(f"  eval {eval_name(ev)}: AUC micro {out['auc']['micro']:.4f} macro {out['auc']['macro']:.4f} "
            f"({infer_s:.0f}s)")
    if j["keep_map"] and hasattr(m, "state"):
        os.makedirs(os.path.join(ctx.out, "ckpt"), exist_ok=True)
        torch.save(m.state(), os.path.join(ctx.out, "ckpt", j["id"] + ".pt"))
    res["total_s"] = time.time() - t0
    return res


def parse_override(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["latent", "pixel", "v2", "v3"], required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--feat_root", default="")
    ap.add_argument("--cache_root", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--groups", nargs="*", help="run only these groups (main, loso, lowdata, abl_*)")
    ap.add_argument("--datasets", nargs="*", help="restrict to jobs whose train and eval datasets are in this list")
    ap.add_argument("--override", nargs="*", help="key=value applied to every job's params (e.g. steps=50)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    jobs = build_suite(a.suite, a.data_root)
    if a.groups:
        jobs = [j for j in jobs if j["group"] in a.groups or any(j["group"].startswith(g) for g in a.groups)]
    if a.datasets:
        keep = set(a.datasets)
        jobs = [j for j in jobs if j["train"]["ds"] in keep]
        for j in jobs:
            j["evals"] = [e for e in j["evals"] if e["ds"] in keep]
    # deterministic, cost-balanced sharding: round-robin over the ordered list
    mine = [j for k, j in enumerate(jobs) if k % a.num_shards == a.shard]
    if a.list:
        for j in mine:
            print(j["group"], j["id"], [eval_name(e) for e in j["evals"]])
        print(f"{len(mine)} jobs in shard {a.shard}/{a.num_shards} (suite total {len(jobs)})")
        return
    ctx = Ctx(a)
    rdir = os.path.join(a.out, "results")
    os.makedirs(rdir, exist_ok=True)
    override = parse_override(a.override)
    t_all = time.time()
    for k, j in enumerate(mine):
        path = os.path.join(rdir, j["id"] + ".json")
        if os.path.exists(path):
            continue
        print(f"[{a.shard}] job {k + 1}/{len(mine)} {j['group']} {j['id']}  (elapsed {time.time() - t_all:.0f}s)",
              flush=True)
        try:
            if j.get("v2"):
                from .adapt import run_job_v2
                res = run_job_v2(ctx, j, override, load_video_array, make_method, log=lambda s: print(s, flush=True))
            else:
                res = run_job(ctx, j, override, log=lambda s: print(s, flush=True))
        except Exception:
            traceback.print_exc()
            continue
        with open(path + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(path + ".tmp", path)
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print(f"[{a.shard}] shard finished in {time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
