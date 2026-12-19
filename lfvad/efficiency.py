"""Params / FLOPs / throughput of every method (streaming setting: one new frame per step).

    python -m lfvad.efficiency --methods latent knn unet ae --out R/efficiency.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from .backbones import FrozenBackbone
from .latent import DEFAULTS as LDEF, LatentPredictor
from .pixel import DEFAULTS as PDEF, UNet


def count_flops(fn) -> float:
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc:
            fn()
        return float(fc.get_total_flops())
    except Exception as e:  # pragma: no cover
        print("flop counting failed:", e)
        return float("nan")


@torch.no_grad()
def throughput(fn, batch: int, device: str, iters: int = 20) -> float:
    for _ in range(3):
        fn()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return batch * iters / (time.time() - t0)


def nparams(m):
    return sum(p.numel() for p in m.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["latent", "knn", "unet", "ae"])
    ap.add_argument("--backbone", default="dinov2_s")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = a.device
    amp = dict(device_type="cuda", dtype=torch.float16, enabled=dev.startswith("cuda"))
    res = {}
    if os.path.exists(a.out):
        res = json.load(open(a.out))
    if {"latent", "knn"} & set(a.methods):
        bb = FrozenBackbone(a.backbone, 8).to(dev)
        D, N, C = bb.dim, 64, LDEF["context"]
        img = lambda b: torch.randint(0, 255, (b, 3, 224, 224), dtype=torch.uint8, device=dev)
        x1 = img(1)
        bb_flops = count_flops(lambda: bb(x1))
        x32 = img(32)

        def run_bb():
            with torch.autocast(**amp):
                bb(x32)
        bb_fps = throughput(run_bb, 32, dev)
        res["backbone"] = {"name": a.backbone, "params": nparams(bb), "flops": bb_flops, "fps_b32": bb_fps}
        if "latent" in a.methods:
            pr = LatentPredictor(D, N, C, LDEF["d_model"], LDEF["depth"], LDEF["heads"], 0.0).to(dev).eval()
            c1 = torch.randn(1, C, N, D, device=dev)
            c32 = torch.randn(32, C, N, D, device=dev)
            pf = count_flops(lambda: pr(c1))

            def run_pr():
                with torch.autocast(**amp):
                    pr(c32)
            p_fps = throughput(run_pr, 32, dev)
            res["latent"] = {"params_trainable": nparams(pr), "params_total": nparams(pr) + nparams(bb),
                             "flops_head": pf, "flops_total": pf + bb_flops, "fps_head_b32": p_fps,
                             "fps_total_b32": 1.0 / (1.0 / bb_fps + 1.0 / p_fps)}
        if "knn" in a.methods:
            bank = torch.randn(16384, D, device=dev).half()
            q = torch.randn(32 * N, D, device=dev).half()
            k_fps = throughput(lambda: (q @ bank.T).max(1), 32, dev)
            kf = 2.0 * N * 16384 * D
            res["knn"] = {"params_trainable": 0, "params_total": nparams(bb), "flops_head": kf,
                          "flops_total": kf + bb_flops, "fps_head_b32": k_fps,
                          "fps_total_b32": 1.0 / (1.0 / bb_fps + 1.0 / k_fps)}
    for kind in ("unet", "ae"):
        if kind not in a.methods:
            continue
        S, C = PDEF["size"], PDEF["context"]
        m = (UNet(3 * C, 3, PDEF["base"], True) if kind == "unet" else UNet(3, 3, PDEF["base"], False)).to(dev).eval()
        cin = 3 * C if kind == "unet" else 3
        x1 = torch.randn(1, cin, S, S, device=dev)
        x32 = torch.randn(32, cin, S, S, device=dev)
        f = count_flops(lambda: m(x1))

        def run_m():
            with torch.autocast(**amp):
                m(x32)
        res[kind] = {"params_trainable": nparams(m), "params_total": nparams(m), "flops_total": f,
                     "fps_total_b32": throughput(run_m, 32, dev), "input": f"{S}x{S}"}
    res["device"] = torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
