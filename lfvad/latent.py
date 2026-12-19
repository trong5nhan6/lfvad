"""JEPA-style latent forecaster: predicts the frozen-backbone patch grid of frame t from frames t-C*s..t-s.

Anomaly score = prediction error in feature space ("energy"), computed per patch and aggregated per frame.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import Prefetcher, WindowSampler, context_indices, cosine_lr, set_seed

DEFAULTS = dict(context=4, d_model=256, depth=4, heads=4, dropout=0.1, steps=4000, batch=128,
                lr=3e-4, wd=0.05, warmup=200, pool_to=None)
SCORE_VARIANTS = ("l2_max", "l2_mean", "l2_top10", "cos_max", "cos_mean", "cos_top10")


def pool_grid(x: torch.Tensor, g_out) -> torch.Tensor:
    """x [..., N, D] with N = G*G -> [..., g_out^2, D] by average pooling."""
    if not g_out:
        return x
    *lead, n, d = x.shape
    g = int(round(n ** 0.5))
    if g_out == g:
        return x
    y = x.reshape(-1, g, g, d).permute(0, 3, 1, 2)
    y = F.adaptive_avg_pool2d(y, g_out).permute(0, 2, 3, 1).reshape(*lead, g_out * g_out, d)
    return y


class LatentPredictor(nn.Module):
    def __init__(self, dim: int, n_patches: int, context: int, d_model=256, depth=4, heads=4, dropout=0.1):
        super().__init__()
        self.C, self.N = context, n_patches
        self.inp = nn.Linear(dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, 1, n_patches, d_model))
        self.tpos = nn.Parameter(torch.zeros(1, context + 1, 1, d_model))
        self.query = nn.Parameter(torch.zeros(1, 1, n_patches, d_model))
        for p in (self.pos, self.tpos, self.query):
            nn.init.trunc_normal_(p, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, dim))

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        """ctx [B, C, N, D] (normalised features) -> prediction [B, N, D]."""
        b = ctx.shape[0]
        h = self.inp(ctx) + self.pos + self.tpos[:, : self.C]
        q = (self.query + self.pos + self.tpos[:, self.C:]).expand(b, -1, -1, -1)
        x = torch.cat([h, q], 1).flatten(1, 2)
        x = self.enc(x)
        return self.out(x[:, self.C * self.N:])


def frame_errors(pred: torch.Tensor, tgt: torch.Tensor):
    """Per-patch errors: l2 [B,N] (mean squared error over dims) and cos [B,N]."""
    l2 = (pred.float() - tgt.float()).pow(2).mean(-1)
    cos = 1 - F.cosine_similarity(pred.float(), tgt.float(), dim=-1)
    return l2, cos


def aggregate(err: torch.Tensor, prefix: str) -> dict:
    k = max(1, err.shape[1] // 10)
    return {f"{prefix}_max": err.max(1).values, f"{prefix}_mean": err.mean(1),
            f"{prefix}_top10": err.topk(k, dim=1).values.mean(1)}


class LatentMethod:
    def __init__(self, params: dict, device: str):
        self.p = {**DEFAULTS, **(params or {})}
        self.device = device
        self.model = None

    # ------------------------------------------------------------ training
    def fit(self, train_arrays: list, seed: int, log=print):
        p, dev = self.p, self.device
        set_seed(seed)
        C = p["context"]
        with torch.no_grad():
            probe = torch.from_numpy(np.array(train_arrays[0][:1])).float()
            probe = pool_grid(probe, p["pool_to"])
        N, Dm = probe.shape[-2], probe.shape[-1]
        # feature normalisation statistics
        rng = np.random.RandomState(seed)
        sample = []
        for a in train_arrays:
            idx = np.sort(rng.choice(len(a), size=min(len(a), 64), replace=False))
            sample.append(np.asarray(a[idx]))
        s = pool_grid(torch.from_numpy(np.concatenate(sample)).float(), p["pool_to"]).reshape(-1, Dm)
        self.mu, self.sd = s.mean(0).to(dev), (s.std(0) + 1e-4).to(dev)

        self.model = LatentPredictor(Dm, N, C, p["d_model"], p["depth"], p["heads"], p["dropout"]).to(dev)
        opt = torch.optim.AdamW(self.model.parameters(), lr=p["lr"], weight_decay=p["wd"])
        use_amp = dev.startswith("cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        pf = Prefetcher(lambda k: (lambda smp=WindowSampler(train_arrays, C, seed * 100 + k): smp.sample(p["batch"])))
        t0, run = time.time(), 0.0
        self.model.train()
        for step in range(p["steps"]):
            for g in opt.param_groups:
                g["lr"] = cosine_lr(step, p["steps"], p["lr"], p["warmup"])
            x = torch.from_numpy(pf.next()).to(dev, non_blocking=True).float()
            x = (pool_grid(x, p["pool_to"]) - self.mu) / self.sd
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred = self.model(x[:, :C])
            loss = F.mse_loss(pred.float(), x[:, C])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            run = 0.98 * run + 0.02 * loss.item() if step else loss.item()
            if (step + 1) % min(500, max(1, p["steps"] // 8)) == 0 or step + 1 == p["steps"]:
                log(f"    step {step + 1}/{p['steps']} loss {run:.4f} ({time.time() - t0:.0f}s)")
        pf.close()
        self.model.eval()
        return {"train_time_s": time.time() - t0, "final_loss": run,
                "n_params": sum(q.numel() for q in self.model.parameters())}

    # ------------------------------------------------------------ scoring
    @torch.no_grad()
    def score_video(self, arr: np.ndarray, stride: int, keep_map: bool = False, batch: int = 256) -> dict:
        p, dev = self.p, self.device
        C, T = p["context"], len(arr)
        out = {k: np.full(T, np.nan, np.float32) for k in SCORE_VARIANTS}
        maps = np.full((T, self.model.N), np.nan, np.float16) if keep_map else None
        start = stride * C
        for b0 in range(start, T, batch):
            idx = context_indices(T, C, stride, b0, min(T, b0 + batch))
            x = torch.from_numpy(np.asarray(arr[idx.ravel()])).to(dev).float()
            x = x.view(idx.shape[0], C + 1, *x.shape[1:])
            x = (pool_grid(x, p["pool_to"]) - self.mu) / self.sd
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.startswith("cuda")):
                pred = self.model(x[:, :C])
            l2, cos = frame_errors(pred, x[:, C])
            agg = {**aggregate(l2, "l2"), **aggregate(cos, "cos")}
            sl = slice(b0, b0 + idx.shape[0])
            for k, v in agg.items():
                out[k][sl] = v.cpu().numpy()
            if keep_map:
                maps[sl] = l2.cpu().numpy().astype(np.float16)
        return out, maps

    def state(self) -> dict:
        return {"params": self.p, "model": self.model.state_dict(), "mu": self.mu.cpu(), "sd": self.sd.cpu()}
