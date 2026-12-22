"""Pixel-space baselines.

* ``unet``: future-frame prediction (Liu et al. CVPR'18 style U-Net, intensity + gradient loss,
  without optical flow / adversarial terms to fit the compute budget). Score = -PSNR.
* ``ae``  : convolutional auto-encoder reconstructing the current frame. Score = -PSNR.

Frames are cached once as uint8 arrays [T, S, S, 3] (``cache_pixels``).
"""
from __future__ import annotations

import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data as D
from .common import Prefetcher, WindowSampler, context_indices, cosine_lr, set_seed

DEFAULTS = dict(context=4, size=128, steps=6000, batch=16, lr=2e-4, warmup=200, base=32,
                adapt_steps=300, adapt_lr_mult=0.3)
SCORE_VARIANTS = ("psnr", "patch_max")


# ------------------------------------------------------------------ cache
def cache_path(cache_root, ds, split, vid, size):
    return os.path.join(cache_root, f"pix{size}", ds, split, f"{vid}.npy")


def cache_pixels(data_root, cache_root, datasets, size=128, splits=("train", "test")):
    for ds in datasets:
        for split in splits:
            vids = D.list_videos(data_root, ds, split)
            t0 = time.time()
            for i, v in enumerate(vids):
                p = cache_path(cache_root, ds, split, v, size)
                if os.path.exists(p):
                    continue
                os.makedirs(os.path.dirname(p), exist_ok=True)
                fr = [cv2.cvtColor(cv2.resize(cv2.imread(f, cv2.IMREAD_COLOR), (size, size),
                                              interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                      for f in D.frame_paths(data_root, ds, split, v)]
                np.save(p + ".tmp.npy", np.stack(fr))
                os.replace(p + ".tmp.npy", p)
            print(f"  pix{size}/{ds}/{split}: {len(vids)} videos ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------ models
def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, cin, cout=3, base=32, skips=True):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.skips = skips
        self.e1, self.e2, self.e3, self.e4 = block(cin, c[0]), block(c[0], c[1]), block(c[1], c[2]), block(c[2], c[3])
        self.u3 = nn.ConvTranspose2d(c[3], c[2], 2, 2)
        self.d3 = block(c[2] * (2 if skips else 1), c[2])
        self.u2 = nn.ConvTranspose2d(c[2], c[1], 2, 2)
        self.d2 = block(c[1] * (2 if skips else 1), c[1])
        self.u1 = nn.ConvTranspose2d(c[1], c[0], 2, 2)
        self.d1 = block(c[0] * (2 if skips else 1), c[0])
        self.head = nn.Conv2d(c[0], cout, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        cat = (lambda a, b: torch.cat([a, b], 1)) if self.skips else (lambda a, b: a)
        d = self.d3(cat(self.u3(e4), e3))
        d = self.d2(cat(self.u2(d), e2))
        d = self.d1(cat(self.u1(d), e1))
        return torch.tanh(self.head(d))


def gradient_loss(pred, tgt):
    def grads(x):
        return (x[..., :, 1:] - x[..., :, :-1]).abs(), (x[..., 1:, :] - x[..., :-1, :]).abs()
    px, py = grads(pred)
    tx, ty = grads(tgt)
    return (px - tx).abs().mean() + (py - ty).abs().mean()


def to_tensor(x_uint8: np.ndarray, dev) -> torch.Tensor:
    """[B, K, S, S, 3] uint8 -> [B, K, 3, S, S] in [-1, 1]."""
    t = torch.from_numpy(x_uint8).to(dev, non_blocking=True).float()
    return t.permute(0, 1, 4, 2, 3) / 127.5 - 1.0


class PixelMethod:
    def __init__(self, kind: str, params: dict, device: str):
        assert kind in ("unet", "ae")
        self.kind = kind
        self.p = {**DEFAULTS, **(params or {})}
        if kind == "ae":
            self.p["context"] = 0
        self.device = device

    def _build(self):
        C = self.p["context"]
        if self.kind == "unet":
            return UNet(3 * C, 3, self.p["base"], skips=True)
        return UNet(3, 3, self.p["base"], skips=False)  # plain conv auto-encoder (no skip connections)

    def _forward(self, x):
        """x [B, C+1, 3, S, S] -> (pred, target)."""
        C = self.p["context"]
        if self.kind == "unet":
            return self.model(x[:, :C].flatten(1, 2)), x[:, C]
        return self.model(x[:, 0]), x[:, 0]

    def fit(self, train_arrays: list, seed: int, log=print):
        p = self.p
        set_seed(seed)
        self.model = self._build().to(self.device)
        return self._train(train_arrays, seed, p["steps"], p["lr"], p["warmup"], 1, log)

    def _train(self, arrays, seed, steps, lr, warmup, dilation, log):
        p, dev = self.p, self.device
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        use_amp = dev.startswith("cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        C = p["context"]
        pf = Prefetcher(lambda k: (lambda smp=WindowSampler(arrays, C, seed * 100 + k, dilation):
                                   smp.sample(p["batch"])))
        t0, run = time.time(), 0.0
        self.model.train()
        for step in range(steps):
            for g in opt.param_groups:
                g["lr"] = cosine_lr(step, steps, lr, warmup)
            x = to_tensor(pf.next(), dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred, tgt = self._forward(x)
            pred = pred.float()
            loss = F.mse_loss(pred, tgt) + gradient_loss(pred, tgt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run = 0.98 * run + 0.02 * loss.item() if step else loss.item()
            if (step + 1) % min(500, max(1, steps // 8)) == 0 or step + 1 == steps:
                log(f"    step {step + 1}/{steps} loss {run:.4f} ({time.time() - t0:.0f}s)")
        pf.close()
        self.model.eval()
        return {"train_time_s": time.time() - t0, "final_loss": run,
                "n_params": sum(q.numel() for q in self.model.parameters())}

    def snapshot(self):
        return {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def restore(self, snap):
        self.model.load_state_dict(snap)

    def adapt(self, arrays: list, seed: int, dilation: int = 1, log=print) -> dict:
        p = self.p
        steps = int(p["adapt_steps"])
        return self._train(arrays, seed + 7, steps, p["lr"] * p["adapt_lr_mult"], max(1, steps // 10), dilation, log)

    @torch.no_grad()
    def score_video(self, arr: np.ndarray, stride: int, keep_map: bool = False, batch: int = 64) -> dict:
        p, dev = self.p, self.device
        C, T = p["context"], len(arr)
        out = {k: np.full(T, np.nan, np.float32) for k in SCORE_VARIANTS}
        maps = np.full((T, 64), np.nan, np.float16) if keep_map else None
        start = stride * C
        for b0 in range(start, T, batch):
            idx = context_indices(T, C, stride, b0, min(T, b0 + batch))
            x = np.asarray(arr[idx.ravel()]).reshape(idx.shape[0], C + 1, *arr.shape[1:])
            x = to_tensor(x, dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.startswith("cuda")):
                pred, tgt = self._forward(x)
            err = (pred.float() - tgt).pow(2).mean(1, keepdim=True)  # [B,1,S,S]
            mse = err.flatten(1).mean(1)
            psnr = 10 * torch.log10(4.0 / (mse + 1e-8))
            pm = F.adaptive_avg_pool2d(err, 8).flatten(1)  # [B,64]
            sl = slice(b0, b0 + idx.shape[0])
            out["psnr"][sl] = (-psnr).cpu().numpy()
            out["patch_max"][sl] = pm.max(1).values.cpu().numpy()
            if keep_map:
                maps[sl] = pm.cpu().numpy().astype(np.float16)
        return out, maps

    def state(self) -> dict:
        return {"params": self.p, "kind": self.kind, "model": self.model.state_dict()}
