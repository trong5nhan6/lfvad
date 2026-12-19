"""Non-predictive baseline: nearest-neighbour distance of each test patch to a bank of normal patches."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from .latent import pool_grid

DEFAULTS = dict(bank_size=16384, pool_to=None)
SCORE_VARIANTS = ("cos_max", "cos_mean", "cos_top10")


class KNNMethod:
    def __init__(self, params: dict, device: str):
        self.p = {**DEFAULTS, **(params or {})}
        self.device = device

    def fit(self, train_arrays: list, seed: int, log=print):
        t0 = time.time()
        rng = np.random.RandomState(seed)
        lens = np.array([len(a) for a in train_arrays])
        n_frames = int(min(lens.sum(), max(64, self.p["bank_size"] // 8)))
        vid = rng.choice(len(train_arrays), size=n_frames, p=lens / lens.sum())
        frames = [np.asarray(train_arrays[v][rng.randint(len(train_arrays[v]))]) for v in vid]
        x = pool_grid(torch.from_numpy(np.stack(frames)).float(), self.p["pool_to"])
        x = x.reshape(-1, x.shape[-1])
        if len(x) > self.p["bank_size"]:
            x = x[torch.from_numpy(rng.choice(len(x), self.p["bank_size"], replace=False))]
        self.bank = F.normalize(x, dim=-1).to(self.device).half()
        self.N = None
        return {"train_time_s": time.time() - t0, "bank": int(len(self.bank)), "n_params": 0}

    @torch.no_grad()
    def score_video(self, arr: np.ndarray, stride: int, keep_map: bool = False, batch: int = 256) -> dict:
        T = len(arr)
        out = {k: np.full(T, np.nan, np.float32) for k in SCORE_VARIANTS}
        maps = None
        for b0 in range(0, T, batch):
            x = torch.from_numpy(np.asarray(arr[b0: b0 + batch])).to(self.device).float()
            x = F.normalize(pool_grid(x, self.p["pool_to"]), dim=-1)
            b, n, d = x.shape
            sim = (x.reshape(-1, d).half() @ self.bank.T).float().max(1).values.view(b, n)
            err = 1 - sim
            k = max(1, n // 10)
            sl = slice(b0, b0 + b)
            out["cos_max"][sl] = err.max(1).values.cpu().numpy()
            out["cos_mean"][sl] = err.mean(1).cpu().numpy()
            out["cos_top10"][sl] = err.topk(k, 1).values.mean(1).cpu().numpy()
            if keep_map:
                if maps is None:
                    maps = np.full((T, n), np.nan, np.float16)
                maps[sl] = err.cpu().numpy().astype(np.float16)
        return out, maps
