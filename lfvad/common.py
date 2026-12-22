"""Shared training utilities: seeding, LR schedule, threaded batch prefetching, window sampling."""
from __future__ import annotations

import math
import queue
import random
import threading

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr(step: int, total: int, base: float, warmup: int) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * p))


class WindowSampler:
    """Samples windows (i-C, ..., i-1, i) of consecutive array indices from a list of arrays."""

    def __init__(self, arrays: list, context: int, seed: int, dilation: int = 1):
        span = context * dilation
        self.arrays = [a for a in arrays if len(a) > span]
        if not self.arrays:
            raise ValueError("no training video is longer than the temporal context")
        n = np.array([len(a) - span for a in self.arrays], dtype=np.float64)
        self.p = n / n.sum()
        self.C, self.d, self.span = context, dilation, span
        self.rng = np.random.RandomState(seed)

    def sample(self, batch: int) -> np.ndarray:
        """Returns [B, C+1, ...] (last index = target frame)."""
        vids = self.rng.choice(len(self.arrays), size=batch, p=self.p)
        out = []
        for v in vids:
            a = self.arrays[v]
            i = self.rng.randint(self.span, len(a))
            out.append(np.asarray(a[i - self.span: i + 1: self.d]))
        return np.stack(out)


class Prefetcher:
    """Runs ``make_fn(thread_id)()`` repeatedly in background threads (one fn per thread)."""

    def __init__(self, make_fn, n_threads: int = 3, depth: int = 6):
        self.q = queue.Queue(maxsize=depth)
        self.stop = False

        def work(k):
            fn = make_fn(k)
            while not self.stop:
                item = fn()
                while not self.stop:
                    try:
                        self.q.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        continue

        self.threads = [threading.Thread(target=work, args=(k,), daemon=True) for k in range(n_threads)]
        for t in self.threads:
            t.start()

    def next(self):
        return self.q.get()

    def close(self):
        self.stop = True
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass


def context_indices(T: int, context: int, stride: int, start: int, end: int) -> np.ndarray:
    """For targets t in [start, end): rows [t - stride*C, ..., t - stride, t]."""
    t = np.arange(start, end)
    offs = np.arange(-context, 1) * stride
    return t[:, None] + offs[None, :]
