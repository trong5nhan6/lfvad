"""Extract frozen-backbone patch-grid features for every frame of every video.

Output: FEAT_ROOT/<backbone>_g<grid>/<ds>/<split>/<vid>.npy  float16 [T, grid*grid, D]

    python -m lfvad.extract --data_root D --feat_root F --datasets ped2 avenue stc --backbone dinov2_s
"""
from __future__ import annotations

import argparse
import os
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import data as D
from .backbones import IMG_SIZE, FrozenBackbone


class FrameList(Dataset):
    def __init__(self, items):
        self.items = items  # list of (vid, path)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        vid, p = self.items[i]
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return torch.from_numpy(img).permute(2, 0, 1).contiguous(), i


def feat_tag(backbone: str, grid: int) -> str:
    return f"{backbone}_g{grid}"


def extract_split(model, data_root, feat_root, tag, ds, split, batch, workers, device):
    out_dir = D.feat_dir(feat_root, tag, ds, split)
    os.makedirs(out_dir, exist_ok=True)
    vids = [v for v in D.list_videos(data_root, ds, split) if not os.path.exists(os.path.join(out_dir, f"{v}.npy"))]
    if not vids:
        print(f"  {tag}/{ds}/{split}: already done")
        return
    items, counts = [], {}
    for v in vids:
        fps = D.frame_paths(data_root, ds, split, v)
        counts[v] = len(fps)
        items += [(v, p) for p in fps]
    dl = DataLoader(FrameList(items), batch_size=batch, num_workers=workers, shuffle=False,
                    pin_memory=device.startswith("cuda"))
    buf, cur, t0, done = [], None, time.time(), 0
    use_amp = device.startswith("cuda")

    def flush(v, chunks):
        arr = np.concatenate(chunks, 0).astype(np.float16)
        assert arr.shape[0] == counts[v], (v, arr.shape, counts[v])
        tmp = os.path.join(out_dir, f"{v}.tmp.npy")
        np.save(tmp, arr)
        os.replace(tmp, os.path.join(out_dir, f"{v}.npy"))

    for x, idx in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            f = model(x.to(device, non_blocking=True)).float().cpu().numpy()
        # split the batch at video boundaries
        vids_b = [items[i][0] for i in idx.tolist()]
        start = 0
        for j in range(1, len(vids_b) + 1):
            if j == len(vids_b) or vids_b[j] != vids_b[start]:
                v = vids_b[start]
                if cur is not None and v != cur:
                    flush(cur, buf)
                    buf = []
                cur = v
                buf.append(f[start:j])
                start = j
        done += len(vids_b)
        if done % (batch * 50) < batch:
            el = time.time() - t0
            print(f"  {tag}/{ds}/{split}: {done}/{len(items)} frames, {done / el:.0f} fps", flush=True)
    if cur is not None:
        flush(cur, buf)
    print(f"  {tag}/{ds}/{split}: {len(items)} frames in {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--feat_root", required=True)
    ap.add_argument("--datasets", nargs="+", default=["ped2", "avenue", "stc"])
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--backbone", nargs="+", default=["dinov2_s"], help="one or more backbones, run in sequence")
    ap.add_argument("--grid", type=int, default=8)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    for bb in a.backbone:
        model = FrozenBackbone(bb, a.grid).to(a.device)
        tag = feat_tag(bb, a.grid)
        print(f"backbone {bb} dim={model.dim} grid={a.grid} -> {tag}", flush=True)
        for ds in a.datasets:
            for split in a.splits:
                extract_split(model, a.data_root, a.feat_root, tag, ds, split, a.batch, a.workers, a.device)
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None


if __name__ == "__main__":
    main()
