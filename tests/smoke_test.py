"""End-to-end smoke test on tiny synthetic data (CPU, ~minutes, random-weight backbone).

    python tests/smoke_test.py WORK_DIR
"""
import os
import subprocess
import sys

import cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scipy.io import savemat


def make_video(n, h, w, abnormal=None, seed=0):
    rng = np.random.RandomState(seed)
    frames, x, y = [], rng.randint(10, w - 20), rng.randint(10, h - 20)
    for t in range(n):
        img = np.full((h, w, 3), 90, np.uint8)
        x = (x + 2) % (w - 12)
        cv2.rectangle(img, (x, y), (x + 10, y + 10), (200, 200, 200), -1)
        if abnormal is not None and abnormal[0] <= t < abnormal[1]:
            cv2.circle(img, (w // 2, h // 2), 12, (0, 0, 255), -1)
        frames.append(img)
    return frames


def write_frames(d, frames):
    os.makedirs(d, exist_ok=True)
    for i, f in enumerate(frames):
        cv2.imwrite(os.path.join(d, f"{i:04d}.jpg"), f)


def main(work):
    raw = os.path.join(work, "raw")
    # ped2 / avenue: Liu et al. layout + <ds>.mat intervals
    for ds, mat in (("ped2", "ped2.mat"), ("avenue", "avenue.mat")):
        for k in range(3):
            write_frames(f"{raw}/{ds}/training/frames/{k + 1:02d}", make_video(40, 60, 90, seed=k))
        gts = []
        for k in range(2):
            write_frames(f"{raw}/{ds}/testing/frames/{k + 1:02d}", make_video(50, 60, 90, (25, 40), seed=10 + k))
            gts.append(np.array([[26], [40]]))
        cell = np.empty((1, len(gts)), dtype=object)
        for i, g in enumerate(gts):
            cell[0, i] = g
        savemat(f"{raw}/{ds}/{mat}", {"gt": cell})
    # ShanghaiTech: training videos (.avi), testing frames, test_frame_mask
    root = f"{raw}/shanghaitech"
    os.makedirs(f"{root}/training/videos", exist_ok=True)
    for sc in ("01", "02", "03"):
        for k in range(2):
            vw = cv2.VideoWriter(f"{root}/training/videos/{sc}_{k + 1:03d}.avi", cv2.VideoWriter_fourcc(*"MJPG"), 10,
                                 (90, 60))
            for f in make_video(60, 60, 90, seed=int(sc) * 10 + k):
                vw.write(f)
            vw.release()
        vid = f"{sc}_{14 + int(sc):04d}"
        write_frames(f"{root}/testing/frames/{vid}", make_video(50, 60, 90, (20, 35), seed=int(sc) * 7))
        lab = np.zeros(50, np.uint8)
        lab[20:35] = 1
        os.makedirs(f"{root}/testing/test_frame_mask", exist_ok=True)
        np.save(f"{root}/testing/test_frame_mask/{vid}.npy", lab)

    data, feat, cache, out = (os.path.join(work, x) for x in ("data", "feat", "cache", "out"))
    py = [sys.executable, "-m"]
    run = lambda *a: subprocess.run(py + list(a), check=True)
    run("lfvad.prepare", "--raw", raw, "--inspect")
    run("lfvad.prepare", "--raw", raw, "--out", data, "--workers", "2")
    for bb in ("debug",):
        run("lfvad.extract", "--data_root", data, "--feat_root", feat, "--backbone", bb, "--batch", "16",
            "--workers", "0")
    # alias the debug features under the names used by the suites (smoke test only)
    import shutil
    for tag in ("dinov2_s_g8", "dinov2_b_g8", "clip_b16_g8", "resnet50_g8"):
        if not os.path.exists(os.path.join(feat, tag)):
            shutil.copytree(os.path.join(feat, "debug_g8"), os.path.join(feat, tag))
    from lfvad.pixel import cache_pixels
    cache_pixels(data, cache, ["ped2", "avenue", "stc"], size=128)
    ov = ["--override", "steps=30", "batch=8", "warmup=5"]
    for sh in (0, 1):
        run("lfvad.runner", "--suite", "latent", "--data_root", data, "--feat_root", feat, "--out", out + "1",
            "--shard", str(sh), "--num_shards", "2", *ov)
    run("lfvad.runner", "--suite", "pixel", "--data_root", data, "--cache_root", cache, "--out", out + "2",
        "--groups", "main", "loso", "lowdata", *ov, "base=8")
    for sh in (0, 1):   # suite v2 (few-shot calibration / adaptation), both parts
        run("lfvad.runner", "--suite", "v2", "--data_root", data, "--feat_root", feat, "--cache_root", cache,
            "--out", out + "3", "--shard", str(sh), "--num_shards", "2", *ov, "adapt_steps=5")
    run("lfvad.report_v2", "--runs", out + "3", "--out", os.path.join(work, "paper_v2"))
    run("lfvad.efficiency", "--methods", "latent", "knn", "--backbone", "debug", "--out", out + "1/efficiency_latent.json")
    run("lfvad.efficiency", "--methods", "unet", "ae", "--out", out + "2/efficiency_pixel.json")
    run("lfvad.report", "--runs", out + "1", out + "2", "--out", os.path.join(work, "paper"))
    run("lfvad.viz", "--runs", out + "1", out + "2", "--data_root", data, "--out", os.path.join(work, "paper", "figs"))
    print("SMOKE TEST OK")


if __name__ == "__main__":
    main(sys.argv[1])
