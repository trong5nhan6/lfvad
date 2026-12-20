"""Convert raw VAD datasets (any of the common layouts) into the canonical layout.

Supported raw layouts (auto-detected):
  * Liu et al. CVPR'18 / MNAD style:  <ds>/training/frames/<vid>/*.jpg, <ds>/testing/frames/<vid>/*.jpg
  * Frame dirs without the "frames" level: <ds>/training/<vid>/*.jpg
  * Videos: <ds>/training/videos/*.avi  or  training_videos/*.avi (CUHK Avenue official zip)

Supported label sources for the test split (first one found wins):
  1. ``test_frame_mask/<vid>.npy``           (ShanghaiTech, Liu et al.)
  2. ``*.mat`` with key ``gt`` (cell of 2xK [start; end] 1-indexed intervals)  e.g. ped2.mat, avenue.mat
  3. ``frame_labels_<ds>.npy``               (MNAD style, all test videos concatenated)
  4. ``testing_label_mask/<n>_label.mat``    (CUHK Avenue official ground truth, key ``volLabel``)

Usage::

    python -m lfvad.prepare --raw /kaggle/tmp/raw --out /kaggle/tmp/data --datasets ped2 avenue stc
    python -m lfvad.prepare --raw /kaggle/tmp/raw --inspect      # print what was found
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from multiprocessing import Pool

import cv2
import numpy as np

from .data import IMG_EXTS

VID_EXTS = (".avi", ".mp4", ".mkv", ".mov")
ALIASES = {
    "ped2": ["ped2", "ucsdped2", "ucsdpedestrian2", "uscdped2"],
    "avenue": ["avenue", "avenuedataset", "cuhkavenue"],
    "stc": ["shanghaitech", "shanghaitechcampus", "stc", "shanghai", "shanghaitechdataset"],
}
TRAIN_NAMES = {"training", "train", "trainingvideos", "trainvideos", "trainingframes"}
TEST_NAMES = {"testing", "test", "testingvideos", "testvideos", "testingframes"}
SKIP_DIR_PAT = re.compile(r"(_gt$|mask|label|^videos$|^frames$)", re.I)


def norm(name: str) -> str:
    return re.sub(r"[\s_\-\.]", "", name.lower())


def has_images(d: str) -> bool:
    try:
        return any(f.lower().endswith(IMG_EXTS) and not f.startswith("._") for f in os.listdir(d))
    except OSError:
        return False


def walk_dirs(root: str, max_depth: int):
    root_depth = root.rstrip(os.sep).count(os.sep)
    for cur, dirs, _ in os.walk(root):
        if cur.count(os.sep) - root_depth >= max_depth:
            dirs[:] = []
        yield cur, dirs


def find_dataset_root(raw: str, ds: str) -> str | None:
    """Directory whose name matches an alias of ``ds`` and that contains train/test splits."""
    aliases = set(ALIASES[ds])
    cands = []
    for cur, dirs in walk_dirs(raw, 5):
        if norm(os.path.basename(cur)) in aliases or any(norm(os.path.basename(cur)).startswith(a) for a in aliases):
            if find_split_dir(cur, TRAIN_NAMES) and find_split_dir(cur, TEST_NAMES):
                cands.append(cur)
    if not cands:
        return None
    return sorted(cands, key=lambda p: p.count(os.sep))[0]


def find_split_dir(ds_root: str, names: set) -> str | None:
    for cur, dirs in walk_dirs(ds_root, 3):
        if norm(os.path.basename(cur)) in names and cur != ds_root:
            return cur
    return None


def list_sources(split_dir: str) -> list:
    """Return sorted [(vid, 'frames', [paths]) | (vid, 'video', path)]."""
    base = split_dir
    if os.path.isdir(os.path.join(split_dir, "frames")):
        base = os.path.join(split_dir, "frames")
    out = []
    for name in sorted(os.listdir(base)):
        p = os.path.join(base, name)
        if os.path.isdir(p) and not SKIP_DIR_PAT.search(name) and has_images(p):
            frames = sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(IMG_EXTS) and not f.startswith("._"))
            out.append((name, "frames", frames))
    if out:
        return out
    for vdir in (base, os.path.join(split_dir, "videos")):
        if os.path.isdir(vdir):
            vids = sorted(f for f in os.listdir(vdir) if f.lower().endswith(VID_EXTS) and not f.startswith("._"))
            if vids:
                return [(os.path.splitext(f)[0], "video", os.path.join(vdir, f)) for f in vids]
    return []


def resize_short(img: np.ndarray, short: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = short / min(h, w)
    if s >= 1.0:
        return img
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)


def _write_video(args):
    vid, kind, src, out_dir, stride, short = args
    os.makedirs(out_dir, exist_ok=True)
    done_flag = os.path.join(out_dir, ".done")
    if os.path.exists(done_flag):
        return vid, int(open(done_flag).read())
    n_orig, k = 0, 0
    if kind == "frames":
        for i, fp in enumerate(src):
            n_orig += 1
            if i % stride:
                continue
            img = cv2.imread(fp, cv2.IMREAD_COLOR)
            cv2.imwrite(os.path.join(out_dir, f"{k:05d}.jpg"), resize_short(img, short), [cv2.IMWRITE_JPEG_QUALITY, 95])
            k += 1
    else:
        cap = cv2.VideoCapture(src)
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            n_orig += 1
            if i % stride == 0:
                cv2.imwrite(os.path.join(out_dir, f"{k:05d}.jpg"), resize_short(img, short), [cv2.IMWRITE_JPEG_QUALITY, 95])
                k += 1
            i += 1
        cap.release()
    with open(done_flag, "w") as f:
        f.write(str(n_orig))
    return vid, n_orig


# ------------------------------------------------------------------ labels
def _mat_gt_intervals(path: str):
    from scipy.io import loadmat
    try:
        m = loadmat(path)
    except Exception:
        return None
    if "gt" not in m:
        return None
    gt = m["gt"]
    cells = [gt.flat[i] for i in range(gt.size)] if gt.dtype == object else [gt]
    out = []
    for c in cells:
        a = np.asarray(c, dtype=np.int64)
        if a.ndim == 1:
            a = a.reshape(2, -1)
        if a.shape[0] != 2 and a.shape[1] == 2:
            a = a.T
        out.append(a)
    return out


def find_labels(raw: str, ds_root: str, ds: str, test_vids: list, n_frames: dict) -> dict:
    aliases = ALIASES[ds]
    # 1. test_frame_mask/<vid>.npy
    for cur, dirs in walk_dirs(ds_root, 4):
        if os.path.basename(cur) == "test_frame_mask":
            labs = {}
            for v in test_vids:
                p = os.path.join(cur, f"{v}.npy")
                if os.path.exists(p):
                    labs[v] = np.load(p).astype(np.uint8).ravel()
            if len(labs) == len(test_vids):
                return labs, f"test_frame_mask ({cur})"
    # 2. *.mat with 'gt'
    mats = sorted(glob.glob(os.path.join(raw, "**", "*.mat"), recursive=True))
    mats = [m for m in mats if any(a in norm(os.path.basename(m)) for a in aliases)] + mats
    for m in mats:
        iv = _mat_gt_intervals(m)
        if iv is not None and len(iv) == len(test_vids):
            labs = {}
            for v, a in zip(test_vids, iv):
                lab = np.zeros(n_frames[v], dtype=np.uint8)
                for s, e in a.T:
                    lab[max(0, s - 1): min(n_frames[v], e)] = 1
                labs[v] = lab
            return labs, f"mat intervals ({m})"
    # 3. frame_labels_<ds>.npy (concatenated)
    for p in glob.glob(os.path.join(raw, "**", "frame_labels_*.npy"), recursive=True):
        if any(a in norm(os.path.basename(p)) for a in aliases):
            flat = np.load(p).astype(np.uint8).ravel()
            if flat.size == sum(n_frames[v] for v in test_vids):
                labs, o = {}, 0
                for v in test_vids:
                    labs[v] = flat[o: o + n_frames[v]]
                    o += n_frames[v]
                return labs, f"concatenated npy ({p})"
    # 4. CUHK Avenue official testing_label_mask/<n>_label.mat (volLabel)
    for p in glob.glob(os.path.join(raw, "**", "testing_label_mask"), recursive=True):
        from scipy.io import loadmat
        labs = {}
        for v in test_vids:
            cand = glob.glob(os.path.join(p, f"{int(v) if v.isdigit() else v}_label.mat"))
            if not cand:
                break
            vol = loadmat(cand[0])["volLabel"]
            labs[v] = np.array([int(np.asarray(vol.flat[i]).sum() > 0) for i in range(vol.size)], dtype=np.uint8)
        if len(labs) == len(test_vids):
            return labs, f"volLabel masks ({p})"
    raise RuntimeError(
        f"[{ds}] No frame-level labels found under {raw}. Expected one of: test_frame_mask/<vid>.npy, "
        f"<ds>.mat with 'gt', frame_labels_<ds>.npy, testing_label_mask/<n>_label.mat. "
        f"Run with --inspect to see what was found.")


def fit_length(lab: np.ndarray, n: int, ds: str, vid: str) -> np.ndarray:
    if lab.size == n:
        return lab
    if abs(lab.size - n) <= 3:
        print(f"  [warn] {ds}/{vid}: label length {lab.size} != frames {n}, trimming/padding")
        return lab[:n] if lab.size > n else np.pad(lab, (0, n - lab.size), mode="edge")
    raise RuntimeError(f"{ds}/{vid}: label length {lab.size} != number of frames {n}")


# ------------------------------------------------------------------ main
def prepare(raw: str, out: str, ds: str, short: int, train_stride: int, workers: int):
    ds_root = find_dataset_root(raw, ds)
    if ds_root is None:
        raise RuntimeError(f"[{ds}] dataset folder not found under {raw} (aliases: {ALIASES[ds]})")
    tr_dir, te_dir = find_split_dir(ds_root, TRAIN_NAMES), find_split_dir(ds_root, TEST_NAMES)
    tr, te = list_sources(tr_dir), list_sources(te_dir)
    print(f"[{ds}] root={ds_root}\n  train: {len(tr)} videos ({tr[0][1] if tr else '-'}) from {tr_dir}"
          f"\n  test : {len(te)} videos ({te[0][1] if te else '-'}) from {te_dir}")
    if not tr or not te:
        raise RuntimeError(f"[{ds}] no train/test videos found")
    jobs = [(v, k, s, os.path.join(out, ds, "train", v), train_stride, short) for v, k, s in tr]
    jobs += [(v, k, s, os.path.join(out, ds, "test", v), 1, short) for v, k, s in te]
    with Pool(workers) as pool:
        res = dict()
        for i, (vid, n) in enumerate(pool.imap_unordered(_write_video, jobs)):
            res[(vid, i)] = n
            if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                print(f"  wrote {i + 1}/{len(jobs)} videos", flush=True)
    test_vids = [v for v, _, _ in te]
    n_frames = {v: len([f for f in os.listdir(os.path.join(out, ds, "test", v)) if f.endswith(".jpg")]) for v in test_vids}
    labs, src = find_labels(raw, ds_root, ds, test_vids, n_frames)
    print(f"  labels from: {src}")
    os.makedirs(os.path.join(out, ds, "labels"), exist_ok=True)
    n_abn = 0
    for v in test_vids:
        lab = fit_length(labs[v], n_frames[v], ds, v)
        n_abn += int(lab.sum())
        np.save(os.path.join(out, ds, "labels", f"{v}.npy"), lab)
    meta = {"name": ds, "train_stride": train_stride, "n_train_videos": len(tr), "n_test_videos": len(te),
            "n_test_frames": int(sum(n_frames.values())), "n_test_abnormal": n_abn, "short_side": short}
    with open(os.path.join(out, ds, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"  done: {meta}")


def inspect(raw: str, depth: int = 4):
    for cur, dirs in walk_dirs(raw, depth):
        files = os.listdir(cur)
        n_img = sum(f.lower().endswith(IMG_EXTS) for f in files)
        n_vid = sum(f.lower().endswith(VID_EXTS) for f in files)
        others = [f for f in files if f.lower().endswith((".mat", ".npy"))][:3]
        lvl = cur[len(raw):].count(os.sep)
        if len(dirs) > 30:
            print("  " * lvl + f"{os.path.basename(cur)}/  ({len(dirs)} subdirs, e.g. {sorted(dirs)[:3]})")
            dirs[:] = sorted(dirs)[:1]
        else:
            print("  " * lvl + f"{os.path.basename(cur)}/  imgs={n_img} vids={n_vid} {others}")
    for ds in ALIASES:
        print(ds, "->", find_dataset_root(raw, ds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out")
    ap.add_argument("--datasets", nargs="+", default=["ped2", "avenue", "stc"])
    ap.add_argument("--short_side", type=int, default=256)
    ap.add_argument("--stc_train_stride", type=int, default=2,
                    help="keep every k-th ShanghaiTech training frame (270k frames otherwise)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.inspect:
        inspect(a.raw)
        return
    for ds in a.datasets:
        if os.path.exists(os.path.join(a.out, ds, "meta.json")) and not a.force:
            print(f"[{ds}] already prepared ({os.path.join(a.out, ds)}), skipping (use --force to redo)")
            continue
        prepare(a.raw, a.out, ds, a.short_side, a.stc_train_stride if ds == "stc" else 1, a.workers)


if __name__ == "__main__":
    main()
