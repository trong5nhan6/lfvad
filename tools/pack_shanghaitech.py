"""Convert the re-split ShanghaiTech Campus archives (SHANGHAI/SHANGHAI_TRAIN + SHANGHAI/SHANGHAI_Test,
238/199 videos, weakly-supervised split of Zhong et al. 2019) back to the standard unsupervised split
and write it directly in the canonical lfvad layout (DATA_ROOT/stc/...).

Standard split = video name pattern:  XX_YYY  (3 digits)  -> 330 normal training videos
                                      XX_YYYY (4 digits)  -> 107 test videos (40,791 frames)

usage: python tools/pack_shanghaitech.py --zips "a.zip" "b.zip" --out DATA_ROOT [--train_stride 2]
"""
import argparse, io, json, os, re, sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lfvad.prepare import resize_short, fit_length  # noqa: E402

FRAME_RE = re.compile(r"SHANGHAI/[^/]+/frames/([^/]+)/([^/]+)\.jpg$")
LABEL_RE = re.compile(r"SHANGHAI/[^/]+/label/([^/]+)\.npy$")
_zips = {}


def _zip(path):
    import zipfile
    if path not in _zips:
        _zips[path] = zipfile.ZipFile(path)
    return _zips[path]


def _write(args):
    vid, zpath, names, out_dir, stride, short = args
    flag = os.path.join(out_dir, ".done")
    if os.path.exists(flag):
        return vid, int(open(flag).read())
    os.makedirs(out_dir, exist_ok=True)
    z = _zip(zpath)
    k = 0
    for i, n in enumerate(names):
        if i % stride:
            continue
        img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
        cv2.imwrite(os.path.join(out_dir, f"{k:05d}.jpg"), resize_short(img, short), [cv2.IMWRITE_JPEG_QUALITY, 95])
        k += 1
    with open(flag, "w") as f:
        f.write(str(len(names)))
    return vid, len(names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train_stride", type=int, default=2)
    ap.add_argument("--short_side", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    frames, labels = {}, {}
    for zp in a.zips:
        for n in _zip(zp).namelist():
            m = FRAME_RE.match(n)
            if m:
                frames.setdefault(m.group(1), (zp, []))[1].append(n)
            m = LABEL_RE.match(n)
            if m:
                labels[m.group(1)] = (zp, n)
    for v in frames:   # numeric frame order
        frames[v][1].sort(key=lambda n: int(re.search(r"(\d+)\.jpg$", n).group(1)))
    train = sorted(v for v in frames if re.fullmatch(r"\d\d_\d{3}", v))
    test = sorted(v for v in frames if re.fullmatch(r"\d\d_\d{4}", v))
    assert len(train) == 330 and len(test) == 107, (len(train), len(test))
    print(f"train {len(train)} videos, test {len(test)} videos")

    root = os.path.join(a.out, "stc")
    jobs = [(v, *frames[v], os.path.join(root, "train", v), a.train_stride, a.short_side) for v in train]
    jobs += [(v, *frames[v], os.path.join(root, "test", v), 1, a.short_side) for v in test]
    jobs.sort(key=lambda j: -len(j[2]))   # long videos first
    with Pool(a.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(_write, jobs)):
            if (i + 1) % 25 == 0 or i + 1 == len(jobs):
                print(f"  wrote {i + 1}/{len(jobs)} videos", flush=True)

    os.makedirs(os.path.join(root, "labels"), exist_ok=True)
    n_fr = n_abn = 0
    for v in test:
        n = len([f for f in os.listdir(os.path.join(root, "test", v)) if f.endswith(".jpg")])
        zp, ln = labels[v]
        lab = fit_length(np.load(io.BytesIO(_zip(zp).read(ln))).astype(np.uint8).ravel(), n, "stc", v)
        np.save(os.path.join(root, "labels", f"{v}.npy"), lab)
        n_fr += n; n_abn += int(lab.sum())
    meta = {"name": "stc", "train_stride": a.train_stride, "n_train_videos": len(train), "n_test_videos": len(test),
            "n_test_frames": n_fr, "n_test_abnormal": n_abn, "short_side": a.short_side}
    with open(os.path.join(root, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("done:", meta)


if __name__ == "__main__":
    main()
