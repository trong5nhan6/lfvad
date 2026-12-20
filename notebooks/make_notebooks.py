"""Generates the two Kaggle notebooks (run: python notebooks/make_notebooks.py)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


CONFIG = r'''
# ============================ CONFIG — edit this cell ============================
GIT_URL    = "https://github.com/trong5nhan6/lfvad.git"   # repo containing the lfvad/ package
GIT_BRANCH = "main"

# Where the data comes from:
#   "prepared" (recommended): attach the Kaggle dataset made from lfvad_data.zip (Add Input -> Datasets).
#              It already holds ped2/ avenue/ stc/ in the canonical layout, so nothing is downloaded or converted.
#   "drive"  : raw archives on Google Drive (gdown), converted in the notebook
#   "kaggle" : raw archives attached as Kaggle datasets, converted in the notebook
DATA_SOURCE = "prepared"
PREPARED_DIR = ""         # "" = auto-detect (e.g. /kaggle/input/datasets/<user>/<dataset>/lfvad_data); a wrong path falls back to auto

# Google Drive: share each archive as "Anyone with the link" and paste the FILE ID
# (the part between /d/ and /view in the share link). zip, tar, tar.gz, tgz are supported.
DRIVE_FILES = {
    "ped2":         "",   # e.g. ped2.tar.gz  (Liu et al. OneDrive) or ped2.zip
    "avenue":       "",   # e.g. avenue.tar.gz
    "shanghaitech": "",   # e.g. shanghaitech.tar.gz
}
DRIVE_FOLDER_ID = ""      # alternative: one shared Drive folder holding all archives

# Kaggle: folders of attached datasets (Add Input -> Datasets), used when DATA_SOURCE == "kaggle"
KAGGLE_INPUT_DIRS = ["/kaggle/input"]

# Resume: folder with a previous run's output (attach the previous notebook version as input)
RESUME_FROM = ""          # e.g. "/kaggle/input/nb1-output/out_latent"

STEPS = 4000              # training steps per model (lower, e.g. 2500, if short on GPU time)
CLEAN_RAW = True          # delete downloaded archives / raw copies after conversion (saves ~20 GB)
SMOKE = False             # True = tiny run (few steps, only Ped2) to check the pipeline end-to-end
# =================================================================================
'''

SETUP = r'''
import os, sys, subprocess, shutil, glob, time, json
WORK = "/tmp/lfvad"                       # large, non-persistent scratch disk
OUTW = "/kaggle/working"                  # persistent outputs (downloadable)
os.makedirs(WORK, exist_ok=True)
REPO = f"{WORK}/repo"
if os.path.exists(REPO) and subprocess.run(["git", "-C", REPO, "pull", "--ff-only"]).returncode != 0:
    shutil.rmtree(REPO)                   # history changed (e.g. force-push): clone again
if not os.path.exists(REPO):
    subprocess.run(["git", "clone", "--depth", "1", "-b", GIT_BRANCH, GIT_URL, REPO], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown", "timm>=0.9.16"], check=True)
sys.path.insert(0, REPO)
os.chdir(REPO)
for p in ("/tmp", OUTW):
    t, u, f = shutil.disk_usage(p); print(f"{p}: free {f/1e9:.0f} GB")
try:
    subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv"])
except FileNotFoundError:
    print("no GPU visible!  (Kaggle: Settings -> Accelerator -> GPU T4 x2)")
'''

DOWNLOAD = r'''
DATASETS = ["ped2"] if SMOKE else ["ped2", "avenue", "stc"]
RAW = f"{WORK}/raw"
os.makedirs(RAW, exist_ok=True)

_HEAVY = {"train", "test", "labels", "frames", "scores", "ckpt", "results", "logs", "feat", "cache", "figs", "repo"}

def is_prepared(d):
    return bool(d) and all(os.path.exists(os.path.join(d, ds, "meta.json")) for ds in DATASETS)

def find_prepared(roots=("/kaggle/input", f"{WORK}/prepared"), max_depth=8):
    """Folder that directly holds <ds>/meta.json for every dataset in DATASETS (read-only input is fine)."""
    for root in roots:
        if not os.path.isdir(root):
            continue
        for cur, dirs, files in os.walk(root, followlinks=True):
            if is_prepared(cur):
                return cur
            depth = cur[len(root):].count(os.sep)
            dirs[:] = [] if depth >= max_depth else sorted(d for d in dirs if d not in _HEAVY)
    return None

def show_tree(root="/kaggle/input", max_depth=4):
    for cur, dirs, files in os.walk(root, followlinks=True):
        depth = cur[len(root):].count(os.sep)
        print("  " * depth + os.path.basename(cur) + "/", f"({len(dirs)} dirs, {len(files)} files)", sorted(files)[:3])
        dirs[:] = [] if depth >= max_depth or len(dirs) > 50 else sorted(dirs)

if DATA_SOURCE == "prepared":
    DATA = PREPARED_DIR if is_prepared(PREPARED_DIR) else None
    if PREPARED_DIR and not DATA:
        print(f"PREPARED_DIR={PREPARED_DIR!r} does not hold {DATASETS} -> auto-detecting")
    DATA = DATA or find_prepared()
    if not DATA:   # dataset uploaded but not unpacked by Kaggle: unzip the archive to /tmp
        zips = [z for z in glob.glob("/kaggle/input/**/*.zip", recursive=True) if "lfvad" in os.path.basename(z).lower()]
        for z in zips:
            print("unzipping", z); subprocess.run(["unzip", "-q", "-o", z, "-d", f"{WORK}/prepared"], check=True)
        DATA = find_prepared()
    if not DATA:
        show_tree()
        raise FileNotFoundError(f"no folder with {[d + '/meta.json' for d in DATASETS]} under /kaggle/input. "
                                "Attach the dataset (Add Input -> Datasets) or set PREPARED_DIR (tree printed above).")
    _need = []
    print("using prepared data at", DATA)
else:
    DATA = f"{WORK}/data"
    _need = [d for d in DATASETS if not os.path.exists(f"{DATA}/{d}/meta.json")]
    print("datasets still to prepare:", _need)

def extract(path, dst):
    print("extracting", path)
    if path.endswith(".zip"):
        subprocess.run(["unzip", "-q", "-o", path, "-d", dst], check=True)
    elif path.endswith((".tar.gz", ".tgz", ".tar")):
        subprocess.run(["tar", "-xf", path, "-C", dst], check=True)
    else:
        print("  (not an archive, skipped)")

if not _need:
    pass
elif DATA_SOURCE == "drive":
    import gdown
    arc = f"{WORK}/archives"; os.makedirs(arc, exist_ok=True)
    if DRIVE_FOLDER_ID:
        gdown.download_folder(id=DRIVE_FOLDER_ID, output=arc, quiet=False)
    for name, fid in DRIVE_FILES.items():
        if fid and not glob.glob(f"{arc}/{name}*"):
            out = gdown.download(id=fid, output=f"{arc}/", quiet=False)
            print("downloaded", out)
    for p in sorted(glob.glob(f"{arc}/**/*", recursive=True)):
        if os.path.isfile(p) and not os.path.exists(p + ".extracted"):
            extract(p, RAW); open(p + ".extracted", "w").close()
else:
    for d in KAGGLE_INPUT_DIRS:
        for e in os.listdir(d):
            src = os.path.join(d, e)
            if os.path.isdir(src) and not os.path.exists(os.path.join(RAW, e)):
                os.symlink(src, os.path.join(RAW, e))
            elif src.endswith((".zip", ".tar", ".tar.gz", ".tgz")):
                extract(src, RAW)
if _need:
    subprocess.run([sys.executable, "-m", "lfvad.prepare", "--raw", RAW, "--inspect"])
'''

PREPARE = r'''
if _need:
    subprocess.run([sys.executable, "-m", "lfvad.prepare", "--raw", RAW, "--out", DATA, "--datasets", *_need,
                    "--workers", "4"], check=True)
for ds in DATASETS:
    print(ds, json.load(open(f"{DATA}/{ds}/meta.json")))
if CLEAN_RAW and DATA_SOURCE != "prepared":   # free scratch disk: only the canonical copy in DATA is needed now
    shutil.rmtree(f"{WORK}/archives", ignore_errors=True)
    if DATA_SOURCE == "drive":
        shutil.rmtree(RAW, ignore_errors=True)
    print("free /tmp:", shutil.disk_usage("/tmp").free // 10**9, "GB")
'''

PARALLEL = r'''
def run_parallel(cmds, logdir, poll=60):
    """cmds: list of (gpu_id, [args]). Runs them concurrently, one process per GPU, and streams log tails."""
    os.makedirs(logdir, exist_ok=True)
    procs = []
    for k, (gpu, args) in enumerate(cmds):
        log = open(f"{logdir}/proc{k}.log", "a")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"}
        procs.append((subprocess.Popen([sys.executable, "-m", *args], stdout=log, stderr=subprocess.STDOUT,
                                       env=env, cwd=REPO), f"{logdir}/proc{k}.log"))
    t0 = time.time()
    while any(p.poll() is None for p, _ in procs):
        time.sleep(poll)
        print(f"--- {(time.time()-t0)/60:.1f} min ---")
        for p, lf in procs:
            lines = open(lf).read().splitlines()
            print(f"[{os.path.basename(lf)} rc={p.poll()}]", *lines[-3:], sep="\n  ")
    for p, lf in procs:
        if p.returncode != 0:
            print("FAILED:", lf); print(open(lf).read()[-3000:])
    return [p.returncode for p, _ in procs]

OVR = ["--override", "steps=60", "warmup=10", "batch=16"] if SMOKE else ["--override", f"steps={STEPS}"]
'''

NB1 = [
    md("""
# AMI 2027 — Notebook 1/2: latent forecasting + feature kNN

*Does Latent Forecasting Transfer? Cross-Scene Generalization of Feature-Space Prediction for Video Anomaly Detection*

This notebook runs: DINOv2 feature extraction (plus 3 backbones for the ablation), then the **latent** suite on 2 GPUs:
in-domain and cross-dataset, ShanghaiTech leave-one-scene-out, low-data, and ablations (context, size, grid, backbone).
It also measures efficiency. Results go to `/kaggle/working/out_latent`.

**Kaggle settings:** Accelerator **GPU T4 x2**, Internet **On**. To run all of it (about 6–9 h), use **Save Version → Save & Run All**.
Then attach the output to Notebook 2 for the final tables.
"""),
    code(CONFIG),
    code(SETUP),
    md("## 1. Data: download and convert to the canonical layout"),
    code(DOWNLOAD),
    code(PREPARE),
    code(PARALLEL),
    md("## 2. Feature extraction (GPU 0: DINOv2-S on all datasets · GPU 1: ablation backbones on Ped2 + Avenue)"),
    code(r'''
FEAT = f"{WORK}/feat"
abl_ds = [d for d in DATASETS if d in ("ped2", "avenue")]
cmds = [(0, ["lfvad.extract", "--data_root", DATA, "--feat_root", FEAT, "--backbone", "dinov2_s",
             "--datasets", *DATASETS, "--batch", "128", "--workers", "4"])]
if not SMOKE:
    cmds.append((1, ["lfvad.extract", "--data_root", DATA, "--feat_root", FEAT, "--backbone", "dinov2_b", "clip_b16",
                     "resnet50", "--datasets", *abl_ds, "--batch", "128", "--workers", "2"]))
rc = run_parallel(cmds, f"{OUTW}/logs/extract", poll=30)
print("return codes", rc)
!du -sh {FEAT}/*
'''),
    md("## 3. Experiments (2 shards = 2 GPUs, resumable)"),
    code(r'''
OUT = f"{OUTW}/out_latent"
os.makedirs(OUT, exist_ok=True)
if RESUME_FROM and os.path.exists(RESUME_FROM):
    shutil.copytree(RESUME_FROM, OUT, dirs_exist_ok=True); print("resumed from", RESUME_FROM)
base = ["lfvad.runner", "--suite", "latent", "--data_root", DATA, "--feat_root", FEAT, "--out", OUT, *OVR]
if SMOKE:
    base += ["--datasets", "ped2", "--groups", "main", "abl_context"]
subprocess.run([sys.executable, "-m", *base, "--list", "--num_shards", "2"])
'''),
    code(r'''
rc = run_parallel([(0, base + ["--shard", "0", "--num_shards", "2"]),
                   (1, base + ["--shard", "1", "--num_shards", "2"])], f"{OUTW}/logs/latent", poll=300)
print("return codes", rc, "| results:", len(glob.glob(f"{OUT}/results/*.json")))
'''),
    md("## 4. Efficiency, preliminary tables and qualitative figures"),
    code(r'''
subprocess.run([sys.executable, "-m", "lfvad.efficiency", "--methods", "latent", "knn", "--backbone", "dinov2_s",
                "--out", f"{OUT}/efficiency_latent.json"], check=True)
PAPER = f"{OUTW}/paper_latent"
subprocess.run([sys.executable, "-m", "lfvad.report", "--runs", OUT, "--out", PAPER], check=True)
subprocess.run([sys.executable, "-m", "lfvad.viz", "--runs", OUT, "--data_root", DATA, "--out", f"{PAPER}/figs"])
from IPython.display import Markdown, display
display(Markdown(open(f"{PAPER}/tables.md", encoding="utf-8").read()))
'''),
    code(r'''
# Free up /kaggle/working space (checkpoints are small; per-frame scores are needed by the report)
!du -sh {OUT}/* {PAPER}
!cd {OUTW} && zip -qr out_latent.zip out_latent paper_latent logs && ls -lh out_latent.zip
'''),
]

NB2 = [
    md("""
# AMI 2027 — Notebook 2/2: pixel-space baselines + final merged report

This notebook runs the **pixel** suite on 2 GPUs: a U-Net future-frame predictor (FFP-style, without flow or GAN)
and a convolutional auto-encoder. The protocols are the same as Notebook 1: in-domain and cross-dataset, LOSO, low-data.
It also measures efficiency.

If the output of Notebook 1 is attached (`NB1_OUTPUT`), the last section builds the **final tables and figures for the paper**
in `/kaggle/working/paper`.

**Kaggle settings:** GPU **T4 x2**, Internet **On**, **Save & Run All** (about 3–5 h).
"""),
    code(CONFIG + '\n# Output folder of Notebook 1 (Add Input -> Notebook output), for the final merged report\nNB1_OUTPUT = ""   # e.g. "/kaggle/input/ami-nb1-latent/out_latent"\n'),
    code(SETUP),
    md("## 1. Data"),
    code(DOWNLOAD),
    code(PREPARE),
    code(PARALLEL),
    md("## 2. Pixel cache (128×128 RGB uint8)"),
    code(r'''
CACHE = f"{WORK}/cache"
from lfvad.pixel import cache_pixels
cache_pixels(DATA, CACHE, DATASETS, size=128)
!du -sh {CACHE}/*
'''),
    md("## 3. Experiments (2 shards = 2 GPUs, resumable)"),
    code(r'''
OUT = f"{OUTW}/out_pixel"
os.makedirs(OUT, exist_ok=True)
if RESUME_FROM and os.path.exists(RESUME_FROM):
    shutil.copytree(RESUME_FROM, OUT, dirs_exist_ok=True); print("resumed from", RESUME_FROM)
base = ["lfvad.runner", "--suite", "pixel", "--data_root", DATA, "--cache_root", CACHE, "--out", OUT, *OVR]
if SMOKE:
    base += ["--datasets", "ped2", "--groups", "main"]
subprocess.run([sys.executable, "-m", *base, "--list", "--num_shards", "2"])
'''),
    code(r'''
rc = run_parallel([(0, base + ["--shard", "0", "--num_shards", "2"]),
                   (1, base + ["--shard", "1", "--num_shards", "2"])], f"{OUTW}/logs/pixel", poll=300)
print("return codes", rc, "| results:", len(glob.glob(f"{OUT}/results/*.json")))
'''),
    md("## 4. Efficiency + final report (merges Notebook 1 if attached)"),
    code(r'''
subprocess.run([sys.executable, "-m", "lfvad.efficiency", "--methods", "unet", "ae",
                "--out", f"{OUT}/efficiency_pixel.json"], check=True)
runs = [OUT] + ([NB1_OUTPUT] if NB1_OUTPUT and os.path.exists(NB1_OUTPUT) else [])
print("merging runs:", runs)
PAPER = f"{OUTW}/paper"
subprocess.run([sys.executable, "-m", "lfvad.report", "--runs", *runs, "--out", PAPER], check=True)
subprocess.run([sys.executable, "-m", "lfvad.viz", "--runs", *runs, "--data_root", DATA, "--out", f"{PAPER}/figs"])
from IPython.display import Markdown, display, Image
display(Markdown(open(f"{PAPER}/tables.md", encoding="utf-8").read()))
for p in sorted(glob.glob(f"{PAPER}/figs/*.png")):
    print(p); display(Image(p, width=700))
'''),
    code(r'''
!cd {OUTW} && zip -qr out_pixel.zip out_pixel paper logs && ls -lh out_pixel.zip
'''),
]


def save(cells, name):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print("wrote", name)


if __name__ == "__main__":
    save(NB1, "01_latent_knn.ipynb")
    save(NB2, "02_pixel_baselines_and_report.ipynb")
