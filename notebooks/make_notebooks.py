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
RESUME_FROM = "auto"      # "auto" = attached input folder named out_latent/out_pixel with results/ (from a previous run,
                          # e.g. a dataset made from that run's output); "" = start fresh; or an explicit path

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

def find_run_dir(name, root="/kaggle/input", max_depth=8):
    """Attached folder called `name` (out_latent / out_pixel) holding results/*.json; the one with most results wins."""
    best, n_best = "", 0
    for cur, dirs, files in os.walk(root, followlinks=True):
        if os.path.basename(cur) == name and os.path.isdir(os.path.join(cur, "results")):
            n = len(glob.glob(os.path.join(cur, "results", "*.json")))
            if n > n_best:
                best, n_best = cur, n
            dirs[:] = []
            continue
        depth = cur[len(root):].count(os.sep)
        dirs[:] = [] if depth >= max_depth else [d for d in dirs if d not in _HEAVY or d == name]
    if best:
        print(f"found {name} with {n_best} finished jobs: {best}")
    return best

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
try:   # number of visible GPUs (T4 x2 -> 2, P100 -> 1); works without importing torch here
    N_GPU = len([l for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines()
                 if l.startswith("GPU")])
except FileNotFoundError:
    N_GPU = 0
print("GPUs visible:", N_GPU, "" if N_GPU >= 2 else "-> commands meant for 2 GPUs run one after another on GPU 0")

def run_parallel(cmds, logdir, poll=60):
    """cmds: list of (gpu_id, [args]). One process at a time per physical GPU, all GPUs busy in parallel.
    With fewer GPUs than requested (e.g. a single P100), commands for GPU k run on GPU k % N_GPU in sequence."""
    os.makedirs(logdir, exist_ok=True)
    n = max(N_GPU, 1)
    queues = {g: [] for g in range(n)}
    for k, (gpu, args) in enumerate(cmds):
        queues[gpu % n].append((k, args))
    running, done = {}, []          # gpu -> (proc, logfile); done: (k, proc, logfile)

    def launch(g):
        k, args = queues[g].pop(0)
        lf = f"{logdir}/proc{k}.log"
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "PYTHONUNBUFFERED": "1"}
        p = subprocess.Popen([sys.executable, "-m", *args], stdout=open(lf, "a"), stderr=subprocess.STDOUT,
                             env=env, cwd=REPO)
        running[g] = (k, p, lf)

    for g in queues:
        if queues[g]:
            launch(g)
    t0 = time.time()
    while running:
        time.sleep(poll)
        print(f"--- {(time.time()-t0)/60:.1f} min ---")
        for g in list(running):
            k, p, lf = running[g]
            lines = open(lf).read().splitlines()
            print(f"[gpu{g} {os.path.basename(lf)} rc={p.poll()}]", *lines[-3:], sep="\n  ")
            if p.poll() is not None:
                done.append(running.pop(g))
                if queues[g]:
                    launch(g)
    for k, p, lf in sorted(done, key=lambda t: t[0]):
        if p.returncode != 0:
            print("FAILED:", lf); print(open(lf).read()[-3000:])
    return [p.returncode for k, p, lf in sorted(done, key=lambda t: t[0])]

OVR = ["--override", "steps=60", "warmup=10", "batch=16"] if SMOKE else ["--override", f"steps={STEPS}"]
'''

NB1 = [
    md("""
# AMI 2027 — Notebook 1/2: latent forecasting + feature kNN

*Does Latent Forecasting Transfer? Cross-Scene Generalization of Feature-Space Prediction for Video Anomaly Detection*

This notebook runs: DINOv2 feature extraction (plus 3 backbones for the ablation), then the **latent** suite on 2 GPUs:
in-domain and cross-dataset, ShanghaiTech leave-one-scene-out, low-data, and ablations (context, size, grid, backbone).
It also measures efficiency. Results go to `/kaggle/working/out_latent`.

**Kaggle settings:** Accelerator **GPU T4 x2** (or **GPU P100** when T4 x2 is queued: the 2-GPU steps then run one after another, roughly 1.5–2× slower; if the 12 h limit is hit, make a dataset from the output (Output → ⋮ → New dataset), attach it and run again: `RESUME_FROM = "auto"` picks it up), Internet **On**. To run all of it (about 6–9 h on T4 x2), use **Save Version → Save & Run All**.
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
if RESUME_FROM == "auto":
    RESUME_FROM = find_run_dir("out_latent")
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
    code(CONFIG + '\n# Output folder of Notebook 1 (Add Input -> Notebook output), for the final merged report\nNB1_OUTPUT = "auto"   # "auto" = attached input folder named out_latent; or an explicit path; "" = none\n'),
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
if RESUME_FROM == "auto":
    RESUME_FROM = find_run_dir("out_pixel")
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
if NB1_OUTPUT == "auto":
    NB1_OUTPUT = find_run_dir("out_latent")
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

CONFIG_V2 = CONFIG.replace('STEPS = 4000 ', 'PART = 1                  # 1 = cross-dataset 3x3 (v2_main, ~5-6 h on T4 x2) | 2 = ShanghaiTech LOSO (v2_loso, ~3-4 h)\nSTEPS = 4000 ').replace(
    'named out_latent/out_pixel with results/', 'named out_v2 with results/')

NB3 = [
    md("""
# AMI 2027 — Notebook 3: closing the cross-scene gap with a few normal target clips (suite v2)

Results of notebooks 1–2: latent forecasting of DINOv2 features collapses to chance level on unseen scenes, while the
pixel U-Net transfers. The 8×8 error maps show why: on an unseen scene 60–70 % of the latent error variance is
**static** (one fixed image location dominates), i.e. the score measures scene novelty, not event novelty.

This notebook tests two fixes, for every method (latent, latent-centred, U-Net, kNN), with **k = 1, 3, 6 normal videos
of the target scene and no labels**:

1. **TNC — target-normal calibration** (training-free): per-patch error mean/std measured on the k normal clips;
   test errors are z-scored per patch.
2. **Few-shot adaptation**: the source model is fine-tuned for 300 steps on the same k clips (kNN: memory-bank extension),
   then TNC. Plus a training-time change for the latent model: **context-centred features** (`center=True`).

**Two runs:** set `PART = 1` (3×3 cross-dataset, v2_main) and `PART = 2` (ShanghaiTech leave-one-scene-out, v2_loso).
Both can run at the same time (two notebook copies or two accounts). The report at the end merges every `out_v2`
folder found under `/kaggle/input` (attach the other part's output as a dataset to get the full tables).

**Kaggle settings:** GPU **T4 x2** (P100 also works, slower), Internet **On**, input dataset **lfvad_datasets**,
**Save Version → Save & Run All**. Resumable: if a run stops, make a dataset from its output, attach it, run again.
"""),
    code(CONFIG_V2),
    code(SETUP),
    md("## 1. Data"),
    code("DATASETS_PART = {1: ['ped2', 'avenue', 'stc'], 2: ['stc']}[PART]\n" + DOWNLOAD.replace(
        'DATASETS = ["ped2"] if SMOKE else ["ped2", "avenue", "stc"]', 'DATASETS = ["ped2"] if SMOKE else DATASETS_PART')),
    code(PREPARE),
    code(PARALLEL + '\nOVR += ["adapt_steps=5"] if SMOKE else []\n'),
    md("## 2. DINOv2-S features (ShanghaiTech train on GPU 0, everything else on GPU 1) and 128×128 pixel cache"),
    code(r"""
FEAT, CACHE = f"{WORK}/feat", f"{WORK}/cache"
ext = ["lfvad.extract", "--data_root", DATA, "--feat_root", FEAT, "--backbone", "dinov2_s", "--batch", "128", "--workers", "4"]
small = [d for d in DATASETS if d != "stc"]
cmds = []
if "stc" in DATASETS:
    cmds += [(0, ext + ["--datasets", "stc", "--splits", "train"]), (1, ext + ["--datasets", "stc", "--splits", "test"])]
if small:
    cmds += [(1, ext + ["--datasets", *small])]
rc = run_parallel(cmds, f"{OUTW}/logs/extract", poll=60)
print("return codes", rc)
from lfvad.pixel import cache_pixels
cache_pixels(DATA, CACHE, DATASETS, size=128)
!du -sh {FEAT}/* {CACHE}/*
"""),
    md("## 3. Experiments of this part (2 shards = 2 GPUs, resumable)"),
    code(r"""
OUT = f"{OUTW}/out_v2"
os.makedirs(OUT, exist_ok=True)
if RESUME_FROM == "auto":
    RESUME_FROM = find_run_dir("out_v2")
if RESUME_FROM and os.path.exists(RESUME_FROM):
    shutil.copytree(RESUME_FROM, OUT, dirs_exist_ok=True); print("resumed from", RESUME_FROM)
GROUP = {1: "v2_main", 2: "v2_loso"}[PART]
base = ["lfvad.runner", "--suite", "v2", "--data_root", DATA, "--feat_root", FEAT, "--cache_root", CACHE,
        "--out", OUT, "--groups", GROUP, *OVR]
if SMOKE:
    base += ["--datasets", "ped2"]
subprocess.run([sys.executable, "-m", *base, "--list", "--num_shards", "2"])
"""),
    code(r"""
rc = run_parallel([(0, base + ["--shard", "0", "--num_shards", "2"]),
                   (1, base + ["--shard", "1", "--num_shards", "2"])], f"{OUTW}/logs/v2_part{PART}", poll=300)
print("return codes", rc, "| results:", len(glob.glob(f"{OUT}/results/v2__*.json")))
"""),
    md("## 4. Report (this part + any other `out_v2` attached as input)"),
    code(r"""
for d in [p for p in glob.glob("/kaggle/input/**/out_v2", recursive=True) if os.path.isdir(f"{p}/results")]:
    for f in glob.glob(f"{d}/results/v2__*.json"):
        if not os.path.exists(f"{OUT}/results/{os.path.basename(f)}"):
            shutil.copy(f, f"{OUT}/results/")
PAPER = f"{OUTW}/paper_v2"
subprocess.run([sys.executable, "-m", "lfvad.report_v2", "--runs", OUT, "--out", PAPER], check=True)
from IPython.display import Markdown, display, Image
display(Markdown(open(f"{PAPER}/tables_v2.md", encoding="utf-8").read()))
for p in sorted(glob.glob(f"{PAPER}/figs/*.png")):
    display(Image(p, width=700))
"""),
    code(r"""
!cd {OUTW} && zip -qr out_v2_part{PART}.zip out_v2 paper_v2 logs && ls -lh out_v2_part{PART}.zip
"""),
]

COLAB_CONFIG = r"""
# ============================ CONFIG — edit this cell ============================
PART = 1                     # 1 or 2: each run does half of suite v3 (round-robin, ~2.5 h of jobs + ~1 h features on a T4)
GIT_URL = "https://github.com/trong5nhan6/lfvad.git"
KAGGLE_DATASET = "ducduy2/lfvad-datasets"   # the prepared lfvad_data dataset on Kaggle
# Kaggle credentials: Colab left bar -> key icon (Secrets) -> add KAGGLE_USERNAME and KAGGLE_KEY
# (from kaggle.com -> Settings -> API -> Create New Token), and enable "Notebook access" for both.
USE_DRIVE = True             # results on Google Drive: survive disconnects (re-run = resume) and both parts merge there
DRIVE_DIR = "/content/drive/MyDrive/lfvad_v3"
STEPS = 4000
SMOKE = False                # True = only Ped2, few steps (pipeline check, ~10 min)
# =================================================================================
"""

COLAB_SETUP = r"""
import os, sys, subprocess, shutil, glob, json, time
WORK = "/content/lfvad"; os.makedirs(WORK, exist_ok=True)
REPO = f"{WORK}/repo"
if os.path.exists(REPO):
    subprocess.run(["git", "-C", REPO, "pull", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", GIT_URL, REPO], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm>=0.9.16", "kaggle"], check=True)
sys.path.insert(0, REPO); os.chdir(REPO)
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = f"{DRIVE_DIR}/out_v3"
else:
    OUT = f"{WORK}/out_v3"
os.makedirs(OUT, exist_ok=True)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
print("free disk:", shutil.disk_usage("/content").free // 10**9, "GB | results ->", OUT)
"""

COLAB_DATA = r"""
DATASETS = ["ped2"] if SMOKE else ["ped2", "avenue", "stc"]
def find_prepared(root):
    for cur, dirs, files in os.walk(root):
        if all(os.path.exists(os.path.join(cur, d, "meta.json")) for d in DATASETS):
            return cur
        dirs[:] = [d for d in dirs if d not in ("train", "test", "labels")]
DATA = find_prepared(f"{WORK}/data") if os.path.isdir(f"{WORK}/data") else None
if not DATA:
    from google.colab import userdata
    os.environ["KAGGLE_USERNAME"] = userdata.get("KAGGLE_USERNAME")
    os.environ["KAGGLE_KEY"] = userdata.get("KAGGLE_KEY")
    os.makedirs(f"{WORK}/dl", exist_ok=True)
    t0 = time.time()
    subprocess.run(["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", f"{WORK}/dl"], check=True)
    for z in glob.glob(f"{WORK}/dl/*.zip"):
        subprocess.run(["unzip", "-q", "-o", z, "-d", f"{WORK}/data"], check=True); os.remove(z)
    for z in glob.glob(f"{WORK}/data/**/*lfvad*.zip", recursive=True):   # zip inside the dataset
        subprocess.run(["unzip", "-q", "-o", z, "-d", f"{WORK}/data"], check=True); os.remove(z)
    DATA = find_prepared(f"{WORK}/data")
    print(f"downloaded in {time.time()-t0:.0f}s")
assert DATA, "prepared data not found after download"
print("DATA =", DATA)
for ds in DATASETS:
    print(ds, json.load(open(f"{DATA}/{ds}/meta.json")))
"""

COLAB_FEAT = r"""
FEAT, CACHE = f"{WORK}/feat", f"{WORK}/cache"
env = {**os.environ, "PYTHONUNBUFFERED": "1"}
subprocess.run([sys.executable, "-m", "lfvad.extract", "--data_root", DATA, "--feat_root", FEAT, "--backbone", "dinov2_s",
                "--datasets", *DATASETS, "--batch", "128", "--workers", "2"], check=True, env=env)
from lfvad.pixel import cache_pixels
cache_pixels(DATA, CACHE, DATASETS, size=128)
!du -sh {FEAT}/* {CACHE}/*
"""

COLAB_RUN = r"""
OVR = ["--override", "steps=60", "warmup=10", "batch=16", "adapt_steps=5"] if SMOKE else ["--override", f"steps={STEPS}"]
cmd = [sys.executable, "-m", "lfvad.runner", "--suite", "v3", "--data_root", DATA, "--feat_root", FEAT,
       "--cache_root", CACHE, "--out", OUT, "--shard", str(PART - 1), "--num_shards", "2", *OVR]
if SMOKE:
    cmd += ["--datasets", "ped2"]
subprocess.run(cmd + ["--list"])
log = f"{OUT}/log_part{PART}.txt"
with open(log, "a") as f:
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})
while p.poll() is None:            # progress every 5 min (finished jobs are skipped on a re-run)
    time.sleep(300)
    print(time.strftime("%H:%M"), "|", len(glob.glob(f"{OUT}/results/v3__*.json")), "results |",
          open(log).read().splitlines()[-1][:160])
print("exit code", p.returncode, "|", len(glob.glob(f"{OUT}/results/v3__*.json")), "results")
"""

COLAB_REPORT = r"""
PAPER = f"{os.path.dirname(OUT)}/paper_v3"
subprocess.run([sys.executable, "-m", "lfvad.report_v3", "--runs", OUT, "--out", PAPER], check=True)
from IPython.display import Markdown, display
display(Markdown(open(f"{PAPER}/tables_v3.md", encoding="utf-8").read()))
!cd {os.path.dirname(OUT)} && zip -qr /content/out_v3_part{PART}.zip out_v3 paper_v3 && ls -lh /content/out_v3_part{PART}.zip
from google.colab import files
files.download(f"/content/out_v3_part{PART}.zip")
"""

NB4 = [
    md("""
# AMI 2027 — Notebook 4 (Google Colab): suite v3 — fusion, calibration variants, feature-difference reference

Same protocol as Notebook 3, plus saved per-frame scores / maps / calibration statistics, so that late fusion
(pixel U-Net + few-shot-adapted features) and robust calibration variants are computed offline, and a training-free
**feature-difference** reference (what the context-centred forecaster reduces to).

**Two runs:** `PART = 1` and `PART = 2` (each half of the 60 jobs). Run them in two Colab sessions (two Google accounts
run in parallel; with one account run them one after another). With `USE_DRIVE = True` both write into the same Drive
folder (same account) and the report of the second run covers everything. A disconnected run resumes when re-run.

**Before running:** Runtime → Change runtime type → **T4 GPU**; add the Kaggle secrets (see CONFIG); Runtime → Run all.
"""),
    code(COLAB_CONFIG),
    code(COLAB_SETUP),
    md("## 1. Data (prepared lfvad_data from Kaggle, ~8 GB)"),
    code(COLAB_DATA),
    md("## 2. DINOv2-S features and pixel cache (~1 h on a T4)"),
    code(COLAB_FEAT),
    md("## 3. Jobs of this part (resumable)"),
    code(COLAB_RUN),
    md("## 4. Report (all v3 results present in the output folder) and download"),
    code(COLAB_REPORT),
]

CONFIG_V3 = CONFIG.replace('STEPS = 4000 ', 'PART = 1                  # 1 or 2: each run does half of suite v3 (4 shards: this part runs 2 of them, one per GPU)\nSTEPS = 4000 ').replace(
    'named out_latent/out_pixel with results/', 'named out_v3 with results/')

NB5 = [
    md("""
# AMI 2027 — Notebook 5 (Kaggle): suite v3 — fusion, calibration variants, feature-difference reference

Same protocol as Notebook 3, plus saved per-frame scores / maps / calibration statistics (offline late fusion of the
pixel U-Net with few-shot-adapted features, robust calibration variants) and a training-free **feature-difference**
reference (what the context-centred forecaster reduces to). 60 jobs, split into 4 shards.

**Two runs:** `PART = 1` (shards 0, 1) and `PART = 2` (shards 2, 3); they can run at the same time. Each needs about
1 h of features + 1–1.5 h of jobs on T4 x2. The last cell merges every `out_v3` attached under `/kaggle/input`.

**Kaggle settings:** GPU **T4 x2**, Internet **On**, input dataset **lfvad_datasets**, **Save Version → Save & Run All**.
"""),
    code(CONFIG_V3),
    code(SETUP),
    md("## 1. Data"),
    code(DOWNLOAD),
    code(PREPARE),
    code(PARALLEL + '\nOVR += ["adapt_steps=5"] if SMOKE else []\n'),
    md("## 2. DINOv2-S features (ShanghaiTech train on GPU 0, the rest on GPU 1) and pixel cache"),
    code(next("".join(c["source"]) for c in NB3 if c["cell_type"] == "code" and "lfvad.extract" in "".join(c["source"]))),
    md("## 3. Jobs of this part (resumable)"),
    code(r"""
OUT = f"{OUTW}/out_v3"
os.makedirs(OUT, exist_ok=True)
if RESUME_FROM == "auto":
    RESUME_FROM = find_run_dir("out_v3")
if RESUME_FROM and os.path.exists(RESUME_FROM):
    shutil.copytree(RESUME_FROM, OUT, dirs_exist_ok=True); print("resumed from", RESUME_FROM)
base = ["lfvad.runner", "--suite", "v3", "--data_root", DATA, "--feat_root", FEAT, "--cache_root", CACHE,
        "--out", OUT, "--num_shards", "4", *OVR]
if SMOKE:
    base += ["--datasets", "ped2"]
SH = [2 * (PART - 1), 2 * (PART - 1) + 1]
for sh in SH:
    subprocess.run([sys.executable, "-m", *base, "--shard", str(sh), "--list"])
"""),
    code(r"""
rc = run_parallel([(0, base + ["--shard", str(SH[0])]), (1, base + ["--shard", str(SH[1])])],
                  f"{OUTW}/logs/v3_part{PART}", poll=300)
print("return codes", rc, "| results:", len(glob.glob(f"{OUT}/results/v3__*.json")))
"""),
    md("## 4. Report (this part + any other `out_v3` attached as input)"),
    code(r"""
for d in [p for p in glob.glob("/kaggle/input/**/out_v3", recursive=True) if os.path.isdir(f"{p}/results")]:
    shutil.copytree(d, OUT, dirs_exist_ok=True)
PAPER = f"{OUTW}/paper_v3"
subprocess.run([sys.executable, "-m", "lfvad.report_v3", "--runs", OUT, "--out", PAPER], check=True)
from IPython.display import Markdown, display
display(Markdown(open(f"{PAPER}/tables_v3.md", encoding="utf-8").read()))
"""),
    code(r"""
!cd {OUTW} && zip -qr out_v3_part{PART}.zip out_v3 paper_v3 logs && ls -lh out_v3_part{PART}.zip
"""),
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
    save(NB3, "03_fewshot_adaptation_v2.ipynb")
    save(NB4, "04_v3_colab.ipynb")
    save(NB5, "05_v3_kaggle.ipynb")
