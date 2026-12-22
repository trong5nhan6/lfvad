# lfvad — Does Latent Forecasting Transfer?

Code for the AMI 2027 submission
*"Does Latent Forecasting Transfer? Cross-Scene Generalization of Feature-Space Prediction for Video Anomaly Detection"*.

The study asks whether a JEPA-style forecaster loses less accuracy on unseen cameras and scenes than pixel-space
predictors. The forecaster predicts the **frozen DINOv2 patch features** of the next frame, and its prediction error is the anomaly score.

| Method | What it is |
|---|---|
| `latent` (ours) | A small Transformer (~3M params) predicts the 8×8 DINOv2 patch grid of frame *t* from frames *t−4s … t−s*. Score = per-patch feature error (max over patches). |
| `knn` | Non-predictive control: cosine distance of each patch to a bank of normal patches. |
| `unet` | Pixel future-frame prediction (Liu et al. CVPR'18 style, intensity + gradient loss, no flow/GAN). Score = −PSNR. |
| `ae` | Convolutional auto-encoder reconstructing the frame. Score = −PSNR. |

The protocols are in-domain, **cross-dataset** (3×3 matrix), **ShanghaiTech leave-one-scene-out**, low-data (10/25/50 % of normal videos),
and ablations (context length, predictor size, spatial grid, backbone, score aggregation, post-processing), plus efficiency (params, FLOPs, FPS).

## Layout

```
lfvad/prepare.py     raw datasets (several common layouts) -> canonical layout + frame labels
lfvad/extract.py     frozen backbone features  [T, 64, D] float16 per video
lfvad/latent.py      latent forecaster          lfvad/knn.py    kNN baseline
lfvad/pixel.py       U-Net / AE baselines + 128x128 pixel cache
lfvad/runner.py      experiment suites (sharded over GPUs, resumable)
lfvad/metrics.py     frame-level micro/macro AUC, per-scene AUC
lfvad/report.py      LaTeX + Markdown tables, figures      lfvad/viz.py  qualitative heat-maps
lfvad/efficiency.py  params / FLOPs / FPS
notebooks/01_latent_knn.ipynb                    Kaggle notebook 1 (GPU T4 x2)
notebooks/02_pixel_baselines_and_report.ipynb    Kaggle notebook 2 (GPU T4 x2) + final merged report
tests/smoke_test.py  end-to-end CPU test on synthetic data
```

## Data

You need three datasets, each with frame-level test labels:

| Dataset | Source |
|---|---|
| UCSD Ped2, CUHK Avenue, ShanghaiTech | Liu et al. (CVPR'18) bundle `ped2.tar.gz`, `avenue.tar.gz`, `shanghaitech.tar.gz`, linked from <https://github.com/StevenLiuWen/ano_pred_cvpr2018> (OneDrive / BaiduYun) |
| CUHK Avenue (official) | <https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html> (`Avenue_Dataset.zip` + `ground_truth_demo.zip`) |
| ShanghaiTech (official) | <https://svip-lab.github.io/dataset/campus_dataset.html> |
| UCSD Ped2 (Google Drive mirror) | linked from <https://github.com/SkiddieAhn/Code-Future-Frame-Prediction> |

`python -m lfvad.prepare --raw RAW --inspect` shows what was found. The converter auto-detects:

* frames in `<ds>/training/frames/<vid>/*.jpg` or `<ds>/training/<vid>/*.jpg`, or videos (`*.avi`) in `training/videos/` or `training_videos/`;
* labels from `test_frame_mask/<vid>.npy`, a `*.mat` file with key `gt` (`ped2.mat`, `avenue.mat`), `frame_labels_<ds>.npy`,
  or Avenue's official `testing_label_mask/<n>_label.mat`.

ShanghaiTech training frames are subsampled ×2 (`--stc_train_stride 2`). Test frames are always kept at full rate.

Some ShanghaiTech mirrors ship the weakly-supervised re-split (`SHANGHAI/SHANGHAI_TRAIN` 238 videos + `SHANGHAI/SHANGHAI_Test`
199 videos). `tools/pack_shanghaitech.py` restores the standard split from the video names (`XX_YYY` = 330 normal training
videos, `XX_YYYY` = 107 test videos, 40,791 frames) and writes it straight into the canonical layout.

## Running on Kaggle

1. Push this repo to GitHub (public, or use a token in `GIT_URL`).
2. Recommended: build the canonical data once (`lfvad.prepare` for Ped2/Avenue, `tools/pack_shanghaitech.py` for ShanghaiTech),
   zip the `lfvad_data/` folder (`ped2/ avenue/ stc/`), upload it as a private Kaggle Dataset, attach it and keep
   `DATA_SOURCE = "prepared"`. The notebook finds it under `/kaggle/input` and skips download and conversion.
   Alternatives: raw archives on Google Drive (`DATA_SOURCE = "drive"`, file IDs in `DRIVE_FILES`) or attached as a Kaggle
   Dataset (`DATA_SOURCE = "kaggle"`).
3. Notebook 1: GPU T4 x2, Internet on, **Save & Run All**, about 6–9 h.
4. Notebook 2: attach Notebook 1's output as input and set `NB1_OUTPUT`. Run all, about 3–5 h. The final tables and figures are written to `/kaggle/working/paper/`.

Both notebooks are resumable: finished jobs are skipped. To continue after a timeout, attach the previous output and set `RESUME_FROM`.
Set `SMOKE = True` first to check the pipeline in about 10 minutes.

## Suite v2: few-shot target calibration / adaptation (Notebook 3)

`notebooks/03_fewshot_adaptation_v2.ipynb`, run twice: `PART = 1` (3x3 cross-dataset, group `v2_main`, 30 jobs) and
`PART = 2` (ShanghaiTech leave-one-scene-out, group `v2_loso`, 48 jobs). Both parts write `out_v2/`; the last cell merges
every `out_v2` found under `/kaggle/input` and runs `python -m lfvad.report_v2`.
For every method (latent, latent with `center=True`, U-Net, kNN) and k = 1, 3, 6 normal target videos (no labels):
TNC (per-patch error z-scoring, training-free), few-shot adaptation (fine-tuning 300 steps; kNN: bank extension) and
both. See `lfvad/adapt.py`. Offline diagnostics on the saved error maps of notebooks 1-2: `python -m lfvad.analysis`.

## Local test

```
python tests/smoke_test.py /tmp/lfvad_smoke     # synthetic data, random-weight backbone, CPU
```
