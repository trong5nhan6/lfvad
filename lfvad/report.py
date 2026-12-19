"""Aggregate results of one or more runs into paper tables (Markdown + LaTeX) and figures.

    python -m lfvad.report --runs R1 R2 --out paper_out
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from .data import DATASETS
from .metrics import frame_auc

NAMES = {"latent": "Latent forecast (ours)", "knn": "Feature kNN", "unet": "Pixel forecast (U-Net)",
         "ae": "Pixel recon. (AE)"}
DSN = {"ped2": "Ped2", "avenue": "Avenue", "stc": "ShanghaiTech"}
METHOD_ORDER = ["unet", "ae", "knn", "latent"]


def load_runs(runs):
    res = []
    for r in runs:
        for p in glob.glob(os.path.join(r, "results", "*.json")):
            j = json.load(open(p))
            j["_run"] = r
            res.append(j)
    return res


def ms(vals, pct=True):
    vals = [v for v in vals if v is not None and not np.isnan(v)]
    if not vals:
        return "--"
    k = 100 if pct else 1
    m = np.mean(vals) * k
    return f"{m:.1f}" if len(vals) == 1 else f"{m:.1f}±{np.std(vals) * k:.1f}"


def key(j):
    return (j["group"], j["method"], j["feat"], json.dumps(j["train"], sort_keys=True),
            json.dumps(j["params"], sort_keys=True))


def by_config(res):
    g = defaultdict(list)
    for j in res:
        g[key(j)].append(j)
    return g


class Writer:
    def __init__(self):
        self.md, self.tex = [], []

    def table(self, title, header, rows, label):
        self.md += [f"\n### {title}\n", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        self.md += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
        def esc(x):
            x = str(x).replace("%", "\\%").replace("_", "\\_")
            for a, b in (("±", "$\\pm$"), ("→", "$\\to$"), ("↓", "$\\downarrow$"), ("↑", "$\\uparrow$"),
                         ("−", "$-$"), ("—", "---"), ("×", "$\\times$"), ("σ", "$\\sigma$")):
                x = x.replace(a, b)
            return x
        self.tex += ["\\begin{table}[t]\\centering\\small", f"\\caption{{{esc(title)}}}\\label{{{label}}}",
                     "\\begin{tabular}{l" + "c" * (len(header) - 1) + "}", "\\toprule",
                     " & ".join(esc(h) for h in header) + " \\\\", "\\midrule"]
        self.tex += [" & ".join(esc(c) for c in r) + " \\\\" for r in rows]
        self.tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]


def main_table(W, res):
    """In-domain (diagonal) and cross-dataset AUC."""
    main = [j for j in res if j["group"] == "main" and j["feat"] in ("dinov2_s_g8", "pix128")]
    pairs = [(a, b) for a in DATASETS for b in DATASETS]
    header = ["Method"] + [f"{DSN[a]}→{DSN[b]}" for a, b in pairs]
    rows, summary = [], {}
    for m in METHOD_ORDER:
        js = [j for j in main if j["method"] == m]
        if not js:
            continue
        row = [NAMES[m]]
        for a, b in pairs:
            v = [j["evals_out"][b]["auc"]["micro"] for j in js if j["train"]["ds"] == a and b in j["evals_out"]]
            row.append(ms(v))
            summary[f"{m}:{a}->{b}"] = float(np.mean(v)) if v else None
        rows.append(row)
    W.table("Frame-level AUC (%) — in-domain (X→X) and cross-dataset (X→Y). Mean±std over seeds.",
            header, rows, "tab:main")
    # compact: in-domain avg vs cross avg vs drop
    rows2 = []
    for m in METHOD_ORDER:
        ind = [summary.get(f"{m}:{a}->{a}") for a in DATASETS]
        crs = [summary.get(f"{m}:{a}->{b}") for a, b in pairs if a != b]
        ind, crs = [v for v in ind if v is not None], [v for v in crs if v is not None]
        if not ind:
            continue
        drops = []
        for a, b in pairs:
            if a != b and summary.get(f"{m}:{a}->{b}") is not None and summary.get(f"{m}:{b}->{b}") is not None:
                drops.append(summary[f"{m}:{b}->{b}"] - summary[f"{m}:{a}->{b}"])
        rows2.append([NAMES[m], ms(ind), ms(crs), ms(drops)])
    W.table("Average in-domain AUC, cross-dataset AUC and transfer drop (target in-domain − cross), %.",
            ["Method", "In-domain", "Cross-dataset", "Drop ↓"], rows2, "tab:drop")
    return summary


def loso_table(W, res, figdir):
    out = {}
    rows = []
    per_scene_plot = {}
    for m in METHOD_ORDER:
        ref = [j for j in res if j["group"] == "main" and j["method"] == m and j["train"]["ds"] == "stc"
               and j["feat"] in ("dinov2_s_g8", "pix128")]
        lo = [j for j in res if j["group"] == "loso" and j["method"] == m]
        if not ref or not lo:
            continue
        scenes = sorted({j["tags"]["scene"] for j in lo})
        ind, los = {}, {}
        for sc in scenes:
            ind[sc] = np.mean([j["evals_out"]["stc"]["per_scene"].get(sc, np.nan) for j in ref])
            los[sc] = np.mean([j["evals_out"][f"stc@{sc}"]["auc"]["micro"] for j in lo if j["tags"]["scene"] == sc])
        gaps = [ind[s] - los[s] for s in scenes if not np.isnan(ind[s]) and not np.isnan(los[s])]
        rows.append([NAMES[m], ms(list(ind.values())), ms(list(los.values())), ms(gaps),
                     f"{100 * np.nanmax(gaps):.1f}" if gaps else "--"])
        per_scene_plot[m] = (scenes, ind, los)
        out[m] = {"in_domain": ind, "loso": los}
    W.table("ShanghaiTech leave-one-scene-out (LOSO). In-domain = model trained on all 13 scenes, evaluated per "
            "scene; LOSO = the test scene's normal videos are unseen. Mean over scenes, AUC %.",
            ["Method", "In-domain", "LOSO (unseen scene)", "Gap ↓ (mean±std over scenes)", "Worst gap"],
            rows, "tab:loso")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if per_scene_plot:
            fig, ax = plt.subplots(figsize=(8, 3))
            ms_ = list(per_scene_plot)
            scenes = per_scene_plot[ms_[0]][0]
            w = 0.8 / len(ms_)
            for k, m in enumerate(ms_):
                sc, ind, los = per_scene_plot[m]
                ax.bar(np.arange(len(sc)) + k * w, [100 * (ind[s] - los[s]) for s in sc], w, label=NAMES[m])
            ax.set_xticks(np.arange(len(scenes)) + 0.4 - w / 2)
            ax.set_xticklabels(scenes)
            ax.set_xlabel("held-out ShanghaiTech scene")
            ax.set_ylabel("AUC gap (in-domain − LOSO), %")
            ax.axhline(0, color="k", lw=0.5)
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(os.path.join(figdir, "loso_gap.pdf"))
            fig.savefig(os.path.join(figdir, "loso_gap.png"), dpi=200)
            plt.close(fig)
    except Exception as e:
        print("plot failed:", e)
    return out


def lowdata_table(W, res, figdir):
    rows, curves = [], {}
    for m in METHOD_ORDER:
        for ds in ("avenue", "stc"):
            full = [j["evals_out"][ds]["auc"]["micro"] for j in res if j["group"] == "main" and j["method"] == m
                    and j["train"]["ds"] == ds and j["feat"] in ("dinov2_s_g8", "pix128")]
            low = [j for j in res if j["group"] == "lowdata" and j["method"] == m and j["train"]["ds"] == ds]
            if not low:
                continue
            from .runner import LOW_FRACS
            fr = list(LOW_FRACS)
            vals = {f: [j["evals_out"][ds]["auc"]["micro"] for j in low if j["tags"]["frac"] == f] for f in fr}
            vals[1.0] = full
            rows.append([NAMES[m], DSN[ds]] + [ms(vals[f]) for f in fr + [1.0]])
            curves[(m, ds)] = ([f for f in fr + [1.0] if vals[f]], [np.mean(vals[f]) for f in fr + [1.0] if vals[f]])
    if rows:
        W.table("AUC (%) vs. fraction of normal training videos.", ["Method", "Dataset", "10%", "25%", "50%", "100%"],
                rows, "tab:lowdata")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if curves:
            fig, axs = plt.subplots(1, 2, figsize=(7, 2.8))
            for ax, ds in zip(axs, ("avenue", "stc")):
                for (m, d), (x, y) in curves.items():
                    if d == ds:
                        ax.plot(np.array(x) * 100, np.array(y) * 100, marker="o", label=NAMES[m])
                ax.set_title(DSN[ds])
                ax.set_xlabel("% normal training videos")
                ax.set_ylabel("AUC %")
                ax.set_xscale("log")
            axs[0].legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(os.path.join(figdir, "lowdata.pdf"))
            fig.savefig(os.path.join(figdir, "lowdata.png"), dpi=200)
            plt.close(fig)
    except Exception as e:
        print("plot failed:", e)


def ablation_table(W, res):
    pairs = [("ped2", "ped2"), ("avenue", "avenue"), ("ped2", "avenue"), ("avenue", "ped2")]
    header = ["Method", "Variant"] + [f"{DSN[a]}→{DSN[b]}" for a, b in pairs]
    cfgs = defaultdict(list)
    for j in res:
        if j["train"]["ds"] not in ("ped2", "avenue"):
            continue
        if j["group"].startswith("abl_") or (j["group"] == "main" and j["feat"] == "dinov2_s_g8"):
            desc = j["feat"].replace("_g8", "") + ("" if not j["params"] else " " + ",".join(
                f"{k}={v}" for k, v in sorted(j["params"].items())))
            if j["group"] == "main":
                desc += " (default: context=4, d=256x4, grid 8x8)" if j["method"] == "latent" else " (default, grid 8x8)"
            cfgs[(j["method"], j["group"], desc)].append(j)
    rows = []
    order = {"main": 0, "abl_context": 1, "abl_size": 2, "abl_pool": 3, "abl_backbone": 4}
    for (m, g, desc) in sorted(cfgs, key=lambda k: (METHOD_ORDER.index(k[0]), order.get(k[1], 9), k[2])):
        js = cfgs[(m, g, desc)]
        row = [NAMES[m], desc]
        for a, b in pairs:
            row.append(ms([j["evals_out"][b]["auc"]["micro"] for j in js if j["train"]["ds"] == a and b in j["evals_out"]]))
        rows.append(row)
    if rows:
        W.table("Ablations (AUC %, mean±std over seeds).", header, rows, "tab:abl")


def scoring_table(W, res):
    """Re-score saved per-frame outputs: aggregation variant × normalisation × temporal smoothing."""
    rows = []
    for m in ("latent", "knn", "unet"):
        js = [j for j in res if j["group"] == "main" and j["method"] == m and j["feat"] in ("dinov2_s_g8", "pix128")]
        if not js:
            continue
        variants = None
        acc = defaultdict(list)
        for j in js:
            for ds in DATASETS:
                p = os.path.join(j["_run"], "scores", j["id"], f"{ds}.npz")
                if j["train"]["ds"] != ds or not os.path.exists(p):
                    continue
                z = np.load(p)
                vids = sorted({k.split("::")[0] for k in z.files})
                variants = sorted({k.split("::")[1] for k in z.files} - {"label", "map"})
                labels = {v: z[f"{v}::label"] for v in vids}
                for var in variants:
                    sc = {v: z[f"{v}::{var}"] for v in vids}
                    for norm in (True, False):
                        for sig in (0, 3, 9):
                            acc[(var, norm, sig, ds)].append(frame_auc(sc, labels, norm=norm, sigma=sig)["micro"])
        from .runner import DEFAULT_VARIANT
        combos = [(var, True, sig) for var in (variants or []) for sig in (0, 3, 9)]
        combos += [(DEFAULT_VARIANT[m], False, sig) for sig in (0, 3, 9)]
        for var, norm, sig in combos:
            rows.append([NAMES[m], var + (" *" if var == DEFAULT_VARIANT[m] else ""),
                         "per-video min-max" if norm else "none", sig] +
                        [ms(acc.get((var, norm, sig, ds), [])) for ds in DATASETS])
    if rows:
        W.table("Score aggregation and post-processing (in-domain AUC %). * = default score used in all other tables.",
                ["Method", "Score", "Normalisation", "Smoothing σ"] + [DSN[d] for d in DATASETS], rows, "tab:scoring")


def efficiency_table(W, runs):
    eff = {}
    for r in runs:
        for p in glob.glob(os.path.join(r, "efficiency*.json")):
            eff.update(json.load(open(p)))
    rows = []
    for m in METHOD_ORDER:
        if m in eff:
            e = eff[m]
            rows.append([NAMES[m], f"{e.get('params_trainable', 0) / 1e6:.2f}", f"{e.get('params_total', 0) / 1e6:.2f}",
                         f"{e.get('flops_total', float('nan')) / 1e9:.2f}", f"{e.get('fps_total_b32', float('nan')):.0f}"])
    if rows:
        W.table(f"Efficiency per frame on {eff.get('device', '?')} (streaming; FLOPs include the frozen backbone).",
                ["Method", "Trainable params (M)", "Total params (M)", "GFLOPs/frame", "FPS (batch 32)"], rows,
                "tab:eff")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "figs"), exist_ok=True)
    res = load_runs(a.runs)
    print(f"{len(res)} job results loaded")
    W = Writer()
    summary = {"main": main_table(W, res)}
    summary["loso"] = loso_table(W, res, os.path.join(a.out, "figs"))
    lowdata_table(W, res, os.path.join(a.out, "figs"))
    ablation_table(W, res)
    scoring_table(W, res)
    efficiency_table(W, a.runs)
    open(os.path.join(a.out, "tables.md"), "w", encoding="utf-8").write("\n".join(W.md))
    open(os.path.join(a.out, "tables.tex"), "w", encoding="utf-8").write("\n".join(W.tex))
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)
    print("\n".join(W.md))


if __name__ == "__main__":
    main()
