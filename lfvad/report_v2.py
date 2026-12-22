"""Tables and figures for suite v2 (target-normal calibration / few-shot adaptation / centred latent).

    python -m lfvad.report_v2 --runs OUT_V2 [OUT_V2_PART2 ...] --out DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from .adapt import KS

ORDER = ["latent", "latent_c", "unet", "knn"]
NAMES = {"latent": "Latent forecast", "latent_c": "Latent forecast, centred", "unet": "Pixel forecast (U-Net)",
         "knn": "Feature kNN"}


def mkey(r):
    return "latent_c" if r["method"] == "latent" and r["params"].get("center") else r["method"]


def load(runs):
    res = {}
    for r in runs:
        for p in glob.glob(os.path.join(r, "results", "v2__*.json")):
            d = json.load(open(p))
            res[d["id"]] = d
    return res


def get(ev, kind, k=None, metric="auc"):
    x = ev.get(kind)
    if x is None:
        return np.nan
    if k is not None:
        x = x.get(str(k))
        if x is None:
            return np.nan
    return x[metric]["micro"]


def ms(vals):
    v = np.array([x for x in vals if x == x]) * 100
    if len(v) == 0:
        return "--"
    return f"{v.mean():.1f}" + (f"±{v.std():.1f}" if len(v) > 1 else "")


def seed_means(rows, fn):
    """rows: list of (seed, ev). Mean over evals per seed -> list over seeds."""
    by = defaultdict(list)
    for s, ev in rows:
        by[s].append(fn(ev))
    return [np.nanmean(v) for v in by.values()]


def md_table(title, header, rows):
    L = [f"### {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    L += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(L) + "\n"


def tex_table(title, header, rows):
    esc = lambda x: x.replace("±", "$\\pm$").replace("→", "$\\to$").replace("%", "\\%").replace("_", "\\_")
    L = ["\\begin{table}[t]\\centering\\scriptsize", f"\\caption{{{esc(title)}}}",
         "\\begin{tabular}{l" + "c" * (len(header) - 1) + "}", "\\toprule", " & ".join(map(esc, header)) + " \\\\",
         "\\midrule"]
    L += [" & ".join(map(esc, r)) + " \\\\" for r in rows]
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "figs"), exist_ok=True)
    res = load(a.runs)
    print(f"{len(res)} v2 results")
    md, tex, summary = [], [], {}

    # ------------------------------------------------------------------ main 3x3
    main_rows = defaultdict(lambda: {"in": [], "cross": []})
    pair = defaultdict(list)
    for r in res.values():
        if r["group"] != "v2_main":
            continue
        for name, ev in r["evals_out"].items():
            dom = "in" if name == r["train"]["ds"] else "cross"
            main_rows[mkey(r)][dom].append((r["seed"], ev))
            pair[(mkey(r), r["train"]["ds"], name)].append(ev)
    hdr = ["Method", "In-dom. zero-shot", "In-dom. +TNC(6)", "Cross zero-shot"] + \
          [f"+TNC({k})" for k in KS] + [f"Adapt({k})" for k in KS] + [f"Adapt+TNC({k})" for k in KS]
    rows, curves = [], {}
    for m in ORDER:
        if m not in main_rows:
            continue
        R = main_rows[m]
        row = [NAMES[m], ms(seed_means(R["in"], lambda e: get(e, "zs"))),
               ms(seed_means(R["in"], lambda e: get(e, "tnc", KS[-1]))),
               ms(seed_means(R["cross"], lambda e: get(e, "zs")))]
        row += [ms(seed_means(R["cross"], lambda e, k=k: get(e, "tnc", k))) for k in KS]
        row += [ms(seed_means(R["cross"], lambda e, k=k: get(e, "adapt", k))) for k in KS]
        row += [ms(seed_means(R["cross"], lambda e, k=k: get(e, "adapt_tnc", k))) for k in KS]
        rows.append(row)
        curves[m] = {kind: [np.nanmean(seed_means(R["cross"], lambda e, k=k, kind=kind: get(e, kind, k))) * 100
                            for k in KS] for kind in ("tnc", "adapt", "adapt_tnc")}
        curves[m]["zs"] = np.nanmean(seed_means(R["cross"], lambda e: get(e, "zs"))) * 100
        summary[m] = {"rows": row, "curves": curves[m]}
    t = ("Cross-dataset (6 pairs) and in-domain (3) mean frame AUC % (mean±std over seeds). TNC(k): target-normal "
         "calibration with k normal target videos (STC: per scene); Adapt(k): few-shot fine-tuning (kNN: bank extension).")
    md.append(md_table(t, hdr, rows)); tex.append(tex_table(t, hdr, rows))

    # without per-video min-max normalisation (online-friendly scoring)
    hdr2 = ["Method", "Cross zero-shot (no norm)", f"+TNC({KS[-1]}) (no norm)", f"Adapt+TNC({KS[-1]}) (no norm)"]
    rows2 = []
    for m in ORDER:
        if m in main_rows:
            R = main_rows[m]["cross"]
            rows2.append([NAMES[m], ms(seed_means(R, lambda e: get(e, "zs", metric="auc_nonorm"))),
                          ms(seed_means(R, lambda e: get(e, "tnc", KS[-1], "auc_nonorm"))),
                          ms(seed_means(R, lambda e: get(e, "adapt_tnc", KS[-1], "auc_nonorm")))])
    t2 = "Cross-dataset AUC % without per-video min-max normalisation (scores usable online)."
    md.append(md_table(t2, hdr2, rows2)); tex.append(tex_table(t2, hdr2, rows2))

    # per pair, best few-shot setting
    ds_list = ["ped2", "avenue", "stc"]
    hdr3 = ["Train→Test"] + [NAMES[m] for m in ORDER if m in main_rows]
    rows3 = []
    for tr in ds_list:
        for te in ds_list:
            row = [f"{tr}→{te}"]
            for m in ORDER:
                if m not in main_rows:
                    continue
                evs = pair.get((m, tr, te), [])
                zs = ms([get(e, "zs") for e in evs])
                best = ms([get(e, "adapt_tnc" if tr != te else "tnc", KS[-1]) for e in evs])
                row.append(f"{zs} → {best}")
            rows3.append(row)
    t3 = f"Per pair: zero-shot → best few-shot (cross: Adapt+TNC({KS[-1]}); in-domain: TNC({KS[-1]})), AUC %."
    md.append(md_table(t3, hdr3, rows3)); tex.append(tex_table(t3, hdr3, rows3))

    # ------------------------------------------------------------------ LOSO
    indom = defaultdict(lambda: defaultdict(list))       # method -> scene -> [in-domain zs per seed]
    for r in res.values():
        if r["group"] == "v2_main" and r["train"]["ds"] == "stc" and "stc" in r["evals_out"]:
            for sc, v in r["evals_out"]["stc"]["zs"].get("per_scene", {}).items():
                indom[mkey(r)][sc].append(v)
    loso = defaultdict(dict)
    for r in res.values():
        if r["group"] == "v2_loso":
            loso[mkey(r)][r["tags"]["scene"]] = next(iter(r["evals_out"].values()))
    hdr4 = ["Method", "In-domain", "LOSO zero-shot", "Gap ↓"] + [f"+TNC({k})" for k in KS] + \
           [f"Adapt({k})" for k in KS] + [f"Adapt+TNC({k})" for k in KS] + [f"Gap after Adapt+TNC({KS[-1]})"]
    rows4 = []
    for m in ORDER:
        if m not in loso:
            continue
        scs = sorted(loso[m])
        ind = [np.mean(indom[m][s]) if indom[m].get(s) else np.nan for s in scs]
        zs = [get(loso[m][s], "zs") for s in scs]
        best = [get(loso[m][s], "adapt_tnc", KS[-1]) for s in scs]
        row = [NAMES[m], ms(ind), ms(zs), ms(np.array(ind) - np.array(zs))]
        row += [ms([get(loso[m][s], "tnc", k) for s in scs]) for k in KS]
        row += [ms([get(loso[m][s], "adapt", k) for s in scs]) for k in KS]
        row += [ms([get(loso[m][s], "adapt_tnc", k) for s in scs]) for k in KS]
        row += [ms(np.array(ind) - np.array(best))]
        rows4.append(row)
        summary.setdefault(m, {})["loso"] = row
    t4 = ("ShanghaiTech leave-one-scene-out: k normal videos of the unseen scene (a new camera). Mean±std over the "
          "12 test scenes, AUC %. In-domain = v2 model trained on all scenes (seed mean).")
    md.append(md_table(t4, hdr4, rows4)); tex.append(tex_table(t4, hdr4, rows4))

    # ------------------------------------------------------------------ figure
    if curves:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
        for ax, kind, ttl in ((axes[0], "tnc", "TNC (training-free)"), (axes[1], "adapt_tnc", "Adapt + TNC")):
            for m in ORDER:
                if m in curves:
                    ln, = ax.plot([0, *KS], [curves[m]["zs"], *curves[m][kind]], marker="o", label=NAMES[m])
            ax.set_title(ttl); ax.set_xlabel("normal target videos k"); ax.grid(alpha=.3)
        axes[0].set_ylabel("cross-dataset AUC %"); axes[1].legend(fontsize=7)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(a.out, "figs", f"fewshot_curve.{ext}"), dpi=200)

    open(os.path.join(a.out, "tables_v2.md"), "w", encoding="utf-8").write("\n".join(md))
    open(os.path.join(a.out, "tables_v2.tex"), "w", encoding="utf-8").write("\n".join(tex))
    json.dump(summary, open(os.path.join(a.out, "summary_v2.json"), "w"), indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
