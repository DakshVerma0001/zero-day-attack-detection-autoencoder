"""Phase 7: cross-dataset comparison and the paper's summary tables and figures.

Reads the saved results of Phases 2-6 for every dataset and writes:
* detector.tex / detector.csv: baselines against the proposed detector (macro over unseen classes).
* explanations.tex: fidelity, stability and cost of SHAP, LIME and reconstruction error.
* triage.tex / triage_paired.csv: clustering of alerts by space, and SHAP against each other space per seed
  (one-sided exact sign test over seeds; with five seeds the smallest possible p is 0.031).
* claims.csv: each headline claim and whether it holds on every dataset.
* figures/phase7: pipeline diagram and the triage comparison.

Usage:  python scripts/run_phase7.py
"""
from __future__ import annotations

import sys
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import FIGURES_DIR, RESULTS_DIR  # noqa: E402
from src.utils.latex import write_latex_table  # noqa: E402
from src.utils.plotting import DOUBLE_COL, SERIES, TEXT, TEXT_MUTED, save_figure, use_paper_style  # noqa: E402

DATASETS = {"unsw_nb15": "UNSW-NB15", "cicids2017": "CICIDS2017"}
THRESHOLD = "p95"
MODELS = {"phase2": {"ocsvm": "One-class SVM", "hindy_ocsvm": "Hindy OCSVM", "hindy_ae": "Hindy AE",
                     "random_forest": "Random forest (supervised)", "xgboost": "XGBoost (supervised)"},
          "phase3": {"isolation_forest": "Isolation Forest", "plain_ae": "Plain AE", "proposed": "Proposed AE",
                     "oracle_upper_bound": "Oracle selection"}}
METRICS = {"auroc": "AUROC", "auprc": "AUPRC", "dr": "DR", "fpr": "FPR", "f1": "F1"}
SPACES = {"shap": "SHAP", "raw": "Raw", "latent": "AE latent", "recon": "Recon. error"}
OUT = RESULTS_DIR / "phase7"


def pm(mean: float, std: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f}" + r"\textpm{}" + f"{0.0 if np.isnan(std) else std:.{digits}f}"


def detector() -> pd.DataFrame:
    rows = []
    for ds, name in DATASETS.items():
        frames = []
        for phase, models in MODELS.items():
            path = RESULTS_DIR / ("phase2" if phase == "phase2" else "phase3") / ds / "raw_results.csv"
            if phase == "phase3":
                path = path.with_name("final_results.csv")
            raw = pd.read_csv(path)
            frames.append(raw[raw["model"].isin(models) & (raw["threshold"] == THRESHOLD)]
                          .assign(label=lambda d, m=models: d["model"].map(m)))
        raw = pd.concat(frames)
        per_seed = raw.groupby(["label", "seed"])[list(METRICS)].mean().reset_index()
        for label, g in per_seed.groupby("label"):
            rows.append({"dataset": name, "model": label, "seeds": len(g),
                         **{f"{m}_mean": g[m].mean() for m in METRICS}, **{f"{m}_std": g[m].std() for m in METRICS}})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "detector.csv", index=False)
    order = {m: i for i, m in enumerate([v for models in MODELS.values() for v in models.values()])}
    table = table.sort_values(["dataset", "model"], key=lambda c: c.map(order) if c.name == "model" else c)
    tex = pd.DataFrame({"Dataset": table["dataset"], "Model": table["model"], "Seeds": table["seeds"],
                        **{METRICS[m]: [pm(a, b) for a, b in zip(table[f"{m}_mean"], table[f"{m}_std"])]
                           for m in METRICS}})
    write_latex_table(tex, OUT / "detector.tex",
                      f"Zero-day detection, macro average over leave-one-attack-out classes, mean\\textpm{{}}std over "
                      f"seeds, threshold at the {THRESHOLD[1:]}th percentile of benign validation scores.",
                      "tab:detector")
    return table


def explanations() -> pd.DataFrame:
    frames = [pd.read_csv(RESULTS_DIR / "phase5" / ds / "quality_summary.csv").assign(Dataset=name)
              for ds, name in DATASETS.items()]
    table = pd.concat(frames, ignore_index=True)
    cols = ["Dataset", "Method", "Rise@5", "Drop@5", "Seeds J", "Reruns J", "Noise J", "Seconds"]
    table[cols].to_csv(OUT / "explanations.csv", index=False)
    write_latex_table(table[cols], OUT / "explanations.tex",
                      "Explanation quality. Rise@5: share of the score gap to benign neighbours recovered by inserting "
                      "the top-5 features (random features: see Phase 5 tables); Drop@5: score removed by deleting them; "
                      "J: top-5 Jaccard across detector seeds, explainer reruns and input noise; Seconds per flow.",
                      "tab:explanations")
    return table


def triage() -> tuple[pd.DataFrame, pd.DataFrame]:
    summary, paired = [], []
    for ds, name in DATASETS.items():
        res = pd.read_csv(RESULTS_DIR / "phase6" / ds / "triage_results.csv")
        for (method, space), g in res.groupby(["method", "space"]):
            summary.append({"dataset": name, "method": method, "space": space, "n": len(g),
                            **{f"{m}_mean": g[m].mean() for m in ("ari_all", "nmi_all", "noise_frac", "reduction")},
                            **{f"{m}_std": g[m].std() for m in ("ari_all", "nmi_all", "noise_frac", "reduction")}})
        for method, g in res.groupby("method"):
            wide = g.pivot(index="seed", columns="space", values="ari_all")
            for other in SPACES:
                if other == "shap":
                    continue
                diff = wide["shap"] - wide[other]
                paired.append({"dataset": name, "method": method, "versus": other, "mean_diff": diff.mean(),
                               "std_diff": diff.std(), "seed_wins": int((diff > 0).sum()), "seeds": len(diff),
                               "sign_test_p": sum(comb(len(diff), i) for i in range((diff > 0).sum(), len(diff) + 1)) / 2 ** len(diff)})
    summary, paired = pd.DataFrame(summary), pd.DataFrame(paired)
    summary.to_csv(OUT / "triage.csv", index=False)
    paired.to_csv(OUT / "triage_paired.csv", index=False)

    show = summary[summary["method"].isin(["hdbscan", "kmeans_true_k"])]
    names = {"hdbscan": "HDBSCAN", "kmeans_true_k": "k-means, true k"}
    tex = pd.DataFrame({"Dataset": show["dataset"], "Method": show["method"].map(names),
                        "Space": show["space"].map(SPACES),
                        "ARI": [pm(a, b) for a, b in zip(show["ari_all_mean"], show["ari_all_std"])],
                        "NMI": [pm(a, b) for a, b in zip(show["nmi_all_mean"], show["nmi_all_std"])],
                        "Noise": [pm(a, b, 2) for a, b in zip(show["noise_frac_mean"], show["noise_frac_std"])],
                        "Reduction": [pm(a, b, 1) for a, b in zip(show["reduction_mean"], show["reduction_std"])]})
    write_latex_table(tex, OUT / "triage.tex",
                      "Alert triage across datasets. ARI and NMI over all alerts (unclustered alerts count as clusters "
                      "of one), mean\\textpm{}std over seeds. Reduction: alerts per item to review.", "tab:triage")
    return summary, paired


def claims(det: pd.DataFrame, exp: pd.DataFrame, summary: pd.DataFrame, paired: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ds, name in DATASETS.items():
        d = det[det["dataset"] == name].set_index("model")
        e = exp[exp["Dataset"] == name].set_index("Method")
        ins = pd.read_csv(RESULTS_DIR / "phase5" / ds / "insertion.csv")
        at5 = ins[ins["k"] == 5].groupby("method")["score_rise"].mean()
        p = paired[(paired["dataset"] == name) & (paired["method"] == "hdbscan")]
        rows += [
            {"dataset": name, "claim": "Proposed AE beats plain AE (AUROC)", "holds":
             d.loc["Proposed AE", "auroc_mean"] > d.loc["Plain AE", "auroc_mean"],
             "value": d.loc["Proposed AE", "auroc_mean"] - d.loc["Plain AE", "auroc_mean"]},
            {"dataset": name, "claim": "SHAP insertion beats random features (Rise@5)", "holds":
             at5["shap"] > at5["random"], "value": at5["shap"] - at5["random"]},
            {"dataset": name, "claim": "SHAP more stable than LIME across explainer reruns", "holds":
             e.loc["SHAP", "Reruns J"] > e.loc["LIME", "Reruns J"], "value": e.loc["SHAP", "Reruns J"] - e.loc["LIME", "Reruns J"]},
            {"dataset": name, "claim": "SHAP faster than LIME", "holds": e.loc["SHAP", "Seconds"] < e.loc["LIME", "Seconds"],
             "value": e.loc["LIME", "Seconds"] / e.loc["SHAP", "Seconds"]},
            {"dataset": name, "claim": "SHAP space has the highest mean ARI (HDBSCAN, all alerts)", "holds":
             bool((p["mean_diff"] > 0).all()), "value": p["mean_diff"].min()},
        ]
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "claims.csv", index=False)
    return table


def pipeline_figure() -> None:
    steps = [("Benign traffic", "train the\nautoencoder on\nbenign flows only"), ("Detect", "flag flows above\nthe benign p95\nthreshold"),
             ("Explain", "SHAP: features that\npushed the score\nup"), ("Cluster", "HDBSCAN on the\nexplanation\nvectors"),
             ("Describe", "family signature:\ntop features\nper cluster"), ("Analyst", "reviews families,\nnot single\nalerts")]
    use_paper_style()
    fig, ax = plt.subplots(figsize=(DOUBLE_COL, 1.35))
    w, gap = 1.0, 0.2
    for i, (title, body) in enumerate(steps):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0), w, 1, boxstyle="round,pad=0.02,rounding_size=0.06", linewidth=0.8,
                                    edgecolor=SERIES[0] if i in (2, 3) else TEXT_MUTED,
                                    facecolor="#e9f1fb" if i in (2, 3) else "white"))
        ax.text(x + w / 2, 0.72, title, ha="center", va="center", fontsize=7.5, fontweight="bold", color=TEXT)
        ax.text(x + w / 2, 0.33, body, ha="center", va="center", fontsize=6, color=TEXT_MUTED, linespacing=1.15)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.02, 0.5), xytext=(x + w + 0.02, 0.5),
                        arrowprops={"arrowstyle": "->", "color": TEXT_MUTED, "lw": 0.9})
    ax.set_xlim(-0.05, len(steps) * (w + gap) - gap + 0.05)
    ax.set_ylim(-0.06, 1.06)
    ax.axis("off")
    save_figure(fig, FIGURES_DIR / "phase7" / "pipeline")


def triage_figure(summary: pd.DataFrame) -> None:
    use_paper_style()
    methods = {"hdbscan": "HDBSCAN", "kmeans_true_k": "k-means, true k"}
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, 2.4), sharey=True)
    width = 0.8 / len(SPACES)
    for ax, (method, label) in zip(axes, methods.items()):
        for j, (space, space_label) in enumerate(SPACES.items()):
            vals = [summary[(summary["dataset"] == n) & (summary["method"] == method) & (summary["space"] == space)].iloc[0]
                    for n in DATASETS.values()]
            xs = np.arange(len(vals)) + (j - 1.5) * width
            ax.bar(xs, [v["ari_all_mean"] for v in vals], width * 0.92, yerr=[v["ari_all_std"] for v in vals],
                   color=SERIES[j], error_kw={"lw": 0.7, "capsize": 1.5}, label=space_label)
        ax.set_xticks(range(len(DATASETS)), list(DATASETS.values()))
        ax.set_title(label)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("ARI over all alerts")
    axes[0].set_ylim(0, 0.75)
    axes[0].legend(frameon=False, ncol=4, loc="upper left", columnspacing=1, handlelength=1)
    save_figure(fig, FIGURES_DIR / "phase7" / "triage_comparison")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    det, exp = detector(), explanations()
    summary, paired = triage()
    table = claims(det, exp, summary, paired)
    pipeline_figure()
    triage_figure(summary)
    print(det[["dataset", "model", "seeds", "auroc_mean", "auroc_std", "dr_mean", "fpr_mean"]].round(3).to_string(index=False))
    print(paired.round(3).to_string(index=False))
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
