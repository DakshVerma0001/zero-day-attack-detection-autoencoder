"""Phase 6 extras: what triage in each space is worth to an analyst, and how robust it is.

Reads the alert spaces saved by run_phase6.py (no detector or SHAP is recomputed) and writes, per dataset:
* effort.csv / effort.tex: labelling accuracy within a review budget, when the analyst labels one
  cluster at a time (largest first) and every unclustered alert on its own.
* dismissal.csv: share of false alarms and of attack alerts removed when clusters whose majority is a
  false alarm are dismissed.
* signature_stability.csv: overlap of family signatures (top SHAP features per class) across detector seeds.
* sensitivity.csv: ARI over all alerts for a grid of HDBSCAN settings, for each space and for the
  hybrid space (SHAP and raw features together). The grid is fixed in advance and reported in full.
* figures/phase6/{dataset}_effort

Usage:  python scripts/run_triage_extras.py --dataset unsw_nb15
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations, product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CONFIG_DIR, FIGURES_DIR, RESULTS_DIR  # noqa: E402
from src.triage.cluster import embed, hdbscan, singletons  # noqa: E402
from src.utils.latex import write_latex_table  # noqa: E402
from src.utils.plotting import DOUBLE_COL, SERIES, save_figure, use_paper_style  # noqa: E402

SPACES = {"shap": "SHAP", "raw": "Raw", "latent": "AE latent", "recon": "Recon. error",
          "hybrid": "SHAP + raw"}
BUDGETS = (0.02, 0.05, 0.10, 0.25)
GRID = {"min_cluster_size": (10, 15, 25, 40), "min_samples": (3, 5, 10)}
FALSE_ALARM = "False alarm"


def load(out: Path, seed: int) -> dict:
    z = np.load(out / "parts" / f"seed{seed}_spaces.npz")
    spaces = {s: z[s] for s in ("shap", "raw", "latent", "recon")}
    spaces["hybrid"] = np.hstack([spaces["shap"], spaces["raw"]])
    return {"truth": z["truth"], "spaces": spaces}


def effort_curve(truth: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative reviews against alerts correctly labelled when clusters are reviewed largest first."""
    groups = singletons(pred)
    ids, sizes = np.unique(groups, return_counts=True)
    gains = []
    for g in ids:
        members = truth[groups == g]
        gains.append(np.unique(members, return_counts=True)[1].max())
    order = np.argsort(-sizes, kind="stable")
    n = len(truth)
    reviews = np.cumsum(np.ones(len(ids)))
    # reviewing the largest clusters first; among singletons order is irrelevant
    return reviews / n, np.cumsum(np.array(gains)[order]) / n


def at_budget(curve: tuple[np.ndarray, np.ndarray], budget: float) -> float:
    x, y = curve
    k = np.searchsorted(x, budget, side="right")
    return float(y[k - 1]) if k else 0.0


def dismissal(truth: np.ndarray, pred: np.ndarray) -> dict:
    dismissed = np.zeros(len(truth), dtype=bool)
    for c in np.unique(pred[pred >= 0]):
        member = pred == c
        labels, counts = np.unique(truth[member], return_counts=True)
        dismissed[member] = labels[counts.argmax()] == FALSE_ALARM
    false = truth == FALSE_ALARM
    return {"false_alarms_removed": dismissed[false].mean(), "attacks_lost": dismissed[~false].mean(),
            "reviews": len(np.unique(singletons(pred)))}


def signature_stability(out: Path, seeds: list[int]) -> pd.DataFrame:
    sig = pd.read_csv(out / "signatures.csv")
    features = lambda s: {f.rsplit(" ", 1)[0] for f in s.split(", ")}
    per_seed = {}
    for seed, g in sig.groupby("seed"):
        for label, h in g[g["dominant_share"] >= 0.6].groupby("dominant_label"):
            per_seed.setdefault(label, {})[seed] = set().union(*(features(s) for s in h["signature"]))
    rows = []
    for label, by_seed in per_seed.items():
        if len(by_seed) >= 2:
            jac = [len(a & b) / len(a | b) for a, b in combinations(by_seed.values(), 2)]
            rows.append({"class": label, "seeds_with_family": len(by_seed), "mean_jaccard": np.mean(jac)})
    return pd.DataFrame(rows).sort_values("class")


def evaluate(out: Path, seeds: list[int], p6: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    effort, dismiss, sens, curves = [], [], [], {}
    for seed in seeds:
        data = load(out, seed)
        truth = data["truth"]
        for space, Z in data["spaces"].items():
            E = embed(Z, p6["pca_components"], seed)
            pred = hdbscan(E, p6["hdbscan"])
            curve = effort_curve(truth, pred)
            curves.setdefault(space, []).append(curve)
            effort.append({"seed": seed, "space": space,
                           **{f"accuracy@{int(b * 100)}%": at_budget(curve, b) for b in BUDGETS}})
            dismiss.append({"seed": seed, "space": space, **dismissal(truth, pred)})
            for mcs, ms in product(*GRID.values()):
                labels = hdbscan(E, {"min_cluster_size": mcs, "min_samples": ms})
                sens.append({"seed": seed, "space": space, "min_cluster_size": mcs, "min_samples": ms,
                             "ari_all": adjusted_rand_score(truth, singletons(labels))})
        print(f"seed {seed} done", flush=True)
    chance = [{"seed": s, "space": "none", **{f"accuracy@{int(b * 100)}%": b for b in BUDGETS}} for s in seeds]
    return pd.DataFrame(effort + chance), pd.DataFrame(dismiss), pd.DataFrame(sens), curves


def figure(curves: dict, cfg_name: str) -> None:
    use_paper_style()
    fig, ax = plt.subplots(figsize=(DOUBLE_COL / 2 + 0.4, 2.6))
    grid = np.linspace(0, 0.5, 200)
    for i, (space, runs) in enumerate(curves.items()):
        ys = [np.interp(grid, x, y, left=0) for x, y in runs]
        ax.plot(grid * 100, np.mean(ys, axis=0), color=SERIES[i], label=SPACES[space])
    ax.plot(grid * 100, grid, color="#888888", linestyle="--", label="No clustering")
    ax.set_xlabel("Reviews (% of alerts)")
    ax.set_ylabel("Alerts correctly labelled")
    ax.legend(frameon=False, fontsize=6)
    save_figure(fig, FIGURES_DIR / "phase6" / f"{cfg_name}_effort")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    out = RESULTS_DIR / "phase6" / args.dataset
    p6 = json.loads((CONFIG_DIR / "phase6.json").read_text())
    seeds = sorted(int(p.stem.split("_")[0][4:]) for p in (out / "parts").glob("seed*_spaces.npz"))

    effort, dismiss, sens, curves = evaluate(out, seeds, p6)
    effort.to_csv(out / "effort.csv", index=False)
    dismiss.to_csv(out / "dismissal.csv", index=False)
    sens.to_csv(out / "sensitivity.csv", index=False)
    signature_stability(out, seeds).to_csv(out / "signature_stability.csv", index=False)
    figure(curves, args.dataset)

    name = args.dataset.upper().replace("_", "-")
    cols = [c for c in effort.columns if c.startswith("accuracy")]
    summary = effort.groupby("space")[cols].mean().round(3)
    table = summary.rename(index={**SPACES, "none": "No clustering"}).reset_index().rename(columns={"space": "Space"})
    write_latex_table(table, out / "effort.tex",
                      f"Analyst effort, {name}: share of alerts correctly labelled within a review budget "
                      "(share of alerts reviewed), HDBSCAN clusters labelled by one review each.",
                      f"tab:{args.dataset}_effort")

    best = sens.groupby(["seed", "min_cluster_size", "min_samples"])["ari_all"].idxmax()
    winners = sens.loc[best.values, "space"].value_counts()
    print(summary.to_string())
    print(dismiss.groupby("space")[["false_alarms_removed", "attacks_lost", "reviews"]].mean().round(3).to_string())
    print("best space per (seed, setting):", winners.to_dict())
    print(signature_stability(out, seeds).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
