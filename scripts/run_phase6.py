"""Phase 6: Explain-then-Triage. Cluster alerts on unseen attacks into families and describe each family.

One benign-only detector per seed (the variant selected most often across that seed's folds, chosen on
validation data) flags test flows of every attack class plus benign false alarms. The alerts are
clustered in four spaces: SHAP explanations, raw features, autoencoder latent codes and per-feature
reconstruction errors, with HDBSCAN and with k-means (k by silhouette; k = number of hidden classes as
a label-aware reference). Clusters are compared with the hidden attack labels (ARI, NMI, purity, on
clustered alerts and on all alerts with HDBSCAN noise as singletons), and each SHAP cluster gets a
family signature.

Usage:  python scripts/run_phase6.py --dataset unsw_nb15 [--seeds 0] [--recluster]
Needs the Phase 3 models. Finished seeds are skipped on rerun; --recluster recomputes the metrics of
finished seeds from their saved spaces.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CONFIG_DIR, FIGURES_DIR, RESULTS_DIR, load_config  # noqa: E402
from src.data.splits import fold_masks, iter_seeds  # noqa: E402
from src.explain.methods import background, load_scorer, shap_values  # noqa: E402
from src.triage.cluster import embed, hdbscan, kmeans, kmeans_fixed, latent, score, signatures  # noqa: E402
from src.utils.latex import write_latex_table  # noqa: E402
from src.utils.plotting import DOUBLE_COL, save_figure, use_paper_style  # noqa: E402

METHODS = {"hdbscan": "HDBSCAN", "kmeans": "k-means", "kmeans_true_k": "k-means, true k"}
SPACES = {"shap": "SHAP explanations", "raw": "Raw features", "latent": "AE latent", "recon": "Recon. errors"}
FALSE_ALARM = "False alarm"


def detector_variant(phase3: Path, seed: int) -> str:
    picks = pd.read_csv(phase3 / "selected_models.csv")
    return picks.loc[picks["seed"] == seed, "variant"].str.removesuffix("+if").value_counts().index[0]


def alerts(cfg, data, f, threshold, p6, rng) -> np.ndarray:
    seed, cap = data.seed, p6["alerts_per_class"]
    picks = []
    for k in data.classes:
        test = np.flatnonzero(fold_masks(data.split, cfg, k, seed)["test"] & (data.labels == k))
        hit = test[f.predict(data.X[test]) > threshold]
        picks.append(rng.choice(hit, min(len(hit), cap), replace=False))
    if p6["include_false_alarms"]:
        benign = np.flatnonzero(fold_masks(data.split, cfg, data.classes[0], seed)["test"]
                                & (data.labels == cfg.benign_label))
        hit = benign[f.predict(data.X[benign]) > threshold]
        picks.append(rng.choice(hit, min(len(hit), cap), replace=False))
    return np.concatenate(picks)


def run_seed(cfg, data, p4, p6, out: Path) -> None:
    seed, phase3 = data.seed, RESULTS_DIR / "phase3" / cfg.dataset
    variant = detector_variant(phase3, seed)
    f = load_scorer(phase3, seed, variant)
    role = data.split[f"seed_{seed}"].to_numpy()
    benign = data.labels == cfg.benign_label
    X_train, X_val = data.X[(role == "train") & benign], data.X[(role == "val") & benign]
    threshold = np.percentile(f.predict(X_val), p6["threshold_percentile"])
    rng = np.random.default_rng(seed)
    rows = alerts(cfg, data, f, threshold, p6, rng)
    X = data.X[rows]
    truth = np.where(data.labels[rows] == cfg.benign_label, FALSE_ALARM, data.labels[rows]).astype(str)
    shap = shap_values(f, background(X_train, p4, seed), X, p4["shap_samples"], seed)
    spaces = {"shap": shap, "raw": X, "latent": latent(f, X), "recon": f.feature_errors(X)}

    metrics, labels = cluster(spaces, truth, p6, seed)
    metrics = metrics.assign(variant=variant, n_alerts=len(rows))

    names = data.preprocessor.feature_names
    sig = pd.DataFrame(signatures(labels["shap"], truth, shap, X, X_train.mean(axis=0), names,
                                  p6["signature_features"])).assign(seed=seed)
    np.savez_compressed(out / "parts" / f"seed{seed}_spaces.npz", truth=truth, rows=rows, **spaces,
                        hdbscan_shap=labels["shap"])
    sig.to_csv(out / "parts" / f"seed{seed}_signatures.csv", index=False)
    save_metrics(metrics, out, seed)


def cluster(spaces: dict, truth: np.ndarray, p6: dict, seed: int) -> tuple[pd.DataFrame, dict]:
    metrics, labels = [], {}
    for space in SPACES:
        E = embed(spaces[space], p6["pca_components"], seed)
        hd = hdbscan(E, p6["hdbscan"])
        km, k = kmeans(E, p6["kmeans_k"], p6["silhouette_sample"], seed)
        true_k = len(np.unique(truth))
        labels[space] = hd
        metrics += [{"seed": seed, "space": space, "method": "hdbscan", **score(truth, hd)},
                    {"seed": seed, "space": space, "method": "kmeans", "k": k, **score(truth, km)},
                    {"seed": seed, "space": space, "method": "kmeans_true_k", "k": true_k,
                     **score(truth, kmeans_fixed(E, true_k, seed))}]
    return pd.DataFrame(metrics), labels


def recluster(p6: dict, out: Path, seed: int) -> None:
    path = out / "parts" / f"seed{seed}_metrics.csv"
    old = pd.read_csv(path)
    z = np.load(out / "parts" / f"seed{seed}_spaces.npz")
    metrics, _ = cluster({s: z[s] for s in SPACES}, z["truth"], p6, seed)
    save_metrics(metrics.assign(variant=old["variant"].iloc[0], n_alerts=old["n_alerts"].iloc[0]), out, seed)


def save_metrics(metrics: pd.DataFrame, out: Path, seed: int) -> None:
    metrics.to_csv(out / "parts" / f"seed{seed}_metrics.csv", index=False)
    print(metrics[["space", "method", "n_clusters", "noise_frac", "ari", "ari_all", "nmi", "nmi_all", "purity", "reduction"]]
          .round(3).to_string(index=False), flush=True)


def tsne_figure(cfg, p6, out: Path, seed: int) -> None:
    z = np.load(out / "parts" / f"seed{seed}_spaces.npz")
    truth = z["truth"]
    keep = np.random.default_rng(0).permutation(len(truth))[: p6["tsne_points"]]
    classes = sorted(set(truth) - {FALSE_ALARM}) + [FALSE_ALARM]
    colors = plt.get_cmap("tab10")
    use_paper_style()
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COL, 5.6))
    for ax, space in zip(axes.flat, SPACES):
        E = embed(z[space][keep], p6["pca_components"], seed)
        P = TSNE(perplexity=30, init="pca", random_state=0).fit_transform(E)
        for i, c in enumerate(classes):
            m = truth[keep] == c
            ax.scatter(P[m, 0], P[m, 1], s=2, color="#999999" if c == FALSE_ALARM else colors(i % 10), label=c,
                       rasterized=True)
        ax.set_title(SPACES[space])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    axes[0, 0].legend(markerscale=4, frameon=False, fontsize=6, loc="best")
    save_figure(fig, FIGURES_DIR / "phase6" / f"{cfg.dataset}_tsne")


def report(cfg, p6, out: Path) -> None:
    metrics = pd.concat([pd.read_csv(p) for p in sorted((out / "parts").glob("seed*_metrics.csv"))], ignore_index=True)
    sig = pd.concat([pd.read_csv(p) for p in sorted((out / "parts").glob("seed*_signatures.csv"))], ignore_index=True)
    metrics.to_csv(out / "triage_results.csv", index=False)
    sig.to_csv(out / "signatures.csv", index=False)

    cols = ["ari", "nmi", "purity", "ari_all", "nmi_all", "n_clusters", "noise_frac", "reduction"]
    summary = metrics.groupby(["method", "space"])[cols].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(out / "summary.csv", index=False)

    def cell(row, m, digits=3):
        return f"{row[f'{m}_mean']:.{digits}f}" + r"\textpm{}" + f"{np.nan_to_num(row[f'{m}_std']):.{digits}f}"

    summary = summary.sort_values(["method", "space"], key=lambda c: c.map({**{m: i for i, m in enumerate(METHODS)},
                                                                         **{s: i for i, s in enumerate(SPACES)}}))
    table = pd.DataFrame([{"Method": METHODS[r["method"]], "Space": SPACES[r["space"]],
                           "ARI": cell(r, "ari"), "NMI": cell(r, "nmi"), "Purity": cell(r, "purity"),
                           "ARI (all)": cell(r, "ari_all"), "NMI (all)": cell(r, "nmi_all"),
                           "Clusters": cell(r, "n_clusters", 1),
                           "Noise": cell(r, "noise_frac"), "Reduction": cell(r, "reduction", 1)}
                          for _, r in summary.iterrows()])
    name = cfg.dataset.upper().replace("_", "-")
    write_latex_table(table, out / "triage.tex",
                      f"Alert triage, {name}: clusters against the hidden attack labels, mean\\textpm{{}}std over seeds. "
                      "ARI, NMI, purity: clustered alerts; (all): every alert, unclustered ones as singletons. "
                      "Noise: share of alerts HDBSCAN leaves unclustered. Reduction: alerts per item to review "
                      "(clusters plus unclustered alerts).", f"tab:{cfg.dataset}_triage")

    first = sig[sig["seed"] == sig["seed"].min()].sort_values("size", ascending=False).head(15)
    first = first.assign(share=first["dominant_share"].map("{:.0%}".format).str.replace("%", r"\%", regex=False))
    write_latex_table(first[["cluster", "size", "dominant_label", "share", "signature"]]
                      .rename(columns={"cluster": "Cluster", "size": "Alerts", "dominant_label": "Dominant class",
                                       "share": "Share", "signature": "Family signature (top SHAP features)"}),
                      out / "signatures.tex", f"Family signatures of the largest SHAP-space clusters, {name}.",
                      f"tab:{cfg.dataset}_signatures")
    print(summary[["method", "space", "ari_mean", "ari_all_mean", "nmi_mean", "nmi_all_mean", "purity_mean",
                   "n_clusters_mean", "noise_frac_mean", "reduction_mean"]].round(3).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--recluster", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.dataset)
    p4 = json.loads((CONFIG_DIR / "phase4.json").read_text())
    p6 = json.loads((CONFIG_DIR / "phase6.json").read_text())
    out = RESULTS_DIR / "phase6" / cfg.dataset
    (out / "parts").mkdir(parents=True, exist_ok=True)
    (out / "phase6_config.json").write_text(json.dumps(p6, indent=2))
    done = [s for s in (args.seeds or cfg.seeds) if (out / "parts" / f"seed{s}_metrics.csv").exists()]
    if args.recluster:
        for s in done:
            recluster(p6, out, s)
    seeds = [s for s in (args.seeds or cfg.seeds) if s not in done]
    if seeds:
        for data in iter_seeds(cfg, seeds):
            run_seed(cfg, data, p4, p6, out)
    report(cfg, p6, out)
    tsne_figure(cfg, p6, out, min(args.seeds or cfg.seeds))


if __name__ == "__main__":
    main()
