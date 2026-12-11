"""Phase 5: explanation quality (fidelity, stability, agreement, sanity) after Warnecke et al. (2020).

* Fidelity: replace the top-k features of each alert by the values of its nearest benign training
  flows and measure how far the anomaly score falls (normalised so 1 = back to the median benign
  score) and how many alerts drop below the threshold, against k random features. Replacement by
  the benign mean is also reported: it creates value combinations no benign flow has (fractional
  one-hot columns, means of near-binary features), which the detector itself flags as anomalous.
* Insertion: the reverse test. Start from each alert's nearest benign flows, put back the alert's
  top-k values and measure the share of the alerts' score gap to those flows that is recovered (ratio of means over alerts). Partial replacement breaks
  feature correlations in both tests, so each method is read against random features.
* Stability: top-k overlap (Jaccard) across the five detector seeds, across explainer reruns on one
  detector, and under small Gaussian noise on the numeric features.
* Agreement: Kendall's tau and top-k overlap between methods.
* Sanity: top features per unseen class with their direction relative to benign traffic.

Usage:  python scripts/run_phase5.py --dataset unsw_nb15
Needs the Phase 3 models and Phase 4 explanations. Finished classes are skipped on rerun.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CONFIG_DIR, FIGURES_DIR, RESULTS_DIR, load_config  # noqa: E402
from src.data.splits import iter_seeds  # noqa: E402
from src.explain.methods import lime_values, load_scorer, shap_values  # noqa: E402
from src.explain.quality import (deletion_scores, jaccard, kendall, mean_pairwise_jaccard, order,  # noqa: E402
                                 top_k)
from src.utils.latex import write_latex_table  # noqa: E402
from src.utils.plotting import DOUBLE_COL, SERIES, save_figure, use_paper_style  # noqa: E402

METHODS = ["shap", "lime", "recon"]
LABELS = {"shap": "SHAP", "lime": "LIME", "recon": "Recon. error", "random": "Random"}
PARTS = ("deletion", "insertion", "stability", "agreement", "sanity")


def rankings(z, p5, rng) -> dict:
    out = {m: [order(z[m])] for m in METHODS}
    out["random"] = [np.argsort(rng.random(z["X"].shape), axis=1) for _ in range(p5["random_draws"])]
    return out


def fidelity(f, X, z, fills, threshold, benign_level, p5, rng) -> pd.DataFrame:
    base = f.predict(X)
    span = np.maximum(base - benign_level, 1e-9)[None, :, None]
    ks = np.arange(p5["max_k"] + 1)
    rows = []
    for reference, references in fills.items():
        for method, draws in rankings(z, p5, rng).items():
            scores = np.stack([deletion_scores(f, X, r, fill, ks) for r in draws for fill in references])
            drop = ((base[None, :, None] - scores) / span).mean(axis=(0, 1))
            flip = (scores <= threshold).mean(axis=(0, 1))
            rows += [{"reference": reference, "method": method, "k": int(k), "score_drop": d, "flip_rate": r}
                     for k, d, r in zip(ks, drop, flip)]
    return pd.DataFrame(rows)


def insertion(f, X, z, starts, threshold, p5, rng) -> pd.DataFrame:
    target = f.predict(X)
    ks = np.arange(p5["max_k"] + 1)
    rows = []
    for method, draws in rankings(z, p5, rng).items():
        rise, above = [], []
        for r in draws:
            for start in starts:
                origin = f.predict(start)
                scores = deletion_scores(f, start, r, X, ks)
                rise.append((scores - origin[:, None]).mean(axis=0) / (target - origin).mean())
                above.append(scores > threshold)
        rise, above = np.mean(rise, axis=0), np.mean(above, axis=(0, 1))
        rows += [{"reference": "nearest_benign", "method": method, "k": int(k), "score_rise": a, "alert_rate": b}
                 for k, a, b in zip(ks, rise, above)]
    return pd.DataFrame(rows)


def stability(k, z, f, X_train, numeric, ctx, p4, p5, rng) -> pd.DataFrame:
    K, seed = p5["top_k"], ctx["reference"]
    others = [np.load(p) for p in sorted(ctx["phase4"].glob(f"seed*_{k}.npz"))]
    n = min([p5["stability_flows"]] + [len(o["rows"]) for o in others])
    X, bg = z["X"][:n], z["background"]
    rows = [{"method": m, "kind": "detector_seeds", "n": n,
             "jaccard": mean_pairwise_jaccard([top_k(o[m][:n], K) for o in others])} for m in METHODS]

    runs = range(seed, seed + p5["explainer_runs"])
    rows += [
        {"method": "shap", "kind": "explainer_runs", "n": n,
         "jaccard": mean_pairwise_jaccard([top_k(shap_values(f, bg, X, p4["shap_samples"], r), K) for r in runs])},
        {"method": "lime", "kind": "explainer_runs", "n": n,
         "jaccard": mean_pairwise_jaccard([top_k(lime_values(f, X_train, X, ctx["names"], p4, r), K) for r in runs])},
        {"method": "recon", "kind": "explainer_runs", "n": n, "jaccard": 1.0},
    ]

    noisy = X + p5["noise_std"] * rng.standard_normal(X.shape).astype(np.float32) * numeric
    again = {"shap": shap_values(f, bg, noisy, p4["shap_samples"], seed),
             "lime": lime_values(f, X_train, noisy, ctx["names"], p4, seed),
             "recon": f.feature_errors(noisy)}
    rows += [{"method": m, "kind": "input_noise", "n": n,
              "jaccard": jaccard(top_k(z[m][:n], K), top_k(again[m], K)).mean()} for m in METHODS]
    return pd.DataFrame(rows)


def agreement(z, p5) -> pd.DataFrame:
    K = p5["top_k"]
    return pd.DataFrame([{"pair": f"{LABELS[a]} vs {LABELS[b]}", "kendall_tau": np.nanmean(kendall(z[a], z[b])),
                          "top_jaccard": jaccard(top_k(z[a], K), top_k(z[b], K)).mean()}
                         for a, b in combinations(METHODS, 2)])


def sanity(z, fill, names, p5) -> pd.DataFrame:
    shap = z["shap"].mean(axis=0)
    direction = z["X"].mean(axis=0) - fill
    return pd.DataFrame([{"rank": r, "feature": names[j], "mean_shap": shap[j], "value_vs_benign": direction[j]}
                         for r, j in enumerate(np.argsort(-shap)[: p5["top_k"]], 1)])


def evaluate(cfg, p4, p5, out: Path) -> None:
    ctx = {"reference": cfg.seeds[0], "phase3": RESULTS_DIR / "phase3" / cfg.dataset,
           "phase4": RESULTS_DIR / "phase4" / cfg.dataset}
    files = sorted(ctx["phase4"].glob(f"seed{ctx['reference']}_*.npz"))
    def missing(path):
        k = path.stem.split("_", 1)[1]
        return [x for x in PARTS if not (out / "parts" / f"{k}_{x}.csv").exists()]

    todo = [p for p in files if missing(p)]
    if not todo:
        return
    data = next(iter_seeds(cfg, [ctx["reference"]]))
    role = data.split[f"seed_{ctx['reference']}"].to_numpy()
    benign = data.labels == cfg.benign_label
    X_train, X_val = data.X[(role == "train") & benign], data.X[(role == "val") & benign]
    fill = X_train.mean(axis=0)
    rng = np.random.default_rng(0)
    pool = X_train[rng.choice(len(X_train), min(len(X_train), p5["neighbour_pool"]), replace=False)]
    neighbours = NearestNeighbors(n_neighbors=p5["neighbours"]).fit(pool)
    ctx["names"] = data.preprocessor.feature_names
    numeric = np.array(["=" not in n for n in ctx["names"]], dtype=np.float32)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    for path in todo:
        k = path.stem.split("_", 1)[1]
        z = np.load(path)
        f = load_scorer(ctx["phase3"], ctx["reference"], str(z["variant"]))
        val_scores = f.predict(X_val)
        threshold = np.percentile(val_scores, p4["threshold_percentile"])
        idx = neighbours.kneighbors(z["X"], return_distance=False)
        fills = {"nearest_benign": [pool[idx[:, i]] for i in range(idx.shape[1])], "benign_mean": [fill]}
        rng = np.random.default_rng(0)
        jobs = {
            "deletion": lambda: fidelity(f, z["X"], z, fills, threshold, np.median(val_scores), p5, rng),
            "insertion": lambda: insertion(f, z["X"], z, fills["nearest_benign"], threshold, p5, rng),
            "stability": lambda: stability(k, z, f, X_train, numeric, ctx, p4, p5, rng),
            "agreement": lambda: agreement(z, p5),
            "sanity": lambda: sanity(z, fill, ctx["names"], p5),
        }
        for part in missing(path):
            frame = jobs[part]()
            frame.assign(unseen_class=k, n_alerts=len(z["X"])).to_csv(out / "parts" / f"{k}_{part}.csv", index=False)
        print(f"{k}: done", flush=True)


def report(cfg, p4, p5, out: Path) -> None:
    def load(part):
        return pd.concat([pd.read_csv(p) for p in sorted((out / "parts").glob(f"*_{part}.csv"))], ignore_index=True)

    fid, ins, stab, agree, sane = (load(p) for p in PARTS)
    for name, frame in zip(PARTS, (fid, ins, stab, agree, sane)):
        frame.to_csv(out / f"{name}.csv", index=False)

    name = cfg.dataset.upper().replace("_", "-")
    curves = fid.groupby(["reference", "method", "k"])[["score_drop", "flip_rate"]].mean().reset_index()
    describe = {"nearest_benign": f"the values of the {p5['neighbours']} nearest benign training flows",
                "benign_mean": "the benign training mean"}
    for reference in p5["references"]:
        at = curves[(curves["reference"] == reference) & curves["k"].isin(p5["report_k"])]
        table = at.pivot(index="method", columns="k", values="score_drop").add_prefix("Drop@")
        table = table.join(at.pivot(index="method", columns="k", values="flip_rate").add_prefix("Flip@"))
        table = table.loc[METHODS + ["random"]].rename(index=LABELS).round(3).reset_index().rename(columns={"method": "Method"})
        write_latex_table(table, out / f"fidelity_{reference}.tex",
                          f"Deletion fidelity, macro average over unseen classes, {name}. Drop: share of the anomaly "
                          f"score removed by replacing the top-k features with {describe[reference]}; Flip: share of "
                          "alerts falling below the threshold.", f"tab:{cfg.dataset}_fidelity_{reference}")
    curve = curves[curves["reference"] == p5["references"][0]]
    ins_curve = ins.groupby(["method", "k"])[["score_rise", "alert_rate"]].mean().reset_index()
    at = ins_curve[ins_curve["k"].isin(p5["report_k"])]
    table = at.pivot(index="method", columns="k", values="score_rise").add_prefix("Rise@")
    table = table.join(at.pivot(index="method", columns="k", values="alert_rate").add_prefix("Alert@"))
    table = table.loc[METHODS + ["random"]].rename(index=LABELS).round(3).reset_index().rename(columns={"method": "Method"})
    write_latex_table(table, out / "fidelity_insertion.tex",
                      f"Insertion fidelity, macro average over unseen classes, {name}. Rise: share of the alert's "
                      f"score recovered by putting its top-k values into its {p5['neighbours']} nearest benign "
                      "training flows; Alert: share of these flows above the threshold.", f"tab:{cfg.dataset}_insertion")

    timing = pd.read_csv(RESULTS_DIR / "phase4" / cfg.dataset / "timing.csv").groupby("method")["seconds_per_flow"].mean()
    stab_wide = stab.groupby(["method", "kind"])["jaccard"].mean().unstack()
    vs_shap = agree.groupby("pair")["kendall_tau"].mean()
    k5 = curve[curve["k"] == p5["top_k"]].set_index("method")
    i5 = ins_curve[ins_curve["k"] == p5["top_k"]].set_index("method")
    summary = pd.DataFrame({
        "Method": [LABELS[m] for m in METHODS],
        f"Drop@{p5['top_k']}": [k5.loc[m, "score_drop"] for m in METHODS],
        f"Flip@{p5['top_k']}": [k5.loc[m, "flip_rate"] for m in METHODS],
        f"Rise@{p5['top_k']}": [i5.loc[m, "score_rise"] for m in METHODS],
        "Seeds J": [stab_wide.loc[m, "detector_seeds"] for m in METHODS],
        "Reruns J": [stab_wide.loc[m, "explainer_runs"] for m in METHODS],
        "Noise J": [stab_wide.loc[m, "input_noise"] for m in METHODS],
        "Seconds": [timing[m] for m in METHODS],
    })
    summary.round(3).to_csv(out / "quality_summary.csv", index=False)
    write_latex_table(summary.round(3), out / "quality_summary.tex",
                      f"Explanation quality, macro average over unseen classes, {name}. Random deletion: "
                      f"Drop@{p5['top_k']} = {k5.loc['random', 'score_drop']:.3f}, "
                      f"Flip@{p5['top_k']} = {k5.loc['random', 'flip_rate']:.3f}, Rise@{p5['top_k']} = "
                      f"{i5.loc['random', 'score_rise']:.3f}. J: top-{p5['top_k']} Jaccard.",
                      f"tab:{cfg.dataset}_quality")
    agree_table = agree.groupby("pair")[["kendall_tau", "top_jaccard"]].mean().round(3).reset_index()
    write_latex_table(agree_table.rename(columns={"pair": "Pair", "kendall_tau": "Kendall tau", "top_jaccard": "Top-5 J"}),
                      out / "agreement.tex", f"Agreement between explanation methods, {name}.", f"tab:{cfg.dataset}_agreement")
    sane["cell"] = sane["feature"] + np.where(sane["value_vs_benign"] > 0, " (+)", " (-)")
    sanity_table = sane.pivot(index="unseen_class", columns="rank", values="cell").reset_index()
    sanity_table.columns = ["Unseen class"] + [f"#{c}" for c in sanity_table.columns[1:]]
    write_latex_table(sanity_table, out / "sanity.tex",
                      f"Top SHAP features per unseen class, {name}. (+)/(-): alerts have higher/lower values than benign traffic.",
                      f"tab:{cfg.dataset}_sanity")

    use_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, 2.4))
    panels = ((curve, "score_drop", "Deletion: score removed"), (ins_curve, "score_rise", "Insertion: score recovered"))
    for ax, (frame, column, label) in zip(axes, panels):
        for i, method in enumerate(METHODS + ["random"]):
            c = frame[frame["method"] == method]
            ax.plot(c["k"], c[column], color=SERIES[i] if method != "random" else "#888888",
                    linestyle="--" if method == "random" else "-", label=LABELS[method])
        ax.set_xlabel("Top-k features exchanged with nearest benign flows")
        ax.set_ylabel(label)
    axes[0].legend(frameon=False)
    save_figure(fig, FIGURES_DIR / "phase5" / f"{cfg.dataset}_deletion")
    print(summary.round(3).to_string(index=False))
    print(agree_table.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    cfg = load_config(args.dataset)
    p4 = json.loads((CONFIG_DIR / "phase4.json").read_text())
    p5 = json.loads((CONFIG_DIR / "phase5.json").read_text())
    out = RESULTS_DIR / "phase5" / cfg.dataset
    out.mkdir(parents=True, exist_ok=True)
    (out / "phase5_config.json").write_text(json.dumps(p5, indent=2))
    evaluate(cfg, p4, p5, out)
    report(cfg, p4, p5, out)


if __name__ == "__main__":
    main()
