"""Phase 4: explain alerts on each unseen class with SHAP, LIME and per-feature reconstruction error.

Usage:  python scripts/run_phase4.py --dataset unsw_nb15
        python scripts/run_phase4.py --dataset unsw_nb15 --limit 20 --seeds 0    # quick check
Needs the Phase 3 outputs (selected_models.csv and models/). Finished folds are skipped on rerun.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CONFIG_DIR, FIGURES_DIR, RESULTS_DIR, load_config  # noqa: E402
from src.data.splits import fold_masks, iter_seeds  # noqa: E402
from src.detector.models import VariantAutoencoder  # noqa: E402
from src.explain.methods import AnomalyScore, background, lime_values, shap_values  # noqa: E402
from src.utils.latex import write_latex_table  # noqa: E402

METHODS = ["shap", "lime", "recon"]


def explain(cfg, p4: dict, out: Path, seeds: list[int], classes: list[str] | None, limit: int | None) -> None:
    phase3 = RESULTS_DIR / "phase3" / cfg.dataset
    selected = pd.read_csv(phase3 / "selected_models.csv").set_index(["seed", "unseen_class"])["variant"]
    reference = cfg.seeds[0]
    seeds = sorted(set(seeds) | {reference})
    for data in iter_seeds(cfg, seeds):
        seed = data.seed
        role = data.split[f"seed_{seed}"].to_numpy()
        benign = data.labels == cfg.benign_label
        X_train = data.X[(role == "train") & benign]
        X_val = data.X[(role == "val") & benign]
        bg, scorers = None, {}
        for k in classes or data.classes:
            path = out / f"seed{seed}_{k}.npz"
            if path.exists():
                continue
            variant = selected.loc[(seed, k)]
            candidate, scoring = variant.removesuffix("+if").rsplit("-", 1)
            if (candidate, scoring) not in scorers:
                model = VariantAutoencoder.load(phase3 / "models" / f"seed{seed}_{candidate}.pt", seed)
                f = AnomalyScore(model, scoring)
                scorers[candidate, scoring] = f, np.percentile(f.predict(X_val), p4["threshold_percentile"])
            f, threshold = scorers[candidate, scoring]

            if seed == reference:
                test = np.flatnonzero(fold_masks(data.split, cfg, k, seed)["test"] & (data.labels == k))
                alerts = test[f.predict(data.X[test]) > threshold]
                n = min(len(alerts), limit or p4["alerts_per_class"])
                rows = np.random.default_rng(0).choice(alerts, n, replace=False)
            else:
                # The same flows as the reference seed, so explanations can be compared across seeds.
                first = out / f"seed{reference}_{k}.npz"
                rows = np.load(first)["rows"][: limit or p4["alerts_other_seeds"]]
            if len(rows) == 0:
                print(f"seed {seed} {k}: no alerts, skipped", flush=True)
                continue
            X = data.X[rows]
            bg = background(X_train, p4, seed) if bg is None else bg
            names = data.preprocessor.feature_names
            values, seconds = {}, {}
            for method, run in (
                ("shap", lambda: shap_values(f, bg, X, p4["shap_samples"], seed)),
                ("lime", lambda: lime_values(f, X_train, X, names, p4, seed)),
                ("recon", lambda: f.feature_errors(X)),
            ):
                start = time.perf_counter()
                values[method] = run()
                seconds[f"{method}_seconds"] = (time.perf_counter() - start) / len(X)
            score = f.predict(X)
            np.savez_compressed(path, rows=rows, X=X, score=score, flagged=score > threshold, background=bg,
                                feature_names=np.array(names), variant=variant, **values, **seconds)
            print(f"seed {seed} {k}: {len(X)} flows, {variant}, seconds per flow "
                  + ", ".join(f"{m} {seconds[m + '_seconds']:.4f}" for m in METHODS), flush=True)


def report(cfg, p4: dict, out: Path, figures: Path) -> None:
    import shap

    timing, top = [], []
    for path in sorted(out.glob("seed*.npz")):
        seed, k = path.stem.split("_", 1)
        seed = int(seed.removeprefix("seed"))
        z = np.load(path)
        timing += [{"seed": seed, "unseen_class": k, "method": m, "n": len(z["rows"]),
                    "seconds_per_flow": float(z[f"{m}_seconds"])} for m in METHODS]
        if seed != cfg.seeds[0]:
            continue
        names, X = z["feature_names"], z["X"]
        for method in METHODS:
            importance = np.abs(z[method]).mean(axis=0)
            for rank, j in enumerate(np.argsort(-importance)[: p4["top_k"]], 1):
                top.append({"unseen_class": k, "method": method, "rank": rank, "feature": names[j],
                            "importance": importance[j], "mean_attribution": z[method][:, j].mean(),
                            "value_vs_benign": X[:, j].mean() - z["background"][:, j].mean()})
        shap.summary_plot(z["shap"], X, feature_names=list(names), max_display=p4["top_k"], show=False)
        plt.title(f"{cfg.dataset}: {k}")
        figures.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            plt.savefig(figures / f"{cfg.dataset}_{k}_shap.{ext}", dpi=300, bbox_inches="tight")
        plt.close("all")

    timing = pd.DataFrame(timing)
    timing.to_csv(out / "timing.csv", index=False)
    top = pd.DataFrame(top)
    top.to_csv(out / "top_features.csv", index=False)
    cost = timing.groupby("method")["seconds_per_flow"].agg(["mean", "std"]).reset_index()
    write_latex_table(cost.round(4), out / "timing.tex", "Seconds per explanation.", f"tab:{cfg.dataset}_timing")
    print(cost.round(4).to_string(index=False))
    shap_top = top[(top["method"] == "shap") & (top["rank"] <= 5)]
    print(shap_top.groupby("unseen_class")["feature"].agg(", ".join).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--classes", nargs="*")
    ap.add_argument("--limit", type=int, help="flows per class; results go to a separate quick/ folder")
    args = ap.parse_args()

    cfg = load_config(args.dataset)
    p4 = json.loads((CONFIG_DIR / "phase4.json").read_text())
    out = RESULTS_DIR / "phase4" / cfg.dataset
    figures = FIGURES_DIR / "phase4"
    if args.limit:
        out, figures = out / "quick", figures / "quick"
    out.mkdir(parents=True, exist_ok=True)
    (out / "phase4_config.json").write_text(json.dumps(p4, indent=2))
    explain(cfg, p4, out, args.seeds or cfg.seeds, args.classes, args.limit)
    report(cfg, p4, out, figures)


if __name__ == "__main__":
    main()
