"""Phase 3: autoencoder variants, scoring functions and ensemble, selected on validation data.

Usage:  python scripts/run_phase3.py --dataset unsw_nb15
Interrupted runs resume: finished (seed, candidate) pairs are read from results/phase3/<dataset>/runs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CONFIG_DIR, FIGURES_DIR, RESULTS_DIR, load_config  # noqa: E402
from src.data.splits import iter_seeds  # noqa: E402
from src.detector.select import IFOREST, factor_ablation, final_results, stepwise_ablation  # noqa: E402
from src.detector.sweep import SeedEvaluator, candidates  # noqa: E402
from src.eval.plots import per_class_bars  # noqa: E402
from src.eval.summary import pivot, summarize  # noqa: E402
from src.utils.latex import write_latex_table  # noqa: E402

MODELS = ["proposed", "plain_ae", IFOREST]
PM = r"\textpm{}"


def train(cfg, p3: dict, out: Path, seeds: list[int], specs: list[dict]) -> None:
    runs = out / "runs"
    runs.mkdir(parents=True, exist_ok=True)

    def done(seed, name):
        return (runs / f"seed{seed}_{name}_test.csv").exists()

    def store(seed, name, frames):
        for part, frame in zip(("val", "test"), frames):
            frame.to_csv(runs / f"seed{seed}_{name}_{part}.csv", index=False)

    names = [IFOREST] + [s["candidate"] for s in specs]
    pending = [s for s in seeds if not all(done(s, n) for n in names)]
    if not pending:
        return
    for data in iter_seeds(cfg, pending):
        evaluator = SeedEvaluator(data, cfg, p3)
        if not done(data.seed, IFOREST):
            store(data.seed, IFOREST, evaluator.run_iforest())
        for i, spec in enumerate(specs, 1):
            name = spec["candidate"]
            if done(data.seed, name):
                continue
            val, test = evaluator.run_candidate(spec, out / "models" / f"seed{data.seed}_{name}.pt")
            store(data.seed, name, (val, test))
            print(f"seed {data.seed} [{i}/{len(specs)}] {name}: fit {test['fit_time'].iloc[0]:.0f}s", flush=True)


def _mean_std(table: pd.DataFrame, column: str) -> pd.Series:
    return table[f"{column}_mean"].map("{:.3f}".format) + PM + table[f"{column}_std"].fillna(0).map("{:.3f}".format)


def report(cfg, p3: dict, out: Path) -> None:
    def load(part):
        return pd.concat([pd.read_csv(f) for f in sorted((out / "runs").glob(f"*_{part}.csv"))], ignore_index=True)

    val, test = load("val"), load("test")
    val.to_csv(out / "val_results.csv", index=False)
    test.to_csv(out / "raw_results.csv", index=False)

    final, picks = final_results(val, test, p3["baseline"])
    summary = summarize(final)
    stepwise = stepwise_ablation(test, final, p3["baseline"])
    factors = factor_ablation(val, test)
    final.to_csv(out / "final_results.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    picks.to_csv(out / "selected_models.csv", index=False)
    stepwise.to_csv(out / "ablation_stepwise.csv", index=False)
    factors.to_csv(out / "ablation_factors.csv", index=False)

    name = cfg.dataset.upper().replace("_", "-")
    for metric, caption in (("auroc", "AUROC"), ("dr", "Detection rate"), ("fpr", "False positive rate")):
        table = pivot(summary, metric, "p95", MODELS)
        write_latex_table(table.rename(columns={"unseen_class": "Unseen class"}), out / f"{metric}_p95.tex",
                          f"{caption} at the 95th benign-validation percentile, {name}.",
                          f"tab:{cfg.dataset}_p3_{metric}")
    cells = pd.DataFrame({"Setting": stepwise["setting"], "AUROC": _mean_std(stepwise, "auroc"),
                          "DR": _mean_std(stepwise, "dr"), "FPR": _mean_std(stepwise, "fpr"),
                          "Wins": stepwise["wins"].astype(str) + "/" + stepwise["classes"].astype(str),
                          "p": stepwise["wilcoxon_p"].map("{:.3f}".format)})
    write_latex_table(cells, out / "ablation_stepwise.tex", f"Ablation, macro average over unseen classes, {name}.",
                      f"tab:{cfg.dataset}_ablation")
    write_latex_table(factors.round(3), out / "ablation_factors.tex", f"Marginal effect of each factor, {name}.",
                      f"tab:{cfg.dataset}_factors")
    per_class_bars(summary, MODELS, "p95", FIGURES_DIR / "phase3" / f"{cfg.dataset}_per_class")
    print(stepwise[["setting", "auroc_mean", "dr_mean", "fpr_mean", "delta_auroc", "wins", "wilcoxon_p"]]
          .round(3).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--candidates", nargs="*", help="subset of candidate names, for a quick check")
    args = ap.parse_args()

    cfg = load_config(args.dataset)
    p3 = json.loads((CONFIG_DIR / "phase3.json").read_text())
    out = RESULTS_DIR / "phase3" / cfg.dataset
    out.mkdir(parents=True, exist_ok=True)
    saved = out / "phase3_config.json"
    if saved.exists() and json.loads(saved.read_text()) != p3 and (out / "runs").exists():
        sys.exit(f"configs/phase3.json changed since the cached runs. Delete {out / 'runs'} and rerun.")
    saved.write_text(json.dumps(p3, indent=2))
    cfg.save(out / "config.json")

    specs = [s for s in candidates(p3) if not args.candidates or s["candidate"] in args.candidates]
    train(cfg, p3, out, args.seeds or cfg.seeds, specs)
    report(cfg, p3, out)


if __name__ == "__main__":
    main()
