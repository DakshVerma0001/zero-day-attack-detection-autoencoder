"""Phase 2: supervised and unsupervised baselines under the leave-one-attack-class-out protocol.

Usage:  python scripts/run_phase2.py --dataset unsw_nb15
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines.runner import run_folds  # noqa: E402
from src.config import CONFIG_DIR, FIGURES_DIR, RESULTS_DIR, load_config  # noqa: E402
from src.data.splits import iter_folds  # noqa: E402
from src.eval.plots import per_class_bars  # noqa: E402
from src.eval.summary import pivot, summarize  # noqa: E402
from src.utils.latex import write_latex_table  # noqa: E402

KEYS = ["dataset", "model", "unseen_class", "seed", "threshold"]
TABLES = [("auroc", "p95", "AUROC"), ("dr", "p95", "Detection rate at the 95th benign-validation percentile"),
          ("fpr", "p95", "False positive rate at the 95th benign-validation percentile"),
          ("dr", "native", "Detection rate at the supervised default threshold 0.5")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--classes", nargs="*")
    ap.add_argument("--models", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.dataset)
    p2 = json.loads((CONFIG_DIR / "phase2.json").read_text())
    specs = [s for s in p2["models"] if not args.models or s["name"] in args.models]
    seeds = args.seeds or cfg.seeds
    out = RESULTS_DIR / "phase2" / cfg.dataset
    out.mkdir(parents=True, exist_ok=True)

    cfg.save(out / "config.json")
    (out / "phase2_config.json").write_text(json.dumps(p2, indent=2))

    raw_path = out / "raw_results.csv"
    prior = pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame()

    def merged(new):
        return pd.concat([prior, new], ignore_index=True).drop_duplicates(KEYS, keep="last")

    def checkpoint(new):
        merged(new).to_csv(raw_path, index=False)
        print(f"seed done, {len(new)} new rows", flush=True)

    raw = merged(run_folds(iter_folds(cfg, seeds, args.classes), specs, p2["percentiles"],
                           p2["native_threshold"], checkpoint))
    raw.to_csv(raw_path, index=False)
    summary = summarize(raw)
    summary.to_csv(out / "summary.csv", index=False)

    names = [s["name"] for s in p2["models"] if s["name"] in set(raw["model"])]
    for metric, threshold, caption in TABLES:
        table = pivot(summary, metric, threshold, names)
        if table.shape[1] > 1:
            write_latex_table(table.rename(columns={"unseen_class": "Unseen class"}),
                              out / f"{metric}_{threshold}.tex", f"{caption}, {cfg.dataset.upper().replace('_', '-')}, mean\\textpm{{}}std over seeds.",
                              f"tab:{cfg.dataset}_{metric}_{threshold}")
    per_class_bars(summary, names, "p95", FIGURES_DIR / "phase2" / f"{cfg.dataset}_per_class")


if __name__ == "__main__":
    main()
