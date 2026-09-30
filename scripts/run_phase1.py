"""Phase 1: clean, split (leave-one-attack-class-out), sanity-check, tabulate and plot.

Usage:  python scripts/run_phase1.py --dataset unsw_nb15
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CLEAN_DIR, FIGURES_DIR, RESULTS_DIR, SPLIT_DIR, DatasetConfig, load_config  # noqa: E402
from src.data import cicids, unsw  # noqa: E402
from src.data.sanity import run_checks  # noqa: E402
from src.data.splits import attack_classes, build_split_table, fold_masks, iter_folds  # noqa: E402
from src.utils.latex import write_latex_table  # noqa: E402
from src.utils.plotting import DOUBLE_COL, SERIES, SINGLE_COL, TEXT_MUTED, save_figure, use_paper_style  # noqa: E402

LOADERS = {"unsw_nb15": unsw, "cicids2017": cicids}


def clean_and_split(cfg: DatasetConfig, out: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    train, test, log, info = LOADERS[cfg.dataset].clean(cfg)
    clean = pd.concat([train.assign(source="train"), test.assign(source="test")], ignore_index=True)
    clean.insert(0, "row_id", np.arange(len(clean)))
    split = build_split_table(clean, cfg)

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(CLEAN_DIR / f"{cfg.dataset}.parquet", index=False)
    split.to_parquet(SPLIT_DIR / f"{cfg.dataset}_splits.parquet", index=False)
    (CLEAN_DIR / f"{cfg.dataset}_meta.json").write_text(json.dumps(info, indent=2))
    log.to_csv(out / "cleaning_log.csv", index=False)
    print(log.to_string(index=False))
    return clean, split, info


def class_distribution(clean: pd.DataFrame, info: dict, cfg: DatasetConfig, out: Path) -> pd.DataFrame:
    lab, raw = cfg.label_col, info["raw_class_counts"]
    cols = {}
    if "all" in raw:
        # Single raw pool (no official partition): raw labels are fine-grained, so aggregate.
        fam = clean.drop_duplicates("label_fine").set_index("label_fine")[lab]
        cols["raw"] = pd.Series(raw["all"]).groupby(lambda l: fam.get(l, "(removed) " + l)).sum()
    else:
        cols["raw_train"], cols["raw_test"] = pd.Series(raw["train"]), pd.Series(raw["test"])
    cols["clean_train"] = clean.loc[clean["source"] == "train", lab].value_counts()
    cols["clean_test"] = clean.loc[clean["source"] == "test", lab].value_counts()
    dist = pd.DataFrame(cols).fillna(0).astype(int).sort_values("clean_train", ascending=False)
    dist.index.name = "class"
    dist.to_csv(out / "class_distribution.csv")
    write_latex_table(dist.reset_index().rename(columns={
        "class": "Class", "raw": "Raw", "raw_train": "Train (raw)", "clean_train": "Train (clean)",
        "raw_test": "Test (raw)", "clean_test": "Test (clean)"}),
        out / "class_distribution.tex",
        f"{cfg.dataset.upper().replace('_', '-')} class distribution before and after cleaning.",
        f"tab:{cfg.dataset}_classes")
    return dist


def fold_table(clean: pd.DataFrame, split: pd.DataFrame, cfg: DatasetConfig, out: Path) -> pd.DataFrame:
    rows = []
    label = split[cfg.label_col].to_numpy()
    for k in attack_classes(clean, cfg):
        m = fold_masks(split, cfg, k, cfg.seeds[0])
        rows.append({
            "unseen_class": k,
            "ae_train_benign": int(m["ae_train"].sum()), "ae_val_benign": int(m["ae_val"].sum()),
            "sup_train_known_attacks": int((m["sup_train"] & (label != cfg.benign_label)).sum()),
            "test_benign": int((m["test"] & (label == cfg.benign_label)).sum()),
            "test_unseen": int((m["test"] & (label == k)).sum()),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out / "loao_folds.csv", index=False)
    write_latex_table(df.rename(columns={
        "unseen_class": "Unseen class", "ae_train_benign": "AE train", "ae_val_benign": "AE val",
        "sup_train_known_attacks": "Known attacks (train)", "test_benign": "Test benign",
        "test_unseen": "Test unseen"}),
        out / "loao_folds.tex",
        "Leave-one-attack-class-out folds (seed 0; sizes are identical across seeds).",
        f"tab:{cfg.dataset}_folds")
    return df


def shortcut_audit(clean: pd.DataFrame, cfg: DatasetConfig, info: dict, out: Path) -> pd.DataFrame:
    """Univariate attack-vs-benign ROC-AUC on the TRAINING file only (no test labels used)."""
    tr = clean[clean["source"] == "train"]
    y = (tr[cfg.label_col] != cfg.benign_label).astype(int)
    auc = {c: roc_auc_score(y, tr[c]) for c in info["numeric_cols"]}
    df = (pd.DataFrame({"feature": list(auc), "auc": list(auc.values())})
          .assign(separability=lambda d: np.maximum(d.auc, 1 - d.auc),
                  flagged_shortcut=lambda d: d.feature.isin(cfg.shortcut_cols))
          .sort_values("separability", ascending=False))
    df.to_csv(out / "shortcut_audit.csv", index=False)
    return df


def plot_class_distribution(dist: pd.DataFrame, cfg: DatasetConfig) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, 2.3), sharey=True)
    order = dist.index[::-1]
    for ax, col, title in zip(axes, ("clean_train", "clean_test"), ("Training partition", "Test partition")):
        colors = [TEXT_MUTED if c == cfg.benign_label else SERIES[0] for c in order]
        ax.barh(order, dist.loc[order, col].clip(lower=1), color=colors, height=0.65)
        ax.set_xscale("log")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Flows after cleaning (log scale)")
        ax.grid(axis="y", visible=False)
    save_figure(fig, FIGURES_DIR / "phase1" / f"{cfg.dataset}_class_distribution")


def plot_shortcut_audit(audit: pd.DataFrame, cfg: DatasetConfig, top: int = 15) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    # Always show every dropped feature, even when it ranks outside the top-N.
    d = audit[(np.arange(len(audit)) < top) | audit.flagged_shortcut.to_numpy()].iloc[::-1]
    fig, ax = plt.subplots(figsize=(SINGLE_COL, 0.17 * len(d) + 0.6))
    ax.barh(d.feature, d.separability, height=0.65,
            color=[SERIES[1] if f else SERIES[0] for f in d.flagged_shortcut])
    ax.axvline(0.5, color=TEXT_MUTED, lw=0.8, ls="--")
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Single-feature ROC-AUC, attack vs. benign (train)")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=SERIES[1], label="Testbed artefact (dropped)"),
                       Patch(color=SERIES[0], label="Kept")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, borderaxespad=0.2)
    save_figure(fig, FIGURES_DIR / "phase1" / f"{cfg.dataset}_shortcut_audit")


def feature_summary(cfg: DatasetConfig, clean: pd.DataFrame, out: Path) -> dict:
    rows, names = [], {}
    # The preprocessor depends only on the seed, so one class per seed is enough.
    for fold in iter_folds(cfg, classes=attack_classes(clean, cfg)[:1], roles=("ae_train",)):
        pre = fold.preprocessor
        rows.append({"seed": fold.seed, "n_model_features": len(pre.feature_names),
                     "n_numeric_kept": len(pre.keep_), "pruned_correlated": ";".join(pre.pruned_features)})
        names[fold.seed] = pre.feature_names
    pd.DataFrame(rows).to_csv(out / "feature_summary.csv", index=False)
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="unsw_nb15", choices=list(LOADERS))
    args = ap.parse_args()
    cfg = load_config(args.dataset)
    out = RESULTS_DIR / "phase1" / cfg.dataset
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config.json")
    use_paper_style()
    t0 = time.time()

    clean, split, info = clean_and_split(cfg, out)
    dist = class_distribution(clean, info, cfg, out)
    print("\n", dist.to_string())
    dist = dist[dist["clean_train"] > 0]
    folds = fold_table(clean, split, cfg, out)
    print("\n", folds.to_string(index=False))
    audit = shortcut_audit(clean, cfg, info, out)
    print("\nTop single-feature separability (train):\n", audit.head(8).to_string(index=False))
    names = feature_summary(cfg, clean, out)
    print(f"\nmodel features per seed: { {s: len(v) for s, v in names.items()} }")
    checks = run_checks(cfg)
    checks.to_csv(out / "leakage_checks.csv", index=False)
    print(f"\nsanity checks: {len(checks)} passed "
          f"({checks.seed.nunique()} seeds x {checks.unseen_class.nunique()} unseen classes)")
    plot_class_distribution(dist, cfg)
    plot_shortcut_audit(audit, cfg)
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
