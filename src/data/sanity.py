"""Leakage and protocol checks for every (seed, unseen class) fold. Any failure raises."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import DatasetConfig
from .cleaning import row_hash
from .splits import attack_classes, fold_masks, iter_folds, load_clean


def run_checks(cfg: DatasetConfig) -> pd.DataFrame:
    clean, split, meta = load_clean(cfg)
    raw_features = meta["numeric_cols"] + meta["categorical_cols"]
    h = row_hash(clean, raw_features)
    label = split[cfg.label_col].to_numpy()
    records = []

    def record(seed, k, check, value, passed):
        records.append({"seed": seed, "unseen_class": k, "check": check, "value": value, "passed": bool(passed)})

    reference_features = None
    for fold in iter_folds(cfg, roles=("ae_train", "test")):
        seed, k = fold.seed, fold.unseen_class
        reference_features = reference_features or fold.feature_names
        same = fold.feature_names == reference_features
        record(seed, k, "feature set identical across seeds", len(fold.feature_names), same)
        m = fold_masks(split, cfg, k, seed)
        fit_rows = m["ae_train"] | m["ae_val"] | m["sup_train"] | m["sup_val"]
        overlap = int(np.isin(h[m["test"]], h[fit_rows]).sum())
        record(seed, k, "test rows duplicated in train/val", overlap, overlap == 0)
        n_k = int((label[fit_rows] == k).sum())
        record(seed, k, "unseen-class rows in train/val", n_k, n_k == 0)
        n_att = int((label[m["ae_train"] | m["ae_val"]] != cfg.benign_label).sum())
        record(seed, k, "attack rows in AE train/val", n_att, n_att == 0)
        tv = int((m["sup_train"] & m["sup_val"]).sum() + (m["ae_train"] & m["ae_val"]).sum())
        record(seed, k, "rows in both train and val", tv, tv == 0)
        record(seed, k, "scaler fitted on benign-train rows only",
               fold.preprocessor.n_fit_rows_, fold.preprocessor.n_fit_rows_ == int(m["ae_train"].sum()))
        test_classes = set(fold.labels["test"]) - {cfg.benign_label}
        record(seed, k, "test attack classes == {k}", ",".join(sorted(test_classes)), test_classes == {k})
        finite = bool(np.isfinite(fold.X["ae_train"]).all() and np.isfinite(fold.X["test"]).all())
        record(seed, k, "model inputs finite", finite, finite)

    df = pd.DataFrame(records)
    failed = df[~df["passed"]]
    if len(failed):
        raise AssertionError(f"sanity checks failed:\n{failed.to_string()}")
    assert set(df["unseen_class"]) == set(attack_classes(clean, cfg))
    return df
