"""UNSW-NB15 loader for the official train/test partition CSVs."""
from __future__ import annotations

import pandas as pd

from ..config import DatasetConfig
from .cleaning import (CleaningLog, drop_cross_overlap, drop_duplicates, drop_nan_inf,
                       resolve_label_conflicts)

# Row counts published by Moustafa & Slay (2016). Widely mirrored copies have the two file
# names swapped, so the partitions are identified by size rather than by file name.
OFFICIAL_TRAIN_ROWS = 175_341
OFFICIAL_TEST_ROWS = 82_332


def load_raw(cfg: DatasetConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    frames = {f: pd.read_csv(cfg.raw_path / f, low_memory=False) for f in cfg.train_file_candidates}
    by_size = {len(d): (f, d) for f, d in frames.items()}
    missing = {OFFICIAL_TRAIN_ROWS, OFFICIAL_TEST_ROWS} - set(by_size)
    if missing:
        raise ValueError(f"unexpected partition sizes {sorted(by_size)}; expected "
                         f"{OFFICIAL_TRAIN_ROWS} (train) and {OFFICIAL_TEST_ROWS} (test)")
    train_file, train = by_size[OFFICIAL_TRAIN_ROWS]
    test_file, test = by_size[OFFICIAL_TEST_ROWS]
    return train, test, {"train_file": train_file, "test_file": test_file}


def clean(cfg: DatasetConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    train, test, info = load_raw(cfg)
    info["raw_class_counts"] = {p: d[cfg.label_col].astype(str).str.strip().value_counts().to_dict()
                                for p, d in (("train", train), ("test", test))}
    log = CleaningLog()
    parts = {}
    for part, df in (("train", train), ("test", test)):
        log.add(part, "load", len(df), len(df))
        df = df.drop(columns=cfg.drop_cols + ([cfg.binary_label_col] if cfg.binary_label_col else []))
        df[cfg.label_col] = df[cfg.label_col].astype(str).str.strip()
        for c in cfg.categorical_cols:
            df[c] = df[c].astype(str).str.strip().str.lower()
        numeric = [c for c in df.columns if c not in cfg.categorical_cols + [cfg.label_col]]
        df = drop_nan_inf(df, numeric, part, log)
        features = numeric + cfg.categorical_cols
        df = resolve_label_conflicts(df, features, cfg.label_col, cfg.benign_label, part, log)
        df = drop_duplicates(df, features, part, log)
        parts[part] = df.reset_index(drop=True)

    test = drop_cross_overlap(parts["test"], parts["train"], features, log).reset_index(drop=True)
    info.update(numeric_cols=numeric, categorical_cols=cfg.categorical_cols)
    return parts["train"], test, log.to_frame(), info
