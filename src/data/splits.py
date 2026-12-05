"""Leave-one-attack-class-out (LOAO) zero-day protocol.

For seed :math:`s` the cleaned training file is split once into train/val (stratified per class).
For every attack class :math:`k`:

* ``ae_train`` / ``ae_val``: benign train / benign val (autoencoder fitting and thresholding).
* ``sup_train`` / ``sup_val``: benign + every attack class except :math:`k` (supervised baselines).
* ``test``: held-out benign test flows + test flows of class :math:`k` only.

Class :math:`k` therefore never influences training, early stopping, thresholds, feature
scaling or feature pruning.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import CLEAN_DIR, SPLIT_DIR, DatasetConfig
from .preprocess import Preprocessor

ROLES = ("ae_train", "ae_val", "sup_train", "sup_val", "test")


def assign_train_val(labels: pd.Series, seed: int, val_frac: float) -> np.ndarray:
    """Stratified per class, with at least one validation row for every class."""
    rng = np.random.default_rng(seed)
    out = np.full(len(labels), "train", dtype=object)
    for _, idx in labels.groupby(labels.to_numpy()).indices.items():
        idx = rng.permutation(idx)
        out[idx[: max(1, round(len(idx) * val_frac))]] = "val"
    return out


def build_split_table(clean: pd.DataFrame, cfg: DatasetConfig) -> pd.DataFrame:
    table = clean[["row_id", "source", cfg.label_col]].copy()
    in_train = (table["source"] == "train").to_numpy()
    for s in cfg.seeds:
        col = np.full(len(table), "test", dtype=object)
        col[in_train] = assign_train_val(table.loc[in_train, cfg.label_col].reset_index(drop=True), s, cfg.val_frac)
        table[f"seed_{s}"] = col
    return table


def attack_classes(clean: pd.DataFrame, cfg: DatasetConfig) -> list[str]:
    """Classes evaluable as zero-day: present in the test file after cleaning."""
    test = clean.loc[clean["source"] == "test", cfg.label_col]
    return sorted(set(test) - {cfg.benign_label})


def fold_masks(split: pd.DataFrame, cfg: DatasetConfig, k: str, seed: int) -> dict[str, np.ndarray]:
    role = split[f"seed_{seed}"].to_numpy()
    label = split[cfg.label_col].to_numpy()
    benign, known = label == cfg.benign_label, (label != cfg.benign_label) & (label != k)
    unseen = (label == k) if cfg.unseen_from_all_sources else (label == k) & (role == "test")
    return {
        "ae_train": (role == "train") & benign,
        "ae_val": (role == "val") & benign,
        "sup_train": (role == "train") & (benign | known),
        "sup_val": (role == "val") & (benign | known),
        "test": ((role == "test") & benign) | unseen,
    }


@dataclass
class Fold:
    dataset: str
    unseen_class: str
    seed: int
    X: dict[str, np.ndarray]
    y: dict[str, np.ndarray]        # 1 = attack
    labels: dict[str, np.ndarray]   # class names
    feature_names: list[str]
    preprocessor: Preprocessor


def load_clean(cfg: DatasetConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    clean = pd.read_parquet(CLEAN_DIR / f"{cfg.dataset}.parquet")
    split = pd.read_parquet(SPLIT_DIR / f"{cfg.dataset}_splits.parquet")
    meta = json.loads((CLEAN_DIR / f"{cfg.dataset}_meta.json").read_text())
    return clean, split, meta


def model_features(meta: dict, cfg: DatasetConfig) -> tuple[list[str], list[str]]:
    drop = set(cfg.shortcut_cols) if cfg.drop_shortcuts else set()
    return ([c for c in meta["numeric_cols"] if c not in drop],
            [c for c in meta["categorical_cols"] if c not in drop])


@dataclass
class SeedData:
    seed: int
    X: np.ndarray
    labels: np.ndarray
    split: pd.DataFrame
    classes: list[str]
    preprocessor: Preprocessor


def iter_seeds(cfg: DatasetConfig, seeds: list[int] | None = None):
    """Yield every flow transformed with the preprocessor of one seed.

    The preprocessor depends only on the seed (benign train is identical across classes), so it is
    fitted once per seed and every row is transformed once per seed rather than once per fold.
    """
    clean, split, meta = load_clean(cfg)
    numeric, categorical = model_features(meta, cfg)
    benign = split[cfg.label_col].to_numpy() == cfg.benign_label
    new = lambda: Preprocessor(numeric, categorical, cfg.corr_threshold, cfg.max_categories,  # noqa: E731
                               cfg.min_category_freq, cfg.clip_value)
    # Pruning is fitted once on benign flows of the training file (never test) so every seed shares
    # one feature set; otherwise near-threshold correlations change the features between seeds
    # and cross-seed explanation stability (Phase 5) would compare different feature spaces.
    keep = new().select_features(clean[benign & (clean["source"].to_numpy() == "train")])
    classes = attack_classes(clean, cfg)
    labels = clean[cfg.label_col].to_numpy()
    for seed in seeds or cfg.seeds:
        role = split[f"seed_{seed}"].to_numpy()
        pre = new().fit(clean[(role == "train") & benign], keep=keep)
        yield SeedData(seed, pre.transform(clean), labels, split, classes, pre)


def iter_folds(cfg: DatasetConfig, seeds: list[int] | None = None, classes: list[str] | None = None,
               roles: tuple[str, ...] = ROLES):
    """Yield one :class:`Fold` per (seed, unseen class)."""
    for data in iter_seeds(cfg, seeds):
        for k in classes or data.classes:
            masks = fold_masks(data.split, cfg, k, data.seed)
            yield Fold(
                dataset=cfg.dataset, unseen_class=k, seed=data.seed,
                X={r: data.X[masks[r]] for r in roles},
                y={r: (data.labels[masks[r]] != cfg.benign_label).astype(np.int8) for r in roles},
                labels={r: data.labels[masks[r]] for r in roles},
                feature_names=data.preprocessor.feature_names, preprocessor=data.preprocessor,
            )
