"""Dataset-agnostic cleaning steps. Each step returns the cleaned frame and logs its effect."""
from __future__ import annotations

import numpy as np
import pandas as pd


class CleaningLog:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, part: str, step: str, before: int, after: int, **extra) -> None:
        self.rows.append({"part": part, "step": step, "rows_before": before, "rows_after": after,
                          "removed": before - after, **extra})

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def row_hash(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return pd.util.hash_pandas_object(df[cols], index=False).to_numpy()


def drop_nan_inf(df: pd.DataFrame, numeric: list[str], part: str, log: CleaningLog) -> pd.DataFrame:
    n = len(df)
    df = df.copy()
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=numeric)
    log.add(part, "drop_nan_inf", n, len(df))
    return df


def resolve_label_conflicts(df: pd.DataFrame, features: list[str], label_col: str, benign: str,
                            part: str, log: CleaningLog) -> pd.DataFrame:
    """Identical flows with contradicting labels.

    Benign-vs-attack contradictions are irreducible label noise and are removed. Contradictions
    between two attack classes keep the flow (it is still malicious) under its majority class,
    because dropping them would remove real attacks from the evaluation.
    """
    n = len(df)
    key = row_hash(df, features)
    is_attack = (df[label_col] != benign).to_numpy()
    mixed = pd.Series(is_attack).groupby(key).transform("nunique").to_numpy() > 1
    df, key, is_attack = df[~mixed], key[~mixed], is_attack[~mixed]
    log.add(part, "drop_benign_attack_conflicts", n, len(df))

    labels = df[label_col].to_numpy()
    majority = pd.Series(labels[is_attack]).groupby(key[is_attack]).agg(lambda s: s.value_counts().index[0])
    new = labels.copy()
    new[is_attack] = majority.reindex(key[is_attack]).to_numpy()
    relabelled = int((new != labels).sum())
    df = df.assign(**{label_col: new})
    log.add(part, "resolve_attack_class_conflicts", len(df), len(df), relabelled=relabelled)
    return df


def drop_duplicates(df: pd.DataFrame, features: list[str], part: str, log: CleaningLog) -> pd.DataFrame:
    n = len(df)
    df = df[~pd.Series(row_hash(df, features)).duplicated().to_numpy()]
    log.add(part, "drop_duplicates", n, len(df))
    return df


def drop_cross_overlap(test: pd.DataFrame, train: pd.DataFrame, features: list[str],
                       log: CleaningLog) -> pd.DataFrame:
    """Remove test flows whose feature vector also occurs in the training file (any label)."""
    n = len(test)
    test = test[~np.isin(row_hash(test, features), row_hash(train, features))]
    log.add("test", "drop_rows_also_in_train", n, len(test))
    return test
