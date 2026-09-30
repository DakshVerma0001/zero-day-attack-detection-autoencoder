"""CICIDS2017, corrected version of Engelen et al. (2021), parquet export without flow metadata.

The corrected release re-extracts flows with a fixed CICFlowMeter and relabels them. It has no
official train/test partition, so one fixed stratified split is drawn (``cfg.split_seed``) and
shared by every experiment seed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DatasetConfig
from .cleaning import CleaningLog, drop_duplicates, drop_nan_inf, resolve_label_conflicts

DAY_FILES = {
    "Benign-Monday.parquet": "Mon",
    "Bruteforce-Tuesday.parquet": "Tue",
    "DoS-Wednesday.parquet": "Wed",
    "Infiltration-Webattacks-Thursday.parquet": "Thu",
    "Portscan-DDos-Botnet-Friday.parquet": "Fri",
}

# Failed attack attempts (Engelen et al.): no attack payload reached the victim, yet they are not
# normal behaviour either. Training a benign-only model on them would teach it that attack
# attempts are normal, so they are removed rather than relabelled.
ATTEMPTED = "Attempted-relabel-as-Benign"

FAMILY = {
    "Benign": "Benign",
    "DoS Hulk": "DoS", "DoS GoldenEye": "DoS", "DoS Slowloris": "DoS", "DoS Slowhttptest": "DoS",
    "DDoS": "DDoS",
    "Portscan": "PortScan",
    "FTP-Patator": "BruteForce", "SSH-Patator": "BruteForce",
    "Web Attack - Brute Force": "WebAttack", "Web Attack - XSS": "WebAttack",
    "Web Attack - SQL Injection": "WebAttack",
    "Botnet": "Botnet",
    # The scan launched from the compromised host is a stage of the infiltration campaign.
    "Infiltration": "Infiltration", "Infiltration - Portscan": "Infiltration",
    "Heartbleed": "Heartbleed",
}


def load_raw(cfg: DatasetConfig) -> pd.DataFrame:
    frames = []
    for fname, day in DAY_FILES.items():
        path = Path(cfg.raw_path) / fname
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; expected files: {list(DAY_FILES)}")
        frames.append(pd.read_parquet(path).assign(day=day))
    df = pd.concat(frames, ignore_index=True)
    df["Label"] = df["Label"].astype(str).str.strip()
    return df


def stratified_test_split(labels: pd.Series, frac: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    source = np.full(len(labels), "train", dtype=object)
    for _, idx in labels.groupby(labels.to_numpy()).indices.items():
        idx = rng.permutation(idx)
        source[idx[: max(1, round(len(idx) * frac))]] = "test"
    return source


def clean(cfg: DatasetConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    df = load_raw(cfg)
    log = CleaningLog()
    info = {"raw_class_counts": {"all": df["Label"].value_counts().to_dict()}}
    log.add("all", "load", len(df), len(df))

    n = len(df)
    df = df[df["Label"] != ATTEMPTED]
    log.add("all", "drop_attempted_attacks", n, len(df))
    unknown = set(df["Label"]) - set(FAMILY)
    if unknown:
        raise ValueError(f"unmapped labels: {unknown}")
    df = df.rename(columns={"Label": "label_fine"})
    df[cfg.label_col] = df["label_fine"].map(FAMILY)
    df = df.drop(columns=cfg.drop_cols)

    meta_cols = ["label_fine", cfg.label_col, "day"]
    numeric = [c for c in df.columns if c not in cfg.categorical_cols + meta_cols]
    df = drop_nan_inf(df, numeric, "all", log)
    features = numeric + cfg.categorical_cols
    df = resolve_label_conflicts(df, features, cfg.label_col, cfg.benign_label, "all", log)
    df = drop_duplicates(df, features, "all", log).reset_index(drop=True)
    for c in cfg.categorical_cols:
        df[c] = df[c].astype(str)

    # Split only after de-duplication so that no flow can occur on both sides.
    source = stratified_test_split(df[cfg.label_col], cfg.test_frac, cfg.split_seed)
    train, test = df[source == "train"].reset_index(drop=True), df[source == "test"].reset_index(drop=True)
    log.add("train", "stratified_split", len(df), len(train))
    log.add("test", "stratified_split", len(df), len(test))
    info.update(numeric_cols=numeric, categorical_cols=cfg.categorical_cols,
                label_fine_counts=df["label_fine"].value_counts().to_dict())
    return train, test, log.to_frame(), info
