from __future__ import annotations

import time
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from ..data.splits import Fold
from ..eval.metrics import benign_thresholds, evaluate
from .detectors import REGISTRY, build


def _timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def _fit_unsupervised(fold: Fold, specs: list[dict], percentiles: list[int]) -> dict:
    benign_test = fold.X["test"][fold.y["test"] == 0]
    fitted = {}
    for spec in specs:
        det, fit_time = _timed(lambda: build(spec, fold.seed).fit(fold.X["ae_train"], fold.X["ae_val"]))
        fitted[spec["name"]] = {
            "det": det, "fit_time": fit_time,
            "thresholds": benign_thresholds(det.score(fold.X["ae_val"]), percentiles),
            "benign_scores": det.score(benign_test),
        }
    return fitted


def run_folds(folds: Iterable[Fold], specs: list[dict], percentiles: list[int], native_threshold: float,
              on_seed_done: Callable[[pd.DataFrame], None] | None = None) -> pd.DataFrame:
    """Benign training data is identical across unseen classes within a seed, so unsupervised models
    are fitted and their benign test scores computed once per seed; supervised models refit per fold."""
    unsup = [s for s in specs if not REGISTRY[s["type"]].supervised]
    sup = [s for s in specs if REGISTRY[s["type"]].supervised]
    rows, fitted, seed = [], {}, None

    def log(model, fold, fit_time, y, score, thresholds):
        for r in evaluate(y, score, thresholds):
            rows.append({"dataset": fold.dataset, "model": model, "unseen_class": fold.unseen_class,
                         "seed": fold.seed, "fit_time": fit_time,
                         "n_benign_test": int((y == 0).sum()), "n_unseen_test": int((y == 1).sum()), **r})

    for fold in folds:
        if fold.seed != seed:
            if seed is not None and on_seed_done:
                on_seed_done(pd.DataFrame(rows))
            seed, fitted = fold.seed, _fit_unsupervised(fold, unsup, percentiles)
        attack_X = fold.X["test"][fold.y["test"] == 1]
        for name, m in fitted.items():
            benign = m["benign_scores"]
            score = np.concatenate([benign, m["det"].score(attack_X)])
            y = np.r_[np.zeros(len(benign), np.int8), np.ones(len(attack_X), np.int8)]
            log(name, fold, m["fit_time"], y, score, m["thresholds"])
        for spec in sup:
            det, fit_time = _timed(lambda: build(spec, fold.seed).fit(
                fold.X["sup_train"], fold.y["sup_train"], fold.X["sup_val"], fold.y["sup_val"]))
            thresholds = {**benign_thresholds(det.score(fold.X["ae_val"]), percentiles), "native": native_threshold}
            log(spec["name"], fold, fit_time, fold.y["test"], det.score(fold.X["test"]), thresholds)
    if on_seed_done:
        on_seed_done(pd.DataFrame(rows))
    return pd.DataFrame(rows)
