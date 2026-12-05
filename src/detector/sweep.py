"""Train every candidate once per seed and score all folds.

Benign training data does not depend on the unseen class, so one model serves every fold of a seed.
Validation AUROC is stored per known attack class; the selection step for fold k drops class k.
"""
from __future__ import annotations

import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..baselines.detectors import IsolationForestDetector
from ..config import DatasetConfig
from ..data.splits import SeedData, fold_masks
from ..eval.metrics import benign_thresholds, evaluate
from .models import VariantAutoencoder
from .select import IFOREST


def candidates(p3: dict) -> list[dict]:
    return [{"candidate": f"{kind}-d{depth}-z{latent}", "kind": kind, "depth": int(depth), "latent": latent}
            for kind, depth, latent in product(p3["kinds"], p3["depths"], p3["latents"])]


def _ecdf(reference: np.ndarray, score: np.ndarray) -> np.ndarray:
    return np.searchsorted(reference, score, side="right") / len(reference)


class SeedEvaluator:
    def __init__(self, data: SeedData, cfg: DatasetConfig, p3: dict):
        self.data, self.cfg, self.p3 = data, cfg, p3
        role = data.split[f"seed_{data.seed}"].to_numpy()
        benign = data.labels == cfg.benign_label
        self.ae_train = np.flatnonzero((role == "train") & benign)
        self.ae_val = np.flatnonzero((role == "val") & benign)
        val_attacks = {k: np.flatnonzero((role == "val") & (data.labels == k)) for k in data.classes}
        self.val_attacks = {k: i for k, i in val_attacks.items() if len(i) >= p3["min_val_attacks"]}
        self.tests = {k: np.flatnonzero(fold_masks(data.split, cfg, k, data.seed)["test"]) for k in data.classes}
        self._iforest = None

    @property
    def iforest(self) -> np.ndarray:
        if self._iforest is None:
            det = IsolationForestDetector(self.data.seed, **self.p3[IFOREST]).fit(self.data.X[self.ae_train])
            self._iforest = det.score(self.data.X)
        return self._iforest

    def _rows(self, meta: dict, score: np.ndarray) -> tuple[list[dict], list[dict]]:
        base = {"dataset": self.cfg.dataset, "seed": self.data.seed, **meta}
        benign_val = score[self.ae_val]
        val = [{**base, "val_class": k, "n_val": len(idx),
                "val_auroc": roc_auc_score(np.r_[np.zeros(len(benign_val)), np.ones(len(idx))],
                                           np.r_[benign_val, score[idx]])}
               for k, idx in self.val_attacks.items()]
        thresholds = benign_thresholds(benign_val, self.p3["percentiles"])
        test = []
        for k, idx in self.tests.items():
            y = (self.data.labels[idx] != self.cfg.benign_label).astype(np.int8)
            test += [{**base, "unseen_class": k, **r} for r in evaluate(y, score[idx], thresholds)]
        return val, test

    def run_iforest(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        val, test = self._rows({"variant": IFOREST, "kind": IFOREST}, self.iforest)
        return pd.DataFrame(val), pd.DataFrame(test)

    def run_candidate(self, spec: dict, model_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
        p3 = self.p3
        start = time.perf_counter()
        model = VariantAutoencoder(
            self.data.seed, spec["kind"], p3["depths"][str(spec["depth"])], spec["latent"],
            noise_std=p3["noise_std"], beta=p3["beta"], cov_ridge=p3["cov_ridge"], **p3["train"],
        ).fit(self.data.X[self.ae_train], self.data.X[self.ae_val])
        fit_time = time.perf_counter() - start
        model.save(model_path)

        rank_if = _ecdf(np.sort(self.iforest[self.ae_val]), self.iforest)
        val_rows, test_rows = [], []
        for scoring, score in model.scores(self.data.X).items():
            rank_ae = _ecdf(np.sort(score[self.ae_val]), score)
            for ensemble, s in ((False, score), (True, (rank_ae + rank_if) / 2)):
                meta = {**spec, "variant": f"{spec['candidate']}-{scoring}" + ("+if" if ensemble else ""),
                        "scoring": scoring, "ensemble": ensemble,
                        "benign_val_loss": model.val_loss_, "fit_time": fit_time}
                val, test = self._rows(meta, s)
                val_rows += val
                test_rows += test
        return pd.DataFrame(val_rows), pd.DataFrame(test_rows)
