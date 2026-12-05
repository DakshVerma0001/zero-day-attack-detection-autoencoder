from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import OneClassSVM
from xgboost import XGBClassifier

from .autoencoder import AutoencoderDetector


def _subsample(rng: np.random.Generator, n: int, cap: int | None) -> np.ndarray:
    return np.arange(n) if cap is None or n <= cap else rng.choice(n, cap, replace=False)


class IsolationForestDetector:
    supervised = False

    def __init__(self, seed: int, **params):
        self.model = IsolationForest(random_state=seed, n_jobs=-1, **params)

    def fit(self, X, X_val=None):
        self.model.fit(X)
        return self

    def score(self, X):
        return -self.model.score_samples(X)


class OCSVMDetector:
    supervised = False

    def __init__(self, seed: int, nu: float, max_samples: int | None = 10000):
        self.seed, self.max_samples = seed, max_samples
        self.model = OneClassSVM(kernel="rbf", gamma="scale", nu=nu)

    def fit(self, X, X_val=None):
        idx = _subsample(np.random.default_rng(self.seed), len(X), self.max_samples)
        self.model.fit(X[idx])
        return self

    def score(self, X):
        return -self.model.decision_function(X)


class RandomForestDetector:
    supervised = True

    def __init__(self, seed: int, max_rows: int | None = None, **params):
        self.seed, self.max_rows = seed, max_rows
        self.model = RandomForestClassifier(random_state=seed, n_jobs=-1, **params)

    def fit(self, X, y, X_val=None, y_val=None):
        idx = _subsample(np.random.default_rng(self.seed), len(X), self.max_rows)
        self.model.fit(X[idx], y[idx])
        return self

    def score(self, X):
        return self.model.predict_proba(X)[:, 1]


class XGBoostDetector:
    supervised = True

    def __init__(self, seed: int, max_rows: int | None = None, **params):
        self.seed, self.max_rows = seed, max_rows
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = XGBClassifier(random_state=seed, tree_method="hist", device=device, n_jobs=-1,
                                   eval_metric="logloss", **params)

    def fit(self, X, y, X_val, y_val):
        idx = _subsample(np.random.default_rng(self.seed), len(X), self.max_rows)
        self.model.fit(X[idx], y[idx], eval_set=[(X_val, y_val)], verbose=False)
        return self

    def score(self, X):
        return self.model.predict_proba(X)[:, 1]


REGISTRY = {
    "isolation_forest": IsolationForestDetector,
    "ocsvm": OCSVMDetector,
    "autoencoder": AutoencoderDetector,
    "random_forest": RandomForestDetector,
    "xgboost": XGBoostDetector,
}


def build(spec: dict, seed: int):
    return REGISTRY[spec["type"]](seed=seed, **spec["params"])
