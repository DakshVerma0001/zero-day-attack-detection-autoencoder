"""Explanation-quality measures after Warnecke et al. (IEEE EuroS&P 2020).

Features are ranked by signed attribution: the question is which features pushed the anomaly score
up. Ranking by magnitude would also reward features whose normal value lowers the score, which LIME
assigns to near-constant features whose rare benign values are extreme.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import kendalltau


def order(attributions: np.ndarray) -> np.ndarray:
    return np.argsort(-attributions, axis=1, kind="stable")


def top_k(attributions: np.ndarray, k: int) -> np.ndarray:
    return order(attributions)[:, :k]


def jaccard(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(a, b)])


def mean_pairwise_jaccard(tops: list[np.ndarray]) -> float:
    return float(np.mean([jaccard(a, b).mean() for a, b in combinations(tops, 2)]))


def kendall(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array([kendalltau(x, y)[0] for x, y in zip(a, b)])


def deletion_scores(f, X: np.ndarray, ranking: np.ndarray, fill: np.ndarray, ks: np.ndarray) -> np.ndarray:
    """Score of every row after replacing its first k ranked features by ``fill``, for each k.

    ``fill`` is one reference vector or one reference row per input row (e.g. its nearest benign flow).
    """
    fill = np.broadcast_to(fill, X.shape)
    rows = np.arange(len(X))[:, None]
    out = np.empty((len(X), len(ks)))
    for i, k in enumerate(ks):
        masked = X.copy()
        cols = ranking[:, :k]
        masked[rows, cols] = fill[rows, cols]
        out[:, i] = f.predict(masked)
    return out
