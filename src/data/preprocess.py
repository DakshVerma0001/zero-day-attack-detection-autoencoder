"""Feature transform fitted on benign training traffic only."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def signed_log1p(x: np.ndarray) -> np.ndarray:
    r"""Compress heavy-tailed traffic counters while preserving sign.

    .. math:: \phi(x) = \operatorname{sign}(x)\,\log(1 + |x|)
    """
    return np.sign(x) * np.log1p(np.abs(x))


@dataclass
class Preprocessor:
    r"""Numeric: :math:`z_j = \operatorname{clip}\big((\phi(x_j) - \mu_j)/\sigma_j,\,-c,\,c\big)`,
    with :math:`\mu, \sigma` estimated on benign training flows only.

    Categorical: one-hot over the categories that are frequent in benign training traffic,
    plus an ``__other__`` column. Protocols or states never used by benign hosts land in
    ``__other__``, which keeps the input dimension fixed and is itself an anomaly cue.

    Numeric features whose pairwise :math:`|\rho| > \tau` on benign training data are pruned
    (first one kept): near-copies would split Shapley credit and make explanations unstable.
    """

    numeric: list[str]
    categorical: list[str] = field(default_factory=list)
    corr_threshold: float = 0.98
    max_categories: int = 20
    min_category_freq: float = 0.001
    clip_value: float = 10.0

    def fit(self, df: pd.DataFrame, keep: np.ndarray | None = None) -> "Preprocessor":
        """``keep`` lets the caller fix the pruned feature set across seeds (see ``select_features``)."""
        x = signed_log1p(df[self.numeric].to_numpy(np.float64))
        self.mean_ = x.mean(0)
        std = x.std(0)
        self.std_ = np.where(std < 1e-12, 1.0, std)
        self.keep_ = np.asarray(keep) if keep is not None else self._uncorrelated(x)
        self.categories_ = {}
        for c in self.categorical:
            freq = df[c].astype(str).value_counts(normalize=True)
            self.categories_[c] = freq[freq >= self.min_category_freq].index[: self.max_categories].tolist()
        self.n_fit_rows_ = len(df)
        return self

    def select_features(self, df: pd.DataFrame) -> np.ndarray:
        return self._uncorrelated(signed_log1p(df[self.numeric].to_numpy(np.float64)))

    def _uncorrelated(self, x: np.ndarray) -> np.ndarray:
        varying = np.flatnonzero(x.std(0) > 1e-12)
        corr = np.abs(np.corrcoef(x[:, varying], rowvar=False))
        dropped = set()
        for a in range(len(varying)):
            if varying[a] in dropped:
                continue
            dropped.update(varying[b] for b in range(a + 1, len(varying)) if corr[a, b] > self.corr_threshold)
        # Constant-on-benign features are kept: an attack that makes them vary is highly anomalous.
        return np.array([j for j in range(len(self.numeric)) if j not in dropped])

    @property
    def pruned_features(self) -> list[str]:
        kept = set(self.keep_.tolist())
        return [f for j, f in enumerate(self.numeric) if j not in kept]

    @property
    def feature_names(self) -> list[str]:
        names = [self.numeric[j] for j in self.keep_]
        for c in self.categorical:
            names += [f"{c}={v}" for v in self.categories_[c]] + [f"{c}=__other__"]
        return names

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        z = (signed_log1p(df[self.numeric].to_numpy(np.float64)) - self.mean_) / self.std_
        blocks = [np.clip(z[:, self.keep_], -self.clip_value, self.clip_value).astype(np.float32)]
        rows = np.arange(len(df))
        for c in self.categorical:
            vocab = self.categories_[c]
            codes = pd.Categorical(df[c].astype(str), categories=vocab).codes
            onehot = np.zeros((len(df), len(vocab) + 1), dtype=np.float32)
            onehot[rows, np.where(codes < 0, len(vocab), codes)] = 1.0
            blocks.append(onehot)
        return np.hstack(blocks)
