"""Three explanations of the same anomaly score f(x) = log(1 + score(x)).

The logarithm keeps the ranking and the alert set unchanged while stopping the heavy tail of the
Mahalanobis distance from dominating the attributions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..detector.models import VariantAutoencoder


class AnomalyScore(nn.Module):
    def __init__(self, model: VariantAutoencoder, scoring: str):
        super().__init__()
        self.net, self.scoring, self.device = model.net.eval(), scoring, model.device
        self.register_buffer("mean", model.res_mean_)
        self.register_buffer("precision", model.precision_)

    def residual(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) - x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.residual(x)
        if self.scoring == "mse":
            score = (r ** 2).mean(dim=1)
        else:
            z = r.double() - self.mean
            score = ((z @ self.precision) * z).sum(dim=1).clamp_min(0)
        return torch.log1p(score).float().unsqueeze(1)

    def _batched(self, fn, X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            batches = torch.as_tensor(X, dtype=torch.float32).split(8192)
            return torch.cat([fn(b.to(self.device)).cpu() for b in batches]).numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._batched(self.forward, X).ravel()

    def feature_errors(self, X: np.ndarray) -> np.ndarray:
        return self._batched(lambda b: self.residual(b) ** 2, X)


def load_scorer(phase3_dir: Path, seed: int, variant: str) -> AnomalyScore:
    """The autoencoder part of a Phase 3 variant; an Isolation Forest ensemble member is not explained."""
    candidate, scoring = variant.removesuffix("+if").rsplit("-", 1)
    return AnomalyScore(VariantAutoencoder.load(phase3_dir / "models" / f"seed{seed}_{candidate}.pt", seed), scoring)


def background(X_benign: np.ndarray, p4: dict, seed: int) -> np.ndarray:
    """k-means summary of benign training flows, resampled in proportion to cluster size."""
    import shap

    rng = np.random.default_rng(seed)
    rows = X_benign[rng.choice(len(X_benign), min(len(X_benign), p4["background_rows"]), replace=False)]
    summary = shap.kmeans(rows, p4["background_clusters"])
    weights = np.asarray(summary.weights, dtype=float)
    picks = rng.choice(len(weights), p4["background_draws"], p=weights / weights.sum())
    return summary.data[picks].astype(np.float32)


def shap_values(f: AnomalyScore, bg: np.ndarray, X: np.ndarray, nsamples: int, seed: int) -> np.ndarray:
    import shap

    explainer = shap.GradientExplainer(f, torch.as_tensor(bg, device=f.device))
    chunks = []
    for start in range(0, len(X), 100):
        batch = torch.as_tensor(X[start:start + 100], dtype=torch.float32, device=f.device)
        values = explainer.shap_values(batch, nsamples=nsamples, rseed=seed)
        chunks.append(np.asarray(values).reshape(len(batch), -1))
    return np.concatenate(chunks).astype(np.float32)


def lime_values(f: AnomalyScore, X_benign: np.ndarray, X: np.ndarray, feature_names: list[str],
                p4: dict, seed: int) -> np.ndarray:
    from lime.lime_tabular import LimeTabularExplainer

    rng = np.random.default_rng(seed)
    train = X_benign[rng.choice(len(X_benign), min(len(X_benign), p4["lime_background"]), replace=False)]
    explainer = LimeTabularExplainer(
        train.astype(np.float64), mode="regression", feature_names=feature_names,
        categorical_features=[j for j, name in enumerate(feature_names) if "=" in name], random_state=seed)
    out = np.zeros_like(X, dtype=np.float32)
    for i, x in enumerate(X):
        exp = explainer.explain_instance(x.astype(np.float64), f.predict, num_features=X.shape[1],
                                         num_samples=p4["lime_samples"])
        for j, weight in exp.local_exp[1]:
            out[i, j] = weight
    return out
