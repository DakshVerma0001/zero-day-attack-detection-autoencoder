"""Group alerts into attack families in four representations of the same alerts.

Every representation is standardised and reduced to the same number of principal components, so
the comparison isolates what each space encodes rather than its dimensionality or scale.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from ..explain.methods import AnomalyScore


def latent(f: AnomalyScore, X: np.ndarray) -> np.ndarray:
    net = f.net
    encode = (lambda x: net.encode(x)[0]) if hasattr(net, "encode") else net[: len(net) // 2]
    return f._batched(encode, X)


def embed(Z: np.ndarray, components: int, seed: int) -> np.ndarray:
    Z = StandardScaler().fit_transform(Z)
    return PCA(n_components=min(components, Z.shape[1]), random_state=seed).fit_transform(Z)


def purity(truth: np.ndarray, pred: np.ndarray) -> float:
    return sum(np.unique(truth[pred == c], return_counts=True)[1].max() for c in np.unique(pred)) / len(truth)


def singletons(pred: np.ndarray) -> np.ndarray:
    """Noise points as clusters of one: an analyst still has to look at each of them."""
    out = pred.copy()
    noise = out < 0
    out[noise] = out.max(initial=-1) + 1 + np.arange(noise.sum())
    return out


def score(truth: np.ndarray, pred: np.ndarray) -> dict:
    """Agreement with the hidden attack labels on clustered alerts, and on all alerts with noise as singletons.

    Scoring clustered alerts only favours spaces that leave more alerts unclustered.
    """
    kept = pred >= 0
    n_clusters = len(np.unique(pred[kept]))
    noise = int((~kept).sum())
    metrics = {"n_clusters": n_clusters, "noise_frac": noise / len(pred),
               "reduction": len(pred) / max(n_clusters + noise, 1)}
    if n_clusters < 1:
        return {**metrics, "ari": np.nan, "nmi": np.nan, "purity": np.nan}
    t, p, a = truth[kept], pred[kept], singletons(pred)
    return {**metrics, "ari": adjusted_rand_score(t, p), "nmi": normalized_mutual_info_score(t, p),
            "purity": purity(t, p), "ari_all": adjusted_rand_score(truth, a),
            "nmi_all": normalized_mutual_info_score(truth, a)}


def hdbscan(Z: np.ndarray, params: dict) -> np.ndarray:
    return HDBSCAN(**params).fit_predict(Z)


def kmeans(Z: np.ndarray, k_range: list[int], sample: int, seed: int) -> tuple[np.ndarray, int]:
    """k chosen by silhouette, without labels."""
    best, best_labels, best_k = -np.inf, None, None
    for k in range(k_range[0], k_range[1] + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Z)
        s = silhouette_score(Z, labels, sample_size=min(sample, len(Z)), random_state=seed)
        if s > best:
            best, best_labels, best_k = s, labels, k
    return best_labels, best_k


def kmeans_fixed(Z: np.ndarray, k: int, seed: int) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Z)


def signatures(pred: np.ndarray, truth: np.ndarray, shap: np.ndarray, X: np.ndarray, benign_mean: np.ndarray,
               names: list[str], n_features: int) -> list[dict]:
    """Per cluster: size, dominant hidden label, and the features pushing its alerts' scores up most."""
    rows = []
    for c in np.unique(pred[pred >= 0]):
        member = pred == c
        labels, counts = np.unique(truth[member], return_counts=True)
        contribution = shap[member].mean(axis=0)
        direction = X[member].mean(axis=0) - benign_mean
        top = np.argsort(-contribution)[:n_features]
        rows.append({"cluster": int(c), "size": int(member.sum()), "dominant_label": labels[counts.argmax()],
                     "dominant_share": counts.max() / member.sum(),
                     "signature": ", ".join(f"{names[j]} {'up' if direction[j] > 0 else 'down'}" for j in top)})
    return rows
