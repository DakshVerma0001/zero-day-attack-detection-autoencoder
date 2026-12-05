from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def benign_thresholds(val_scores: np.ndarray, percentiles: list[int]) -> dict[str, float]:
    return {f"p{p}": float(np.percentile(val_scores, p)) for p in percentiles}


def evaluate(y: np.ndarray, score: np.ndarray, thresholds: dict[str, float]) -> list[dict]:
    pos, neg = y == 1, y == 0
    auroc, auprc = roc_auc_score(y, score), average_precision_score(y, score)
    rows = []
    for name, thr in thresholds.items():
        flag = score > thr
        tp, fp = int((flag & pos).sum()), int((flag & neg).sum())
        dr, precision = tp / pos.sum(), tp / max(tp + fp, 1)
        f1 = 2 * precision * dr / (precision + dr) if precision + dr else 0.0
        rows.append({"threshold": name, "dr": dr, "fpr": fp / neg.sum(), "precision": precision,
                     "f1": f1, "auroc": auroc, "auprc": auprc, "prevalence": pos.mean()})
    return rows
