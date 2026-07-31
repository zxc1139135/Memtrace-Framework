from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def evaluate(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape or y.ndim != 1:
        raise ValueError("labels and scores must be one-dimensional arrays with equal length.")
    fpr, tpr, _ = roc_curve(y, s)

    def tpr_at(limit: float) -> float:
        valid = tpr[fpr <= limit]
        return float(valid.max()) if valid.size else 0.0

    return {
        "auc": float(roc_auc_score(y, s)),
        "tpr_at_1pct_fpr": tpr_at(0.01),
        "tpr_at_0_1pct_fpr": tpr_at(0.001),
    }
