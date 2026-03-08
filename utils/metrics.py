"""
Evaluation metrics for membership inference attacks.

Implements:
  - AUC (Area Under the ROC Curve)
  - Accuracy
  - F1 Score
  - TPR @ fixed FPR thresholds (e.g., 1%, 0.1%, 0.01%)
"""

from typing import Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
    fpr_thresholds: List[float] = (0.10, 0.01, 0.001, 0.0001),
) -> Dict[str, float]:
    """
    Compute standard MIA evaluation metrics.

    Parameters
    ----------
    y_true         : ground-truth binary labels (1 = member, 0 = non-member)
    y_score        : predicted membership probability scores
    threshold      : decision threshold for accuracy / F1 computation
    fpr_thresholds : list of FPR values at which TPR is reported

    Returns
    -------
    results : dict with keys 'auc', 'accuracy', 'f1', and 'tpr@X%' entries
    """
    y_pred = (y_score >= threshold).astype(int)

    results: Dict[str, float] = {}
    results["auc"] = float(roc_auc_score(y_true, y_score))
    results["accuracy"] = float(accuracy_score(y_true, y_pred)) * 100.0
    results["f1"] = float(f1_score(y_true, y_pred, zero_division=0)) * 100.0

    # TPR at fixed FPR thresholds
    fpr_arr, tpr_arr, _ = roc_curve(y_true, y_score)
    for fpr_target in fpr_thresholds:
        # Find the TPR at the largest FPR that does not exceed fpr_target
        valid = np.where(fpr_arr <= fpr_target)[0]
        if len(valid) == 0:
            tpr_at_fpr = 0.0
        else:
            tpr_at_fpr = float(tpr_arr[valid[-1]])
        label = f"tpr@{fpr_target*100:.2g}%fpr"
        results[label] = tpr_at_fpr * 100.0

    return results


def format_metrics(results: Dict[str, float]) -> str:
    """Return a human-readable summary string of evaluation results."""
    parts = [
        f"AUC={results['auc']:.4f}",
        f"Acc={results['accuracy']:.1f}%",
        f"F1={results['f1']:.1f}%",
    ]
    for k, v in results.items():
        if k.startswith("tpr@"):
            parts.append(f"{k.upper()}={v:.1f}%")
    return "  ".join(parts)
