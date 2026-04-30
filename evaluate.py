"""
Evaluation metrics for membership inference attacks.
"""

import logging
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

logger = logging.getLogger(__name__)


@dataclass
class MIAMetrics:
    auc: float
    accuracy: float
    f1: float
    tpr_at_fpr_1: float
    tpr_at_fpr_01: float
    tpr_at_fpr_10: float
    tpr_at_fpr_001: float
    threshold: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "AUC": self.auc,
            "Accuracy": self.accuracy,
            "F1": self.f1,
            "TPR@FPR=10%": self.tpr_at_fpr_10,
            "TPR@FPR=1%": self.tpr_at_fpr_1,
            "TPR@FPR=0.1%": self.tpr_at_fpr_01,
            "TPR@FPR=0.01%": self.tpr_at_fpr_001,
            "Threshold": self.threshold,
        }


def compute_tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    fpr_arr, tpr_arr, _ = roc_curve(labels, scores)
    valid = fpr_arr <= target_fpr
    if not valid.any():
        return 0.0
    return float(tpr_arr[valid].max())


def find_optimal_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    fpr_arr, tpr_arr, thresholds = roc_curve(labels, scores)
    j_stat = tpr_arr - fpr_arr
    best_idx = int(np.argmax(j_stat))
    return float(thresholds[min(best_idx, len(thresholds) - 1)])


def evaluate_mia(labels: np.ndarray, scores: np.ndarray, threshold: Optional[float] = None) -> MIAMetrics:
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores).astype(float)

    if len(np.unique(labels)) < 2:
        logger.warning("Only one class in labels; metrics undefined")
        return MIAMetrics(0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5)

    auc = roc_auc_score(labels, scores)
    if threshold is None:
        threshold = find_optimal_threshold(labels, scores)

    predictions = (scores >= threshold).astype(int)
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions)

    return MIAMetrics(
        auc=auc,
        accuracy=acc,
        f1=f1,
        tpr_at_fpr_10=compute_tpr_at_fpr(labels, scores, 0.10),
        tpr_at_fpr_1=compute_tpr_at_fpr(labels, scores, 0.01),
        tpr_at_fpr_01=compute_tpr_at_fpr(labels, scores, 0.001),
        tpr_at_fpr_001=compute_tpr_at_fpr(labels, scores, 0.0001),
        threshold=threshold,
    )


def evaluate_all_methods(labels: np.ndarray, method_scores: Dict[str, np.ndarray]) -> Dict[str, MIAMetrics]:
    results = {}
    for name, scores in method_scores.items():
        logger.info("Evaluating: %s", name)
        metrics = evaluate_mia(labels, scores)
        results[name] = metrics
        logger.info(
            "  AUC=%.4f, Acc=%.4f, F1=%.4f, TPR@1%%=%.4f",
            metrics.auc,
            metrics.accuracy,
            metrics.f1,
            metrics.tpr_at_fpr_1,
        )
    return results


def print_results_table(results: Dict[str, MIAMetrics], dataset_name: str = "", model_name: str = ""):
    header = f"\n{'=' * 70}"
    if dataset_name or model_name:
        header += f"\nResults: {model_name} on {dataset_name}"
    header += f"\n{'=' * 70}"
    print(header)
    print(f"{'Method':<20} {'AUC':>8} {'Acc':>8} {'F1':>8} {'TPR@1%':>10}")
    print("-" * 56)
    for name, m in sorted(results.items(), key=lambda x: x[1].auc, reverse=True):
        print(f"{name:<20} {m.auc:>8.4f} {m.accuracy:>8.4f} {m.f1:>8.4f} {m.tpr_at_fpr_1:>10.4f}")
    print("=" * 70)
