"""
Mechanistic analysis helpers for MemTrace.
"""

import logging
from typing import Dict, Optional

import numpy as np

from continuum import RecallCreationContinuum

logger = logging.getLogger(__name__)


def analyze_memory_neuron_distribution(
    continuum: RecallCreationContinuum,
    model_dim: Optional[int] = None,
) -> Dict[str, float]:
    """Analyze sparsity and discriminability of selected memory neurons."""
    if continuum.theta_mem is None or continuum.d_hat is None:
        raise ValueError("Continuum has not been built yet.")

    theta_mem = np.asarray(continuum.theta_mem.cpu() if hasattr(continuum.theta_mem, "cpu") else continuum.theta_mem)
    d_hat = np.asarray(continuum.d_hat.cpu() if hasattr(continuum.d_hat, "cpu") else continuum.d_hat)
    total_dim = int(model_dim or d_hat.shape[0])

    abs_d_hat = np.abs(d_hat)
    nonmem_mask = np.ones(total_dim, dtype=bool)
    nonmem_mask[theta_mem] = False

    results: Dict[str, float] = {
        "num_memory_neurons": int(len(theta_mem)),
        "total_neurons": total_dim,
        "memory_ratio": float(len(theta_mem) / total_dim),
        "d_hat_mean_memory": float(abs_d_hat[theta_mem].mean()) if len(theta_mem) else 0.0,
        "d_hat_mean_nonmemory": float(abs_d_hat[nonmem_mask].mean()) if nonmem_mask.any() else 0.0,
    }
    percentiles = np.percentile(abs_d_hat, [25, 50, 75, 90, 95, 99]).tolist()
    results["d_hat_percentiles"] = percentiles

    if continuum.hidden_dim is not None and continuum.layer_indices is not None:
        counts = {int(layer_idx): 0 for layer_idx in continuum.layer_indices}
        for flat_idx in theta_mem.tolist():
            layer_idx, _ = continuum.flattened_index_to_coordinate(int(flat_idx))
            counts[int(layer_idx)] = counts.get(int(layer_idx), 0) + 1
        results["layer_counts"] = counts

    logger.info(
        "Memory coordinates: %d/%d (%.2f%%)",
        results["num_memory_neurons"],
        total_dim,
        100.0 * results["memory_ratio"],
    )
    return results


def compute_subspace_overlap(V1: np.ndarray, V2: np.ndarray) -> float:
    """Pairwise subspace overlap Omega in [0, 1]."""
    r = min(V1.shape[1], V2.shape[1])
    if r == 0:
        return 0.0
    M = V1[:, :r].T @ V2[:, :r]
    sv = np.linalg.svd(M, compute_uv=False)
    return float(np.clip(sv ** 2, 0, 1).mean())


def compute_cross_denoising_drift(embedding_own: np.ndarray, embedding_cross: np.ndarray) -> float:
    norm_own = np.linalg.norm(embedding_own)
    if norm_own < 1e-10:
        return 0.0
    return float(np.linalg.norm(embedding_cross - embedding_own) / norm_own)


def analyze_score_separation(member_scores: np.ndarray, nonmember_scores: np.ndarray) -> Dict[str, float]:
    results = {
        "member_mean": float(member_scores.mean()),
        "member_std": float(member_scores.std()),
        "nonmember_mean": float(nonmember_scores.mean()),
        "nonmember_std": float(nonmember_scores.std()),
        "gap": float(member_scores.mean() - nonmember_scores.mean()),
        "overlap_ratio": float((nonmember_scores >= np.median(member_scores)).mean()),
    }
    logger.info(
        "Scores: member=%.4f±%.4f, non-member=%.4f±%.4f",
        results["member_mean"],
        results["member_std"],
        results["nonmember_mean"],
        results["nonmember_std"],
    )
    return results


def compute_layer_discriminability(
    member_variations: np.ndarray,
    nonmember_variations: np.ndarray,
    hidden_dim: Optional[int] = None,
) -> np.ndarray:
    """Delta_l = |mu_M - mu_N| / (sigma_M + sigma_N).

    If inputs are flattened (N, L*d), pass hidden_dim to recover a per-layer score.
    """
    if hidden_dim is not None:
        if member_variations.shape[1] % hidden_dim != 0:
            raise ValueError("Flattened feature dim is not divisible by hidden_dim.")
        n_layers = member_variations.shape[1] // hidden_dim
        member_variations = member_variations.reshape(member_variations.shape[0], n_layers, hidden_dim).mean(axis=-1)
        nonmember_variations = nonmember_variations.reshape(nonmember_variations.shape[0], n_layers, hidden_dim).mean(axis=-1)

    mu_m = member_variations.mean(axis=0)
    mu_n = nonmember_variations.mean(axis=0)
    sigma_m = member_variations.std(axis=0) + 1e-8
    sigma_n = nonmember_variations.std(axis=0) + 1e-8
    return np.abs(mu_m - mu_n) / (sigma_m + sigma_n)
