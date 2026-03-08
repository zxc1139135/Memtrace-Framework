"""
DTW (Dynamic Time Warping) distance utilities.

Used in Stage 2 to compute the Pattern Repetitiveness metric R,
which measures cross-sample structural invariance of neuron activations.
"""

from typing import Union

import numpy as np

try:
    from fastdtw import fastdtw
    from scipy.spatial.distance import euclidean
    _FASTDTW_AVAILABLE = True
except ImportError:
    _FASTDTW_AVAILABLE = False


def dtw_distance(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """
    Compute DTW distance between two 1-D activation sequences.

    Prefers fastdtw (O(N)) when available; falls back to a simple
    O(N²) DP implementation otherwise.

    Parameters
    ----------
    seq_a, seq_b : 1-D numpy arrays of scalar activation values

    Returns
    -------
    distance : non-negative float
    """
    if _FASTDTW_AVAILABLE:
        distance, _ = fastdtw(seq_a.reshape(-1, 1), seq_b.reshape(-1, 1),
                              dist=euclidean)
        return float(distance)
    else:
        return _dtw_dp(seq_a, seq_b)


def _dtw_dp(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """Naive O(N²) DTW using dynamic programming."""
    n, m = len(seq_a), len(seq_b)
    dtw_mat = np.full((n + 1, m + 1), np.inf)
    dtw_mat[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(seq_a[i - 1] - seq_b[j - 1])
            dtw_mat[i, j] = cost + min(
                dtw_mat[i - 1, j],
                dtw_mat[i, j - 1],
                dtw_mat[i - 1, j - 1],
            )
    return float(dtw_mat[n, m])


def pairwise_dtw_mean(sequences: np.ndarray) -> float:
    """
    Compute the mean DTW distance over all unique pairs from a set of
    1-D activation sequences (shape: N_samples × T).

    Used to aggregate cross-sample repetitiveness for a single neuron.
    """
    n = len(sequences)
    if n < 2:
        return 0.0
    total, count = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            total += dtw_distance(sequences[i], sequences[j])
            count += 1
    return total / count if count > 0 else 0.0


def repetitiveness_score(sequences: np.ndarray) -> float:
    """
    Compute the Pattern Repetitiveness score R for a single neuron.

    Defined as the mean of exp(-DTW(a_i(x), a_i(x'))) over all sample
    pairs. Higher value → more structurally consistent activations.

    Parameters
    ----------
    sequences : 2-D array of shape (N_samples, T)

    Returns
    -------
    R : float in (0, 1]
    """
    n = len(sequences)
    if n < 2:
        return 1.0
    total, count = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            d = dtw_distance(sequences[i], sequences[j])
            total += np.exp(-d)
            count += 1
    return total / count if count > 0 else 1.0
