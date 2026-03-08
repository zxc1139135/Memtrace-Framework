"""
Stage 2: Memory Parameter Identification via Multi-Dimensional Determinism Metrics.

Identifies the sparse subset of neurons (Top-K) within intermediate FFN layers
that are genuinely responsible for storing training patterns. Three complementary
metrics are computed per neuron:

  S – Temporal Smoothness:    stability of activation transitions across token steps
  C – Prediction Consistency: correlation between activations and output confidence
  R – Pattern Repetitiveness: cross-sample structural invariance (DTW-based)

Combined into a Determinism Score D, then ranked by a Differential Memory Score M
that separates member-high from non-member-high neurons.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import pearsonr

from utils.dtw_utils import repetitiveness_score

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-neuron determinism metrics
# ---------------------------------------------------------------------------

def temporal_smoothness(activation_seq: np.ndarray) -> float:
    """
    Compute Temporal Smoothness S^i(x) for a single neuron activation sequence.

    S^i(x) = (S1^i(x) + S2^i(x)) / 2

    where:
      S1 = 1 / (1 + V1)   with V1 = Σ|a_t - a_{t-1}| / ‖a‖₁  (first-order variation)
      S2 = 1 / (1 + V2)   with V2 = Σ|a_t - 2a_{t-1} + a_{t-2}| / ‖a‖₁ (second-order)

    Higher S → smoother trajectory → more memory-like behaviour.

    Parameters
    ----------
    activation_seq : 1-D array of shape (T,)

    Returns
    -------
    S : float in (0, 1]
    """
    a = activation_seq.astype(np.float64)
    T = len(a)
    norm_l1 = np.sum(np.abs(a)) + 1e-12

    if T < 2:
        return 1.0

    # First-order variation
    v1 = np.sum(np.abs(np.diff(a))) / norm_l1
    s1 = 1.0 / (1.0 + v1)

    if T < 3:
        return float(s1)

    # Second-order variation (finite-difference acceleration)
    v2 = np.sum(np.abs(a[2:] - 2 * a[1:-1] + a[:-2])) / norm_l1
    s2 = 1.0 / (1.0 + v2)

    return float((s1 + s2) / 2.0)


def prediction_consistency(
    activation_seq: np.ndarray,
    confidence_seq: np.ndarray,
) -> float:
    """
    Compute Prediction Consistency C^i(x) for a single neuron.

    C^i(x) = (|C_corr| + C_stab) / 2

    where:
      C_corr = Pearson(a^i, c)          (linear coupling to output confidence)
      C_stab = μ(a^i) / (σ(a^i) + ε)   (inverse coefficient of variation, normalised)

    Parameters
    ----------
    activation_seq  : 1-D array of shape (T,)
    confidence_seq  : 1-D array of shape (T,), P(x_t | x_{<t}) at each step

    Returns
    -------
    C : float in [0, 1]
    """
    a = activation_seq.astype(np.float64)
    c = confidence_seq.astype(np.float64)

    # Align lengths (confidence sequence may be T-1 due to shifting)
    min_len = min(len(a), len(c))
    if min_len < 3:
        return 0.0
    a = a[:min_len]
    c = c[:min_len]

    # Pearson correlation (handle degenerate constant sequences)
    if np.std(a) < 1e-9 or np.std(c) < 1e-9:
        c_corr = 0.0
    else:
        c_corr, _ = pearsonr(a, c)
        if np.isnan(c_corr):
            c_corr = 0.0

    # Inverse coefficient of variation (rewards stable non-zero activation)
    mu_a = np.mean(np.abs(a))
    std_a = np.std(a) + 1e-12
    c_stab_raw = mu_a / std_a
    # Normalise to [0,1] via sigmoid
    c_stab = float(1.0 / (1.0 + np.exp(-0.5 * (c_stab_raw - 2.0))))

    return float((abs(c_corr) + c_stab) / 2.0)


# ---------------------------------------------------------------------------
# Multi-sample Pattern Repetitiveness is delegated to dtw_utils
# (repetitiveness_score takes a 2-D array: N_samples × T)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Determinism score and memory parameter selection
# ---------------------------------------------------------------------------

class MemoryParameterIdentifier:
    """
    Identifies the Top-K memory-bearing neurons from intermediate FFN layers.

    The pipeline:
      1. Compute (S, C) per neuron per auxiliary sample.
      2. Compute R per neuron across a reference member subset.
      3. Aggregate into a composite Determinism Score D^i(x).
      4. Compute Differential Memory Score M^i = E[D|member] − E[D|non-member].
      5. Return the indices of the Top-K neurons ranked by M^i.

    Parameters
    ----------
    top_k   : number of neurons to retain
    lambda1 : weight for Temporal Smoothness
    lambda2 : weight for Prediction Consistency
    lambda3 : weight for Pattern Repetitiveness
    dtw_ref_samples : max auxiliary member samples used to compute R
    """

    def __init__(
        self,
        top_k: int = 1000,
        lambda1: float = 0.33,
        lambda2: float = 0.33,
        lambda3: float = 0.34,
        dtw_ref_samples: int = 50,
    ) -> None:
        assert abs(lambda1 + lambda2 + lambda3 - 1.0) < 1e-3, \
            "Weights must sum to 1."
        self.top_k = top_k
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.lambda3 = lambda3
        self.dtw_ref_samples = dtw_ref_samples

        # Identified memory parameter set: list of (layer_idx, neuron_idx)
        self.memory_params: Optional[List[Tuple[int, int]]] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def identify(
        self,
        member_trajectories: List[Tuple[Dict[int, np.ndarray], np.ndarray]],
        nonmember_trajectories: List[Tuple[Dict[int, np.ndarray], np.ndarray]],
    ) -> List[Tuple[int, int]]:
        """
        Run the full memory parameter identification pipeline.

        Parameters
        ----------
        member_trajectories    : list of (traj_dict, confidence_arr) for members.
                                 traj_dict maps layer_idx -> array (D_ffn, T).
        nonmember_trajectories : same structure for non-members.

        Returns
        -------
        memory_params : list of (layer_idx, neuron_idx) for Top-K neurons
        """
        logger.info("Computing multi-dimensional determinism scores …")

        # Collect all layer indices present in the trajectories
        layer_indices = sorted(
            {l for traj, _ in member_trajectories for l in traj.keys()}
        )

        # ---- Step 1: per-neuron (S, C) scores for each sample ----
        member_scores = self._compute_sc_scores(member_trajectories, layer_indices)
        nonmember_scores = self._compute_sc_scores(nonmember_trajectories, layer_indices)

        # ---- Step 2: per-neuron R scores (computed on member subset only) ----
        ref_count = min(self.dtw_ref_samples, len(member_trajectories))
        ref_members = member_trajectories[:ref_count]
        r_scores = self._compute_r_scores(ref_members, layer_indices)

        # ---- Step 3: Determinism Score D^i(x) ----
        # member_d[layer][neuron] = mean D over member samples
        # nonmember_d[layer][neuron] = mean D over non-member samples
        member_d = self._aggregate_d(member_scores, r_scores, layer_indices)
        nonmember_d = self._aggregate_d(nonmember_scores, r_scores, layer_indices)

        # ---- Step 4: Differential Memory Score M^i ----
        memory_params = self._select_top_k(member_d, nonmember_d, layer_indices)
        self.memory_params = memory_params

        logger.info(
            "Memory parameter identification complete. "
            f"Top-{self.top_k} neurons selected from {len(layer_indices)} layers."
        )
        return memory_params

    # ------------------------------------------------------------------
    # Internal computation methods
    # ------------------------------------------------------------------

    def _compute_sc_scores(
        self,
        trajectories: List[Tuple[Dict[int, np.ndarray], np.ndarray]],
        layer_indices: List[int],
    ) -> Dict[int, np.ndarray]:
        """
        Compute mean (S, C) combined scores per neuron across all samples.

        Returns
        -------
        scores : dict layer_idx -> 1-D array of shape (D_ffn,)
                 each entry is the mean (0.5*S + 0.5*C) across samples
        """
        # Accumulate sums: layer_idx -> (sum_array, count)
        sums: Dict[int, np.ndarray] = {}
        counts: Dict[int, int] = {}

        for traj_dict, confidence in trajectories:
            conf_np = confidence.numpy() if hasattr(confidence, "numpy") else np.array(confidence)

            for layer_idx in layer_indices:
                if layer_idx not in traj_dict:
                    continue
                H = traj_dict[layer_idx]   # (D_ffn, T)
                D_ffn, T = H.shape

                if layer_idx not in sums:
                    sums[layer_idx] = np.zeros(D_ffn, dtype=np.float64)
                    counts[layer_idx] = 0

                # Vectorise S computation across all neurons
                s_vals = self._batch_smoothness(H)  # (D_ffn,)

                # Vectorise C computation across all neurons
                c_vals = self._batch_consistency(H, conf_np)  # (D_ffn,)

                # Combined (will be reweighted with R in _aggregate_d)
                sums[layer_idx] += 0.5 * s_vals + 0.5 * c_vals
                counts[layer_idx] += 1

        return {l: sums[l] / max(counts[l], 1) for l in sums}

    def _compute_r_scores(
        self,
        member_trajectories: List[Tuple[Dict[int, np.ndarray], np.ndarray]],
        layer_indices: List[int],
    ) -> Dict[int, np.ndarray]:
        """
        Compute Pattern Repetitiveness R per neuron across reference members.

        Returns
        -------
        r_scores : dict layer_idx -> 1-D array of shape (D_ffn,)
        """
        r_scores: Dict[int, np.ndarray] = {}

        for layer_idx in layer_indices:
            # Gather activation sequences for this layer across reference samples
            seqs_by_neuron: Dict[int, List[np.ndarray]] = {}

            for traj_dict, _ in member_trajectories:
                if layer_idx not in traj_dict:
                    continue
                H = traj_dict[layer_idx]   # (D_ffn, T)
                D_ffn = H.shape[0]
                for neuron_idx in range(D_ffn):
                    if neuron_idx not in seqs_by_neuron:
                        seqs_by_neuron[neuron_idx] = []
                    seqs_by_neuron[neuron_idx].append(H[neuron_idx])

            if not seqs_by_neuron:
                continue

            D_ffn = max(seqs_by_neuron.keys()) + 1
            r_arr = np.zeros(D_ffn, dtype=np.float64)

            for neuron_idx, seqs in seqs_by_neuron.items():
                seqs_np = np.stack(seqs, axis=0)  # (N_ref, T_i)
                r_arr[neuron_idx] = repetitiveness_score(seqs_np)

            r_scores[layer_idx] = r_arr

        return r_scores

    def _aggregate_d(
        self,
        sc_scores: Dict[int, np.ndarray],
        r_scores: Dict[int, np.ndarray],
        layer_indices: List[int],
    ) -> Dict[int, np.ndarray]:
        """
        Compute final Determinism Score D^i per neuron.

        D^i = λ1*S^i + λ2*C^i + λ3*R^i

        The sc_scores already hold mean (0.5*S + 0.5*C); we re-split using λ.
        For simplicity we treat sc as a combined proxy:
          D^i ≈ (λ1+λ2)*sc_mean + λ3*R^i
        """
        d_scores: Dict[int, np.ndarray] = {}
        for layer_idx in layer_indices:
            if layer_idx not in sc_scores:
                continue
            sc = sc_scores[layer_idx]
            r = r_scores.get(layer_idx, np.zeros_like(sc))

            # Ensure dimension alignment
            n = min(len(sc), len(r)) if len(r) > 0 else len(sc)
            sc = sc[:n]
            r_aligned = r[:n] if len(r) > 0 else np.zeros(n)

            d_scores[layer_idx] = (
                (self.lambda1 + self.lambda2) * sc
                + self.lambda3 * r_aligned
            )
        return d_scores

    def _select_top_k(
        self,
        member_d: Dict[int, np.ndarray],
        nonmember_d: Dict[int, np.ndarray],
        layer_indices: List[int],
    ) -> List[Tuple[int, int]]:
        """
        Compute M^i = E[D|member] − E[D|non-member] and return Top-K (layer, neuron) pairs.
        """
        candidates: List[Tuple[float, int, int]] = []  # (M_i, layer, neuron)

        for layer_idx in layer_indices:
            if layer_idx not in member_d:
                continue
            mem_d = member_d[layer_idx]
            non_d = nonmember_d.get(layer_idx, np.zeros_like(mem_d))

            n = min(len(mem_d), len(non_d))
            diff = mem_d[:n] - non_d[:n]

            for neuron_idx, m_score in enumerate(diff):
                candidates.append((float(m_score), layer_idx, neuron_idx))

        # Rank descending by M^i
        candidates.sort(key=lambda x: x[0], reverse=True)
        top_k_actual = min(self.top_k, len(candidates))

        return [(layer_idx, neuron_idx)
                for _, layer_idx, neuron_idx in candidates[:top_k_actual]]

    # ------------------------------------------------------------------
    # Vectorised helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _batch_smoothness(H: np.ndarray) -> np.ndarray:
        """
        Vectorised temporal smoothness for all neurons in a layer.

        Parameters
        ----------
        H : (D_ffn, T) activation matrix

        Returns
        -------
        s_vals : (D_ffn,) smoothness scores
        """
        eps = 1e-12
        norm_l1 = np.sum(np.abs(H), axis=1) + eps  # (D_ffn,)

        # First-order variation
        v1 = np.sum(np.abs(np.diff(H, axis=1)), axis=1) / norm_l1  # (D_ffn,)
        s1 = 1.0 / (1.0 + v1)

        if H.shape[1] < 3:
            return s1

        # Second-order variation
        v2 = np.sum(np.abs(H[:, 2:] - 2 * H[:, 1:-1] + H[:, :-2]), axis=1) / norm_l1
        s2 = 1.0 / (1.0 + v2)

        return (s1 + s2) / 2.0

    @staticmethod
    def _batch_consistency(H: np.ndarray, confidence: np.ndarray) -> np.ndarray:
        """
        Vectorised prediction consistency for all neurons in a layer.

        Parameters
        ----------
        H          : (D_ffn, T) activation matrix
        confidence : (T_c,) confidence sequence (may differ by 1 from T)

        Returns
        -------
        c_vals : (D_ffn,) consistency scores
        """
        T = H.shape[1]
        T_c = len(confidence)
        min_len = min(T, T_c)
        if min_len < 3:
            return np.zeros(H.shape[0])

        H_aligned = H[:, :min_len]            # (D_ffn, min_len)
        c = confidence[:min_len]              # (min_len,)

        # Pearson correlation per neuron (vectorised)
        H_c = H_aligned - H_aligned.mean(axis=1, keepdims=True)
        c_c = c - c.mean()

        num = np.dot(H_c, c_c)               # (D_ffn,)
        denom_h = np.sqrt(np.sum(H_c ** 2, axis=1)) + 1e-12   # (D_ffn,)
        denom_c = np.sqrt(np.sum(c_c ** 2)) + 1e-12
        corr = np.abs(num / (denom_h * denom_c))               # (D_ffn,)

        # Inverse coefficient of variation
        mu = np.mean(np.abs(H_aligned), axis=1)
        std = np.std(H_aligned, axis=1) + 1e-12
        cv_inv_raw = mu / std
        c_stab = 1.0 / (1.0 + np.exp(-0.5 * (cv_inv_raw - 2.0)))

        return (corr + c_stab) / 2.0
