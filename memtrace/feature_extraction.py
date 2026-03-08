"""
Stage 3 (Feature Extraction): Heterogeneous Trajectory Feature Space.

Constructs four orthogonal feature groups from the identified memory parameters:

  F_det   – Intrinsic Determinism : mean S, C, R over memory neurons
  F_sim   – Extrinsic Similarity  : contrastive proximity to member/non-member prototypes
  F_eff   – Computational Efficiency : attention entropy proxy
  F_fluent– Generation Fluency    : mean log-probability + inter-layer consistency

The concatenated vector is fed to the logistic regression MIA classifier.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from memtrace.memory_identification import (
    MemoryParameterIdentifier,
    temporal_smoothness,
    prediction_consistency,
)
from utils.dtw_utils import dtw_distance

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    Extracts the four-dimensional heterogeneous feature vector for a sample.

    Parameters
    ----------
    model           : target LLM
    tokenizer       : corresponding tokenizer
    memory_params   : list of (layer_idx, neuron_idx) from Stage 2
    member_proto    : mean activation trajectory (per memory neuron) for members
    nonmember_proto : mean activation trajectory for non-members
    device          : torch device
    max_length      : maximum token sequence length
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        memory_params: List[Tuple[int, int]],
        member_proto: Optional[Dict[int, np.ndarray]] = None,
        nonmember_proto: Optional[Dict[int, np.ndarray]] = None,
        device: torch.device = torch.device("cpu"),
        max_length: int = 256,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.memory_params = memory_params
        self.member_proto = member_proto or {}
        self.nonmember_proto = nonmember_proto or {}
        self.device = device
        self.max_length = max_length

        # Pre-group memory params by layer for efficient lookup
        self._params_by_layer: Dict[int, List[int]] = {}
        for layer_idx, neuron_idx in memory_params:
            self._params_by_layer.setdefault(layer_idx, []).append(neuron_idx)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(
        self,
        trajectories: Dict[int, np.ndarray],
        confidence: np.ndarray,
        log_probs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Build the concatenated feature vector for one sample.

        Parameters
        ----------
        trajectories : layer_idx -> (D_ffn, T) activation matrix
        confidence   : (T,) per-step prediction confidence
        log_probs    : (T,) per-step log-probability (optional; used for F_fluent)

        Returns
        -------
        feature_vec : 1-D numpy array (concatenation of F_det, F_sim, F_eff, F_fluent)
        """
        f_det = self._compute_f_det(trajectories, confidence)
        f_sim = self._compute_f_sim(trajectories)
        f_eff = self._compute_f_eff(trajectories)
        f_fluent = self._compute_f_fluent(confidence, log_probs)
        return np.concatenate([f_det, f_sim, f_eff, f_fluent])

    # ------------------------------------------------------------------
    # Feature Group 1 – Intrinsic Determinism (F_det)
    # ------------------------------------------------------------------

    def _compute_f_det(
        self,
        trajectories: Dict[int, np.ndarray],
        confidence: np.ndarray,
    ) -> np.ndarray:
        """
        Compute mean S, C over all memory neurons restricted to identified
        memory parameter set Θ_mem.

        Returns a 3-element vector [mean_S, mean_C, combined_D].
        """
        s_list, c_list = [], []

        for layer_idx, neuron_list in self._params_by_layer.items():
            if layer_idx not in trajectories:
                continue
            H = trajectories[layer_idx]   # (D_ffn, T)
            D_ffn = H.shape[0]

            conf_np = (confidence.numpy()
                       if hasattr(confidence, "numpy")
                       else np.array(confidence))

            for n_idx in neuron_list:
                if n_idx >= D_ffn:
                    continue
                a = H[n_idx]
                s_list.append(temporal_smoothness(a))
                c_list.append(prediction_consistency(a, conf_np))

        mean_s = float(np.mean(s_list)) if s_list else 0.0
        mean_c = float(np.mean(c_list)) if c_list else 0.0
        combined = 0.5 * mean_s + 0.5 * mean_c

        return np.array([mean_s, mean_c, combined], dtype=np.float32)

    # ------------------------------------------------------------------
    # Feature Group 2 – Extrinsic Similarity (F_sim)
    # ------------------------------------------------------------------

    def _compute_f_sim(
        self,
        trajectories: Dict[int, np.ndarray],
    ) -> np.ndarray:
        """
        Compute contrastive proximity of the target trajectory against
        the mean member and non-member prototypes.

        Returns a 2-element vector [sim_to_member, sim_to_nonmember].
        """
        if not self.member_proto and not self.nonmember_proto:
            return np.zeros(2, dtype=np.float32)

        def _mean_dtw_to_proto(proto: Dict[int, np.ndarray]) -> float:
            distances = []
            for layer_idx, neuron_list in self._params_by_layer.items():
                if layer_idx not in trajectories or layer_idx not in proto:
                    continue
                H = trajectories[layer_idx]
                P = proto[layer_idx]
                D_ffn = min(H.shape[0], P.shape[0])
                for n_idx in neuron_list:
                    if n_idx >= D_ffn:
                        continue
                    d = dtw_distance(H[n_idx], P[n_idx])
                    distances.append(np.exp(-d))
            return float(np.mean(distances)) if distances else 0.0

        sim_mem = _mean_dtw_to_proto(self.member_proto)
        sim_non = _mean_dtw_to_proto(self.nonmember_proto)

        return np.array([sim_mem, sim_non], dtype=np.float32)

    # ------------------------------------------------------------------
    # Feature Group 3 – Computational Efficiency (F_eff)
    # ------------------------------------------------------------------

    def _compute_f_eff(
        self,
        trajectories: Dict[int, np.ndarray],
    ) -> np.ndarray:
        """
        Proxy for information-retrieval certainty via activation energy
        concentration over memory neurons.

        Memorised data triggers focused, high-amplitude activations; novel
        data spreads energy more broadly (higher entropy).

        Returns a 2-element vector [mean_energy, energy_entropy_inv].
        """
        energies = []
        for layer_idx, neuron_list in self._params_by_layer.items():
            if layer_idx not in trajectories:
                continue
            H = trajectories[layer_idx]
            D_ffn = H.shape[0]
            for n_idx in neuron_list:
                if n_idx >= D_ffn:
                    continue
                energies.append(float(np.mean(H[n_idx] ** 2)))

        if not energies:
            return np.zeros(2, dtype=np.float32)

        energies_arr = np.array(energies)
        mean_energy = float(np.mean(energies_arr))

        # Normalised energy distribution → entropy
        total = np.sum(np.abs(energies_arr)) + 1e-12
        p = np.abs(energies_arr) / total
        entropy = -np.sum(p * np.log(p + 1e-12))
        # Invert entropy: lower entropy = more concentrated = more memory-like
        entropy_inv = float(1.0 / (1.0 + entropy))

        return np.array([mean_energy, entropy_inv], dtype=np.float32)

    # ------------------------------------------------------------------
    # Feature Group 4 – Generation Fluency (F_fluent)
    # ------------------------------------------------------------------

    def _compute_f_fluent(
        self,
        confidence: np.ndarray,
        log_probs: Optional[np.ndarray],
    ) -> np.ndarray:
        """
        Assesses macroscopic generation confidence and inter-layer consistency.

        Returns a 3-element vector:
          [mean_confidence, mean_log_prob (or fallback), confidence_smoothness]
        """
        conf_np = (confidence.numpy()
                   if hasattr(confidence, "numpy")
                   else np.array(confidence, dtype=np.float64))

        mean_conf = float(np.mean(conf_np)) if len(conf_np) > 0 else 0.0

        if log_probs is not None and len(log_probs) > 0:
            mean_lp = float(np.mean(log_probs))
        else:
            # Approximate log-prob from confidence
            mean_lp = float(np.mean(np.log(conf_np + 1e-12))) if len(conf_np) > 0 else 0.0

        # Smoothness of confidence sequence (as a fluency proxy)
        if len(conf_np) >= 3:
            conf_smooth = temporal_smoothness(conf_np)
        else:
            conf_smooth = 0.0

        return np.array([mean_conf, mean_lp, conf_smooth], dtype=np.float32)

    # ------------------------------------------------------------------
    # Prototype construction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def build_prototype(
        trajectories_list: List[Dict[int, np.ndarray]],
        params_by_layer: Dict[int, List[int]],
    ) -> Dict[int, np.ndarray]:
        """
        Build a mean activation prototype from a list of trajectory dicts.

        Returns
        -------
        proto : layer_idx -> mean activation array (D_ffn, T_min)
        """
        accum: Dict[int, List[np.ndarray]] = {}
        for traj_dict in trajectories_list:
            for layer_idx in params_by_layer:
                if layer_idx not in traj_dict:
                    continue
                accum.setdefault(layer_idx, []).append(traj_dict[layer_idx])

        proto = {}
        for layer_idx, mats in accum.items():
            min_T = min(m.shape[1] for m in mats)
            clipped = np.stack([m[:, :min_T] for m in mats], axis=0)  # (N, D, T)
            proto[layer_idx] = np.mean(clipped, axis=0)  # (D, T)
        return proto
