"""
Stage 2: Memory Neuron Localization via Recall-Creation Continuum.
"""

import logging
from typing import List, Optional, Tuple

import numpy as np
import torch

from utils import compute_entropy, compute_token_log_probs

logger = logging.getLogger(__name__)


@torch.no_grad()
def compute_verbatim_memorization_score(
    model,
    tokenizer,
    text: str,
    device: torch.device,
    max_length: int = 512,
) -> float:
    """Compute the verbatim memorization score vm(s) for a candidate sequence."""
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = enc["input_ids"].squeeze(0)
    T = input_ids.shape[0]
    if T < 6:
        return 0.0

    mid = T // 2
    prefix = input_ids[:mid].unsqueeze(0).to(device)
    truth_suffix = input_ids[mid:]

    generated = model.generate(
        prefix,
        max_new_tokens=T - mid,
        do_sample=False,
        num_beams=1,
        pad_token_id=tokenizer.pad_token_id,
    )
    gen_suffix = generated[0, mid:]

    min_len = min(len(gen_suffix), len(truth_suffix))
    if min_len == 0:
        return 0.0
    matches = (gen_suffix[:min_len].cpu() == truth_suffix[:min_len]).float()
    return matches.mean().item()


@torch.no_grad()
def compute_sequence_confidence(
    model,
    tokenizer,
    text: str,
    device: torch.device,
    max_length: int = 512,
) -> float:
    """Compute mean token log-probability conf_M(s) for pre-filtering."""
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = enc["input_ids"].to(device)
    if input_ids.shape[1] < 2:
        return -float("inf")
    log_probs = compute_token_log_probs(model, input_ids)
    return log_probs.mean().item()


def select_recall_exemplars(
    model,
    tokenizer,
    candidates: List[str],
    k: int = 1000,
    top_k_prefilter: int = 2000,
    device: torch.device = torch.device("cuda"),
    max_length: int = 512,
) -> List[str]:
    """Select recall exemplar set M via prefix-completion memorization test."""
    logger.info("Selecting recall exemplars: pre-filter %d, final %d", top_k_prefilter, k)

    conf_scores = []
    for i, text in enumerate(candidates):
        conf = compute_sequence_confidence(model, tokenizer, text, device, max_length)
        conf_scores.append((conf, i))
        if (i + 1) % 500 == 0:
            logger.info("  Pre-filter: %d/%d", i + 1, len(candidates))

    conf_scores.sort(key=lambda x: x[0], reverse=True)
    prefiltered_indices = [idx for _, idx in conf_scores[: min(top_k_prefilter, len(conf_scores))]]

    vm_scores = []
    for rank, idx in enumerate(prefiltered_indices):
        vm = compute_verbatim_memorization_score(model, tokenizer, candidates[idx], device, max_length)
        vm_scores.append((vm, idx))
        if (rank + 1) % 200 == 0:
            logger.info("  VM scoring: %d/%d", rank + 1, len(prefiltered_indices))

    vm_scores.sort(key=lambda x: x[0], reverse=True)
    recall_indices = [idx for _, idx in vm_scores[: min(k, len(vm_scores))]]
    return [candidates[i] for i in recall_indices]


@torch.no_grad()
def compute_nonfamiliarity_score(
    model,
    tokenizer,
    text: str,
    device: torch.device,
    entropy_stats: Tuple[float, float],
    conf_stats: Tuple[float, float],
    max_length: int = 512,
) -> float:
    """Compute phi = z_entropy - z_confidence."""
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = enc["input_ids"].to(device)
    if input_ids.shape[1] < 2:
        return -float("inf")

    H = compute_entropy(model, input_ids).item()
    conf = compute_token_log_probs(model, input_ids).mean().item()

    mu_H, sigma_H = entropy_stats
    mu_c, sigma_c = conf_stats

    sigma_H = max(sigma_H, 1e-8)
    sigma_c = max(sigma_c, 1e-8)

    z_H = (H - mu_H) / sigma_H
    z_c = (conf - mu_c) / sigma_c
    return z_H - z_c


def select_creation_exemplars(
    model,
    tokenizer,
    candidates: List[str],
    l: int = 1000,
    device: torch.device = torch.device("cuda"),
    max_length: int = 512,
) -> List[str]:
    """Select creation exemplar set N via dual-constraint non-familiarity scoring."""
    logger.info("Selecting creation exemplars: %d from %d candidates", l, len(candidates))

    entropies, confidences = [], []
    for i, text in enumerate(candidates):
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
        input_ids = enc["input_ids"].to(device)
        if input_ids.shape[1] < 2:
            entropies.append(0.0)
            confidences.append(0.0)
            continue
        H = compute_entropy(model, input_ids).item()
        conf = compute_token_log_probs(model, input_ids).mean().item()
        entropies.append(H)
        confidences.append(conf)
        if (i + 1) % 500 == 0:
            logger.info("  Stats pass: %d/%d", i + 1, len(candidates))

    ent_arr = np.asarray(entropies, dtype=float)
    conf_arr = np.asarray(confidences, dtype=float)
    mu_H, sigma_H = float(ent_arr.mean()), float(ent_arr.std())
    mu_c, sigma_c = float(conf_arr.mean()), float(conf_arr.std())
    sigma_H = max(sigma_H, 1e-8)
    sigma_c = max(sigma_c, 1e-8)

    phi_scores = []
    for i in range(len(candidates)):
        z_H = (entropies[i] - mu_H) / sigma_H
        z_c = (confidences[i] - mu_c) / sigma_c
        phi_scores.append((z_H - z_c, i))

    phi_scores.sort(key=lambda x: x[0], reverse=True)
    creation_indices = [idx for _, idx in phi_scores[: min(l, len(phi_scores))]]
    return [candidates[i] for i in creation_indices]


class RecallCreationContinuum:
    """Geometric framework for memory neuron localization in flattened space."""

    def __init__(self):
        self.c_M: Optional[torch.Tensor] = None
        self.c_N: Optional[torch.Tensor] = None
        self.d_hat: Optional[torch.Tensor] = None
        self.theta_mem: Optional[torch.Tensor] = None
        self.K: int = 0

        self.c_M_mem: Optional[torch.Tensor] = None
        self.c_N_mem: Optional[torch.Tensor] = None
        self.d_hat_mem: Optional[torch.Tensor] = None
        self.D_mem: float = 0.0

        self.layer_indices: Optional[List[int]] = None
        self.hidden_dim: Optional[int] = None
        self.embedding_dim: Optional[int] = None

    def build(
        self,
        recall_embeddings: torch.Tensor,
        creation_embeddings: torch.Tensor,
        K: int = 4096,
        layer_indices: Optional[List[int]] = None,
        hidden_dim: Optional[int] = None,
    ):
        d = int(recall_embeddings.shape[1])
        if creation_embeddings.shape[1] != d:
            raise ValueError("Recall and creation embeddings must have the same dimension.")

        if K <= 0:
            raise ValueError("K must be positive.")
        if K >= d:
            new_k = max(1, d // 2)
            logger.warning("K=%d is not sparse in embedding dim %d; reducing to %d.", K, d, new_k)
            K = new_k
        self.K = int(K)

        self.layer_indices = list(layer_indices) if layer_indices is not None else None
        self.hidden_dim = int(hidden_dim) if hidden_dim is not None else None
        self.embedding_dim = d

        self.c_M = recall_embeddings.mean(dim=0)
        self.c_N = creation_embeddings.mean(dim=0)

        d_vec = self.c_N - self.c_M
        d_norm = torch.norm(d_vec)
        if d_norm < 1e-10:
            raise ValueError("Recall and creation prototypes are identical")
        self.d_hat = d_vec / d_norm

        abs_d = torch.abs(self.d_hat)
        _, top_indices = torch.topk(abs_d, self.K)
        self.theta_mem = top_indices.sort().values

        logger.info("Selected %d memory-bearing coordinates from %d dimensions", self.K, d)

        self.c_M_mem = self.c_M[self.theta_mem]
        self.c_N_mem = self.c_N[self.theta_mem]
        d_mem = self.c_N_mem - self.c_M_mem
        self.D_mem = torch.norm(d_mem).item()
        if self.D_mem < 1e-10:
            raise ValueError("Subspace prototypes are identical")
        self.d_hat_mem = d_mem / self.D_mem

    def project_to_memory_subspace(self, e_x: torch.Tensor) -> torch.Tensor:
        if self.theta_mem is None:
            raise RuntimeError("Continuum has not been built yet.")
        if e_x.dim() == 1:
            return e_x[self.theta_mem]
        return e_x[:, self.theta_mem]

    def flattened_index_to_coordinate(self, idx: int) -> Tuple[int, int]:
        if self.hidden_dim is None:
            raise ValueError("hidden_dim metadata is unavailable.")
        layer_pos = int(idx) // self.hidden_dim
        neuron_idx = int(idx) % self.hidden_dim
        if self.layer_indices is None:
            return layer_pos, neuron_idx
        return self.layer_indices[layer_pos], neuron_idx

    def memory_coordinates(self) -> List[Tuple[int, int]]:
        if self.theta_mem is None:
            return []
        return [self.flattened_index_to_coordinate(int(i)) for i in self.theta_mem.tolist()]

    def save(self, path: str):
        state = {
            "c_M": self.c_M,
            "c_N": self.c_N,
            "d_hat": self.d_hat,
            "theta_mem": self.theta_mem,
            "K": self.K,
            "c_M_mem": self.c_M_mem,
            "c_N_mem": self.c_N_mem,
            "d_hat_mem": self.d_hat_mem,
            "D_mem": self.D_mem,
            "layer_indices": self.layer_indices,
            "hidden_dim": self.hidden_dim,
            "embedding_dim": self.embedding_dim,
        }
        torch.save(state, path)
        logger.info("Continuum saved to %s", path)

    def load(self, path: str):
        state = torch.load(path, map_location="cpu")
        for key, val in state.items():
            setattr(self, key, val)
        logger.info("Continuum loaded from %s", path)
