"""
Stage 3: Membership Inference via Projection Score.
"""

import logging
from typing import Tuple

import torch

from continuum import RecallCreationContinuum

logger = logging.getLogger(__name__)


def compute_projection_score(
    e_x_mem: torch.Tensor,
    continuum: RecallCreationContinuum,
) -> torch.Tensor:
    """Compute the raw projection score rho_x."""
    centered = e_x_mem - continuum.c_M_mem
    if centered.dim() == 1:
        return torch.dot(centered, continuum.d_hat_mem)
    return (centered * continuum.d_hat_mem.unsqueeze(0)).sum(dim=-1)


def compute_membership_score(
    e_x_mem: torch.Tensor,
    continuum: RecallCreationContinuum,
    clamp: bool = True,
) -> torch.Tensor:
    """Compute the normalized membership score epsilon_x."""
    rho = compute_projection_score(e_x_mem, continuum)
    D = max(float(continuum.D_mem), 1e-8)
    epsilon = 1.0 - rho / D
    return torch.clamp(epsilon, 0.0, 1.0) if clamp else epsilon


def predict_membership(
    scores: torch.Tensor,
    threshold: float = 0.5,
) -> torch.Tensor:
    """Binary membership prediction from scores."""
    return (scores >= threshold).long()


class MembershipScorer:
    """End-to-end scorer: takes trajectory embeddings and produces scores."""

    def __init__(
        self,
        continuum: RecallCreationContinuum,
        threshold: float = 0.5,
        clamp_for_predictions: bool = True,
        clamp_for_evaluation: bool = True,
    ):
        self.continuum = continuum
        self.threshold = threshold
        self.clamp_for_predictions = clamp_for_predictions
        self.clamp_for_evaluation = clamp_for_evaluation

    def raw_score(self, embeddings: torch.Tensor) -> torch.Tensor:
        e_mem = self.continuum.project_to_memory_subspace(embeddings)
        return compute_membership_score(e_mem, self.continuum, clamp=False)

    def score(self, embeddings: torch.Tensor) -> torch.Tensor:
        e_mem = self.continuum.project_to_memory_subspace(embeddings)
        return compute_membership_score(e_mem, self.continuum, clamp=self.clamp_for_evaluation)

    def score_for_prediction(self, embeddings: torch.Tensor) -> torch.Tensor:
        e_mem = self.continuum.project_to_memory_subspace(embeddings)
        return compute_membership_score(e_mem, self.continuum, clamp=self.clamp_for_predictions)

    def predict(self, embeddings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        eval_scores = self.score(embeddings)
        pred_scores = self.score_for_prediction(embeddings)
        preds = predict_membership(pred_scores, self.threshold)
        return eval_scores, preds
