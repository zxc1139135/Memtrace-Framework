from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor


def content_basis(token_embeddings: Tensor, beta: float = 0.90) -> Tensor:
    if token_embeddings.ndim != 2:
        raise ValueError("token_embeddings must have shape [tokens, hidden].")
    if not 0.0 < beta <= 1.0:
        raise ValueError("beta must be in (0, 1].")

    centered = token_embeddings.float() - token_embeddings.float().mean(dim=0, keepdim=True)
    if centered.shape[0] < 2 or torch.count_nonzero(centered) == 0:
        return centered.new_zeros((centered.shape[1], 0))

    _, singular_values, right_vectors_h = torch.linalg.svd(centered, full_matrices=False)
    energy = singular_values.square()
    total = energy.sum()
    if total <= 0:
        return centered.new_zeros((centered.shape[1], 0))
    cumulative = torch.cumsum(energy / total, dim=0)
    rank = int(torch.searchsorted(cumulative, torch.tensor(beta, device=cumulative.device)).item()) + 1
    return right_vectors_h[:rank].transpose(0, 1).contiguous()


def project_content(activations: Tensor, basis: Tensor) -> Tensor:
    """Remove activation components aligned with the token-content basis."""
    values = activations.float()
    if basis.numel() == 0:
        return values
    return values - (values @ basis) @ basis.transpose(0, 1)


def normalized_first_variation(activations: Tensor, eps: float = 1e-6) -> Tensor:
    """Compute normalized token-to-token variation for one layer."""
    if activations.ndim != 2:
        raise ValueError("activations must have shape [tokens, hidden].")
    denominator = activations.abs().sum(dim=0) + eps
    if activations.shape[0] < 2:
        return torch.zeros_like(denominator)
    numerator = torch.diff(activations, dim=0).abs().sum(dim=0)
    return numerator / denominator


def trajectory_embedding(
    layer_outputs: Sequence[Tensor],
    token_embeddings: Tensor,
    beta: float = 0.90,
    eps: float = 1e-6,
) -> Tensor:
    """Encode all layer-coordinate trajectories into one flat vector."""
    if not layer_outputs:
        raise ValueError("At least one layer output is required.")
    basis = content_basis(token_embeddings, beta=beta)
    encoded = []
    expected_shape = token_embeddings.shape
    for layer in layer_outputs:
        if layer.shape != expected_shape:
            raise ValueError("All layer outputs must match the embedding shape.")
        projected = project_content(layer, basis)
        encoded.append(normalized_first_variation(projected, eps=eps))
    return torch.cat(encoded, dim=0).float()
