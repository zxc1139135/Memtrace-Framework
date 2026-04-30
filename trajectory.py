"""
Stage 1: Activation Trajectory Acquisition with Content Denoising.

Implements:
  - Selective layer acquisition (Eq. 2-3)
  - Content subspace denoising in FFN neuron space
  - Activation trajectory encoder E_act (Eq. 8-9)

This version records FFN neuron activations *after* the non-linear
transformation, as required by the paper text and by the user's request.
"""

import logging
from typing import Dict, List, Optional, Tuple

import torch

from config import MemTraceConfig, ModelConfig
from models import FFNActivationHookManager, get_intermediate_ffn_layers

logger = logging.getLogger(__name__)


def compute_content_projector(
    features: torch.Tensor,
    beta: float = 0.90,
) -> Tuple[torch.Tensor, int]:
    """Compute a sample-specific PCA projector from a T x p feature matrix."""
    features = features.float()
    T, p = features.shape

    if T == 0:
        return torch.zeros(p, p, device=features.device), 0

    feat_mean = features.mean(dim=0, keepdim=True)
    centered = features - feat_mean

    _, sigma, Vt = torch.linalg.svd(centered, full_matrices=False)
    sigma_sq = sigma ** 2
    total_var = sigma_sq.sum().item()

    if total_var < 1e-12:
        return torch.zeros(p, p, device=features.device), 0

    cumvar = torch.cumsum(sigma_sq, dim=0)
    r_star = int((cumvar / total_var >= beta).float().argmax().item()) + 1
    r_star = max(1, min(r_star, min(T, p)))

    V_r = Vt[:r_star, :].T
    P_x = V_r @ V_r.T
    return P_x, r_star


def denoise_activation(
    activation: torch.Tensor,
    P_x: torch.Tensor,
) -> torch.Tensor:
    """Apply (I - P_x) to every token-position activation vector."""
    activation = activation.float()
    projector = torch.eye(P_x.shape[0], device=P_x.device, dtype=P_x.dtype) - P_x
    return activation @ projector.T


def encode_trajectory(denoised_activations: Dict[int, torch.Tensor]) -> torch.Tensor:
    """Compute Eq. 8 then flatten all selected layers into one vector."""
    layer_vectors: List[torch.Tensor] = []

    for layer_idx in sorted(denoised_activations.keys()):
        h = denoised_activations[layer_idx]
        if h.shape[0] < 2:
            v = torch.zeros(h.shape[1], device=h.device, dtype=h.dtype)
        else:
            diff = torch.abs(h[1:] - h[:-1])
            v = diff.mean(dim=0)
        layer_vectors.append(v)

    if not layer_vectors:
        raise ValueError("No activation layers were captured.")

    return torch.cat(layer_vectors, dim=0)


class TrajectoryExtractor:
    """Stage 1 pipeline: hook post-nonlinear FFN neurons, denoise, then encode."""

    def __init__(
        self,
        model,
        tokenizer,
        model_cfg: ModelConfig,
        memtrace_cfg: MemTraceConfig,
        device: torch.device = torch.device("cuda"),
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.model_cfg = model_cfg
        self.cfg = memtrace_cfg
        self.device = device
        self.layer_indices = get_intermediate_ffn_layers(model_cfg)
        self.embedding_layer = self.model.get_input_embeddings()
        self.embedding_dim = int(self.embedding_layer.weight.shape[1])
        self.per_layer_dim = int(self.model_cfg.ffn_dim)
        logger.info("Target FFN layers: %s", self.layer_indices)

    @property
    def flattened_dim(self) -> int:
        return len(self.layer_indices) * self.per_layer_dim

    @torch.no_grad()
    def extract_single(
        self,
        text: str,
        max_length: Optional[int] = None,
    ) -> torch.Tensor:
        max_len = max_length or min(self.model_cfg.max_seq_len, self.cfg.finetune_max_len)
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_len,
            padding=False,
        )

        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc.get("attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        else:
            attention_mask = attention_mask.to(self.device)

        T = input_ids.shape[1]
        if T < 3:
            return torch.zeros(self.flattened_dim, device=self.device)

        hook_mgr = FFNActivationHookManager(self.model, self.layer_indices)
        with hook_mgr:
            self.model(input_ids=input_ids, attention_mask=attention_mask)
            raw_acts = hook_mgr.get_activations()
            content_features = hook_mgr.project_captured_inputs_to_ffn_space()

        if not raw_acts:
            raise RuntimeError("No FFN activations were captured. Check model hook paths.")

        if not content_features:
            raise RuntimeError("No layer-specific FFN input features were captured for content denoising.")

        denoised: Dict[int, torch.Tensor] = {}
        for layer_idx, act in raw_acts.items():
            act_2d = act.squeeze(0)
            if act_2d.dim() != 2 or act_2d.shape[1] != self.per_layer_dim:
                raise ValueError(
                    f"Captured activation at layer {layer_idx} has shape {tuple(act_2d.shape)}; "
                    f"expected (T, {self.per_layer_dim})."
                )

            layer_features = content_features.get(layer_idx)
            if layer_features is None:
                raise ValueError(f"Missing content-space features for layer {layer_idx}.")
            P_x, _ = compute_content_projector(layer_features, beta=self.cfg.beta)
            denoised[layer_idx] = denoise_activation(act_2d, P_x)

        return encode_trajectory(denoised)

    @torch.no_grad()
    def extract_batch(
        self,
        texts: List[str],
        max_length: Optional[int] = None,
        show_progress: bool = False,
    ) -> torch.Tensor:
        iterator = texts
        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(texts, desc="Extracting trajectories")
            except ImportError:
                pass

        embeddings = [self.extract_single(text, max_length=max_length) for text in iterator]
        return torch.stack(embeddings, dim=0)
