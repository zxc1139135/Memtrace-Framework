"""
Stage 1: Generation-based Activation Trajectory Acquisition.

Records FFN activations from intermediate layers during autoregressive
generation. Only the middle third of the network (layers ⌊L/3⌋ to ⌊2L/3⌋)
is captured to reduce storage overhead while retaining the signal-rich
knowledge-retrieval region.
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import PreTrainedModel, PreTrainedTokenizer


# ---------------------------------------------------------------------------
# Architecture-aware hook targets
# ---------------------------------------------------------------------------

def _get_ffn_module(model: PreTrainedModel, layer_idx: int, ffn_type: str) -> nn.Module:
    """Return the FFN sub-module for a given layer index and model family."""
    if ffn_type == "gpt2":
        # GPT-2: transformer.h[i].mlp
        return model.transformer.h[layer_idx].mlp
    elif ffn_type == "neox":
        # Pythia / GPT-NeoX: gpt_neox.layers[i].mlp
        return model.gpt_neox.layers[layer_idx].mlp
    elif ffn_type == "llama":
        # LLaMA (SwiGLU): model.layers[i].mlp
        return model.model.layers[layer_idx].mlp
    elif ffn_type == "opt":
        # OPT: model.decoder.layers[i].fc2 (post-activation projection)
        return model.model.decoder.layers[layer_idx].fc1  # captures activated hidden
    else:
        raise ValueError(f"Unsupported ffn_type: {ffn_type}")


def _select_intermediate_layers(num_layers: int) -> List[int]:
    """
    Return the list of intermediate layer indices: [⌊L/3⌋, ..., ⌊2L/3⌋].
    These layers concentrate semantic knowledge and memorisation signals.
    """
    low = math.floor(num_layers / 3)
    high = math.floor(2 * num_layers / 3)
    return list(range(low, high + 1))


# ---------------------------------------------------------------------------
# Core acquisition class
# ---------------------------------------------------------------------------

class TrajectoryAcquisition:
    """
    Captures FFN activation trajectories for a text sample during
    token-by-token autoregressive generation.

    Attributes
    ----------
    model       : the target LLM
    tokenizer   : corresponding tokenizer
    ffn_type    : architecture family identifier ('gpt2', 'neox', 'llama', 'opt')
    num_layers  : total number of transformer layers
    device      : torch device
    target_layers : intermediate layer indices selected for recording
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        ffn_type: str,
        num_layers: int,
        device: torch.device,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.ffn_type = ffn_type
        self.num_layers = num_layers
        self.device = device
        self.target_layers = _select_intermediate_layers(num_layers)

        self.model.eval()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @torch.no_grad()
    def acquire(
        self,
        text: str,
        max_length: int = 256,
    ) -> Tuple[Dict[int, torch.Tensor], torch.Tensor]:
        """
        Run a forward pass over `text` and record per-layer FFN activations
        at every token step.

        Parameters
        ----------
        text       : the input text sequence
        max_length : maximum token length (truncated if longer)

        Returns
        -------
        trajectories : dict mapping layer_idx -> tensor of shape (D_ffn, T)
                       where D_ffn is the FFN intermediate dimension and T is
                       sequence length.
        confidences  : tensor of shape (T,) containing per-step prediction
                       confidence P(x_t | x_{<t}) for the ground-truth token.
        """
        encoding = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        input_ids = encoding["input_ids"].to(self.device)   # (1, T)
        T = input_ids.shape[1]

        if T < 2:
            return {}, torch.zeros(0)

        # Storage for hook outputs: layer_idx -> list of (D_ffn,) tensors
        layer_activations: Dict[int, List[torch.Tensor]] = {
            l: [] for l in self.target_layers
        }

        hooks = self._register_hooks(layer_activations)
        confidences = []

        try:
            # Step through each token position; hooks capture activations
            # generated during the forward pass for the full prefix.
            # We run the complete forward pass once (teacher-forcing mode),
            # collecting the logits and hidden states simultaneously.
            outputs = self.model(
                input_ids=input_ids,
                output_hidden_states=False,
                return_dict=True,
            )
            logits = outputs.logits  # (1, T, vocab)

            # Prediction confidence: P(x_t | x_{<t}) for each t ∈ [1, T-1]
            # (ground-truth token at position t is input_ids[0, t])
            probs = torch.softmax(logits[0], dim=-1)   # (T, vocab)
            for t in range(1, T):
                gt_token = input_ids[0, t].item()
                confidences.append(probs[t - 1, gt_token].item())

        finally:
            for h in hooks:
                h.remove()

        # Build trajectory matrices H^(l)(x) ∈ R^{D_ffn × T}
        trajectories: Dict[int, torch.Tensor] = {}
        for layer_idx, act_list in layer_activations.items():
            if not act_list:
                continue
            # act_list[t] has shape (1, T_sub, D_ffn) or (1, D_ffn)
            # Concatenate across the single forward pass
            stacked = torch.cat(act_list, dim=0)   # (T, D_ffn)
            trajectories[layer_idx] = stacked.T.cpu()  # (D_ffn, T)

        confidences_tensor = torch.tensor(confidences, dtype=torch.float32)
        return trajectories, confidences_tensor

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _register_hooks(
        self,
        storage: Dict[int, List[torch.Tensor]],
    ) -> List[torch.utils.hooks.RemovableHandle]:
        """
        Register forward hooks on FFN sub-modules for each target layer.
        The hook captures the output tensor immediately after the non-linear
        transformation (gate × up for SwiGLU, or act(proj) for others).
        """
        hooks = []
        for layer_idx in self.target_layers:
            module = _get_ffn_module(self.model, layer_idx, self.ffn_type)
            hook = self._make_hook(layer_idx, storage)
            hooks.append(module.register_forward_hook(hook))
        return hooks

    @staticmethod
    def _make_hook(
        layer_idx: int,
        storage: Dict[int, List[torch.Tensor]],
    ):
        """Factory that returns a hook closure bound to a specific layer."""
        def hook_fn(module, inputs, output):
            # output shape depends on architecture:
            # GPT-2  : (1, T, D_ffn)  – after GELU-activated projection
            # NeoX   : (1, T, D_ffn)
            # LLaMA  : (1, T, D_ffn)  – gate*up before down-proj
            # OPT    : (1, T, D_ffn)
            if isinstance(output, torch.Tensor):
                # Squeeze batch dim, keep (T, D_ffn)
                act = output.detach().squeeze(0).float()  # (T, D_ffn)
            elif isinstance(output, (tuple, list)):
                act = output[0].detach().squeeze(0).float()
            else:
                return
            storage[layer_idx].append(act)
        return hook_fn
