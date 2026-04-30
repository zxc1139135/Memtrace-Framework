"""
Defense strategies against MemTrace.

After the Stage 1 repair, memory coordinates live in flattened (layer,
FFN-neuron) space, and those neurons are defined after the FFN non-linearity.
The defenses below therefore target the first FFN expansion branch so that the
perturbation acts on the same d_ff coordinates used by MemTrace.
"""

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from config import ModelConfig
from continuum import RecallCreationContinuum
from models import build_ffn_layer_specs, get_intermediate_ffn_layers

logger = logging.getLogger(__name__)


def _resolve_target_specs(
    model: nn.Module,
    model_cfg: ModelConfig,
    layer_indices: Optional[Sequence[int]] = None,
):
    indices = list(layer_indices) if layer_indices is not None else get_intermediate_ffn_layers(model_cfg)
    return build_ffn_layer_specs(model, indices)


def _continuum_layer_to_local_indices(continuum: RecallCreationContinuum) -> Dict[int, np.ndarray]:
    coords = continuum.memory_coordinates()
    by_layer: Dict[int, List[int]] = {}
    for layer_idx, neuron_idx in coords:
        by_layer.setdefault(layer_idx, []).append(neuron_idx)
    return {layer_idx: np.asarray(sorted(set(indices)), dtype=int) for layer_idx, indices in by_layer.items()}


class TargetedActivationPerturbation:
    """Inject Gaussian noise into memory-bearing FFN neurons during inference."""

    def __init__(
        self,
        model: nn.Module,
        model_cfg: ModelConfig,
        continuum: RecallCreationContinuum,
        noise_scale: float = 0.1,
        layer_indices: Optional[Sequence[int]] = None,
        global_mode: bool = False,
    ):
        self.model = model
        self.model_cfg = model_cfg
        self.noise_scale = noise_scale
        self.layer_indices = list(layer_indices) if layer_indices is not None else None
        self.global_mode = global_mode
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        self._indices_by_layer = _continuum_layer_to_local_indices(continuum)

        if continuum.theta_mem is None:
            raise ValueError("Continuum must be built before applying defenses.")

    def _make_hook(self, layer_idx: int):
        layer_local = self._indices_by_layer.get(layer_idx, np.asarray([], dtype=int))
        sigma = self.noise_scale
        global_mode = self.global_mode

        def hook_fn(module, inputs, output):
            if self.model.training:
                return output
            if isinstance(output, tuple):
                output = output[0]
            noise = torch.randn_like(output) * sigma
            if global_mode:
                return output + noise
            if layer_local.size == 0:
                return output
            mask = torch.zeros_like(output)
            mask[..., layer_local] = 1.0
            return output + noise * mask

        return hook_fn

    def apply(self):
        specs = _resolve_target_specs(self.model, self.model_cfg, self.layer_indices)
        for spec in specs:
            if spec.arch == "llama":
                target_modules = (spec.layer_module.mlp.gate_proj,)
            else:
                target_modules = (spec.capture_modules[0],)
            for target in target_modules:
                self._hooks.append(target.register_forward_hook(self._make_hook(spec.layer_idx)))
        logger.info(
            "Applied %s activation perturbation (sigma=%.4f)",
            "global" if self.global_mode else "targeted",
            self.noise_scale,
        )

    def remove(self):
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()


class MemoryNeuronPruning:
    """Zero out a chosen subset of memory-neuron activations."""

    def __init__(
        self,
        model: nn.Module,
        model_cfg: ModelConfig,
        continuum: RecallCreationContinuum,
        num_prune: Optional[int] = None,
        layer_indices: Optional[Sequence[int]] = None,
        random_mode: bool = False,
        seed: int = 42,
    ):
        self.model = model
        self.model_cfg = model_cfg
        self.layer_indices = list(layer_indices) if layer_indices is not None else None
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []

        if random_mode:
            rng = np.random.default_rng(seed)
            target_layers = self.layer_indices or get_intermediate_ffn_layers(model_cfg)
            n_prune = int(num_prune or max(1, model_cfg.ffn_dim // 8))
            self.prune_by_layer = {
                layer_idx: np.sort(rng.choice(model_cfg.ffn_dim, size=min(n_prune, model_cfg.ffn_dim), replace=False))
                for layer_idx in target_layers
            }
        else:
            if continuum.theta_mem is None:
                raise ValueError("Continuum must be built before pruning.")
            coords = continuum.memory_coordinates()
            if num_prune is not None:
                coords = coords[: int(num_prune)]
            prune_by_layer: Dict[int, List[int]] = {}
            for layer_idx, neuron_idx in coords:
                prune_by_layer.setdefault(layer_idx, []).append(neuron_idx)
            self.prune_by_layer = {k: np.asarray(sorted(set(v)), dtype=int) for k, v in prune_by_layer.items()}

    def _make_hook(self, layer_idx: int):
        prune_idx = self.prune_by_layer.get(layer_idx, np.asarray([], dtype=int))

        def hook_fn(module, inputs, output):
            if prune_idx.size == 0:
                return output
            if isinstance(output, tuple):
                output = output[0]
            output = output.clone()
            output[..., prune_idx] = 0.0
            return output

        return hook_fn

    def apply(self):
        specs = _resolve_target_specs(self.model, self.model_cfg, self.layer_indices)
        for spec in specs:
            if spec.arch == "llama":
                target_modules = (spec.layer_module.mlp.gate_proj,)
            else:
                target_modules = (spec.capture_modules[0],)
            for target in target_modules:
                self._hooks.append(target.register_forward_hook(self._make_hook(spec.layer_idx)))
        logger.info("Applied memory-neuron pruning across %d layers", len(self.prune_by_layer))

    def remove(self):
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
