"""
Model loading utilities with architecture-specific post-nonlinear FFN activation extraction.

Stage 1 in the paper requires recording FFN neuron activations *after* the
non-linear transformation. This module therefore captures activations in FFN
neuron space (d_ff), not the output-projected residual-space representation.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from config import ModelConfig, get_layer_range

logger = logging.getLogger(__name__)


@dataclass
class FFNLayerSpec:
    layer_idx: int
    arch: str
    layer_module: nn.Module
    capture_modules: Tuple[nn.Module, ...]
    per_layer_dim: int


def _get_layer_modules(model) -> List[nn.Module]:
    """Return the list of transformer block modules regardless of architecture."""
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return list(model.gpt_neox.layers)
    if hasattr(model, "model"):
        inner = model.model
        if hasattr(inner, "decoder") and hasattr(inner.decoder, "layers"):
            return list(inner.decoder.layers)
        if hasattr(inner, "layers"):
            return list(inner.layers)
    raise ValueError(f"Unsupported architecture: {type(model)}")


def _infer_arch_and_capture_modules(layer_module: nn.Module) -> Tuple[str, Tuple[nn.Module, ...], int]:
    if hasattr(layer_module, "mlp"):
        mlp = layer_module.mlp
        if hasattr(mlp, "c_fc") and hasattr(mlp, "act"):
            out_dim = int(getattr(mlp.c_fc, "nf", getattr(mlp.c_fc.weight, "shape", [0, 0])[1]))
            return "gpt2", (mlp.c_fc,), out_dim
        if hasattr(mlp, "dense_h_to_4h") and hasattr(mlp, "dense_4h_to_h"):
            out_dim = int(mlp.dense_h_to_4h.weight.shape[0])
            return "gpt_neox", (mlp.dense_h_to_4h,), out_dim
        if hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj") and hasattr(mlp, "down_proj"):
            out_dim = int(mlp.gate_proj.weight.shape[0])
            return "llama", (mlp.gate_proj, mlp.up_proj), out_dim
        raise ValueError(f"Unsupported MLP module layout: {type(mlp)}")

    if hasattr(layer_module, "fc1") and hasattr(layer_module, "fc2"):
        out_dim = int(layer_module.fc1.weight.shape[0])
        return "opt", (layer_module.fc1,), out_dim

    raise ValueError(f"Cannot locate FFN capture modules in: {type(layer_module)}")


def build_ffn_layer_specs(model: nn.Module, layer_indices: List[int]) -> List[FFNLayerSpec]:
    layers = _get_layer_modules(model)
    specs: List[FFNLayerSpec] = []
    for idx in layer_indices:
        if idx >= len(layers):
            logger.warning("Layer %d out of range (%d); skipped", idx, len(layers))
            continue
        layer_module = layers[idx]
        arch, capture_modules, per_layer_dim = _infer_arch_and_capture_modules(layer_module)
        specs.append(
            FFNLayerSpec(
                layer_idx=idx,
                arch=arch,
                layer_module=layer_module,
                capture_modules=capture_modules,
                per_layer_dim=per_layer_dim,
            )
        )
    return specs


def get_embedding_matrix(model) -> torch.Tensor:
    """Extract the token embedding weight matrix W_E (|V| x d)."""
    if hasattr(model, "transformer"):
        return model.transformer.wte.weight.data
    if hasattr(model, "gpt_neox"):
        return model.gpt_neox.embed_in.weight.data
    if hasattr(model, "model"):
        inner = model.model
        if hasattr(inner, "decoder"):
            return inner.decoder.embed_tokens.weight.data
        if hasattr(inner, "embed_tokens"):
            return inner.embed_tokens.weight.data
    raise ValueError(f"Cannot locate embedding matrix in: {type(model)}")


def load_model_and_tokenizer(
    cfg: ModelConfig,
    cache_dir: str = "./cache",
    device: str = "cuda",
) -> Tuple[nn.Module, AutoTokenizer]:
    """Load a pretrained causal LM and tokenizer."""
    logger.info("Loading model: %s (dtype=%s)", cfg.name, cfg.dtype)
    kwargs = {"cache_dir": cache_dir, "trust_remote_code": True}

    if cfg.dtype == "float16":
        kwargs["torch_dtype"] = torch.float16
    elif cfg.dtype == "int8":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif cfg.dtype == "int4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    else:
        kwargs["torch_dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(cfg.name, **kwargs)
    if cfg.dtype in ("float32", "float16"):
        model = model.to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.name,
        cache_dir=cache_dir,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if getattr(model.config, "pad_token_id", None) is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id

    return model, tokenizer


class FFNActivationHookManager:
    """Capture post-nonlinear FFN neuron activations layer-by-layer in d_ff space."""

    def __init__(self, model: nn.Module, layer_indices: List[int]):
        self.model = model
        self.layer_indices = sorted(layer_indices)
        self.specs = build_ffn_layer_specs(model, self.layer_indices)
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        self._activations: Dict[int, torch.Tensor] = {}
        self._buffers: Dict[int, Dict[str, torch.Tensor]] = {}

    def _make_hook(self, spec: FFNLayerSpec, module: nn.Module):
        def hook_fn(mod, inputs, output):
            layer_idx = spec.layer_idx
            buf = self._buffers.setdefault(layer_idx, {})
            if inputs and len(inputs) > 0 and torch.is_tensor(inputs[0]) and "ffn_input" not in buf:
                buf["ffn_input"] = inputs[0].detach()

            if spec.arch == "gpt2":
                mlp = spec.layer_module.mlp
                buf["act"] = mlp.act(output).detach()
            elif spec.arch == "gpt_neox":
                mlp = spec.layer_module.mlp
                act_fn = getattr(mlp, "act", None) or getattr(mlp, "activation_func", None)
                if act_fn is None:
                    raise ValueError("GPT-NeoX MLP missing activation function.")
                buf["act"] = act_fn(output).detach()
            elif spec.arch == "opt":
                act_fn = getattr(spec.layer_module, "activation_fn", None)
                if act_fn is None:
                    raise ValueError("OPT decoder layer missing activation function.")
                buf["act"] = act_fn(output).detach()
            elif spec.arch == "llama":
                mlp = spec.layer_module.mlp
                if mod is mlp.gate_proj:
                    buf["gate"] = mlp.act_fn(output).detach()
                elif mod is mlp.up_proj:
                    buf["up"] = output.detach()
                if "gate" in buf and "up" in buf:
                    buf["act"] = (buf["gate"] * buf["up"]).detach()
            else:
                raise ValueError(f"Unsupported architecture: {spec.arch}")

            if "act" in buf:
                self._activations[layer_idx] = buf["act"]
        return hook_fn

    def register(self) -> None:
        self.remove()
        self._buffers.clear()
        for spec in self.specs:
            for module in spec.capture_modules:
                self._hooks.append(module.register_forward_hook(self._make_hook(spec, module)))
        logger.info("Registered %d post-nonlinear FFN hooks on layers %s", len(self._hooks), self.layer_indices)

    def remove(self) -> None:
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()
        self._activations.clear()
        self._buffers.clear()

    def clear(self) -> None:
        self._activations.clear()
        self._buffers.clear()

    def get_activations(self) -> Dict[int, torch.Tensor]:
        return dict(self._activations)

    def get_activation_dim(self, layer_idx: int) -> Optional[int]:
        for spec in self.specs:
            if spec.layer_idx == layer_idx:
                return int(spec.per_layer_dim)
        return None

    def project_captured_inputs_to_ffn_space(self) -> Dict[int, torch.Tensor]:
        """Build layer-specific content features from the *actual* FFN inputs.

        Using raw token embeddings for every layer makes the denoising basis drift
        away from the true per-layer content manifold. Here we reuse the exact
        hidden states that entered each layer's FFN during the forward pass, then
        map them through the layer's first FFN transform and non-linearity.
        This stays in FFN-neuron space while matching the real layer context.
        """
        outputs: Dict[int, torch.Tensor] = {}
        for spec in self.specs:
            buf = self._buffers.get(spec.layer_idx, {})
            x = buf.get("ffn_input")
            if x is None:
                continue
            if spec.arch == "gpt2":
                mlp = spec.layer_module.mlp
                outputs[spec.layer_idx] = mlp.act(mlp.c_fc(x)).detach().squeeze(0)
            elif spec.arch == "gpt_neox":
                mlp = spec.layer_module.mlp
                act_fn = getattr(mlp, "act", None) or getattr(mlp, "activation_func", None)
                outputs[spec.layer_idx] = act_fn(mlp.dense_h_to_4h(x)).detach().squeeze(0)
            elif spec.arch == "opt":
                act_fn = getattr(spec.layer_module, "activation_fn", None)
                outputs[spec.layer_idx] = act_fn(spec.layer_module.fc1(x)).detach().squeeze(0)
            elif spec.arch == "llama":
                mlp = spec.layer_module.mlp
                gate = mlp.act_fn(mlp.gate_proj(x))
                up = mlp.up_proj(x)
                outputs[spec.layer_idx] = (gate * up).detach().squeeze(0)
            else:
                raise ValueError(f"Unsupported architecture: {spec.arch}")
        return outputs

    def __enter__(self):
        self.register()
        return self

    def __exit__(self, *args):
        self.remove()


def get_ffn_capture_modules(model: nn.Module, layer_indices: List[int]) -> List[Tuple[int, Tuple[nn.Module, ...]]]:
    """Return the Stage-1 capture modules for the requested layer indices."""
    specs = build_ffn_layer_specs(model, layer_indices)
    return [(spec.layer_idx, spec.capture_modules) for spec in specs]


def get_intermediate_ffn_layers(model_cfg: ModelConfig) -> List[int]:
    """floor(L/3) <= l <= floor(2L/3)."""
    return get_layer_range(model_cfg.num_layers)
