from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from .trajectory import content_basis, normalized_first_variation, project_content


@dataclass(frozen=True)
class SequenceStatistics:
    confidence: float
    entropy: float


class HFCausalLMBackend:
    def __init__(self, model: Any, tokenizer: Any, max_length: int = 256) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.device = self._input_device(model)

    @staticmethod
    def _input_device(model: Any) -> torch.device:
        """Return a real input device for regular and sharded models."""
        for parameter in model.parameters():
            if parameter.device.type != "meta":
                return parameter.device
        raise RuntimeError("The model has no materialized parameters")

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        max_length: int = 256,
        dtype: str = "auto",
        device_map: str | None = "auto",
        revision: str | None = None,
        trust_remote_code: bool = True,
    ) -> "HFCausalLMBackend":
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install the project dependencies before loading a model.") from exc

        torch_dtype: Any = dtype
        if dtype == "float16":
            torch_dtype = torch.float16
        elif dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        elif dtype == "float32":
            torch_dtype = torch.float32

        tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision, trust_remote_code=trust_remote_code
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
        )
        return cls(model=model, tokenizer=tokenizer, max_length=max_length)

    def _tokens(self, text: str) -> dict[str, Tensor]:
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_length,
        )
        if encoded["input_ids"].shape[1] < 2:
            raise ValueError("The input must contain at least two tokens.")
        return {key: value.to(self.device) for key, value in encoded.items()}

    def _blocks(self) -> list[Any]:
        candidates = [
            ("model", "layers"),
            ("transformer", "h"),
            ("gpt_neox", "layers"),
            ("model", "transformer", "blocks"),
        ]
        for path in candidates:
            value: Any = self.model
            try:
                for name in path:
                    value = getattr(value, name)
            except AttributeError:
                continue
            if hasattr(value, "__len__") and len(value) > 0:
                return list(value)
        return []

    @torch.inference_mode()
    def encode(self, text: str, beta: float = 0.90, eps: float = 1e-6) -> Tensor:
        tokens = self._tokens(text)
        token_embeddings = self.model.get_input_embeddings()(tokens["input_ids"])[0].float()
        basis = content_basis(token_embeddings, beta=beta)
        blocks = self._blocks()
        if not blocks:
            outputs = self.model(**tokens, output_hidden_states=True, use_cache=False)
            hidden_states = outputs.hidden_states
            if hidden_states is None or len(hidden_states) < 2:
                raise RuntimeError("The model did not return layer hidden states.")
            values = []
            for state in hidden_states[1:]:
                projected = project_content(state[0].float(), basis)
                values.append(normalized_first_variation(projected, eps=eps).cpu())
            return torch.cat(values).float()

        encoded: list[Tensor | None] = [None] * len(blocks)
        hooks = []

        def make_hook(index: int):
            def hook(_module: Any, _inputs: Any, output: Any) -> None:
                state = output[0] if isinstance(output, (tuple, list)) else output
                projected = project_content(state[0].detach().float(), basis)
                encoded[index] = normalized_first_variation(projected, eps=eps).cpu()
            return hook

        try:
            for index, block in enumerate(blocks):
                hooks.append(block.register_forward_hook(make_hook(index)))
            self.model(**tokens, use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()

        if any(value is None for value in encoded):
            raise RuntimeError("One or more transformer blocks did not produce an activation.")
        return torch.cat([value for value in encoded if value is not None]).float()

    @torch.inference_mode()
    def sequence_statistics(self, text: str) -> SequenceStatistics:
        tokens = self._tokens(text)
        logits = self.model(**tokens, use_cache=False).logits[:, :-1].float()
        labels = tokens["input_ids"][:, 1:]
        log_probs = torch.log_softmax(logits, dim=-1)
        observed = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        probabilities = torch.softmax(logits, dim=-1)
        entropy = -(probabilities * log_probs).sum(dim=-1)
        return SequenceStatistics(
            confidence=float(observed.mean().cpu()),
            entropy=float(entropy.mean().cpu()),
        )

    @torch.inference_mode()
    def prefix_overlap(self, text: str) -> float:
        tokens = self._tokens(text)
        input_ids = tokens["input_ids"]
        split = max(1, input_ids.shape[1] // 2)
        prefix = input_ids[:, :split]
        suffix = input_ids[:, split:]
        generated = self.model.generate(
            prefix,
            max_new_tokens=suffix.shape[1],
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        continuation = generated[:, split : split + suffix.shape[1]]
        if continuation.shape[1] != suffix.shape[1]:
            return 0.0
        return float((continuation == suffix).float().mean().cpu())
