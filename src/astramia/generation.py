from __future__ import annotations

from typing import Any, Iterable

import torch


class IndependentGenerator:
    def __init__(self, model: Any, tokenizer: Any, max_new_tokens: int, temperature: float, top_p: float) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.device = next(model.parameters()).device

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        revision: str | None = None,
        dtype: str = "bfloat16",
        device_map: str | None = "auto",
        max_new_tokens: int = 256,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ) -> "IndependentGenerator":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            torch_dtype=dtype_map.get(dtype, dtype),
            device_map=device_map,
            trust_remote_code=True,
        )
        if max_new_tokens < 1 or temperature <= 0 or not 0 < top_p <= 1:
            raise ValueError("Invalid generation settings")
        return cls(model, tokenizer, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p)

    @torch.inference_mode()
    def generate(self, prompts: Iterable[str], samples_per_prompt: int = 1, seed: int = 2026) -> list[dict[str, str]]:
        if samples_per_prompt < 1:
            raise ValueError("samples_per_prompt must be positive")
        generator_device = self.device if self.device.type == "cuda" else torch.device("cpu")
        generator = torch.Generator(device=generator_device).manual_seed(seed)
        rows = []
        for prompt_index, topic in enumerate(prompts):
            prompt = (
                "Write an original, coherent passage about " + str(topic).strip() + ". "
                "Do not copy or closely imitate existing text. Return only the passage."
            )
            encoded = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            outputs = self.model.generate(
                **encoded,
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                max_new_tokens=self.max_new_tokens,
                num_return_sequences=samples_per_prompt,
                generator=generator,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            prefix_length = encoded["input_ids"].shape[1]
            for sample_index, output in enumerate(outputs):
                text = self.tokenizer.decode(output[prefix_length:], skip_special_tokens=True).strip()
                if text:
                    rows.append({"id": f"creation-{prompt_index}-{sample_index}", "prompt": prompt, "text": text})
        return rows
