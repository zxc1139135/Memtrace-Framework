"""
Model and tokenizer loading utilities for MemTrace target models.

Supports GPT-2 Medium, Pythia-2.8B, LLaMA-7B, and OPT-6.7B with
optional quantization (float16, int8, int4 via bitsandbytes).
"""

import logging
import os
from typing import Optional, Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)

logger = logging.getLogger(__name__)

# Map config key → HuggingFace model ID and architecture metadata
MODEL_REGISTRY = {
    "gpt2-medium": {
        "hf_name": "gpt2-medium",
        "num_layers": 24,
        "ffn_type": "gpt2",
    },
    "pythia-2.8b": {
        "hf_name": "EleutherAI/pythia-2.8b",
        "num_layers": 32,
        "ffn_type": "neox",
    },
    "llama-7b": {
        "hf_name": "meta-llama/Llama-2-7b-hf",
        "num_layers": 32,
        "ffn_type": "llama",
    },
    "opt-6.7b": {
        "hf_name": "facebook/opt-6.7b",
        "num_layers": 32,
        "ffn_type": "opt",
    },
}


def load_model_and_tokenizer(
    model_key: str,
    device: torch.device,
    quantization: Optional[str] = None,
    hf_token: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizer, dict]:
    """
    Load the target LLM and its tokenizer.

    Parameters
    ----------
    model_key     : one of the keys in MODEL_REGISTRY
    device        : target torch device
    quantization  : None | 'float16' | 'int8' | 'int4'
    hf_token      : HuggingFace access token (required for gated models)
    cache_dir     : optional local cache directory for model weights

    Returns
    -------
    model         : the loaded model in eval mode
    tokenizer     : associated tokenizer
    model_config  : dict with 'num_layers' and 'ffn_type'
    """
    if model_key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model key '{model_key}'. "
            f"Available: {list(MODEL_REGISTRY.keys())}"
        )

    cfg = MODEL_REGISTRY[model_key]
    hf_name = cfg["hf_name"]

    # Resolve HuggingFace token
    token = hf_token or os.environ.get("HUGGINGFACE_TOKEN", None)

    logger.info(f"Loading tokenizer for {hf_name} …")
    tokenizer = AutoTokenizer.from_pretrained(
        hf_name,
        token=token,
        cache_dir=cache_dir,
        trust_remote_code=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info(f"Loading model {hf_name} (quantization={quantization}) …")

    load_kwargs = {
        "token": token,
        "cache_dir": cache_dir,
        "trust_remote_code": False,
        "device_map": "auto" if str(device) != "cpu" else None,
    }

    if quantization == "float16":
        load_kwargs["torch_dtype"] = torch.float16
    elif quantization == "int8":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=True,
        )
    elif quantization == "int4":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(hf_name, **load_kwargs)

    # Move to device only when not using device_map="auto"
    if load_kwargs.get("device_map") is None:
        model = model.to(device)

    model.eval()

    logger.info(
        f"Model loaded: {hf_name} | layers={cfg['num_layers']} "
        f"| ffn_type={cfg['ffn_type']}"
    )

    return model, tokenizer, {
        "num_layers": cfg["num_layers"],
        "ffn_type": cfg["ffn_type"],
    }
