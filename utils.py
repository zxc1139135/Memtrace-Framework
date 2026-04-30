"""
Utility functions: logging, reproducibility, device helpers.
"""

import logging
import os
import random
from typing import Optional

import numpy as np
import torch


def setup_logging(level: str = "INFO", log_file: Optional[str] = None):
    """Configure root logger with console and optional file handler."""
    fmt = "[%(asctime)s %(levelname)s] %(name)s: %(message)s"
    handlers = [logging.StreamHandler()]
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=getattr(logging, level), format=fmt, handlers=handlers, force=True)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(device_str: str = "cuda") -> torch.device:
    if device_str == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


@torch.no_grad()
def compute_token_log_probs(model, input_ids: torch.Tensor) -> torch.Tensor:
    outputs = model(input_ids)
    logits = outputs.logits[:, :-1, :]
    targets = input_ids[:, 1:]
    log_probs = torch.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return token_log_probs


@torch.no_grad()
def compute_loss(model, input_ids: torch.Tensor) -> torch.Tensor:
    token_log_probs = compute_token_log_probs(model, input_ids)
    return -token_log_probs.mean(dim=-1)


@torch.no_grad()
def compute_entropy(model, input_ids: torch.Tensor) -> torch.Tensor:
    outputs = model(input_ids)
    logits = outputs.logits[:, :-1, :]
    probs = torch.softmax(logits, dim=-1)
    log_probs = torch.log_softmax(logits, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1)
    return entropy.mean(dim=-1)


def batch_iterator(data_list, batch_size: int):
    for i in range(0, len(data_list), batch_size):
        yield data_list[i : i + batch_size]
