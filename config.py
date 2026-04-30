"""
Configuration for MemTrace: hyperparameters, model specs, and dataset definitions.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class ModelConfig:
    """Specification for a target LLM."""

    name: str
    short_name: str
    num_layers: int
    hidden_dim: int
    ffn_dim: int
    max_seq_len: int
    dtype: str = "float32"  # float32, float16, int8, int4


MODEL_REGISTRY: Dict[str, ModelConfig] = {
    "gpt2-medium": ModelConfig(
        name="gpt2-medium",
        short_name="GPT2-Med",
        num_layers=24,
        hidden_dim=1024,
        ffn_dim=4096,
        max_seq_len=1024,
    ),
    "pythia-2.8b": ModelConfig(
        name="EleutherAI/pythia-2.8b",
        short_name="Pythia-2.8B",
        num_layers=32,
        hidden_dim=2560,
        ffn_dim=10240,
        max_seq_len=2048,
    ),
    "llama-7b": ModelConfig(
        name="huggyllama/llama-7b",
        short_name="LLaMA-7B",
        num_layers=32,
        hidden_dim=4096,
        ffn_dim=11008,
        max_seq_len=4096,
    ),
    "opt-6.7b": ModelConfig(
        name="facebook/opt-6.7b",
        short_name="OPT-6.7B",
        num_layers=32,
        hidden_dim=4096,
        ffn_dim=16384,
        max_seq_len=2048,
    ),
}


@dataclass
class DatasetConfig:
    """Specification for an evaluation benchmark."""

    name: str
    source: str
    text_column: str = "text"
    default_split: str = "train"
    num_samples: int = 4000
    avg_seq_len: int = 150
    supports_dataset_membership_labels: bool = True
    notes: str = ""
    label_column_candidates: Tuple[str, ...] = (
        "label",
        "labels",
        "member",
        "is_member",
        "membership",
        "target",
        "y",
    )
    member_values: Tuple[object, ...] = (1, True, "member", "Member", "yes", "Yes")
    nonmember_values: Tuple[object, ...] = (
        0,
        False,
        "non-member",
        "nonmember",
        "Non-member",
        "NonMember",
        "no",
        "No",
    )


DATASET_REGISTRY: Dict[str, DatasetConfig] = {
    "wikimia": DatasetConfig(
        name="wikimia",
        source="swj0419/WikiMIA",
        text_column="input",
        default_split="WikiMIA_length128",
        avg_seq_len=128,
        supports_dataset_membership_labels=True,
        notes="Use the original WikiMIA benchmark split by default. Avoid perturbed/paraphrased variants for the core paper-aligned experiment.",
    ),
    "mimir": DatasetConfig(
        name="mimir",
        source="iamgroot42/mimir",
        text_column="text",
        default_split="train",
        avg_seq_len=150,
        supports_dataset_membership_labels=True,
        notes="MIMIR exposes benchmark membership labels, but the paper-aligned MemTrace protocol still uses a synthetic fine-tune split unless split_mode=dataset_labels is requested.",
    ),
    "the_pile": DatasetConfig(
        name="the_pile",
        source="monology/pile-uncopyrighted",
        text_column="text",
        default_split="train",
        avg_seq_len=150,
        supports_dataset_membership_labels=False,
        notes="The Pile entry is treated as a raw corpus; membership must be synthesized via the fine-tuning protocol.",
    ),
    "bookmia": DatasetConfig(
        name="bookmia",
        source="swj0419/BookMIA",
        text_column="snippet",
        default_split="train",
        avg_seq_len=512,
        supports_dataset_membership_labels=True,
        notes="BookMIA stores the text in the 'snippet' column rather than 'input'.",
    ),
}


@dataclass
class MemTraceConfig:
    """Core MemTrace hyperparameters."""

    # Stage 1
    beta: float = 0.90
    layer_fraction: float = 1 / 3

    # Stage 2
    # K: Optional[int] = None
    K: int = 256
    k_exemplars: int = 300
    l_exemplars: int = 300
    top_k_prefilter: int = 2000

    # Experimental protocol
    total_dataset_samples: int = 2000
    finetune_member_size: int = 1200
    finetune_nonmember_size: int = 800
    public_pool_sources: Tuple[str, ...] = ("wikipedia", "common_crawl")
    public_pool_size: int = 2000
    creation_candidate_size: int = 2000
    creation_model_name: str = "GPT-5"
    split_mode: str = "random"  # random, dataset_labels, auto
    eval_holdout_size: int = 1000
    baseline_fit_member_size: int = 256
    baseline_fit_nonmember_size: int = 256

    # Stage 3
    membership_threshold: float = 0.5
    clamp_scores_for_predictions: bool = True
    clamp_scores_for_evaluation: bool = True

    # Fine-tuning
    finetune_lr: float = 5e-5
    finetune_batch_size: int = 8
    finetune_epochs: int = 5
    finetune_max_len: int = 512

    # Misc
    seed: int = 42
    device: str = "cuda"
    num_workers: int = 4
    batch_size: int = 32


@dataclass
class ExperimentConfig:
    """Full experiment configuration."""

    model_key: str = "gpt2-medium"
    dataset_key: str = "wikimia"
    memtrace: MemTraceConfig = field(default_factory=MemTraceConfig)
    output_dir: str = "./results"
    cache_dir: str = "./cache"
    log_level: str = "INFO"

    @property
    def model_config(self) -> ModelConfig:
        return MODEL_REGISTRY[self.model_key]

    @property
    def dataset_config(self) -> DatasetConfig:
        return DATASET_REGISTRY[self.dataset_key]

    @property
    def num_selected_layers(self) -> int:
        return len(get_layer_range(self.model_config.num_layers, self.memtrace.layer_fraction))


def get_layer_range(num_layers: int, fraction: float = 1 / 3) -> List[int]:
    """Compute floor(L/3) <= l <= floor(2L/3) inclusive."""
    del fraction
    start = num_layers // 3
    end = 2 * num_layers // 3
    return list(range(start, end + 1))


def paper_default_k(model_cfg: ModelConfig, num_selected_layers: Optional[int] = None) -> int:
    """Paper-aligned default: min(30000, floor(|L| * d_ff / 2))."""
    n_layers = num_selected_layers or len(get_layer_range(model_cfg.num_layers))
    total_dim = n_layers * model_cfg.ffn_dim
    return max(1, min(30000, total_dim // 2))


def recommended_k(model_cfg: ModelConfig, num_selected_layers: Optional[int] = None) -> int:
    """Backward-compatible alias that now follows the paper default."""
    return paper_default_k(model_cfg, num_selected_layers=num_selected_layers)
