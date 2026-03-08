"""
Dataset loading utilities for MemTrace MIA benchmarks.

Supports WikiMIA, MIMIR, The Pile benchmark splits, and BookMIA.
Returns standardised (text, label) pairs where label ∈ {0, 1}.
"""

import logging
import os
import random
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# (label: 1 = member, 0 = non-member)
Sample = Tuple[str, int]


# ---------------------------------------------------------------------------
# WikiMIA
# ---------------------------------------------------------------------------

def load_wikimia(
    max_samples_per_class: int = 2000,
    seed: int = 42,
    cache_dir: Optional[str] = None,
) -> Tuple[List[Sample], List[Sample]]:
    """
    Load WikiMIA: Wikipedia articles split by document timestamps.

    Returns (train_aux, test_eval) sample lists, each element is (text, label).
    """
    try:
        from datasets import load_dataset
        ds = load_dataset("swj0419/WikiMIA", cache_dir=cache_dir)
    except Exception as e:
        logger.error(f"Failed to load WikiMIA: {e}")
        raise

    rng = random.Random(seed)
    samples: List[Sample] = []

    # WikiMIA 使用单 split + label 字段 (1=member, 0=non_member)
    # 选用 WikiMIA_length256 与 config.yaml 中 max_length=256 对应
    split_name = "WikiMIA_length256"
    if split_name not in ds:
        split_name = list(ds.keys())[0]
        logger.warning(f"WikiMIA_length256 not found, using {split_name}")

    split = ds[split_name]

    members = [row["input"] for row in split
               if row["label"] == 1 and len(row["input"].strip()) > 20]
    nonmembers = [row["input"] for row in split
                  if row["label"] == 0 and len(row["input"].strip()) > 20]

    rng.shuffle(members)
    rng.shuffle(nonmembers)
    members = members[:max_samples_per_class]
    nonmembers = nonmembers[:max_samples_per_class]

    samples = [(t, 1) for t in members] + [(t, 0) for t in nonmembers]
    rng.shuffle(samples)
    mid = len(samples) // 2
    return samples[:mid], samples[mid:]


# ---------------------------------------------------------------------------
# MIMIR
# ---------------------------------------------------------------------------

def load_mimir(
    domain: str = "arxiv",
    max_samples_per_class: int = 2000,
    seed: int = 42,
    cache_dir: Optional[str] = None,
) -> Tuple[List[Sample], List[Sample]]:
    """
    Load MIMIR: multi-domain MIA benchmark.

    Parameters
    ----------
    domain : 'arxiv' | 'github' | 'pile_cc' | 'wikipedia' | 'dm_mathematics'
    """
    try:
        from datasets import load_dataset
        ds = load_dataset("iamgroot/mimir", domain, cache_dir=cache_dir)
    except Exception as e:
        logger.warning(f"MIMIR dataset load failed ({e}). Falling back to stub.")
        return _stub_dataset(max_samples_per_class, seed)

    rng = random.Random(seed)
    samples: List[Sample] = []
    for split_name, label in [("member", 1), ("non_member", 0)]:
        if split_name not in ds:
            continue
        texts = [row["input"] for row in ds[split_name]
                 if len(str(row.get("input", "")).strip()) > 20]
        rng.shuffle(texts)
        texts = texts[:max_samples_per_class]
        samples.extend([(t, label) for t in texts])

    rng.shuffle(samples)
    mid = len(samples) // 2
    return samples[:mid], samples[mid:]


# ---------------------------------------------------------------------------
# The Pile
# ---------------------------------------------------------------------------

def load_pile(
    max_samples_per_class: int = 2000,
    seed: int = 42,
    cache_dir: Optional[str] = None,
) -> Tuple[List[Sample], List[Sample]]:
    """
    Load The Pile benchmark: training split as members, validation as non-members.
    """
    try:
        from datasets import load_dataset
        ds_train = load_dataset(
            "EleutherAI/the_pile_deduplicated",
            split="train",
            streaming=True,
            cache_dir=cache_dir,
        )
        ds_val = load_dataset(
            "EleutherAI/the_pile_deduplicated",
            split="validation",
            streaming=True,
            cache_dir=cache_dir,
        )
    except Exception as e:
        logger.warning(f"The Pile load failed ({e}). Falling back to stub.")
        return _stub_dataset(max_samples_per_class, seed)

    rng = random.Random(seed)
    members, nonmembers = [], []
    for row in ds_train:
        if len(members) >= max_samples_per_class:
            break
        if len(row["text"].strip()) > 20:
            members.append(row["text"])
    for row in ds_val:
        if len(nonmembers) >= max_samples_per_class:
            break
        if len(row["text"].strip()) > 20:
            nonmembers.append(row["text"])

    samples = [(t, 1) for t in members] + [(t, 0) for t in nonmembers]
    rng.shuffle(samples)
    mid = len(samples) // 2
    return samples[:mid], samples[mid:]


# ---------------------------------------------------------------------------
# BookMIA
# ---------------------------------------------------------------------------

def load_bookmia(
    max_samples_per_class: int = 2000,
    seed: int = 42,
    cache_dir: Optional[str] = None,
) -> Tuple[List[Sample], List[Sample]]:
    """Load BookMIA: Books3 corpus MIA benchmark."""
    try:
        from datasets import load_dataset
        ds = load_dataset("swj0419/BookMIA", cache_dir=cache_dir)
    except Exception as e:
        logger.warning(f"BookMIA load failed ({e}). Falling back to stub.")
        return _stub_dataset(max_samples_per_class, seed)

    rng = random.Random(seed)
    samples: List[Sample] = []
    for split_name, label in [("member", 1), ("non_member", 0)]:
        if split_name not in ds:
            continue
        texts = [row["input"] for row in ds[split_name]
                 if len(str(row.get("input", "")).strip()) > 20]
        rng.shuffle(texts)
        texts = texts[:max_samples_per_class]
        samples.extend([(t, label) for t in texts])

    rng.shuffle(samples)
    mid = len(samples) // 2
    return samples[:mid], samples[mid:]


# ---------------------------------------------------------------------------
# Generic loader dispatcher
# ---------------------------------------------------------------------------

DATASET_LOADERS = {
    "wikimia": load_wikimia,
    "mimir": load_mimir,
    "the_pile": load_pile,
    "bookmia": load_bookmia,
}


def load_dataset_splits(
    dataset_name: str,
    max_samples_per_class: int = 2000,
    seed: int = 42,
    cache_dir: Optional[str] = None,
) -> Tuple[List[Sample], List[Sample]]:
    """
    Unified loader that dispatches to the appropriate dataset function.

    Returns
    -------
    aux_samples  : labelled auxiliary samples for Stage 2 + classifier training
    test_samples : labelled test samples for final evaluation
    """
    if dataset_name not in DATASET_LOADERS:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. "
            f"Available: {list(DATASET_LOADERS.keys())}"
        )
    loader = DATASET_LOADERS[dataset_name]
    return loader(
        max_samples_per_class=max_samples_per_class,
        seed=seed,
        cache_dir=cache_dir,
    )


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def split_by_label(
    samples: List[Sample],
) -> Tuple[List[str], List[str]]:
    """Split a list of (text, label) pairs into member and non-member text lists."""
    members = [t for t, l in samples if l == 1]
    nonmembers = [t for t, l in samples if l == 0]
    return members, nonmembers


def _stub_dataset(
    max_samples_per_class: int,
    seed: int,
) -> Tuple[List[Sample], List[Sample]]:
    """Minimal placeholder when a real dataset cannot be downloaded."""
    logger.warning("Using stub dataset – results will not be meaningful.")
    rng = random.Random(seed)
    sentences = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning models memorise training data in complex ways.",
        "Membership inference attacks expose privacy vulnerabilities.",
        "Activation trajectories carry deterministic memory fingerprints.",
    ] * max_samples_per_class
    rng.shuffle(sentences)
    aux = [(s, i % 2) for i, s in enumerate(sentences[:max_samples_per_class * 2])]
    test = [(s, i % 2) for i, s in enumerate(sentences[max_samples_per_class * 2:max_samples_per_class * 4])]
    return aux, test
