"""
Dataset loading and experimental data preparation.
"""

import json
import logging
import random
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizer

from config import DatasetConfig, MemTraceConfig

logger = logging.getLogger(__name__)


class TextDataset(Dataset):
    """Simple dataset wrapping a list of text strings with tokenization."""

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": self.labels[idx],
        }


def collate_fn(batch):
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "labels": torch.tensor([b["label"] for b in batch], dtype=torch.long),
    }


def _normalize_label(value):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"member", "yes", "true", "1"}:
            return 1
        if v in {"nonmember", "non-member", "no", "false", "0"}:
            return 0
    return None




def _normalize_text_for_dedup(text: str) -> str:
    return " ".join(text.strip().split()).lower()


def deduplicate_texts(texts: Sequence[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for text in texts:
        key = _normalize_text_for_dedup(text)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def filter_reasonable_length(texts: Sequence[str], min_words: int = 20, max_words: int = 600) -> List[str]:
    out: List[str] = []
    for text in texts:
        n = len(text.split())
        if min_words <= n <= max_words:
            out.append(text)
    return out


def _iter_valid_texts(records: Iterable[dict], text_column: str) -> Iterable[str]:
    for item in records:
        text = item.get(text_column, "")
        if isinstance(text, str):
            text = text.strip()
        else:
            text = str(text).strip()
        if text:
            yield text


def _load_dataset_records(cfg: DatasetConfig, cache_dir: str):
    from datasets import load_dataset

    try:
        return load_dataset(cfg.source, split=cfg.default_split, cache_dir=cache_dir, streaming=False)
    except Exception as exc:
        logger.warning("Primary split '%s' for %s failed: %s", cfg.default_split, cfg.name, exc)
        if cfg.default_split != "train":
            return load_dataset(cfg.source, split="train", cache_dir=cache_dir, streaming=False)
        raise


def validate_dataset_config(cfg: DatasetConfig) -> None:
    logger.info(
        "Dataset %s -> source=%s, split=%s, text_column=%s, avg_seq_len~%d",
        cfg.name,
        cfg.source,
        cfg.default_split,
        cfg.text_column,
        cfg.avg_seq_len,
    )
    if cfg.notes:
        logger.info("Dataset note: %s", cfg.notes)

    if cfg.name == "wikimia" and "perturbed" in cfg.default_split.lower():
        logger.warning(
            "WikiMIA default split should not be perturbed for the core paper-aligned experiment."
        )
    if cfg.name == "bookmia" and cfg.text_column != "snippet":
        raise ValueError("BookMIA text_column must be 'snippet'.")


def load_text_corpus(
    cfg: DatasetConfig,
    total_samples: int = 4000,
    cache_dir: str = "./cache",
    seed: int = 42,
) -> List[str]:
    """Load a text corpus and subsample total_samples texts."""
    logger.info("Loading corpus for %s", cfg.name)
    validate_dataset_config(cfg)
    ds = _load_dataset_records(cfg, cache_dir)
    texts = list(_iter_valid_texts(ds, cfg.text_column))
    texts = filter_reasonable_length(texts, min_words=20, max_words=max(600, 2 * cfg.avg_seq_len))
    texts = deduplicate_texts(texts)
    rng = random.Random(seed)
    rng.shuffle(texts)
    texts = texts[:total_samples]
    logger.info("  Loaded %d texts for the member/non-member split", len(texts))
    return texts


def try_load_dataset_membership_split(
    cfg: DatasetConfig,
    num_members: int = 2000,
    num_nonmembers: int = 2000,
    cache_dir: str = "./cache",
    seed: int = 42,
) -> Optional[Tuple[List[str], List[str]]]:
    """Try to recover an existing member/non-member split from dataset labels."""
    if not cfg.supports_dataset_membership_labels:
        return None

    validate_dataset_config(cfg)
    ds = _load_dataset_records(cfg, cache_dir)
    members: List[str] = []
    nonmembers: List[str] = []

    label_key = None
    for candidate in cfg.label_column_candidates:
        if hasattr(ds, "column_names") and candidate in ds.column_names:
            label_key = candidate
            break
    if label_key is None:
        return None

    for item in ds:
        text = item.get(cfg.text_column, "")
        if isinstance(text, str):
            text = text.strip()
        else:
            text = str(text).strip()
        if not text:
            continue
        label = _normalize_label(item.get(label_key))
        if label == 1:
            members.append(text)
        elif label == 0:
            nonmembers.append(text)

    if not members or not nonmembers:
        return None

    members = deduplicate_texts(filter_reasonable_length(members, min_words=20, max_words=max(600, 2 * cfg.avg_seq_len)))
    nonmembers = deduplicate_texts(filter_reasonable_length(nonmembers, min_words=20, max_words=max(600, 2 * cfg.avg_seq_len)))

    rng = random.Random(seed)
    rng.shuffle(members)
    rng.shuffle(nonmembers)
    members = members[:num_members]
    nonmembers = nonmembers[:num_nonmembers]
    if len(members) < num_members or len(nonmembers) < num_nonmembers:
        return None

    logger.info(
        "  Using dataset-provided membership labels from column '%s': %d members, %d non-members",
        label_key,
        len(members),
        len(nonmembers),
    )
    return members, nonmembers


def split_member_nonmember_texts(
    texts: Sequence[str],
    num_members: int,
    num_nonmembers: int,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """Randomly split a corpus into member and non-member subsets."""
    texts = list(texts)
    rng = random.Random(seed)
    rng.shuffle(texts)

    required = num_members + num_nonmembers
    if len(texts) < required:
        raise ValueError(f"Need at least {required} texts, but only found {len(texts)}.")

    members = texts[:num_members]
    nonmembers = texts[num_members : num_members + num_nonmembers]
    return members, nonmembers


def load_member_nonmember_data(
    cfg: DatasetConfig,
    num_members: int = 2000,
    num_nonmembers: int = 2000,
    total_samples: Optional[int] = None,
    cache_dir: str = "./cache",
    seed: int = 42,
    split_mode: str = "random",
) -> Tuple[List[str], List[str]]:
    """Load benchmark texts, then recover or synthesize a member/non-member split."""
    if split_mode not in {"auto", "dataset_labels", "random"}:
        raise ValueError(f"Unsupported split_mode: {split_mode}")

    if split_mode == "auto":
        logger.warning(
            "split_mode=auto may diverge from the paper protocol. The paper-aligned default is split_mode=random."
        )

    if split_mode in {"auto", "dataset_labels"}:
        labeled = try_load_dataset_membership_split(
            cfg=cfg,
            num_members=num_members,
            num_nonmembers=num_nonmembers,
            cache_dir=cache_dir,
            seed=seed,
        )
        if labeled is not None:
            return labeled
        if split_mode == "dataset_labels":
            raise ValueError(f"Dataset {cfg.name} does not expose a usable membership label split.")

    total = total_samples or (num_members + num_nonmembers)
    texts = load_text_corpus(cfg, total_samples=total, cache_dir=cache_dir, seed=seed)
    members, nonmembers = split_member_nonmember_texts(
        texts=texts,
        num_members=num_members,
        num_nonmembers=num_nonmembers,
        seed=seed,
    )
    logger.info("  Random split members: %d, non-members: %d", len(members), len(nonmembers))
    return members, nonmembers


def prepare_finetune_data(
    members: List[str],
    tokenizer: PreTrainedTokenizer,
    cfg: MemTraceConfig,
) -> DataLoader:
    dataset = TextDataset(
        texts=members,
        labels=[1] * len(members),
        tokenizer=tokenizer,
        max_length=cfg.finetune_max_len,
    )
    return DataLoader(
        dataset,
        batch_size=cfg.finetune_batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn,
        drop_last=False,
    )


def prepare_eval_data(
    members: List[str],
    nonmembers: List[str],
    tokenizer: PreTrainedTokenizer,
    max_length: int = 512,
    batch_size: int = 32,
) -> DataLoader:
    texts = members + nonmembers
    labels = [1] * len(members) + [0] * len(nonmembers)
    dataset = TextDataset(texts, labels, tokenizer, max_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )


def make_baseline_fit_and_eval_split(
    members: List[str],
    nonmembers: List[str],
    fit_member_size: int,
    fit_nonmember_size: int,
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Split into disjoint fit and eval subsets for trained baselines."""
    fit_member_size = min(fit_member_size, len(members) // 2)
    fit_nonmember_size = min(fit_nonmember_size, len(nonmembers) // 2)
    fit_members = members[:fit_member_size]
    fit_nonmembers = nonmembers[:fit_nonmember_size]
    eval_members = members[fit_member_size:]
    eval_nonmembers = nonmembers[fit_nonmember_size:]
    return fit_members, fit_nonmembers, eval_members, eval_nonmembers


def load_public_pool(
    sources: Sequence[str] = ("wikipedia", "common_crawl"),
    num_candidates: int = 5000,
    cache_dir: str = "./cache",
    seed: int = 42,
) -> List[str]:
    """Load D_pub from Wikipedia and/or Common Crawl."""
    from datasets import load_dataset

    if not sources:
        raise ValueError("At least one public-pool source is required.")

    per_source = max(1, num_candidates // len(sources))
    texts: List[str] = []

    for source in sources:
        if source == "wikipedia":
            ds = load_dataset("wikipedia", "20220301.en", split="train", cache_dir=cache_dir, streaming=True)
            key = "text"
        elif source in {"common_crawl", "c4"}:
            ds = load_dataset("allenai/c4", "en", split="train", cache_dir=cache_dir, streaming=True)
            key = "text"
        else:
            raise ValueError(f"Unsupported public-pool source: {source}")

        count = 0
        for item in ds:
            text = item.get(key, "")
            if isinstance(text, str):
                text = text.strip()
            else:
                text = str(text).strip()
            if 50 < len(text.split()) < 500:
                texts.append(text)
                count += 1
            if count >= per_source:
                break

    texts = deduplicate_texts(filter_reasonable_length(texts, min_words=40, max_words=500))
    rng = random.Random(seed)
    rng.shuffle(texts)
    return texts[:num_candidates]


def _coerce_candidate_item(item) -> Optional[str]:
    if isinstance(item, str):
        text = item.strip()
        return text or None
    if isinstance(item, dict):
        for key in ("text", "content", "candidate", "response"):
            if key in item and isinstance(item[key], str) and item[key].strip():
                return item[key].strip()
    return None


def load_creation_candidates(
    path: str,
    max_candidates: Optional[int] = None,
    seed: int = 42,
) -> List[str]:
    """Load externally generated D_cand from txt/json/jsonl."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Creation-candidate file not found: {path}")

    candidates: List[str] = []
    suffix = p.suffix.lower()

    if suffix == ".jsonl":
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                text = _coerce_candidate_item(item)
                if text:
                    candidates.append(text)
    elif suffix == ".json":
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            for item in data:
                text = _coerce_candidate_item(item)
                if text:
                    candidates.append(text)
        else:
            raise ValueError("JSON creation-candidate file must contain a list.")
    else:
        raw = p.read_text(encoding="utf-8")
        blocks = [block.strip() for block in raw.split("\n\n") if block.strip()]
        if len(blocks) <= 1:
            blocks = [line.strip() for line in raw.splitlines() if line.strip()]
        candidates.extend(blocks)

    candidates = deduplicate_texts(filter_reasonable_length(candidates, min_words=20, max_words=600))
    rng = random.Random(seed)
    rng.shuffle(candidates)

    if max_candidates is not None:
        candidates = candidates[:max_candidates]

    logger.info("Loaded %d creation candidates from %s", len(candidates), path)
    return candidates
