from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .continuum import ContinuumModel
from .endpoints import CandidateStats, select_creation, select_recall
from .hf_backend import HFCausalLMBackend
from .io import read_jsonl, write_jsonl
from .metrics import evaluate


@dataclass(frozen=True)
class CheckpointSplitConfig:
    checkpoint_step: int
    guard_steps: int = 1000
    region_steps: int = 1000
    max_records_per_class: int = 2000
    window_tokens: int = 256
    near_duplicate_jaccard: float | None = None
    near_duplicate_ngram: int = 5
    seed: int = 2026

    def validate(self) -> None:
        if self.checkpoint_step < 1:
            raise ValueError("checkpoint_step must be positive")
        if self.guard_steps < 0 or self.region_steps < 1:
            raise ValueError("guard_steps must be non-negative and region_steps must be positive")
        if self.max_records_per_class < 1 or self.window_tokens < 2:
            raise ValueError("sample and token limits must be positive")
        if self.near_duplicate_jaccard is not None and not 0.0 < self.near_duplicate_jaccard <= 1.0:
            raise ValueError("near_duplicate_jaccard must be in (0, 1]")
        if self.near_duplicate_ngram < 1:
            raise ValueError("near_duplicate_ngram must be positive")


def _token_window(tokenizer: Any, row: dict[str, Any], length: int) -> tuple[str, list[int]] | None:
    raw_ids = row.get("token_ids")
    if isinstance(raw_ids, list) and all(isinstance(value, int) for value in raw_ids):
        ids = raw_ids
    else:
        text = row.get("text")
        if not isinstance(text, str):
            return None
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) < length:
        return None
    window_ids = [int(value) for value in ids[:length]]
    return tokenizer.decode(window_ids, skip_special_tokens=True), window_ids


def _shingles(token_ids: list[int], ngram: int) -> set[tuple[int, ...]]:
    if len(token_ids) < ngram:
        return {tuple(token_ids)}
    return {tuple(token_ids[index : index + ngram]) for index in range(len(token_ids) - ngram + 1)}


def _remove_near_duplicates(
    buckets: dict[int, list[dict[str, Any]]],
    threshold: float,
    ngram: int,
) -> dict[int, list[dict[str, Any]]]:
    rows = buckets[0] + buckets[1]
    shingle_sets: list[set[tuple[int, ...]]] = []
    inverted: dict[tuple[int, ...], list[int]] = {}
    removed: set[int] = set()
    for current_index, row in enumerate(rows):
        current = _shingles(row["token_ids"], ngram)
        shingle_sets.append(current)
        overlap_counts: dict[int, int] = {}
        for shingle in current:
            for prior_index in inverted.get(shingle, ()):
                overlap_counts[prior_index] = overlap_counts.get(prior_index, 0) + 1
        same_label_duplicate = False
        for prior_index, intersection in overlap_counts.items():
            prior = shingle_sets[prior_index]
            union = len(current) + len(prior) - intersection
            similarity = 1.0 if union == 0 else intersection / union
            if similarity < threshold:
                continue
            if rows[prior_index]["label"] != row["label"]:
                removed.add(prior_index)
                removed.add(current_index)
            else:
                same_label_duplicate = True
                removed.add(current_index)
        if not same_label_duplicate:
            for shingle in current:
                inverted.setdefault(shingle, []).append(current_index)
    output = {0: [], 1: []}
    for index, row in enumerate(rows):
        if index not in removed:
            output[int(row["label"])].append(row)
    return output


def prepare_checkpoint_split(
    rows: Iterable[dict[str, Any]],
    tokenizer: Any,
    config: CheckpointSplitConfig,
    sources: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Build balanced member and non-member windows around a checkpoint."""
    config.validate()
    member_low = config.checkpoint_step - config.guard_steps - config.region_steps
    member_high = config.checkpoint_step - config.guard_steps
    nonmember_low = config.checkpoint_step + config.guard_steps
    nonmember_high = nonmember_low + config.region_steps

    buckets: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    seen_documents: set[str] = set()
    for index, row in enumerate(rows):
        text = row.get("text")
        step = row.get("step")
        source = str(row.get("source", "unknown"))
        document_id = str(row.get("document_id", f"row-{index}"))
        if not isinstance(text, str) or not text.strip() or not isinstance(step, int):
            continue
        if sources and source not in sources:
            continue
        if document_id in seen_documents:
            continue
        if member_low <= step < member_high:
            label = 1
        elif nonmember_low <= step < nonmember_high:
            label = 0
        else:
            continue
        window = _token_window(tokenizer, row, config.window_tokens)
        if window is None:
            continue
        window_text, window_ids = window
        seen_documents.add(document_id)
        buckets[label].append(
            {
                "id": str(row.get("id", f"row-{index}")),
                "text": window_text,
                "token_ids": window_ids,
                "label": label,
                "source": source,
                "document_id": document_id,
                "step": step,
            }
        )

    fingerprints: dict[tuple[int, ...], set[int]] = {}
    for label in (0, 1):
        for row in buckets[label]:
            fingerprints.setdefault(tuple(row["token_ids"]), set()).add(label)
    cross_class_duplicates = {value for value, labels in fingerprints.items() if len(labels) > 1}
    for label in (0, 1):
        seen: set[tuple[int, ...]] = set()
        unique_rows = []
        for row in buckets[label]:
            fingerprint = tuple(row["token_ids"])
            if fingerprint in cross_class_duplicates or fingerprint in seen:
                continue
            seen.add(fingerprint)
            unique_rows.append(row)
        buckets[label] = unique_rows

    if config.near_duplicate_jaccard is not None:
        buckets = _remove_near_duplicates(
            buckets,
            threshold=config.near_duplicate_jaccard,
            ngram=config.near_duplicate_ngram,
        )

    rng = random.Random(config.seed)
    count = min(config.max_records_per_class, len(buckets[0]), len(buckets[1]))
    if count < 1:
        raise ValueError("No balanced records were found in the selected checkpoint regions")
    output: list[dict[str, Any]] = []
    for label in (0, 1):
        rng.shuffle(buckets[label])
        output.extend(buckets[label][:count])
    rng.shuffle(output)
    return output


def select_endpoint_rows(
    backend: HFCausalLMBackend,
    recall_rows: Iterable[dict[str, Any]],
    creation_rows: Iterable[dict[str, Any]],
    recall_count: int,
    creation_count: int,
) -> list[dict[str, Any]]:
    recall_candidates: list[tuple[dict[str, Any], CandidateStats]] = []
    for row in recall_rows:
        statistics = backend.sequence_statistics(row["text"])
        overlap = backend.prefix_overlap(row["text"])
        recall_candidates.append(
            (row, CandidateStats(row["text"], statistics.confidence, statistics.entropy, overlap))
        )
    creation_candidates: list[tuple[dict[str, Any], CandidateStats]] = []
    for row in creation_rows:
        statistics = backend.sequence_statistics(row["text"])
        creation_candidates.append(
            (row, CandidateStats(row["text"], statistics.confidence, statistics.entropy))
        )

    recall_selected = {id(item) for item in select_recall((item for _, item in recall_candidates), recall_count)}
    creation_selected = {id(item) for item in select_creation((item for _, item in creation_candidates), creation_count)}
    output: list[dict[str, Any]] = []
    for row, candidate in recall_candidates:
        if id(candidate) in recall_selected:
            value = dict(row)
            value.update({"endpoint": "recall", "confidence": candidate.confidence, "entropy": candidate.entropy, "overlap": candidate.overlap})
            output.append(value)
    for row, candidate in creation_candidates:
        if id(candidate) in creation_selected:
            value = dict(row)
            value.update({"endpoint": "creation", "confidence": candidate.confidence, "entropy": candidate.entropy, "overlap": 0.0})
            output.append(value)
    return output


def embed_rows(backend: HFCausalLMBackend, rows: Iterable[dict[str, Any]], beta: float) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        value = dict(row)
        value["embedding"] = backend.encode(row["text"], beta=beta).numpy().tolist()
        output.append(value)
    return output


def fit_and_score(
    endpoint_rows: list[dict[str, Any]],
    evaluation_rows: list[dict[str, Any]],
    kappa: float,
) -> tuple[ContinuumModel, list[dict[str, Any]], dict[str, float] | None]:
    recall = np.asarray([row["embedding"] for row in endpoint_rows if row.get("endpoint") == "recall"], dtype=np.float32)
    creation = np.asarray([row["embedding"] for row in endpoint_rows if row.get("endpoint") == "creation"], dtype=np.float32)
    model = ContinuumModel.fit(recall, creation, kappa=kappa)
    scored = []
    labels = []
    scores = []
    for row in evaluation_rows:
        score = model.score(np.asarray(row["embedding"], dtype=np.float32))
        value = dict(row)
        value["score"] = score
        scored.append(value)
        if "label" in row:
            labels.append(int(row["label"]))
            scores.append(score)
    metrics = evaluate(np.asarray(labels), np.asarray(scores)) if labels else None
    return model, scored, metrics


def write_metrics(path: str | Path, metrics: dict[str, float]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
