from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class CandidateStats:
    text: str
    confidence: float
    entropy: float
    overlap: float = 0.0


def _zscore(values: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    scale = values.std()
    if scale < eps:
        return np.zeros_like(values)
    return (values - values.mean()) / scale


def select_recall(candidates: Iterable[CandidateStats], count: int) -> list[CandidateStats]:
    rows = list(candidates)
    if count < 1 or count > len(rows):
        raise ValueError("count must be within the candidate pool size.")
    confidence = _zscore(np.asarray([row.confidence for row in rows], dtype=np.float64))
    overlap = _zscore(np.asarray([row.overlap for row in rows], dtype=np.float64))
    ranking = np.argsort(-(confidence + overlap), kind="stable")
    return [rows[index] for index in ranking[:count]]


def select_creation(candidates: Iterable[CandidateStats], count: int) -> list[CandidateStats]:
    rows = list(candidates)
    if count < 1 or count > len(rows):
        raise ValueError("count must be within the candidate pool size.")
    entropy = _zscore(np.asarray([row.entropy for row in rows], dtype=np.float64))
    confidence = _zscore(np.asarray([row.confidence for row in rows], dtype=np.float64))
    ranking = np.argsort(-(entropy - confidence), kind="stable")
    return [rows[index] for index in ranking[:count]]
