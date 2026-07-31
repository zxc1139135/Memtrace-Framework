from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class ContinuumModel:
    mean: np.ndarray
    scale: np.ndarray
    selected: np.ndarray
    recall_centroid: np.ndarray
    creation_centroid: np.ndarray
    direction: np.ndarray
    distance: float

    @classmethod
    def fit(
        cls,
        recall_embeddings: np.ndarray,
        creation_embeddings: np.ndarray,
        kappa: float = 0.01,
        eps: float = 1e-6,
    ) -> "ContinuumModel":
        recall = np.asarray(recall_embeddings, dtype=np.float32)
        creation = np.asarray(creation_embeddings, dtype=np.float32)
        if recall.ndim != 2 or creation.ndim != 2 or recall.shape[1] != creation.shape[1]:
            raise ValueError("Endpoint embeddings must be two matrices with equal width.")
        if recall.shape[0] < 1 or creation.shape[0] < 1:
            raise ValueError("Both endpoint sets must be non-empty.")
        if not 0.0 < kappa <= 1.0:
            raise ValueError("kappa must be in (0, 1].")

        combined = np.concatenate([recall, creation], axis=0)
        mean = combined.mean(axis=0)
        scale = combined.std(axis=0)
        scale = np.where(scale < eps, 1.0, scale).astype(np.float32)
        recall_z = (recall - mean) / scale
        creation_z = (creation - mean) / scale
        recall_centroid_full = recall_z.mean(axis=0)
        creation_centroid_full = creation_z.mean(axis=0)
        full_delta = creation_centroid_full - recall_centroid_full

        count = max(1, int(np.floor(kappa * full_delta.size)))
        selected = np.argpartition(np.abs(full_delta), -count)[-count:]
        selected = selected[np.argsort(-np.abs(full_delta[selected]))].astype(np.int64)
        recall_centroid = recall_centroid_full[selected].astype(np.float32)
        creation_centroid = creation_centroid_full[selected].astype(np.float32)
        delta = creation_centroid - recall_centroid
        distance = float(np.linalg.norm(delta))
        if distance <= eps:
            raise ValueError("Recall and creation centroids are not separated.")
        direction = (delta / distance).astype(np.float32)
        return cls(mean, scale, selected, recall_centroid, creation_centroid, direction, distance)

    def score(self, embedding: np.ndarray) -> float:
        values = np.asarray(embedding, dtype=np.float32)
        if values.ndim != 1 or values.shape[0] != self.mean.shape[0]:
            raise ValueError("Embedding width does not match the calibrated model.")
        standardized = (values - self.mean) / self.scale
        local = standardized[self.selected]
        projection = float((local - self.recall_centroid) @ self.direction)
        return float(np.clip(1.0 - projection / self.distance, 0.0, 1.0))

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output,
            mean=self.mean,
            scale=self.scale,
            selected=self.selected,
            recall_centroid=self.recall_centroid,
            creation_centroid=self.creation_centroid,
            direction=self.direction,
            distance=np.asarray(self.distance, dtype=np.float32),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ContinuumModel":
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(
                mean=data["mean"],
                scale=data["scale"],
                selected=data["selected"],
                recall_centroid=data["recall_centroid"],
                creation_centroid=data["creation_centroid"],
                direction=data["direction"],
                distance=float(data["distance"]),
            )
