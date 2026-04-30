"""
Baseline MIA methods for comparison.
"""

import logging
import zlib
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from utils import compute_entropy, compute_loss, compute_token_log_probs

logger = logging.getLogger(__name__)


class BaseMIA(ABC):
    def __init__(self, model, tokenizer, device: torch.device, max_length: int = 512):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length

    @abstractmethod
    def score(self, texts: List[str]) -> np.ndarray:
        pass

    def _tokenize(self, text: str) -> torch.Tensor:
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )
        return enc["input_ids"].to(self.device)


class LossThreshold(BaseMIA):
    @torch.no_grad()
    def score(self, texts: List[str]) -> np.ndarray:
        scores = []
        for text in texts:
            input_ids = self._tokenize(text)
            if input_ids.shape[1] < 2:
                scores.append(0.0)
                continue
            scores.append(-float(compute_loss(self.model, input_ids).item()))
        return np.asarray(scores, dtype=float)


class MinKPercentProb(BaseMIA):
    def __init__(self, model, tokenizer, device, max_length=512, k_percent: float = 20.0):
        super().__init__(model, tokenizer, device, max_length)
        self.k_percent = k_percent

    @torch.no_grad()
    def score(self, texts: List[str]) -> np.ndarray:
        scores = []
        for text in texts:
            input_ids = self._tokenize(text)
            if input_ids.shape[1] < 2:
                scores.append(0.0)
                continue
            log_probs = compute_token_log_probs(self.model, input_ids).squeeze(0)
            k = max(1, int(len(log_probs) * self.k_percent / 100))
            bottom_k = torch.topk(log_probs, k, largest=False).values
            scores.append(float(bottom_k.mean().item()))
        return np.asarray(scores, dtype=float)


class NeighborhoodAttack(BaseMIA):
    def __init__(self, model, tokenizer, device, max_length=512, num_neighbors: int = 10, mask_ratio: float = 0.15):
        super().__init__(model, tokenizer, device, max_length)
        self.num_neighbors = num_neighbors
        self.mask_ratio = mask_ratio

    def _generate_neighbor(self, text: str) -> str:
        words = text.split()
        if len(words) < 3:
            return text
        num_mask = max(1, int(len(words) * self.mask_ratio))
        idxs = np.random.choice(len(words), size=min(num_mask, len(words)), replace=False)
        for idx in idxs:
            upper = getattr(self.tokenizer, "vocab_size", 5000) or 5000
            random_id = int(np.random.randint(100, min(5000, upper)))
            repl = self.tokenizer.decode([random_id]).strip()
            words[idx] = repl or words[idx]
        return " ".join(words)

    @torch.no_grad()
    def score(self, texts: List[str]) -> np.ndarray:
        scores = []
        for text in texts:
            input_ids = self._tokenize(text)
            if input_ids.shape[1] < 2:
                scores.append(0.0)
                continue
            target_loss = float(compute_loss(self.model, input_ids).item())

            neighbor_losses = []
            for _ in range(self.num_neighbors):
                n_ids = self._tokenize(self._generate_neighbor(text))
                if n_ids.shape[1] < 2:
                    continue
                neighbor_losses.append(float(compute_loss(self.model, n_ids).item()))

            scores.append(float(np.mean(neighbor_losses) - target_loss) if neighbor_losses else 0.0)
        return np.asarray(scores, dtype=float)


class ZlibBaseline(BaseMIA):
    @torch.no_grad()
    def score(self, texts: List[str]) -> np.ndarray:
        scores = []
        for text in texts:
            input_ids = self._tokenize(text)
            if input_ids.shape[1] < 2:
                scores.append(0.0)
                continue
            loss = float(compute_loss(self.model, input_ids).item())
            zlib_len = len(zlib.compress(text.encode("utf-8")))
            zlib_entropy = zlib_len / max(len(text.encode("utf-8")), 1)
            scores.append(-(loss / max(zlib_entropy, 1e-8)))
        return np.asarray(scores, dtype=float)


class PARSINGBaseline(BaseMIA):
    def __init__(self, model, tokenizer, device, max_length=512):
        super().__init__(model, tokenizer, device, max_length)
        self.member_centroid: Optional[np.ndarray] = None
        self.nonmember_centroid: Optional[np.ndarray] = None

    def _extract_attributes(self, text: str) -> np.ndarray:
        input_ids = self._tokenize(text)
        if input_ids.shape[1] < 2:
            return np.zeros(5, dtype=np.float32)

        with torch.no_grad():
            loss = float(compute_loss(self.model, input_ids).item())
            entropy = float(compute_entropy(self.model, input_ids).item())
            conf = float(compute_token_log_probs(self.model, input_ids).mean().item())

        text_bytes = text.encode("utf-8")
        z_ratio = len(zlib.compress(text_bytes)) / max(len(text_bytes), 1)

        embeds = self.model.get_input_embeddings()(input_ids).detach()
        embeds.requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        outputs = self.model(inputs_embeds=embeds, labels=input_ids)
        outputs.loss.backward()
        grad_norm = float(embeds.grad.norm(dim=-1).mean().item())
        self.model.zero_grad(set_to_none=True)
        return np.asarray([-loss, conf, -entropy, -z_ratio, -grad_norm], dtype=np.float32)

    def fit(self, member_texts: List[str], nonmember_texts: List[str]) -> None:
        member_feats = np.stack([self._extract_attributes(t) for t in member_texts], axis=0)
        nonmember_feats = np.stack([self._extract_attributes(t) for t in nonmember_texts], axis=0)
        self.member_centroid = member_feats.mean(axis=0)
        self.nonmember_centroid = nonmember_feats.mean(axis=0)

    def score(self, texts: List[str]) -> np.ndarray:
        if self.member_centroid is None or self.nonmember_centroid is None:
            raise RuntimeError("Call fit() before scoring PARSING.")
        scores = []
        for text in texts:
            feat = self._extract_attributes(text)
            d_mem = np.linalg.norm(feat - self.member_centroid)
            d_non = np.linalg.norm(feat - self.nonmember_centroid)
            scores.append(float(d_non - d_mem))
        return np.asarray(scores, dtype=float)


class ProbeAttack(BaseMIA):
    def __init__(self, model, tokenizer, device, max_length=512):
        super().__init__(model, tokenizer, device, max_length)
        self._layer_clf: Dict[int, LogisticRegression] = {}
        self._best_layer: Optional[int] = None

    def _extract_hidden_states(self, text: str) -> List[np.ndarray]:
        input_ids = self._tokenize(text)
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, output_hidden_states=True)
        hidden_states = outputs.hidden_states[1:]
        return [hs[:, -1, :].squeeze(0).detach().cpu().numpy().astype(np.float32) for hs in hidden_states]

    def train_probes(self, member_texts: List[str], nonmember_texts: List[str], num_layers: Optional[int] = None):
        texts = member_texts + nonmember_texts
        labels = np.asarray([1] * len(member_texts) + [0] * len(nonmember_texts), dtype=int)

        feats_per_text = [self._extract_hidden_states(t) for t in texts]
        max_layers = len(feats_per_text[0])
        usable_layers = min(num_layers or max_layers, max_layers)

        best_acc = -1.0
        for layer_idx in range(usable_layers):
            X = np.stack([feat_list[layer_idx] for feat_list in feats_per_text], axis=0)
            clf = LogisticRegression(max_iter=1000)
            clf.fit(X, labels)
            acc = float((clf.predict(X) == labels).mean())
            self._layer_clf[layer_idx] = clf
            if acc > best_acc:
                best_acc = acc
                self._best_layer = layer_idx

        logger.info("Probe baseline selected layer %s with fit acc %.4f", self._best_layer, best_acc)

    def score(self, texts: List[str]) -> np.ndarray:
        if self._best_layer is None:
            raise RuntimeError("Call train_probes() first.")
        clf = self._layer_clf[self._best_layer]
        X = np.stack([self._extract_hidden_states(t)[self._best_layer] for t in texts], axis=0)
        return clf.predict_proba(X)[:, 1]


class NARTBaseline(BaseMIA):
    def __init__(self, model, tokenizer, device, max_length=512):
        super().__init__(model, tokenizer, device, max_length)
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None
        self._member_centroid: Optional[np.ndarray] = None
        self._nonmember_centroid: Optional[np.ndarray] = None

    def _extract_all_layer_features(self, text: str) -> np.ndarray:
        input_ids = self._tokenize(text)
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, output_hidden_states=True)
        hidden_states = outputs.hidden_states[1:]
        return np.concatenate(
            [hs[:, -1, :].squeeze(0).detach().cpu().numpy().astype(np.float32) for hs in hidden_states],
            axis=0,
        )

    def fit(self, member_texts: List[str], nonmember_texts: List[str]):
        member_feats = np.stack([self._extract_all_layer_features(t) for t in member_texts], axis=0)
        nonmember_feats = np.stack([self._extract_all_layer_features(t) for t in nonmember_texts], axis=0)

        joint = np.concatenate([member_feats, nonmember_feats], axis=0)
        self._mean = joint.mean(axis=0)
        self._std = joint.std(axis=0) + 1e-8

        member_norm = (member_feats - self._mean) / self._std
        nonmember_norm = (nonmember_feats - self._mean) / self._std
        self._member_centroid = member_norm.mean(axis=0)
        self._nonmember_centroid = nonmember_norm.mean(axis=0)

    def score(self, texts: List[str]) -> np.ndarray:
        if self._mean is None or self._std is None:
            raise RuntimeError("Call fit() first.")
        scores = []
        for text in texts:
            feat = self._extract_all_layer_features(text)
            feat = (feat - self._mean) / self._std
            d_mem = np.linalg.norm(feat - self._member_centroid)
            d_non = np.linalg.norm(feat - self._nonmember_centroid)
            scores.append(float(d_non - d_mem))
        return np.asarray(scores, dtype=float)


BASELINE_REGISTRY = {
    "loss_threshold": LossThreshold,
    "min_k_prob": MinKPercentProb,
    "neighborhood": NeighborhoodAttack,
    "zlib": ZlibBaseline,
    "parsing": PARSINGBaseline,
    "probe": ProbeAttack,
    "nart": NARTBaseline,
}
