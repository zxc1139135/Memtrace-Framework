"""
MemTrace: Full attack pipeline (Algorithm 1).
"""

import logging
import os
from typing import Dict, List, Optional, Tuple

import torch

from config import ExperimentConfig
from continuum import RecallCreationContinuum, select_creation_exemplars, select_recall_exemplars
from models import load_model_and_tokenizer
from scoring import MembershipScorer
from trajectory import TrajectoryExtractor
from utils import ensure_dir, get_device, set_seed

logger = logging.getLogger(__name__)


class MemTrace:
    """Three-stage MemTrace attack pipeline."""

    def __init__(self, config: ExperimentConfig, model=None, tokenizer=None):
        self.config = config
        self.mt_cfg = config.memtrace
        self.model_cfg = config.model_config
        self.device = get_device(self.mt_cfg.device)

        set_seed(self.mt_cfg.seed)

        if model is None or tokenizer is None:
            model, tokenizer = load_model_and_tokenizer(
                self.model_cfg,
                cache_dir=config.cache_dir,
                device=str(self.device),
            )

        self.model = model
        self.tokenizer = tokenizer
        self.extractor = TrajectoryExtractor(
            self.model,
            self.tokenizer,
            self.model_cfg,
            self.mt_cfg,
            self.device,
        )
        self.continuum = RecallCreationContinuum()
        self.scorer: Optional[MembershipScorer] = None
        self._is_setup = False

    def setup(
        self,
        public_pool: Optional[List[str]] = None,
        creation_candidates: Optional[List[str]] = None,
        recall_exemplars: Optional[List[str]] = None,
        creation_exemplars: Optional[List[str]] = None,
        save_path: Optional[str] = None,
    ) -> None:
        """Build the Recall-Creation Continuum once."""
        logger.info("=" * 60)
        logger.info("MemTrace Setup: Building Recall-Creation Continuum")
        logger.info("=" * 60)

        if recall_exemplars is None:
            if public_pool is None:
                raise ValueError("Provide either recall_exemplars or public_pool.")
            recall_exemplars = select_recall_exemplars(
                self.model,
                self.tokenizer,
                public_pool,
                k=self.mt_cfg.k_exemplars,
                top_k_prefilter=self.mt_cfg.top_k_prefilter,
                device=self.device,
                max_length=self.mt_cfg.finetune_max_len,
            )

        if creation_exemplars is None:
            if creation_candidates is None:
                raise ValueError("Provide either creation_exemplars or creation_candidates.")
            creation_exemplars = select_creation_exemplars(
                self.model,
                self.tokenizer,
                creation_candidates,
                l=self.mt_cfg.l_exemplars,
                device=self.device,
                max_length=self.mt_cfg.finetune_max_len,
            )

        logger.info("Recall exemplars: %d", len(recall_exemplars))
        logger.info("Creation exemplars: %d", len(creation_exemplars))

        logger.info("Extracting recall exemplar trajectories...")
        recall_embs = self.extractor.extract_batch(recall_exemplars, show_progress=True)

        logger.info("Extracting creation exemplar trajectories...")
        creation_embs = self.extractor.extract_batch(creation_exemplars, show_progress=True)

        self.continuum.build(
            recall_embeddings=recall_embs,
            creation_embeddings=creation_embs,
            K=self.mt_cfg.K,
            layer_indices=self.extractor.layer_indices,
            hidden_dim=self.model_cfg.ffn_dim,
        )
        self.scorer = MembershipScorer(
            self.continuum,
            threshold=self.mt_cfg.membership_threshold,
            clamp_for_predictions=self.mt_cfg.clamp_scores_for_predictions,
            clamp_for_evaluation=self.mt_cfg.clamp_scores_for_evaluation,
        )
        self._is_setup = True

        if save_path:
            directory = os.path.dirname(save_path)
            if directory:
                ensure_dir(directory)
            self.continuum.save(save_path)

        logger.info("Setup complete.")

    def load_continuum(self, path: str) -> None:
        self.continuum.load(path)
        self.scorer = MembershipScorer(
            self.continuum,
            threshold=self.mt_cfg.membership_threshold,
            clamp_for_predictions=self.mt_cfg.clamp_scores_for_predictions,
            clamp_for_evaluation=self.mt_cfg.clamp_scores_for_evaluation,
        )
        self._is_setup = True

    def infer(
        self,
        texts: List[str],
        return_predictions: bool = True,
        show_progress: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Run per-sample inference on a list of texts."""
        if not self._is_setup:
            raise RuntimeError("Call setup() or load_continuum() before infer().")

        embeddings = self.extractor.extract_batch(texts, show_progress=show_progress)
        eval_scores, preds = self.scorer.predict(embeddings)
        raw_scores = self.scorer.raw_score(embeddings)

        result = {
            "scores": eval_scores,
            "raw_scores": raw_scores,
            "prediction_scores": self.scorer.score_for_prediction(embeddings),
            "embeddings": embeddings,
        }
        if return_predictions:
            result["predictions"] = preds
        return result

    def infer_single(self, text: str) -> Tuple[float, int]:
        result = self.infer([text], return_predictions=True)
        return float(result["scores"][0].item()), int(result["predictions"][0].item())

    def save_continuum(self, path: str) -> None:
        directory = os.path.dirname(path)
        if directory:
            ensure_dir(directory)
        self.continuum.save(path)
