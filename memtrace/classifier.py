"""
MIA Classifier – Logistic Regression over Heterogeneous Trajectory Features.

Trains a binary logistic regression classifier on the concatenated feature
vectors produced by FeatureExtractor. The classifier adaptively learns
per-dimension weights to maximise member / non-member separation while
mitigating distribution shifts from sample length and domain variation.
"""

import logging
import os
import pickle
from typing import Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class MIAClassifier:
    """
    Wrapper around scikit-learn LogisticRegression for membership inference.

    Uses L2 regularisation with liblinear solver – efficient and stable
    under limited auxiliary data (as few as 50 samples per class).

    Parameters
    ----------
    C          : inverse regularisation strength (larger = less regularisation)
    max_iter   : max iterations for the solver
    threshold  : decision threshold for binary membership prediction
    """

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 1000,
        threshold: float = 0.5,
    ) -> None:
        self.threshold = threshold
        self._scaler = StandardScaler()
        self._clf = LogisticRegression(
            C=C,
            max_iter=max_iter,
            solver="liblinear",
            class_weight="balanced",
            random_state=42,
        )
        self._fitted = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> "MIAClassifier":
        """
        Fit the classifier on labelled auxiliary feature vectors.

        Parameters
        ----------
        X_train : (N, D) feature matrix
        y_train : (N,) binary labels (1 = member, 0 = non-member)

        Returns
        -------
        self
        """
        if len(np.unique(y_train)) < 2:
            raise ValueError("Training data must contain both classes.")

        X_scaled = self._scaler.fit_transform(X_train)
        self._clf.fit(X_scaled, y_train)
        self._fitted = True

        logger.info(
            f"Classifier fitted on {len(y_train)} samples "
            f"({y_train.sum()} members, {(1-y_train).sum()} non-members)."
        )
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Return membership probability scores for each sample in X.

        Parameters
        ----------
        X : (N, D) feature matrix

        Returns
        -------
        proba : (N,) probability of being a member
        """
        self._check_fitted()
        X_scaled = self._scaler.transform(X)
        return self._clf.predict_proba(X_scaled)[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Binary membership predictions using the stored threshold."""
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def predict_single(self, x: np.ndarray) -> Tuple[int, float]:
        """
        Predict membership for a single feature vector.

        Returns
        -------
        (label, probability) : (int, float)
        """
        proba = self.predict_proba(x.reshape(1, -1))[0]
        label = int(proba >= self.threshold)
        return label, float(proba)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Serialise the fitted classifier and scaler to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {"clf": self._clf, "scaler": self._scaler,
                 "threshold": self.threshold, "fitted": self._fitted},
                f,
            )
        logger.info(f"Classifier saved to {path}.")

    @classmethod
    def load(cls, path: str) -> "MIAClassifier":
        """Load a previously saved classifier."""
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls(threshold=state["threshold"])
        obj._clf = state["clf"]
        obj._scaler = state["scaler"]
        obj._fitted = state["fitted"]
        logger.info(f"Classifier loaded from {path}.")
        return obj

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(
                "Classifier has not been fitted yet. Call .fit() first."
            )
