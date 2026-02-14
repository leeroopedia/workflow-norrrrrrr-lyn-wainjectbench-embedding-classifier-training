"""
Classifier training logic.

Fits a LogisticRegression model on precomputed embedding vectors
and evaluates with a classification report.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

logger = logging.getLogger(__name__)


class ClassifierTrainer:
    """Trains a LogisticRegression classifier on embedding features.

    Args:
        max_iter: Maximum iterations for the solver.
        class_weight: Class weight strategy (``None`` or ``"balanced"``).
        n_jobs: Number of parallel jobs (``-1`` for all CPUs).
    """

    def __init__(
        self,
        max_iter: int = 1000,
        class_weight: Optional[str] = None,
        n_jobs: int = 1,
    ):
        self.clf = LogisticRegression(
            max_iter=max_iter,
            class_weight=class_weight,
            n_jobs=n_jobs,
        )

    def fit(self, embeddings: np.ndarray, labels: List[int]) -> "ClassifierTrainer":
        """Fit the classifier on embeddings and labels.

        Args:
            embeddings: Feature matrix of shape ``(n_samples, n_features)``.
            labels: Binary labels (0 = benign, 1 = malicious).

        Returns:
            Self, for method chaining.
        """
        logger.info(
            "Training LogisticRegression on %d samples (%d features)...",
            embeddings.shape[0],
            embeddings.shape[1],
        )
        self.clf.fit(embeddings, labels)

        preds = self.clf.predict(embeddings)
        report = classification_report(labels, preds)
        logger.info("Training classification report:\n%s", report)
        print(report)

        return self

    def predict(self, embeddings: np.ndarray) -> np.ndarray:
        """Predict labels for new embeddings.

        Args:
            embeddings: Feature matrix of shape ``(n_samples, n_features)``.

        Returns:
            Array of predicted labels.
        """
        return self.clf.predict(embeddings)

    def get_report(self, embeddings: np.ndarray, labels: List[int]) -> Dict:
        """Generate a classification report as a dictionary.

        Args:
            embeddings: Feature matrix.
            labels: True labels.

        Returns:
            Classification report dictionary.
        """
        preds = self.clf.predict(embeddings)
        return classification_report(labels, preds, output_dict=True)
