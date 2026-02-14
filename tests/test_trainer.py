"""Tests for the classifier trainer."""

import numpy as np
import pytest

from src.training.trainer import ClassifierTrainer


def test_classifier_fit_and_predict():
    """Test that the trainer can fit and predict on simple data."""
    rng = np.random.RandomState(42)
    # Create linearly separable data
    X = np.vstack([
        rng.randn(50, 10) + 2,  # class 1
        rng.randn(50, 10) - 2,  # class 0
    ])
    y = [1] * 50 + [0] * 50

    trainer = ClassifierTrainer(max_iter=1000)
    trainer.fit(X, y)

    preds = trainer.predict(X)
    accuracy = (preds == np.array(y)).mean()
    assert accuracy > 0.9


def test_classifier_balanced_weights():
    """Test that balanced class weights are accepted."""
    rng = np.random.RandomState(42)
    X = rng.randn(20, 5)
    y = [1] * 5 + [0] * 15  # imbalanced

    trainer = ClassifierTrainer(max_iter=500, class_weight="balanced")
    trainer.fit(X, y)
    report = trainer.get_report(X, y)
    assert "0" in report
    assert "1" in report
