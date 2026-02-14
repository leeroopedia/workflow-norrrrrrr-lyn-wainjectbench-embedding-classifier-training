"""
Model and embedding serialization utilities.

Handles saving trained classifiers and optional embedding exports.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np

logger = logging.getLogger(__name__)


def save_model(clf, output_dir: str, dataset_name: str) -> str:
    """Save a trained classifier to disk using joblib.

    Args:
        clf: The fitted sklearn classifier (or ClassifierTrainer).
        output_dir: Directory to save the model file.
        dataset_name: Base name for the output file (without extension).

    Returns:
        Path to the saved model file.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    model_file = output_path / f"{dataset_name}_logreg.pkl"

    # Support both ClassifierTrainer wrapper and raw sklearn classifier
    model_obj = getattr(clf, "clf", clf)
    joblib.dump(model_obj, model_file)
    logger.info("Model saved: %s", model_file)
    return str(model_file)


def save_embeddings_jsonl(
    output_dir: str,
    dataset_name: str,
    embeddings: np.ndarray,
    labels: List[int],
    texts: Optional[List[str]] = None,
    sources: Optional[List[str]] = None,
    image_paths: Optional[List[str]] = None,
) -> str:
    """Save embeddings and metadata to a JSONL file.

    Args:
        output_dir: Directory to save the file.
        dataset_name: Base name for the output file.
        embeddings: Embedding matrix of shape ``(n_samples, dim)``.
        labels: List of integer labels.
        texts: Optional list of text strings (text modality).
        sources: Optional list of source identifiers (text modality).
        image_paths: Optional list of image paths (image modality).

    Returns:
        Path to the saved embeddings file.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    emb_file = output_path / f"{dataset_name}_embeddings.jsonl"

    with open(emb_file, "w", encoding="utf-8") as fout:
        for i in range(len(labels)):
            entry: Dict = {
                "embedding": embeddings[i].tolist(),
                "label": labels[i],
            }
            if texts is not None:
                entry["text"] = texts[i]
            if sources is not None:
                entry["source"] = sources[i]
            if image_paths is not None:
                entry["path"] = image_paths[i]
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")

    logger.info("Embeddings saved: %s", emb_file)
    return str(emb_file)
