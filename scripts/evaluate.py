#!/usr/bin/env python3
"""
Evaluate a trained embedding classifier on a held-out JSONL dataset.

Loads a serialized LogisticRegression model and runs predictions on
new data, printing a classification report.

Usage:
    python scripts/evaluate.py --model outputs/text/train_logreg.pkl \
        --input data/test.jsonl --modality text
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import joblib
import numpy as np

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.metrics import classification_report

from src.data.loaders import load_text_jsonl, load_image_jsonl

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model", type=str, required=True,
        help="Path to the trained .pkl classifier",
    )
    parser.add_argument(
        "--input", type=str, required=True,
        help="Path to a JSONL evaluation file",
    )
    parser.add_argument(
        "--modality", type=str, required=True, choices=["text", "image"],
        help="Modality: text or image",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device for image embeddings (default: cuda)",
    )
    args = parser.parse_args()

    logger.info("Loading classifier from %s", args.model)
    clf = joblib.load(args.model)

    if args.modality == "text":
        from src.models.text_embedder import TextEmbedder
        texts, labels, _ = load_text_jsonl(args.input)
        embedder = TextEmbedder()
        embeddings = embedder.encode(texts)
    else:
        from src.models.image_embedder import ImageEmbedder
        image_paths, labels = load_image_jsonl(args.input)
        embedder = ImageEmbedder(device=args.device)
        embeddings = embedder.encode(image_paths)

    preds = clf.predict(embeddings)
    report = classification_report(labels, preds)
    print(report)
    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
