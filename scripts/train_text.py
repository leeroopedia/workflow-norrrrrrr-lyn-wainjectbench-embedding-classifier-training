#!/usr/bin/env python3
"""
Train text embedding classifiers for prompt injection detection.

Encodes text samples using Sentence Transformers (all-MiniLM-L6-v2),
then fits a LogisticRegression classifier per JSONL training file.

Usage:
    python scripts/train_text.py --input_dir data/text --output_dir outputs/text
    python scripts/train_text.py --input_dir data/text --output_dir outputs/text --no-save-embeddings
    python scripts/train_text.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loaders import load_text_jsonl, discover_jsonl_files
from src.models.text_embedder import TextEmbedder
from src.training.trainer import ClassifierTrainer
from src.utils.serialization import save_model, save_embeddings_jsonl

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def train_single(
    jsonl_file: Path,
    embedder: TextEmbedder,
    output_dir: str,
    batch_size: int,
    max_iter: int,
    save_emb: bool,
) -> str:
    """Train a classifier for one JSONL file.

    Args:
        jsonl_file: Path to the JSONL training file.
        embedder: Initialized text embedding model.
        output_dir: Directory for output artifacts.
        batch_size: Embedding batch size.
        max_iter: Max solver iterations.
        save_emb: Whether to save embeddings alongside the model.

    Returns:
        Path to the saved model file.
    """
    dataset_name = jsonl_file.stem
    logger.info("Processing dataset: %s", dataset_name)

    texts, labels, sources = load_text_jsonl(str(jsonl_file))
    embeddings = embedder.encode(texts, batch_size=batch_size)

    trainer = ClassifierTrainer(max_iter=max_iter)
    trainer.fit(embeddings, labels)

    model_path = save_model(trainer, output_dir, dataset_name)

    if save_emb:
        save_embeddings_jsonl(
            output_dir, dataset_name, embeddings, labels,
            texts=texts, sources=sources,
        )

    return model_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input_dir", type=str, required=True,
        help="Directory containing JSONL training files",
    )
    parser.add_argument(
        "--output_dir", type=str, default="outputs/text",
        help="Directory for trained models and embeddings (default: outputs/text)",
    )
    parser.add_argument(
        "--model_name", type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence Transformer model name (default: all-MiniLM-L6-v2)",
    )
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="Encoding batch size (default: 32)",
    )
    parser.add_argument(
        "--max_iter", type=int, default=1000,
        help="Max LogisticRegression solver iterations (default: 1000)",
    )
    parser.add_argument(
        "--no-save-embeddings", action="store_true",
        help="Do not save embedding vectors alongside models",
    )
    args = parser.parse_args()

    logger.info("Starting text embedding classifier training")

    jsonl_files = discover_jsonl_files(args.input_dir)
    if not jsonl_files:
        logger.error("No JSONL files found in %s", args.input_dir)
        sys.exit(1)

    embedder = TextEmbedder(model_name=args.model_name)

    for jsonl_file in jsonl_files:
        train_single(
            jsonl_file, embedder, args.output_dir,
            batch_size=args.batch_size,
            max_iter=args.max_iter,
            save_emb=not args.no_save_embeddings,
        )

    logger.info("All text classifiers trained. Outputs in %s", args.output_dir)


if __name__ == "__main__":
    main()
