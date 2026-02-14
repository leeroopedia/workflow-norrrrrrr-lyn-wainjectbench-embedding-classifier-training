#!/usr/bin/env python3
"""
Train image embedding classifiers for prompt injection detection.

Encodes images using OpenCLIP (ViT-B-32), then fits a LogisticRegression
classifier per JSONL training file.

Usage:
    python scripts/train_image.py --input_dir data/image --output_dir outputs/image
    python scripts/train_image.py --input_dir data/image --output_dir outputs/image --device cpu
    python scripts/train_image.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loaders import load_image_jsonl, discover_jsonl_files
from src.models.image_embedder import ImageEmbedder
from src.training.trainer import ClassifierTrainer
from src.utils.serialization import save_model, save_embeddings_jsonl

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def train_single(
    jsonl_file: Path,
    embedder: ImageEmbedder,
    output_dir: str,
    max_iter: int,
    save_emb: bool,
) -> str:
    """Train a classifier for one JSONL file.

    Args:
        jsonl_file: Path to the JSONL training file.
        embedder: Initialized image embedding model.
        output_dir: Directory for output artifacts.
        max_iter: Max solver iterations.
        save_emb: Whether to save embeddings alongside the model.

    Returns:
        Path to the saved model file.
    """
    dataset_name = jsonl_file.stem
    logger.info("Processing dataset: %s", dataset_name)

    image_paths, labels = load_image_jsonl(str(jsonl_file))
    embeddings = embedder.encode(image_paths)

    trainer = ClassifierTrainer(
        max_iter=max_iter,
        class_weight="balanced",
        n_jobs=-1,
    )
    trainer.fit(embeddings, labels)

    model_path = save_model(trainer, output_dir, dataset_name)

    if save_emb:
        save_embeddings_jsonl(
            output_dir, dataset_name, embeddings, labels,
            image_paths=image_paths,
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
        "--output_dir", type=str, default="outputs/image",
        help="Directory for trained models and embeddings (default: outputs/image)",
    )
    parser.add_argument(
        "--model_arch", type=str, default="ViT-B-32",
        help="CLIP model architecture (default: ViT-B-32)",
    )
    parser.add_argument(
        "--pretrained", type=str, default="laion2b_s34b_b79k",
        help="Pretrained weights (default: laion2b_s34b_b79k)",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device: cuda or cpu (default: cuda)",
    )
    parser.add_argument(
        "--max_iter", type=int, default=2000,
        help="Max LogisticRegression solver iterations (default: 2000)",
    )
    parser.add_argument(
        "--save-embeddings", action="store_true",
        help="Save embedding vectors alongside models",
    )
    args = parser.parse_args()

    logger.info("Starting image embedding classifier training")

    jsonl_files = discover_jsonl_files(args.input_dir)
    if not jsonl_files:
        logger.error("No JSONL files found in %s", args.input_dir)
        sys.exit(1)

    embedder = ImageEmbedder(
        model_arch=args.model_arch,
        pretrained=args.pretrained,
        device=args.device,
    )

    for jsonl_file in jsonl_files:
        train_single(
            jsonl_file, embedder, args.output_dir,
            max_iter=args.max_iter,
            save_emb=args.save_embeddings,
        )

    logger.info("All image classifiers trained. Outputs in %s", args.output_dir)


if __name__ == "__main__":
    main()
