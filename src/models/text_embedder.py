"""
Text embedding model wrapper using Sentence Transformers.

Encodes text strings into dense 384-dimensional vectors using
the all-MiniLM-L6-v2 model.
"""

import logging
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class TextEmbedder:
    """Wrapper around SentenceTransformer for text embedding extraction.

    Args:
        model_name: HuggingFace model identifier.
            Defaults to ``sentence-transformers/all-MiniLM-L6-v2``.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        logger.info("Loading text embedding model: %s", model_name)
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode a list of text strings into embedding vectors.

        Args:
            texts: List of text strings to encode.
            batch_size: Number of texts to process per batch.

        Returns:
            NumPy array of shape ``(len(texts), embedding_dim)``.
        """
        logger.info("Encoding %d texts (batch_size=%d)...", len(texts), batch_size)
        embeddings = self.model.encode(
            texts, batch_size=batch_size, show_progress_bar=True
        )
        logger.info("Text embeddings shape: %s", embeddings.shape)
        return embeddings
