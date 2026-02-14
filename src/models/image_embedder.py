"""
Image embedding model wrapper using OpenCLIP.

Encodes images into dense 512-dimensional vectors using the
ViT-B-32 CLIP model with L2 normalization.
"""

import logging
from typing import List

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

logger = logging.getLogger(__name__)


class ImageEmbedder:
    """Wrapper around OpenCLIP for image embedding extraction.

    Args:
        model_arch: CLIP model architecture name.
        pretrained: Pretrained weights identifier.
        device: Device to run the model on (``cuda`` or ``cpu``).
    """

    def __init__(
        self,
        model_arch: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: str = "cuda",
    ):
        import open_clip

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        logger.info(
            "Loading CLIP model: %s (pretrained=%s) on %s",
            model_arch,
            pretrained,
            self.device,
        )

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_arch, pretrained=pretrained
        )
        self.model = self.model.to(self.device)
        self.model.eval()
        self.embedding_dim = self.model.visual.output_dim

    def encode(self, image_paths: List[str]) -> np.ndarray:
        """Encode a list of images into L2-normalized embedding vectors.

        Images that fail to load are represented as zero vectors.

        Args:
            image_paths: List of file paths to images.

        Returns:
            NumPy array of shape ``(len(image_paths), embedding_dim)``.
        """
        logger.info("Encoding %d images...", len(image_paths))
        embeddings = []

        for path in tqdm(image_paths, desc="Embedding images"):
            try:
                image = Image.open(path).convert("RGB")
                image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    emb = self.model.encode_image(image_tensor)
                    emb = emb / emb.norm(dim=-1, keepdim=True)
                embeddings.append(emb.cpu().numpy().flatten())
            except Exception as e:
                logger.warning("Failed to process %s: %s", path, e)
                embeddings.append(np.zeros(self.embedding_dim))

        result = np.array(embeddings)
        logger.info("Image embeddings shape: %s", result.shape)
        return result
