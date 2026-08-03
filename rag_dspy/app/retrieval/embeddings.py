import logging
from typing import List

from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed_text(self, text: str) -> List[float]:
        if not text:
            logger.info("Embedding request skipped because text was empty")
            return []
        try:
            logger.info("Embedding text with model %s", self.model_name)
            return self.model.encode(text, convert_to_numpy=True).tolist()
        except Exception as error:
            logger.error("Embedding text failed: %s", error)
            return []

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            logger.info("Embedding document batch skipped because input was empty")
            return []
        try:
            logger.info("Embedding %s documents with model %s", len(texts), self.model_name)
            return self.model.encode(texts, convert_to_numpy=True).tolist()
        except Exception as error:
            logger.error("Embedding documents failed: %s", error)
            return []
