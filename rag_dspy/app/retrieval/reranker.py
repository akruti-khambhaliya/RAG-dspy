import logging
from typing import List, Tuple

from sentence_transformers import CrossEncoder

from rag_dspy.app.ingestion.chunker import Chunk

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, results: List[Tuple[Chunk, float]], top_k: int = 5) -> List[Tuple[Chunk, float]]:
        if not results:
            logger.info("Rerank skipped because results were empty")
            return []

        logger.info("Reranking %s results for query: %s", len(results), query)
        inputs = [(query, chunk.text) for chunk, _ in results]
        try:
            scores = self.model.predict(inputs)
        except Exception as error:
            logger.error("Cross-encoder rerank failed: %s", error)
            return results[:top_k]

        scored = [(chunk, float(score)) for (chunk, _), score in zip(results, scores)]
        ranked = sorted(scored, key=lambda item: item[1], reverse=True)
        logger.info("Rerank produced %s candidates", len(ranked[:top_k]))
        return ranked[:top_k]
