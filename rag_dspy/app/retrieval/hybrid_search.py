import logging
from typing import List, Tuple

from rag_dspy.app.ingestion.chunker import Chunk
from rag_dspy.app.retrieval.keyword_search import KeywordSearch
from rag_dspy.app.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


class HybridSearch:
    def __init__(self, vector_store: VectorStore, keyword_search: KeywordSearch):
        self.vector_store = vector_store
        self.keyword_search = keyword_search

    def search(self, query: str, query_embedding: list, top_k: int = 5) -> dict:
        logger.info("Combining vector and keyword search results for query: %s", query)
        vector_results = self.vector_store.search(query_embedding, top_k=top_k)
        keyword_results = self.keyword_search.search(query, top_k=top_k)
        return {
            "vector": vector_results,
            "keyword": keyword_results,
        }
