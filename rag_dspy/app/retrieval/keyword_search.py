import json
import logging
from pathlib import Path
from typing import List, Optional, Tuple

from rank_bm25 import BM25Okapi
from rag_dspy.app.ingestion.chunker import Chunk

logger = logging.getLogger(__name__)


class KeywordSearch:
    def __init__(self):
        self.chunks: List[Chunk] = []
        self.bm25 = None

    def index(self, chunks: List[Chunk]) -> None:
        self.chunks = chunks
        logger.info("Building keyword index with %s chunks", len(chunks))
        tokenized = [self._tokenize(chunk.text) for chunk in chunks]
        if tokenized:
            self.bm25 = BM25Okapi(tokenized)
            logger.info("Built BM25 index for %s chunks.", len(chunks))
        else:
            self.bm25 = None

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        if not self.bm25 or not query.strip():
            logger.info("Keyword search skipped because no index or empty query")
            return []

        logger.info("Running keyword search for query: %s", query)
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in ranked_indices]

    def save(self, output_path: Path) -> None:
        serialized = [
            {
                "text": chunk.text,
                "metadata": chunk.metadata,
            }
            for chunk in self.chunks
        ]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(serialized, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self, input_path: Path) -> None:
        if not input_path.exists():
            logger.warning("Keyword document store not found: %s", input_path)
            return
        data = json.loads(input_path.read_text(encoding="utf-8"))
        self.chunks = [Chunk(text=item["text"], metadata=item["metadata"]) for item in data]
        logger.info("Loaded %s keyword-search chunks from %s", len(self.chunks), input_path)
        tokenized = [self._tokenize(chunk.text) for chunk in self.chunks]
        if tokenized:
            self.bm25 = BM25Okapi(tokenized)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return [word.lower() for word in text.split() if word.strip()]
