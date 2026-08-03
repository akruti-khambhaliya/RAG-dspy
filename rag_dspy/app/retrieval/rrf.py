from typing import Dict, List, Tuple

from rag_dspy.app.ingestion.chunker import Chunk


class ReciprocalRankFusion:
    def __init__(self, k: int = 60):
        self.k = k

    def merge(self, vector_results: List[Tuple[Chunk, float]], keyword_results: List[Tuple[Chunk, float]]) -> List[Tuple[Chunk, float]]:
        scores: Dict[str, float] = {}
        results_by_id: Dict[str, Chunk] = {}

        for rank, (chunk, _) in enumerate(vector_results, start=1):
            key = self._chunk_key(chunk)
            scores[key] = scores.get(key, 0.0) + 1.0 / (self.k + rank)
            results_by_id[key] = chunk

        for rank, (chunk, _) in enumerate(keyword_results, start=1):
            key = self._chunk_key(chunk)
            scores[key] = scores.get(key, 0.0) + 1.0 / (self.k + rank)
            results_by_id[key] = chunk

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return [(results_by_id[key], score) for key, score in ranked]

    @staticmethod
    def _chunk_key(chunk: Chunk) -> str:
        return f"{chunk.metadata.get('source')}|{chunk.metadata.get('chunk_id')}"
