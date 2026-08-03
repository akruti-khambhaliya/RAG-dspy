from rag_dspy.app.ingestion.chunker import Chunk
from rag_dspy.app.retrieval.reranker import CrossEncoderReranker


def test_reranker_returns_ranked():
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    chunk = Chunk(text="refund policy details", metadata={"source": "a.txt", "chunk_id": "chunk_0"})
    ranked = reranker.rerank("refund policy", [(chunk, 0.0)], top_k=1)
    assert len(ranked) == 1
    assert ranked[0][0].metadata["chunk_id"] == "chunk_0"
