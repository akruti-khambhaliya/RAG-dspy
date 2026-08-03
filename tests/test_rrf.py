from rag_dspy.app.ingestion.chunker import Chunk
from rag_dspy.app.retrieval.rrf import ReciprocalRankFusion


def test_rrf_merges_results():
    chunk_a = Chunk(text="a", metadata={"source": "a.txt", "chunk_id": "chunk_0"})
    chunk_b = Chunk(text="b", metadata={"source": "b.txt", "chunk_id": "chunk_0"})
    rrf = ReciprocalRankFusion(k=60)
    merged = rrf.merge([(chunk_a, 1.0)], [(chunk_b, 2.0), (chunk_a, 3.0)])
    assert merged[0][0].metadata["chunk_id"] == "chunk_0"
    assert len(merged) == 2
