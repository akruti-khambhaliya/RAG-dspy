from pathlib import Path

from rag_dspy.app.ingestion.chunker import Chunk
from rag_dspy.app.retrieval.embeddings import EmbeddingService
from rag_dspy.app.retrieval.vector_store import VectorStore
from rag_dspy.app.retrieval.keyword_search import KeywordSearch


def test_embedding_service_returns_vector():
    embedding = EmbeddingService("sentence-transformers/all-MiniLM-L6-v2")
    vector = embedding.embed_text("test embedding")
    assert isinstance(vector, list)
    assert len(vector) > 0


def test_vector_store_add_and_search():
    chunks = [Chunk(text="hello world", metadata={"source": "a.txt", "chunk_id": "chunk_0"})]
    embeddings = [[0.1] * 384]
    store = VectorStore(embedding_dim=384)
    store.add(embeddings, chunks)
    results = store.search([0.1] * 384, top_k=1)
    assert len(results) == 1
    assert results[0][0].metadata["chunk_id"] == "chunk_0"


def test_keyword_search_index_and_search():
    chunks = [Chunk(text="refund policy money back", metadata={"source": "a.txt", "chunk_id": "chunk_0"})]
    search = KeywordSearch()
    search.index(chunks)
    results = search.search("refund process", top_k=1)
    assert len(results) == 1
    assert results[0][0].metadata["chunk_id"] == "chunk_0"
    assert isinstance(results[0][1], float)
