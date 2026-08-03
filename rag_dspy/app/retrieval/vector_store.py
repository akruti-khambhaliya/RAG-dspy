import json
import logging
from pathlib import Path
from typing import List, Optional, Tuple

import chromadb
from chromadb.config import Settings

from rag_dspy.app.ingestion.chunker import Chunk

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, embedding_dim: int, index_path: Optional[Path] = None, collection_name: str = "rag_chunks"):
        self.embedding_dim = embedding_dim
        self.index_path = index_path or Path("data/chroma_db")
        self.collection_name = collection_name
        self.persist_directory = self._resolve_persist_directory(self.index_path)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.Client(
            Settings(
                persist_directory=str(self.persist_directory),
                is_persistent=True,
            )
        )
        self.collection = self.client.get_or_create_collection(name=self.collection_name)
        self.chunks: List[Chunk] = []

    @staticmethod
    def _resolve_persist_directory(index_path: Path) -> Path:
        if index_path.suffix and index_path.name != index_path.stem:
            return index_path.parent / index_path.stem
        return index_path

    def add(self, embeddings: List[List[float]], chunks: List[Chunk]) -> None:
        if not embeddings or not chunks or len(embeddings) != len(chunks):
            logger.warning("No embeddings added or mismatch count.")
            return

        logger.info("Adding %s chunks to vector store", len(chunks))

        docs = [chunk.text for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]
        ids = [
            f"{chunk.metadata.get('source', 'unknown')}|{chunk.metadata.get('chunk_id', idx)}"
            for idx, chunk in enumerate(chunks)
        ]

        try:
            self.collection.add(ids=ids, documents=docs, metadatas=metadatas, embeddings=embeddings)
        except Exception:
            self.collection.upsert(ids=ids, documents=docs, metadatas=metadatas, embeddings=embeddings)

        self.chunks.extend(chunks)
        logger.info("Added %s embeddings to Chromadb collection.", len(embeddings))

    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Tuple[Chunk, float]]:
        if not query_embedding:
            logger.info("Vector search skipped because query embedding was empty")
            return []

        logger.info("Running vector search for top_k=%s", top_k)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        matches = [
            (Chunk(text=doc, metadata=meta or {}), float(distance))
            for doc, meta, distance in zip(documents, metadatas, distances)
            if doc is not None
        ]
        logger.info("Vector search returned %s matches", len(matches))
        return matches

    def clear(self) -> None:
        try:
            self.collection.delete(where={})
        except Exception as error:
            logger.warning("Failed to delete all collection entries with where filter: %s", error)
            try:
                ids = self.collection.get(include=["documents"]) ["ids"]
                if ids:
                    self.collection.delete(ids=ids)
            except Exception as fallback_error:
                logger.warning("Failed to delete collection entries by ids: %s", fallback_error)
        self.chunks = []
        self.collection = self.client.get_or_create_collection(name=self.collection_name)

    def save(self) -> None:
        logger.info("ChromaDB storage is persistent by default at %s", self.persist_directory)

    def load(self) -> None:
        if not self.persist_directory.exists():
            logger.warning("Chromadb persist directory missing or does not exist: %s", self.persist_directory)
            return
        self.client = chromadb.Client(
            Settings(
                persist_directory=str(self.persist_directory),
                is_persistent=True,
            )
        )
        self.collection = self.client.get_or_create_collection(name=self.collection_name)
        logger.info("Loaded Chromadb collection from %s", self.persist_directory)

    def save_chunks(self, output_path: Path) -> None:
        serialized = [
            {
                "text": chunk.text,
                "metadata": chunk.metadata,
            }
            for chunk in self.chunks
        ]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(serialized, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_chunks(self, input_path: Path) -> None:
        if not input_path.exists():
            logger.warning("Chunk store file not found: %s", input_path)
            return
        data = json.loads(input_path.read_text(encoding="utf-8"))
        self.chunks = [Chunk(text=item["text"], metadata=item["metadata"]) for item in data]
