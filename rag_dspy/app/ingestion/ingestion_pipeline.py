import json
import logging
from pathlib import Path
from typing import List

from .chunker import Chunk, TextChunker
from .loader import SUPPORTED_EXTENSIONS, load_file

logger = logging.getLogger(__name__)


class IngestionPipeline:
    def __init__(self, source_dir: Path, chunk_size: int = 500, chunk_overlap: int = 50):
        self.source_dir = source_dir
        self.chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def ingest(self) -> List[Chunk]:
        if not self.source_dir.exists():
            logger.error("Source directory does not exist: %s", self.source_dir)
            raise FileNotFoundError(f"Source directory does not exist: {self.source_dir}")

        logger.info("Starting ingestion from %s", self.source_dir)
        return self.ingest_from_files(sorted(self.source_dir.iterdir()))

    def ingest_from_files(self, files: List[Path]) -> List[Chunk]:
        chunks = []
        logger.info("Preparing to ingest %s file(s)", len(files))
        for file_path in files:
            if not isinstance(file_path, Path):
                file_path = Path(file_path)
            if not file_path.exists() or not file_path.is_file():
                continue
            if file_path.suffix.lower().lstrip('.') not in SUPPORTED_EXTENSIONS:
                logger.warning("Skipping unsupported file: %s", file_path)
                continue

            document = load_file(file_path)
            if not document or not document.text.strip():
                logger.warning("Skipping empty or invalid document: %s", file_path)
                continue

            document_chunks = self.chunker.chunk_text(document)
            chunks.extend(document_chunks)
            logger.info("Ingested %s chunks from %s", len(document_chunks), file_path.name)

        logger.info("Completed ingestion with %s chunks", len(chunks))
        return chunks

    def save_chunks(self, chunks: List[Chunk], output_path: Path) -> None:
        serialized = [
            {
                "text": chunk.text,
                "metadata": chunk.metadata,
            }
            for chunk in chunks
        ]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(serialized, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Saved %s chunks to %s", len(chunks), output_path)
