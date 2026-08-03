import logging
import re
from dataclasses import dataclass
from typing import List, Optional

from .loader import Document

logger = logging.getLogger(__name__)

@dataclass
class Chunk:
    text: str
    metadata: dict


class TextChunker:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _clean_text(self, text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"\n{2,}", "\n\n", text)

        paragraphs = []
        for paragraph in text.split("\n\n"):
            paragraph = paragraph.replace("\n", " ")
            paragraph = re.sub(r"\s+", " ", paragraph)
            paragraph = re.sub(r"\s+([.,;:!?])", r"\1", paragraph)
            paragraph = paragraph.strip()
            if paragraph:
                paragraphs.append(paragraph)

        return "\n\n".join(paragraphs).strip()

    def _find_previous_sentence_boundary(self, text: str, start: int, end: int) -> Optional[int]:
        segment = text[start:end]
        last_boundary = None
        for match in re.finditer(r"[.!?][\"']?(?=\s|$)", segment):
            last_boundary = start + match.end()
        return last_boundary

    def _find_next_sentence_boundary(self, text: str, end: int, max_end: int) -> Optional[int]:
        segment = text[end:max_end]
        match = re.search(r"[.!?][\"']?(?=\s|$)", segment)
        return end + match.end() if match else None

    def _find_previous_whitespace_boundary(self, text: str, start: int, end: int) -> Optional[int]:
        segment = text[start:end]
        for index in range(len(segment) - 1, -1, -1):
            if segment[index].isspace():
                return start + index
        return None

    def _adjust_start_for_overlap(self, text: str, desired_start: int, min_start: int) -> int:
        desired_start = max(desired_start, min_start)
        if desired_start <= min_start or text[desired_start].isspace():
            return desired_start

        whitespace = self._find_previous_whitespace_boundary(text, min_start, desired_start)
        if whitespace and whitespace > min_start:
            return whitespace + 1

        return desired_start

    def chunk_text(self, document: Document) -> List[Chunk]:
        source_name = document.metadata.get("source", "unknown")
        text = self._clean_text(document.text or "")
        if not text.strip():
            logger.info("No text to chunk for %s", source_name)
            return []

        logger.info(
            "Chunking document %s with chunk_size=%s overlap=%s and %s characters",
            source_name,
            self.chunk_size,
            self.chunk_overlap,
            len(text),
        )

        chunks = []
        start = 0
        chunk_id = 0
        text_length = len(text)

        while start < text_length:
            max_end = min(start + self.chunk_size, text_length)
            end = max_end

            if end < text_length:
                sentence_end = self._find_previous_sentence_boundary(text, start, end)
                if sentence_end and sentence_end > start and sentence_end - start >= self.chunk_size // 2:
                    end = sentence_end
                else:
                    whitespace_end = self._find_previous_whitespace_boundary(text, start, end)
                    if whitespace_end and whitespace_end > start:
                        end = whitespace_end
                    else:
                        next_sentence_end = self._find_next_sentence_boundary(text, end, min(text_length, end + 100))
                        if next_sentence_end:
                            end = next_sentence_end

            if end <= start:
                end = min(start + self.chunk_size, text_length)

            chunk_text = text[start:end].strip()
            if chunk_text:
                metadata = {
                    **document.metadata,
                    "chunk_id": f"chunk_{chunk_id}",
                    "chunk_start": start,
                    "chunk_end": end,
                }
                chunks.append(Chunk(text=chunk_text, metadata=metadata))
                chunk_id += 1

            if end == text_length:
                break

            next_start = end - self.chunk_overlap
            start = self._adjust_start_for_overlap(text, next_start, start)

            while start < text_length and text[start].isspace():
                start += 1

            if start <= end:
                start = end

        logger.info("Created %s chunks for %s", len(chunks), source_name)
        return chunks
