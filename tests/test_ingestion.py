import json
from pathlib import Path

import pytest

from rag_dspy.app.ingestion.ingestion_pipeline import IngestionPipeline
from rag_dspy.app.ingestion.loader import load_file
from rag_dspy.app.ingestion.chunker import TextChunker


def test_text_chunker_splits_text():
    chunker = TextChunker(chunk_size=10, chunk_overlap=2)
    document = load_file(Path(__file__).parent / "fixtures" / "sample.txt")
    assert document is not None
    chunks = chunker.chunk_text(document)
    assert len(chunks) > 0
    assert all(len(chunk.text) <= 10 for chunk in chunks)


def test_chunker_empty_text():
    from rag_dspy.app.ingestion.loader import Document

    chunker = TextChunker(chunk_size=10, chunk_overlap=2)
    document = Document(text="", metadata={"source": "empty.txt", "file_type": "txt"})
    chunks = chunker.chunk_text(document)
    assert chunks == []


def test_chunker_logs_when_text_is_empty(caplog):
    from rag_dspy.app.ingestion.loader import Document

    chunker = TextChunker(chunk_size=10, chunk_overlap=2)
    document = Document(text="", metadata={"source": "empty.txt", "file_type": "txt"})

    with caplog.at_level("INFO"):
        chunks = chunker.chunk_text(document)

    assert chunks == []
    assert "No text to chunk" in caplog.text


def test_ingestion_pipeline_skips_unsupported(tmp_path):
    unsupported_file = tmp_path / "data.exe"
    unsupported_file.write_bytes(b"invalid")
    pipeline = IngestionPipeline(tmp_path)
    chunks = pipeline.ingest()
    assert chunks == []


def test_ingestion_pipeline_loads_text_file(tmp_path):
    text_file = tmp_path / "example.txt"
    text_file.write_text("hello world", encoding="utf-8")
    pipeline = IngestionPipeline(tmp_path, chunk_size=5, chunk_overlap=1)
    chunks = pipeline.ingest()
    assert len(chunks) == 3
    assert chunks[0].metadata["source"] == "example.txt"


def test_save_chunks(tmp_path):
    from rag_dspy.app.ingestion.chunker import Chunk

    pipeline = IngestionPipeline(tmp_path)
    chunks = [Chunk(text="hello", metadata={"source": "example.txt", "chunk_id": "chunk_0"})]
    output_path = tmp_path / "chunks.json"
    pipeline.save_chunks(chunks, output_path)
    assert output_path.exists()
    data = json.loads(output_path.read_text(encoding="utf-8"))
    assert data[0]["metadata"]["chunk_id"] == "chunk_0"


def test_chunker_clean_text_preserves_sentences():
    from rag_dspy.app.ingestion.loader import Document

    raw_text = (
        "s (ANN) - Convolutional Neural Networks (CNN) - Recurrent \nNeural Networks (RNN) - Transformers\n"
        "Applications - Image recognition - Speech recognition - Natural language processing - Generative AI - Autonomous \n"
        "driving\nGENERATIVE AI\nGenerative AI creates new content rather than simply analysing existing data.\n"
        "Can Generate - Text - Images - Videos - Audio - Code - Music\nPopular Models - GPT (Text Generation) - Gemini - Claude - DALL·E (Image Generation) - Stable Diffusion - \nMidjourney\nAI VS MACHINE LEARNING"
    )
    document = Document(text=raw_text, metadata={"source": "sample.txt", "file_type": "txt"})
    chunker = TextChunker(chunk_size=400, chunk_overlap=20)

    chunks = chunker.chunk_text(document)

    assert len(chunks) == 1
    assert "\n" not in chunks[0].text
    assert "Recurrent Neural Networks (RNN) - Transformers" in chunks[0].text
    assert "Generative AI creates new content rather than simply analysing existing data." in chunks[0].text


def test_chunker_does_not_split_words_or_sentences():
    from rag_dspy.app.ingestion.loader import Document

    raw_text = (
        "This is a sentence. This is another sentence that is long enough to extend beyond the chunk size boundary.\n"
        "Next line continues the same paragraph without splitting words."
    )
    document = Document(text=raw_text, metadata={"source": "sample.txt", "file_type": "txt"})
    chunker = TextChunker(chunk_size=80, chunk_overlap=10)

    chunks = chunker.chunk_text(document)

    assert len(chunks) == 2
    assert chunks[0].endswith("sentence.")
    assert "extend beyond the chunk size boundary." in chunks[1]
