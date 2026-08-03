# dspy-rag

A retrieval-augmented generation (RAG) project built with FastAPI and DSPy.
It ingests documents, creates a vector index + keyword index, and answers questions using hybrid search, reranking, and answer verification.

## Features

- Document ingestion and chunking
- Vector search with Chroma embeddings
- Keyword search with BM25-style retrieval
- Reciprocal rank fusion (RRF) for hybrid ranking
- Cross-encoder reranking
- LLM-based answer generation and verification
- FastAPI REST API

## Requirements

- Python 3.11+ (recommended)
- `requirements.txt`

## Installation

1. Clone the repository.
2. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project root or export values directly.

Supported environment variables:

- `LLM_API_KEY` - API key for your LLM provider
- `LLM_PROVIDER` - Optional LLM provider name
- `LLM_MODEL` - Optional LLM model name
- `EMBEDDING_MODEL` - Embedding model name (default: `sentence-transformers/all-MiniLM-L6-v2`)
- `CROSS_ENCODER_MODEL` - Cross-encoder reranker model (default: `cross-encoder/ms-marco-MiniLM-L-6-v2`)
- `CHUNK_SIZE` - Document chunk size (default: `500`)
- `CHUNK_OVERLAP` - Chunk overlap size (default: `50`)
- `TOP_K` - Number of top results to retrieve (default: `5`)
- `RRF_K` - Reciprocal rank fusion parameter (default: `60`)
- `VECTOR_INDEX_PATH` - Vector index path (default: `data/chroma_db`)
- `KEYWORD_INDEX_PATH` - Keyword index path (default: `data/keyword_index.json`)
- `DOCUMENT_STORE_PATH` - Document store path (default: `data/document_store.json`)
- `OPTIMIZED_ANSWER_GENERATOR_PATH` - Optional optimized answer generator path

## Data Layout

- `data/documents/` - source documents for ingestion
- `data/chroma_db/` - Chroma vector index storage
- `data/keyword_index.json` - saved keyword index
- `data/document_store.json` - saved document chunks

## Running the API

Use the `main.py` entrypoint:

```bash
python main.py
```

The server starts on `http://0.0.0.0:8000`.

## API Endpoints

### Health check

- `GET /health`
- Response:
  - `status`: `ok`
  - `model`: active model or `default`

### Ingest documents

- `POST /ingest`
- Optional query parameter: `source_dir`
- Ingests documents from `data/documents` by default
- Response:
  - `chunk_count`
  - `index_path`
  - `document_store_path`

### Query the RAG system

- `POST /query`
- Request body:

```json
{
  "question": "Your question here"
}
```

- Response:
  - `question`
  - `search_query`
  - `answer`
  - `supported`
  - `verification`
  - `sources`

### Load the index

- `POST /load-index`
- Reloads the saved vector and keyword index data
- Response:
  - `loaded`: `true`

## Testing

Run tests with:

```bash
pytest
```

## Notes

- Ensure your documents are placed in `data/documents/` before calling `/ingest`.
- The service uses DSPy for model orchestration and can be configured through environment variables.
