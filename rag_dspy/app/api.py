import json
import logging
import tempfile
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

import dspy

from rag_dspy.app.config import config, setup_dspy
from rag_dspy.app.ingestion.ingestion_pipeline import IngestionPipeline
from rag_dspy.app.pipeline.rag_pipeline import RAGPipeline

logger = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    question: str
    search_query: str
    answer: str
    supported: bool
    verification: str
    sources: List[str]
    analysis: dict


class IngestResponse(BaseModel):
    chunk_count: int
    index_path: str
    document_store_path: str


class DocumentListResponse(BaseModel):
    documents: List[dict]


class EvaluationRequest(BaseModel):
    optimize: bool = False
    examples: Optional[List[dict]] = None

    @classmethod
    def from_body(cls, payload: Optional[dict]) -> "EvaluationRequest":
        if not payload:
            return cls()

        if isinstance(payload.get("examples"), list):
            return cls(optimize=bool(payload.get("optimize", False)), examples=payload["examples"])

        if isinstance(payload, dict):
            return cls(optimize=bool(payload.get("optimize", False)))

        return cls()


class EvaluationResponse(BaseModel):
    score: float
    num_examples: int
    optimized: bool
    module_path: Optional[str] = None
    metric: Optional[str] = None
    llm_configured: bool = False
    optimization_applied: bool = False
    optimization_reason: Optional[str] = None


app = FastAPI(title="dspy-rag API", version="0.1.0")

REPO_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_EXAMPLES_PATH = REPO_ROOT / "data" / "evaluation_examples.json"

pipeline = RAGPipeline(config)

ingestion_pipeline = IngestionPipeline(
    source_dir=Path("data/documents"),
    chunk_size=config.chunk_size,
    chunk_overlap=config.chunk_overlap,
)


@app.on_event("startup")
async def startup_event() -> None:
    logger.info("Starting API and loading index")
    setup_dspy()
    pipeline.load_index()


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "model": config.llm_model or "default"}


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: Optional[UploadFile] = File(default=None)) -> IngestResponse:
    if file is None:
        logger.warning("Ingest request received without a file")
        raise HTTPException(status_code=400, detail="Please upload a file to ingest.")

    suffix = Path(file.filename or "upload.txt").suffix.lower()
    logger.info("Ingesting uploaded file %s", file.filename or "upload")
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir) / f"upload{suffix or '.txt'}"
        temp_path.write_bytes(await file.read())
        ingestion = IngestionPipeline(
            source_dir=temp_path.parent,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        chunks = ingestion.ingest_from_files([temp_path])

    if not chunks:
        logger.warning("No chunks produced for uploaded file %s", file.filename or "upload")
        raise HTTPException(status_code=404, detail="No documents were ingested from the provided upload.")

    logger.info("Building index with %s chunks", len(chunks))
    pipeline.build_index(chunks)
    return IngestResponse(
        chunk_count=len(chunks),
        index_path=str(config.vector_index_path),
        document_store_path=str(config.document_store_path),
    )


@app.get("/documents", response_model=DocumentListResponse)
async def list_documents() -> DocumentListResponse:
    try:
        documents = pipeline.get_documents()
        return DocumentListResponse(documents=documents)
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.delete("/documents/delete-all")
async def delete_all_documents() -> dict:
    try:
        logger.info("Deleting all indexed documents")
        pipeline.delete_all_documents()
        return {"deleted": True}
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    if not request.question.strip():
        logger.warning("Query rejected because question was empty")
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    logger.info("Handling query: %s", request.question)
    response = pipeline.query(request.question)
    return QueryResponse(
        question=response["question"],
        search_query=response["search_query"],
        answer=response["answer"],
        supported=response.get("supported", False),
        verification=response.get("verification", ""),
        sources=response.get("sources", []),
        analysis=response.get("analysis", {}),
    )


@app.post("/load-index")
async def load_index() -> dict:
    try:
        logger.info("Reloading index from disk")
        pipeline.load_index()
        return {"loaded": True}
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.post("/evaluation/optimize", response_model=EvaluationResponse)
async def run_evaluation(request: EvaluationRequest) -> EvaluationResponse:
    try:
        logger.info("Running DSPy evaluation with optimize=%s", request.optimize)
        examples = request.examples
        use_file_examples = not isinstance(examples, list) or len(examples) <= 1

        if use_file_examples:
            examples_path = EVALUATION_EXAMPLES_PATH
            if examples_path.exists():
                with examples_path.open("r", encoding="utf-8") as handle:
                    examples = json.load(handle)
                logger.info("Loaded %s examples from %s", len(examples), examples_path)
            else:
                logger.info("No examples provided and %s not found; using defaults", examples_path)
            logger.info("Using file-backed examples for evaluation")
        else:
            logger.info("Using %s examples from request payload", len(examples))

        result = pipeline.run_dspy_evaluation(examples=examples, optimize=request.optimize)
        return EvaluationResponse(**result)
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))
