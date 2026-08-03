import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import dspy

from rag_dspy.app.config import Config
from rag_dspy.app.dspy_modules.answer_generator import AnswerGenerator, GenerateAnswer
from rag_dspy.app.dspy_modules.answer_verifier import AnswerVerifier, VerifyAnswer
from rag_dspy.app.dspy_modules.query_rewriter import QueryRewriter, RewriteQuery
from rag_dspy.app.evaluation.dspy_evaluation import (
    OptimizedAnswerGenerator,
    build_default_examples,
    evaluate_answer_generator,
    optimize_answer_generator,
)
from rag_dspy.app.ingestion.chunker import Chunk
from rag_dspy.app.retrieval.embeddings import EmbeddingService
from rag_dspy.app.retrieval.hybrid_search import HybridSearch
from rag_dspy.app.retrieval.keyword_search import KeywordSearch
from rag_dspy.app.retrieval.rrf import ReciprocalRankFusion
from rag_dspy.app.retrieval.reranker import CrossEncoderReranker
from rag_dspy.app.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(self, config: Config):
        self.config = config
        self.embedding_service = EmbeddingService(config.embedding_model)
        self.vector_store = VectorStore(embedding_dim=384, index_path=Path(config.vector_index_path))
        self.keyword_search = KeywordSearch()
        self.hybrid_search = HybridSearch(self.vector_store, self.keyword_search)
        self.rrf = ReciprocalRankFusion(k=config.rrf_k)
        self.reranker = CrossEncoderReranker(config.cross_encoder_model)
        self.query_rewriter = QueryRewriter()
        self.answer_generator = AnswerGenerator()
        self.answer_verifier = AnswerVerifier()

    def build_index(self, chunks: List[Chunk]) -> None:
        logger.info("Building index for %s chunks", len(chunks))
        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedding_service.embed_documents(texts)
        logger.info("Generated %s embeddings", len(embeddings))
        self.vector_store.add(embeddings, chunks)
        self.vector_store.save()
        self.vector_store.save_chunks(Path(self.config.document_store_path))
        self.keyword_search.index(chunks)
        self.keyword_search.save(Path(self.config.keyword_index_path))
        logger.info("Index build completed")

    def load_index(self) -> None:
        logger.info("Loading persisted index from disk")
        self.vector_store.load()
        self.vector_store.load_chunks(Path(self.config.document_store_path))
        self.keyword_search.load(Path(self.config.keyword_index_path))
        logger.info("Index load completed")

    def delete_all_documents(self) -> None:
        logger.info("Clearing vector and keyword indexes")
        self.vector_store.clear()
        self.keyword_search.index([])
        self.vector_store.save_chunks(Path(self.config.document_store_path))
        self.keyword_search.save(Path(self.config.keyword_index_path))
        logger.info("Removed all indexed documents")

    def get_documents(self) -> List[Dict[str, Any]]:
        logger.info("Fetching %s stored documents", len(self.vector_store.chunks))
        return [
            {
                "text": chunk.text,
                "source": chunk.metadata.get("source", "unknown"),
                "chunk_id": chunk.metadata.get("chunk_id", ""),
                "chunk_start": chunk.metadata.get("chunk_start"),
                "chunk_end": chunk.metadata.get("chunk_end"),
                "metadata": chunk.metadata,
            }
            for chunk in self.vector_store.chunks
        ]

    def run_dspy_evaluation(self, examples: Optional[List[Dict[str, Any]]] = None, optimize: bool = False) -> Dict[str, Any]:
        default_examples = build_default_examples()
        if examples:
            default_examples = [
                dspy.Example(
                    context=example.get("context", ""),
                    question=example.get("question", ""),
                    answer=example.get("answer", ""),
                ).with_inputs("context", "question")
                for example in examples
            ]

        logger.info(
            "Preparing %s DSPy examples for %s",
            len(default_examples),
            "optimization" if optimize else "evaluation",
        )

        module = self.answer_generator
        if optimize:
            optimized_module, result = optimize_answer_generator(default_examples, module)
            self.answer_generator = optimized_module
            return result

        return evaluate_answer_generator(default_examples, module)

    def query(self, question: str) -> Dict[str, Any]:
        logger.info("Running query pipeline for: %s", question)
        rewrite_signature = self.query_rewriter.predict(question=question)
        search_query = rewrite_signature.search_query or question
        logger.info("Expanded search query: %s", search_query)

        rewrite_analysis = self._build_module_analysis(
            "query_rewriter",
            self.query_rewriter,
            "predict",
            question=question,
            result=rewrite_signature,
        )

        embedding = self.embedding_service.embed_text(search_query)
        hybrid_results = self.hybrid_search.search(search_query, embedding, top_k=self.config.top_k)

        combined = self.rrf.merge(hybrid_results["vector"], hybrid_results["keyword"])
        logger.info("Merged %s hybrid results", len(combined))
        reranked = self.reranker.rerank(search_query, combined, top_k=self.config.top_k)

        top_chunks = [chunk for chunk, _ in reranked]
        logger.info("Selected %s top chunks for answer generation", len(top_chunks))
        context = "\n\n".join(chunk.text for chunk in top_chunks)

        answer_signature = self.answer_generator.predict(context=context, question=question)
        answer_analysis = self._build_module_analysis(
            "answer_generator",
            self.answer_generator,
            "predict",
            context=context,
            question=question,
            result=answer_signature,
        )

        verify_signature = self.answer_verifier.predict(question=question, context=context, answer=answer_signature.answer)
        verify_analysis = self._build_module_analysis(
            "answer_verifier",
            self.answer_verifier,
            "predict",
            question=question,
            context=context,
            answer=answer_signature.answer,
            result=verify_signature,
        )

        return {
            "question": question,
            "search_query": search_query,
            "answer": answer_signature.answer,
            "supported": verify_signature.supported,
            "verification": verify_signature.explanation,
            "sources": [self._format_source(chunk) for chunk in top_chunks],
            "analysis": {
                "query_rewriter": rewrite_analysis,
                "answer_generator": answer_analysis,
                "answer_verifier": verify_analysis,
            },
        }

    @staticmethod
    def _build_module_analysis(module_name: str, module: Any, method_name: str, result: Any, **kwargs: Any) -> Dict[str, Any]:
        return {
            "module": module_name,
            "method": method_name,
            "input": {key: RAGPipeline._serialize_value(value) for key, value in kwargs.items()},
            "output": RAGPipeline._serialize_value(result),
        }

    @staticmethod
    def _serialize_value(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: RAGPipeline._serialize_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [RAGPipeline._serialize_value(item) for item in value]
        if hasattr(value, "__dict__"):
            data = {}
            for key, item in vars(value).items():
                if not key.startswith("_"):
                    data[key] = RAGPipeline._serialize_value(item)
            return data
        return value

    @staticmethod
    def _format_source(chunk: Chunk) -> str:
        return ", ".join(
            str(chunk.metadata.get(key, ""))
            for key in ["source", "page_number", "chunk_id"]
            if chunk.metadata.get(key)
        )
