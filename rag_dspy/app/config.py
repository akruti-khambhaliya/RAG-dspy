from dataclasses import dataclass
import os
import logging

import dspy
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


@dataclass
class Config:
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    
    llm_provider: str = os.getenv("LLM_PROVIDER", "")
    llm_model: str = os.getenv("LLM_MODEL", "")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    cross_encoder_model: str = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "50"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    vector_index_path: str = os.getenv("VECTOR_INDEX_PATH", "data/chroma_db")
    keyword_index_path: str = os.getenv("KEYWORD_INDEX_PATH", "data/keyword_index.json")
    document_store_path: str = os.getenv("DOCUMENT_STORE_PATH", "data/document_store.json")
    optimized_answer_generator_path: str = os.getenv("OPTIMIZED_ANSWER_GENERATOR_PATH", "data/optimized_answer_generator.pkl")


config = Config()


def setup_dspy() -> None:
    if config.llm_api_key and not os.getenv("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = config.llm_api_key

    if config.llm_model:
        try:
            lm = dspy.LM(
                config.llm_model,
                provider=config.llm_provider or None,
                temperature=0.3,
            )
            dspy.settings.lm = lm
            logger.info("Initialized DSPy LM with model %s", config.llm_model)
        except Exception as error:
            logger.warning("Failed to initialize DSPy LM: %s", error)
