import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else BASE_DIR / path


def _as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    def __init__(self) -> None:
        # Ollama
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "llama3.1")
        self.llm_temperature = float(os.getenv("LLM_TEMPERATURE", "0"))
        self.llm_num_ctx = int(os.getenv("LLM_NUM_CTX", "4096"))

        # Embeddings
        self.embedding_model = os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )

        # Paths
        self.documents_dir = _resolve_path(os.getenv("DOCUMENTS_DIR", "data/documents"))
        self.chroma_dir = _resolve_path(os.getenv("CHROMA_DIR", "chroma_db"))
        self.collection_name = os.getenv("COLLECTION_NAME", "company_documents")

        # RAG
        self.chunk_size = int(os.getenv("CHUNK_SIZE", "1000"))
        self.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "200"))
        self.retriever_k = int(os.getenv("RETRIEVER_K", "4"))
        self.max_history_messages = int(os.getenv("MAX_HISTORY_MESSAGES", "10"))
        self.rebuild_vectorstore = _as_bool(os.getenv("REBUILD_VECTORSTORE", "false"))


settings = Settings()