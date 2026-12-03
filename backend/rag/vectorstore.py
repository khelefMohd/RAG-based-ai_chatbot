import logging

from langchain_chroma import Chroma

from backend.config import settings
from backend.rag.embeddings import get_embeddings
from backend.rag.loader import load_and_split_documents

logger = logging.getLogger(__name__)

BATCH_SIZE = 500


def _open_store() -> Chroma:
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_dir),
    )


def _is_empty(store: Chroma) -> bool:
    return len(store.get(limit=1)["ids"]) == 0


def get_vectorstore() -> Chroma:
    """Return the persisted Chroma store, creating it only if needed."""
    store = _open_store()

    if settings.rebuild_vectorstore:
        logger.info("REBUILD_VECTORSTORE=true -> deleting existing collection")
        store.delete_collection()
        store = _open_store()

    if not _is_empty(store):
        logger.info("Reusing existing vector database at %s", settings.chroma_dir)
        return store

    logger.info("Vector database is empty -> indexing PDFs (first run may take a while)")
    chunks = load_and_split_documents()
    for start in range(0, len(chunks), BATCH_SIZE):
        store.add_documents(chunks[start : start + BATCH_SIZE])
    logger.info("Indexed %d chunks into Chroma", len(chunks))
    return store