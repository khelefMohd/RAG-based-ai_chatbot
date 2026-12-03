from langchain_chroma import Chroma
from langchain_core.vectorstores import VectorStoreRetriever

from backend.config import settings


def get_retriever(store: Chroma) -> VectorStoreRetriever:
    return store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": settings.retriever_k},
    )