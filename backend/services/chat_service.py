import logging

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from ollama import ResponseError

from backend.config import settings
from backend.rag.chain import build_rag_chain, get_llm
from backend.rag.retriever import get_retriever
from backend.rag.vectorstore import get_vectorstore

logger = logging.getLogger(__name__)


class ChatServiceError(Exception):
    """Generic failure while answering a question."""


class LLMUnavailableError(ChatServiceError):
    """Ollama is not running, or the model is not installed."""


class ChatService:
    def __init__(self) -> None:
        store = get_vectorstore()
        retriever = get_retriever(store)
        self._chain = build_rag_chain(retriever, get_llm())

    @staticmethod
    def _to_messages(history: list[dict]) -> list[BaseMessage]:
        messages: list[BaseMessage] = []
        for item in history[-settings.max_history_messages :]:
            if item["role"] == "user":
                messages.append(HumanMessage(content=item["content"]))
            else:
                messages.append(AIMessage(content=item["content"]))
        return messages

    def chat(self, message: str, history: list[dict] | None = None) -> str:
        payload = {
            "question": message,
            "chat_history": self._to_messages(history or []),
        }
        try:
            answer = self._chain.invoke(payload)
        except ResponseError as exc:
            if exc.status_code == 404:
                raise LLMUnavailableError(
                    f"Model '{settings.ollama_model}' not found in Ollama. "
                    f"Run: ollama pull {settings.ollama_model}"
                ) from exc
            logger.exception("Ollama returned an error")
            raise ChatServiceError(f"Ollama error: {exc.error}") from exc
        except (ConnectionError, httpx.ConnectError) as exc:
            raise LLMUnavailableError(
                f"Cannot reach Ollama at {settings.ollama_base_url}. "
                "Make sure Ollama is running (ollama serve)."
            ) from exc
        except Exception as exc:
            logger.exception("Unexpected error while generating an answer")
            raise ChatServiceError("Failed to generate an answer.") from exc

        return answer.strip()