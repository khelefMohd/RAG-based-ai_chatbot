import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from backend.services.chat_service import (
    ChatService,
    ChatServiceError,
    LLMUnavailableError,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("backend")


# ---------- Schemas ----------
class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=10_000)


class ChatRequest(BaseModel):
    message: str = Field(..., max_length=2000, examples=["What is this document about?"])
    # Optional: lets the backend resolve follow-up questions.
    history: list[HistoryMessage] = Field(default_factory=list, max_length=50)

    @field_validator("message")
    @classmethod
    def message_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message must not be empty")
        return value


class ChatResponse(BaseModel):
    answer: str


# ---------- App ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs at startup: load PDFs and build/reuse the Chroma DB."""
    app.state.chat_service = None
    app.state.startup_error = None
    try:
        logger.info("Initializing RAG pipeline...")
        app.state.chat_service = ChatService()
        logger.info("RAG pipeline ready.")
    except Exception as exc:
        logger.exception("Failed to initialize the RAG pipeline")
        app.state.startup_error = str(exc)
    yield


app = FastAPI(title="Local RAG AI Assistant", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    ready = request.app.state.chat_service is not None
    return {
        "status": "ok" if ready else "unavailable",
        "error": request.app.state.startup_error,
    }


# A plain `def` endpoint runs in a worker thread, so the blocking LLM call
# does not freeze the server.
@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    service: ChatService | None = request.app.state.chat_service
    if service is None:
        raise HTTPException(
            status_code=503,
            detail=f"Assistant is not ready: {request.app.state.startup_error}",
        )
    try:
        answer = service.chat(
            payload.message, [m.model_dump() for m in payload.history]
        )
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ChatServiceError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return ChatResponse(answer=answer)