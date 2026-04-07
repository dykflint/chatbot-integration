import os
import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.ingestion.pipeline import build_index
from src.retrieval.index import VectorIndex
from src.chat.orchestrator import handle_message

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Run ingestion pipeline once at startup; hold the index in app.state
    # so all request handlers share one in-memory index without rebuilding it.
    data_dir = os.getenv("DATA_DIR", "data")
    logger.info("Starting ingestion pipeline...")
    app.state.index = await build_index(data_dir)
    logger.info(f"Startup complete — {app.state.index.size} chunks indexed.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Chatbot API",
    description="Local-first RAG chatbot backed by Ollama",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.get("/api/index-status")
async def index_status(request: Request):
    index: VectorIndex = request.app.state.index
    return {"chunks_indexed": index.size, "ready": index.size > 0}


class ChatRequest(BaseModel):
    question: str


class ChatResponseModel(BaseModel):
    answer: str
    intent: str
    sources: list[str] = []
    tool_result: str | None = None


@app.post("/api/chat", response_model=ChatResponseModel)
async def chat(request: Request, body: ChatRequest):
    result = await handle_message(
        question=body.question,
        index=request.app.state.index,
    )
    return result


frontend_dir = os.path.join(os.path.dirname(__file__), "..", "frontend")
app.mount("/app", StaticFiles(directory=frontend_dir, html=True), name="frontend")
