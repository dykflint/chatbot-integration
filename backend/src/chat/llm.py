import os
import logging
from typing import List, Dict

import httpx

from src.retrieval.retriever import RetrievalResult

logger = logging.getLogger(__name__)

OLLAMA_HOST      = os.getenv("OLLAMA_HOST", "http://localhost:11434")
GENERATION_MODEL = os.getenv("OLLAMA_GENERATION_MODEL", "llama3.2")
CHAT_URL         = f"{OLLAMA_HOST}/api/chat"

SYSTEM_PROMPT_WITH_CONTEXT = """You are a helpful assistant that answers questions based strictly on the provided document context.

Rules you must follow:
- Answer ONLY using information present in the context passages below.
- If the context does not contain enough information to answer, say so clearly.
- Always mention which source(s) your answer comes from, using the [Source: ...] labels.
- Do not make up facts not present in the context.
- Be concise and direct.
"""

SYSTEM_PROMPT_NO_CONTEXT = """You are a helpful assistant for a document-based chatbot.
No relevant documents were found for this question. Politely let the user know and suggest rephrasing.
"""

SYSTEM_PROMPT_TOOL_RESULT = """You are a helpful assistant. Present the retrieved live data clearly and concisely.
Do not add information beyond what was returned by the service.
"""


async def generate_answer(
    question: str,
    retrieval: RetrievalResult | None = None,
    tool_result: str | None = None,
) -> str:
    messages = _build_messages(question, retrieval, tool_result)

    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            response = await client.post(
                CHAT_URL,
                json={"model": GENERATION_MODEL, "messages": messages, "stream": False},
            )
            response.raise_for_status()
        except httpx.ConnectError:
            raise RuntimeError(
                f"Could not connect to Ollama at {OLLAMA_HOST}. Is Ollama running?"
            )
        except httpx.HTTPStatusError as e:
            raise RuntimeError(f"Ollama generation error: {e.response.status_code}")

    answer = response.json().get("message", {}).get("content", "")
    if not answer:
        raise RuntimeError("Ollama returned an empty response.")
    return answer.strip()


def _build_messages(
    question: str,
    retrieval: RetrievalResult | None,
    tool_result: str | None,
) -> List[Dict[str, str]]:
    has_docs = retrieval is not None and retrieval.has_results
    has_tool = tool_result is not None

    if has_docs and has_tool:
        system = SYSTEM_PROMPT_WITH_CONTEXT
        user   = f"Context:\n\n{retrieval.context_text}\n\n---\n\nService data:\n\n{tool_result}\n\n---\n\nQuestion: {question}"
    elif has_docs:
        system = SYSTEM_PROMPT_WITH_CONTEXT
        user   = f"Context:\n\n{retrieval.context_text}\n\n---\n\nQuestion: {question}"
    elif has_tool:
        system = SYSTEM_PROMPT_TOOL_RESULT
        user   = f"Data from service:\n\n{tool_result}\n\n---\n\nQuestion: {question}"
    else:
        system = SYSTEM_PROMPT_NO_CONTEXT
        user   = question

    return [
        {"role": "system", "content": system},
        {"role": "user",   "content": user},
    ]
