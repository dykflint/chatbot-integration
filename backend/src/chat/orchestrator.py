import logging
from dataclasses import dataclass, field
from typing import List, Optional

from src.retrieval.retriever import retrieve, RetrievalResult
from src.retrieval.index import VectorIndex
from src.router.router import route, Intent
from src.tools.registry import run_tool, tool_handles
from src.chat.llm import generate_answer

logger = logging.getLogger(__name__)


@dataclass
class ChatResponse:
    answer: str
    intent: str
    sources: List[str] = field(default_factory=list)
    tool_result: Optional[str] = None


async def handle_message(question: str, index: VectorIndex) -> ChatResponse:
    intent = route(question)

    retrieval: Optional[RetrievalResult] = None
    tool_result: Optional[str] = None

    if intent in (Intent.RETRIEVAL, Intent.HYBRID):
        retrieval = await retrieve(question, index)

    if intent in (Intent.TOOL, Intent.HYBRID):
        tool_name = tool_handles(question)
        if tool_name:
            tool_result = await run_tool(tool_name, question)
        elif retrieval is None:
            # Tool expected but none matched — fall back to retrieval
            retrieval = await retrieve(question, index)

    answer = await generate_answer(question=question, retrieval=retrieval, tool_result=tool_result)

    return ChatResponse(
        answer=answer,
        intent=intent.value,
        sources=retrieval.sources if retrieval and retrieval.has_results else [],
        tool_result=tool_result,
    )
