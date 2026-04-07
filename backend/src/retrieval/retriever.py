import logging
from dataclasses import dataclass, field
from typing import List, Tuple

from src.ingestion.models import DocumentChunk
from src.retrieval.embedder import embed_text
from src.retrieval.index import VectorIndex

logger = logging.getLogger(__name__)

RELEVANCE_THRESHOLD = 0.2


@dataclass
class RetrievalResult:
    chunks: List[DocumentChunk] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)
    sources: List[str] = field(default_factory=list)

    @property
    def has_results(self) -> bool:
        return bool(self.chunks)

    @property
    def context_text(self) -> str:
        parts = [f"[Source: {src}]\n{chunk.content}" for chunk, src in zip(self.chunks, self.sources)]
        return "\n\n---\n\n".join(parts)


async def retrieve(question: str, index: VectorIndex, top_k: int = 10) -> RetrievalResult:
    if index.size == 0:
        return RetrievalResult()

    query_vector = await embed_text(question)
    raw: List[Tuple[DocumentChunk, float]] = index.search(query_vector, top_k=top_k)

    relevant = [(c, s) for c, s in raw if s >= RELEVANCE_THRESHOLD]
    if not relevant:
        logger.info(f"No chunks above threshold for: {question!r}")
        return RetrievalResult()

    chunks: List[DocumentChunk] = [c for c, _ in relevant]
    scores: List[float] = [s for _, s in relevant]
    sources = [_format_source(c) for c in chunks]

    logger.info(f"Retrieved {len(chunks)} chunk(s), top score: {scores[0]:.3f}")
    return RetrievalResult(chunks=chunks, scores=scores, sources=sources)


def _format_source(chunk: DocumentChunk) -> str:
    if chunk.page_number is not None:
        return f"{chunk.filename} (p. {chunk.page_number})"
    if chunk.heading:
        return f"{chunk.filename} (section: {chunk.heading})"
    return chunk.filename
