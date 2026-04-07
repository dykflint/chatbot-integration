import logging
from typing import List
from .models import ParsedDocument, DocumentChunk

logger = logging.getLogger(__name__)

CHUNK_SIZE = 600     # target words per chunk
CHUNK_OVERLAP = 100  # words shared between adjacent chunks


def chunk_document(doc: ParsedDocument) -> List[DocumentChunk]:
    if doc.format == "pdf" and doc.pages:
        return _chunk_pdf(doc)
    if doc.format == "markdown" and doc.sections:
        return _chunk_markdown(doc)
    return _chunk_plain(doc)


def _chunk_plain(doc: ParsedDocument) -> List[DocumentChunk]:
    return [
        DocumentChunk(chunk_id=f"{doc.filename}::chunk_{i}", filename=doc.filename, content=text)
        for i, text in enumerate(_split(doc.content))
    ]


def _chunk_pdf(doc: ParsedDocument) -> List[DocumentChunk]:
    chunks = []
    counter = 0
    for page_number, page_text in doc.pages:
        for text in _split(page_text):
            chunks.append(DocumentChunk(
                chunk_id=f"{doc.filename}::chunk_{counter}",
                filename=doc.filename,
                content=text,
                page_number=page_number,
            ))
            counter += 1
    return chunks


def _chunk_markdown(doc: ParsedDocument) -> List[DocumentChunk]:
    chunks = []
    counter = 0
    for heading, section_text in doc.sections:
        for text in _split(section_text):
            chunks.append(DocumentChunk(
                chunk_id=f"{doc.filename}::chunk_{counter}",
                filename=doc.filename,
                content=text,
                heading=heading or None,
            ))
            counter += 1
    return chunks


def _split(text: str) -> List[str]:
    """Sliding window split with overlap. Returns [] for empty input."""
    words = text.split()
    if not words:
        return []
    if len(words) <= CHUNK_SIZE:
        return [" ".join(words)]

    step = CHUNK_SIZE - CHUNK_OVERLAP
    chunks = []
    for start in range(0, len(words), step):
        window = words[start : start + CHUNK_SIZE]
        # Drop tiny trailing fragments — they add noise without useful signal.
        if len(window) < CHUNK_SIZE * 0.1:
            break
        chunks.append(" ".join(window))
    return chunks
