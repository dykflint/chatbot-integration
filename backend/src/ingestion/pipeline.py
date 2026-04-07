import logging
from typing import List

from .loader import load_documents
from .chunker import chunk_document
from .models import DocumentChunk
from src.retrieval.embedder import embed_batch
from src.retrieval.index import VectorIndex

logger = logging.getLogger(__name__)


async def build_index(data_dir: str) -> VectorIndex:
    index = VectorIndex()
    documents = load_documents(data_dir)

    if not documents:
        logger.warning("No documents loaded — index will be empty.")
        return index

    all_chunks: List[DocumentChunk] = []
    for doc in documents:
        all_chunks.extend(chunk_document(doc))

    logger.info(f"Created {len(all_chunks)} chunks from {len(documents)} document(s)")

    logger.info(f"Generating embeddings for {len(all_chunks)} chunks via Ollama...")
    vectors = await embed_batch([c.content for c in all_chunks])

    for chunk, vector in zip(all_chunks, vectors):
        chunk.embedding = vector
        index.add(chunk)

    logger.info(f"Index ready — {index.size} chunks")
    return index
