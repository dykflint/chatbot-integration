import logging
from typing import List, Tuple

import numpy as np

from src.ingestion.models import DocumentChunk

logger = logging.getLogger(__name__)


class VectorIndex:
    def __init__(self):
        self._chunks: List[DocumentChunk] = []
        self._matrix: np.ndarray | None = None

    def add(self, chunk: DocumentChunk) -> None:
        if chunk.embedding is None:
            raise ValueError(f"Chunk '{chunk.chunk_id}' has no embedding")

        self._chunks.append(chunk)
        row = np.array(chunk.embedding, dtype=np.float32).reshape(1, -1)
        self._matrix = row if self._matrix is None else np.vstack([self._matrix, row])

    def search(self, query_vector: List[float], top_k: int = 10) -> List[Tuple[DocumentChunk, float]]:
        if self._matrix is None or not self._chunks:
            return []

        q = np.array(query_vector, dtype=np.float32)
        q_norm = q / (np.linalg.norm(q) + 1e-9)

        norms = np.linalg.norm(self._matrix, axis=1, keepdims=True) + 1e-9
        scores = (self._matrix / norms) @ q_norm

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            (self._chunks[i], float(scores[i]))
            for i in top_indices
            if scores[i] > 0
        ]

    @property
    def size(self) -> int:
        return len(self._chunks)
