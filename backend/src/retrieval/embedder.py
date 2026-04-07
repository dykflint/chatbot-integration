import os
import logging
from typing import List

import httpx

logger = logging.getLogger(__name__)

OLLAMA_HOST  = os.getenv("OLLAMA_HOST", "http://localhost:11434")
EMBED_MODEL  = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
EMBED_URL    = f"{OLLAMA_HOST}/api/embed"


async def embed_text(text: str) -> List[float]:
    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            response = await client.post(
                EMBED_URL,
                json={"model": EMBED_MODEL, "input": text},
            )
            response.raise_for_status()
        except httpx.ConnectError:
            raise RuntimeError(
                f"Could not connect to Ollama at {OLLAMA_HOST}. Is Ollama running?"
            )
        except httpx.HTTPStatusError as e:
            raise RuntimeError(f"Ollama embed error: {e.response.status_code} {e.response.text}")

    data = response.json()
    embeddings = data.get("embeddings")
    if not embeddings or not embeddings[0]:
        raise RuntimeError(f"Empty embedding returned for: {text[:60]!r}")
    return embeddings[0]


async def embed_batch(texts: List[str]) -> List[List[float]]:
    vectors = []
    for i, text in enumerate(texts):
        logger.debug(f"Embedding {i + 1}/{len(texts)}")
        vectors.append(await embed_text(text))
    return vectors
