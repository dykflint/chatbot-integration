"""
Tests for the vector index and retriever.

Ollama HTTP calls are mocked — tests run without a live Ollama instance.
"""
import pytest
from unittest.mock import AsyncMock, patch


# ---------------------------------------------------------------------------
# Vector Index
# ---------------------------------------------------------------------------

class TestVectorIndex:
    def _make_chunk(self, chunk_id, content, embedding):
        from src.ingestion.models import DocumentChunk
        return DocumentChunk(
            chunk_id=chunk_id,
            filename="test.txt",
            content=content,
            embedding=embedding,
        )

    def test_size_reflects_added_chunks(self):
        from src.retrieval.index import VectorIndex
        index = VectorIndex()
        assert index.size == 0
        index.add(self._make_chunk("c1", "hello", [1.0, 0.0]))
        assert index.size == 1

    def test_add_without_embedding_raises(self):
        from src.retrieval.index import VectorIndex
        from src.ingestion.models import DocumentChunk
        index = VectorIndex()
        chunk = DocumentChunk(chunk_id="c1", filename="f.txt", content="hi")
        with pytest.raises(ValueError, match="no embedding"):
            index.add(chunk)

    def test_search_returns_most_similar(self):
        from src.retrieval.index import VectorIndex
        index = VectorIndex()
        # chunk_a points along [1,0], chunk_b along [0,1]
        index.add(self._make_chunk("a", "alpha", [1.0, 0.0]))
        index.add(self._make_chunk("b", "beta",  [0.0, 1.0]))

        # Query pointing along [1,0] should return chunk_a first
        results = index.search([1.0, 0.0], top_k=2)
        assert results[0][0].chunk_id == "a"

    def test_search_on_empty_index_returns_empty(self):
        from src.retrieval.index import VectorIndex
        index = VectorIndex()
        assert index.search([1.0, 0.0]) == []

    def test_search_respects_top_k(self):
        from src.retrieval.index import VectorIndex
        index = VectorIndex()
        for i in range(10):
            index.add(self._make_chunk(f"c{i}", f"content {i}", [float(i), 1.0]))
        results = index.search([1.0, 0.0], top_k=3)
        assert len(results) <= 3


# ---------------------------------------------------------------------------
# Embedder (Ollama mocked)
# ---------------------------------------------------------------------------

class TestEmbedder:
    @pytest.mark.asyncio
    async def test_returns_vector(self):
        from unittest.mock import MagicMock
        fake_vector = [0.1, 0.2, 0.3]

        # response.json() and raise_for_status() are sync — use MagicMock.
        # Only client.post() needs to be awaitable.
        mock_response = MagicMock()
        mock_response.json.return_value = {"embeddings": [fake_vector]}
        mock_response.raise_for_status.return_value = None

        with patch("src.retrieval.embedder.httpx.AsyncClient") as MockClient:
            MockClient.return_value.__aenter__ = AsyncMock(return_value=MockClient.return_value)
            MockClient.return_value.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value.post = AsyncMock(return_value=mock_response)

            from src.retrieval.embedder import embed_text
            result = await embed_text("test input")

        assert result == fake_vector

    @pytest.mark.asyncio
    async def test_connection_error_raises_runtime_error(self):
        import httpx

        with patch("src.retrieval.embedder.httpx.AsyncClient") as MockClient:
            MockClient.return_value.__aenter__ = AsyncMock(return_value=MockClient.return_value)
            MockClient.return_value.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value.post = AsyncMock(
                side_effect=httpx.ConnectError("refused")
            )

            from src.retrieval.embedder import embed_text
            with pytest.raises(RuntimeError, match="Could not connect"):
                await embed_text("test")


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------

class TestRetriever:
    def _populated_index(self):
        from src.retrieval.index import VectorIndex
        from src.ingestion.models import DocumentChunk
        index = VectorIndex()
        index.add(DocumentChunk(
            chunk_id="c1", filename="handbook.md",
            content="Vacation policy text", heading="Vacation Policy",
            embedding=[1.0, 0.0, 0.0],
        ))
        index.add(DocumentChunk(
            chunk_id="c2", filename="report.pdf",
            content="Research findings", page_number=3,
            embedding=[0.0, 1.0, 0.0],
        ))
        return index

    @pytest.mark.asyncio
    async def test_returns_relevant_chunks(self):
        index = self._populated_index()

        with patch("src.retrieval.retriever.embed_text", new_callable=AsyncMock) as mock_embed:
            mock_embed.return_value = [1.0, 0.0, 0.0]  # points at c1

            from src.retrieval.retriever import retrieve
            result = await retrieve("vacation question", index)

        assert result.has_results
        assert result.chunks[0].chunk_id == "c1"

    @pytest.mark.asyncio
    async def test_source_format_includes_heading(self):
        index = self._populated_index()

        with patch("src.retrieval.retriever.embed_text", new_callable=AsyncMock) as mock_embed:
            mock_embed.return_value = [1.0, 0.0, 0.0]

            from src.retrieval.retriever import retrieve
            result = await retrieve("question", index)

        assert any("Vacation Policy" in s for s in result.sources)

    @pytest.mark.asyncio
    async def test_source_format_includes_page_number(self):
        index = self._populated_index()

        with patch("src.retrieval.retriever.embed_text", new_callable=AsyncMock) as mock_embed:
            mock_embed.return_value = [0.0, 1.0, 0.0]  # points at c2

            from src.retrieval.retriever import retrieve
            result = await retrieve("research question", index)

        assert any("p. 3" in s for s in result.sources)

    @pytest.mark.asyncio
    async def test_empty_index_returns_no_results(self):
        from src.retrieval.index import VectorIndex
        index = VectorIndex()

        with patch("src.retrieval.retriever.embed_text", new_callable=AsyncMock) as mock_embed:
            mock_embed.return_value = [1.0, 0.0]

            from src.retrieval.retriever import retrieve
            result = await retrieve("anything", index)

        assert not result.has_results
