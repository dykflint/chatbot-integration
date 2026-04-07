"""
Tests for the LLM service and chat orchestrator.

Ollama HTTP calls and retriever/tool calls are mocked throughout.
"""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


# ---------------------------------------------------------------------------
# LLM Service
# ---------------------------------------------------------------------------

class TestLLM:
    def _make_retrieval(self, has_results=True):
        from src.retrieval.retriever import RetrievalResult
        from src.ingestion.models import DocumentChunk
        if not has_results:
            return RetrievalResult()
        chunk = DocumentChunk(chunk_id="c1", filename="doc.md", content="some content")
        return RetrievalResult(chunks=[chunk], scores=[0.9], sources=["doc.md"])

    def _mock_ollama(self, answer="Test answer"):
        mock_response = MagicMock()
        mock_response.json.return_value = {"message": {"role": "assistant", "content": answer}}
        mock_response.raise_for_status.return_value = None
        return mock_response

    @pytest.mark.asyncio
    async def test_returns_answer_string(self):
        with patch("src.chat.llm.httpx.AsyncClient") as MockClient:
            MockClient.return_value.__aenter__ = AsyncMock(return_value=MockClient.return_value)
            MockClient.return_value.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value.post = AsyncMock(return_value=self._mock_ollama("Hello"))

            from src.chat.llm import generate_answer
            result = await generate_answer("What is X?", retrieval=self._make_retrieval())

        assert result == "Hello"

    @pytest.mark.asyncio
    async def test_uses_no_context_prompt_when_no_retrieval(self):
        """When retrieval finds nothing, the system prompt should change."""
        with patch("src.chat.llm.httpx.AsyncClient") as MockClient:
            MockClient.return_value.__aenter__ = AsyncMock(return_value=MockClient.return_value)
            MockClient.return_value.__aexit__ = AsyncMock(return_value=False)
            post_mock = AsyncMock(return_value=self._mock_ollama("Sorry"))
            MockClient.return_value.post = post_mock

            from src.chat.llm import generate_answer, SYSTEM_PROMPT_NO_CONTEXT
            await generate_answer("question", retrieval=self._make_retrieval(has_results=False))

        call_args = post_mock.call_args
        messages = call_args.kwargs["json"]["messages"]
        assert messages[0]["content"] == SYSTEM_PROMPT_NO_CONTEXT

    @pytest.mark.asyncio
    async def test_connection_error_raises(self):
        import httpx
        with patch("src.chat.llm.httpx.AsyncClient") as MockClient:
            MockClient.return_value.__aenter__ = AsyncMock(return_value=MockClient.return_value)
            MockClient.return_value.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value.post = AsyncMock(side_effect=httpx.ConnectError("refused"))

            from src.chat.llm import generate_answer
            with pytest.raises(RuntimeError, match="Could not connect"):
                await generate_answer("question")


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class TestOrchestrator:
    def _make_index(self, size=5):
        index = MagicMock()
        index.size = size
        return index

    def _make_retrieval(self):
        from src.retrieval.retriever import RetrievalResult
        from src.ingestion.models import DocumentChunk
        chunk = DocumentChunk(chunk_id="c1", filename="handbook.md", content="vacation text")
        return RetrievalResult(chunks=[chunk], scores=[0.85], sources=["handbook.md"])

    @pytest.mark.asyncio
    async def test_retrieval_intent_returns_sources(self):
        with patch("src.chat.orchestrator.route") as mock_route, \
             patch("src.chat.orchestrator.retrieve", new_callable=AsyncMock) as mock_retrieve, \
             patch("src.chat.orchestrator.generate_answer", new_callable=AsyncMock) as mock_gen:

            from src.router.router import Intent
            mock_route.return_value = Intent.RETRIEVAL
            mock_retrieve.return_value = self._make_retrieval()
            mock_gen.return_value = "The vacation policy says..."

            from src.chat.orchestrator import handle_message
            result = await handle_message("What is the vacation policy?", self._make_index())

        assert result.intent == "retrieval"
        assert "handbook.md" in result.sources
        assert result.answer == "The vacation policy says..."

    @pytest.mark.asyncio
    async def test_tool_intent_calls_tool(self):
        with patch("src.chat.orchestrator.route") as mock_route, \
             patch("src.chat.orchestrator.tool_handles") as mock_handles, \
             patch("src.chat.orchestrator.run_tool", new_callable=AsyncMock) as mock_run, \
             patch("src.chat.orchestrator.generate_answer", new_callable=AsyncMock) as mock_gen:

            from src.router.router import Intent
            mock_route.return_value = Intent.TOOL
            mock_handles.return_value = "get_vacation_days"
            mock_run.return_value = "You have 12 days remaining."
            mock_gen.return_value = "You have 12 vacation days left."

            from src.chat.orchestrator import handle_message
            result = await handle_message("How many vacation days?", self._make_index())

        assert result.intent == "tool"
        assert result.tool_result == "You have 12 days remaining."
        mock_run.assert_called_once_with("get_vacation_days", "How many vacation days?")

    @pytest.mark.asyncio
    async def test_hybrid_intent_calls_both(self):
        with patch("src.chat.orchestrator.route") as mock_route, \
             patch("src.chat.orchestrator.retrieve", new_callable=AsyncMock) as mock_retrieve, \
             patch("src.chat.orchestrator.tool_handles") as mock_handles, \
             patch("src.chat.orchestrator.run_tool", new_callable=AsyncMock) as mock_run, \
             patch("src.chat.orchestrator.generate_answer", new_callable=AsyncMock) as mock_gen:

            from src.router.router import Intent
            mock_route.return_value = Intent.HYBRID
            mock_retrieve.return_value = self._make_retrieval()
            mock_handles.return_value = "get_vacation_days"
            mock_run.return_value = "12 days remaining."
            mock_gen.return_value = "Combined answer."

            from src.chat.orchestrator import handle_message
            result = await handle_message("Hybrid question", self._make_index())

        assert result.intent == "hybrid"
        mock_retrieve.assert_called_once()
        mock_run.assert_called_once()
