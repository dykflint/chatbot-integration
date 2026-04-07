"""
Tests for the document ingestion pipeline: parsers, loader, and chunker.

All tests are pure Python — no Ollama calls, no network, no filesystem
side effects beyond reading the fixture files defined here.
"""
import os
import pytest
import tempfile
from pathlib import Path


# ---------------------------------------------------------------------------
# TXT Parser
# ---------------------------------------------------------------------------

class TestTxtParser:
    def test_parses_content(self, tmp_path):
        f = tmp_path / "notes.txt"
        f.write_text("Hello world\nSecond line", encoding="utf-8")

        from src.ingestion.txt_parser import parse_txt
        doc = parse_txt(str(f))

        assert doc.content == "Hello world\nSecond line"
        assert doc.filename == "notes.txt"
        assert doc.format == "txt"

    def test_empty_file(self, tmp_path):
        f = tmp_path / "empty.txt"
        f.write_text("", encoding="utf-8")

        from src.ingestion.txt_parser import parse_txt
        doc = parse_txt(str(f))

        assert doc.content == ""

    def test_missing_file_raises(self):
        from src.ingestion.txt_parser import parse_txt
        with pytest.raises(ValueError, match="Could not read"):
            parse_txt("/nonexistent/path/file.txt")


# ---------------------------------------------------------------------------
# Markdown Parser
# ---------------------------------------------------------------------------

class TestMarkdownParser:
    def test_parses_sections(self, tmp_path):
        f = tmp_path / "doc.md"
        f.write_text(
            "# Introduction\nSome intro text.\n\n## Details\nMore detail here.",
            encoding="utf-8",
        )

        from src.ingestion.md_parser import parse_markdown
        doc = parse_markdown(str(f))

        assert doc.format == "markdown"
        assert doc.filename == "doc.md"
        assert len(doc.sections) == 2

    def test_section_headings(self, tmp_path):
        f = tmp_path / "doc.md"
        f.write_text("# First\nText one.\n# Second\nText two.", encoding="utf-8")

        from src.ingestion.md_parser import parse_markdown
        doc = parse_markdown(str(f))

        headings = [h for h, _ in doc.sections]
        assert "First" in headings
        assert "Second" in headings

    def test_content_is_joined_sections(self, tmp_path):
        f = tmp_path / "doc.md"
        f.write_text("# A\nfoo\n# B\nbar", encoding="utf-8")

        from src.ingestion.md_parser import parse_markdown
        doc = parse_markdown(str(f))

        assert "foo" in doc.content
        assert "bar" in doc.content

    def test_missing_file_raises(self):
        from src.ingestion.md_parser import parse_markdown
        with pytest.raises(ValueError, match="Could not read"):
            parse_markdown("/nonexistent/doc.md")


# ---------------------------------------------------------------------------
# PDF Parser
# ---------------------------------------------------------------------------

class TestPdfParser:
    def test_parses_real_pdf(self):
        # Uses the sample PDF already present in data/.
        # Skips gracefully if the file isn't there (CI without assets).
        pdf_path = Path("data/Harry-Potter-and-The-Philosophers-Stone.pdf")
        if not pdf_path.exists():
            pytest.skip("Sample PDF not present")

        from src.ingestion.pdf_parser import parse_pdf
        doc = parse_pdf(str(pdf_path))

        assert doc.format == "pdf"
        assert len(doc.pages) > 0
        assert doc.content  # non-empty concatenated text

    def test_pages_are_numbered_from_one(self):
        pdf_path = Path("data/Harry-Potter-and-The-Philosophers-Stone.pdf")
        if not pdf_path.exists():
            pytest.skip("Sample PDF not present")

        from src.ingestion.pdf_parser import parse_pdf
        doc = parse_pdf(str(pdf_path))

        page_numbers = [p for p, _ in doc.pages]
        assert min(page_numbers) >= 1  # 1-indexed, never 0

    def test_missing_file_raises(self):
        from src.ingestion.pdf_parser import parse_pdf
        with pytest.raises(ValueError):
            parse_pdf("/nonexistent/file.pdf")


# ---------------------------------------------------------------------------
# File Loader
# ---------------------------------------------------------------------------

class TestLoader:
    def test_loads_supported_files(self, tmp_path):
        (tmp_path / "a.txt").write_text("text content", encoding="utf-8")
        (tmp_path / "b.md").write_text("# H\ncontent", encoding="utf-8")

        from src.ingestion.loader import load_documents
        docs = load_documents(str(tmp_path))

        assert len(docs) == 2
        filenames = {d.filename for d in docs}
        assert "a.txt" in filenames
        assert "b.md" in filenames

    def test_skips_unsupported_files(self, tmp_path):
        (tmp_path / "data.csv").write_text("a,b,c", encoding="utf-8")
        (tmp_path / "note.txt").write_text("hello", encoding="utf-8")

        from src.ingestion.loader import load_documents
        docs = load_documents(str(tmp_path))

        assert len(docs) == 1
        assert docs[0].filename == "note.txt"

    def test_missing_directory_returns_empty(self):
        from src.ingestion.loader import load_documents
        docs = load_documents("/nonexistent/directory")
        assert docs == []

    def test_empty_directory_returns_empty(self, tmp_path):
        from src.ingestion.loader import load_documents
        docs = load_documents(str(tmp_path))
        assert docs == []


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------

class TestChunker:
    def _txt_doc(self, content):
        from src.ingestion.models import ParsedDocument
        return ParsedDocument(filename="test.txt", format="txt", content=content)

    def _md_doc(self, sections):
        from src.ingestion.models import ParsedDocument
        content = "\n\n".join(t for _, t in sections)
        return ParsedDocument(
            filename="test.md", format="markdown",
            content=content, sections=sections,
        )

    def _pdf_doc(self, pages):
        from src.ingestion.models import ParsedDocument
        content = "\n\n".join(t for _, t in pages)
        return ParsedDocument(
            filename="test.pdf", format="pdf",
            content=content, pages=pages,
        )

    def test_short_text_is_single_chunk(self):
        from src.ingestion.chunker import chunk_document
        doc = self._txt_doc("short text")
        chunks = chunk_document(doc)
        assert len(chunks) == 1
        assert chunks[0].content == "short text"

    def test_long_text_produces_multiple_chunks(self):
        from src.ingestion.chunker import chunk_document, CHUNK_SIZE
        # Generate text clearly longer than one chunk
        words = " ".join(f"word{i}" for i in range(CHUNK_SIZE * 3))
        doc = self._txt_doc(words)
        chunks = chunk_document(doc)
        assert len(chunks) > 1

    def test_chunks_have_unique_ids(self):
        from src.ingestion.chunker import chunk_document, CHUNK_SIZE
        words = " ".join(f"word{i}" for i in range(CHUNK_SIZE * 2))
        doc = self._txt_doc(words)
        chunks = chunk_document(doc)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_markdown_chunks_carry_heading(self):
        from src.ingestion.chunker import chunk_document
        doc = self._md_doc([("Vacation Policy", "You get 20 days per year.")])
        chunks = chunk_document(doc)
        assert chunks[0].heading == "Vacation Policy"

    def test_pdf_chunks_carry_page_number(self):
        from src.ingestion.chunker import chunk_document
        doc = self._pdf_doc([(3, "Page three content here.")])
        chunks = chunk_document(doc)
        assert chunks[0].page_number == 3
