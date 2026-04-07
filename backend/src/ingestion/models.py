from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class DocumentChunk:
    chunk_id: str
    filename: str
    content: str
    page_number: Optional[int] = None
    heading: Optional[str] = None
    embedding: Optional[List[float]] = None


@dataclass
class ParsedDocument:
    filename: str
    format: str
    content: str
    # Per-page text for PDFs: list of (page_number, text)
    pages: List[tuple] = field(default_factory=list)
    # Per-section text for Markdown: list of (heading, text)
    sections: List[tuple] = field(default_factory=list)
