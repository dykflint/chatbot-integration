import logging
from pathlib import Path
from pypdf import PdfReader
from .models import ParsedDocument

logger = logging.getLogger(__name__)


def parse_pdf(filepath: str) -> ParsedDocument:
    path = Path(filepath)
    logger.info(f"Parsing PDF: {path.name}")

    try:
        reader = PdfReader(str(path))
    except Exception as e:
        raise ValueError(f"Could not open PDF {path.name}: {e}") from e

    pages: list[tuple[int, str]] = []
    for i, page in enumerate(reader.pages):
        page_number = i + 1
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((page_number, text))
        else:
            logger.warning(f"Page {page_number} of {path.name} yielded no text — skipping")

    if not pages:
        raise ValueError(
            f"No text extracted from {path.name}. "
            "File may consist entirely of scanned images."
        )

    full_content = "\n\n".join(text for _, text in pages)
    logger.debug(f"Parsed {len(pages)} pages from {path.name}")

    return ParsedDocument(filename=path.name, format="pdf", content=full_content, pages=pages)
