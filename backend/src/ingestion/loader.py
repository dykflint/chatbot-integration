import logging
from pathlib import Path
from typing import List

from .models import ParsedDocument
from .txt_parser import parse_txt
from .md_parser import parse_markdown
from .pdf_parser import parse_pdf

logger = logging.getLogger(__name__)

SUPPORTED_PARSERS = {
    ".txt": parse_txt,
    ".md":  parse_markdown,
    ".pdf": parse_pdf,
}


def load_documents(data_dir: str) -> List[ParsedDocument]:
    dir_path = Path(data_dir)

    if not dir_path.exists() or not dir_path.is_dir():
        logger.error(f"Data directory not found: {data_dir}")
        return []

    files = sorted(p for p in dir_path.iterdir() if p.is_file())
    if not files:
        logger.warning(f"No files found in {data_dir}")
        return []

    documents = []
    for file_path in files:
        ext = file_path.suffix.lower()
        parser = SUPPORTED_PARSERS.get(ext)

        if parser is None:
            logger.warning(f"Skipping unsupported file: {file_path.name}")
            continue

        try:
            documents.append(parser(str(file_path)))
            logger.info(f"Loaded: {file_path.name}")
        except ValueError as e:
            logger.error(f"Failed to parse {file_path.name}: {e}")

    logger.info(f"Ingestion: {len(documents)}/{len(files)} files loaded")
    return documents
