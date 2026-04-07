import logging
from pathlib import Path
from .models import ParsedDocument

logger = logging.getLogger(__name__)


def parse_txt(filepath: str) -> ParsedDocument:
    path = Path(filepath)
    logger.info(f"Parsing TXT: {path.name}")

    try:
        with open(path, encoding="utf-8") as f:
            content = f.read()
    except OSError as e:
        raise ValueError(f"Could not read file {path.name}: {e}") from e

    return ParsedDocument(filename=path.name, format="txt", content=content)
