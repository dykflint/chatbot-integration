import logging
from pathlib import Path
from .models import ParsedDocument

logger = logging.getLogger(__name__)


def parse_markdown(filepath: str) -> ParsedDocument:
    path = Path(filepath)
    logger.info(f"Parsing Markdown: {path.name}")

    try:
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()
    except OSError as e:
        raise ValueError(f"Could not read file {path.name}: {e}") from e

    sections: list[tuple[str, str]] = []
    current_heading = ""
    current_lines: list[str] = []

    for line in lines:
        stripped = line.rstrip("\n")
        if stripped.startswith("#"):
            if current_lines:
                text = "\n".join(current_lines).strip()
                if text:
                    sections.append((current_heading, text))
            current_heading = stripped.lstrip("#").strip()
            current_lines = []
        else:
            current_lines.append(stripped)

    # Flush the final section
    if current_lines:
        text = "\n".join(current_lines).strip()
        if text:
            sections.append((current_heading, text))

    full_content = "\n\n".join(text for _, text in sections)
    logger.debug(f"Parsed {len(sections)} sections from {path.name}")

    return ParsedDocument(
        filename=path.name,
        format="markdown",
        content=full_content,
        sections=sections,
    )
