import re
import logging
from enum import Enum

logger = logging.getLogger(__name__)


class Intent(Enum):
    RETRIEVAL = "retrieval"
    TOOL      = "tool"
    HYBRID    = "hybrid"


# Deterministic routing is preferred over LLM-based routing for this project
# because small local models are unreliable at meta-tasks. Rules are brittle
# for edge cases but predictable and debuggable for known patterns.

_TOOL_PATTERNS = re.compile(
    r"""
    how\s+many\s+.*(days?|hours?|leave)
    | what\s+is\s+my\s+current
    | how\s+much\s+.*(leave|vacation|pto)
    | my\s+(vacation|leave|pto|days?)
    | days?\s+(left|remaining|available)
    | list\b.*\bfiles?
    | show\b.*\bfiles?
    | what\s+files
    | rename\b.*\b\S+
    | move\b.*\b\S+
    | who\s+is\s+my\s+manager
    | my\s+manager
    | who\b.*\breport\s+to
    | my\s+team
    | team\s+members
    | who\b.*\bon\s+my\s+team
    | colleagues|teammates
    | holidays?\b
    | bank\s+holidays?
    | read\b.*\bfile
    | contents?\s+of
    | what\b.*\bin\b.*\.\w+
    | create\b.*\bfile
    | create\b.*\.\w+
    | new\s+file
    | make\b.*\bfile
    """,
    re.IGNORECASE | re.VERBOSE,
)

_DOCUMENT_PATTERNS = re.compile(
    r"""
    according\s+to
    | (the\s+)?(handbook|policy|document|paper|summary)\b(?!\.\w)
    | (the\s+|a\s+)report\b
    | what\s+does\s+the
    | findings?
    | research
    | states?\s+that
    """,
    re.IGNORECASE | re.VERBOSE,
)


def route(question: str) -> Intent:
    has_tool     = bool(_TOOL_PATTERNS.search(question))
    has_document = bool(_DOCUMENT_PATTERNS.search(question))

    if has_tool and has_document:
        intent = Intent.HYBRID
    elif has_tool:
        intent = Intent.TOOL
    else:
        intent = Intent.RETRIEVAL

    logger.info(f"Route: {intent.value!r} (tool={has_tool}, doc={has_document}) — {question!r}")
    return intent
