import re
import logging
from typing import Optional

from .definitions import Tool
from .hr_tools import GetVacationDaysTool, GetManagerTool, GetTeamMembersTool, GetPublicHolidaysTool
from .file_tools import ListFilesTool, ReadFileTool, CreateFileTool, RenameFileTool, MoveFileTool

logger = logging.getLogger(__name__)

TOOLS: list[Tool] = [
    GetVacationDaysTool(),
    GetManagerTool(),
    GetTeamMembersTool(),
    GetPublicHolidaysTool(),
    ListFilesTool(),
    ReadFileTool(),
    CreateFileTool(),
    RenameFileTool(),
    MoveFileTool(),
]


def _matches(trigger: str, question_lower: str) -> bool:
    # Word-presence matching: all trigger words must appear as whole words
    # in the question, regardless of order or intervening words.
    # More flexible than substring matching ("list files" matches "list all the files").
    return all(
        re.search(rf"\b{re.escape(w)}\b", question_lower)
        for w in trigger.split()
    )


def tool_handles(question: str) -> Optional[str]:
    q = question.lower()
    for tool in TOOLS:
        for trigger in tool.triggers:
            if _matches(trigger, q):
                logger.debug(f"Tool '{tool.name}' matched trigger '{trigger}'")
                return tool.name
    return None


async def run_tool(name: str, question: str) -> str:
    tool = next((t for t in TOOLS if t.name == name), None)
    if tool is None:
        logger.error(f"Tool '{name}' not found in registry.")
        return f"Tool '{name}' is not available."
    try:
        result = await tool.execute(question)
        logger.info(f"Tool '{name}' result: {result!r}")
        return result
    except Exception as e:
        logger.error(f"Tool '{name}' failed: {e}")
        return f"Tool '{name}' encountered an error and could not retrieve the information."
