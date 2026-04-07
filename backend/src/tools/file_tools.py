import os
import re
import shutil
import logging
from pathlib import Path

from .definitions import Tool

logger = logging.getLogger(__name__)


def _get_workspace() -> Path:
    base = Path(__file__).parent.parent.parent
    workspace = (base / os.getenv("WORKSPACE_DIR", "workspace")).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace


def _safe_resolve(user_path: str, workspace: Path) -> Path:
    # Two-layer defence: reject ".." strings before touching the filesystem,
    # then verify the resolved absolute path is still inside the workspace.
    if ".." in user_path:
        raise ValueError(f"Path traversal not allowed: '{user_path}'")

    resolved = (workspace / user_path.lstrip("/\\")).resolve()

    if not resolved.is_relative_to(workspace):
        raise ValueError(f"Path resolves outside workspace — access denied: '{user_path}'")

    return resolved


def _extract(pattern: re.Pattern, text: str) -> str | None:
    m = pattern.search(text)
    return m.group(1).strip() if m else None


_PATH_IN_RE     = re.compile(r"(?:in|inside|of|from)\s+[\"']?([^\s\"']+)[\"']?", re.IGNORECASE)
_RENAME_OLD_RE  = re.compile(r"rename\s+[\"']?([^\s\"']+)[\"']?", re.IGNORECASE)
_RENAME_NEW_RE  = re.compile(r"(?:to|as)\s+[\"']?([^\s\"']+)[\"']?", re.IGNORECASE)
_MOVE_FILE_RE   = re.compile(r"move\s+[\"']?([^\s\"']+)[\"']?", re.IGNORECASE)
_MOVE_DEST_RE   = re.compile(r"(?:to|into)\s+[\"']?([^\s\"']+)[\"']?", re.IGNORECASE)
_FILE_NAME_RE   = re.compile(r"[\"']?([^\s\"']+\.\w+)[\"']?", re.IGNORECASE)
_CONTENT_RE     = re.compile(
    r"(?:with\s+content|containing|saying|with\s+text)\s+[\"']?(.+?)[\"']?$",
    re.IGNORECASE,
)


class ListFilesTool(Tool):
    @property
    def name(self) -> str: return "list_files"
    @property
    def description(self) -> str: return "Lists files and folders in the sandboxed workspace."
    @property
    def triggers(self) -> list[str]: return ["list files", "list file", "show files", "what files", "files in"]

    async def execute(self, question: str) -> str:
        workspace = _get_workspace()
        sub = _extract(_PATH_IN_RE, question)

        try:
            target = _safe_resolve(sub, workspace) if sub else workspace
        except ValueError as e:
            return str(e)

        if not target.exists() or not target.is_dir():
            return f"Directory '{sub}' not found in workspace."

        items = sorted(target.iterdir())
        if not items:
            return f"The directory '{sub or 'workspace'}' is empty."

        lines = [f"  [{'dir' if p.is_dir() else 'file'}] {p.relative_to(workspace)}" for p in items]
        return f"Contents of {sub or 'workspace'}:\n" + "\n".join(lines)


class ReadFileTool(Tool):
    @property
    def name(self) -> str: return "read_file"
    @property
    def description(self) -> str: return "Reads the contents of a file in the workspace."
    @property
    def triggers(self) -> list[str]: return ["read file", "show contents", "open file", "contents of", "what's in", "what is in"]

    async def execute(self, question: str) -> str:
        workspace = _get_workspace()
        name = _extract(_FILE_NAME_RE, question)
        if not name:
            return "Please specify a filename. Example: 'read file notes.txt'"

        try:
            path = _safe_resolve(name, workspace)
        except ValueError as e:
            return str(e)

        if not path.exists():
            return f"File '{name}' not found in workspace."
        if not path.is_file():
            return f"'{name}' is a directory."

        try:
            content = path.read_text(encoding="utf-8")[:4000]
        except OSError as e:
            return f"Could not read '{name}': {e}"

        return f"Contents of '{name}':\n\n{content}"


class CreateFileTool(Tool):
    @property
    def name(self) -> str: return "create_file"
    @property
    def description(self) -> str: return "Creates a new file in the workspace."
    @property
    def triggers(self) -> list[str]:
        return ["create file", "create a file", "make a file", "new file", "write a file", "with content"]

    async def execute(self, question: str) -> str:
        workspace = _get_workspace()
        name = _extract(_FILE_NAME_RE, question)
        if not name:
            return "Please specify a filename. Example: 'create a file called ideas.txt'"

        try:
            path = _safe_resolve(name, workspace)
        except ValueError as e:
            return str(e)

        if path.exists():
            return f"File '{name}' already exists in workspace."

        content_match = _CONTENT_RE.search(question)
        content = content_match.group(1).strip() if content_match else ""

        try:
            path.write_text(content, encoding="utf-8")
        except OSError as e:
            return f"Could not create '{name}': {e}"

        return f"Created '{name}' with the provided content." if content else f"Created empty file '{name}'."


class RenameFileTool(Tool):
    @property
    def name(self) -> str: return "rename_file"
    @property
    def description(self) -> str: return "Renames a file within the workspace."
    @property
    def triggers(self) -> list[str]: return ["rename file", "rename the file", "rename"]

    async def execute(self, question: str) -> str:
        workspace = _get_workspace()
        old = _extract(_RENAME_OLD_RE, question)
        new = _extract(_RENAME_NEW_RE, question)

        if not old or not new:
            return "Please specify both names. Example: 'rename notes.txt to meeting-notes.txt'"

        try:
            old_path = _safe_resolve(old, workspace)
            new_path = old_path.parent / Path(new).name
        except ValueError as e:
            return str(e)

        if not old_path.exists():
            return f"File '{old}' not found in workspace."
        if new_path.exists():
            return f"A file named '{new}' already exists."

        old_path.rename(new_path)
        return f"Renamed '{old}' to '{Path(new).name}' successfully."


class MoveFileTool(Tool):
    @property
    def name(self) -> str: return "move_file"
    @property
    def description(self) -> str: return "Moves a file to another directory in the workspace."
    @property
    def triggers(self) -> list[str]: return ["move file", "move the file", "move"]

    async def execute(self, question: str) -> str:
        workspace = _get_workspace()
        src_name  = _extract(_MOVE_FILE_RE, question)
        dest_name = _extract(_MOVE_DEST_RE, question)

        if not src_name or not dest_name:
            return "Please specify file and destination. Example: 'move notes.txt to reports'"

        try:
            src  = _safe_resolve(src_name, workspace)
            dest = _safe_resolve(dest_name, workspace)
        except ValueError as e:
            return str(e)

        if not src.exists():
            return f"File '{src_name}' not found in workspace."
        if not dest.is_dir():
            return f"'{dest_name}' is not a directory in workspace."

        target = dest / src.name
        if target.exists():
            return f"'{src.name}' already exists in '{dest_name}'. Move aborted."

        shutil.move(str(src), str(target))
        return f"Moved '{src.name}' to '{dest.relative_to(workspace)}' successfully."
