"""
Tests for HR tools, file tools, and the tool registry.

File tool tests use tmp_path to avoid touching the real workspace.
HR tools read from mock-data/ which must exist relative to backend/.
"""
import pytest
import json
from pathlib import Path
from unittest.mock import patch, AsyncMock


# ---------------------------------------------------------------------------
# Tool Registry
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_known_trigger_returns_tool_name(self):
        from src.tools.registry import tool_handles
        assert tool_handles("how many vacation days do I have left?") == "get_vacation_days"

    def test_unknown_trigger_returns_none(self):
        from src.tools.registry import tool_handles
        assert tool_handles("what is the meaning of life") is None

    def test_flexible_phrasing_matches(self):
        from src.tools.registry import tool_handles
        # Words present but not consecutive — word-presence matching
        assert tool_handles("Can you list all the files?") == "list_files"

    @pytest.mark.asyncio
    async def test_run_tool_unknown_name_returns_error_string(self):
        from src.tools.registry import run_tool
        result = await run_tool("nonexistent_tool", "question")
        assert "not available" in result.lower()


# ---------------------------------------------------------------------------
# HR Tools
# ---------------------------------------------------------------------------

class TestHRTools:
    def _mock_employees(self):
        return {
            "demo-user": {
                "id": "demo-user",
                "name": "Alex Johnson",
                "manager": "Sarah Chen",
                "department": "Engineering",
                "level": 3,
                "vacation_days_total": 20,
                "vacation_days_used": 8,
                "vacation_days_remaining": 12,
                "team": ["demo-user", "jane-doe"],
            },
            "jane-doe": {
                "id": "jane-doe",
                "name": "Jane Doe",
                "role": "Senior Engineer",
                "manager": "Sarah Chen",
                "department": "Engineering",
                "level": 4,
            },
        }

    @pytest.mark.asyncio
    async def test_vacation_days_returns_balance(self):
        with patch("src.tools.hr_tools._load_employees", return_value=self._mock_employees()):
            from src.tools.hr_tools import GetVacationDaysTool
            result = await GetVacationDaysTool().execute("how many vacation days?")
        assert "12" in result
        assert "20" in result

    @pytest.mark.asyncio
    async def test_manager_returns_name(self):
        with patch("src.tools.hr_tools._load_employees", return_value=self._mock_employees()):
            from src.tools.hr_tools import GetManagerTool
            result = await GetManagerTool().execute("who is my manager?")
        assert "Sarah Chen" in result

    @pytest.mark.asyncio
    async def test_team_members_lists_all(self):
        with patch("src.tools.hr_tools._load_employees", return_value=self._mock_employees()):
            from src.tools.hr_tools import GetTeamMembersTool
            result = await GetTeamMembersTool().execute("who is on my team?")
        assert "Jane Doe" in result

    @pytest.mark.asyncio
    async def test_holidays_returns_upcoming(self):
        fake_data = {
            "year": 2026,
            "country": "US",
            "holidays": [
                {"date": "2026-12-25", "name": "Christmas Day"},
            ],
        }
        with patch("builtins.open", create=True) as mock_open, \
             patch("pathlib.Path.exists", return_value=True):
            import io
            mock_open.return_value.__enter__ = lambda s: io.StringIO(json.dumps(fake_data))
            mock_open.return_value.__exit__ = AsyncMock(return_value=False)

            from src.tools.hr_tools import GetPublicHolidaysTool
            result = await GetPublicHolidaysTool().execute("what holidays are coming up?")

        assert "Christmas" in result


# ---------------------------------------------------------------------------
# File Tools
# ---------------------------------------------------------------------------

class TestFileTools:
    """
    All file tools are tested against a tmp_path fixture so we never touch
    the real workspace/ directory.
    """

    def _workspace(self, tmp_path):
        """Patch WORKSPACE_DIR to point at tmp_path."""
        return patch("src.tools.file_tools._get_workspace", return_value=tmp_path)

    @pytest.mark.asyncio
    async def test_list_files_shows_contents(self, tmp_path):
        (tmp_path / "notes.txt").write_text("hello")
        (tmp_path / "todo.txt").write_text("world")

        with self._workspace(tmp_path):
            from src.tools.file_tools import ListFilesTool
            result = await ListFilesTool().execute("list files")

        assert "notes.txt" in result
        assert "todo.txt" in result

    @pytest.mark.asyncio
    async def test_list_files_empty_dir(self, tmp_path):
        with self._workspace(tmp_path):
            from src.tools.file_tools import ListFilesTool
            result = await ListFilesTool().execute("list files")
        assert "empty" in result.lower()

    @pytest.mark.asyncio
    async def test_read_file_returns_content(self, tmp_path):
        (tmp_path / "notes.txt").write_text("Meeting at 3pm")

        with self._workspace(tmp_path):
            from src.tools.file_tools import ReadFileTool
            result = await ReadFileTool().execute("read file notes.txt")

        assert "Meeting at 3pm" in result

    @pytest.mark.asyncio
    async def test_read_file_not_found(self, tmp_path):
        with self._workspace(tmp_path):
            from src.tools.file_tools import ReadFileTool
            result = await ReadFileTool().execute("read file ghost.txt")
        assert "not found" in result.lower()

    @pytest.mark.asyncio
    async def test_create_file_creates_empty(self, tmp_path):
        with self._workspace(tmp_path):
            from src.tools.file_tools import CreateFileTool
            result = await CreateFileTool().execute("create a file called ideas.txt")

        assert (tmp_path / "ideas.txt").exists()
        assert "created" in result.lower()

    @pytest.mark.asyncio
    async def test_create_file_with_content(self, tmp_path):
        with self._workspace(tmp_path):
            from src.tools.file_tools import CreateFileTool
            await CreateFileTool().execute("create notes.txt with content Hello world")

        assert (tmp_path / "notes.txt").read_text() == "Hello world"

    @pytest.mark.asyncio
    async def test_create_file_already_exists(self, tmp_path):
        (tmp_path / "notes.txt").write_text("existing")
        with self._workspace(tmp_path):
            from src.tools.file_tools import CreateFileTool
            result = await CreateFileTool().execute("create a file called notes.txt")
        assert "already exists" in result.lower()

    @pytest.mark.asyncio
    async def test_rename_file(self, tmp_path):
        (tmp_path / "old.txt").write_text("content")
        with self._workspace(tmp_path):
            from src.tools.file_tools import RenameFileTool
            result = await RenameFileTool().execute("rename old.txt to new.txt")

        assert not (tmp_path / "old.txt").exists()
        assert (tmp_path / "new.txt").exists()
        assert "renamed" in result.lower()

    @pytest.mark.asyncio
    async def test_rename_nonexistent_file(self, tmp_path):
        with self._workspace(tmp_path):
            from src.tools.file_tools import RenameFileTool
            result = await RenameFileTool().execute("rename ghost.txt to new.txt")
        assert "not found" in result.lower()

    @pytest.mark.asyncio
    async def test_move_file(self, tmp_path):
        (tmp_path / "notes.txt").write_text("content")
        (tmp_path / "reports").mkdir()

        with self._workspace(tmp_path):
            from src.tools.file_tools import MoveFileTool
            result = await MoveFileTool().execute("move notes.txt to reports")

        assert not (tmp_path / "notes.txt").exists()
        assert (tmp_path / "reports" / "notes.txt").exists()
        assert "moved" in result.lower()

    @pytest.mark.asyncio
    async def test_path_traversal_rejected(self, tmp_path):
        with self._workspace(tmp_path):
            from src.tools.file_tools import ListFilesTool
            result = await ListFilesTool().execute("list files in ../../etc")
        assert "not allowed" in result.lower() or "denied" in result.lower()
