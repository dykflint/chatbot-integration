import os
import json
import logging
from datetime import date
from pathlib import Path

from .definitions import Tool

logger = logging.getLogger(__name__)

DEMO_USER_ID = "demo-user"


def _load_employees() -> dict:
    base = Path(__file__).parent.parent.parent
    path = base / os.getenv("MOCK_DATA_DIR", "mock-data") / "employees.json"
    if not path.exists():
        logger.error(f"employees.json not found at {path}")
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class GetVacationDaysTool(Tool):
    @property
    def name(self) -> str: return "get_vacation_days"

    @property
    def description(self) -> str: return "Returns vacation day balance for the current user."

    @property
    def triggers(self) -> list[str]:
        return ["vacation days", "days left", "days remaining", "days available",
                "how many days", "annual leave", "pto", "time off"]

    async def execute(self, question: str) -> str:
        emp = _load_employees().get(DEMO_USER_ID)
        if not emp:
            return f"No employee data found for '{DEMO_USER_ID}'."
        return (
            f"{emp['name']} has {emp['vacation_days_remaining']} vacation days remaining "
            f"out of {emp['vacation_days_total']} total ({emp['vacation_days_used']} used)."
        )


class GetManagerTool(Tool):
    @property
    def name(self) -> str: return "get_manager"

    @property
    def description(self) -> str: return "Returns the manager of the current user."

    @property
    def triggers(self) -> list[str]:
        return ["my manager", "who is my manager", "manager's name", "who do i report to"]

    async def execute(self, question: str) -> str:
        emp = _load_employees().get(DEMO_USER_ID)
        if not emp:
            return f"No employee data found for '{DEMO_USER_ID}'."
        return f"{emp['name']}'s direct manager is {emp['manager']} ({emp['department']} department)."


class GetTeamMembersTool(Tool):
    @property
    def name(self) -> str: return "get_team_members"

    @property
    def description(self) -> str: return "Returns the members of the current user's team."

    @property
    def triggers(self) -> list[str]:
        return ["my team", "team members", "who is on my team", "who's on my team",
                "colleagues", "teammates"]

    async def execute(self, question: str) -> str:
        employees = _load_employees()
        demo = employees.get(DEMO_USER_ID)
        if not demo:
            return f"No employee data found for '{DEMO_USER_ID}'."

        lines = []
        for member_id in demo.get("team", []):
            m = employees.get(member_id)
            if not m:
                continue
            suffix = " (you)" if member_id == DEMO_USER_ID else ""
            lines.append(f"  - {m['name']}, {m.get('role', 'Engineer')}{suffix}")

        return (
            f"{demo['name']}'s team ({demo['department']}, managed by {demo['manager']}):\n"
            + "\n".join(lines)
        )


class GetPublicHolidaysTool(Tool):
    @property
    def name(self) -> str: return "get_public_holidays"

    @property
    def description(self) -> str: return "Returns upcoming public holidays."

    @property
    def triggers(self) -> list[str]:
        return ["public holidays", "holidays", "bank holidays", "days off",
                "upcoming holidays", "next holiday"]

    async def execute(self, question: str) -> str:
        base = Path(__file__).parent.parent.parent
        path = base / os.getenv("MOCK_DATA_DIR", "mock-data") / "holidays.json"
        if not path.exists():
            return "Holiday data not available."

        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        today = date.today()
        upcoming = [
            h for h in data.get("holidays", [])
            if date.fromisoformat(h["date"]) >= today
        ]

        if not upcoming:
            return f"No upcoming holidays found for {data.get('year', 'this year')}."

        lines = [f"  - {h['date']}: {h['name']}" for h in upcoming]
        return f"Upcoming holidays ({data.get('country', '')}, {data.get('year', '')}):\n" + "\n".join(lines)
