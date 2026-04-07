"""Tests for the deterministic intent router."""
import pytest
from src.router.router import route, Intent


class TestRouter:
    def test_document_question_routes_to_retrieval(self):
        assert route("What does the handbook say about vacation?") == Intent.RETRIEVAL

    def test_vacation_days_routes_to_tool(self):
        assert route("How many vacation days do I have left?") == Intent.TOOL

    def test_manager_question_routes_to_tool(self):
        assert route("Who is my manager?") == Intent.TOOL

    def test_report_to_routes_to_tool(self):
        assert route("Who do I report to?") == Intent.TOOL

    def test_list_files_routes_to_tool(self):
        assert route("list files") == Intent.TOOL

    def test_natural_list_files_routes_to_tool(self):
        assert route("Can you list all the files in the workspace?") == Intent.TOOL

    def test_rename_routes_to_tool(self):
        assert route("rename notes.txt to meeting-notes.txt") == Intent.TOOL

    def test_move_routes_to_tool(self):
        assert route("move notes.txt to reports") == Intent.TOOL

    def test_team_question_routes_to_tool(self):
        assert route("who is on my team?") == Intent.TOOL

    def test_holidays_routes_to_tool(self):
        assert route("what public holidays are coming up?") == Intent.TOOL

    def test_create_file_routes_to_tool(self):
        assert route("create a file called ideas.txt") == Intent.TOOL

    def test_read_file_routes_to_tool(self):
        assert route("read file notes.txt") == Intent.TOOL

    def test_hybrid_question_routes_to_hybrid(self):
        q = "According to the handbook, how many notice days do I need and how many vacation days do I have?"
        assert route(q) == Intent.HYBRID

    def test_general_question_defaults_to_retrieval(self):
        assert route("What are the key findings?") == Intent.RETRIEVAL

    def test_filename_does_not_trigger_document_signal(self):
        # "summary.txt" should not make the router think this is a document question
        assert route("make a new file named summary.txt") == Intent.TOOL

    def test_report_in_directory_name_does_not_trigger_document_signal(self):
        # "reports/" directory should not match "report" document keyword
        assert route("list files in reports") == Intent.TOOL
