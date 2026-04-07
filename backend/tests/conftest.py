"""
Shared pytest fixtures and configuration.

conftest.py is a special pytest file — fixtures defined here are
automatically available to all test files in the same directory and below,
without any import needed.
"""
import os
import pytest

# Point tests at the backend/ directory so relative imports resolve correctly.
# This mirrors how uvicorn runs main.py from backend/.
os.chdir(os.path.join(os.path.dirname(__file__), ".."))
