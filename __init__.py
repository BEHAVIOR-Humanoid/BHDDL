"""Expose the same API when the submodule's parent is on sys.path.

In a source checkout, Python sees this directory before the editable install.
Keep a single module identity for bhddl.activity and the other submodules.
Installed wheels use bhddl/__init__.py directly.
"""
from pathlib import Path

__path__ = [str(Path(__file__).resolve().parent / "bhddl")]

from .catalog import build_problem, list_scenes, list_tasks, load, problems

__all__ = ["build_problem", "list_scenes", "list_tasks", "load", "problems"]
