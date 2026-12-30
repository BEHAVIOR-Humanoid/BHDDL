"""BHDDL: the task language for Behavior-Humanoid and its MuJoCo implementation.

The top-level modules parse ``.bhddl`` problems and know nothing about a simulator
(``parsing``, ``condition_evaluation``, ``activity``, ``object_taxonomy``); ``bhddl.mujoco``
builds the scene, samples the initial state and judges the goal in MuJoCo.
"""
from bhddl.catalog import build_problem, list_scenes, list_tasks, load, problems

__all__ = ["build_problem", "list_scenes", "list_tasks", "load", "problems"]
