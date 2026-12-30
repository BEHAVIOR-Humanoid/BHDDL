"""Discovery and validation without importing MuJoCo."""
import json
import re
from pathlib import Path

from bhddl.config import (ACTIVITY_CONFIGS_PATH, HOLDOUT_ACTIVITY_CONFIGS_PATH,
                          TASK_TO_SCENE_MAPPING_PATH)
from bhddl.errors import TaskNotFoundError


def _mapping():
    return json.loads(Path(TASK_TO_SCENE_MAPPING_PATH).read_text())["task_to_scene_mapping"]


def list_tasks(scene: str | None = None) -> list[str]:
    """Return registered activity names in stable order."""
    return sorted(k for k, v in _mapping().items() if scene is None or scene == v)


def list_scenes() -> list[str]:
    return sorted(set(_mapping().values()))


def scene_for(activity: str) -> str:
    try:
        return _mapping()[activity]
    except KeyError:
        raise TaskNotFoundError(f"No scene registered for {activity!r}") from None


def problems(activity: str) -> list[int]:
    scene_for(activity)
    return sorted({int(m[1]) for root in (ACTIVITY_CONFIGS_PATH, HOLDOUT_ACTIVITY_CONFIGS_PATH)
                   for p in (Path(root) / activity).glob("problem*.bhddl")
                   if (m := re.fullmatch(r"problem(\d+)\.bhddl", p.name))})


def load(activity: str, problem: int = 0):
    """Parse and validate one problem. Asset files are unnecessary."""
    from bhddl.activity import Conditions
    return Conditions(activity, problem, "mujoco")


def build_problem(activity: str, *, objects: dict[str, int], init: list[str],
                  goal: str, problem: int = 0) -> str:
    """Generate checked BHDDL text with numbered instances, preserving declaration order."""
    from bhddl.activity import Conditions
    if not re.fullmatch(r"[a-z0-9_-]+", activity) or type(problem) is not int or problem < 0:
        raise ValueError("expected a task name and nonnegative problem index")
    declarations = []
    for synset, count in objects.items():
        if type(count) is not int or count < 1:
            raise ValueError(f"expected a positive instance count for {synset}")
        names = " ".join(f"{synset}_{i}" for i in range(1, count + 1))
        declarations.append(f"{names} - {synset}")
    groups = "\n    ".join(declarations)
    atoms = "\n    ".join(init)
    text = (f"(define (problem {activity}_{problem})\n  (:domain mujoco)\n"
            f"  (:objects\n    {groups})\n  (:init\n    {atoms})\n  (:goal {goal})\n)\n")
    Conditions(activity, problem, "mujoco", predefined_problem=text)
    return text
