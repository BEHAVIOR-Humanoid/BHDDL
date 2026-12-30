"""The MuJoCo implementation of BHDDL.

``assemble_scene`` composes a task's scene, ``CompiledScene.compile`` builds the one MjModel,
``VariantSwitch`` / ``Binding`` choose and bind the live object variants, and ``TaskEvaluator``
samples the initial state and judges the goal through ``MuJoCoBHDDLBackend``. Each object
state (ontop, filled, cooked, ...) is one module of ``bhddl.mujoco.states``: the predicate that
reads it and the mechanism that drives it.
"""
from bhddl.errors import SamplingError
from bhddl.mujoco.backend import MuJoCoBHDDLBackend, SUPPORTED_PREDICATES
from bhddl.mujoco.scene.scene import AssembledScene, CompiledScene, SceneAssemblyError, assemble_scene
from bhddl.mujoco.scene.objects import Binding, BindingError, VariantSwitch
from bhddl.mujoco.task import (EvalConfig, EvalResult, FailureConfig, FailureMonitor, TaskEvaluator,
                               TerminationDecision, TerminationMonitor, TerminationPolicy)

from bhddl.mujoco.runtime import Task, make_task

__all__ = [
    "Task", "make_task",
    "MuJoCoBHDDLBackend", "SUPPORTED_PREDICATES",
    "AssembledScene", "CompiledScene", "assemble_scene",
    "Binding", "VariantSwitch",
    "EvalConfig", "EvalResult", "FailureConfig", "FailureMonitor", "TaskEvaluator",
    "TerminationDecision", "TerminationMonitor", "TerminationPolicy",
    "SamplingError", "SceneAssemblyError", "BindingError",
]
