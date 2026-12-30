"""Standalone MuJoCo control loop for BHDDL. Actions are native model.ctrl values."""
import random

import mujoco
import numpy as np

from bhddl.catalog import load
from bhddl.condition_evaluation import goal_step_labels
from bhddl.errors import SamplingError
from bhddl.mujoco.scene.appearance import extract
from bhddl.mujoco.scene.objects import Binding, VariantSwitch
from bhddl.mujoco.scene.scene import CompiledScene, assemble_scene
from bhddl.mujoco.task import EvalConfig, TaskEvaluator


class Task:
    """A compiled scene. Call reset before the first step."""

    def __init__(self, activity, *, problem=0, seed=0, max_attempts=1000):
        if not isinstance(max_attempts, int) or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        self.max_attempts = max_attempts
        self.conditions = load(activity, problem)
        self.appearance = extract(self.conditions)
        assembled = assemble_scene(activity, self.conditions)
        self.scene = CompiledScene.compile(assembled)
        self.model, self.data = self.scene.model, self.scene.data
        self.variants = VariantSwitch.from_assembled(self.scene, assembled)
        self.config = EvalConfig()
        ratio = 1 / (self.model.opt.timestep * self.config.tick_hz)
        self.substeps = round(ratio)
        if self.substeps < 1 or not np.isclose(ratio, self.substeps):
            raise ValueError("physics rate must be a multiple of the evaluation rate")
        self.evaluator = None
        self._ready = False
        self._seed(seed)

    def _seed(self, seed):
        self.seed = int(seed)
        self._py = random.Random(self.seed)
        self._rng = np.random.default_rng(self.seed)
        self._episode = 0

    def reset(self, *, seed=None):
        """Choose variants and sample a layout. Retry only recoverable placement errors."""
        self._ready = False
        if seed is not None:
            self._seed(seed)
        for attempt in range(self.max_attempts):
            mujoco.mj_resetData(self.model, self.data)
            self.variants.activate(self.variants.choose_random(self._py))
            binding = Binding.build(self.scene, self.variants.active, self.conditions)
            if self.evaluator is None:
                self.evaluator = TaskEvaluator(self.scene, self.conditions, binding,
                                               self.config, variants=self.variants)
            else:
                self.evaluator.reset()
                self.evaluator.rebind(binding)
            try:
                self.evaluator.sample_initial_conditions(self._rng)
            except SamplingError:
                if attempt + 1 == self.max_attempts:
                    raise
                continue
            break
        self.evaluator.mark_live_steps()
        if self.appearance and self.appearance.has_lighting:
            self.evaluator.set_lighting_look(self.appearance.lighting_look(
                self.seed, self._episode, self.evaluator.lighting_tint))
        else:
            self.evaluator.randomize_lighting(self._rng)
        self._episode += 1
        self.tick = 0
        self._ready = True
        return goal_step_labels(self.evaluator.goal_conditions)

    def step(self, action=None):
        """Advance one control period. None keeps the current actuator inputs."""
        if not self._ready:
            raise RuntimeError("call reset() before step()")
        if action is not None:
            ctrl = np.asarray(action, dtype=np.float64)
            if ctrl.shape != self.data.ctrl.shape or not np.isfinite(ctrl).all():
                raise ValueError(f"expected finite controls shaped {self.data.ctrl.shape}")
            self.data.ctrl[:] = ctrl
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
            self.evaluator.advance_surface_states()
        self.tick += 1
        return self.evaluator.evaluate(self.tick)


def make_task(activity: str, *, problem: int = 0, seed: int = 0, max_attempts: int = 1000) -> Task:
    """Compile a standalone raw-control task, without a robot policy or renderer."""
    return Task(activity, problem=problem, seed=seed, max_attempts=max_attempts)
