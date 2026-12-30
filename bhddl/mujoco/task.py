"""Goal and failure judging.

``TaskEvaluator`` owns the init/goal BHDDL condition trees, evaluates the goal against the
borrowed scene and holds success on a sim-tick clock. ``FailureMonitor`` detects falls,
collisions and timeouts; ``TerminationMonitor`` decides when an episode ends and why.
"""

from __future__ import annotations

from bhddl.naming import ROBOT_ROOT_BODY

from dataclasses import dataclass, replace

import mujoco

from bhddl.activity import get_initial_conditions, get_goal_conditions
from bhddl.condition_evaluation import evaluate_state, reset_sequences
from bhddl.condition_evaluation import mark_live_steps
from bhddl.condition_evaluation import active_instances
from bhddl.mujoco.scene.lighting import LightingRandomizer
from bhddl.mujoco.backend import MECHANISM_ADVANCE_ORDER, MECHANISM_RESET_ORDER, MuJoCoBHDDLBackend
from bhddl.mujoco.sites import PredicateManager

from bhddl.mujoco.scene.scene import CompiledScene
from bhddl.mujoco.scene.objects import Binding


# ============================================================================
# Config / result
# ============================================================================

@dataclass(frozen=True)
class EvalConfig:
    tick_hz: int = 50
    goal_hold_ticks: int = 100          # 2.0 s at 50 Hz


@dataclass(frozen=True)
class EvalResult:
    success: bool                       # goal held for goal_hold_ticks
    goal_raw: bool                      # instantaneous goal value
    stage: int
    progress: float
    satisfied: tuple[int, ...]
    unsatisfied: tuple[int, ...]


# ============================================================================
# Scene adapter
# ============================================================================

class _SceneRef:
    """Exposes model/data/xml_string from a CompiledScene (read-only borrow)."""

    def __init__(self, scene: CompiledScene):
        self._scene = scene

    @property
    def model(self):
        return self._scene.model

    @property
    def data(self):
        return self._scene.data

    @property
    def xml_string(self):
        return self._scene.xml

    @property
    def assembled(self):
        return self._scene.assembled


def _set_predicate_sites(conditions) -> None:
    """Attach predicate sites to every atomic predicate."""
    if conditions is None:
        return
    pm = PredicateManager()
    for condition in conditions:
        _set_sites_recursive(condition, pm)


def _set_sites_recursive(expression, pm: PredicateManager) -> None:
    predicate_name = getattr(expression, "predicate", None)
    if predicate_name is not None:
        expression.sites = pm.get_sites_for_condition(
            predicate_name, getattr(expression, "sub_predicate", None)
        )
    for child in expression.children:
        if isinstance(child, list):
            for subchild in child:
                _set_sites_recursive(subchild, pm)
        else:
            _set_sites_recursive(child, pm)


# ============================================================================
# TaskEvaluator
# ============================================================================

class TaskEvaluator:
    """BHDDL init/goal trees + sim-tick goal hold. Borrows the scene read-only (its only
    mutation is object placement during ``sample_initial_conditions``, called by the seeder)."""

    def __init__(self, scene: CompiledScene, conditions, binding: Binding,
                 config: EvalConfig = EvalConfig(), *, variants=None):
        """`variants` (the VariantSwitch) lets a cut re-enable collision on the pieces it unparks
        and is the default for `sample_initial_conditions`; a driver that wires
        `backend.parked_collision_sync` itself may leave it out."""
        if scene.assembled is not None and conditions.activity != scene.assembled.activity:
            raise ValueError(
                f"conditions are for {conditions.activity!r} but the scene was assembled for "
                f"{scene.assembled.activity!r}")
        self._scene = scene
        self._config = config
        self._variants = variants
        # A mutable scope dict aliased by the compiled expressions; rebind() is its ONLY writer.
        self._scope: dict[str, int] = dict(binding.scope)
        self._backend = MuJoCoBHDDLBackend(task_ref=_SceneRef(scene),
                                          bhddl_to_object=binding.bhddl_to_object,
                                          id_to_synset=binding.id_to_synset,
                                          bhddl_to_synset=binding.bhddl_to_synset)
        self._init_conditions = get_initial_conditions(conditions, self._backend, self._scope)
        self._goal_conditions = get_goal_conditions(conditions, self._backend, self._scope)
        _set_predicate_sites(self._init_conditions)
        _set_predicate_sites(self._goal_conditions)
        self._goal_hold_start: int | None = None
        self._lighting = LightingRandomizer(scene.model)
        if variants is not None:
            self._backend.parked_collision_sync = variants.sync_parked_collision

    def rebind(self, binding: Binding) -> None:
        """Point the aliased scope + backend id map at a new active-variant set (single writer)."""
        self._scope.clear()
        self._scope.update(binding.scope)
        self._backend.rebind_objects(
            binding.bhddl_to_object,
            binding.id_to_synset,
            binding.bhddl_to_synset,
        )

    @property
    def config(self) -> EvalConfig:
        return self._config

    def set_goal_hold_ticks(self, ticks: int) -> None:
        """Configure the next trial before reset."""
        if not isinstance(ticks, int) or ticks < 0:
            raise ValueError("goal hold must be a nonnegative number of ticks")
        self._config = replace(self._config, goal_hold_ticks=ticks)

    @property
    def backend(self) -> MuJoCoBHDDLBackend:
        """The MuJoCo backend: its mechanisms (`backend.heat`, `backend.pour`, ...) and object maps."""
        return self._backend

    @property
    def init_conditions(self):
        """The compiled :init tree (a list of expressions), minus the atoms the scene consumed."""
        return self._init_conditions

    @property
    def goal_conditions(self):
        """The compiled :goal tree (a list of expressions)."""
        return self._goal_conditions

    def reset(self) -> None:
        """Clear Sequence sticky state and the goal-hold counter for a fresh episode."""
        reset_sequences(self._goal_conditions)
        self._goal_hold_start = None
        for name in MECHANISM_RESET_ORDER:
            getattr(self._backend, name).reset()

    def advance_surface_states(self) -> None:
        """Advance the per-substep mechanisms, in MECHANISM_ADVANCE_ORDER. Call once per
        physics substep (after mj_step), not per control tick: the dust wipe, the conveyor
        and the scan latch all assume that rate."""
        for name in MECHANISM_ADVANCE_ORDER:
            getattr(self._backend, name).advance()

    def set_lighting_look(self, look: dict | None) -> None:
        """Use a look the problem file's `(lighting ...)` words decided, instead of drawing one."""
        self._lighting.set_look(look)

    @property
    def lighting_tint(self) -> float:
        return self._lighting.tint

    def randomize_lighting(self, rng) -> dict | None:
        """Draw this episode's look for the scene's lighting rig (a no-op unless its layout
        opts in; see bhddl.mujoco.scene.lighting). Call once the layout is final."""
        return self._lighting.draw(rng)

    def lights(self) -> dict:
        """Lights the mechanisms want drawn this frame, merged: {name: renderer-agnostic
        payload}. Empty when nothing is lit, so the caller can drop the key."""
        merged = {}
        for mechanism in (self._backend.surface_states, self._backend.conveyors,
                          self._backend.scans, self._backend.heat, self._backend.weigh):
            emit = getattr(mechanism, "lights", None)
            if emit is not None:
                merged.update(emit())
        merged.update(self._lighting.lights())
        return merged

    def appearance(self) -> dict:
        """Per-body appearance the mechanisms want drawn this frame, merged: {body name:
        {"faces": {"top": 0..1, "bottom": 0..1}}}. Empty when nothing has a look to report."""
        merged = {}
        for mechanism in (self._backend.flip,):
            emit = getattr(mechanism, "appearance", None)
            if emit is not None:
                merged.update(emit())
        return merged

    def burners(self) -> dict:
        """Which hob rings are alight, merged across the mechanisms: {body name: [lit, ...]}
        in the asset's own burner order. Empty when no source has rings."""
        merged = {}
        for mechanism in (self._backend.heat,):
            emit = getattr(mechanism, "burners", None)
            if emit is not None:
                merged.update(emit())
        return merged

    def mark_live_steps(self) -> None:
        """Fix this episode's live step set; call once the layout is sampled (Sequence.mark_live)."""
        mark_live_steps(self._goal_conditions)

    def evaluate(self, tick: int) -> EvalResult:
        """Refresh the frames the predicates read (mj_kinematics: predicates read poses,
        never contacts), then evaluate the goal tree and the success hold."""
        self._backend.current_tick = tick        # drives the per-predicate tick-based hold
        # Move each cloth root onto its vertex centroid so its sites follow the sheet.
        self._backend.utils.follow_flex_roots()
        mujoco.mj_kinematics(self._scene.model, self._scene.data)
        goal_raw, results = evaluate_state(self._goal_conditions)

        if goal_raw:
            if self._goal_hold_start is None:
                self._goal_hold_start = tick
            success = (tick - self._goal_hold_start) >= self._config.goal_hold_ticks
        else:
            self._goal_hold_start = None
            success = False

        stage = int(results["stage"]) if results["stage"] else 0
        progress = float(results["progress"]) if results["progress"] else 0.0
        return EvalResult(
            success=success, goal_raw=goal_raw, stage=stage, progress=progress,
            satisfied=tuple(results["satisfied"]), unsatisfied=tuple(results["unsatisfied"]),
        )

    def sample_initial_conditions(self, rng, variants=None) -> None:
        """BHDDL-mode object placement: qpos<-qpos0, then apply each init predicate's sampler,
        driven by the threaded ``rng`` (a numpy Generator) so the layout is reproducible.
        ``variants`` defaults to the VariantSwitch the evaluator was built with. Raises
        SamplingError when a predicate cannot place its object; the caller re-draws the layout."""
        if variants is None:
            variants = self._variants
        self._backend.rng = rng          # predicate _sample methods draw from THIS, not global np.random
        self._scene.data.qpos[:] = self._scene.model.qpos0[:]
        self._scene.data.qvel[:] = 0.0
        # eq_active is not qpos: an attach row a previous attempt activated must not survive.
        self._backend.attach.reset()
        self._scene.kinematics()
        # Cleared here, not after the loop: the scatter below reads what the loop writes.
        self._backend.placed_on.clear()
        self._backend.placed_on_surface.clear()
        for condition in self._init_conditions:
            if condition.children:
                condition.children[0].sample(binary_state=True)
        self._backend.active_instances = active_instances(self._init_conditions)
        # Refresh xpos: the scatter's rays and sync_parked_collision both read data.xpos.
        mujoco.mj_forward(self._scene.model, self._scene.data)
        # Must precede the scatter (its rays hit only collidable geoms) and `forward`.
        if variants is not None:
            variants.sync_parked_collision()
        self._backend.surface_states.scatter(rng)
        self._scene.forward()


# ============================================================================
# FailureMonitor
# ============================================================================

# G1 bodies counted for robot-environment collisions (feet and hands excluded).
G1_ROBOT_COLLISION_BODY_NAMES = frozenset({
    ROBOT_ROOT_BODY,
    "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link", "left_knee_link",
    "left_ankle_pitch_link",
    "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link", "right_knee_link",
    "right_ankle_pitch_link",
    "torso_link", "head_link",
    "left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link", "left_elbow_link",
    "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link", "right_elbow_link",
})


@dataclass(frozen=True)
class FailureConfig:
    """What ends an episode BADLY, and where each line is drawn. Every count here is OFF
    at zero (a literal 0 threshold would fail every episode instantly), and both failure
    counts default to off."""

    fall_height: float = 0.3
    fall_enabled: bool = False          # off by default: a fall ends the episode through the timeout anyway
    #: Robot-environment collision EVENTS over the episode. 0 = the check does not run.
    max_collision_count: int = 0
    #: Eval ticks without goal progress. 0 = the check does not run.
    max_ticks_without_goal: int = 0

    @property
    def collision_enabled(self) -> bool:
        """Derived, not stored: the count IS the switch, so the two cannot disagree."""
        return self.max_collision_count > 0

    @classmethod
    def from_mapping(cls, m) -> "FailureConfig":
        """Build from a partial mapping (the driver's config key names); anything unnamed keeps
        this class's default."""
        m = dict(m or {})
        return cls(
            fall_height=float(m.get("fall_height_threshold", cls.fall_height)),
            fall_enabled=bool(m.get("fall_enabled", cls.fall_enabled)),
            max_collision_count=int(m.get("max_collision_count", cls.max_collision_count)),
            max_ticks_without_goal=int(m.get("max_steps_without_goal",
                                             cls.max_ticks_without_goal)),
        )

    def describe(self) -> str:
        """One line naming each failure check and whether it runs, for a node to print."""
        return ((f"{self.max_collision_count} collision events"
                 if self.collision_enabled else "collisions OFF") + " | "
                + (f"{self.max_ticks_without_goal} ticks without goal progress"
                   if self.max_ticks_without_goal > 0 else "no-goal timeout OFF"))


class FailureMonitor:
    """Fall / collision / timeout detection on a borrowed scene. A collision EVENT is a
    not-colliding -> colliding transition of the robot-vs-environment contact set; ``tick``
    is episode-relative (reset() starts a fresh episode)."""

    def __init__(self, scene: CompiledScene, config: FailureConfig = FailureConfig()):
        self._scene = scene
        self._config = config
        self._collision_count = 0
        self._was_colliding = False
        # Body-id caches built once from the borrowed scene (the model never changes).
        model = scene.model
        self._robot_body_ids: set[int] = set()
        for i in range(model.nbody):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
            if name and name in G1_ROBOT_COLLISION_BODY_NAMES:
                self._robot_body_ids.add(i)
        self._all_robot_body_ids = self._collect_all_robot_body_ids(model)

    @staticmethod
    def _collect_all_robot_body_ids(model) -> set[int]:
        """All body ids under the pelvis (for self-collision filtering)."""
        pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ROBOT_ROOT_BODY)
        if pelvis_id < 0:
            return set()
        children: dict[int, list[int]] = {}
        for i in range(model.nbody):
            children.setdefault(int(model.body_parentid[i]), []).append(i)
        ids = {pelvis_id}
        queue = [pelvis_id]
        while queue:
            for child in children.get(queue.pop(), []):
                if child not in ids:
                    ids.add(child)
                    queue.append(child)
        return ids

    def reset(self) -> None:
        """Call on episode start to clear the collision-event counter."""
        self._collision_count = 0
        self._was_colliding = False

    def _has_robot_env_contact(self) -> bool:
        """True if any contact this tick pairs a G1_ROBOT_COLLISION_BODY_NAMES body with a
        non-robot body; self-collisions (both under the pelvis) are ignored."""
        if not self._robot_body_ids:
            return False
        model, data = self._scene.model, self._scene.data
        for i in range(data.ncon):
            g1, g2 = int(data.contact.geom1[i]), int(data.contact.geom2[i])
            if g1 < 0 or g2 < 0:
                continue                    # a flex (cloth) side has no geom
            b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
            if b1 in self._all_robot_body_ids and b2 in self._all_robot_body_ids:
                continue
            if (b1 in self._robot_body_ids) != (b2 in self._robot_body_ids):
                return True
        return False

    def check(self, tick: int, root_height: float) -> tuple[bool, str]:
        # 1. Fall (disabled by default).
        if self._config.fall_enabled and root_height < self._config.fall_height:
            return True, f"robot_fallen (z={root_height:.3f} < {self._config.fall_height})"

        # 2. Collision events: count only collide -> detach -> collide again.
        if self._config.collision_enabled:
            is_colliding = self._has_robot_env_contact()
            if not self._was_colliding and is_colliding:
                self._collision_count += 1
            self._was_colliding = is_colliding
            if self._collision_count >= self._config.max_collision_count:
                return True, "too_many_collisions"

        # 3. Goal timeout; zero is off, like every count on FailureConfig.
        if (self._config.max_ticks_without_goal > 0
                and tick >= self._config.max_ticks_without_goal):
            return True, f"timeout ({tick} ticks)"
        return False, ""


# ============================================================================
# TerminationPolicy / TerminationMonitor: every reason an episode stops
# ============================================================================


@dataclass(frozen=True)
class TerminationPolicy:
    """Every reason an episode ends, and where each line is drawn. `FailureConfig` says
    what counts as going WRONG; this adds the goal, the length cap and an external reset,
    and how they interact (see `TerminationMonitor.decide`)."""

    #: Hard cap on episode length, in eval ticks (50 Hz cycles). 15000 is 300 s.
    max_ticks: int = 15000
    #: Whether reaching the goal ends the episode; off keeps the run going.
    reset_on_success: bool = True
    #: Seconds to keep stepping after a success before resetting.
    success_hold_s: float = 1.0
    #: What counts as a failure. Its own defaults; see FailureConfig.
    failure: FailureConfig = FailureConfig()

    @classmethod
    def from_mapping(cls, m) -> "TerminationPolicy":
        """Build from one flat partial mapping; failure keys pass through to
        `FailureConfig.from_mapping` and anything unnamed keeps this class's default."""
        m = dict(m or {})
        return cls(
            max_ticks=int(m.get("max_ticks", cls.max_ticks)),
            reset_on_success=bool(m.get("reset_on_success", cls.reset_on_success)),
            success_hold_s=float(m.get("success_hold_s", cls.success_hold_s)),
            failure=FailureConfig.from_mapping(m),
        )

    def describe(self) -> str:
        """One line naming every ending, for a node to print at startup."""
        return (f"{self.max_ticks} cycles (cap, {self.max_ticks / 50.0:.0f} s) | "
                f"{self.failure.describe()} | "
                + (f"goal success (held {self.success_hold_s:.1f}s)"
                   if self.reset_on_success else "goal success does NOT reset"))


@dataclass(frozen=True)
class TerminationDecision:
    """What `TerminationMonitor.decide` concluded on one tick."""

    should_reset: bool = False
    #: One of "success", "failure", "timeout", "external", or "" while the episode runs.
    reason: str = ""
    #: The failure checker's own words, when there are any.
    detail: str = ""
    #: True on the single tick a success hold was armed, so a node can say so once.
    armed_hold: bool = False


class TerminationMonitor:
    """Decides, tick by tick, whether the episode is over and what to call the ending. The
    length cap does NOT apply while a success hold is running, so a goal reached in the last
    second still ends as "success". Stateful only in the success deadline, which `reset()`
    clears; time is passed in rather than read here."""

    def __init__(self, policy: TerminationPolicy = TerminationPolicy()):
        self._policy = policy
        self._success_deadline = None

    @property
    def policy(self) -> TerminationPolicy:
        return self._policy

    def reset(self) -> None:
        """New episode: disarm any success hold left over from the last one."""
        self._success_deadline = None

    def decide(self, tick: int, terminated: bool, info: dict | None, now: float,
               external_reset: bool = False) -> TerminationDecision:
        """Whether to end the episode this tick, and why. `tick` counts eval cycles in THIS
        episode; `terminated` means success OR failure, so which one comes from `info`."""
        info = info or {}
        detail = str(info.get("failure_reason") or "")
        armed = False
        success = bool(self._policy.reset_on_success and terminated and info.get("success"))
        if success and self._success_deadline is None:
            self._success_deadline = now + self._policy.success_hold_s
            armed = True
        holding = self._success_deadline is not None
        hold_done = holding and now >= self._success_deadline
        failed = bool(terminated and detail and not success and not holding)
        capped = tick >= self._policy.max_ticks and not holding

        if external_reset:
            reason = "external"
        elif hold_done:
            reason = "success"
        elif failed:
            reason = "failure"
        elif capped:
            reason = "timeout"
        else:
            return TerminationDecision(armed_hold=armed)
        self._success_deadline = None            # disarm for the next episode
        return TerminationDecision(should_reset=True, reason=reason, detail=detail,
                                   armed_hold=armed)

