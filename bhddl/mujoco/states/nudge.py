"""A scripted shove: after `delay_s`, push an object off the surface it was placed on.

A horizontal force of `force_n`, withheld above `speed_mps`, so friction and anything in the
way still act. Its direction is the support's short axis signed towards the robot, latched
when the push begins. It runs only when `placed_on` says the `ontop` sampler put the object
on `support` (and `surface`), and ends FALL_DROP_M below the start height or after MAX_PUSH_S."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from bhddl.mujoco.scene.constants import HIDDEN_Z_CUTOFF
from bhddl.mujoco.states.base import Mechanism
from bhddl.mujoco.states.registry import State, register


class NudgeError(RuntimeError):
    """Nudge metadata is unusable."""


@dataclass(frozen=True)
class NudgeConfig:
    """How an object gets pushed. What pushes it is nobody's business in particular."""

    #: Seconds of quiet before the push starts, from the episode's first tick.
    delay_s: float
    #: Horizontal force. Has to beat static friction or nothing happens at all.
    force_n: float
    #: Above this horizontal speed the force is withheld. This is the "slow" in slow push.
    speed_mps: float
    #: Substring of the name of the body the object was placed on, or None for any.
    support: str | None = None
    #: An `ontop` sub-predicate (`level_4`, `top`, ...) naming which surface of `support`; None is any.
    surface: str | None = None

    @classmethod
    def from_mapping(cls, config):
        if not isinstance(config, Mapping):
            raise NudgeError("nudge state configuration must be an object")
        missing = [k for k in ("delay_s", "force_n", "speed_mps") if k not in config]
        if missing:
            raise NudgeError(f"nudge configuration is missing: {', '.join(missing)}")
        delay = float(config["delay_s"])
        force = float(config["force_n"])
        speed = float(config["speed_mps"])
        if delay < 0.0:
            raise NudgeError("nudge delay_s must not be negative")
        if force <= 0.0:
            raise NudgeError("nudge force_n must be positive")
        if speed <= 0.0:
            raise NudgeError("nudge speed_mps must be positive")
        support = config.get("support")
        if support is not None and not str(support).strip():
            raise NudgeError("nudge support must not be empty — omit it to push anywhere")
        surface = config.get("surface")
        if surface is not None and not str(surface).strip():
            raise NudgeError("nudge surface must not be empty — omit it to push off any")
        if surface is not None and support is None:
            raise NudgeError(
                "nudge surface names a surface OF the support, so it needs `support` too")
        return cls(delay_s=delay, force_n=force, speed_mps=speed,
                   support=None if support is None else str(support),
                   surface=None if surface is None else str(surface))


@dataclass
class _Nudged:
    instance: str
    body_id: int
    dof_address: int
    config: NudgeConfig
    #: Latched on the first push: the horizontal unit vector the shove follows and its start height.
    direction: np.ndarray | None = None
    start_z: float | None = None
    done: bool = False


class NudgeManager(Mechanism):
    """Own the scripted shove and the force it writes."""

    #: Drop below the start height at which the push is over; generous, a carton tips before falling.
    FALL_DROP_M = 0.10
    #: Hard stop on the push, in case the object never falls (wedged, or caught on the shelf).
    MAX_PUSH_S = 20.0

    def __init__(self, backend):
        super().__init__(backend)
        self._nudged: dict[str, _Nudged] = {}
        self._t0: float | None = None

    def rebind(self):
        """Refresh the pushed bodies after a variant switch."""
        if self.model is None:
            self._nudged = {}
            return
        import mujoco

        found = {}
        for instance, (body_name, body_id) in self.backend.bhddl_to_object.items():
            synset = self.backend.bhddl_to_synset.get(instance)
            if synset is None:
                continue
            config = self.backend.object_taxonomy.get_state_config(synset, "nudge")
            if config is None:
                continue
            joint = int(self.model.body_jntadr[int(body_id)])
            if joint < 0 or self.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                raise NudgeError(
                    f"nudge state for {instance!r} ({body_name}) but its body has no free "
                    f"joint — a force on a fixed body does nothing")
            found[instance] = _Nudged(
                instance=instance, body_id=int(body_id),
                dof_address=int(self.model.jnt_dofadr[joint]),
                config=NudgeConfig.from_mapping(config))
        self._nudged = found

    def reset(self):
        """Drop the episode clock and clear every force this wrote."""
        self._t0 = None
        if self.model is None:
            return
        for state in self._nudged.values():
            self.data.xfrc_applied[state.body_id] = 0.0
            state.direction = None
            state.start_z = None
            state.done = False

    def _agent_xy(self):
        """Where the robot is, or None. The push goes towards it."""
        for instance, (_body_name, body_id) in self.backend.bhddl_to_object.items():
            if instance.startswith("agent."):
                return np.asarray(self.data.xpos[int(body_id)], dtype=float)[:2]
        return None

    def _push_direction(self, state, position):
        """Unit vector the shove follows: the short axis of the support `backend.placed_on`
        records (what the `ontop` sampler put the object on), signed towards the robot.
        Without a support it aims straight at the robot."""
        agent = self._agent_xy()
        towards = None if agent is None else agent - position[:2]
        support = self.backend.placed_on.get(int(state.body_id))
        if support is not None and int(support) > 0:
            name = self.backend.id_to_object.get(int(support))
            box = self.backend.utils.get_body_world_box(int(support), name)
            if box is not None:
                half = self.backend.utils.semantic_footprint_half_extents(
                    box, int(support), name)
                depth = int(np.argmin(np.asarray(half, dtype=float)[:2]))
                rot = np.asarray(self.data.xmat[int(support)], dtype=float).reshape(3, 3)
                axis = np.asarray(rot[:2, depth], dtype=float)
                norm = float(np.linalg.norm(axis))
                if norm > 1e-6:
                    axis = axis / norm
                    if towards is not None and float(np.dot(axis, towards)) < 0.0:
                        axis = -axis
                    return axis
        norm = 0.0 if towards is None else float(np.linalg.norm(towards))
        if norm < 1e-6:
            # Nothing to aim at: the body's own +x is as good as any.
            rot = np.asarray(self.data.xmat[state.body_id], dtype=float).reshape(3, 3)
            return np.asarray(rot[:2, 0], dtype=float)
        return np.asarray(towards, dtype=float) / norm

    def _on_its_support(self, state):
        """Was this put on the thing the state is scoped to? No scope means anywhere."""
        if state.config.support is None:
            return True
        support = self.backend.placed_on.get(int(state.body_id))
        if support is None or int(support) <= 0:
            return False
        name = self.backend.id_to_object.get(int(support)) or ""
        if state.config.support not in name:
            return False
        if state.config.surface is None:
            return True
        # `placed_on_surface` holds the sites the `ontop` sampler drew from; compare site names.
        placed = self.backend.placed_on_surface.get(int(state.body_id))
        if not placed:
            return False
        body_name, members = placed
        wanted = self.backend.region_manager.resolve_ontop_sites(
            body_name, [state.config.surface]) or []
        return bool(set(members) & set(wanted))

    def advance(self):
        """Push, once the wait is over and until the object has left the shelf."""
        if not self._nudged:
            return
        now = float(self.data.time)
        if self._t0 is None:
            self._t0 = now
        elapsed = now - self._t0

        for state in self._nudged.values():
            if state.done:
                continue
            position = np.asarray(self.data.xpos[state.body_id], dtype=float)
            if position[2] < HIDDEN_Z_CUTOFF:
                continue                 # an `or` branch did not choose this one
            if elapsed < state.config.delay_s:
                continue
            if state.direction is None:
                if not self._on_its_support(state):
                    state.done = True    # placed somewhere this push does not belong
                    continue
                state.direction = self._push_direction(state, position)
                state.start_z = float(position[2])
            if (position[2] < state.start_z - self.FALL_DROP_M
                    or elapsed > state.config.delay_s + self.MAX_PUSH_S):
                self.data.xfrc_applied[state.body_id] = 0.0
                state.done = True
                continue
            velocity = np.asarray(
                self.data.qvel[state.dof_address:state.dof_address + 2], dtype=float)
            if float(np.linalg.norm(velocity)) >= state.config.speed_mps:
                self.data.xfrc_applied[state.body_id, :3] = 0.0
                continue
            self.data.xfrc_applied[state.body_id, :3] = (
                state.direction[0] * state.config.force_n,
                state.direction[1] * state.config.force_n,
                0.0)


register(State(
    name='nudge',
    predicates={},
    mechanism=NudgeManager,
    attr='nudge',
    configs=('nudge',),
    doc='after a delay, push a carton toward the robot from the configured shelf level',
))
