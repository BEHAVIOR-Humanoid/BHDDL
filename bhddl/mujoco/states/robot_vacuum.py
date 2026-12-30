"""A robot vacuum driving at something left on the floor, and what happens when it gets there.

Pushed by a force chasing `speed_mps`, capped at `force_n`, so a foot in the way stops it. It
drives at where the target lay on the first tick (latched), then on to `destination` when it
has one, parking `standoff_m` short. Hitting the target while it still lies on the floor jams
it ("jam") or parks the target away and lays `trail` smears ("swallow"); `vacuumed` reads which."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

import mujoco

from bhddl.mujoco.scene.constants import HIDDEN_POS, HIDDEN_Z_CUTOFF
from bhddl.mujoco.states.base import Mechanism, child_bodies
from bhddl.mujoco.states.registry import State, register


class RobotVacuumError(RuntimeError):
    """Robot vacuum metadata is unusable."""


ON_HIT = ("jam", "swallow")


@dataclass(frozen=True)
class RobotVacuumConfig:
    """Where the vacuum heads, how hard it goes, and what running into the target does."""

    #: Synset of the things on the floor it runs over. It drives at the first one's spot.
    target: str
    #: Seconds parked before it sets off, measured from the episode's first tick.
    delay_s: float
    speed_mps: float
    #: Most horizontal force it can apply. Low enough for a foot in the way to stop it.
    force_n: float
    #: Synset it carries on towards after the target's spot. None stops at the spot.
    destination: Optional[str] = None
    #: Centre distance from `destination` at which it parks.
    standoff_m: float = 0.5
    #: Drive across to the target's row first, then along it, instead of cutting the corner.
    square_route: bool = False
    #: "jam" stops it on the target; "swallow" makes the target vanish and drives on.
    on_hit: str = "jam"
    #: Synset whose smears it lays behind itself after swallowing the target.
    trail: Optional[str] = None
    #: Distance driven between two smears; well under a smear's length, so they join.
    trail_spacing_m: float = 0.02
    #: Distance driven after the swallow over which smears are laid; None lays every smear.
    trail_length_m: Optional[float] = None

    @classmethod
    def from_mapping(cls, config):
        if not isinstance(config, Mapping):
            raise RobotVacuumError("robot_vacuum state configuration must be an object")
        missing = [k for k in ("target", "delay_s", "speed_mps", "force_n") if k not in config]
        if missing:
            raise RobotVacuumError(f"robot_vacuum configuration is missing: {', '.join(missing)}")
        delay, speed, force = (float(config[k]) for k in ("delay_s", "speed_mps", "force_n"))
        if delay < 0.0:
            raise RobotVacuumError("robot_vacuum delay_s must not be negative")
        if speed <= 0.0:
            raise RobotVacuumError("robot_vacuum speed_mps must be positive")
        if force <= 0.0:
            raise RobotVacuumError("robot_vacuum force_n must be positive")
        standoff = float(config.get("standoff_m", cls.standoff_m))
        if standoff <= 0.0:
            raise RobotVacuumError("robot_vacuum standoff_m must be positive")
        on_hit = str(config.get("on_hit", cls.on_hit))
        if on_hit not in ON_HIT:
            raise RobotVacuumError(f"robot_vacuum on_hit must be one of {ON_HIT}, got {on_hit!r}")
        spacing = float(config.get("trail_spacing_m", cls.trail_spacing_m))
        if spacing <= 0.0:
            raise RobotVacuumError("robot_vacuum trail_spacing_m must be positive")
        length = config.get("trail_length_m")
        if length is not None and float(length) <= 0.0:
            raise RobotVacuumError("robot_vacuum trail_length_m must be positive")
        destination, trail = config.get("destination"), config.get("trail")
        return cls(target=str(config["target"]), delay_s=delay, speed_mps=speed, force_n=force,
                   destination=None if destination is None else str(destination),
                   standoff_m=standoff, square_route=bool(config.get("square_route", False)),
                   on_hit=on_hit, trail=None if trail is None else str(trail),
                   trail_spacing_m=spacing,
                   trail_length_m=None if length is None else float(length))


@dataclass
class _Vacuum:
    body_id: int
    dof_address: int
    target_body_id: int
    config: RobotVacuumConfig
    #: Every instance of the target synset; running over any of them on the floor counts.
    target_body_ids: frozenset = frozenset()
    destination_body_id: int | None = None
    #: Height of the vacuum's centre above the floor it rolls on.
    ride_height: float = 0.0
    #: (body id, qpos address of its x, y, z slides then yaw hinge) per smear, in laying order.
    trail_spots: tuple = ()
    #: Latched on the first tick: the spot driven at, the ones after it, how high every body lay.
    goal_xy: np.ndarray | None = None
    route: list[np.ndarray] = field(default_factory=list)
    rest_z: np.ndarray | None = None
    arrived: bool = False
    ranover: bool = False
    #: Root of what it ran into, once `ranover` is set.
    hit_id: int | None = None
    #: Smears laid so far, and where the vacuum stood when it laid the last one.
    trail_laid: int = 0
    trail_last_xy: np.ndarray | None = None


class Parker:
    """Take things out of the world the way an `absent` object waits, and put them back.
    A parked body sits out of sight with its collision off and gravity-compensated, so it
    does not keep falling; `restore` undoes exactly what `park` changed."""

    def __init__(self, backend):
        self.backend = backend
        #: Collision switched off by a park: flex id or geom id -> (contype, conaffinity).
        self._muted_flex: dict[int, tuple[int, int]] = {}
        self._muted_geoms: dict[int, tuple[int, int]] = {}
        #: Gravity compensation a park switched on: body id -> what it was.
        self._floated: dict[int, float] = {}

    def restore(self):
        """Every collision and gravity compensation a park changed, back as it was."""
        model = self.backend.model
        if model is None:
            return
        for flex, (contype, conaffinity) in self._muted_flex.items():
            model.flex_contype[flex] = contype
            model.flex_conaffinity[flex] = conaffinity
        for geom, (contype, conaffinity) in self._muted_geoms.items():
            model.geom_contype[geom] = contype
            model.geom_conaffinity[geom] = conaffinity
        for body, gravcomp in self._floated.items():
            model.body_gravcomp[body] = gravcomp
        self._muted_flex.clear()
        self._muted_geoms.clear()
        self._floated.clear()

    def park(self, root):
        """Park `root` and everything on it out of sight, collision off, floating."""
        model, data = self.backend.model, self.backend.data
        utils = self.backend.utils
        parked = np.array([float(data.xpos[root][0]), float(data.xpos[root][1]), HIDDEN_POS[2]])
        flexes = utils.flex_ids_of_root(root) if int(model.body_jntadr[root]) < 0 else ()
        if flexes:
            utils.set_body_position(root, parked)
            vertices = np.concatenate([utils.flex_vertex_bodies(flex) for flex in flexes])
            self._float(vertices)
            for flex in flexes:
                self._muted_flex.setdefault(
                    flex, (int(model.flex_contype[flex]), int(model.flex_conaffinity[flex])))
                model.flex_contype[flex] = 0
                model.flex_conaffinity[flex] = 0
        else:
            utils.set_body_position(root, parked)
            self._float(np.flatnonzero(model.body_rootid == root))
            for geom in np.flatnonzero(model.body_rootid[model.geom_bodyid] == root):
                self._muted_geoms.setdefault(
                    int(geom), (int(model.geom_contype[geom]), int(model.geom_conaffinity[geom])))
                model.geom_contype[geom] = 0
                model.geom_conaffinity[geom] = 0
        mujoco.mj_kinematics(model, data)

    def _float(self, bodies):
        """Gravity-compensate `bodies` and still every joint they hang on."""
        model, data = self.backend.model, self.backend.data
        for body in (int(b) for b in bodies):
            self._floated.setdefault(body, float(model.body_gravcomp[body]))
            model.body_gravcomp[body] = 1.0
            start = int(model.body_jntadr[body])
            for joint in range(start, start + int(model.body_jntnum[body])):
                width = {mujoco.mjtJoint.mjJNT_FREE: 6, mujoco.mjtJoint.mjJNT_BALL: 3}.get(
                    int(model.jnt_type[joint]), 1)
                dof = int(model.jnt_dofadr[joint])
                data.qvel[dof:dof + width] = 0.0


class RobotVacuumManager(Mechanism):
    """Own the vacuum's drive force and whether it has run over its target."""

    #: Velocity error to acceleration, 1/s.
    SPEED_GAIN = 12.0
    #: Yaw servo on the heading error: stiffness (1/s^2), damping (1/s), torque cap (N m).
    YAW_KP = 30.0
    YAW_KD = 10.0
    YAW_TORQUE_NM = 1.0
    #: Heading error above which it turns on the spot instead of driving.
    TURN_IN_PLACE_RAD = 0.35
    #: Stopping distance from the latched spot.
    ARRIVE_M = 0.03
    #: A target part raised this far above where it lay is in someone's hands, not in the way.
    LIFTED_M = 0.04
    #: How far behind the vacuum's centre a smear lands: inside its rear rim.
    TRAIL_BEHIND_M = 0.12
    #: Smears sit this far above the floor, so they never flicker against it.
    TRAIL_LIFT_M = 0.0008

    def __init__(self, backend):
        super().__init__(backend)
        self._vacuums: dict[int, _Vacuum] = {}
        self._t0: float | None = None
        self._parker = Parker(backend)

    def rebind(self):
        """Refresh the driven bodies after a variant switch."""
        if self.model is None:
            self._vacuums = {}
            return
        model = self.model
        found = {}
        for instance, (body_name, body_id) in self.backend.bhddl_to_object.items():
            synset = self.backend.bhddl_to_synset.get(instance)
            if synset is None:
                continue
            raw = self.backend.object_taxonomy.get_state_config(synset, "robot_vacuum")
            if raw is None:
                continue
            config = RobotVacuumConfig.from_mapping(raw)
            joint = int(model.body_jntadr[int(body_id)])
            if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                raise RobotVacuumError(
                    f"robot_vacuum state for {instance!r} ({body_name}) but its body has no "
                    f"free joint — a force on a fixed body does nothing")
            targets = self._bodies_of_synset(config.target)
            if not targets:
                continue                 # nothing to drive at in this activity
            found[int(body_id)] = _Vacuum(
                body_id=int(body_id), dof_address=int(model.jnt_dofadr[joint]),
                target_body_id=targets[0], target_body_ids=frozenset(targets), config=config,
                destination_body_id=self._body_of_synset(config.destination),
                ride_height=self._ride_height(int(body_id)),
                trail_spots=self._trail_spots(self._body_of_synset(config.trail)))
        self._vacuums = found

    def _bodies_of_synset(self, synset):
        return [int(bid) for other, (_name, bid) in self.backend.bhddl_to_object.items()
                if self.backend.bhddl_to_synset.get(other) == synset]

    def _body_of_synset(self, synset):
        bodies = self._bodies_of_synset(synset)
        return bodies[0] if bodies else None

    def _ride_height(self, body_id):
        """Half the height of the vacuum's cylinder collider: its centre above the floor."""
        model = self.model
        start = int(model.body_geomadr[body_id])
        for geom in range(start, start + int(model.body_geomnum[body_id])):
            if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                return float(model.geom_size[geom][1])
        return 0.0

    def _trail_spots(self, root):
        """(body, qpos address of its three slides and yaw hinge) for every smear under
        `root`, in order."""
        if root is None:
            return ()
        model = self.model
        spots = []
        for body in child_bodies(model, root):
            first = int(model.body_jntadr[body])
            if (int(model.body_jntnum[body]) != 4
                    or any(model.jnt_type[first + k] != mujoco.mjtJoint.mjJNT_SLIDE for k in range(3))
                    or model.jnt_type[first + 3] != mujoco.mjtJoint.mjJNT_HINGE):
                raise RobotVacuumError(
                    f"trail smear {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body)!r} "
                    f"must hang on three slide joints and a yaw hinge")
            spots.append((body, int(model.jnt_qposadr[model.body_jntadr[body]])))
        return tuple(spots)

    def reset(self):
        """Drop the episode clock, the latched spots, every force this wrote and every
        collision a swallow switched off."""
        self._t0 = None
        if self.model is None:
            return
        self._parker.restore()
        for state in self._vacuums.values():
            self.data.xfrc_applied[state.body_id] = 0.0
            state.goal_xy = None
            state.rest_z = None
            state.route = []
            state.arrived = False
            state.ranover = False
            state.hit_id = None
            state.trail_laid = 0
            state.trail_last_xy = None

    def took_in(self, target_id, body_id):
        """Whether vacuum `body_id` ran into `target_id` while it lay on the floor. For
        `vacuumed`: swallowed or jammed on, it reached the thing before anyone cleared it."""
        state = self._vacuums.get(int(body_id))
        return bool(state is not None and state.ranover and state.hit_id == int(target_id))

    def _contact_bodies(self):
        """(ncon, 2) body ids of every contact, flex vertices included: a flex side has geom -1
        and names the flex and the vertex (or element) instead."""
        contact, ncon = self.data.contact, self.data.ncon
        model = self.model
        geoms = np.asarray(contact.geom[:ncon], dtype=int)
        bodies = np.where(geoms >= 0, model.geom_bodyid[np.maximum(geoms, 0)], -1)
        if int(model.nflex) and (geoms < 0).any():
            flexes = np.asarray(contact.flex[:ncon], dtype=int)
            verts = np.asarray(contact.vert[:ncon], dtype=int)
            elems = np.asarray(contact.elem[:ncon], dtype=int)
            for row, side in zip(*np.nonzero(geoms < 0)):
                flex = int(flexes[row, side])
                if flex < 0:
                    continue
                vert = int(verts[row, side])
                if vert < 0 and int(elems[row, side]) >= 0:
                    dim = int(model.flex_dim[flex])
                    adr = int(model.flex_elemdataadr[flex]) + int(elems[row, side]) * (dim + 1)
                    vert = int(model.flex_elem[adr])
                if vert >= 0:
                    bodies[row, side] = int(model.flex_vertbodyid[int(model.flex_vertadr[flex]) + vert])
        return bodies

    def _target_hit(self, state):
        """Root of the target the vacuum is against while that part still lies where it lay,
        or None."""
        if self.data.ncon == 0:
            return None
        bodies = self._contact_bodies()
        for a, b in bodies[(bodies == state.body_id).any(axis=1)]:
            part = int(b) if int(a) == state.body_id else int(a)
            if part < 0:
                continue
            root = int(self.model.body_rootid[part])
            if (root in state.target_body_ids
                    and float(self.data.xpos[part][2]) <= state.rest_z[part] + self.LIFTED_M):
                return root
        return None

    def _stop(self, state):
        self.data.xfrc_applied[state.body_id] = 0.0

    def advance(self):
        """Drive each vacuum at its latched spot until it arrives, or jams on the target."""
        if not self._vacuums:
            return
        now = float(self.data.time)
        if self._t0 is None:
            self._t0 = now
        elapsed = now - self._t0

        for state in self._vacuums.values():
            position = np.asarray(self.data.xpos[state.body_id], dtype=float)
            if position[2] < HIDDEN_Z_CUTOFF:
                continue                 # an `or` branch did not choose this one
            if state.goal_xy is None:
                target = np.asarray(self.data.xpos[state.target_body_id], dtype=float)
                if target[2] < HIDDEN_Z_CUTOFF:
                    continue             # nor this target
                state.route = self._plan_route(state, position[:2], target[:2].copy())
                state.goal_xy = state.route.pop(0)
                state.rest_z = np.asarray(self.data.xpos[:, 2], dtype=float).copy()
            if state.arrived or elapsed < state.config.delay_s:
                continue
            if state.ranover and state.config.on_hit == "jam":
                continue
            if not state.ranover:
                hit = self._target_hit(state)
                if hit is not None:
                    state.ranover = True
                    state.hit_id = int(hit)
                    if state.config.on_hit == "jam":
                        self._stop(state)
                        continue
                    self._parker.park(hit)
                    state.trail_last_xy = position[:2].copy()
            if state.ranover and state.trail_spots:
                self._lay_trail(state, position)
            self._drive(state, position)

    def _lay_trail(self, state, position):
        """One more smear behind the vacuum each `trail_spacing_m` it has driven, its long
        axis turned along the vacuum's heading so consecutive smears join into one streak."""
        if state.trail_laid >= len(state.trail_spots):
            return
        length = state.config.trail_length_m
        if (length is not None
                and (state.trail_laid + 1) * state.config.trail_spacing_m > length + 1e-9):
            return
        if float(np.linalg.norm(position[:2] - state.trail_last_xy)) < state.config.trail_spacing_m:
            return
        state.trail_last_xy = position[:2].copy()
        forward = -np.asarray(self.data.xmat[state.body_id], dtype=float).reshape(3, 3)[:2, 1]
        spot = np.array([*(position[:2] - forward * self.TRAIL_BEHIND_M),
                         position[2] - state.ride_height + self.TRAIL_LIFT_M])
        body, qadr = state.trail_spots[state.trail_laid]
        self.data.qpos[qadr:qadr + 3] += spot - np.asarray(self.data.xpos[body], dtype=float)
        parent = np.asarray(self.data.xmat[int(self.model.body_parentid[body])]).reshape(3, 3)
        self.data.qpos[qadr + 3] = (np.arctan2(forward[1], forward[0])
                                    - np.arctan2(parent[1, 0], parent[0, 0]))
        state.trail_laid += 1

    def _plan_route(self, state, start, spot):
        """The spots to drive at in order, ending `standoff_m` short of any destination."""
        route = [spot]
        if state.config.square_route:
            route.insert(0, np.array([start[0], spot[1]]))
        if state.destination_body_id is not None:
            there = np.asarray(self.data.xpos[state.destination_body_id][:2], dtype=float)
            back = spot - there
            route.append(there + back / np.linalg.norm(back) * state.config.standoff_m)
        return route

    def _drive(self, state, position):
        """Turn towards the spot, then roll at it."""
        offset = state.goal_xy - position[:2]
        distance = float(np.linalg.norm(offset))
        if distance < self.ARRIVE_M:
            if state.route:
                state.goal_xy = state.route.pop(0)
                return
            state.arrived = True
            self._stop(state)
            return

        heading = offset / distance
        # Body -y: the side the camera is on, and what `toward` turns to face the target.
        forward = -np.asarray(self.data.xmat[state.body_id], dtype=float).reshape(3, 3)[:2, 1]
        error = float(np.arctan2(forward[0] * heading[1] - forward[1] * heading[0],
                                 forward @ heading))
        velocity = np.asarray(self.data.qvel[state.dof_address:state.dof_address + 2], dtype=float)
        spin = float(self.data.qvel[state.dof_address + 5])

        speed = 0.0 if abs(error) > self.TURN_IN_PLACE_RAD else state.config.speed_mps
        mass = float(self.model.body_mass[state.body_id])
        force = mass * self.SPEED_GAIN * (heading * speed - velocity)
        norm = float(np.linalg.norm(force))
        if norm > state.config.force_n:
            force *= state.config.force_n / norm

        inertia = float(self.model.body_inertia[state.body_id][2])
        torque = np.clip(inertia * (self.YAW_KP * error - self.YAW_KD * spin),
                         -self.YAW_TORQUE_NM, self.YAW_TORQUE_NM)
        self.data.xfrc_applied[state.body_id] = (force[0], force[1], 0.0, 0.0, 0.0, torque)


register(State(
    name='robot_vacuum',
    predicates={},
    mechanism=RobotVacuumManager,
    attr='robot_vacuum',
    configs=('robot_vacuum',),
    doc='a robot vacuum that drives itself and takes in what it rolls over',
))
