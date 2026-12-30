"""Conveyor belts: a support region that carries whatever rests on it.

WHERE a belt is lives in the asset as a ``conveyor_N`` box site; HOW it behaves lives in
the synset's ``states.conveyor`` (speed, direction, grip, friction, support tolerance).
Each substep every free task body resting on a belt face is driven toward belt speed by a
force applied at the face, and released the moment the robot touches it or it leaves."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from bhddl.mujoco.geometry import clip_float
from bhddl.naming import AGENT_SYNSET, ROBOT_ROOT_BODY, site_stem
from bhddl.mujoco.scene.constants import HIDDEN_Z_CUTOFF
from bhddl.utils import body_name_to_synset

import mujoco
from bhddl.mujoco.states.base import Mechanism
from bhddl.mujoco.states.registry import State, register


class ConveyorError(RuntimeError):
    """Conveyor metadata and compiled geometry disagree."""


@dataclass(frozen=True)
class ConveyorConfig:
    """How a belt BEHAVES. WHERE it is lives in the asset, as a ``conveyor_N`` site."""

    speed_mps: float
    axis: np.ndarray                  # travel direction in the SUPPORT's body frame
    grip_accel_mps2: float
    max_accel_mps2: float
    surface_friction: float
    support_tolerance_m: float
    sites: tuple                      # site stems of the driven region (e.g. conveyor_1, ontop_1)

    @classmethod
    def from_mapping(cls, config):
        if not isinstance(config, Mapping):
            raise ConveyorError("conveyor state configuration must be an object")
        required = ("speed_mps", "axis", "grip_accel_mps2", "max_accel_mps2",
                    "surface_friction", "support_tolerance_m")
        missing = [key for key in required if key not in config]
        if missing:
            raise ConveyorError(
                f"conveyor state configuration is missing: {', '.join(missing)}")
        axis = config["axis"]
        if not isinstance(axis, Sequence) or len(axis) != 3:
            raise ConveyorError("conveyor axis must be three numbers")
        axis = np.asarray([float(v) for v in axis], dtype=float)
        norm = float(np.linalg.norm(axis))
        if norm < 1e-9:
            raise ConveyorError("conveyor axis must not be the zero vector")
        speed = float(config["speed_mps"])
        if speed <= 0.0:
            raise ConveyorError("conveyor speed_mps must be positive")
        grip = float(config["grip_accel_mps2"])
        if grip <= 0.0:
            raise ConveyorError("conveyor grip_accel_mps2 must be positive")
        cap = float(config["max_accel_mps2"])
        if cap < grip:
            raise ConveyorError(
                "conveyor max_accel_mps2 must be at least grip_accel_mps2: the cap has to "
                "leave room for the ramp on top of the belt friction it is cancelling")
        friction = float(config["surface_friction"])
        if friction <= 0.0:
            raise ConveyorError(
                "conveyor surface_friction must be positive: a frictionless belt cannot "
                "hold what is parked on it while the robot reaches for it")
        tolerance = float(config["support_tolerance_m"])
        if "sites" not in config:
            raise ConveyorError("conveyor config needs `sites`: the site stems of the belt surface "
                                "(conveyor_1, or ontop_1 when the belt is an ontop surface)")
        stems = config["sites"]
        if not isinstance(stems, (list, tuple)) or not stems or \
                any(not isinstance(x, str) or not x for x in stems):
            raise ConveyorError("conveyor `sites` must be a non-empty list of strings")
        if tolerance <= 0.0:
            raise ConveyorError("conveyor support_tolerance_m must be positive")
        return cls(speed_mps=speed, axis=axis / norm, grip_accel_mps2=grip,
                   max_accel_mps2=cap, surface_friction=friction,
                   support_tolerance_m=tolerance,
            sites=tuple(stems),
        )


@dataclass
class _Belt:
    """One ``conveyor_N`` site of one placed support."""

    instance: str
    body_name: str
    body_id: int
    site_name: str
    config: ConveyorConfig
    static: bool                       # support has no dofs, so its frame never moves
    frame: object = None               # cached world SurfaceFrame while `static`
    rotation: object = None            # `frame.rotation`, cached alongside it while `static`
    surface_geoms: tuple = ()          # the colliders that make the face; see _retune_surface
    #: (asset stem, site suffix) for a scene copy found by `_scene_instance_belts`, else None.
    template: object = None
    #: body id -> speed the belt is commanding it, m/s: its spin-up, not a measurement.
    commanded: dict = field(default_factory=dict)


class ConveyorManager(Mechanism):
    """Carry every free task body resting on a declared belt region. The belts are every
    placed support, task instance or scenery copy, whose synset carries a ``conveyor``
    state; with none, ``advance`` returns on its first line."""

    #: Slack outside a belt's footprint a body ORIGIN may sit and still get the full test, m.
    BROAD_MARGIN_M = 0.5

    #: MJCF geom group the object pack puts collision meshes in (visuals are 2, regions 1).
    COLLISION_GEOM_GROUP = 3

    #: Ray grid pitch and start height above the face for finding a belt's colliders, m.
    PROBE_STEP_M = 0.04
    PROBE_RISE_M = 0.05

    #: Max per-component change of a rider's quaternion before its support point is recomputed.
    SUPPORT_QUAT_EPS = 5e-3

    def __init__(self, backend):
        super().__init__(backend)
        self._belts: tuple[_Belt, ...] = ()
        self._robot_root = -1
        self._last_time = None
        self._driven: set[int] = set()
        self._candidate_pool: tuple = ()
        self._broad = None


    # ------------------------------------------------------------------ discovery

    def rebind(self):
        """Rediscover the belts in the CURRENT model. Called on every variant rebind."""
        self._belts = ()
        self._last_time = None
        self._driven = set()
        self._support_cache = {}
        self._candidate_pool = ()
        self._broad = None
        model = self.model
        if model is None:
            return

        self._robot_root = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, ROBOT_ROOT_BODY)

        belts = []
        for instance in sorted(self.backend.bhddl_to_object):
            synset = self.backend.bhddl_to_synset.get(instance)
            if synset is None:
                continue
            config = self.backend.object_taxonomy.get_state_config(synset, "conveyor")
            if config is None:
                continue
            conveyor = ConveyorConfig.from_mapping(config)
            body_name, body_id = self.backend.bhddl_to_object[instance]
            stems = conveyor.sites
            sites = self._conveyor_sites(body_name, stems)
            # An error, not a warning: a belt task with no belt site would silently never move.
            if not sites:
                raise ConveyorError(
                    f"conveyor state for {instance!r} ({body_name}) found no "
                    f"{'/'.join(stems)}_N "
                    f"site on that body — this asset does not carry a belt region. "
                    f"Sites present: "
                    f"{sorted(self.backend.region_manager.get_all_site_names(body_name) or [])}")
            static = int(model.body_dofnum[body_id]) == 0
            for site_name in sites:
                belts.append(_Belt(
                    instance=instance, body_name=body_name, body_id=body_id,
                    site_name=site_name, config=conveyor, static=static,
                ))
        belts.extend(self._scene_instance_belts({belt.body_id for belt in belts}))
        self._belts = tuple(belts)
        if self._belts:
            self._candidate_pool = self._resolve_candidate_pool()
            # Rebind can run before anything has called forward on this model.
            mujoco.mj_kinematics(model, self.data)
            # One ray scan per asset, not per copy: copies share collider offsets.
            faces = {}
            for belt in self._belts:
                if belt.template is None or belt.template not in faces:
                    self._retune_surface(belt)
                    if belt.template is not None:
                        base = int(model.body_geomadr[belt.body_id])
                        faces[belt.template] = tuple(g - base for g in belt.surface_geoms)
                    continue
                base = int(model.body_geomadr[belt.body_id])
                belt.surface_geoms = tuple(base + g for g in faces[belt.template])
                for hit in belt.surface_geoms:
                    model.geom_friction[hit, 0] = belt.config.surface_friction
                    model.geom_priority[hit] = 1
            # geom id -> is it a belt face, for `_bodies_on_belt_face`'s one array pass.
            self._face_geom = np.zeros(model.ngeom, dtype=bool)
            for belt in self._belts:
                self._face_geom[list(belt.surface_geoms)] = True

    def _scene_instance_belts(self, taken):
        """Belts on every STATIC `<asset body>_<N>` scene copy whose synset has a conveyor
        state, skipping bodies in `taken` (already bound as task instances)."""
        model = self.model
        configs = {}
        out = []
        for body_id in range(1, model.nbody):
            if int(model.body_parentid[body_id]) != 0 or body_id in taken:
                continue
            if int(model.body_dofnum[body_id]) != 0:
                continue
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
            match = re.fullmatch(r"(.+)_(\d+)", name)
            if match is None:
                continue
            stem = match.group(1)
            if stem not in configs:
                synset = body_name_to_synset(stem)
                raw = (None if synset is None else
                       self.backend.object_taxonomy.get_state_config(synset, "conveyor"))
                conveyor = None if raw is None else ConveyorConfig.from_mapping(raw)
                configs[stem] = conveyor
            conveyor = configs[stem]
            if conveyor is None:
                continue
            for site_name in self._conveyor_sites(name, conveyor.sites):
                out.append(_Belt(
                    instance=name, body_name=name, body_id=body_id,
                    site_name=site_name, config=conveyor, static=True,
                    template=(stem, site_name[len(name):]),
                ))
        return out

    def _broad_phase(self):
        """(centres, R^T per belt, broad half-extents, AABB lo, AABB hi) for the vectorised
        origin test; the AABB is a superset of every belt's broad box. Cached while every
        belt is static."""
        if self._broad is not None:
            return self._broad
        frames = [self._belt_frame(belt) for belt in self._belts]
        centers = np.array([f.center for f in frames], dtype=float)
        rot_t = np.array([self._belt_rotation(b, f).T for b, f in zip(self._belts, frames)],
                         dtype=float)
        limits = np.array([[f.half_extents[0] + self.BROAD_MARGIN_M,
                            f.half_extents[1] + self.BROAD_MARGIN_M,
                            self.BROAD_MARGIN_M] for f in frames], dtype=float)
        # rot_t is R^T, so |R|[i, j] is |rot_t|[j, i]; `reach[b, i]` is how far belt b's
        # broad box extends from its centre along world axis i.
        reach = np.einsum("bji,bj->bi", np.abs(rot_t), limits)
        lo = tuple(float(v) for v in np.min(centers - reach, axis=0))
        hi = tuple(float(v) for v in np.max(centers + reach, axis=0))
        broad = (centers, rot_t, limits, lo, hi)
        if all(belt.static for belt in self._belts):
            self._broad = broad
        return broad

    def _conveyor_sites(self, body_name, stems):
        """The body's belt sites: those whose instance-prefixed name ends in one of `stems`
        (full `stem_N` names, so `ontop_1` means exactly that site), sorted."""
        # Matched on the full site name: a stem match on "ontop" would sweep in `ontop_2`.
        names = self.backend.region_manager.get_all_site_names(body_name) or []
        wanted = set(stems)
        return sorted(
            n for n in names
            if n and site_stem(n).rsplit('_', 1)[-1] + "_" +
            n.split('__')[0].rsplit('_', 1)[1] in wanted
            or (n or "").split('__')[0].endswith(tuple("_" + w for w in wanted))
        )

    # ------------------------------------------------------------------ episode state

    def reset(self):
        """Forget every item's spin-up and zero the belt's `qfrc_applied` on everything it
        drove; that array persists across steps and would carry into the next episode."""
        for belt in self._belts:
            belt.commanded.clear()
        self._support_cache = {}
        for body_id in self._driven:
            dofadr = int(self.model.body_dofadr[body_id])
            self.data.qfrc_applied[dofadr:dofadr + 6] = 0.0
        self._driven.clear()
        self._last_time = None

    # ------------------------------------------------------------------ per-step rule

    def _belt_frame(self, belt):
        """The belt's top face in world coordinates (centre, tangents, normal, extents)."""
        if belt.static and belt.frame is not None:
            return belt.frame
        frame = self.backend.utils.get_site_top_surface_frame(
            belt.body_id, belt.body_name, belt.site_name)
        if frame is None:
            raise ConveyorError(
                f"conveyor site {belt.site_name!r} on {belt.body_name!r} is not a box site")
        if belt.static:
            belt.frame = frame
        return frame

    def _belt_rotation(self, belt, frame):
        """`frame.rotation` (a property that rebuilds a matrix on every read), cached with
        the frame while the belt is static. Read-only."""
        if belt.static:
            if belt.rotation is None:
                belt.rotation = frame.rotation
            return belt.rotation
        return frame.rotation

    def _retune_surface(self, belt):
        """Find the colliders under the belt face by raycast and set their sliding friction
        to `surface_friction` with `geom_priority` 1, so the belt's value wins MuJoCo's
        max-of-pair rule. A static collider otherwise charges kinetic friction on a rider."""
        model, data = self.model, self.data
        frame = self._belt_frame(belt)
        rotation = frame.rotation
        half = frame.half_extents
        geom_id = np.zeros(1, dtype=np.int32)
        groups = np.zeros(6, dtype=np.uint8)
        groups[self.COLLISION_GEOM_GROUP] = 1
        found = set()
        us = np.arange(-half[0] + self.PROBE_STEP_M, half[0], self.PROBE_STEP_M)
        vs = np.arange(-half[1] + self.PROBE_STEP_M, half[1], self.PROBE_STEP_M)
        for u in us:
            for v in vs:
                start = (frame.center + rotation[:, 0] * u + rotation[:, 1] * v
                         + frame.normal * self.PROBE_RISE_M)
                distance = mujoco.mj_ray(model, data, start, -frame.normal,
                                         groups, 1, -1, geom_id)
                hit = int(geom_id[0])
                if distance >= 0.0 and hit >= 0 and int(model.geom_bodyid[hit]) == belt.body_id:
                    found.add(hit)
        if not found:
            raise ConveyorError(
                f"conveyor {belt.site_name!r}: no collision geometry under the belt face — "
                f"the site is not on a surface")
        for hit in found:
            model.geom_friction[hit, 0] = belt.config.surface_friction
            model.geom_priority[hit] = 1
        belt.surface_geoms = tuple(sorted(found))

    def _support_bottom_z(self, body_id, belt, frame, fallback_z):
        """World z of the lowest collision point of `body_id` along this belt's normal (the
        rule `ontop` uses), or `fallback_z` without a supported collision geom. The offset
        is cached per (body, belt) while the quaternion stays within `SUPPORT_QUAT_EPS`."""
        data = self.data
        xmat = data.xmat[body_id]
        quat = data.xquat[body_id]
        # Keyed on the belt too: two belts in reach have two normals.
        key = (body_id, belt.site_name)
        cached = self._support_cache.get(key)
        if cached is not None:
            # Unrolled plain-float compare: this is the 1 kHz path.
            (c0, c1, c2, c3), (o0, o1, o2) = cached
            eps = self.SUPPORT_QUAT_EPS
            if (abs(quat[0] - c0) <= eps and abs(quat[1] - c1) <= eps
                    and abs(quat[2] - c2) <= eps and abs(quat[3] - c3) <= eps):
                # xmat[6:9] is the third row of the body frame: world z of the offset.
                return float(data.xpos[body_id][2]
                             + xmat[6] * o0 + xmat[7] * o1 + xmat[8] * o2)
        point = self.backend.utils.lowest_collision_point(body_id, frame.normal)
        if point is None:
            return fallback_z
        rotation = np.asarray(xmat, dtype=float).reshape(3, 3)
        offset = rotation.T @ (np.asarray(point, dtype=float) - data.xpos[body_id])
        self._support_cache[key] = (tuple(map(float, quat)), tuple(map(float, offset)))
        return float(point[2])

    def _resolve_candidate_pool(self):
        """(body id, dof address) of every free non-agent task body, in `bhddl_to_object`
        order: the model-only half of `_free_candidates`, computed once per rebind."""
        model = self.model
        out = []
        for instance, (_body_name, body_id) in self.backend.bhddl_to_object.items():
            if self.backend.bhddl_to_synset.get(instance) == AGENT_SYNSET:
                continue
            if int(model.body_jntnum[body_id]) != 1:
                continue
            jnt = int(model.body_jntadr[body_id])
            if int(model.jnt_type[jnt]) != mujoco.mjtJoint.mjJNT_FREE:
                continue
            out.append((int(body_id), int(model.body_dofadr[body_id])))
        return tuple(out)

    def _free_candidates(self):
        """Free task bodies that could be on a belt, as (body_id, dof address): the pool
        from `_resolve_candidate_pool` minus whatever is parked below `HIDDEN_Z_CUTOFF`."""
        xpos = self.data.xpos
        out = []
        for body_id, dofadr in self._candidate_pool:
            if float(xpos[body_id][2]) < HIDDEN_Z_CUTOFF:
                continue
            out.append((body_id, dofadr))
        return out

    def _bodies_touching_robot(self):
        """Root body ids of everything currently in contact with the robot. Sound under
        `mjENBL_SLEEP`: a tree the robot touches is awake, so its contacts exist."""
        model, data = self.model, self.data
        ncon = int(data.ncon)
        if ncon == 0:
            return set()
        root = model.body_rootid
        gbody = model.geom_bodyid
        # One array pass, not a `data.contact[i]` struct view per contact.
        roots1 = root[gbody[data.contact.geom1[:ncon]]]
        roots2 = root[gbody[data.contact.geom2[:ncon]]]
        first = roots1 == self._robot_root
        second = (~first) & (roots2 == self._robot_root)
        touched = set(roots2[first].tolist())
        touched.update(roots1[second].tolist())
        return touched

    def _bodies_on_belt_face(self):
        """Root body ids of everything in contact with a belt face collider. An asleep
        body has no contacts and is absent even when resting on the belt; see `advance`."""
        model, data = self.model, self.data
        ncon = int(data.ncon)
        if ncon == 0:
            return set()
        root = model.body_rootid
        gbody = model.geom_bodyid
        geom1 = data.contact.geom1[:ncon]
        geom2 = data.contact.geom2[:ncon]
        first = self._face_geom[geom1]
        second = self._face_geom[geom2]
        touched = set(root[gbody[geom2[first]]].tolist())
        touched.update(root[gbody[geom1[second]]].tolist())
        return touched

    def _riders_many(self, candidates):
        """`advance`'s membership pass for several belts: the origin test runs against all
        belts at once, and a body is released only when it rests on NO belt, so a box
        crossing the seam between abutting segments keeps its spin-up."""
        data = self.data
        xpos = data.xpos
        centers, rot_t, limits, lo, hi = self._broad_phase()
        riders = []
        for body_id, dofadr in candidates:
            px, py, pz = xpos[body_id]
            if (px < lo[0] or px > hi[0] or py < lo[1] or py > hi[1]
                    or pz < lo[2] or pz > hi[2]):
                # Outside every belt's broad box: same outcome as `near` empty below.
                self._release(body_id, dofadr)
                continue
            local = np.einsum("bij,bj->bi", rot_t, xpos[body_id] - centers)
            near = np.flatnonzero(np.all(np.abs(local) <= limits, axis=1))
            if not len(near):
                self._release(body_id, dofadr)
                continue
            box = self.backend.utils.get_body_world_box(body_id)
            if box is None:
                continue
            on_any = False
            for k in near:
                belt = self._belts[int(k)]
                frame = self._belt_frame(belt)
                half = frame.half_extents
                bottom = np.array([box.center[0], box.center[1],
                                   self._support_bottom_z(body_id, belt, frame, box.lower[2])])
                rel = rot_t[k] @ (bottom - frame.center)
                tolerance = belt.config.support_tolerance_m
                if (abs(rel[0]) <= half[0] and abs(rel[1]) <= half[1]
                        and -tolerance <= rel[2] <= tolerance):
                    direction = data.xmat[belt.body_id].reshape(3, 3) @ belt.config.axis
                    riders.append((belt, frame, body_id, dofadr, direction))
                    on_any = True
                else:
                    belt.commanded.pop(body_id, None)
            if not on_any:
                self._release(body_id, dofadr)
        return riders

    def _release(self, body_id, dofadr):
        """Stop driving one body: drop its spin-up and clear the force still on it."""
        for belt in self._belts:
            belt.commanded.pop(body_id, None)
        if body_id in self._driven:
            self.data.qfrc_applied[dofadr:dofadr + 6] = 0.0
            self._driven.discard(body_id)

    def advance(self):
        """Drive everything resting on a belt toward belt speed: each rider's commanded
        speed ramps at `grip_accel_mps2`, and the force needed to meet it (capped at
        `max_accel_mps2`) is applied at the belt face. `dt` is read off `data.time`."""
        if not self._belts:
            return

        # Hoisted: `self.data` is a property chain, read per candidate below.
        data = self.data
        xpos = data.xpos
        now = float(data.time)
        dt = self.model.opt.timestep if self._last_time is None else now - self._last_time
        self._last_time = now
        if dt <= 0.0:
            return                       # replay rewound the clock; nothing to integrate

        candidates = self._free_candidates()
        if not candidates:
            return

        riders = []            # (belt, belt top face, body id, dof address, direction)
        if len(self._belts) > 1:
            riders = self._riders_many(candidates)
        else:
            for belt in self._belts:
                frame = self._belt_frame(belt)
                rotation = self._belt_rotation(belt, frame)     # columns: u, v, normal
                rotation_t = rotation.T
                center = frame.center
                half = frame.half_extents
                for body_id, dofadr in candidates:
                    origin_local = rotation_t @ (xpos[body_id] - center)
                    if (abs(origin_local[0]) > half[0] + self.BROAD_MARGIN_M
                            or abs(origin_local[1]) > half[1] + self.BROAD_MARGIN_M
                            or abs(origin_local[2]) > self.BROAD_MARGIN_M):
                        self._release(body_id, dofadr)
                        continue
                    box = self.backend.utils.get_body_world_box(body_id)
                    if box is None:
                        continue
                    # bbox says where over the belt, collision geometry says how high: the
                    # same split `ontop` makes, and a pose test survives `mjENBL_SLEEP`.
                    bottom = np.array([box.center[0], box.center[1],
                                       self._support_bottom_z(body_id, belt, frame, box.lower[2])])
                    local = rotation_t @ (bottom - center)
                    tolerance = belt.config.support_tolerance_m
                    on_belt = (abs(local[0]) <= half[0] and abs(local[1]) <= half[1]
                               and -tolerance <= local[2] <= tolerance)
                    if not on_belt:
                        # Off the end or lifted off: stop driving and forget the spin-up.
                        self._release(body_id, dofadr)
                        continue
                    direction = data.xmat[belt.body_id].reshape(3, 3) @ belt.config.axis
                    riders.append((belt, frame, body_id, dofadr, direction))

        if not riders:
            return

        # Only now is the contact list worth walking.
        held = self._bodies_touching_robot()
        on_face = self._bodies_on_belt_face()
        awake = data.body_awake
        root = self.model.body_rootid
        for belt, frame, body_id, dofadr, direction in riders:
            if int(root[body_id]) in held:
                # The robot owns it: a veto, or the belt pulls groceries out of its fingers.
                self._release(body_id, dofadr)
                continue
            if int(root[body_id]) not in on_face and awake[body_id] != 0:
                # In the air over the belt: no drive (it would be a pure couple), keep the
                # spin-up. An asleep body has no contacts and counts as resting.
                if body_id in self._driven:
                    data.qfrc_applied[dofadr:dofadr + 6] = 0.0
                    self._driven.discard(body_id)
                continue
            config = belt.config
            speed = float(np.dot(data.qvel[dofadr:dofadr + 3], direction))
            command = belt.commanded.get(body_id)
            if command is None:
                # Newly on the belt: the ramp starts from the item's own speed.
                command = speed
            # Toward belt speed at the grip rate, in both directions.
            command += float(clip_float(config.speed_mps - command,
                                        -config.grip_accel_mps2 * dt,
                                        config.grip_accel_mps2 * dt))
            accel = float(clip_float((command - speed) / dt,
                                     -config.max_accel_mps2, config.max_accel_mps2))
            self._drive_at_surface(body_id, dofadr, direction * accel, frame)
            belt.commanded[body_id] = command

    def _drive_at_surface(self, body_id, dofadr, accel, frame):
        """Write (not accumulate) `mass * accel` into `qfrc_applied` as a force at the point
        of the belt face under the centre of mass. Writing `qfrc_applied` also wakes a
        sleeping tree."""
        model, data = self.model, self.data
        com = np.asarray(data.xipos[body_id], dtype=float)
        offset = com - frame.center
        patch = com - frame.normal * float(np.dot(offset, frame.normal))
        data.qfrc_applied[dofadr:dofadr + 6] = 0.0
        mujoco.mj_applyFT(model, data, float(model.body_mass[body_id]) * accel,
                          np.zeros(3), patch, int(body_id), data.qfrc_applied)
        self._driven.add(body_id)


register(State(
    name='conveyor',
    predicates={},
    mechanism=ConveyorManager,
    attr='conveyors',
    configs=('conveyor',),
    doc='a belt that carries what rests on it',
))
