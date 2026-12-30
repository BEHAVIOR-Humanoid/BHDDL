"""Squeezing a bottle: past a grip force, syrup leaves the nozzle and stays where it lands.

`squeezable` on the bottle names the outlet site and the grip that opens it; `syrup_pool` is
the syrup, blobs and drops parked as jointless child bodies. Grip is the balanced part of the
robot's contact force, (sum |f_i| - |sum f_i|) / 2, and the nozzle must be tipped 45 degrees.
Drops fly ballistically and land by ray; a blob rides the body it landed on. `squeezed` counts them."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import mujoco
import numpy as np

from bhddl.naming import ROBOT_ROOT_BODY
from bhddl.mujoco.scene.constants import HIDDEN_POS, HIDDEN_Z_CUTOFF
from bhddl.mujoco.geometry import first_collidable_hit
from bhddl.mujoco.states.base import Mechanism, child_bodies
from bhddl.errors import SamplingError
from bhddl.logic_base import NoHold, UnaryAtomicFormula
from bhddl.mujoco.states.registry import State, register


class SqueezeError(RuntimeError):
    """Squeeze metadata and compiled geometry disagree."""


@dataclass(frozen=True)
class SqueezeConfig:
    """How a bottle opens. Where its nozzle is, is a site in its asset."""

    outlet_site: str
    #: Grip that starts the flow, in newtons of balanced contact force.
    force_threshold_n: float
    #: The flow stops below this fraction of the threshold, so a grip held at it does not stutter.
    release_fraction: float = 0.7
    exit_speed_mps: float = 0.5

    @classmethod
    def from_mapping(cls, config):
        if not isinstance(config, Mapping):
            raise SqueezeError("squeezable state configuration must be an object")
        try:
            outlet = str(config["outlet_site"])
            threshold = float(config["force_threshold_n"])
        except KeyError as exc:
            raise SqueezeError(f"squeezable is missing {exc.args[0]!r}") from exc
        if threshold <= 0.0:
            raise SqueezeError("squeezable force_threshold_n must be positive")
        release = float(config.get("release_fraction", cls.release_fraction))
        if not 0.0 < release <= 1.0:
            raise SqueezeError("squeezable release_fraction must be in (0, 1]")
        return cls(outlet, threshold, release,
                   float(config.get("exit_speed_mps", cls.exit_speed_mps)))


def _quat_mul(a, b):
    """Hamilton product of two (..., 4) arrays."""
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack((aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw), axis=-1)


def _quat_conj(q):
    return q * np.array((1.0, -1.0, -1.0, -1.0))


def _quat_from_z(direction):
    """The shortest rotation taking +z onto the unit vector `direction`."""
    w = 1.0 + float(direction[2])
    if w < 1e-9:
        return np.array((0.0, 1.0, 0.0, 0.0))
    q = np.array((w, -float(direction[1]), float(direction[0]), 0.0))
    return q / np.linalg.norm(q)


class SqueezeManager(Mechanism):
    """Grip detection, drop flight, and the blobs left behind."""

    #: Substeps between flow updates; drops are drawn at 50 Hz and the ray casts are the cost.
    FLOW_EVERY = 20
    #: Largest upward component of the nozzle's axis that still pours: cos(45 degrees).
    MAX_NOZZLE_UP = 0.7071
    #: Time constant of the grip reading, against contact-force chatter.
    GRIP_TAU_S = 0.06
    #: A new blob closer than this to another on the same body spreads instead.
    BLOB_SPACING_M = 0.011
    SPREAD_TRIES = 16
    SPREAD_STEP_M = 0.008
    #: How far a spread may rise or drop from the landing point and still be that surface.
    SPREAD_REACH_M = 0.012
    #: Blob centre above the surface: about half its thickness, so it reads as lying on it.
    SURFACE_OFFSET_M = 0.0012
    DROP_LIFETIME_S = 2.0
    RAY_PASSES = 4
    #: Blobs an object needs before it counts as squeezed onto: a visible line, not a stray drop.
    MIN_BLOBS = 6
    #: Slack around the object's box when `squeezed` looks for blobs on it.
    STAIN_MARGIN_M = 0.008
    PARKED_Z = HIDDEN_POS[2]

    def __init__(self, backend):
        super().__init__(backend)
        self._bottle = -1
        self._config = None
        self._outlet = -1
        self._pool = -1
        self._blobs = np.zeros(0, dtype=int)
        self._drops = np.zeros(0, dtype=int)
        self._robot_root = -1
        #: (flex id, vertex body ids, triangles as vertex positions in that list, radius)
        self._sheets = ()
        self.reset()


    # ------------------------------------------------------------------ binding
    def rebind(self):
        """The active-variant set changed; find the bottle and the pool."""
        self._bottle, self._config, self._outlet, self._pool = -1, None, -1, -1
        self._blobs = np.zeros(0, dtype=int)
        self._drops = np.zeros(0, dtype=int)
        model = self.model
        if model is None:
            return
        for _instance, (_name, body_id) in self.backend.bhddl_to_object.items():
            config = self.backend.get_state_config(body_id, "squeezable")
            if config is not None:
                if self._bottle >= 0:
                    raise SqueezeError(
                        f"squeeze supports one squeezable per scene; {_instance!r} is a second one")
                self._bind_bottle(int(body_id), SqueezeConfig.from_mapping(config))
            if self.backend.get_state_config(body_id, "syrup_pool") is not None:
                if self._pool >= 0:
                    raise SqueezeError(
                        f"squeeze supports one syrup_pool per scene; {_instance!r} is a second one")
                self._bind_pool(int(body_id))
        self._robot_root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ROBOT_ROOT_BODY)
        self._sheets = tuple(self._sheet(f) for f in range(int(model.nflex))
                             if int(model.flex_dim[f]) == 2 and int(model.flex_vertnum[f]))
        self.reset()

    def _sheet(self, flex_id):
        model = self.model
        adr, count = int(model.flex_vertadr[flex_id]), int(model.flex_vertnum[flex_id])
        start, elements = int(model.flex_elemdataadr[flex_id]), int(model.flex_elemnum[flex_id])
        triangles = np.asarray(model.flex_elem[start:start + 3 * elements], dtype=int).reshape(-1, 3)
        return (flex_id, np.asarray(model.flex_vertbodyid[adr:adr + count], dtype=int),
                triangles, float(model.flex_radius[flex_id]))

    def _bind_bottle(self, body_id, config):
        model = self.model
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        for site in range(model.nsite):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, site) or ""
            if model.site_bodyid[site] == body_id and name.endswith(config.outlet_site):
                self._bottle, self._config, self._outlet = body_id, config, site
                return
        raise SqueezeError(f"{body_name} declares no site named {config.outlet_site!r}")

    def _bind_pool(self, body_id):
        model = self.model
        children = child_bodies(model, body_id)
        named = [(b, mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "") for b in children]
        self._pool = body_id
        self._blobs = np.array([b for b, n in named if "_blob_" in n], dtype=int)
        self._drops = np.array([b for b, n in named if "_drop_" in n], dtype=int)
        if not len(self._blobs) or not len(self._drops):
            raise SqueezeError("syrup_pool body has no _blob_ or _drop_ children")

    def reset(self):
        """New episode: all the syrup is back in the bottle."""
        self._tick = 0
        self._grip = 0.0
        self._flowing = False
        self._used = 0                  # blobs handed out so far
        self._flight = {}               # drop body id -> [position, velocity, age]
        count = len(self._blobs)
        self._host = np.full(count, -1, dtype=int)
        self._rel_pos = np.zeros((count, 3))
        self._rel_quat = np.tile((1.0, 0.0, 0.0, 0.0), (count, 1))
        self._riding = np.zeros(0, dtype=int)
        if self.model is not None and self._pool >= 0:
            for bodies in (self._blobs, self._drops):
                self.model.body_pos[bodies] = (0.0, 0.0, self.PARKED_Z)
                self.model.body_quat[bodies] = (1.0, 0.0, 0.0, 0.0)

    # ------------------------------------------------------------------ queries

    @property
    def flowing(self) -> bool:
        return self._flowing

    def stain_count(self, body_id) -> int:
        """Blobs lying on this object's box, read from where the blobs are."""
        if self._pool < 0 or self.model is None or self.data is None:
            return 0
        alive = self._blobs[self.model.body_pos[self._blobs, 2] > self.PARKED_Z / 2.0]
        if not len(alive):
            return 0
        body_name = self.backend.id_to_object.get(int(body_id))
        box = self.backend.utils.get_body_world_box(int(body_id), body_name)
        if box is None:
            return 0
        local = (np.asarray(self.data.xpos[alive]) - box.center) @ box.rotation
        half = 0.5 * np.asarray(box.dimensions, dtype=float) + self.STAIN_MARGIN_M
        return int(np.count_nonzero(np.all(np.abs(local) <= half, axis=1)))

    def is_squeezed(self, body_id) -> bool:
        return self.stain_count(body_id) >= self.MIN_BLOBS

    # ------------------------------------------------------------------ tick
    def advance(self):
        if self._bottle < 0 or self._pool < 0 or self.model is None or self.data is None:
            return
        self._ride()
        self._tick += 1
        if self._tick % self.FLOW_EVERY:
            return
        if self.data.xpos[self._bottle][2] < HIDDEN_Z_CUTOFF:
            return
        dt = self.FLOW_EVERY * float(self.model.opt.timestep)
        self._update_grip(dt)
        if self._flowing and self._nozzle_tipped() and self._used < len(self._blobs):
            self._emit()
        self._fly(dt)

    def _update_grip(self, dt):
        self._grip += (self._squeeze_force() - self._grip) * min(dt / self.GRIP_TAU_S, 1.0)
        threshold = self._config.force_threshold_n
        if self._flowing:
            self._flowing = self._grip >= threshold * self._config.release_fraction
        else:
            self._flowing = self._grip >= threshold

    def _squeeze_force(self) -> float:
        """The balanced part of the robot's normal forces on the bottle, in newtons."""
        model, data = self.model, self.data
        if not data.ncon:
            return 0.0
        pairs = data.contact.geom[:data.ncon]
        bodies = model.geom_bodyid[pairs]
        roots = model.body_rootid[bodies]
        first = (bodies[:, 0] == self._bottle) & (roots[:, 1] == self._robot_root)
        second = (bodies[:, 1] == self._bottle) & (roots[:, 0] == self._robot_root)
        indices = np.flatnonzero(first | second)
        if not len(indices):
            return 0.0
        wrench = np.zeros(6)
        magnitude, total = 0.0, np.zeros(3)
        for i in indices:
            mujoco.mj_contactForce(model, data, int(i), wrench)
            # The contact normal is frame row 0 and points from geom 1 to geom 2.
            normal = data.contact.frame[i][:3] * wrench[0]
            magnitude += abs(float(wrench[0]))
            total += normal if second[i] else -normal
        return 0.5 * (magnitude - float(np.linalg.norm(total)))

    def _outlet_axis(self):
        return np.asarray(self.data.site_xmat[self._outlet], dtype=float).reshape(3, 3)[:, 2]

    def _nozzle_tipped(self) -> bool:
        return float(self._outlet_axis()[2]) <= self.MAX_NOZZLE_UP

    def _emit(self):
        for drop in self._drops:
            if int(drop) not in self._flight:
                position = np.array(self.data.site_xpos[self._outlet], dtype=float)
                velocity = self._outlet_axis() * self._config.exit_speed_mps
                self._flight[int(drop)] = [position, velocity, 0.0]
                return

    def _fly(self, dt):
        gravity = np.asarray(self.model.opt.gravity, dtype=float)
        for drop, state in list(self._flight.items()):
            position, velocity, age = state
            step = velocity * dt + 0.5 * gravity * dt * dt
            length = float(np.linalg.norm(step))
            direction = step / max(length, 1e-9)
            hit = self._cast(position, direction, length)
            if hit is not None:
                self._land(*hit)
                self._park_drop(drop)
                continue
            age += dt
            if age > self.DROP_LIFETIME_S:
                self._park_drop(drop)
                continue
            state[0], state[1], state[2] = position + step, velocity + gravity * dt, age
            self._pose_drop(drop, state[0], state[1])

    def _park_drop(self, drop):
        self._flight.pop(drop, None)
        self.model.body_pos[drop] = (0.0, 0.0, self.PARKED_Z)

    def _pose_drop(self, drop, position, velocity):
        speed = float(np.linalg.norm(velocity))
        axis = velocity / speed if speed > 1e-6 else np.array((0.0, 0.0, -1.0))
        self._write_pose(np.array((drop,)), position[None], _quat_from_z(axis)[None])

    # ------------------------------------------------------------------ landing
    def _cast(self, start, direction, reach):
        """(surface, host body, point, outward normal) of the first thing within `reach`.
        `surface` is what a spread stays on: a whole object (its root body) or a whole flex sheet.
        """
        best = None
        geom, distance, normal = self._first_collidable(start, direction, reach)
        if geom is not None:
            body = int(self.model.geom_bodyid[geom])
            # The whole object, not the one body hit: a hinged slice is many bodies and syrup crosses.
            surface = ("body", int(self.model.body_rootid[body]))
            best = (distance, surface, body, start + direction * distance, normal)
        for sheet in self._sheets:
            hit = self._sheet_hit(sheet, start, direction, reach)
            if hit is not None and (best is None or hit[0] < best[0]):
                best = hit
        return None if best is None else best[1:]

    def _first_collidable(self, start, direction, reach):
        """(geom, distance, normal) of the first collidable geom within `reach`, else Nones. Visual
        render groups are peeled off one pass at a time, as SurfaceDustManager._first_collidable."""
        normal = np.zeros(3)
        gid, distance = first_collidable_hit(self.model, self.data, start, direction,
                                             exclude_body=self._bottle, reach=reach,
                                             passes=self.RAY_PASSES, normal=normal)
        if gid is None:
            return None, None, None
        facing = normal if float(normal @ direction) <= 0.0 else -normal
        return gid, distance, facing / max(float(np.linalg.norm(facing)), 1e-12)

    def _sheet_hit(self, sheet, start, direction, reach):
        """The first triangle of a flex sheet the ray meets, each lifted by the vertex radius
        toward the ray -- the surface its spheres present -- as (distance, surface, vertex
        body, point, normal), or None."""
        flex_id, bodies, triangles, radius = sheet
        corners = np.asarray(self.data.xpos[bodies], dtype=float)[triangles]     # (T, 3, 3)
        edge1, edge2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        normals = np.cross(edge1, edge2)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        normals *= np.where(normals @ direction > 0.0, -1.0, 1.0)[:, None]      # face the drop
        origin = corners[:, 0] + normals * radius
        # Moeller-Trumbore, all triangles at once.
        p = np.cross(direction, edge2)
        det = np.einsum("ij,ij->i", edge1, p)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        offset = start - origin
        u = np.einsum("ij,ij->i", offset, p) * inv
        q = np.cross(offset, edge1)
        v = (q @ direction) * inv
        t = np.einsum("ij,ij->i", edge2, q) * inv
        hits = ok & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t >= 0.0) & (t <= reach)
        if not hits.any():
            return None
        k = int(np.flatnonzero(hits)[np.argmin(t[hits])])
        weights = (1.0 - u[k] - v[k], u[k], v[k])
        vertex = int(bodies[triangles[k][int(np.argmax(weights))]])
        return (float(t[k]), ("flex", flex_id), vertex, start + direction * t[k], normals[k])

    def _crowded(self, point):
        placed = self._blobs[:self._used]
        if not len(placed):
            return False
        gaps = np.linalg.norm(self._blob_world_positions(placed) - point, axis=1)
        return bool(np.any(gaps < self.BLOB_SPACING_M))

    def _blob_world_positions(self, blobs):
        pool_pos = np.asarray(self.data.xpos[self._pool], dtype=float)
        pool_mat = np.asarray(self.data.xmat[self._pool], dtype=float).reshape(3, 3)
        return pool_pos + self.model.body_pos[blobs] @ pool_mat.T

    def _land(self, surface, host, point, normal):
        """Lay one blob where the drop hit, or beside it if that spot is taken."""
        if self._used >= len(self._blobs):
            return
        spot = self._free_spot(surface, host, point, normal)
        if spot is not None:
            self._place_blob(*spot, normal)

    def _free_spot(self, surface, host, point, normal):
        """(host, point) of the nearest uncovered spot on the same surface around `point`."""
        if not self._crowded(point):
            return host, point
        helper = np.array((1.0, 0.0, 0.0)) if abs(normal[0]) < 0.9 else np.array((0.0, 1.0, 0.0))
        u = np.cross(normal, helper)
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        for k in range(1, self.SPREAD_TRIES + 1):
            angle = 2.39996 * k                     # the golden angle fills a disc evenly
            radius = self.SPREAD_STEP_M * np.sqrt(k)
            start = point + normal * self.SPREAD_REACH_M + (np.cos(angle) * u + np.sin(angle) * v) * radius
            hit = self._cast(start, -normal, 2.0 * self.SPREAD_REACH_M)
            if hit is None or hit[0] != surface:
                continue
            if not self._crowded(hit[2]):
                return hit[1], hit[2]
        return None

    def _place_blob(self, host, point, normal):
        index = self._used
        self._used += 1
        position = point + normal * self.SURFACE_OFFSET_M
        quat = _quat_from_z(normal)
        self._write_pose(self._blobs[index:index + 1], position[None], quat[None])
        # A body welded to the world never moves, so a blob on it needs no further writes.
        if int(self.model.body_weldid[host]) == 0:
            return
        host_mat = np.asarray(self.data.xmat[host], dtype=float).reshape(3, 3)
        host_quat = np.asarray(self.data.xquat[host], dtype=float)
        self._host[index] = host
        self._rel_pos[index] = host_mat.T @ (position - np.asarray(self.data.xpos[host]))
        self._rel_quat[index] = _quat_mul(_quat_conj(host_quat), quat)
        self._riding = np.flatnonzero(self._host >= 0)

    def _ride(self):
        """Put every blob back on the moving body it landed on."""
        riding = self._riding
        if not len(riding):
            return
        hosts = self._host[riding]
        mats = np.asarray(self.data.xmat[hosts], dtype=float).reshape(-1, 3, 3)
        positions = (np.asarray(self.data.xpos[hosts], dtype=float)
                     + np.einsum("nij,nj->ni", mats, self._rel_pos[riding]))
        quats = _quat_mul(np.asarray(self.data.xquat[hosts], dtype=float), self._rel_quat[riding])
        self._write_pose(self._blobs[riding], positions, quats)

    def _write_pose(self, bodies, positions, quats):
        """World poses -> poses in the pool's frame, which is what the model stores."""
        pool_mat = np.asarray(self.data.xmat[self._pool], dtype=float).reshape(3, 3)
        pool_pos = np.asarray(self.data.xpos[self._pool], dtype=float)
        pool_quat = np.asarray(self.data.xquat[self._pool], dtype=float)
        self.model.body_pos[bodies] = (positions - pool_pos) @ pool_mat
        self.model.body_quat[bodies] = _quat_mul(_quat_conj(pool_quat), quats)


class SqueezedPredicate(NoHold, UnaryAtomicFormula):
    """Enough syrup has been squeezed onto this object to see. Reads SqueezeManager, which
    counts the blobs lying on it; syrup is never removed, so there is nothing to debounce."""

    predicate = 'squeezed'

    def _evaluate(self, obj_id, sub_predicate=None):
        if sub_predicate:
            raise ValueError(f"squeezed takes no sub-predicate, got {sub_predicate}")
        return self.backend.squeeze.is_squeezed(obj_id)

    def _sample(self, obj_id, binary_state, sub_predicate=None):
        if binary_state:
            raise SamplingError(
                "squeezed cannot be sampled: syrup lands on an object during the episode - "
                "put `(squeezed ...)` in the goal, not the init")


register(State(
    name='squeezed',
    predicates={'squeezed': SqueezedPredicate},
    mechanism=SqueezeManager,
    attr='squeeze',
    configs=('squeezable', 'syrup_pool'),
    doc='an inverted, squeezed bottle drops syrup onto the pool below',
))
