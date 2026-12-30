"""The ground: which geoms are floor, the standable levels above a point, and `onfloor`."""

import numpy as np
import mujoco
from bhddl.errors import SamplingError
from bhddl.logic_base import BinaryAtomicFormula
from bhddl.mujoco.states.registry import State, register


# ========== Floor Predicate ==========

#: The eight +-1 corner signs of a unit box, built once.
_BOX_CORNER_SIGNS = np.array([[sx, sy, sz] for sx in (-1.0, 1.0)
                              for sy in (-1.0, 1.0)
                              for sz in (-1.0, 1.0)])

#: Ground-candidate geom ids of the current scene, keyed by id(model); their poses are still read from `data`.
_GROUND_GEOMS: dict = {}


def _ground_geoms(model):
    """(plane ids, box ids) of this model's ground-marked colliders.

    Ground means contact priority exactly 1 (the ingest's marker); `>= 1` admits hand-contact-tuned geoms.
    """
    hit = _GROUND_GEOMS.get(id(model))
    if hit is not None and hit[0] is model:
        return hit[1], hit[2]
    live = ~((model.geom_contype == 0) & (model.geom_conaffinity == 0))
    cand = live & (model.geom_priority == 1)
    planes = np.nonzero(cand & (model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE))[0]
    boxes = np.nonzero(cand & (model.geom_type == mujoco.mjtGeom.mjGEOM_BOX))[0]
    _GROUND_GEOMS.clear()          # one scene at a time; keeps `model` alive so id() holds
    _GROUND_GEOMS[id(model)] = (model, planes, boxes)
    return planes, boxes


_GROUND_EXTENTS: dict = {}


def _ground_box_extents(model, data, boxes):
    """World-axis (lo, hi) corners of the ground boxes, from their current frames.

    Cached per model and revalidated against the boxes' current poses, so a moved box never returns stale corners.
    """
    xpos = np.asarray(data.geom_xpos)[boxes]
    xmat = np.asarray(data.geom_xmat)[boxes]
    hit = _GROUND_EXTENTS.get(id(model))
    if (hit is not None and hit[0] is model
            and np.array_equal(hit[1], xpos) and np.array_equal(hit[2], xmat)):
        return hit[3]
    half = np.asarray(model.geom_size)[boxes]
    corners = np.einsum("nij,nkj->nki", xmat.reshape(-1, 3, 3),
                        _BOX_CORNER_SIGNS[None, :, :] * half[:, None, :])
    corners += xpos[:, None, :]
    extents = (corners.min(axis=1), corners.max(axis=1))
    _GROUND_EXTENTS.clear()        # one scene at a time, as _GROUND_GEOMS
    _GROUND_EXTENTS[id(model)] = (model, xpos, xmat, extents)
    return extents


def standable_levels(model, data, x, y, headroom=1.5):
    """Heights of the surfaces a body could stand on at (x, y), lowest first, in metres.

    Ground-marked geoms (contact priority 1) over (x, y), minus walls and rails by shape and ceilings by `headroom`.
    """
    planes, boxes = _ground_geoms(model)
    out = [float(z) for z in np.asarray(data.geom_xpos)[planes][:, 2]]
    if len(boxes):
        lo, hi = _ground_box_extents(model, data, boxes)
        thick = hi[:, 2] - lo[:, 2]
        narrow = np.minimum(hi[:, 0] - lo[:, 0], hi[:, 1] - lo[:, 1])
        # A wall is tall AND thin; a bare height cap would reject a thick foundation slab.
        keep = ((lo[:, 0] <= x) & (x <= hi[:, 0])
                & (lo[:, 1] <= y) & (y <= hi[:, 1])
                & ((thick <= 0.8) | (thick <= 0.25 * narrow))          # a wall, not a slab
                & (narrow >= 0.5))                                     # a rail, not a floor
        out.extend(float(v) for v in hi[keep, 2])
    out.sort()
    # Slabs within 5 cm are one floor, at the height of the TOP one (rugs lie on floors).
    merged = []
    for z in out:
        if not merged or z - merged[-1] > 0.05:
            merged.append(z)
        else:
            merged[-1] = z
    return [z for i, z in enumerate(merged)
            if i + 1 == len(merged) or merged[i + 1] - z >= headroom]


def floor_under(model, data, x, y, z):
    """The standable surface a body at (x, y, z) is resting on. 0.0 if there is none."""
    levels = [v for v in standable_levels(model, data, x, y) if v <= z + 1e-6]
    return levels[-1] if levels else 0.0


class OnFloorPredicate(BinaryAtomicFormula):
    """obj1 is on the floor (obj2/floor is ignored but required by BHDDL syntax)."""
    predicate = 'onfloor'
    POSE_ONLY = True

    def _evaluate(self, obj1_id, obj2_id, sub_predicate=None):
        if self.backend.model is None or self.backend.data is None:
            return False

        body_name = self.backend.id_to_object.get(obj1_id)
        if body_name is None:
            return False

        box = self.backend.utils.get_body_world_box(obj1_id, body_name)
        if box is None:
            return False

        try:
            floor_z = self._level_z(obj1_id, sub_predicate)
        except SamplingError:      # fewer standable surfaces under it than level_k asks for
            return False
        return abs(box.lower[2] - floor_z) < self.FLOOR_Z_TOL

    #: How far off its floor a body may sit and still be on it.
    FLOOR_Z_TOL = 0.05

    def _on_any_level(self, obj1_id):
        """Is obj1 on SOME standable surface under it, whichever level? For callers that do not know the level."""
        body_name = self.backend.id_to_object.get(obj1_id)
        if body_name is None:
            return False
        box = self.backend.utils.get_body_world_box(obj1_id, body_name)
        if box is None:
            return False
        pos = np.asarray(self.backend.data.xpos[obj1_id], dtype=float)
        levels = self._floor_levels(float(pos[0]), float(pos[1])) or [0.0]
        bottom = float(box.lower[2])
        return any(abs(bottom - z) < self.FLOOR_Z_TOL for z in levels)

    #: `(onfloor (invert) x floor)` lays x on its head instead of standing it up; yaw is never touched.
    INVERT_SUBPREDICATES = ("invert",)

    #: `(onfloor (level_N) x floor)` picks the Nth standable surface, counting up from the lowest at x's xy.
    LEVEL_SUBPREDICATES = tuple(f"level_{i}" for i in range(1, 7))
    #: A slab is standable only if nothing sits within this many metres above it (drops ceilings).
    LEVEL_HEADROOM = 1.5

    def _parse_sub(self, sub_predicate):
        """(invert, level) from the sub-predicate list. level is 1-based, default 1."""
        if not sub_predicate:
            return False, 1
        names = [sub_predicate] if isinstance(sub_predicate, str) else list(sub_predicate)
        invert = False
        level = 1
        for n in names:
            tok = str(n).strip()
            if tok in self.INVERT_SUBPREDICATES:
                invert = True
            elif tok in self.LEVEL_SUBPREDICATES:
                level = int(tok.split("_")[1])
            else:
                raise ValueError(
                    f"onfloor: unknown sub-predicate {tok!r}; expected one of "
                    f"{list(self.INVERT_SUBPREDICATES) + list(self.LEVEL_SUBPREDICATES)}")
        return invert, level

    def _floor_levels(self, x, y):
        return standable_levels(self.backend.model, self.backend.data, x, y,
                                self.LEVEL_HEADROOM)

    def _level_z(self, obj1_id, sub_predicate):
        """Height of the requested floor under this body, or 0.0 if there is none."""
        _, level = self._parse_sub(sub_predicate)
        pos = np.asarray(self.backend.data.xpos[obj1_id], dtype=float)
        levels = self._floor_levels(float(pos[0]), float(pos[1]))
        if not levels:
            return 0.0
        if level > len(levels):
            raise SamplingError(
                f"onfloor: level_{level} requested at ({pos[0]:.2f}, {pos[1]:.2f}) but "
                f"only {len(levels)} standable surface(s) there "
                f"({[round(z, 3) for z in levels]})")
        return levels[level - 1]

    def _upright_quat(self, obj1_id, invert):
        """The body's current yaw as a wxyz quaternion, tilt removed (or flipped upside down for `invert`).

        Yaw is read off the body's x axis projected onto the ground, so a body on its side still yields its facing.
        """
        R = np.asarray(self.backend.data.xmat[obj1_id], dtype=float).reshape(3, 3)
        fwd = R[:, 0].copy()
        fwd[2] = 0.0
        n = float(np.linalg.norm(fwd))
        yaw = float(np.arctan2(fwd[1], fwd[0])) if n > 1e-9 else 0.0
        qz = np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)])
        if not invert:
            return qz
        flip = np.array([0.0, 0.0, 1.0, 0.0])          # 180 deg about y: +z -> -z
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, qz, flip)
        return out

    def _sample(self, obj1_id, obj2_id, binary_state, sub_predicate=None):
        """Place obj1 on its floor: stand it up (or invert it), then drop it to `_level_z` at its current xy.

        Orientation is applied first because the resting height is read off the world box of the turned body.
        """
        if self.backend.model is None or self.backend.data is None:
            raise SamplingError("onfloor: MuJoCo model or data is unavailable")
        body_name = self.backend.id_to_object.get(obj1_id)
        if body_name is None:
            raise SamplingError(f"onfloor: unresolved body (obj1 id={obj1_id})")
        if not binary_state:
            raise SamplingError(
                f"onfloor cannot be sampled negatively: '{body_name}' being OFF the floor "
                f"is not a placement")
        invert, _ = self._parse_sub(sub_predicate)
        mujoco.mj_kinematics(self.backend.model, self.backend.data)
        self.backend.utils.set_body_quaternion(
            obj1_id, self._upright_quat(obj1_id, invert))
        mujoco.mj_kinematics(self.backend.model, self.backend.data)
        pos1 = np.asarray(self.backend.data.xpos[obj1_id], dtype=float).copy()
        floor_z = self._level_z(obj1_id, sub_predicate)
        box = self.backend.utils.get_body_world_box(obj1_id, body_name)
        target_z = (pos1[2] + floor_z + 0.01 - box.lower[2]
                    if box is not None else floor_z + 0.1)
        self.backend.utils.place_body_at_position(body_name, obj1_id, [pos1[0], pos1[1], target_z])
        mujoco.mj_kinematics(self.backend.model, self.backend.data)


register(State(
    name='onfloor',
    predicates={'onfloor': OnFloorPredicate},
    doc='standing on the floor it was placed on',
))
