"""Pouring: a source with an authored outlet fills whatever cavity sits under it.

A source emits while every condition in its gate holds; pour time is keyed by (source,
receiver) and never decays, so `filled` is irreversible like `cooked`. There is no fluid:
the liquid column and the stream are free effect bodies, parked when idle and posed every substep.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

import mujoco

from bhddl.mujoco.scene.constants import HIDDEN_POS, HIDDEN_Z_CUTOFF
from bhddl.naming import site_stem
from bhddl.mujoco.geometry import first_collidable_hit
from bhddl.mujoco.states.base import Mechanism
from bhddl.mujoco.states.openness import open_threshold
from bhddl.errors import SamplingError
from bhddl.logic_base import BinaryAtomicFormula, NoHold
from bhddl.mujoco.states.registry import State, register


class PourError(RuntimeError):
    """Pour metadata and compiled geometry disagree."""


#: Default cavity fraction `filled(receiver, source)` requires; `states.fillable.fill_level` overrides it.
RECEIVER_FILL_LEVEL = 0.20

#: Visible liquid keeps accumulating after the task threshold, up to this fraction of cavity height.
MAX_RECEIVER_FILL_LEVEL = 0.80


#: Condition kinds a source's gate may list.
COND_ATTACHED = "attached"
COND_OPEN = "open"
COND_POINTING_DOWN = "pointing_down"
#: Something is fastened TO this source (a lid); `attached` is the source sitting on a mount.
COND_COVERED = "covered"

_CONDITIONS = (COND_ATTACHED, COND_OPEN, COND_POINTING_DOWN, COND_COVERED)

#: How the receiver has to be supported for the pour to count.
REST_NONE = "none"
REST_MOUNT_TRAY = "mount_tray"
_RESTS = (REST_NONE, REST_MOUNT_TRAY)


@dataclass(frozen=True)
class PourConfig:
    """The `states.pouring` block as the taxonomy spells it."""

    #: Which liquid this source emits; `(filled glass wine)` accepts only this one.
    liquid: str
    #: Volumetric flow out of the spout, in millilitres per second.
    flow_ml_s: float
    #: Authored site on the source whose origin is the spout; read through `data.site_xpos`.
    outlet_site: str
    #: ((kind, value), ...). Empty means "always".
    conditions: tuple
    #: Joint suffixes the COND_OPEN gate reads; per outlet, since a two-bowl sink has two taps.
    open_suffixes: tuple
    rest: str
    #: Effect body names, one mesh each, resized at runtime.
    stream_body: str
    fill_body: str

    #: Machine (True) ends its own cycle once the receiver is full; valve (False) runs while held. Stream only.
    auto_stop: bool
    #: Liquid leaves at the lowest point of the mouth rim (recomputed each substep) instead of the outlet site.
    outlet_lowest: bool = False

    @classmethod
    def from_mapping(cls, config):
        if not isinstance(config, Mapping):
            raise PourError("pouring state configuration must be an object")
        if "seconds" in config:
            raise PourError(
                "pouring `seconds` is gone; declare `flow_ml_s` instead -- the volumetric "
                "flow out of the spout. The old field was a duration quoted for one "
                "reference cavity, so it silently meant a different pour for every glass. "
                "80 ml/s is a beer tap, 53 a tilted bottle, 40 an espresso group head.")
        flow = float(config.get("flow_ml_s", 40.0))
        if flow <= 0.0:
            raise PourError(f"pouring flow_ml_s must be positive, got {flow}")
        stream = config.get("stream")
        fill = config.get("fill")
        if isinstance(fill, (list, tuple)):
            raise PourError(
                "pouring `fill` is now ONE body name, not a ladder of disc sizes -- the "
                "mesh is resized at runtime. Got a list: " + repr(list(fill)))
        if not stream or not fill:
            raise PourError("pouring needs both `stream` and `fill` body names")
        outlet = str(config.get("outlet") or "")
        if not outlet:
            raise PourError("pouring needs an `outlet` site name")
        raw_conditions = config.get("conditions") or []
        conditions = []
        for entry in raw_conditions:
            if isinstance(entry, Mapping):
                kind, value = str(entry.get("kind")), entry.get("value", True)
            else:
                kind, value = str(entry[0]), (entry[1] if len(entry) > 1 else True)
            if kind not in _CONDITIONS:
                raise PourError(
                    f"unknown pouring condition {kind!r}; expected one of {_CONDITIONS}")
            conditions.append((kind, value))
        rest = str(config.get("rest", REST_NONE))
        if rest not in _RESTS:
            raise PourError(
                f"unknown pouring rest rule {rest!r}; expected one of {_RESTS}. "
                f"`supported` (resting on ANYTHING, which is what a glass in a sink "
                f"basin needs) is not implemented -- no asset can reach it yet, because "
                f"trough_sink has no faucet body and double_basin_kitchen_sink's spout has no site.")
        return cls(
            liquid=str(config.get("liquid") or "liquid"),
            flow_ml_s=flow,
            outlet_site=outlet,
            conditions=tuple(conditions),
            open_suffixes=tuple(str(s) for s in (config.get("open_suffixes") or ())),
            outlet_lowest=bool(config.get("outlet_lowest", False)),
            rest=rest,
            stream_body=str(stream),
            fill_body=str(fill),
            auto_stop=bool(config.get("auto_stop", False)),
        )


def pour_configs(raw):
    """`states.pouring` as a tuple of PourConfig: a list means several outlets on one source,
    each with its own `outlet` site and `open_suffixes`."""
    entries = raw if isinstance(raw, (list, tuple)) else [raw]
    return tuple(PourConfig.from_mapping(e) for e in entries)


@dataclass(frozen=True)
class _Source:
    """One pouring source, with every model-only fact resolved at `rebind`; `advance`
    touches nothing but `data`."""

    body_name: str
    body_id: int
    outlet_site_id: int
    open_hinges: tuple
    #: Hinge open fraction above which COND_OPEN holds: the `open` predicate's own bar for this asset.
    open_bar: float
    config: PourConfig
    #: Effect body this outlet draws its jet with; shares the pool's last body when outlets outnumber stream bodies.
    stream_id: int = -1


@dataclass(frozen=True)
class _Column:
    """One receiver's cavity as a single column, however many `inside_N` boxes author it.

    Membership is measured by `PourManager._measure_column`: a lower region joins only if
    a ray down the cavity axis reaches its floor without touching the vessel."""

    #: Member site names, mouth first.
    sites: tuple
    #: The region whose top is the opening; its radius is what a spout has to be over.
    mouth: str
    #: The region whose floor the liquid is seated on.
    floor: str
    mouth_r: float
    #: Sum of the members' cylinder volumes, m^3 -- the denominator `_fill_seconds` uses.
    volume: float
    #: Axial height from the floor member's floor to the mouth member's top.
    height: float


class _Fill(NamedTuple):
    """What a liquid column is drawn in this substep."""
    receiver_id: int
    cavity: dict
    frac: float
    seat: float


class _Stream(NamedTuple):
    """What a running stream hangs between this substep."""
    outlet_p: "np.ndarray"
    cavity: "dict | None"
    frac: "float | None"
    rate_r: "float | None"
    seat: float
    src_body: int
    land: "np.ndarray | None"
    receiver_id: "int | None"


def _axis_frame(axis):
    """(cos, sin, tan, angle, quat) of a cavity axis against world up: body z along the axis,
    x down-slope, y across, so the cap discs rotate about y alone."""
    cos_t = float(min(1.0, max(-1.0, axis[2])))
    sin_t = float(np.sqrt(max(1.0 - cos_t * cos_t, 0.0)))
    tan_t = sin_t / cos_t if cos_t > 1e-6 else 0.0
    theta = float(np.arctan2(sin_t, cos_t))
    if sin_t > 1e-6:
        ey = np.array([-axis[1], axis[0], 0.0]) / sin_t
        ex = np.cross(ey, axis)
    else:
        ex, ey = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    quat = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(quat, np.column_stack((ex, ey, axis)).reshape(9))
    return cos_t, sin_t, tan_t, theta, quat


class PourManager(Mechanism):
    """Which source is pouring, into what, for how long, and what that leaves behind."""

    #: Receivers whose origin is farther than this (m) from the spout are skipped before any region work.
    BROAD_MARGIN_M = 0.75

    #: Mouth radius (m) above which a cavity is a fixture (sink, ice well), not a pour target.
    MAX_CAVITY_R = 0.12


    def __init__(self, backend):
        super().__init__(backend)
        self._sources: tuple = ()
        #: body id -> (qpos address, dof address); see _free_adr.
        self._free_adr_cache: dict = {}
        #: receiver body id -> (liquid, fraction of visual cap, visual cap); accumulates across sources.
        self._level: dict = {}
        #: receiver body id -> set of source body ids that have emptied a full measure into it.
        self._poured_by: dict = {}
        #: source body id -> [seconds left, cavity] for a machine cycle in progress; valves have no entry.
        self._runs: dict = {}
        #: liquid -> stream body ids.
        self._streams: dict = {}
        #: liquid -> fill body ids.
        self._fills: dict = {}
        #: effect body id -> (geom ids, nominal radius, nominal half height, anchor sign), captured before any resize.
        self._nominal: dict = {}
        self._nominal_model = None       # the model `_nominal` was read from
        #: (source body id, receiver body id) -> seconds of valid pour into THAT receiver.
        self._elapsed: dict = {}
        #: receiver body id -> liquids whose per-source measure has been reached.
        self._filled: dict = {}
        #: Model-only half of receiver discovery: bodies that own an `inside_1` cavity.
        self._receiver_candidates: tuple = ()
        self._fill_shares: dict = {}
        #: receiver body id -> measured inner-wall profile, see `_inner_profile`.
        self._profiles: dict = {}
        #: receiver body id -> `_Column`, see `_measure_column`.
        self._columns: dict = {}
        self._pouring: bool = False


    # ------------------------------------------------------------------ discovery

    def rebind(self):
        """Re-resolve the sources and the effect bodies in the CURRENT variant set."""
        self._sources = ()
        self._free_adr_cache = {}
        self._streams = {}
        self._fills = {}
        self._receiver_candidates = ()
        self._fill_shares = {}
        self._profiles = {}
        self._columns = {}
        model = self.model
        if model is None:
            return
        if self._nominal_model is not model:
            # Authored sizes, read once per model: a rebind after a resize must not keep the resized ones.
            self._nominal = {}
            self._nominal_model = model

        configs = {}
        #: effect body base name -> (role, liquid, index within that liquid's fill list)
        wanted = {}
        for body_id, name in (self.backend.id_to_object or {}).items():
            raw = self.backend.get_state_config(body_id, "pouring")
            if raw is None:
                continue
            cfgs = pour_configs(raw)
            configs[int(body_id)] = cfgs
            for cfg in cfgs:
                wanted[cfg.stream_body] = ("stream", cfg.liquid)
                wanted[cfg.fill_body] = ("fill", cfg.liquid)
        if not configs:
            return

        for body_id, name in (self.backend.id_to_object or {}).items():
            base = str(name).rsplit("_", 1)[0]
            entry = wanted.get(base)
            if entry is None:
                continue
            role, liquid = entry
            pool = self._streams if role == "stream" else self._fills
            pool.setdefault(liquid, []).append(int(body_id))
            if int(body_id) not in self._nominal:
                self._nominal[int(body_id)] = self._capture_nominal(int(body_id))
                # Clear `sameframe` so each disc's own `geom_quat` is honoured (the cap discs are tilted per geom).
                for geom in self._nominal[int(body_id)][0]:
                    model.geom_sameframe[geom] = int(mujoco.mjtSameFrame.mjSAMEFRAME_NONE)

        sources = []
        used = {}                                # liquid -> outlets handed a jet so far
        for body_id, cfgs in configs.items():
            name = self.backend.id_to_object[body_id]
            # One source per OUTLET, not per body: each tap gates on its own lever.
            for cfg in cfgs:
                # Each outlet gets its own jet body, in sorted order so the mapping is stable across rebinds.
                ids = sorted(self._streams.get(cfg.liquid, ()))
                k = used.get(cfg.liquid, 0)
                used[cfg.liquid] = k + 1
                sources.append(_Source(
                    body_name=str(name),
                    body_id=int(body_id),
                    outlet_site_id=self._resolve_site(str(name), cfg.outlet_site),
                    open_hinges=self._resolve_open_hinges(int(body_id), cfg),
                    open_bar=open_threshold(self.backend, int(body_id)),
                    config=cfg,
                    stream_id=(ids[min(k, len(ids) - 1)] if ids else -1),
                ))
        self._sources = tuple(sources)

        effect_ids = {b for ids in self._streams.values() for b in ids} | \
                     {b for ids in self._fills.values() for b in ids}
        candidates = []
        for body_id, name in (self.backend.id_to_object or {}).items():
            body_id = int(body_id)
            # Effect bodies are never receivers; sources may be (a shaker is filled, then pours).
            if body_id in effect_ids:
                continue
            if self.backend.region_manager.get_site_info(name, "inside_1") is None:
                continue
            candidates.append((body_id, str(name)))
        self._receiver_candidates = tuple(candidates)
        self.reset()

    def _resolve_site(self, body_name, site_name):
        """mjModel site id for an authored site, by the assembler's naming convention.
        Raises on a missing site rather than returning None."""
        model = self.model
        for candidate in (f"{body_name}_{site_name}", site_name):
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, candidate)
            if site_id >= 0:
                return int(site_id)
        raise PourError(
            f"pouring source {body_name!r} declares outlet site {site_name!r}, which is "
            f"not in the compiled model (looked for {body_name}_{site_name} and "
            f"{site_name}). Author the site on the asset.")

    def _resolve_open_hinges(self, body_id, cfg):
        """LimitedHinges behind a COND_OPEN gate, resolved once per rebind."""
        if not any(kind == COND_OPEN for kind, _ in cfg.conditions):
            return ()
        return tuple(self.backend.utils.get_limited_hinges(
            body_id, joint_suffixes=cfg.open_suffixes or None))

    #: Floats in the effect channel (the free joint's six velocity slots): `radii[0:n]`, then `[5]` = total height.
    _CHANNEL = 6

    def _capture_nominal(self, body_id):
        """(geom ids, nominal radius, nominal segment half-height, anchor sign) of one effect
        body, read before any resize. Anchor +1 stands the stack on the body origin (the
        liquid column), -1 hangs it below (the stream)."""
        model = self.model
        geoms = [g for g in range(int(model.ngeom))
                 if int(model.geom_bodyid[g]) == body_id]
        name = self.backend.id_to_object.get(body_id)
        if not geoms:
            raise PourError(f"pour effect body {name!r} has no geom to resize")
        if len(geoms) > self._CHANNEL - 1:
            raise PourError(
                f"pour effect body {name!r} has {len(geoms)} segments; the velocity "
                f"channel carries at most {self._CHANNEL - 1} radii plus a height")
        # A mesh-backed effect is drawn by `liquid_mesh.LiquidMeshSync`; here it only gets the channel (no geoms).
        if int(model.geom_type[geoms[0]]) == int(mujoco.mjtGeom.mjGEOM_MESH):
            # Radius from the authored vertices, not `geom_size`, which holds a bounding extent for a mesh.
            mid_ = int(model.geom_dataid[geoms[0]])
            vadr = int(model.mesh_vertadr[mid_])
            vnum = int(model.mesh_vertnum[mid_])
            v = np.asarray(model.mesh_vert[vadr:vadr + vnum], dtype=float).reshape(-1, 3)
            # Compiled frame: undo the compiler's re-framing to read the authored box.
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, model.mesh_quat[mid_])
            av = (rot.reshape(3, 3) @ v.T).T + np.asarray(model.mesh_pos[mid_], dtype=float)
            r = float(max(np.hypot(av[:, 0], av[:, 1]).max(), 1e-4))
            # Half-height: the authored mesh spans 0..height along its anchor, so |z|max is the full height.
            half = float(max(np.abs(av[:, 2]).max(), 1e-4)) / 2.0
            anchor = 1.0 if float(model.geom_pos[geoms[0]][2]) >= 0.0 else -1.0
            return ((), r, half, anchor)     # empty geoms == "channel only"
        r = float(model.geom_size[geoms[0]][0])
        half = float(model.geom_size[geoms[0]][1])
        z0 = float(model.geom_pos[geoms[0]][2])
        if half <= 0.0 or abs(abs(z0) - half) > 1e-6:
            raise PourError(
                f"pour effect body {name!r} has pos.z={z0}, half={half} on segment 0. "
                "Set the first MJCF geom's half-height to a positive value and its z "
                "position to +half for a fill or -half for a stream.")
        return (tuple(geoms), r, half, 1.0 if z0 > 0 else -1.0)

    def _segments(self, body_id) -> int:
        """How many radii this effect is described by: the disc count for a stack, the
        channel width for a mesh-backed effect."""
        geoms = self._nominal[body_id][0]
        return len(geoms) if geoms else (self._CHANNEL - 1)

    def _shape(self, body_id, radii, length):
        """Resize one effect's discs in `model.geom_size`/`geom_pos` and ship the same radii
        and length to Isaac through the body's free-joint velocity slots. Safe: effect bodies
        have no collision or mass, and `advance` rewrites their qpos every substep."""
        geoms, _nom_r, _nom_half, anchor = self._nominal[body_id]
        n = len(geoms)
        if n:
            half = max(float(length), 1e-4) / (2.0 * n)
        for i, g in enumerate(geoms):
            self.model.geom_size[g][0] = max(float(radii[i]), 1e-4)
            self.model.geom_size[g][1] = half
            self.model.geom_pos[g][2] = anchor * (2 * i + 1) * half
        _, dadr = self._free_adr(body_id)
        channel = np.zeros(self._CHANNEL, dtype=float)
        # A mesh-backed effect has no geoms, so the channel is filled from the radii supplied.
        rs = [max(float(r), 1e-4) for r in radii][:self._CHANNEL - 1]
        channel[:len(rs)] = rs
        channel[self._CHANNEL - 1] = max(float(length), 1e-4)
        self.data.qvel[dadr:dadr + self._CHANNEL] = channel

    def _segment_radii(self, profile, top_frac, n, margin):
        """Inner radius at each disc's own mid-height, so the stack follows the wall.
        `top_frac` is the liquid surface as a fraction of cavity height; disc i spans
        [i/n, (i+1)/n] of it."""
        return [max(self._radius_at(profile, top_frac * (i + 0.5) / n) - margin, 1e-4)
                for i in range(n)]

    def reset(self):
        self._elapsed = {}
        self._filled = {}
        self._level = {}
        self._poured_by = {}
        self._runs = {}
        self._pouring = False
        for ids in list(self._streams.values()) + list(self._fills.values()):
            for body_id in ids:
                self._park(body_id)

    # ---- placement ---------------------------------------------------------------

    def _free_adr(self, body_id):
        """(qpos address, dof address) of a free effect body, memoised per body between
        rebinds. Raises if the body has no free joint."""
        hit = self._free_adr_cache.get(body_id)
        if hit is not None:
            return hit
        model = self.model
        joint = int(model.body_jntadr[body_id])
        if joint < 0 or int(model.jnt_type[joint]) != mujoco.mjtJoint.mjJNT_FREE:
            raise PourError(
                f"pour effect body {self.backend.id_to_object.get(body_id)!r} has no free "
                f"joint; the manager moves it by writing qpos")
        out = (int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint]))
        self._free_adr_cache[body_id] = out
        return out

    def _place(self, body_id, pos, quat=(1.0, 0.0, 0.0, 0.0)):
        if body_id is None:
            return
        qadr, dadr = self._free_adr(body_id)
        data = self.data
        data.qpos[qadr:qadr + 3] = pos
        data.qpos[qadr + 3:qadr + 7] = quat
        data.qvel[dadr:dadr + 6] = 0.0

    def _park(self, body_id):
        self._place(body_id, HIDDEN_POS)

    # ---- geometry ----------------------------------------------------------------

    def _region(self, body_id, site):
        """World AABB of one authored site on this body, or None. Root-body-framed, so
        used only for cavities and trays; the spout goes through `data.site_xpos`."""
        name = self.backend.id_to_object.get(body_id)
        info = self.backend.region_manager.get_site_info(name, site) if name else None
        if info is None:
            return None
        return self.backend.region_manager.transform_site_to_world(
            info["pos"], info["size"], self.data.xpos[body_id], self.data.xquat[body_id])

    def _site_frame(self, body_id, site):
        """(centre, up, mat, half_xy, half_z) of one cavity site in world, or None. Follows
        the vessel's tilt, unlike the `_region` AABB; `up` is the end of the site axis
        that points up in the world."""
        name = self.backend.id_to_object.get(body_id)
        if name is None:
            return None
        try:
            site_id = self._resolve_site(str(name), site)
        except PourError:
            return None
        pos = np.asarray(self.data.site_xpos[site_id], dtype=float)
        mat = np.asarray(self.data.site_xmat[site_id], dtype=float).reshape(3, 3)
        size = np.asarray(self.model.site_size[site_id], dtype=float)
        # `site_size` packing is per type: a cylinder stores (radius, half-height, unused).
        kind = int(self.model.site_type[site_id])
        if kind in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
            half_xy, half_z = float(size[0]), float(size[1])
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            half_xy = half_z = float(size[0])
        else:                                  # box, ellipsoid: real half-extents
            half_xy, half_z = float(max(size[0], size[1])), float(size[2])
        # The authored site z may point at the floor: take the end that points up in the world (valid below 90 deg).
        up = mat[:, 2] if float(mat[2, 2]) >= 0.0 else -mat[:, 2]
        return pos, up, mat, half_xy, half_z

    def _cavity_pose(self, body_id):
        """(floor point, quat, (half_xy, half_z), up axis) of a receiver's whole column,
        seated on the floor member's own site frame so the drawn liquid follows the glass."""
        col = self._column(body_id)
        frame = self._site_frame(body_id, col.floor)
        if frame is None:
            return None
        pos, up, mat, _half_xy, half_z = frame
        # For a multi-box column the mouth end is named by the members' separation, not by
        # world up, so an inverted shaker still seats its drink on the floor.
        mouth_frame = self._site_frame(body_id, col.mouth) if col.mouth != col.floor else None
        if mouth_frame is not None:
            to_mouth = np.asarray(mouth_frame[0], dtype=float) - pos
            if float(np.linalg.norm(to_mouth)) > 1e-9:
                if float(np.dot(to_mouth, mat[:, 2])) < 0.0:
                    # Turn the frame over about x: a proper rotation, so the column is not mirrored.
                    mat = mat @ np.diag([1.0, -1.0, -1.0])
                up = mat[:, 2]
        quat = np.zeros(4, dtype=float)
        mujoco.mju_mat2Quat(quat, mat.reshape(9))
        return pos - up * half_z, quat, (col.mouth_r, 0.5 * col.height), up

    def _inside_sites(self, body_id):
        """Every `inside_N` site this body authors, as plain names (`inside_2`) without the
        instance prefix; `get_site_info`/`_resolve_site` add it themselves."""
        name = str(self.backend.id_to_object.get(body_id))
        rm = self.backend.region_manager
        out = []
        for n in (rm.get_all_site_names(name) or []):
            if not n or not site_stem(n).endswith("inside"):
                continue
            out.append(n[len(name) + 1:] if n.startswith(name + "_") else n)
        return out

    def _own_ray(self, body_id, origin, direction, reach=1.0):
        """Distance along `direction` to this body's own nearest geom (visual included), or
        -1. Other bodies in the way are stepped past, up to `RAY_PASSES` times."""
        model, data = self.model, self.data
        groups = np.ones(6, dtype=np.uint8)
        gid = np.zeros(1, dtype=np.int32)
        start = np.asarray(origin, dtype=float).copy()
        direction = np.asarray(direction, dtype=float)
        travelled = 0.0
        for _ in range(self.RAY_PASSES):
            dist = mujoco.mj_ray(model, data, start, direction, groups, 1, -1, gid)
            g = int(gid[0])
            if dist < 0.0 or g < 0 or travelled + dist > reach:
                return -1.0
            if int(model.geom_bodyid[g]) == body_id:
                return float(travelled + dist)
            travelled += dist + 1e-4
            start = start + direction * (dist + 1e-4)
        return -1.0

    def _open_depth(self, body_id, centre, up, half_xy):
        """How far down the cavity axis from `centre` the vessel stays open: the shallowest
        own-geom hit over the axis ray and four rays at half the radius, or -1."""
        ex = np.array([1.0, 0.0, 0.0]) if abs(float(up[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
        ex = ex - up * float(ex @ up)
        ex /= max(float(np.linalg.norm(ex)), 1e-9)
        ey = np.cross(up, ex)
        depths = []
        for dx, dy in ((0.0, 0.0), (0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.0, -0.5)):
            origin = centre + (ex * dx + ey * dy) * half_xy
            got = self._own_ray(body_id, origin, -up)
            if got >= 0.0:
                depths.append(got)
        return min(depths) if depths else -1.0

    #: A region joins the column above it when the axis ray reaches its floor within this much (m).
    COLUMN_FLOOR_TOL = 0.005
    #: Coaxial: region centres within this fraction of the narrower radius, across the axis.
    COLUMN_AXIS_TOL = 0.5

    def _column(self, body_id):
        got = self._columns.get(body_id)
        if got is None:
            got = self._columns[body_id] = self._measure_column(body_id)
        return got

    def _outlet_site_of(self, body_id):
        """World position of this body's authored pour outlet, or None if it is not a
        source. Used to orient a cavity column without consulting world gravity."""
        for source in self._sources:
            if source.body_id == body_id and source.outlet_site_id >= 0:
                return np.asarray(self.data.site_xpos[source.outlet_site_id], dtype=float)
        return None

    def _measure_column(self, body_id):
        """Which of this body's `inside_N` regions form one open column with `inside_1`.
        A fact about the shape: the ray runs along the cavity's own axis, so the tilt at
        measurement time does not enter, and `_column` caches the result."""
        base = "inside_1"
        frames = {}
        for site in self._inside_sites(body_id):
            frame = self._site_frame(body_id, site)
            if frame is not None:
                frames[site] = frame
        f1 = frames.get(base)
        if f1 is None:
            f1 = self._site_frame(body_id, base)

        def single():
            if f1 is None:
                return _Column((base,), base, base, 0.0, 0.0, 0.0)
            _c, _u, _m, hxy, hz = f1
            return _Column((base,), base, base, hxy, float(np.pi * hxy * hxy * 2.0 * hz),
                           2.0 * hz)

        if f1 is None or len(frames) < 2:
            return single()
        c1, up, _m1, hxy1, _hz1 = f1
        # A source's mouth is the end nearer its outlet site, at any attitude; receivers keep the world-up rule.
        outlet = self._outlet_site_of(body_id)
        if outlet is not None and abs(float(np.dot(outlet - c1, up))) > 1e-9:
            up = up if float(np.dot(outlet - c1, up)) > 0.0 else -up
        coaxial = []
        for site, (c, _u, _m, hxy, hz) in frames.items():
            d = c - c1
            lateral = d - up * float(d @ up)
            if float(np.linalg.norm(lateral)) <= self.COLUMN_AXIS_TOL * min(hxy, hxy1):
                coaxial.append((float(c @ up) + hz, site))
        if len(coaxial) < 2:
            return single()
        coaxial.sort(reverse=True)
        for _top, mouth in coaxial:
            cm, _u, _m, hxym, hzm = frames[mouth]
            depth = self._open_depth(body_id, cm, up, hxym)
            if depth < 0.0:
                continue            # no evidence: fall back to the authored box
            reachable = []
            for _t, site in coaxial:
                c, _u2, _m2, hxy, hz = frames[site]
                floor_depth = float((cm - (c - up * hz)) @ up)
                if floor_depth <= depth + self.COLUMN_FLOOR_TOL:
                    reachable.append((floor_depth, site))
            if base not in {site for _d, site in reachable}:
                continue
            floor_depth, floor = max(reachable)
            members = tuple(site for _d, site in sorted(reachable))
            volume = 0.0
            for site in members:
                _c, _u3, _m3, hxy, hz = frames[site]
                volume += float(np.pi * hxy * hxy * 2.0 * hz)
            return _Column(members, mouth, floor, hxym, volume, hzm + floor_depth)
        return single()

    def _cavity_region(self, body_id):
        """World AABB of a receiver's whole column, in the dict shape `_region` returns plus
        `mouth_r` and `volume`. `center`'s xy is the mouth's: the axis a spout is tested
        against."""
        col = self._column(body_id)
        regions = {}
        for site in col.sites:
            box = self._region(body_id, site)
            if box is None:
                return None
            regions[site] = box
        mouth = regions[col.mouth]
        if len(regions) == 1:
            out = dict(mouth)
        else:
            lo = np.min([np.asarray(b["min"], dtype=float) for b in regions.values()], axis=0)
            hi = np.max([np.asarray(b["max"], dtype=float) for b in regions.values()], axis=0)
            out = {"min": lo, "max": hi, "size": 0.5 * (hi - lo),
                   "center": np.array([float(mouth["center"][0]), float(mouth["center"][1]),
                                       0.5 * float(lo[2] + hi[2])])}
        out["mouth_r"] = col.mouth_r
        out["volume"] = col.volume
        return out

    #: Cavity-height fractions the inner wall is sampled at; must reach the rim (`_radius_at` clamps past the last).
    _PROFILE_HEIGHTS = (0.02, 0.17, 0.32, 0.47, 0.62, 0.77, 0.92)
    #: Directions each sample takes the median over.
    _PROFILE_RAYS = 12

    def _inner_profile(self, body_id, cavity):
        """[(height fraction, inner-wall radius)] for one receiver, ray-cast against its own
        geometry and cached per body; the `inside_1` site is a single cylinder and cannot
        record a taper."""
        cached = self._profiles.get(body_id)
        if cached is not None:
            return cached
        model, data = self.model, self.data
        lo, hi = np.asarray(cavity["min"]), np.asarray(cavity["max"])
        centre = np.asarray(cavity["center"], dtype=float)
        fallback = 0.5 * float(hi[0] - lo[0])
        group = np.ones(6, dtype=np.uint8)
        gid = np.zeros(1, dtype=np.int32)
        rows = []
        for frac in self._PROFILE_HEIGHTS:
            z = float(lo[2]) + frac * (float(hi[2]) - float(lo[2]))
            origin = np.array([centre[0], centre[1], z])
            hits = []
            for k in range(self._PROFILE_RAYS):
                a = 2.0 * np.pi * k / self._PROFILE_RAYS
                dist = mujoco.mj_ray(model, data, origin,
                                     np.array([np.cos(a), np.sin(a), 0.0]),
                                     group, 1, -1, gid)
                if gid[0] >= 0 and int(model.geom_bodyid[gid[0]]) == body_id and dist > 0:
                    hits.append(float(dist))
            # Median, not min: a stem or a decorative facet inside the sweep would
            # otherwise set the whole radius.
            rows.append((frac, float(np.median(hits)) if hits else fallback))
        self._profiles[body_id] = tuple(rows)
        return self._profiles[body_id]

    def _radius_at(self, profile, frac):
        """Inner radius at a height fraction, linearly interpolated and clamped."""
        if frac <= profile[0][0]:
            return profile[0][1]
        for (f0, r0), (f1, r1) in zip(profile, profile[1:]):
            if frac <= f1:
                t = (frac - f0) / max(f1 - f0, 1e-9)
                return r0 + t * (r1 - r0)
        return profile[-1][1]

    def _lowest_ontop(self, body_id):
        """World AABB of the mount's LOWEST `ontop_N` surface -- the drip tray on an
        espresso machine, whatever the asset happens to number it."""
        name = self.backend.id_to_object.get(body_id)
        rm = self.backend.region_manager
        best = None
        for site in (rm.get_all_site_names(name) or []):
            stem = site_stem(str(site))
            if not stem.endswith("ontop"):
                continue
            box = self._region(body_id, site)
            if box is not None and (best is None or box["max"][2] < best["max"][2]):
                best = box
        return best

    def _standing_on(self, body_id, surface):
        """Is this body resting on that surface (bottom face within 15 mm, centre over it)
        rather than held above it? The same test `OntopPredicate` makes, inlined for the
        1 kHz loop."""
        if surface is None:
            return False
        name = self.backend.id_to_object.get(body_id)
        info = self.backend.region_manager.get_site_info(name, "bounding_box")
        if info is None:
            return False
        box = self.backend.region_manager.transform_site_to_world(
            info["pos"], info["size"], self.data.xpos[body_id], self.data.xquat[body_id])
        centre = np.asarray(box["center"], dtype=float)
        top = float(surface["max"][2])
        return bool(abs(float(box["min"][2]) - top) <= 0.015
                    and np.all(centre[:2] >= np.array(surface["min"])[:2])
                    and np.all(centre[:2] <= np.array(surface["max"])[:2]))

    #: Local half-extent of a site, per MuJoCo's per-type packing of `site_size`.
    _HALF = {
        int(mujoco.mjtGeom.mjGEOM_BOX):
            lambda s: (s[0], s[1], s[2]),
        int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            lambda s: (s[0], s[1], s[2]),
        int(mujoco.mjtGeom.mjGEOM_SPHERE):
            lambda s: (s[0], s[0], s[0]),
        int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            lambda s: (s[0], s[0], s[1]),
        int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            lambda s: (s[0], s[0], s[1] + s[0]),
    }

    def _fill_share(self, receiver_id) -> float:
        """Measure required from each source for THIS vessel's `filled` predicate."""
        got = self._fill_shares.get(int(receiver_id))
        if got is None:
            cfg = self.backend.get_state_config(receiver_id, "fillable")
            got = float(cfg["fill_level"]) if isinstance(cfg, dict) and "fill_level" in cfg else RECEIVER_FILL_LEVEL
            self._fill_shares[int(receiver_id)] = got
        return got

    def _rim_low_point(self, source):
        """Lowest point of this vessel's mouth rim, in world; None if it has no column. The
        rim is a circle of `mouth_r` about the mouth axis, so the point is its centre plus
        `mouth_r` downhill; upright, the authored outlet's direction is used instead."""
        cav = self._cavity_region(source.body_id)
        if cav is None or not cav.get("mouth_r"):
            return None
        col = self._column(source.body_id)
        sid = self._resolve_site(source.body_name, col.mouth)
        if sid is None or sid < 0:
            return None
        c = np.asarray(self.data.site_xpos[sid], dtype=float)
        axis = np.asarray(self.data.site_xmat[sid], dtype=float).reshape(3, 3)[:, 2]
        # The opening is the face of the mouth box nearer the outlet site, not the end that points up in the world.
        spout = np.asarray(self.data.site_xpos[source.outlet_site_id], dtype=float)
        if float(np.dot(spout - c, axis)) < 0.0:
            axis = -axis
        g = np.array([0.0, 0.0, -1.0])
        d = g - float(np.dot(g, axis)) * axis
        n = float(np.linalg.norm(d))
        if n < 1e-6:
            a = np.asarray(self.data.site_xpos[source.outlet_site_id], dtype=float) - c
            a = a - float(np.dot(a, axis)) * axis
            n = float(np.linalg.norm(a))
            d = a / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])
        else:
            d = d / n
        # Rim circle centre: the site centre pushed along the axis by the axial half-extent (size[2] for a box).
        half = np.asarray(self.model.site_size[sid], dtype=float)
        axial = float(half[2]) if half.size >= 3 else float(half[0])
        rim_centre = c + axis * axial
        return rim_centre + float(cav["mouth_r"]) * d

    def _outlet_point(self, source):
        """Where liquid leaves this source: the top of the outlet site's extent in world (a
        point site gives its origin, a region box its top face). Read from the site's own
        pose, so a site on a hinged child body is in its own frame."""
        if source.config.outlet_lowest:
            low = self._rim_low_point(source)
            if low is not None:
                return low
            # No column resolved: fall through to the authored site rather than refusing to pour.
        sid = source.outlet_site_id
        p = np.asarray(self.data.site_xpos[sid], dtype=float)
        size = np.asarray(self.model.site_size[sid], dtype=float)
        half_fn = self._HALF.get(int(self.model.site_type[sid]))
        if half_fn is None:
            return p
        mat = np.asarray(self.data.site_xmat[sid], dtype=float).reshape(3, 3)
        half_world = np.abs(mat) @ np.asarray(half_fn(size), dtype=float)
        return np.array([p[0], p[1], p[2] + float(half_world[2])])

    # ---- the gate ------------------------------------------------------------------

    def _emitting(self, source):
        """Are all of this source's conditions satisfied right now? An empty list is "always"."""
        for kind, value in source.config.conditions:
            if kind == COND_COVERED:
                if self.backend.attach.holds(source.body_id) != bool(value):
                    return False
            elif kind == COND_ATTACHED:
                held = self.backend.attach.mount_of(source.body_id) is not None
                if held != bool(value):
                    return False
            elif kind == COND_OPEN:
                if not source.open_hinges:
                    raise PourError(
                        f"pouring source {source.body_name!r} gates on `open` but has no "
                        f"limited hinge (suffixes {source.config.open_suffixes!r}). A "
                        f"lever whose range straddles zero -- beer_tower's five are "
                        f"[-0.1745, 0.1745] -- is rejected by get_limited_hinges and has "
                        f"to be re-zeroed in the asset first, the way bucket.xml was.")
                opened = any(
                    self.backend.utils.hinge_open_fraction(h) > source.open_bar
                    for h in source.open_hinges)
                if opened != bool(value):
                    return False
            elif kind == COND_POINTING_DOWN:
                # A site's +z points OUT of the spout; `site_xmat` is row-major, so [8] is that axis's world z.
                axis_z = float(self.data.site_xmat[source.outlet_site_id][8])
                if (axis_z < 0.0) != bool(value):
                    return False
        return True

    # ---- the pour ------------------------------------------------------------------

    @staticmethod
    def _cavity_volume(cavity):
        """Cylinder volume (m^3) of a receiver's cavity: the mouth is round, so the bounding
        box would overstate it by 4/pi. A merged column reports the sum of its members."""
        volume = cavity.get("volume") if isinstance(cavity, dict) else None
        if volume:
            return float(volume)        # a merged column: the sum of its members
        lo, hi = np.asarray(cavity["min"]), np.asarray(cavity["max"])
        radius = 0.5 * float(hi[0] - lo[0])
        return float(np.pi * radius * radius * (float(hi[2]) - float(lo[2])))

    def _fill_seconds(self, source, cavity, seat=RECEIVER_FILL_LEVEL):
        """Seconds to fill `seat` of this cavity at the source's flow: the volume wanted over
        the flow delivered."""
        volume = self._cavity_volume(cavity) * float(seat)
        flow = float(source.config.flow_ml_s) * 1e-6
        if volume <= 0.0 or flow <= 0.0:
            return 1e-3
        return volume / flow

    #: Visual layers a ray may pass through before giving up.
    RAY_PASSES = 8

    #: Exit speed the falling stream is drawn at, m/s; owned by `liquid_mesh` so both renderers share one number.
    from bhddl.mujoco.states.liquid_mesh import STREAM_SPEED_MPS as _SS
    STREAM_SPEED_MPS = _SS
    del _SS

    #: How far down (m) a stream with nothing under it looks for a surface.
    STREAM_REACH_M = 2.0

    #: Discs at the top of the stack turned back to world horizontal to carry the surface.
    CAP_DISCS = 2

    #: How far inside the ray-cast inner wall a mesh-backed fill is drawn, m.
    MESH_WALL_MARGIN = 0.0004

    def _fill_column(self, body_id, receiver_id, cavity, frac, seat):
        """Seat and shape the liquid for one receiver; return its surface's world z for the
        falling jet. Lower discs follow the cavity axis and the top `CAP_DISCS` are turned
        level to carry the surface; a mesh fill gets the wall profile and the plane instead."""
        geoms, _nr, _nh, _anchor = self._nominal[body_id]
        total = self._segments(body_id)
        caps = min(self.CAP_DISCS, max(total - 1, 0))
        body = total - caps

        pose = self._cavity_pose(receiver_id)
        profile = self._inner_profile(receiver_id, cavity)
        if pose is None or body <= 0:                 # no authored cavity: old behaviour
            return self._fill_in_bounds(body_id, cavity, profile, frac, seat, total)

        floor_pt, _q, (half_xy, half_z), axis = pose
        cavity_h = 2.0 * half_z
        cos_t, sin_t, tan_t, theta, quat = _axis_frame(axis)

        rim = self._radius_at(profile, 1.0)
        # Axial length of liquid, capped at the low-side rim: past it the glass has spilled.
        length = min(seat * cavity_h * frac, cavity_h - rim * tan_t)
        length = max(float(length), 1e-3)

        if not geoms:
            return self._fill_mesh(body_id, floor_pt, quat, profile, cavity_h, length, cos_t, sin_t, tan_t)
        return self._fill_discs(body_id, geoms, body, caps, floor_pt, quat, profile, cavity_h, length,
                                cos_t, sin_t, tan_t, theta, total)

    def _fill_in_bounds(self, body_id, cavity, profile, frac, seat, total):
        """The fill for a receiver without an authored cavity pose: an upright stack on the region floor."""
        floor_z = float(cavity["min"][2])
        height = float(cavity["max"][2]) - floor_z
        self._place(body_id, (float(cavity["center"][0]),
                              float(cavity["center"][1]), floor_z))
        self._shape(body_id, self._segment_radii(profile, seat * frac, total, 0.0015),
                    max(seat * height * frac, 1e-4))
        return floor_z + max(seat * height * frac, 1e-4)

    def _fill_mesh(self, body_id, floor_pt, quat, profile, cavity_h, length, cos_t, sin_t, tan_t):
        """Mesh-backed fill: the channel carries the wall profile and the surface plane, not a disc stack."""
        #   radii   inner wall at 0, 1/4, 1/2, 3/4, 1 of z_top (margin inset)
        #   height  z_top, axial height of the highest wet point, capped at the cavity depth;
        #           `LiquidTemplate._fill` recovers the plane as L = z_top - tan_t * radii[-1].
        margin = self.MESH_WALL_MARGIN
        z_top = length
        for _ in range(6):
            z_top = min(cavity_h, length + tan_t * max(
                self._radius_at(profile, z_top / cavity_h) - margin, 1e-4))
        steps = self._CHANNEL - 2
        radii = [max(self._radius_at(profile, z_top * k / steps / cavity_h) - margin, 1e-4)
                 for k in range(steps + 1)]
        self._place(body_id, tuple(float(v) for v in floor_pt),
                    tuple(float(v) for v in quat))
        _, dadr = self._free_adr(body_id)
        channel = np.zeros(self._CHANNEL, dtype=float)
        channel[:steps + 1] = radii
        channel[self._CHANNEL - 1] = max(float(z_top), 1e-3)
        self.data.qvel[dadr:dadr + self._CHANNEL] = channel
        # Same plane reconstructed by LiquidTemplate._fill in both renderers.
        return float(floor_pt[2] + cos_t * z_top - sin_t * radii[-1])

    def _fill_discs(self, body_id, geoms, body, caps, floor_pt, quat, profile, cavity_h, length,
                    cos_t, sin_t, tan_t, theta, total):
        """Disc-stack fill: `body` discs along the cavity axis, then `caps` level discs carrying the surface."""
        model, data = self.model, self.data
        # The stack ends where its HIGH corner just reaches the surface; the cap covers
        # the wedge that leaves.
        stack = max(length - (self._radius_at(profile, length / cavity_h) - 0.0015) * tan_t,
                    1e-3)

        radii = [max(self._radius_at(profile, stack * (i + 0.5) / body / cavity_h) - 0.0015,
                     1e-4) for i in range(body)]
        self._place(body_id, tuple(float(v) for v in floor_pt),
                    tuple(float(v) for v in quat))

        half_t = stack / (2.0 * body)
        for i in range(body):
            geom = geoms[i]
            model.geom_size[geom][0] = radii[i]
            model.geom_size[geom][1] = half_t
            model.geom_pos[geom][0] = 0.0
            model.geom_pos[geom][2] = (2 * i + 1) * half_t
            model.geom_quat[geom][0] = 1.0
            model.geom_quat[geom][2] = 0.0

        top_r = radii[-1]
        cap_h = max(top_r * sin_t / caps, 1e-4) if caps else 1e-4
        cap_w, cap_y = float(np.cos(theta / 2.0)), float(-np.sin(theta / 2.0))
        for k in range(caps):
            centre_z = stack * cos_t - top_r * sin_t + (k + 0.5) * 2.0 * cap_h
            axial = centre_z / cos_t if cos_t > 1e-6 else centre_z
            wall = self._radius_at(
                profile, max(axial - cap_h / max(cos_t, 1e-6) - top_r * sin_t, 0.0) / cavity_h)
            rho = float(np.sqrt(max(wall * wall - cap_h * cap_h, 0.0))) - 0.0015
            # A cap whose low edge would dip under the floor is narrowed, not slid: only the radius is on the wire.
            if sin_t > 1e-6:
                rho = min(rho, (axial - cap_h * cos_t) / sin_t)
            rho = max(rho, 1e-4)
            radii.append(rho)
            geom = geoms[body + k]
            model.geom_size[geom][0] = rho
            model.geom_size[geom][1] = cap_h
            model.geom_pos[geom][0] = 0.0
            model.geom_pos[geom][2] = axial
            model.geom_quat[geom][0] = cap_w
            model.geom_quat[geom][2] = cap_y

        _, dadr = self._free_adr(body_id)
        channel = np.zeros(self._CHANNEL, dtype=float)
        channel[:total] = radii[:total]
        channel[self._CHANNEL - 1] = stack
        data.qvel[dadr:dadr + self._CHANNEL] = channel
        return float(floor_pt[2] + cos_t * length)

    def _stream_radius(self, body_id, flow_ml_s):
        """Radius of the falling stream from the flow it carries: `Q = pi * r^2 * v` at
        `STREAM_SPEED_MPS`, so a slow pour looks slow (`from_mapping` rejects a non-positive flow)."""
        flow = float(flow_ml_s) * 1e-6
        return float(np.sqrt(flow / (np.pi * self.STREAM_SPEED_MPS)))

    def _stream_taper(self, body_id, r0, length):
        """Per-disc radii for a falling stream, narrowing by continuity as it accelerates:
        `r(z) = r0 * sqrt(v0 / v(z))`, `v(z) = sqrt(v0^2 + 2 g z)`. A one-disc stream
        returns r0 unchanged."""
        n = self._segments(body_id)
        if n < 2:
            return [r0]
        half = max(float(length), 1e-4) / (2.0 * n)
        v0 = float(self.STREAM_SPEED_MPS)
        # Radius read at each disc's TOP edge, so disc 0 leaves the spout at exactly r0.
        from bhddl.mujoco.states.liquid_mesh import stream_radius_at
        return [float(stream_radius_at(r0, (2 * i) * half, v0)) for i in range(n)]

    def _stream_bottom(self, outlet_p, cavity, frac, seat=MAX_RECEIVER_FILL_LEVEL,
                       source_body=-1, surface_z=None):
        """World z the falling stream reaches: the drawn liquid surface when a vessel is
        under the spout (interpolated within the cavity if none is drawn), otherwise the
        first collidable surface below, found by ray."""
        if cavity is not None:
            if surface_z is not None:
                return float(surface_z)
            floor_z = float(cavity["min"][2])
            height = float(cavity["max"][2]) - floor_z
            return floor_z + height * float(seat) * float(frac or 0.0)
        start = np.asarray(outlet_p, dtype=float)
        # Only a collidable hit is a surface: visual layers (the pour's own effect bodies first) are peeled by group.
        gid, distance = first_collidable_hit(self.model, self.data, start, np.array([0.0, 0.0, -1.0]),
                                             exclude_body=source_body, reach=self.STREAM_REACH_M,
                                             passes=self.RAY_PASSES)
        if gid is None:
            return float(start[2]) - self.STREAM_REACH_M
        return float(start[2] - distance)

    def _landing(self, receiver_id, cavity, outlet_p, frac, seat, r0):
        """World xy the drawn jet lands at: the spout's own, pulled toward the cavity axis
        just far enough that the jet's edge clears the narrowest wall between surface and
        rim. None when no pull is needed."""
        from bhddl.mujoco.states.liquid_mesh import stream_radius_at
        rim_z = float(cavity["max"][2])
        centre = np.asarray(cavity["center"], dtype=float)[:2]
        surface = float(min(1.0, max(0.0, float(seat) * float(frac or 0.0))))
        profile = self._inner_profile(receiver_id, cavity)
        wall = min([self._radius_at(profile, surface), self._radius_at(profile, 1.0),
                    float(cavity["mouth_r"])] + [r for f, r in profile if f > surface])
        r_jet = float(stream_radius_at(r0, max(float(outlet_p[2]) - rim_z, 0.0)))
        clear = max(wall - self.MESH_WALL_MARGIN - r_jet, 1e-3)
        off = np.asarray(outlet_p[:2], dtype=float) - centre
        dist = float(np.linalg.norm(off))
        if dist <= clear:
            return None                       # no lean needed
        return centre + off * (clear / dist)

    def _receiver(self, source, outlet_p):
        """(receiver body id, cavity) the spout is pointing into, or None. The spout point
        is tested against the cavity's round mouth footprint, so a handheld source works
        and at most one cavity can match."""
        cfg = source.config
        tray = (self._lowest_ontop(self.backend.attach.mount_of(source.body_id))
                if cfg.rest == REST_MOUNT_TRAY else None)
        if cfg.rest == REST_MOUNT_TRAY and tray is None:
            return None
        xpos = self.data.xpos
        for body_id, _name in self._receiver_candidates:
            if body_id == source.body_id:
                continue            # a vessel does not pour into itself
            centre = xpos[body_id]
            if float(centre[2]) < HIDDEN_Z_CUTOFF:
                continue            # a parked variant, not in this episode
            if float(np.linalg.norm(np.asarray(centre, dtype=float) - outlet_p)) \
                    > self.BROAD_MARGIN_M:
                continue            # broad phase, before any region work
            cavity = self._cavity_region(body_id)
            if cavity is None:
                continue
            lo = np.asarray(cavity["min"])
            # Round mouth, not the box's corners; tested on the jet's centreline, its width is `_landing`'s problem.
            radius = float(cavity["mouth_r"])
            if radius > self.MAX_CAVITY_R:
                continue            # a fixture, not a vessel -- see MAX_CAVITY_R
            centre = np.asarray(cavity["center"], dtype=float)
            if float(np.hypot(*(outlet_p[:2] - centre[:2]))) > radius:
                continue
            # Against the cavity floor, not the rim: a spout may sit inside the rim; the liquid only has to fall.
            if float(lo[2]) > float(outlet_p[2]):
                continue
            if cfg.rest == REST_MOUNT_TRAY and not self._standing_on(body_id, tray):
                continue
            return body_id, cavity
        return None

    def advance(self):
        """One physics substep: gate each source, run the fill clocks, then pose the
        liquid columns and streams."""
        if not self._sources or self.data is None:
            return
        # `model.opt.timestep`, not a `data.time` delta: no lost first substep after a reset.
        dt = float(self.model.opt.timestep)
        active = {}      # liquid -> _Fill; the receiver being poured into now wins
        streaming = {}   # stream body id -> _Stream
        for source in self._sources:
            self._advance_source(source, dt, active, streaming)
        self._carry_idle_levels(active)
        surfaces = self._pose_fills(active)
        self._pose_streams(streaming, surfaces)
        self._pouring = bool(streaming)

    def _advance_source(self, source, dt, active, streaming):
        """Gate one source, run its fill clock on the cavity under its spout, and record what it streams into."""
        liquid = source.config.liquid
        emitting = self._emitting(source)
        # Every read of `outlet_p` is gated on `emitting`, so idle sources skip the spout geometry.
        outlet_p = self._outlet_point(source) if emitting else None
        found = self._receiver(source, outlet_p) if emitting else None

        # ---- filling: only while a cavity is genuinely under the spout ------------
        frac = None
        rate_r = None
        land = None
        if found is not None:
            receiver_id, cavity = found
            # The clock runs for every source, so a second bottle into a full shaker still accumulates.
            key = (source.body_id, receiver_id)
            t = self._elapsed.get(key, 0.0) + dt
            self._elapsed[key] = t
            secs = self._fill_seconds(source, cavity, self._fill_share(receiver_id))
            if t >= secs:
                # A full measure from this source; latched now, since the glass may move before query time.
                self._poured_by.setdefault(receiver_id, set()).add(
                    int(source.body_id))
                # Every liquid that has gone in, not only the first.
                self._filled.setdefault(receiver_id, set()).add(liquid)
            # The physical level is independent of the task's per-source measure and keeps accumulating.
            previous = self._level.get(receiver_id)
            level = previous[1] * previous[2] if previous is not None else 0.0
            seat = MAX_RECEIVER_FILL_LEVEL
            level = min(seat, level + dt / self._fill_seconds(source, cavity, 1.0))
            frac = level / seat
            rate_r = self._stream_radius(source.stream_id,
                                         source.config.flow_ml_s)
            land = self._landing(receiver_id, cavity, outlet_p, frac, seat, rate_r)
            if previous is not None and previous[0] != liquid:
                old = active.get(previous[0])
                if old is not None and old[0] == receiver_id:
                    del active[previous[0]]
            active[liquid] = _Fill(receiver_id, cavity, frac, seat)
            # Remember the level, not just the finish, so a half-poured glass keeps its liquid.
            self._level[receiver_id] = (liquid, float(frac), float(seat))

        # ---- is the source running? ----------------------------------------------
        # A machine (auto_stop) needs a cup to start, then runs its cycle to the end; a valve runs while held.
        if source.config.auto_stop:
            run = self._runs.get(source.body_id)
            if run is None and emitting and found is not None:
                run = [self._fill_seconds(source, found[1],
                                          self._fill_share(found[0])), found[1]]
                self._runs[source.body_id] = run
            if run is not None:
                run[0] -= dt
                if run[0] <= 0.0 or not emitting:
                    self._runs.pop(source.body_id, None)
                else:
                    streaming[source.stream_id] = _Stream(
                        outlet_p, found[1] if found else None, frac, rate_r,
                        MAX_RECEIVER_FILL_LEVEL, source.body_id, land,
                        found[0] if found else None)
        elif emitting:
            streaming[source.stream_id] = _Stream(
                outlet_p, found[1] if found else None, frac,
                rate_r if found else None,
                MAX_RECEIVER_FILL_LEVEL, source.body_id, land,
                found[0] if found else None)

    def _carry_idle_levels(self, active):
        """Anything not being poured into right now keeps the last level its liquid reached."""
        for receiver_id, (liquid, frac, seat) in self._level.items():
            if liquid in active:
                continue
            cavity = self._cavity_region(receiver_id)
            if cavity is not None:
                active[liquid] = _Fill(receiver_id, cavity, frac, seat)

    def _pose_fills(self, active):
        """Seat every liquid column in its receiver (or park it); returns receiver id -> surface world z."""
        # Re-seated every substep: a free, non-colliding body would otherwise fall, and this follows the glass.
        surfaces = {}
        for liquid, ids in self._fills.items():
            body_id = ids[0]                     # one fill body per liquid
            got = active.get(liquid)
            if got is None:
                self._park(body_id)
                continue
            receiver_id, cavity, frac, seat = got
            surfaces[receiver_id] = self._fill_column(body_id, receiver_id, cavity, frac, seat)
        return surfaces

    def _pose_streams(self, streaming, surfaces):
        """Hang every running stream from its spout down to the liquid surface (or park it)."""
        # Base-anchored downward: the length is a scale and the top never moves.
        for body_id in sorted({b for ids in self._streams.values() for b in ids}):
            got = streaming.get(body_id)
            if got is None:
                self._park(body_id)
                continue
            outlet_p, cavity, frac, rate_r, seat, src_body, land, receiver_id = got
            surface = self._stream_bottom(outlet_p, cavity, frac, seat, src_body,
                                          surfaces.get(receiver_id))
            # The authored radius always: the jet leaves at spout width, and the flow shows through the taper.
            nom_r = float(self._nominal[body_id][1])
            top = (float(outlet_p[0]), float(outlet_p[1]), float(outlet_p[2]))
            if land is None:
                self._place(body_id, top)
                run = max(float(outlet_p[2]) - surface, 1e-3)
            else:
                # Leaned, not moved: the top stays at the spout and the lean rides the body quaternion.
                vec = np.array([float(land[0]), float(land[1]), float(surface)]) - outlet_p
                run = max(float(np.linalg.norm(vec)), 1e-3)
                quat = np.zeros(4, dtype=float)
                mujoco.mju_quatZ2Vec(quat, -vec / run)   # the mesh hangs along -z
                self._place(body_id, top, tuple(float(v) for v in quat))
            self._shape(body_id, self._stream_taper(body_id, nom_r, run), run)

    # ---- read side ---------------------------------------------------------------

    def poured_from(self, receiver_id, source_id) -> bool:
        """Has this source emptied a full measure into this receiver? Keyed by source body,
        so two bottles into one shaker are two separate facts."""
        return int(source_id) in self._poured_by.get(int(receiver_id), ())


class FilledPredicate(NoHold, BinaryAtomicFormula):
    """filled(obj1, obj2): obj2 has emptied a full measure into obj1. obj1 is the CONTAINER,
    obj2 the source the liquid comes out of (a bottle, a tap, a machine); a mixture is one
    clause per source. Reads PourManager; irreversible, so no hold delay here."""

    predicate = 'filled'

    def _evaluate(self, obj1_id, obj2_id, sub_predicate=None):
        if sub_predicate:
            raise ValueError(f"filled takes no sub-predicate, got {sub_predicate}")
        if self.backend.model is None or self.backend.data is None:
            return False
        return self.backend.pour.poured_from(obj1_id, obj2_id)

    def _sample(self, obj1_id, obj2_id, binary_state, sub_predicate=None):
        """Nothing to place: `(not (filled ...))` is the compiled default."""
        if binary_state:
            raise SamplingError(
                "filled cannot be sampled: a cup is filled by the pour running, not by "
                "placement -- put `(filled ...)` in the goal, not the init")


register(State(
    name='filled',
    predicates={'filled': FilledPredicate},
    mechanism=PourManager,
    attr='pour',
    after=('attach',),
    configs=('pouring', 'fillable'),
    doc='a tilted, open source streams liquid; the receiver under it fills',
))
