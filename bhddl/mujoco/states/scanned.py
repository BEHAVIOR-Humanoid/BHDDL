"""Barcode windows: what has been held over one, and what colour its lamp shows.

ScanPredicate asks `contains` about the moment; ScanManager keeps what a moment cannot: which
objects each window has read this episode and how long its lamp stays green. Both go through
`contains`, so the lamp and the goal cannot disagree. A synset declaring `scan` whose asset has no
matching site raises at bind. The lamp is published through the generic `lights` channel."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

import mujoco

from bhddl.naming import ROBOT_ROOT_BODY, is_non_object_body
from bhddl.mujoco.states.base import Mechanism
from bhddl.errors import SamplingError
from bhddl.mujoco.states.inside import InsidePredicate
from bhddl.mujoco.states.registry import State, register


class ScanError(RuntimeError):
    """A synset declares `scan` but its asset carries no scan site (or vice versa)."""


@dataclass(frozen=True)
class ScanConfig:
    """The `scan` state as the taxonomy spells it."""

    #: Site stem on the owning body. One window per counter, so no _N suffix by default.
    site: str = "scan"
    #: How long the lamp stays green after a scan registers.
    flash_s: float = 1.0
    #: Lamp colours, linear RGB. Red is the resting state -- the machine is waiting.
    idle_rgb: tuple = (1.0, 0.05, 0.05)
    live_rgb: tuple = (0.05, 1.0, 0.15)
    #: Lamp centre above the glass, so the sphere is not buried in the counter mesh.
    lamp_lift_m: float = 0.03
    #: Lamp size and (area-normalised) power: an indicator on the glass, not a second key light.
    lamp_radius_m: float = 0.025
    lamp_intensity: float = 10000.0

    @classmethod
    def from_mapping(cls, m):
        if not isinstance(m, Mapping):
            raise ScanError("scan state configuration must be an object")
        unknown = set(m) - {"site", "flash_s", "idle_rgb", "live_rgb", "lamp_lift_m",
                            "lamp_radius_m", "lamp_intensity"}
        if unknown:
            raise ScanError(f"scan state configuration has unknown keys {sorted(unknown)}")
        out = cls(
            site=str(m.get("site", cls.site)),
            flash_s=float(m.get("flash_s", cls.flash_s)),
            idle_rgb=tuple(float(v) for v in m.get("idle_rgb", cls.idle_rgb)),
            live_rgb=tuple(float(v) for v in m.get("live_rgb", cls.live_rgb)),
            lamp_lift_m=float(m.get("lamp_lift_m", cls.lamp_lift_m)),
            lamp_radius_m=float(m.get("lamp_radius_m", cls.lamp_radius_m)),
            lamp_intensity=float(m.get("lamp_intensity", cls.lamp_intensity)),
        )
        if not out.site:
            raise ScanError("scan 'site' must be a non-empty site name")
        if out.flash_s <= 0.0 or out.lamp_radius_m <= 0.0 or out.lamp_intensity < 0.0:
            raise ScanError("scan flash_s and lamp_radius_m must be positive, lamp_intensity non-negative")
        if len(out.idle_rgb) != 3 or len(out.live_rgb) != 3:
            raise ScanError("scan idle_rgb and live_rgb must be three numbers each")
        return out


@dataclass
class _Window:
    instance: str
    body_name: str
    body_id: int
    site_name: str
    config: ScanConfig
    #: True when the owning body has no degrees of freedom, so its world box is computed once.
    static: bool = False
    #: Cached world (min, max) for a static window; None until the first advance has placed it.
    world_box: tuple = None
    #: Centre and radius of that box, for the broad phase.
    centre: object = None
    radius: float = 0.0


class ScanManager(Mechanism):
    """Every declared barcode window in the scene, what it has read, and its lamp."""

    #: Containment slack, m. Deliberately looser than InsidePredicate's (which insets by 5 mm):
    #: a scan window is a reading volume, not a cavity the item has to fit in.
    AABB_TOL = 0.04
    CENTER_TOL = 0.04

    #: Slack past a window's bounding sphere within which an object origin gets the full test.
    BROAD_MARGIN_M = 0.5

    #: Seconds between checks; the hook is per substep and a scan needs far less than that.
    PERIOD_S = 0.02

    #: Fallback when `backend.active_instances` is empty: the nearest window within this reach (m).
    ROBOT_REACH_M = 3.0

    def __init__(self, backend):
        super().__init__(backend)
        self._windows: tuple[_Window, ...] = ()
        #: (instance, body_id) pairs already read this episode; a scan is an event, not a level.
        self._seen: set = set()
        #: instance -> data.time at which the lamp goes back to red.
        self._green_until: dict = {}
        self._cand_ids = []
        self._bbox_local = {}
        self._next_check = -1.0
        self._robot_root = -1


    # ---- discovery -----------------------------------------------------------
    def rebind(self) -> None:
        """Rediscover the windows in the CURRENT model. Called on every variant rebind."""
        self._windows = ()
        self._seen = set()
        self._green_until = {}
        self._cand_ids = []
        self._bbox_local = {}
        self._robot_root = -1
        if self.model is None:
            return
        self._robot_root = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, ROBOT_ROOT_BODY)

        windows = []
        for instance in sorted(self.backend.bhddl_to_object):
            synset = self.backend.bhddl_to_synset.get(instance)
            if synset is None:
                continue
            config = self.backend.object_taxonomy.get_state_config(synset, "scan")
            if config is None:
                continue
            cfg = ScanConfig.from_mapping(config)
            body_name, body_id = self.backend.bhddl_to_object[instance]
            if self.backend.region_manager.get_site_info(body_name, cfg.site) is None:
                raise ScanError(
                    f"scan state for {instance!r} ({body_name}) found no {cfg.site!r} "
                    f"site on that body — this asset carries no barcode window. Sites "
                    f"present: "
                    f"{sorted(self.backend.region_manager.get_all_site_names(body_name) or [])}")
            windows.append(_Window(
                instance=instance, body_name=body_name, body_id=body_id,
                site_name=cfg.site, config=cfg,
                static=int(self.model.body_dofnum[body_id]) == 0))
        self._windows = tuple(windows)
        # Candidate list, resolved once: it only changes when the variant binding does.
        self._cand_ids = [i for i, n in sorted(self.backend.id_to_object.items())
                          if not is_non_object_body(n)]
        # Each candidate's bounding_box site in its own frame, for the narrow phase.
        self._bbox_local = {}
        for i in self._cand_ids:
            info = self.backend.region_manager.get_site_info(
                self.backend.id_to_object[i], "bounding_box")
            if info is not None:
                self._bbox_local[i] = (
                    tuple(float(v) for v in np.asarray(info["pos"], dtype=float)),
                    tuple(float(v) for v in np.asarray(info["size"], dtype=float)))

    def reset(self) -> None:
        """New episode: nothing has been scanned and every lamp is back to red."""
        self._seen = set()
        self._green_until = {}
        self._next_check = -1.0

    # ---- the one containment test --------------------------------------------
    def contains(self, obj_id: int, scanner_id: int, site_name: str = "scan") -> bool:
        """Is obj_id's bounding box in scanner_id's scan volume? The same AABB-or-centre test
        `inside` uses (region_manager.site_contains_body), against the `scan` site."""
        if self.model is None or self.data is None:
            return False
        obj_name = self.backend.id_to_object.get(obj_id)
        scanner_name = self.backend.id_to_object.get(scanner_id)
        if obj_name is None or scanner_name is None:
            return False
        return self.backend.region_manager.site_contains_body(
            scanner_name, site_name,
            self.data.xpos[scanner_id], self.data.xquat[scanner_id],
            obj_name, self.data.xpos[obj_id], self.data.xquat[obj_id],
            aabb_tol=self.AABB_TOL, center_tol=self.CENTER_TOL,
        )

    def _window_box(self, w: _Window):
        """(min, max) of this window in WORLD, cached for a bolted-down owner."""
        if w.static and w.world_box is not None:
            return w.world_box
        info = self.backend.region_manager.get_site_info(w.body_name, w.site_name)
        if info is None:
            return None
        world = self.backend.region_manager.transform_site_to_world(
            info['pos'], info['size'], self.data.xpos[w.body_id], self.data.xquat[w.body_id])
        box = (np.asarray(world['min'], dtype=float), np.asarray(world['max'], dtype=float))
        w.centre = tuple(0.5 * (box[0] + box[1]))
        w.radius = float(np.linalg.norm(box[1] - box[0])) * 0.5
        if w.static:
            w.world_box = (tuple(float(v) for v in box[0]),
                           tuple(float(v) for v in box[1]))
            return w.world_box
        return box

    def _reads(self, obj_id: int, w: _Window, box) -> bool:
        """The narrow phase: the same test as `contains`, laid out for the per-substep path.
        Uses the window's cached world box and builds the object's world AABB from `data.xmat`
        with scalar comparisons."""
        loc = self._bbox_local.get(obj_id)
        if loc is None:
            return False
        lpos, lsize = loc
        R = self.data.xmat[obj_id]
        p = self.data.xpos[obj_id]
        cx = p[0] + R[0] * lpos[0] + R[1] * lpos[1] + R[2] * lpos[2]
        cy = p[1] + R[3] * lpos[0] + R[4] * lpos[1] + R[5] * lpos[2]
        cz = p[2] + R[6] * lpos[0] + R[7] * lpos[1] + R[8] * lpos[2]
        hx = abs(R[0]) * lsize[0] + abs(R[1]) * lsize[1] + abs(R[2]) * lsize[2]
        hy = abs(R[3]) * lsize[0] + abs(R[4]) * lsize[1] + abs(R[5]) * lsize[2]
        hz = abs(R[6]) * lsize[0] + abs(R[7]) * lsize[1] + abs(R[8]) * lsize[2]
        lo, hi = box
        ta, tc = self.AABB_TOL, self.CENTER_TOL
        if (cx - hx >= lo[0] - ta and cx + hx <= hi[0] + ta
                and cy - hy >= lo[1] - ta and cy + hy <= hi[1] + ta
                and cz - hz >= lo[2] - ta and cz + hz <= hi[2] + ta):
            return True
        return (lo[0] - tc <= cx <= hi[0] + tc
                and lo[1] - tc <= cy <= hi[1] + tc
                and lo[2] - tc <= cz <= hi[2] + tc)

    def _active_windows(self, xpos):
        """The window(s) this episode is using: those named by `backend.active_instances`
        (what :init drew), else the nearest window to the robot within ROBOT_REACH_M."""
        if len(self._windows) <= 1:
            return self._windows
        chosen = self.backend.active_instances
        if chosen:
            named = tuple(w for w in self._windows if w.instance in chosen)
            if named:
                return named
        if self._robot_root < 0:
            return self._windows
        robot = xpos[self._robot_root]
        best, best_d2 = None, self.ROBOT_REACH_M * self.ROBOT_REACH_M
        for w in self._windows:
            if self._window_box(w) is None:
                continue
            dx = w.centre[0] - robot[0]; dy = w.centre[1] - robot[1]
            d2 = dx * dx + dy * dy
            if d2 <= best_d2:
                best, best_d2 = w, d2
        return (best,) if best is not None else ()

    # ---- per-tick -------------------------------------------------------------
    def advance(self) -> None:
        """Register any new object over a window and start that window's green flash."""
        if not self._windows or self.model is None or self.data is None:
            return
        if not self._cand_ids:
            return
        now = float(self.data.time)
        # Rate limit on sim time, so it is the same at any wall-clock speed and survives a reset.
        if now < self._next_check:
            return
        self._next_check = now + self.PERIOD_S
        xpos = self.data.xpos
        active = self._active_windows(xpos)
        if not active:
            return
        # Scalar Python: the candidate set is single digits. Parked bodies are out of reach for free.
        for w in active:
            box = self._window_box(w)
            if box is None:
                continue
            cx, cy, cz = w.centre
            reach = w.radius + self.BROAD_MARGIN_M
            reach2 = reach * reach
            for obj_id in self._cand_ids:
                if obj_id == w.body_id:
                    continue
                key = (w.instance, obj_id)
                if key in self._seen:
                    continue
                p = xpos[obj_id]
                dx = p[0] - cx; dy = p[1] - cy; dz = p[2] - cz
                if dx * dx + dy * dy + dz * dz > reach2:
                    continue
                if self._reads(obj_id, w, box):
                    self._seen.add(key)
                    self._green_until[w.instance] = now + w.config.flash_s

    # ---- queries --------------------------------------------------------------
    def is_scanned(self, obj_id: int, scanner_id: int) -> bool:
        """Has this object been read by this window at any point this episode?"""
        instance = next((w.instance for w in self._windows if w.body_id == scanner_id), None)
        return instance is not None and (instance, obj_id) in self._seen

    def lights(self) -> dict:
        """The barcode lamps as plain lights, {name: {type, pos, color, ...}}, repeated every frame.
        `pos` is world: the site's centre dropped to the glass by its half-height, then raised by
        `lamp_lift_m`. The emitter is not drawn, so the lamp lights the glass instead of a ball."""
        if self.model is None or self.data is None:
            return {}
        now = float(self.data.time)
        out = {}
        for w in self._windows:
            info = self.backend.region_manager.get_site_info(w.body_name, w.site_name)
            if info is None:
                continue
            local = np.asarray(info["pos"], dtype=float).copy()
            local[2] -= float(np.asarray(info["size"], dtype=float)[2])
            rot = self.data.xmat[w.body_id].reshape(3, 3)
            pos = np.asarray(self.data.xpos[w.body_id], dtype=float) + rot @ local
            cfg = w.config
            pos[2] += cfg.lamp_lift_m
            green = now < self._green_until.get(w.instance, -1.0)
            out[f"scan:{w.body_name}"] = {
                "type": "sphere",
                "pos": [float(v) for v in pos],
                "color": list(cfg.live_rgb if green else cfg.idle_rgb),
                "radius": float(cfg.lamp_radius_m),
                "intensity": float(cfg.lamp_intensity),
                "normalize": True,
                "emitter_visible": False,
            }
        return out


class ScanPredicate(InsidePredicate):
    """obj1 has been read by obj2's barcode window: a scan REGISTERED, not a pose. Latched by
    ScanManager every substep, so items scanned one at a time can satisfy one conjunction;
    the geometry is `inside` aimed at the `scanned` site, so the lamp and the goal agree."""

    predicate = 'scanned'
    POSE_ONLY = False

    def _evaluate(self, obj1_id, obj2_id, sub_predicate=None):
        if self.backend.model is None or self.backend.data is None:
            return False
        scans = self.backend.scans
        if scans.is_scanned(obj1_id, obj2_id):
            return True
        return any(scans.contains(obj1_id, obj2_id, site) for site in self.sites)

    def _sample(self, obj1_id, obj2_id, binary_state, sub_predicate=None):
        """Not placeable: an init condition cannot state that something has been scanned."""
        raise SamplingError(
            "scanned is a goal predicate: it says an object PASSED through a barcode "
            "window, which is an event, not a placement. Put it in :goal, inside a "
            "`seq`, before whatever the scan has to precede.")


register(State(
    name='scanned',
    predicates={'scanned': ScanPredicate},
    mechanism=ScanManager,
    attr='scans',
    configs=('scan',),
    doc='a barcode window latches an item held in front of it',
))
