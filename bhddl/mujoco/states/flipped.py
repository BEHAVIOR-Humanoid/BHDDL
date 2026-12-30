"""`flipped`: this body has been turned over since the episode began.

Two half-conditions latch in order: the body's own +z is seen within `upright_deg` of world
up, then later more than `over_deg` from it; the dead band between is the margin against a
wobble. A rigid body's axis is `data.xmat` column 2. A dim=2 flex body's frame never rotates, so
its axis is the sheet's oriented normal from `data.flexvert_xpos`, sign fixed on the first read."""
from __future__ import annotations

import numpy as np
from bhddl.mujoco.states.base import Mechanism, known_config
from bhddl.errors import SamplingError
from bhddl.logic_base import NoHold, UnaryAtomicFormula
from bhddl.mujoco.states.registry import State, register

#: The face that is down sears above SEAR_ON_C (deg C), fully after SEAR_FULL_S s; see `appearance`.
SEAR_ON_C = 30.0
SEAR_FULL_S = 2.5

#: Defaults for a body whose `states.flippable` gives no numbers; the gap between is the dead band.
DEFAULTS = dict(upright_deg=50.0, over_deg=130.0)
WORLD_UP = np.array([0.0, 0.0, 1.0])


class FlipManager(Mechanism):
    """Tracks, for every body whose synset declares `states.flippable`, whether it has
    been turned over since the episode began."""

    def __init__(self, backend):
        super().__init__(backend)
        self._cfg = {}
        self._state = {}
        #: body id -> [vertex address, triangles (n, 3), winding sign or None] for a dim=2 flex.
        self._flex = {}
        #: body id -> {"top": 0..1, "bottom": 0..1} sear per face; "top" faces the body's +z at rest.
        self._sear = {}
        #: body id -> temperature last substep, to tell "on the heat" (rising) from "still warm".
        self._last_temp = {}

    def rebind(self) -> None:
        self._cfg = {}
        self._flex = {}
        for body_id in sorted(self.backend.id_to_object):
            cfg = self.backend.get_state_config(body_id, "flippable")
            if cfg is None:
                continue
            merged = dict(DEFAULTS)
            merged.update({k: float(v) for k, v in known_config(cfg, DEFAULTS, "flippable").items()})
            self._cfg[int(body_id)] = merged
            self._bind_flex(int(body_id))
        self.reset()

    def _bind_flex(self, body_id: int) -> None:
        model = self.model
        if model is None:
            return
        flex_id = self.backend.utils.flex_of_body(body_id)
        if flex_id < 0 or int(model.flex_dim[flex_id]) != 2:
            return
        vadr = int(model.flex_vertadr[flex_id])
        eadr = int(model.flex_elemdataadr[flex_id])
        nelem = int(model.flex_elemnum[flex_id])
        tris = np.asarray(model.flex_elem[eadr:eadr + 3 * nelem], dtype=int).reshape(-1, 3)
        self._flex[body_id] = [vadr, tris, None]

    def reset(self) -> None:
        self._state = {b: dict(seen_upright=False, latched=False) for b in self._cfg}
        self._sear = {b: {"top": 0.0, "bottom": 0.0} for b in self._cfg}
        self._last_temp = {}
        # The flex winding sign survives reset: it belongs to the compiled mesh, not the episode.

    def is_flipped(self, body_id) -> bool:
        st = self._state.get(int(body_id))
        return bool(st and st["latched"])

    def _flex_axis(self, body_id: int):
        """Unit oriented normal of a shell body, or None while it is degenerate."""
        entry = self._flex[body_id]
        vadr, tris, sign = entry
        v = np.asarray(self.data.flexvert_xpos, dtype=float).reshape(-1, 3)[vadr:]
        a, b, c = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]
        # `np.cross(d1, d2).sum(axis=0)` written out: bit-identical, without numpy's per-call overhead.
        d1 = b - a
        d2 = c - a
        cross = np.empty_like(d1)
        cross[:, 0] = d1[:, 1] * d2[:, 2] - d1[:, 2] * d2[:, 1]
        cross[:, 1] = d1[:, 2] * d2[:, 0] - d1[:, 0] * d2[:, 2]
        cross[:, 2] = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        n = cross.sum(axis=0)
        norm = float(np.linalg.norm(n))
        if not np.isfinite(norm) or norm < 1e-12:
            return None
        n /= norm
        if sign is None:
            R = np.asarray(self.data.xmat[body_id], dtype=float).reshape(3, 3)
            sign = 1.0 if float(n @ R[:, 2]) >= 0.0 else -1.0
            entry[2] = sign
        return sign * n

    def _axis(self, body_id: int):
        if body_id in self._flex:
            return self._flex_axis(body_id)
        R = np.asarray(self.data.xmat[body_id], dtype=float).reshape(3, 3)
        return R[:, 2]

    def advance(self) -> None:
        if self.model is None or self.data is None or not self._cfg:
            return
        for body_id, cfg in self._cfg.items():
            st = self._state.get(body_id)
            if st is None or st["latched"]:
                continue
            axis = self._axis(body_id)
            if axis is None:
                continue
            tilt = np.degrees(np.arccos(np.clip(float(axis @ WORLD_UP), -1.0, 1.0)))
            if tilt <= cfg["upright_deg"]:
                st["seen_upright"] = True
            elif st["seen_upright"] and tilt >= cfg["over_deg"]:
                st["latched"] = True
        self._advance_sear()

    # ------------------------------------------------------------------ sear
    def _advance_sear(self) -> None:
        """Sear the face that is down while the body is above SEAR_ON_C and its temperature is
        rising, i.e. a source is heating it. Within `upright_deg` of up the bottom face sears,
        within it of down the top face, and in the dead band between neither."""
        heat = self.backend.heat
        dt = float(self.model.opt.timestep)
        for body_id, cfg in self._cfg.items():
            sear = self._sear.get(body_id)
            if sear is None:
                continue
            temp = float(heat.temperature(body_id))
            rising = temp > self._last_temp.get(body_id, temp) + 1e-9
            self._last_temp[body_id] = temp
            if temp <= SEAR_ON_C or not rising:
                continue
            axis = self._axis(body_id)
            if axis is None:
                continue
            up = float(axis @ WORLD_UP)
            limit = float(np.cos(np.radians(cfg["upright_deg"])))
            if up >= limit:
                face = "bottom"
            elif up <= -limit:
                face = "top"
            else:
                continue
            sear[face] = min(1.0, sear[face] + dt / SEAR_FULL_S)

    def sear(self, body_id) -> dict:
        """{"top": 0..1, "bottom": 0..1} for a flippable body; zeros for anything else."""
        return dict(self._sear.get(int(body_id), {"top": 0.0, "bottom": 0.0}))

    def appearance(self) -> dict:
        """What the renderer should show per body this frame: {body name: {"faces":
        {"top": s, "bottom": s}}}. Same contract as `lights`: decided numbers, no physics
        for the drawing side to re-derive. Only bodies with a sear state are listed."""
        names = self.backend.id_to_object
        out = {}
        for body_id, sear in self._sear.items():
            name = names.get(body_id)
            if name:
                out[str(name)] = {"faces": {"top": float(sear["top"]), "bottom": float(sear["bottom"])}}
        return out


class FlippedPredicate(NoHold, UnaryAtomicFormula):
    """This object has been turned over: the side that was up is now down.
    Reads FlipManager, which latches, so no hold delay here."""

    predicate = 'flipped'

    def _evaluate(self, obj_id, sub_predicate=None):
        if sub_predicate:
            raise ValueError(f"flipped takes no sub-predicate, got {sub_predicate}")
        return self.backend.flip.is_flipped(obj_id)

    def _sample(self, obj_id, binary_state, sub_predicate=None):
        """Nothing to place: `(not (flipped ...))` is the compiled default."""
        if binary_state:
            raise SamplingError(
                "flipped cannot be sampled: it is a history, not a pose -- put "
                "`(flipped ...)` in the goal, not the init")


register(State(
    name='flipped',
    predicates={'flipped': FlippedPredicate},
    mechanism=FlipManager,
    attr='flip',
    after=('heat',),
    configs=('flippable',),
    doc='a flippable object turned over since the episode began; sears the face a source heats',
))
