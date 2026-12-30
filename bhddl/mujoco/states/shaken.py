"""`shaken`: a container has been agitated, not merely carried.

A stroke is a reversal of travel direction, looked at only above `min_speed_mps`, after at
least `min_amplitude_m` of travel since the last one; `strokes` of them inside `window_s`
seconds latch the body as shaken for the rest of the episode. Velocity is read from
`data.cvel`, whose linear part is world-oriented, not by differencing `xpos`."""
from __future__ import annotations

from collections import deque

import numpy as np
from bhddl.mujoco.states.base import Mechanism, known_config
from bhddl.errors import SamplingError
from bhddl.logic_base import NoHold, UnaryAtomicFormula
from bhddl.mujoco.states.registry import State, register

#: Defaults for a body whose taxonomy entry gives `states.shakeable` no numbers.
DEFAULTS = dict(min_speed_mps=0.30, min_amplitude_m=0.08, strokes=6, window_s=3.0)
#: Cosine of the turn in travel direction at or past which it counts as a reversal (120 deg).
REVERSAL_COS = -0.5


class ShakeManager(Mechanism):
    """Counts shake strokes for every body whose synset declares `states.shakeable`."""

    def __init__(self, backend):
        super().__init__(backend)
        self._cfg = {}          # body_id -> config dict
        self._state = {}        # body_id -> dict(dir, last_extreme, strokes: deque, latched)

    # ------------------------------------------------------------------ binding

    def rebind(self) -> None:
        """The active-variant set changed; re-resolve which bodies are shakeable."""
        self._cfg = {}
        for body_id in sorted(self.backend.id_to_object):
            cfg = self.backend.get_state_config(body_id, "shakeable")
            if cfg is None:
                continue
            merged = dict(DEFAULTS)
            merged.update(known_config(cfg, DEFAULTS, "shakeable"))
            self._cfg[int(body_id)] = merged
        self.reset()

    def reset(self) -> None:
        """New episode: nothing has been shaken yet."""
        self._state = {b: dict(dir=None, last_extreme=None, strokes=deque(), latched=False)
                       for b in self._cfg}

    # ------------------------------------------------------------------ query
    def is_shaken(self, body_id) -> bool:
        st = self._state.get(int(body_id))
        return bool(st and st["latched"])

    def strokes(self, body_id) -> int:
        """How many strokes are currently inside the window -- for probes and tuning."""
        st = self._state.get(int(body_id))
        return len(st["strokes"]) if st else 0

    # ------------------------------------------------------------------ tick
    def advance(self) -> None:
        if self.model is None or self.data is None or not self._cfg:
            return
        now = float(self.data.time)
        for body_id, cfg in self._cfg.items():
            st = self._state.get(body_id)
            if st is None or st["latched"]:
                continue
            v = np.array(self.data.cvel[body_id][3:6], dtype=float)
            speed = float(np.linalg.norm(v))
            if speed < cfg["min_speed_mps"]:
                continue
            d = v / speed
            # Copy, not asarray: `data.xpos[body_id]` is a live view and would track the body.
            pos = np.array(self.data.xpos[body_id], dtype=float)
            if st["dir"] is None:
                st["dir"], st["last_extreme"] = d, pos
                continue
            if float(np.dot(d, st["dir"])) <= REVERSAL_COS:
                if float(np.linalg.norm(pos - st["last_extreme"])) >= cfg["min_amplitude_m"]:
                    st["strokes"].append(now)
                st["last_extreme"] = pos
                st["dir"] = d
            else:
                # Follow the heading, so a curved swing does not read as a reversal at its far end.
                nd = 0.85 * st["dir"] + 0.15 * d
                n = float(np.linalg.norm(nd))
                if n > 1e-9:
                    st["dir"] = nd / n
            while st["strokes"] and now - st["strokes"][0] > cfg["window_s"]:
                st["strokes"].popleft()
            if len(st["strokes"]) >= cfg["strokes"]:
                st["latched"] = True


class ShakenPredicate(NoHold, UnaryAtomicFormula):
    """This object has been agitated the way a cocktail is, not merely picked up and moved.
    Reads ShakeManager, which latches, so no hold delay here."""

    predicate = 'shaken'

    def _evaluate(self, obj_id, sub_predicate=None):
        if sub_predicate:
            raise ValueError(f"shaken takes no sub-predicate, got {sub_predicate}")
        return self.backend.shake.is_shaken(obj_id)

    def _sample(self, obj_id, binary_state, sub_predicate=None):
        """Nothing to place: `(not (shaken ...))` is the compiled default."""
        if binary_state:
            raise SamplingError(
                "shaken cannot be sampled: a container becomes shaken by being moved, not "
                "by placement -- put `(shaken ...)` in the goal, not the init")


register(State(
    name='shaken',
    predicates={'shaken': ShakenPredicate},
    mechanism=ShakeManager,
    attr='shake',
    configs=('shakeable',),
    doc='a shaker counts reversals of fast travel',
))
