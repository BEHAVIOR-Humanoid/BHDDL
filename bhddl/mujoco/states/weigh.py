"""The platform scale's display lamp: green while something rests on the deck.

The readout is a set of small sphere lights just off the display, published through the
per-frame `lights()` channel like ScanManager's. "Loaded" is a contact between the scale and
a real object (not the robot, not the floor) above the deck's own top surface. There is no
`advance`: the lamp is read straight off the current contacts, so it has no state to restore."""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from bhddl.naming import ROBOT_ROOT_BODY, is_non_object_body
from bhddl.mujoco.states.base import Mechanism
from bhddl.mujoco.states.registry import State, register


class WeighError(RuntimeError):
    """A `weighing` state that cannot be honoured by the asset it names."""


@dataclass
class WeighConfig:
    """The `weighing` state as the taxonomy spells it."""

    #: Prefix of the lamp sites, `weigh_lamp_1`, `_2`, ...; however many the asset has are used.
    site: str = "weigh_lamp"
    #: Site of the deck; contacts at or below its top are the scale's own feet, not a load.
    deck_site: str = "ontop_1"
    #: Readout colour loaded and empty; empty is dark, not a second colour.
    live_rgb: tuple = (0.10, 1.00, 0.25)
    idle_rgb: tuple = (0.0, 0.0, 0.0)
    #: Lamp radius (m) and power; `normalize` makes `intensity` the light's power, not brightness.
    radius: float = 0.018
    intensity: float = 2500.0
    normalize: bool = True

    @classmethod
    def from_mapping(cls, config):
        if config is None:
            return cls()
        if not isinstance(config, dict):
            raise WeighError(f"weighing state must be a mapping, got {type(config)}")
        unknown = set(config) - {f for f in cls.__dataclass_fields__}
        if unknown:
            raise WeighError(f"weighing state: unknown keys {sorted(unknown)}")
        kwargs = dict(config)
        for key in ("idle_rgb", "live_rgb"):
            if key in kwargs:
                kwargs[key] = tuple(float(v) for v in kwargs[key])
        return cls(**kwargs)


@dataclass
class _Scale:
    instance: str
    body_name: str
    body_id: int
    config: WeighConfig
    #: The site names the lamps hang on, in the asset's order.
    lamps: tuple


class WeighManager(Mechanism):
    """Which scales are loaded, and what colour each readout shows."""

    def __init__(self, backend):
        super().__init__(backend)
        self._scales: tuple = ()
        self._robot_root = -1

    def rebind(self) -> None:
        """Rediscover the scales in the CURRENT model. Called on every variant rebind."""
        self._scales = ()
        self._robot_root = -1
        if self.model is None:
            return
        self._robot_root = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, ROBOT_ROOT_BODY)
        found = []
        for instance in sorted(self.backend.bhddl_to_object):
            synset = self.backend.bhddl_to_synset.get(instance)
            if synset is None:
                continue
            config = self.backend.object_taxonomy.get_state_config(synset, "weighing")
            if config is None:
                continue
            cfg = WeighConfig.from_mapping(config)
            body_name, body_id = self.backend.bhddl_to_object[instance]
            region = self.backend.region_manager
            lamps = []
            while region.get_site_info(body_name, f"{cfg.site}_{len(lamps) + 1}"):
                lamps.append(f"{cfg.site}_{len(lamps) + 1}")
            for needed in ([cfg.deck_site] if lamps else [f"{cfg.site}_1", cfg.deck_site]):
                if region.get_site_info(body_name, needed) is None:
                    raise WeighError(
                        f"weighing state for {instance!r} ({body_name}) found no "
                        f"{needed!r} site on that body; the asset needs it authored. Sites present: "
                        f"{sorted(region.get_all_site_names(body_name) or [])}")
            found.append(_Scale(instance=instance, body_name=body_name,
                                body_id=int(body_id), config=cfg, lamps=tuple(lamps)))
        self._scales = tuple(found)

    def reset(self) -> None:
        """Nothing to clear: the lamp is a function of the current contacts."""

    def _deck_top_z(self, scale) -> float:
        info = self.backend.region_manager.get_site_info(
            scale.body_name, scale.config.deck_site)
        if info is None:
            raise WeighError(f"scale {scale.body_name!r} has no {scale.config.deck_site!r} site")
        local = np.asarray(info["pos"], dtype=float).copy()
        local[2] += float(np.asarray(info["size"], dtype=float)[2])
        rot = np.asarray(self.data.xmat[scale.body_id], dtype=float).reshape(3, 3)
        return float((np.asarray(self.data.xpos[scale.body_id], dtype=float)
                      + rot @ local)[2])

    def is_loaded(self, scale) -> bool:
        """Is a real object resting on this scale's deck right now?"""
        model, data = self.model, self.data
        tree = model.body_rootid[model.geom_bodyid]
        want = int(model.body_rootid[scale.body_id])
        deck_z = self._deck_top_z(scale)
        for i in range(data.ncon):
            first, second = int(data.contact.geom1[i]), int(data.contact.geom2[i])
            roots = (int(tree[first]), int(tree[second]))
            if want not in roots:
                continue
            other = roots[0] if roots[1] == want else roots[1]
            if other == want or other == self._robot_root:
                continue
            name = self.backend.id_to_object.get(other)
            if name is None or is_non_object_body(name):
                continue
            if float(data.contact.pos[i][2]) <= deck_z - 1e-3:
                continue
            return True
        return False

    def lights(self) -> dict:
        """The readouts as lights: `{name: spec}` in the shared per-frame contract, published
        every frame so a renderer can create the light the first time it sees the name."""
        if self.model is None or self.data is None:
            return {}
        out = {}
        for scale in self._scales:
            cfg = scale.config
            lit = self.is_loaded(scale)
            rot = np.asarray(self.data.xmat[scale.body_id], dtype=float).reshape(3, 3)
            origin = np.asarray(self.data.xpos[scale.body_id], dtype=float)
            colour = [float(c) for c in (cfg.live_rgb if lit else cfg.idle_rgb)]
            for name in scale.lamps:
                info = self.backend.region_manager.get_site_info(scale.body_name, name)
                pos = origin + rot @ np.asarray(info["pos"], dtype=float)
                out[f"weigh:{scale.body_name}:{name}"] = {
                    "type": "sphere",
                    "pos": [float(v) for v in pos],
                    "radius": float(cfg.radius),
                    "intensity": float(cfg.intensity),
                    "normalize": bool(cfg.normalize),
                    # Not drawn: a lit readout, not a bulb hanging in front of one.
                    "emitter_visible": False,
                    "color": colour,
                }
        return out


register(State(
    name='weigh',
    predicates={},
    mechanism=WeighManager,
    attr='weigh',
    configs=('weighing',),
    advances=False,
    doc='a scale reads the load on its deck when asked',
))
