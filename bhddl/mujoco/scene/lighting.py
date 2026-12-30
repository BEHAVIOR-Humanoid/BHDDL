"""Per-episode randomization of a scene's own lighting rig: brightness and colour.

Opt-in per scene through `lighting.randomize` in its layout.json (`intensity_scale`,
`color_temperature_k`, `tint`). Each reset draws one look for the whole rig from the
episode's rng, after the layout is final, and publishes it through the `lights` channel as
one entry of type "rig"; the renderer scales and tints the rig it built from the layout."""
from __future__ import annotations

import json
import math
from pathlib import Path

from bhddl.config import ASSET_ROOT_PARENT

import mujoco
import numpy as np

#: The `lights` key this publishes under. One per scene: it modulates the whole rig.
RIG_LIGHT = "scene_rig"


#: The one integer kelvin in 1000..40000 whose normalised rgb is exactly (1, 1, 1).
WHITE_K = 6600.0


def color_temperature_rgb(kelvin: float) -> tuple[float, float, float]:
    """RGB of a black body at `kelvin` (the usual polynomial fit to the CIE 1964 data,
    1000-40000 K), normalised so the brightest channel is 1: colour and brightness stay
    separate."""
    t = kelvin / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = (99.4708025861 * math.log(t) - 161.1195681661 if t <= 66
         else 288.1221695283 * (t - 60) ** -0.0755148492)
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    rgb = np.clip([r, g, b], 0.0, 255.0) / 255.0
    return tuple(float(c) for c in rgb / rgb.max())


#: Brightness band for `(lighting random)`, drawn log-uniform; 1/k..k keeps the median episode at the authored rig.
RANDOM_BRIGHTNESS = (1.0 / 3.0, 3.0)
#: Colour band for `(lighting random)`: warm up to white; the cool half is reached by mirroring the rgb on a coin.
RANDOM_KELVIN = (2000.0, WHITE_K)


def word_look(rng, tint: float = 0.0) -> dict:
    """One episode's rig look for `(lighting random)`. Draw order (brightness, kelvin, mirror
    coin, tint) is load-bearing: a recorded episode is reproduced from (seed, episode). The
    coin is drawn whether or not it is used."""
    look = {"type": "rig", "intensity_scale": 1.0, "color": [1.0, 1.0, 1.0]}
    lo, hi = RANDOM_BRIGHTNESS
    look["intensity_scale"] = round(float(math.exp(rng.uniform(math.log(lo), math.log(hi)))), 4)
    k_lo, k_hi = RANDOM_KELVIN
    kelvin = float(math.exp(rng.uniform(math.log(k_lo), math.log(k_hi))))
    base = np.asarray(color_temperature_rgb(kelvin))
    mirrored = bool(rng.random() < 0.5)
    if mirrored:
        base = base[::-1]
    rgb = base * (1.0 + rng.uniform(-tint, tint, 3))
    look["color"] = [round(float(c), 4) for c in rgb / rgb.max()]
    look["temperature_k"] = round(kelvin)
    if mirrored:
        #: Not a colour temperature: `temperature_k` is the warm tint this reverses.
        look["mirrored"] = True
    return look


def randomize_spec(layout_rel_path) -> dict | None:
    """The `lighting.randomize` block of the layout at `layout_rel_path` (repo-relative), or
    None. Needs no mjModel, so an offline render can draw from the same spec."""
    path = Path(ASSET_ROOT_PARENT) / layout_rel_path
    if not path.exists():
        return None
    with open(path) as fh:
        return ((json.load(fh).get("lighting") or {}).get("randomize")) or None


def _layout_spec(model) -> dict | None:
    """The scene's `lighting.randomize` block, found through its bh_scene_layout pointer."""
    tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, "bh_scene_layout")
    if tid < 0:
        return None
    adr, size = model.text_adr[tid], model.text_size[tid]
    rel = bytes(model.text_data[adr:adr + size]).split(b"\0", 1)[0].decode()
    return randomize_spec(rel)


class LightingRandomizer:
    """Draws the rig's look at each reset; `lights()` publishes it."""

    def __init__(self, model=None, *, spec: dict | None = None):
        #: `spec` lets a caller that read the block itself (see `randomize_spec`) skip the model lookup.
        self._spec = spec or (None if model is None else _layout_spec(model))
        self._look: dict | None = None

    @property
    def enabled(self) -> bool:
        return self._spec is not None

    def draw(self, rng) -> dict | None:
        if self._spec is None:
            return None
        lo, hi = self._spec.get("intensity_scale", (1.0, 1.0))
        scale = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        k_lo, k_hi = self._spec.get("color_temperature_k", (6500.0, 6500.0))
        kelvin = float(rng.uniform(k_lo, k_hi))
        tint = float(self._spec.get("tint", 0.0))
        rgb = np.asarray(color_temperature_rgb(kelvin)) * (1.0 + rng.uniform(-tint, tint, 3))
        rgb = rgb / rgb.max()
        self._look = {"type": "rig", "intensity_scale": round(scale, 4),
                      "color": [round(float(c), 4) for c in rgb],
                      "temperature_k": round(kelvin)}
        return self._look

    def set_look(self, look: dict | None) -> None:
        """Use a look decided elsewhere (a problem file's `(lighting ...)` words)."""
        self._look = dict(look) if look else None

    @property
    def tint(self) -> float:
        return float((self._spec or {}).get("tint", 0.0))

    def lights(self) -> dict:
        return {RIG_LIGHT: dict(self._look)} if self._look else {}
