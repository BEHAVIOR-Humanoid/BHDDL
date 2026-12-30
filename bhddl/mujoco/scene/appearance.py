"""Appearance atoms in a problem's :init: `(lighting fix|random)` and `(textures original|holdout)`.

Each atom is one word and must stand alone in :init (never inside an `or`/`and`).
`(textures ...)` only picks the pool the seeded per-episode texture draw runs over.
`extract` removes both atoms before the layout sampler reads :init; the lighting
stream is keyed on (seed, episode), never the layout rng.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np

from bhddl.mujoco.scene.lighting import word_look

APPEARANCE_HEADS = frozenset({"lighting"})

#: `(textures ...)` word -> texture pool name for `bhddl.mujoco.scene.textures` (None: vendor pool).
TEXTURE_WORDS = {"original": None, "holdout": "holdout"}
TEXTURES_HEAD = "textures"
#: `(lighting ...)` word -> whether the rig is redrawn every episode; no atom means `fix`.
LIGHTING_WORDS = {"fix": False, "random": True}
_LIGHT_TAG = zlib.crc32(b"bh_appearance_lighting")


class AppearanceError(ValueError):
    """A lighting or textures atom the problem file cannot mean."""


@dataclass(frozen=True)
class Appearance:
    #: True when the problem said `(lighting random)`.
    lighting: bool = False
    #: The texture pool `(textures ...)` asked for, or None for the vendor one.
    textures: str | None = None

    @property
    def has_lighting(self) -> bool:
        return self.lighting

    def lighting_look(self, seed: int, episode: int, tint: float = 0.0) -> dict | None:
        """This episode's rig look, or None for `(lighting fix)` / no atom.

        Keyed on (seed, episode) alone, so a recorded episode reproduces its lighting.
        """
        if not self.lighting:
            return None
        rng = np.random.default_rng(
            np.random.SeedSequence([_LIGHT_TAG, int(seed), int(episode)]))
        return word_look(rng, tint)


def _is_atom(node) -> bool:
    return isinstance(node, list) and bool(node) and node[0] in APPEARANCE_HEADS


def _mentions_appearance(node) -> bool:
    return _is_atom(node) or (isinstance(node, list)
                              and any(_mentions_appearance(child) for child in node))


def _mentions_head(node, head: str) -> bool:
    return isinstance(node, list) and bool(node) and (
        node[0] == head or any(_mentions_head(child, head) for child in node))


def _texture_pool(init: list) -> tuple[list, str | None]:
    """Split `(textures ...)` out of :init: (remaining atoms, pool name or None)."""
    kept, pool = [], None
    for atom in init:
        if isinstance(atom, list) and atom and atom[0] == TEXTURES_HEAD:
            words = atom[1:]
            if len(words) != 1 or words[0] not in TEXTURE_WORDS:
                raise AppearanceError(
                    f"{atom}: (textures ...) takes exactly one of {list(TEXTURE_WORDS)}")
            pool = TEXTURE_WORDS[words[0]] or pool
        else:
            if _mentions_head(atom, TEXTURES_HEAD):
                raise AppearanceError(
                    f"(textures ...) cannot sit inside an or/and: the texture pool is "
                    f"chosen once for the run, not per episode: {atom}")
            kept.append(atom)
    return kept, pool


def extract(conditions) -> Appearance | None:
    """Strip the lighting and textures atoms out of `conditions.init_conditions`.

    Returns None, and leaves the conditions untouched, when the problem has none.
    """
    init = conditions.init_conditions or []
    if any(_mentions_head(atom, "look") for atom in init):
        raise AppearanceError("(look ...) is not a BHDDL atom: say (textures holdout) to "
                              "swap the pool; which set a class wears is the scene's draw")
    init, pool = _texture_pool(init)
    kept, lighting = [], False
    for atom in init:
        if _is_atom(atom):
            words = atom[1:]
            if len(words) != 1 or words[0] not in LIGHTING_WORDS:
                raise AppearanceError(
                    f"{atom}: (lighting ...) takes exactly one of {list(LIGHTING_WORDS)}")
            lighting = LIGHTING_WORDS[words[0]] or lighting
        elif _mentions_appearance(atom):
            # Same rule as the texture pool: appearance atoms are never a choice group.
            raise AppearanceError(f"(lighting ...) cannot sit inside an or/and: {atom}")
        else:
            kept.append(atom)
    conditions.init_conditions = kept
    if not lighting and not pool:
        return None
    return Appearance(lighting, pool)
