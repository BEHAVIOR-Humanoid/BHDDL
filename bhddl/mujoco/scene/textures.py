"""Per-run texture-set randomization: inventory, seeded selection, and the scene marker.

Vendors ship alternate PBR sets as ``T_<Class>_{BC,ORM,N}<NNN>.png``; a set exists iff its
BC file does. This module picks WHICH set each class wears for a run and stamps the choice
into the scene xml as ``<custom><text name="bh_texture_sets">``; applying it is the
renderer's job. The selection rng is its own stream, never the layout rng.
"""
from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np

from bhddl.utils import ASSET_ROOT

TEXTURE_SETS_KEY = "bh_texture_sets"

#: Holdout looks, under the asset root; deliberately outside the trees `_texture_dirs` scans.
HOLDOUT_TEXTURE_DIR = "holdout/textures"

#: Architecture opt-in beside its maps: {"<Class>": {"sets": [spare indices], "materials": [...]}}.
SPARE_SETS_FILE = "texture_sets.json"

#: ((classes...), scope): groups that wear one set; scope is None or the indices the pool must fit.
LINKED_CLASSES = (
    (("Sofa315", "Sofa316"), None),
    (("grey_roof", "grey_roof_02"), None),
    (("Floor001", "Floor004"), None),
    (("KitchenIsland013", "Counter130"), None),
    (("Chair176", "Chair179", "Chair183", "Table278", "Table295"), (4, 5, 6)),
)

#: The three maps of one OmniPBR set; BC is the anchor, a set exists iff its BC file does.
CHANNELS = ("BC", "ORM", "N")

_TEX_RE = re.compile(r"T_(?P<cls>.+)_(?P<ch>BC|ORM|N)(?P<idx>\d{3})\.png$")

#: Fixed tag mixed into the SeedSequence so this stream never collides with another run-seeded one.
_SEED_TAG = zlib.crc32(TEXTURE_SETS_KEY.encode())


def _texture_dirs(asset_root: Path) -> list[Path]:
    # Vendor assets at any depth under objects/ (both `texture` and `textures` spellings);
    # scene architecture only where a SPARE_SETS_FILE opts it in.
    objects = [d for name in ("texture", "textures")
               for d in (asset_root / "objects").rglob(name) if d.is_dir()]
    scenes = [f.parent for f in (asset_root / "scenes").glob(f"*/architecture/**/texture/{SPARE_SETS_FILE}")]
    return sorted(objects + scenes)


def _bc_sets(tex_dir: Path) -> dict[str, set[int]]:
    """class -> the BC indices on disk in one texture dir: a set exists iff its BC file does."""
    sets: dict[str, set[int]] = {}
    for name in os.listdir(tex_dir):
        m = _TEX_RE.match(name)
        if m is not None and m.group("ch") == "BC":
            sets.setdefault(m.group("cls"), set()).add(int(m.group("idx")))
    return sets


def spare_sets(tex_dir: Path) -> dict[str, dict]:
    """A texture dir's SPARE_SETS_FILE, or {} when it has none."""
    path = Path(tex_dir) / SPARE_SETS_FILE
    return json.loads(path.read_text()) if path.is_file() else {}


def holdout_sets(asset_root: Path | None = None) -> dict[str, list[int]]:
    """class -> the holdout set indices authored for it, {} when the tree is not there.

    One flat directory outside everything `_texture_dirs` scans, so it cannot leak into the vendor pool
    by discovery.
    """
    asset_root = Path(asset_root) if asset_root is not None else ASSET_ROOT
    tex_dir = asset_root / HOLDOUT_TEXTURE_DIR
    if not tex_dir.is_dir():
        return {}
    return {cls: sorted(idx) for cls, idx in sorted(_bc_sets(tex_dir).items())}


def inventory(asset_root: Path | None = None, holdout: bool = False) -> dict[str, dict]:
    """class -> {"dirs": texture dirs carrying it, "sets": set indices EVERY dir has}.

    Sets are the intersection over the dirs; `holdout=True` replaces the sets `holdout_sets` covers.
    """
    asset_root = Path(asset_root) if asset_root is not None else ASSET_ROOT
    per_dir: dict[str, dict[Path, set]] = {}
    for tex_dir in _texture_dirs(asset_root):
        spares = None if tex_dir.is_relative_to(asset_root / "objects") else spare_sets(tex_dir)
        for cls, idx in _bc_sets(tex_dir).items():
            if spares is not None:      # architecture: only what the opt-in names
                if cls not in spares:
                    continue
                idx = {i for i in idx if i == 1 or i in spares[cls]["sets"]}
                if not idx:
                    continue
            per_dir.setdefault(cls, {})[tex_dir] = idx
    inv: dict[str, dict] = {}
    for cls, dirs in per_dir.items():
        common = set.intersection(*dirs.values())
        if not common:
            continue
        inv[cls] = {"dirs": sorted(dirs), "sets": sorted(common)}
    if holdout:
        for cls, sets in holdout_sets(asset_root).items():
            if cls in inv:
                inv[cls] = {**inv[cls], "sets": sets}
    return inv


def scan(asset_root: Path | None = None) -> dict[str, int]:
    """class name -> number of PBR sets on disk, discovered by globbing the asset dirs."""
    return {cls: len(e["sets"]) for cls, e in inventory(asset_root).items()}


def assign(seed: int, episode: int = 0,
           counts: dict[str, int | list[int]] | None = None) -> dict[str, int]:
    """Seeded per-episode pick: class name -> set index, for classes with more than one set.

    Each class draws on its own stream keyed on [tag, seed, crc32(class), episode], with
    episode 0 omitting the entry; a LINKED_CLASSES group draws on its first member's stream.
    """
    counts = {c: e["sets"] for c, e in inventory().items()} if counts is None else counts
    picked: dict[str, int] = {}
    for cls in sorted(counts):
        n = counts[cls]
        choices = list(range(1, n + 1)) if isinstance(n, int) else sorted(n)
        if len(choices) <= 1:
            continue
        key = next((group[0] for group, scope in LINKED_CLASSES
                    if cls in group and (scope is None or set(choices) <= set(scope))), cls)
        entropy = [_SEED_TAG, int(seed), zlib.crc32(key.encode())]
        if episode:
            entropy.append(int(episode))
        rng = np.random.default_rng(np.random.SeedSequence(entropy))
        picked[cls] = choices[int(rng.integers(0, len(choices)))]
    return picked


def record_texture_sets(scene_root: ET.Element, assignment: dict[str, int]) -> None:
    """Write the assignment into the scene as a ``<custom><text>`` entry.

    Same channel as ``bh_robot_bodies``: it survives compilation and a plain ElementTree parse.
    """
    if not assignment:
        return
    custom = scene_root.find("custom")
    if custom is None:
        custom = ET.SubElement(scene_root, "custom")
    for text in custom.findall("text"):
        if text.get("name") == TEXTURE_SETS_KEY:
            custom.remove(text)
    ET.SubElement(custom, "text", name=TEXTURE_SETS_KEY,
                  data=json.dumps(assignment, sort_keys=True))


def stamp_texture_sets(xml: str, seed: int,
                       counts: dict[str, int | list[int]] | None = None) -> str:
    """assign -> stamp, in one call, for the env building a run's scene (always episode 0).

    `counts` is the pool, as `assign` takes it; both ends of a run must pass the SAME pool.
    Returns the xml unchanged when no class has an alternate set.
    """
    assignment = assign(seed, counts=counts)
    if not assignment:
        return xml
    root = ET.fromstring(xml)
    record_texture_sets(root, assignment)
    return ET.tostring(root, encoding="unicode")
