"""Which object variant is live, and the name<->id maps.

``VariantSwitch`` is the only writer of variant visibility: it shows one variant per BHDDL
slot and hides the rest (collision off, transparent, parked at HIDDEN_POS). Choosing is pure
and separate from applying: ``choose_* -> activate -> Binding.build``. ``Binding`` is an
immutable snapshot of the BHDDL-name<->body maps for one active-variant set.
"""

from __future__ import annotations

from bhddl.naming import AGENT_SYNSET, FLOOR_SYNSET, ROBOT_ROOT_BODY

#: The ground body every assembled scene ends up with.
FLOOR_BODY = "floor"

import logging
import random
from dataclasses import dataclass
from typing import Collection, Mapping, TYPE_CHECKING

import mujoco

from bhddl.errors import BHDDLError

from bhddl.condition_evaluation import create_scope
from bhddl.utils import (
    bhddl_to_object_mapping,
    body_name_to_synset,
    instance_to_declared_type,
)

from bhddl.mujoco.scene.cardinal import CARDINAL_DIRECTION_IDS

log = logging.getLogger("bhddl")
from bhddl.mujoco.scene.scene import (HIDDEN_POS, HIDDEN_Z_CUTOFF, CompiledScene, SceneAssemblyError,
                              _identify_task_objects)


if TYPE_CHECKING:  # pragma: no cover
    from bhddl.mujoco.scene.scene import AssembledScene


class BindingError(BHDDLError, RuntimeError):
    """A task object could not be resolved to a body id."""


# ============================================================================
# VariantSwitch -- runtime show/hide (the sole visibility writer)
# ============================================================================

class VariantSwitch:
    """Toggles variant visibility on the borrowed scene. Sanctioned writer of
    ``model.geom_{contype,conaffinity,rgba}`` and the parked qpos of inactive bodies."""

    @classmethod
    def from_assembled(cls, scene: CompiledScene, assembled: "AssembledScene") -> "VariantSwitch":
        """The switch for a scene compiled from `assembled`: its variants, `alike` links and distinct slots."""
        return cls(scene, assembled.variants, assembled.linked_slots, assembled.distinct_slots)

    def __init__(self, scene: CompiledScene, variants: Mapping[str, tuple[str, ...]],
                 linked: "tuple[tuple[str, ...], ...]" = (),
                 distinct: "tuple[tuple[str, str], ...]" = ()):
        self._scene = scene
        self._variants = {k: tuple(v) for k, v in variants.items()}
        # Explicit so a scene assembled elsewhere can still be driven; `from_assembled` is the usual way.
        #: Slot groups that must resolve to the same variant index (the `alike` atoms).
        self._linked = tuple(tuple(g) for g in linked)
        for group in self._linked:
            sizes = {m: len(self._variants.get(m, ())) for m in group}
            counts = {n for n in sizes.values() if n}
            if len(counts) > 1:
                raise ValueError(
                    f"linked slots {group} have different variant counts {sizes} — "
                    f"`alike` ties instances of ONE abstract synset, and index alignment "
                    f"is only meaningful when they share a variant list")
        self._distinct = tuple(tuple(pair) for pair in distinct)
        self._active: dict[str, str] = {}
        self._body_ids: dict[str, int] = {}
        self._body_geoms: dict[str, list[int]] = {}
        self._orig_props: dict[int, tuple[int, int, float]] = {}
        self._cache_geoms()

    # ---- one-time cache -------------------------------------------------------
    def _cache_geoms(self) -> None:
        m = self._scene.model
        # child and geom-by-body maps, built once
        children: dict[int, list[int]] = {}
        for i in range(m.nbody):
            children.setdefault(int(m.body_parentid[i]), []).append(i)
        geom_by_body: dict[int, list[int]] = {}
        for g in range(m.ngeom):
            geom_by_body.setdefault(int(m.geom_bodyid[g]), []).append(g)

        all_variants = {v for vs in self._variants.values() for v in vs}
        for body_name in all_variants:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if bid < 0:
                # assembly injected this variant into the XML just compiled: a miss is a desync
                raise SceneAssemblyError(
                    f"variant body {body_name!r} declared by assembly is absent from the "
                    f"compiled model (assembly/compile desync)")
            self._body_ids[body_name] = bid
            geoms: list[int] = []
            queue = [bid]
            while queue:
                b = queue.pop()
                geoms.extend(geom_by_body.get(b, []))
                queue.extend(children.get(b, []))
            self._body_geoms[body_name] = geoms
            for g in geoms:
                self._orig_props[g] = (
                    int(m.geom_contype[g]),
                    int(m.geom_conaffinity[g]),
                    float(m.geom_rgba[g, 3]),
                )

    # ---- pure choice functions (no mutation) ----------------------------------
    @property
    def active(self) -> Mapping[str, str]:
        return dict(self._active)

    @property
    def variants(self) -> Mapping[str, tuple[str, ...]]:
        return dict(self._variants)

    def _enforce_links(self, choice: dict, pinned=frozenset()) -> None:
        """Copy each group leader's variant INDEX onto the rest of its group, in place.

        Index, not body name: variant lists differ only in instance suffix. Runs after the
        per-slot draws so the rng draw count is unchanged; `pinned` slots keep their value.
        """
        for group in self._linked:
            members = [m for m in group if m in choice]
            if not members:
                continue
            leader = next((m for m in members if m in pinned), members[0])
            try:
                idx = self._variants[leader].index(choice[leader])
            except (KeyError, ValueError):
                continue
            for m in members:
                if m in pinned:
                    continue
                variants = self._variants.get(m, ())
                if idx < len(variants):
                    choice[m] = variants[idx]

    def _enforce_distinct(self, choice, rng, pinned=frozenset()):
        """Resolve `not alike` constraints by asset kind, preserving recorded (`pinned`) slots.

        Slots are compared by base name (instance suffixes differ); linked slots form one
        variable, and bounded backtracking handles intersecting pools.
        """
        if not self._distinct:
            return
        parent = {}

        def find(slot):
            parent.setdefault(slot, slot)
            if parent[slot] != slot:
                parent[slot] = find(parent[slot])
            return parent[slot]

        for group in self._linked:
            for slot in group[1:]:
                parent[find(slot)] = find(group[0])
        for a, b in self._distinct:
            for slot in (a, b):
                if slot not in choice:
                    raise ValueError(f"distinct constraint references missing slot {slot!r}")
                find(slot)
        groups = {}
        for slot in parent:
            groups.setdefault(find(slot), []).append(slot)
        neighbors = {key: set() for key in groups}
        for a, b in self._distinct:
            a, b = find(a), find(b)
            if a == b:
                raise ValueError("slots cannot be both alike and distinct")
            neighbors[a].add(b)
            neighbors[b].add(a)

        def kind(body):
            return body.rsplit("_", 1)[0]

        domains = {}
        for key, slots in groups.items():
            available = set.intersection(*[
                {kind(choice[slot])} if slot in pinned else
                {kind(body) for body in self._variants[slot]} for slot in slots])
            preferred = kind(choice[slots[0]])
            others = sorted(available - {preferred})
            domains[key] = ([preferred] if preferred in available else []) + rng.sample(others, len(others))
        order = sorted(groups, key=lambda key: (len(domains[key]), key))
        selected = {}

        def assign(index):
            if index == len(order):
                return True
            key = order[index]
            for value in domains[key]:
                if any(selected.get(other) == value for other in neighbors[key]):
                    continue
                selected[key] = value
                if assign(index + 1):
                    return True
            selected.pop(key, None)
            return False

        if not assign(0):
            raise ValueError("no distinct variant assignment satisfies the available/recorded assets")
        for key, slots in groups.items():
            for slot in slots:
                choice[slot] = next(body for body in self._variants[slot]
                                    if kind(body) == selected[key])

    def choose_random(self, rng: random.Random) -> dict[str, str]:
        """One random variant per slot (single-variant slots pick their sole body), then
        `alike` groups collapsed onto one draw each."""
        choice = {bhddl: rng.choice(list(vs)) for bhddl, vs in self._variants.items() if vs}
        self._enforce_links(choice)
        self._enforce_distinct(choice, rng)
        return choice

    def choose_matching(
        self,
        dataset_bodies: Collection[str],
        *,
        augment: bool = False,
        rng: random.Random,
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Full active mapping matching the dataset where possible, random elsewhere.

        Returns (active_choice, chosen_to_source); the latter maps an augmented pick back to
        the recorded body so its pose can be copied. ``rng`` is required.
        """
        choice = self.choose_random(rng)  # random fallback for unmatched slots
        source_by_slot: dict[str, str] = {}
        desired = set(dataset_bodies)
        for bhddl, vs in self._variants.items():
            source = next((v for v in vs if v in desired), None)
            if source is None:
                continue  # slot not in dataset -- keep the random fallback
            match = rng.choice(list(vs)) if augment else source
            choice[bhddl] = match
            source_by_slot[bhddl] = source
        # Recorded slots are authoritative; only the random fallbacks follow their group.
        self._enforce_links(choice, pinned=set(source_by_slot))
        self._enforce_distinct(choice, rng,
                               pinned=set(source_by_slot) if not augment else frozenset())
        chosen_to_source = {choice[slot]: source for slot, source in source_by_slot.items()}
        return choice, chosen_to_source

    # ---- application (the only mutation; one forward) -------------------------
    def activate(self, choice: Mapping[str, str]) -> None:
        """Show ``choice[slot]`` and hide every other variant of that slot; one forward()."""
        for bhddl, vs in self._variants.items():
            act = choice.get(bhddl)
            for body in vs:
                if body == act:
                    self._show(body)
                else:
                    self._hide(body)
            if act is not None:
                self._active[bhddl] = act
        # The chosen variants are still parked inside the floor plane: keep their collision off.
        self.sync_parked_collision()
        self._scene.forward()

    def _show(self, body_name: str) -> None:
        m = self._scene.model
        for g in self._body_geoms.get(body_name, ()):
            contype, conaffinity, alpha = self._orig_props[g]
            m.geom_contype[g] = contype
            m.geom_conaffinity[g] = conaffinity
            m.geom_rgba[g, 3] = alpha

    def sync_parked_collision(self) -> int:
        """Collision ON for active variants in play, OFF for those still parked; returns how many.

        A MuJoCo plane is an infinite half-space, so a parked body would contact the floor.
        Two-way, because "parked" flips in both directions within one reset.
        """
        m, d = self._scene.model, self._scene.data
        active = set(self._active.values())
        parked = 0
        for body_name, geoms in self._body_geoms.items():
            if body_name not in active:
                continue
            bid = self._body_ids.get(body_name)
            if bid is None or bid < 0:
                continue
            if float(d.xpos[bid][2]) < HIDDEN_Z_CUTOFF:
                for g in geoms:
                    m.geom_contype[g] = 0
                    m.geom_conaffinity[g] = 0
                parked += 1
            else:
                for g in geoms:
                    contype, conaffinity, _alpha = self._orig_props[g]
                    m.geom_contype[g] = contype
                    m.geom_conaffinity[g] = conaffinity
        return parked

    def _hide(self, body_name: str) -> None:
        m, d = self._scene.model, self._scene.data
        bid = self._body_ids.get(body_name)
        if bid is not None and bid >= 0:
            jnt = int(m.body_jntadr[bid])
            if jnt >= 0 and m.jnt_type[jnt] == mujoco.mjtJoint.mjJNT_FREE:
                qadr = int(m.jnt_qposadr[jnt])
                d.qpos[qadr:qadr + 3] = HIDDEN_POS
        for g in self._body_geoms.get(body_name, ()):
            m.geom_contype[g] = 0
            m.geom_conaffinity[g] = 0
            m.geom_rgba[g, 3] = 0.0


# ============================================================================
# Binding — immutable BHDDL-name <-> body maps
# ============================================================================

@dataclass(frozen=True)
class Binding:
    """The single source of BHDDL-name<->body mappings for one active-variant set."""

    scope: Mapping[str, int]                       # bhddl instance -> body id
    bhddl_to_object: Mapping[str, tuple[str, int]]  # bhddl -> (body name, body id)
    bhddl_to_synset: Mapping[str, str]              # bhddl -> concrete taxonomy synset
    id_to_object: Mapping[int, str]                # body id -> body name
    id_to_synset: Mapping[int, str]                # body id -> concrete taxonomy synset

    @classmethod
    def build(cls, scene: CompiledScene, active: Mapping[str, str], conditions) -> "Binding":
        """Resolve agent->pelvis, floor->world(0), each instance->its active variant body.

        Raises BindingError listing every unresolved task object.
        """
        scope = create_scope(conditions.objects)          # bhddl -> None
        scope.update(CARDINAL_DIRECTION_IDS)
        declared = instance_to_declared_type(conditions)
        obj_mapping = bhddl_to_object_mapping(conditions)
        bhddl_to_object: dict[str, tuple[str, int]] = {}
        bhddl_to_synset: dict[str, str] = {}
        id_to_synset: dict[int, str] = {}
        unresolved: list[str] = []

        for bhddl_name in list(scope.keys()):
            if bhddl_name in CARDINAL_DIRECTION_IDS:
                continue

            _, instance = bhddl_name.rsplit("_", 1)
            category = declared.get(bhddl_name) or bhddl_name.rsplit("_", 1)[0]

            if category == AGENT_SYNSET:
                pid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, ROBOT_ROOT_BODY)
                if pid >= 0:
                    scope[bhddl_name] = pid
                    bhddl_to_object[bhddl_name] = (ROBOT_ROOT_BODY, pid)
                    bhddl_to_synset[bhddl_name] = category
                    id_to_synset[pid] = category
                else:
                    unresolved.append(bhddl_name)
                continue

            if category == FLOOR_SYNSET:
                scope[bhddl_name] = 0
                bhddl_to_object[bhddl_name] = (FLOOR_BODY, 0)
                bhddl_to_synset[bhddl_name] = category
                id_to_synset[0] = category
                continue

            body_name = active.get(bhddl_name)
            if body_name is None:
                om = obj_mapping.get(category) if obj_mapping else None
                if om:
                    body_name = f"{om}_{instance}"
            if body_name is None:
                unresolved.append(bhddl_name)
                continue

            oid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if oid < 0 and "_" in body_name:
                # A scene fixture (sink, counter, shelf) is one body named without the `_k`
                # instance suffix; only task objects are injected per instance.
                base = body_name.rsplit("_", 1)[0]
                oid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, base)
                if oid >= 0:
                    log.info("binding %s: no body %r in the scene, bound to the fixture %r",
                             bhddl_name, body_name, base)
                    body_name = base
            if oid < 0:
                unresolved.append(bhddl_name)
                continue

            scope[bhddl_name] = oid
            bhddl_to_object[bhddl_name] = (body_name, oid)
            suffix = f"_{instance}"
            concrete_body = (
                body_name[:-len(suffix)] if body_name.endswith(suffix) else body_name
            )
            concrete_synset = body_name_to_synset(concrete_body)
            if concrete_synset is not None:
                bhddl_to_synset[bhddl_name] = concrete_synset
                id_to_synset[oid] = concrete_synset

        if unresolved:
            placed = _identify_task_objects(conditions)
            never_placed = sorted(n for n in unresolved if n not in placed)
            missing_body = sorted(n for n in unresolved if n in placed)
            detail = []
            if never_placed:
                detail.append(
                    f"declared in (:objects) but named by no condition, so nothing injected "
                    f"a body for them: {never_placed}. Either use them in :init/:goal (the "
                    f"other tasks put the unused variants in an `or` branch and mark them "
                    f"`absent`), or drop them from (:objects)")
            if missing_body:
                detail.append(
                    f"placed by a condition but absent from the compiled scene: "
                    f"{missing_body}. The asset or its layout entry is missing")
            raise BindingError("unresolved task objects: " + "; ".join(detail))

        id_to_object = {oid: name for name, oid in bhddl_to_object.values()}
        return cls(
            scope=scope,
            bhddl_to_object=bhddl_to_object,
            bhddl_to_synset=bhddl_to_synset,
            id_to_object=id_to_object,
            id_to_synset=id_to_synset,
        )
