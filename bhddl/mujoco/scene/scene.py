"""Scene assembly: one activity name becomes one compiled MuJoCo model.

``assemble_scene(activity)`` is pure: room + sim settings + robot + every object variant,
as one MJCF string, with no compile, no live-model mutation and no RNG.
``CompiledScene.compile(assembled)`` is the ONE MjModel compile and the sole owner of
``(model, data)``; everyone else borrows the scene and writes through its methods.
"""

from __future__ import annotations

import contextlib
import copy
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import mujoco
import logging

import numpy as np

from bhddl.activity import Conditions
from bhddl.errors import BHDDLError
from bhddl.mujoco.scene.appearance import extract as _strip_appearance
from bhddl.mujoco.states.attached import (
    ATTACH_SOLIMP,
    ATTACH_SOLREF,
    MALE_SITE,
    ROWS_PER_CLASS,
    attach_anchor_name,
    attach_config_for_body,
    attach_row_name,
)
from bhddl.utils import (
    ASSET_ROOT,
    find_object_xml_path,
    instance_to_declared_type,
    materialize_xml_defaults,
    prefix_xml_element_names,
    synset_to_body_names,
)
from bhddl.naming import AGENT_SYNSET, FLOOR_SYNSET, ROBOT_ROOT_BODY
from bhddl.mujoco.scene.room import (apply_sleep_choice, apply_solver_choice,
                             apply_tolerance_choice,
                             compose_scene)

log = logging.getLogger("bhddl")

_ASSET_ROOT = ASSET_ROOT                            # single source of truth: bhddl.utils.ASSET_ROOT
_ASSET_ROOT_STR = str(ASSET_ROOT)
ROBOT_G1_DIR = ASSET_ROOT / "g1"

#: Wrist-camera robot variant: unset, "" or "0" is none, "1" the default preset, else a preset name.
WRIST_CAMERA_ENV = "BH_WRIST_CAMERA"
#: The preset BH_WRIST_CAMERA=1 means.
WRIST_CAMERA_DEFAULT = "d405"
#: The robot variant's `<custom><text>` naming its camera preset, carried into the scene.
WRIST_CAMERA_KEY = "bh_wrist_camera"
#: The robot variant's `<custom><text>`, carried into the scene for the renderers.
ROBOT_VARIANT_KEY = "bh_robot_variant"


def wrist_camera_from_env() -> str | None:
    """BH_WRIST_CAMERA as a preset name: "1" is the default preset, "0" or empty is None."""
    cam = os.environ.get(WRIST_CAMERA_ENV, "").strip().lower()
    if cam in ("", "0", "none", "off"):
        return None
    return WRIST_CAMERA_DEFAULT if cam == "1" else cam


def robot_xml_path(activity: str | None = None) -> Path:
    """The G1 MJCF to merge: the BH_WRIST_CAMERA variant when that is set, else the plain robot.
    Every scene uses the same robot; `activity` is accepted so callers need not change."""
    cam = wrist_camera_from_env()
    if not cam:
        return ROBOT_G1_DIR / "g1_29dof_with_twist2_neck.xml"
    return ROBOT_G1_DIR / f"g1_29dof_with_twist2_neck_wrist_{cam}.xml"


def wrist_camera(scene) -> str | None:
    """The wrist camera preset an assembled scene's robot carries, or None.

    Takes an ElementTree root or the xml text, like robot_body_names.
    """
    root = ET.fromstring(scene) if isinstance(scene, str) else scene
    text = root.find(f"custom/text[@name='{WRIST_CAMERA_KEY}']")
    return (text.get("data") or None) if text is not None else None


@contextlib.contextmanager
def robot_as_recorded(recorded_scene_xml, wrist: bool | None = None):
    """Assemble inside this with the robot a recording was made with.

    ``wrist=None`` keeps the recorded preset, True adds D405 cameras when none was recorded,
    False selects the plain robot. An explicit BH_WRIST_CAMERA wins.
    """
    if os.environ.get(WRIST_CAMERA_ENV) is not None:
        yield
        return
    text = str(recorded_scene_xml)
    cam = wrist_camera(text) if text.lstrip().startswith("<") else None
    if wrist is False:
        cam = ""
    elif wrist is True:
        cam = cam or "d405"
    if cam is None:
        yield
        return
    os.environ[WRIST_CAMERA_ENV] = cam
    try:
        yield
    finally:
        os.environ.pop(WRIST_CAMERA_ENV, None)

from bhddl.mujoco.scene.constants import HIDDEN_POS, HIDDEN_Z_CUTOFF   # re-exported: callers import them from here


class SceneAssemblyError(BHDDLError, RuntimeError):
    """Raised when a task object cannot be resolved to any loadable body/XML."""


# ============================================================================
# Step 1 — pure scene assembly
# ============================================================================

@dataclass(frozen=True)
class AssembledScene:
    """The output of assembly: a final MJCF string plus the metadata later stages need.

    ``variants`` maps each BHDDL instance to every variant body injected for it (all parked at
    HIDDEN_POS); which one is active is decided at runtime by ``VariantSwitch``.
    """

    xml: str
    activity: str
    variants: Mapping[str, tuple[str, ...]]
    task_objects: frozenset[str]
    scene_bodies: frozenset[str]     # top-level body names present before variant injection
    # Defaulted fields must stay last.
    robot_bodies: frozenset[str] = frozenset()   # every link of the merged robot
    #: BHDDL instance groups that must draw the SAME variant (the `alike` atoms in :init).
    linked_slots: tuple[tuple[str, ...], ...] = ()
    #: Pairs constrained by `(not (alike a b))` in :init.
    distinct_slots: tuple[tuple[str, str], ...] = ()


def assemble_scene(activity: str, conditions: "Conditions | None" = None) -> AssembledScene:
    """activity name -> final MJCF (deterministic: same input -> same xml).

    Room + sim settings, then the robot and every object variant parked at HIDDEN_POS,
    then absolute mesh/texture paths. `conditions` defaults to the task's problem 0. The
    `(lighting ...)` / `(textures ...)` atoms are the scene's to consume: they are taken out
    of `conditions.init_conditions` here (idempotent), and `TaskEvaluator` never compiles them.
    """
    if not _ASSET_ROOT.is_dir():
        raise SceneAssemblyError(
            f"asset root {_ASSET_ROOT_STR} is not a directory; check out the assets there or "
            f"point BHDDL_ASSET_ROOT at them")
    conditions = conditions or Conditions(activity, 0, "mujoco")
    # Appearance atoms are not placements: strip them before anything reads :init (idempotent).
    _strip_appearance(conditions)
    task_objects = _identify_task_objects(conditions)          # computed once, reused below
    root = ET.fromstring(compose_scene(activity))
    _enable_missing_body_inertia_inference(root)
    variants, scene_bodies = _inject_objects(root, conditions, task_objects)
    _emit_attach_couplings(root, conditions, variants)
    apply_solver_choice(root)      # after _merge_robot: the robot brings its own <option>
    apply_tolerance_choice(root)   # same reason, same element
    apply_sleep_choice(root)       # same reason, same element
    _absolutify_mesh_paths(root)
    xml = ET.tostring(root, encoding="unicode")
    return AssembledScene(
        xml=xml,
        activity=activity,
        variants={k: tuple(v) for k, v in variants.items()},
        task_objects=frozenset(task_objects),
        scene_bodies=frozenset(scene_bodies),
        robot_bodies=robot_body_names(root),
        linked_slots=_linked_slots(conditions),
        distinct_slots=_linked_slots(conditions, distinct=True),
    )


def _enable_missing_body_inertia_inference(root: ET.Element) -> None:
    """Set <compiler inertiafromgeom="auto">: asset bodies without <inertial> are weighed from geoms.

    An explicit <inertial> always wins; "false" would fail assets whose mass is a geom density.
    """
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("inertiafromgeom", "auto")
    else:
        root.insert(0, ET.Element("compiler", {"inertiafromgeom": "auto"}))


#: Logical heads that carry subexpressions rather than object arguments.
_CONNECTIVES = frozenset({"and", "or", "not", "imply", "seq"})
#: Quantifiers put a binder before their subexpression; only the last element is a condition.
_QUANTIFIERS = frozenset({"forall", "exists", "forn", "forpairs", "fornpairs"})


def _identify_task_objects(conditions: Conditions) -> set[str]:
    """BHDDL instance names placed by the init conditions.

    Recurses through logical structure, so a branched init contributes the objects of EVERY
    branch: assembly runs once, while which branch is sampled is decided per episode.
    """
    task_objects: set[str] = set()

    def visit(condition) -> None:
        if not condition or not isinstance(condition[0], str):
            return
        head = condition[0]
        if head in _CONNECTIVES:
            for child in condition[1:]:
                visit(child)
            return
        if head in _QUANTIFIERS:
            visit(condition[-1])
            return
        # atomic predicate: (pred [sub_predicate] obj1 [obj2]) -> obj1 is the placed object
        obj_name = condition[2] if isinstance(condition[1], list) else condition[1]
        task_objects.add(obj_name)

    for condition in conditions.init_conditions:
        visit(condition)
    return task_objects


def _linked_slots(conditions: Conditions, *, distinct=False) -> tuple[tuple[str, ...], ...]:
    """Instance groups the init's `alike` atoms tie together, as sorted tuples (`distinct`: pairs).

    Union-find over the pairs, read from the WHOLE tree including unsampled `or` branches:
    assembly runs once and cannot know which branch an episode will draw.
    """
    parent: dict[str, str] = {}
    unequal = set()

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    def visit(condition, negated=False):
        if not condition or not isinstance(condition[0], str):
            return
        head = condition[0]
        if head == "not":
            visit(condition[1], not negated)
            return
        if head in _CONNECTIVES:
            for child in condition[1:]:
                visit(child, negated)
            return
        if head in _QUANTIFIERS:
            visit(condition[-1], negated)
            return
        if head != "alike":
            return
        args = condition[2:] if isinstance(condition[1], list) else condition[1:]
        if len(args) == 2:
            a, b = str(args[0]), str(args[1])
            if negated:
                unequal.add(tuple(sorted((a, b))))
            else:
                union(a, b)

    for condition in conditions.init_conditions:
        visit(condition)
    if distinct:
        return tuple(sorted(unequal))
    groups: dict[str, list[str]] = {}
    for name in parent:
        groups.setdefault(find(name), []).append(name)
    return tuple(tuple(sorted(g)) for g in sorted(groups.values()) if len(g) > 1)


def _attach_atoms(conditions: Conditions) -> tuple[tuple[str, str], ...]:
    """(part instance, mount instance) pairs from every attach atom, :init AND :goal.

    Goal atoms count too: a goal-side attach toggles rows that must exist at the one compile.
    Read from every `or` branch; inactive rows are inert.
    """
    atoms: set[tuple[str, str]] = set()

    def visit(condition):
        if not condition or not isinstance(condition[0], str):
            return
        head = condition[0]
        if head in _CONNECTIVES:
            for child in condition[1:]:
                visit(child)
            return
        if head in _QUANTIFIERS:
            visit(condition[-1])
            return
        if head != "attached":
            return
        args = [a for a in condition[1:] if not isinstance(a, list)]
        if len(args) != 2:
            raise SceneAssemblyError(f"attached takes (attached part mount), got {condition}")
        atoms.add((str(args[0]), str(args[1])))

    for condition in conditions.init_conditions:
        visit(condition)
    for condition in conditions.goal_conditions:
        visit(condition)
    return tuple(sorted(atoms))


def _attach_instance_bodies(root, bhddl_name, declared_type, variants):
    """Scene bodies a BHDDL instance can resolve to: its injected variants, or — for an
    instance only ever named as a second argument (a pre-placed mount is never a task
    object) — the layout bodies matching `{body}_{instance}`."""
    if bhddl_name in variants:
        return tuple(variants[bhddl_name])
    category = declared_type.get(bhddl_name) or bhddl_name.rsplit("_", 1)[0]
    _, instance = bhddl_name.rsplit("_", 1)
    worldbody = root.find("worldbody")
    present = {b.get("name") for b in worldbody.iter("body")} if worldbody is not None else set()
    bodies = tuple(f"{body}_{instance}" for body in synset_to_body_names(category)
                   if f"{body}_{instance}" in present)
    if not bodies:
        raise SceneAssemblyError(
            f"attach names {bhddl_name!r} (type {category!r}) but no scene body matches "
            f"it — nothing to couple")
    return bodies


def _attach_site_frames(root, body_name):
    """{socket stem: (containing body element, pos, unit quat)} for the instance's
    `attach_N` sites. Read from the assembled tree, where injection has already
    prefixed the names (`attach_1` -> `water_jug_1_attach_1`)."""
    worldbody = root.find("worldbody")
    body = _find_body_recursive(worldbody, body_name) if worldbody is not None else None
    if body is None:
        raise SceneAssemblyError(f"attach: no body {body_name!r} in the assembled scene")
    prefix = f"{body_name}_attach_"
    out = {}
    for holder in body.iter("body"):     # iter() yields the root body itself first
        for site in holder.findall("site"):
            name = site.get("name") or ""
            if not name.startswith(prefix) or not name[len(prefix):].isdigit():
                continue
            pos = np.array([float(x) for x in site.get("pos", "0 0 0").split()])
            quat = np.array([float(x) for x in site.get("quat", "1 0 0 0").split()])
            quat = quat / np.linalg.norm(quat)
            out[f"attach_{name[len(prefix):]}"] = (holder, pos, quat)
    return out


def _quat_rotate(quat, vec):
    res = np.zeros(3)
    mujoco.mju_rotVecQuat(res, np.asarray(vec, dtype=float), np.asarray(quat, dtype=float))
    return res


def _append_anchor_sites(holder, prefixed_site, pos, quat, span, count):
    """Inject the class's derived anchors as named sites beside the authored frame.

    Site-declared, because `<connect body1 body2 anchor>` bakes anchor2 from qpos0, where
    nothing is at its mated pose. Anchors are origin + i*span*z_hat of the authored frame.
    """
    existing = {s.get("name") for s in holder.findall("site")}
    z_axis = _quat_rotate(quat, (0.0, 0.0, 1.0))
    for i in range(count):
        name = attach_anchor_name(prefixed_site, i)
        if name in existing:
            continue
        p = pos + i * span * z_axis
        ET.SubElement(holder, "site", name=name,
                      pos=f"{p[0]:.8f} {p[1]:.8f} {p[2]:.8f}",
                      size="0.004", type="sphere", group="2", rgba="0 0 0 0")


def _weld_relpose(male_frame, female_frame):
    """body2-in-body1 pose of the authored mate, S_male * S_female^-1: the weld relpose convention."""
    _, p_m, q_m = male_frame[0], male_frame[1], male_frame[2]
    _, p_f, q_f = female_frame[0], female_frame[1], female_frame[2]
    q_f_inv = np.zeros(4)
    mujoco.mju_negQuat(q_f_inv, q_f)
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, q_m, q_f_inv)
    p = p_m - _quat_rotate(q, p_f)
    return " ".join(f"{v:.8f}" for v in list(p) + list(q))


def _emit_attach_couplings(root, conditions: Conditions, variants) -> None:
    """Emit each attach atom's inert `<equality>` rows and anchor sites; no attach atoms, no change.

    Per (atom, socket, variant pair): rigid = 1 weld at the authored mated pose; axial = 2 site
    connects on the mating axis (plus a heading weld when `lock_heading`); pivot = 1 connect.
    """
    atoms = _attach_atoms(conditions)
    if not atoms:
        return
    declared_type = instance_to_declared_type(conditions)
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")

    for part_name, mount_name in atoms:
        for female_body in _attach_instance_bodies(root, mount_name, declared_type, variants):
            cfg = attach_config_for_body(female_body)
            if cfg is None or cfg.role != "female":
                raise SceneAssemblyError(
                    f"attach mount {mount_name!r} ({female_body}): its synset declares "
                    f"no female states.attach in prop_param_annots/attach.yaml")
            sockets = _attach_site_frames(root, female_body)
            if not sockets:
                raise SceneAssemblyError(
                    f"attach mount {mount_name!r} ({female_body}) authors no attach_N "
                    f"socket site — this asset cannot be fastened to")
            for male_body in _attach_instance_bodies(root, part_name, declared_type, variants):
                mcfg = attach_config_for_body(male_body)
                if mcfg is None or mcfg.role != "male":
                    raise SceneAssemblyError(
                        f"attach part {part_name!r} ({male_body}): its synset declares "
                        f"no male states.attach in prop_param_annots/attach.yaml")
                male_sites = _attach_site_frames(root, male_body)
                if MALE_SITE not in male_sites:
                    raise SceneAssemblyError(
                        f"attach part {part_name!r} ({male_body}) authors no "
                        f"{male_body}_{MALE_SITE} site — the mating frame is missing")
                m_holder, m_pos, m_quat = male_sites[MALE_SITE]
                rows = ROWS_PER_CLASS[cfg.cls]
                if cfg.cls in ("axial", "pivot"):
                    _append_anchor_sites(m_holder, f"{male_body}_{MALE_SITE}",
                                         m_pos, m_quat, cfg.span_m, rows)
                for socket in sorted(sockets):
                    f_holder, f_pos, f_quat = sockets[socket]
                    if cfg.cls == "rigid":
                        for holder, body in ((m_holder, male_body), (f_holder, female_body)):
                            if holder.get("name") != body:
                                raise SceneAssemblyError(
                                    f"attach rigid: site on {body!r} lives in nested body "
                                    f"{holder.get('name')!r}; the weld relpose is composed "
                                    f"in the ROOT frame — author the site on the root")
                        ET.SubElement(
                            equality, "weld",
                            name=attach_row_name(male_body, female_body, socket, 0),
                            body1=male_body, body2=female_body,
                            relpose=_weld_relpose((m_holder, m_pos, m_quat),
                                                  (f_holder, f_pos, f_quat)),
                            active="false", solref=ATTACH_SOLREF, solimp=ATTACH_SOLIMP)
                        continue
                    _append_anchor_sites(f_holder, f"{female_body}_{socket}",
                                         f_pos, f_quat, cfg.span_m, rows)
                    for i in range(rows):
                        ET.SubElement(
                            equality, "connect",
                            name=attach_row_name(male_body, female_body, socket, i),
                            site1=attach_anchor_name(f"{male_body}_{MALE_SITE}", i),
                            site2=attach_anchor_name(f"{female_body}_{socket}", i),
                            active="false", solref=ATTACH_SOLREF, solimp=ATTACH_SOLIMP)
                    if cfg.lock_heading:
                        # Placeholder relpose: AttachManager._capture_heading overwrites it.
                        ET.SubElement(
                            equality, "weld",
                            name=attach_row_name(male_body, female_body, socket, rows),
                            body1=male_body, body2=female_body,
                            relpose=_weld_relpose((m_holder, m_pos, m_quat),
                                                  (f_holder, f_pos, f_quat)),
                            active="false", solref=ATTACH_SOLREF, solimp=ATTACH_SOLIMP)


def _inject_objects(
    root: ET.Element, conditions: Conditions, task_objects: set[str]
) -> tuple[dict[str, list[str]], set[str]]:
    """Merge the robot and inject every leaf variant, parked on the hidden grid.

    Returns (variants_by_bhddl_name, scene_bodies_present_before_injection).
    """
    declared_type = instance_to_declared_type(conditions)
    hidden_slot = 0                     # grid index for the parked-variant layout, below

    worldbody = root.find("worldbody")
    asset = root.find("asset")
    if worldbody is None:
        raise SceneAssemblyError("assembled scene has no <worldbody>")
    if asset is None:
        asset = ET.SubElement(root, "asset")

    scene_bodies = {b.get("name") for b in worldbody.findall("body") if b.get("name")}
    existing_bodies = set(scene_bodies)
    robot_already_loaded = (
        root.find(f'.//body[@name="{ROBOT_ROOT_BODY}"]') is not None
        or root.find("actuator") is not None
    )

    variants: dict[str, list[str]] = {}
    # Built once and kept up to date incrementally.
    existing_asset_keys = {(e.tag, e.get("name")) for e in asset if e.get("name")}
    # Sorted: set order depends on PYTHONHASHSEED, and the injected body order must not.
    for bhddl_name in sorted(task_objects):
        _, instance = bhddl_name.rsplit("_", 1)
        category = declared_type.get(bhddl_name)
        if category is None:
            category, _ = bhddl_name.rsplit("_", 1)

        if category == FLOOR_SYNSET:
            continue

        if category == AGENT_SYNSET:
            if robot_already_loaded:
                continue
            _merge_task_robot(root, conditions)
            robot_already_loaded = True
            continue

        # direct body, else the sorted leaf variants; raises TranslationError on unknown/empty
        all_body_names = list(synset_to_body_names(category))

        variants_for_bhddl: list[str] = []
        for object_name in all_body_names:
            instance_name = f"{object_name}_{instance}"
            if instance_name in existing_bodies:
                variants_for_bhddl.append(instance_name)
                continue
            _inject_variant(root, worldbody, asset, existing_asset_keys,
                            bhddl_name, object_name, instance_name, hidden_slot)
            hidden_slot += 1
            existing_bodies.add(instance_name)
            variants_for_bhddl.append(instance_name)

        if not variants_for_bhddl:
            raise SceneAssemblyError(
                f"task object '{bhddl_name}' (type '{category}') resolved to no scene body "
                f"and no loadable variant"
            )
        variants[bhddl_name] = variants_for_bhddl

    return variants, scene_bodies


def _merge_task_robot(root: ET.Element, conditions: Conditions) -> None:
    """Merge the activity's robot XML into the scene; raises when the file is missing."""
    robot_path = robot_xml_path(conditions.activity)
    if not robot_path.exists():
        raise SceneAssemblyError(
            f"Robot XML not found: {robot_path}"
            + (f" ({WRIST_CAMERA_ENV}={os.environ[WRIST_CAMERA_ENV]!r} asks for a robot "
               f"variant the asset checkout does not have)" if wrist_camera_from_env() else ""))
    _merge_robot(root, str(robot_path))


def _inject_variant(root: ET.Element, worldbody: ET.Element, asset: ET.Element,
                    existing_asset_keys: set, bhddl_name: str, object_name: str,
                    instance_name: str, hidden_slot: int) -> None:
    """Add one variant's assets, defaults, parked body, contacts and equalities to the scene."""
    object_xml_path = find_object_xml_path(object_name)
    if object_xml_path is None:
        raise SceneAssemblyError(
            f"task object '{bhddl_name}' variant '{object_name}': no XML asset found "
            f"(unknown body or missing file) — refusing to silently drop the variant")
    (obj_asset, obj_body, obj_default, root_sites, obj_contact,
     obj_equality) = _parse_object_xml(object_xml_path)

    if obj_asset is not None:
        for elem in obj_asset:
            # Keyed by (tag, name): a vendor texture and its material may share a name.
            key = (elem.tag, elem.get("name"))
            if key not in existing_asset_keys:
                asset.append(copy.deepcopy(elem))
                existing_asset_keys.add(key)

    renamed_classes = _inject_defaults(root, obj_default, instance_name)
    _inject_parked_body(worldbody, obj_body, root_sites, instance_name, hidden_slot, renamed_classes)

    if obj_contact is not None:
        _inject_object_contacts(root, obj_contact, obj_body, instance_name)
    if obj_equality is not None:
        _inject_object_equality(root, obj_equality, obj_body, instance_name)


def _inject_defaults(root: ET.Element, obj_default, instance_name: str) -> dict[str, str]:
    """Add the asset's default classes under a per-instance namespace; returns old -> new class names."""
    renamed_classes: dict[str, str] = {}
    if obj_default is not None:
        default_copy = copy.deepcopy(obj_default)
        renamed_classes = _namespace_default_classes(default_copy, instance_name)
        scene_default = root.find("default")
        if scene_default is None:
            scene_default = ET.Element("default")
            root.insert(0, scene_default)
        for child in default_copy:
            scene_default.append(child)
    return renamed_classes


def _inject_parked_body(worldbody: ET.Element, obj_body: ET.Element, root_sites,
                        instance_name: str, hidden_slot: int, renamed_classes: dict[str, str]) -> None:
    """Append the variant's root body under `instance_name`, parked on the hidden grid."""
    # Parked on a 2 m grid rather than one point, so variants do not interpenetrate before
    # the runtime hider turns their collision off; widen the pitch for assets over 1 m radius.
    hx = HIDDEN_POS[0] + 2.0 * (hidden_slot % 16)
    hy = HIDDEN_POS[1] + 2.0 * (hidden_slot // 16)
    # Every root-body attribute carries over (gravcomp, childclass, ...); the scene owns name and pos.
    new_body = ET.SubElement(worldbody, "body", **obj_body.attrib)
    new_body.set("name", instance_name)
    new_body.set("pos", f"{hx} {hy} {HIDDEN_POS[2]}")
    new_body.set("quat", obj_body.get("quat", "1 0 0 0"))
    for child in obj_body:
        child_copy = copy.deepcopy(child)
        prefix_xml_element_names(child_copy, instance_name)
        if renamed_classes:
            _retarget_classes(child_copy, renamed_classes)
        new_body.append(child_copy)
    if renamed_classes:
        _retarget_classes(new_body, renamed_classes, self_only=True)
    for site in root_sites:
        site_copy = copy.deepcopy(site)
        prefix_xml_element_names(site_copy, instance_name)
        new_body.append(site_copy)


#: <contact> children and the attributes that name elements; any other child raises.
_CONTACT_REFS = {"exclude": ("body1", "body2"), "pair": ("geom1", "geom2")}

#: Same for <equality>; a stitched-flex cloth keeps its seam `connect` rows here.
# connect/weld may name two sites instead of two bodies.
_EQUALITY_REFS = {"connect": ("body1", "body2", "site1", "site2"),
                  "weld": ("body1", "body2", "site1", "site2"),
                  "joint": ("joint1", "joint2"), "tendon": ("tendon1", "tendon2")}


def _inject_object_contacts(
    root: ET.Element, obj_contact: ET.Element, obj_body: ET.Element, instance_name: str
) -> None:
    """Copy an object's <contact> into the scene, retargeted at its injected names.

    prefix_xml_element_names only renames `name` attributes; the refs in <contact> are mapped here.
    """
    renamed = {obj_body.get("name"): instance_name}
    for element in obj_body.iter():
        name = element.get("name")
        if name and element is not obj_body:
            renamed[name] = f"{instance_name}_{name}"

    scene_contact = root.find("contact")
    if scene_contact is None:
        scene_contact = ET.SubElement(root, "contact")

    for child in obj_contact:
        attrs = _CONTACT_REFS.get(child.tag)
        if attrs is None:
            raise SceneAssemblyError(
                f"{instance_name}: <contact><{child.tag}> is not a form this can retarget "
                f"({', '.join(sorted(_CONTACT_REFS))})")
        copied = copy.deepcopy(child)
        for attr in attrs:
            ref = copied.get(attr)
            if ref not in renamed:
                raise SceneAssemblyError(
                    f"{instance_name}: <contact><{child.tag} {attr}=\"{ref}\"> names nothing "
                    f"in the asset it was authored in")
            copied.set(attr, renamed[ref])
        scene_contact.append(copied)


def _inject_object_equality(
    root: ET.Element, obj_equality: ET.Element, obj_body: ET.Element, instance_name: str
) -> None:
    """Copy an object's <equality> into the scene, retargeted like its <contact>."""
    renamed = {obj_body.get("name"): instance_name}
    for element in obj_body.iter():
        name = element.get("name")
        if name and element is not obj_body:
            renamed[name] = f"{instance_name}_{name}"

    # Flexcomp vertex bodies exist only after compilation and keep their authored names.
    flex_names = tuple(f"{e.get('name')}_" for e in obj_body.iter("flexcomp")
                       if e.get("name"))

    scene_eq = root.find("equality")
    if scene_eq is None:
        scene_eq = ET.SubElement(root, "equality")

    for child in obj_equality:
        attrs = _EQUALITY_REFS.get(child.tag)
        if attrs is None:
            raise SceneAssemblyError(
                f"{instance_name}: <equality><{child.tag}> is not a form this can retarget "
                f"({', '.join(sorted(_EQUALITY_REFS))})")
        copied = copy.deepcopy(child)
        if copied.get("name"):
            copied.set("name", f"{instance_name}_{copied.get('name')}")
        for attr in attrs:
            ref = copied.get(attr)
            if ref is None:
                continue
            if ref in renamed:
                copied.set(attr, renamed[ref])
            elif ref.startswith(flex_names):
                pass                      # compiler-generated: keeps its authored name
            else:
                raise SceneAssemblyError(
                    f"{instance_name}: <equality><{child.tag} {attr}=\"{ref}\"> names "
                    f"nothing in the asset it was authored in (nor any flexcomp there)")
        scene_eq.append(copied)


def _find_body_recursive(worldbody: ET.Element, body_name: str):
    return next(
        (body for body in worldbody.iter("body") if body.get("name") == body_name),
        None,
    )


def _parse_object_xml(object_xml_path: str):
    """(asset, root body, <default>, model-frame sites, <contact>, <equality>) from an object MJCF.

    Raises SceneAssemblyError on a parse error or a missing <worldbody>/<body>. <contact> and
    <equality> come along (self-exclusions, cloth seams); <default> is namespaced per instance.
    """
    try:
        obj_root = ET.parse(object_xml_path).getroot()
    except ET.ParseError as e:
        raise SceneAssemblyError(f"XML parse error in {object_xml_path}: {e}") from e
    source_body = obj_root.find("worldbody/body")
    if source_body is None:
        raise SceneAssemblyError(f"{object_xml_path}: no <worldbody>/<body> element")
    obj_body = materialize_xml_defaults(obj_root, copy.deepcopy(source_body))
    worldbody = obj_root.find("worldbody")
    root_sites = tuple(
        materialize_xml_defaults(obj_root, copy.deepcopy(site))
        for site in worldbody.findall("site")
    )
    source_asset = obj_root.find("asset")
    obj_asset = copy.deepcopy(source_asset) if source_asset is not None else None
    if obj_asset is not None:
        source_dir = os.path.dirname(os.path.abspath(object_xml_path))
        for element in obj_asset.iter():
            file_path = element.get("file")
            if not file_path or os.path.isabs(file_path):
                continue
            repository_path = _make_path_absolute(file_path)
            element.set(
                "file",
                repository_path
                if os.path.isabs(repository_path)
                else os.path.normpath(os.path.join(source_dir, file_path)),
            )
    return (obj_asset, obj_body, obj_root.find("default"), root_sites,
            obj_root.find("contact"), obj_root.find("equality"))


def _namespace_default_classes(default_elem: ET.Element, prefix: str) -> dict[str, str]:
    """Rename every class in a <default> tree to `<prefix>_<class>`, in place.

    Class names are one global namespace per model, so two instances of one asset — or one
    asset and the robot — cannot both define "collision". Returns old -> new so the caller
    can retarget the `class=`/`childclass=` attributes that referred to them.
    """
    renamed: dict[str, str] = {}

    def walk(elem: ET.Element) -> None:
        old = elem.get("class")
        if old:
            renamed[old] = f"{prefix}_{old}"
            elem.set("class", renamed[old])
        for child in elem:
            if child.tag == "default":
                walk(child)

    for child in default_elem:
        if child.tag == "default":
            walk(child)
    return renamed


def _retarget_classes(elem: ET.Element, renamed: dict[str, str], self_only: bool = False) -> None:
    """Point `class=` / `childclass=` at the renamed classes, recursively.

    `childclass` matters as much as `class`: it is how a body hands a default down to
    everything beneath it, so missing it would leave a whole subtree bound to whatever
    class of that name the merged scene happens to have.
    """
    for attr in ("class", "childclass"):
        old = elem.get(attr)
        if old in renamed:
            elem.set(attr, renamed[old])
    if self_only:
        return
    for child in elem:
        _retarget_classes(child, renamed)


ROBOT_BODIES_KEY = "bh_robot_bodies"


def robot_body_names(scene) -> frozenset[str]:
    """Which bodies in an assembled scene belong to the robot.

    Accepts an AssembledScene, an ElementTree root, or a path/XML string. A scene without the
    marker falls back to a tree-shape guess, with a warning.
    """
    if hasattr(scene, "robot_bodies") and scene.robot_bodies:
        return frozenset(scene.robot_bodies)

    root = scene
    if hasattr(scene, "xml"):
        root = ET.fromstring(scene.xml)
    elif isinstance(scene, str):
        root = (ET.parse(scene).getroot() if os.path.exists(scene)
                else ET.fromstring(scene))

    text = root.find(f"custom/text[@name='{ROBOT_BODIES_KEY}']")
    if text is not None and text.get("data"):
        return frozenset(text.get("data").split(","))

    world = root.find("worldbody")
    if world is None:
        return frozenset()
    legacy: set[str] = set()
    for b in world.findall("body"):
        if b.find("body") is not None and (
                b.find("freejoint") is not None
                or any(j.get("type") == "free" for j in b.findall("joint"))):
            legacy.update(x.get("name") for x in b.iter("body") if x.get("name"))
    if legacy:
        log.warning("scene has no %s marker; guessing the robot from tree shape (%d bodies). "
                    "Re-assemble to get the marker; the guess also catches task objects "
                    "built with a sub-part.", ROBOT_BODIES_KEY, len(legacy))
    return frozenset(legacy)


def _record_robot_bodies(scene_root: ET.Element, body_names) -> None:
    """Write the robot's body names into the scene as a `<custom><text>` entry.

    Assembly is the only stage that knows which bodies are the robot; `<custom><text>` survives
    compilation and a plain ElementTree parse, so the renderers can read it too.
    """
    if not body_names:
        return
    custom = scene_root.find("custom")
    if custom is None:
        custom = ET.SubElement(scene_root, "custom")
    for text in custom.findall("text"):
        if text.get("name") == ROBOT_BODIES_KEY:
            custom.remove(text)
    ET.SubElement(custom, "text", name=ROBOT_BODIES_KEY,
                  data=",".join(sorted(body_names)))


ROBOT_DEFAULT_CLASS = "bh_robot"


def _confine_default_to_class(default_elem: ET.Element, class_name: str) -> str | None:
    """Move a ``<default>``'s classless settings into a named class; the name if anything moved.

    A classless ``<default>`` is MuJoCo's global default and would apply to every element in the
    merged model; confined to a class asked for by ``childclass`` it stays on the robot's subtree.
    """
    loose = [child for child in default_elem if child.tag != "default"]
    if not loose:
        return None
    holder = ET.SubElement(default_elem, "default", {"class": class_name})
    for child in loose:
        default_elem.remove(child)
        holder.append(child)
    return class_name


def _merge_robot(scene_root: ET.Element, robot_xml_path: str) -> None:
    """Merge the robot XML into the scene tree, robot bodies first: its free joint lands at qpos[0:7]."""
    robot_root = ET.parse(robot_xml_path).getroot()
    robot_dir = os.path.dirname(robot_xml_path)
    meshdir = os.path.join(robot_dir, "meshes")
    compiler = robot_root.find("compiler")
    if compiler is not None and compiler.get("meshdir"):
        meshdir = os.path.join(robot_dir, compiler.get("meshdir"))
    texturedir = robot_dir
    if compiler is not None and compiler.get("texturedir"):
        texturedir = os.path.join(robot_dir, compiler.get("texturedir"))

    scene_worldbody = scene_root.find("worldbody")
    if scene_worldbody is None:
        scene_worldbody = ET.SubElement(scene_root, "worldbody")
    scene_asset = scene_root.find("asset")
    if scene_asset is None:
        scene_asset = ET.SubElement(scene_root, "asset")

    insert_idx = 0
    for tag in ("compiler", "option"):
        elem = robot_root.find(tag)
        if elem is not None:
            scene_root.insert(insert_idx, copy.deepcopy(elem))
            insert_idx += 1
    robot_childclass = None
    for default_elem in robot_root.findall("default"):
        copied = copy.deepcopy(default_elem)
        robot_childclass = _confine_default_to_class(copied, ROBOT_DEFAULT_CLASS) or robot_childclass
        scene_root.insert(insert_idx, copied)
        insert_idx += 1

    robot_asset = robot_root.find("asset")
    if robot_asset is not None:
        for child in robot_asset:
            child_copy = copy.deepcopy(child)
            if child_copy.tag == "mesh":
                file_attr = child_copy.get("file")
                if file_attr and not os.path.isabs(file_attr):
                    child_copy.set("file", os.path.normpath(os.path.join(meshdir, file_attr)))
            elif child_copy.tag == "texture":
                # Relative to the ROBOT's texturedir, which the scene does not share.
                file_attr = child_copy.get("file")
                if file_attr and not os.path.isabs(file_attr):
                    child_copy.set("file", os.path.normpath(os.path.join(texturedir, file_attr)))
            scene_asset.append(child_copy)

    robot_worldbody = robot_root.find("worldbody")
    robot_bodies: set[str] = set()
    if robot_worldbody is not None:
        insert_idx = 0
        for child in robot_worldbody:
            child_copy = copy.deepcopy(child)
            # Every body in the subtree: a consumer may be holding any link.
            for b in child_copy.iter("body"):
                if b.get("name"):
                    robot_bodies.add(b.get("name"))
            if child_copy.tag == "body" and child_copy.get("name"):
                robot_bodies.add(child_copy.get("name"))
            # The robot's classless defaults now live in a class; childclass covers the subtree.
            if (robot_childclass and child_copy.tag == "body"
                    and not child_copy.get("childclass")):
                child_copy.set("childclass", robot_childclass)
            scene_worldbody.insert(insert_idx, child_copy)
            insert_idx += 1
    _record_robot_bodies(scene_root, robot_bodies)

    for key in (WRIST_CAMERA_KEY, ROBOT_VARIANT_KEY):
        text = robot_root.find(f"custom/text[@name='{key}']")
        if text is not None:
            custom = scene_root.find("custom")
            if custom is None:
                custom = ET.SubElement(scene_root, "custom")
            custom.append(copy.deepcopy(text))

    for tag in ("actuator", "sensor", "keyframe", "contact", "equality", "tendon"):
        elem = robot_root.find(tag)
        if elem is not None:
            scene_root.append(copy.deepcopy(elem))


def _make_path_absolute(file_path: str | None) -> str | None:
    """Resolve an asset-relative `file=` path (objects/...) under ASSET_ROOT."""
    if not file_path or os.path.isabs(file_path):
        return file_path
    file_path = file_path.strip()
    if file_path.startswith("../"):
        file_path = file_path[3:]
    if file_path.startswith(("objects/", "objects_old/")):
        return os.path.normpath(os.path.join(_ASSET_ROOT_STR, file_path))
    return file_path


def _absolutify_mesh_paths(root: ET.Element) -> None:
    """Fix mesh/texture file paths to absolute."""
    for tag in ("mesh", "texture"):
        for elem in root.findall(f".//{tag}"):
            file_attr = elem.get("file")
            if file_attr:
                elem.set("file", _make_path_absolute(file_attr))


def make_portable_xml(xml: str, output_dir: Path | None) -> str:
    """Resolve every asset path so the xml can leave this process.

    `output_dir` set: paths relative to that directory. None: absolute paths, self-contained.
    """
    root = ET.fromstring(xml)
    output_dir = Path(output_dir) if output_dir is not None else None
    for compiler in root.findall(".//compiler"):
        if compiler.get("meshdir") is not None:
            compiler.set("meshdir", ".")
        if compiler.get("texturedir") is not None:
            compiler.set("texturedir", ".")
    marker = "/assets/"
    for elem in root.findall(".//*[@file]"):
        file_path = elem.get("file")
        if not file_path:
            continue
        normalized = file_path.strip().replace("\\", "/")
        asset_path = None
        if os.path.isabs(normalized) and marker in normalized:
            asset_path = _ASSET_ROOT / normalized.split(marker, 1)[1]
        elif not os.path.isabs(normalized):
            if normalized.startswith(("objects/", "g1/", "twist2_neck/", "objects_old/")):
                asset_path = _ASSET_ROOT / normalized
            elif elem.tag == "mesh":
                candidate = (_ASSET_ROOT / "g1" / "meshes" / normalized).resolve()
                if candidate.exists():
                    asset_path = candidate
        if asset_path is not None:
            elem.set("file", str(asset_path) if output_dir is None
                     else os.path.relpath(asset_path, output_dir).replace(os.sep, "/"))
    return ET.tostring(root, encoding="unicode")


# ============================================================================
# Step 2 — the single compile & single owner
# ============================================================================

@dataclass(frozen=True)
class RobotLayout:
    """Robot free-joint layout, verified at compile: the pelvis free joint sits at qpos[0:7]."""

    nq: int
    nv: int
    root_qpos: slice      # slice(0, 7)
    root_qvel: slice      # slice(0, 6)

    @classmethod
    def verify(cls, model: mujoco.MjModel) -> "RobotLayout":
        pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ROBOT_ROOT_BODY)
        if pelvis < 0:
            raise SceneAssemblyError(f"compiled model has no {ROBOT_ROOT_BODY!r} body")
        jntadr = int(model.body_jntadr[pelvis])
        if jntadr < 0 or model.jnt_type[jntadr] != mujoco.mjtJoint.mjJNT_FREE:
            raise SceneAssemblyError("pelvis has no free joint")
        qadr = int(model.jnt_qposadr[jntadr])
        if qadr != 0:
            raise SceneAssemblyError(f"pelvis free joint qposadr={qadr}, expected 0")
        return cls(nq=int(model.nq), nv=int(model.nv),
                   root_qpos=slice(0, 7), root_qvel=slice(0, 6))


@dataclass(frozen=True)
class ObjState:
    pos: "any"
    quat: "any"
    lin_vel: "any"
    ang_vel: "any"


@dataclass(frozen=True)
class Penetration:
    """One interpenetrating geom pair found by ``CompiledScene.find_penetrations``."""

    geom1: str
    geom2: str
    body1: str          # root body of geom1's kinematic tree ('pelvis', 'coke_can_1', 'world', ...)
    body2: str
    depth: float        # metres of overlap (positive)

    def __str__(self) -> str:
        return f"{self.body1}/{self.geom1} <-> {self.body2}/{self.geom2} by {self.depth * 1000:.1f} mm"


class JointedPartError(ValueError):
    """`write_part_pose` was handed a body that has a joint (distinct from a malformed pose)."""


class CompiledScene:
    """THE compile + THE owner of (model, data). Reassignment is not offered by design."""

    def __init__(self, model, data, xml, assembled, robot):
        self._model = model
        #: Authored geom sizes for the liquid effect bodies, snapshotted on first ask.
        self._effect_shapes = None
        #: Mesh-backed liquid uploader, built on first render.
        self._liquid_sync = None
        self._data = data
        self._xml = xml
        self.assembled = assembled
        self.robot = robot
        self._articulation_cache: dict[str, tuple[tuple, ...]] = {}
        self._body_pos0 = model.body_pos.copy()

    # ---- read-only ownership --------------------------------------------------
    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    @property
    def data(self) -> mujoco.MjData:
        return self._data

    @property
    def xml(self) -> str:
        return self._xml

    @property
    def body_pos0(self):
        """Authored body_pos, as compiled. Read-only view."""
        return self._body_pos0

    @classmethod
    def compile(cls, assembled: AssembledScene, *, chdir_to: Path = ROBOT_G1_DIR) -> "CompiledScene":
        """The one MjModel compile: qpos <- qpos0, one mj_forward, RobotLayout verified.

        `chdir_to` resolves any residual relative paths in the xml.
        """
        cwd = os.getcwd()
        try:
            os.chdir(chdir_to)
            model = mujoco.MjModel.from_xml_string(assembled.xml)
        finally:
            os.chdir(cwd)
        # bvactive is a visualisation flag; left on it costs a memset over every BVH node per step.
        model.vis.global_.bvactive = 0
        data = mujoco.MjData(model)
        data.qpos[:] = model.qpos0[:]
        mujoco.mj_forward(model, data)
        robot = RobotLayout.verify(model)
        return cls(model, data, assembled.xml, assembled, robot)

    # ---- read helpers ---------------------------------------------------------
    def body_id(self, name: str) -> int:
        bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise KeyError(f"no body named {name!r}")
        return bid

    def free_joint_adr(self, body: str) -> tuple[int, int]:
        """(qpos_adr, dof_adr) of a body's free joint, or KeyError."""
        bid = self.body_id(body)
        jntadr = int(self._model.body_jntadr[bid])
        if jntadr < 0 or self._model.jnt_type[jntadr] != mujoco.mjtJoint.mjJNT_FREE:
            raise KeyError(f"body {body!r} has no free joint")
        return int(self._model.jnt_qposadr[jntadr]), int(self._model.jnt_dofadr[jntadr])

    def articulation_joint_adrs(self, body: str) -> tuple[tuple, ...]:
        """Named non-free joints in ``body``'s kinematic subtree.

        Each entry is ``(name, qpos_address, qpos_width, dof_address, dof_width)``.
        The result is cached because scene topology is immutable.
        """
        cached = self._articulation_cache.get(body)
        if cached is not None:
            return cached

        root_id = self.body_id(body)
        subtree = {root_id}
        for body_id in range(1, self._model.nbody):
            if int(self._model.body_parentid[body_id]) in subtree:
                subtree.add(body_id)

        widths = {
            mujoco.mjtJoint.mjJNT_BALL: (4, 3),
            mujoco.mjtJoint.mjJNT_SLIDE: (1, 1),
            mujoco.mjtJoint.mjJNT_HINGE: (1, 1),
        }
        specs = []
        for joint_id in range(self._model.njnt):
            if int(self._model.jnt_bodyid[joint_id]) not in subtree:
                continue
            joint_type = self._model.jnt_type[joint_id]
            if joint_type == mujoco.mjtJoint.mjJNT_FREE:
                continue
            name = mujoco.mj_id2name(
                self._model, mujoco.mjtObj.mjOBJ_JOINT, joint_id
            )
            if not name or joint_type not in widths:
                continue
            qpos_width, dof_width = widths[joint_type]
            specs.append((
                name,
                int(self._model.jnt_qposadr[joint_id]),
                qpos_width,
                int(self._model.jnt_dofadr[joint_id]),
                dof_width,
            ))
        result = tuple(specs)
        self._articulation_cache[body] = result
        return result

    def forward(self) -> None:
        mujoco.mj_forward(self._model, self._data)

    def kinematics(self) -> None:
        """Refresh the FRAMES only (xpos/xquat/xmat, geom and site) from qpos and model.body_pos.

        Bit-identical to the position stage of `forward()` and much cheaper; use `forward()`
        when contacts, forces or the constraint solve are wanted.
        """
        mujoco.mj_kinematics(self._model, self._data)

    # ---- generic state validity check (predicate-agnostic) --------------------
    #: Deeper than this counts as "inside each other" (metres); a healthy reset baselines at ~1 mm.
    PENETRATION_TOL = 0.005

    def penetration_is_sampleable(self, pen, placed_ids) -> bool:
        """Could re-drawing the layout ever move either of these bodies apart?

        Only if one of them, or an ancestor below the world body, is in `placed_ids` (the
        bodies init writes); scene dressing sits at the same pose in every draw.
        """
        m = self._model
        for name in (pen.body1, pen.body2):
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                return True                       # unknown: assume it can be redrawn
            while bid > 0:
                if bid in placed_ids:
                    return True
                bid = int(m.body_parentid[bid])
        return False

    def find_penetrations(self, tol: float | None = None) -> list[Penetration]:
        """Geom pairs that interpenetrate by more than ``tol`` in the CURRENT state, deepest first.

        Asks MuJoCo's narrow phase (runs a forward pass first). Pairs inside one kinematic
        tree and pairs involving a parked body are ignored.
        """
        tol = self.PENETRATION_TOL if tol is None else tol
        m, d = self._model, self._data
        self.forward()
        name = lambda obj, i: mujoco.mj_id2name(m, obj, int(i)) or f"{int(i)}"
        out: list[Penetration] = []
        for i in range(d.ncon):
            c = d.contact[i]
            depth = -float(c.dist)
            if depth <= tol:
                continue
            root1 = int(m.body_rootid[m.geom_bodyid[c.geom1]])
            root2 = int(m.body_rootid[m.geom_bodyid[c.geom2]])
            if root1 == root2:
                continue
            # A parked body is not part of the layout (a plane floor is a half-space it penetrates).
            if (float(d.xpos[root1][2]) < HIDDEN_Z_CUTOFF
                    or float(d.xpos[root2][2]) < HIDDEN_Z_CUTOFF):
                continue
            out.append(Penetration(
                geom1=name(mujoco.mjtObj.mjOBJ_GEOM, c.geom1),
                geom2=name(mujoco.mjtObj.mjOBJ_GEOM, c.geom2),
                body1=name(mujoco.mjtObj.mjOBJ_BODY, root1),
                body2=name(mujoco.mjtObj.mjOBJ_BODY, root2),
                depth=depth,
            ))
        out.sort(key=lambda p: -p.depth)
        return out

    # ---- the one sanctioned generic mutator (besides PhysicsExecutor/VariantSwitch) ----
    #: Liquid effect bodies: the six root-velocity floats carry the drawn shape (5 radii + height).
    _EFFECT_SUFFIXES = ("_stream", "_fill")

    @staticmethod
    def _is_effect_body(name: str) -> bool:
        base = str(name)
        stem, _, tail = base.rpartition("_")
        if stem and tail.isdigit():
            base = stem
        return base.endswith(CompiledScene._EFFECT_SUFFIXES)

    def _effect_shape(self, body: str):
        """(geom ids, anchor sign) for one liquid effect body; geoms is () when it is mesh-backed.

        Snapshotted on first ask: `PourManager._shape` overwrites `model.geom_size` in place.
        """
        if self._effect_shapes is None:
            self._effect_shapes = {}
        got = self._effect_shapes.get(body)
        if got is None:
            bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, body)
            if bid < 0:
                return None
            adr = int(self._model.body_geomadr[bid])
            geoms = tuple(range(adr, adr + int(self._model.body_geomnum[bid])))
            if not geoms:
                return None
            anchor = 1.0 if float(self._model.geom_pos[geoms[0]][2]) >= 0.0 else -1.0
            # A mesh geom is not resizable through geom_size; LiquidMeshSync draws those bodies.
            if int(self._model.geom_type[geoms[0]]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                geoms = ()
            got = (geoms, anchor)
            self._effect_shapes[body] = got
        return got

    def apply_effect_channel(self, body: str, channel) -> bool:
        """Draw a liquid effect at the shape its packed channel describes. True if applied.

        The MuJoCo-side counterpart to `PourManager._shape` for paths without a PourManager;
        only the uniform disc stack is reproduced (a replayed fill leans with the glass).
        """
        if not self._is_effect_body(body):
            return False
        got = self._effect_shape(body)
        if got is None:
            return False
        geoms, anchor = got
        if not geoms:
            return False                       # mesh-backed: LiquidMeshSync owns it
        n = len(geoms)
        radii = [float(v) for v in channel[:n]]
        length = float(channel[5]) if len(channel) > 5 else 0.0
        if length <= 0.0 or not any(r > 0.0 for r in radii):
            return False                       # reset frames ship a zeroed channel
        half = max(length, 1e-4) / (2.0 * n)
        for i, g in enumerate(geoms):
            self._model.geom_size[g][0] = max(radii[i], 1e-4)
            self._model.geom_size[g][1] = half
            self._model.geom_pos[g][2] = anchor * (2 * i + 1) * half
        return True

    def upload_liquid_meshes(self, renderer) -> int:
        """Redraw the mesh-backed liquids into ONE renderer's GL context. Returns how many.

        Call on that renderer's own thread, right before `update_scene`: `mjr_uploadMesh`
        needs its live GL context. A cheap no-op for disc-stack liquids.
        """
        if self._liquid_sync is None:
            from bhddl.mujoco.states.liquid_mesh import LiquidMeshSync
            self._liquid_sync = LiquidMeshSync(self._model, self._data)
        con = getattr(renderer, "_mjr_context", None)
        return self._liquid_sync.upload(con) if con is not None else 0

    def write_free_body_state(self, body: str, pos, quat=None, lin_vel=None, ang_vel=None) -> None:
        """Write a free body's qpos/qvel. Does NOT call forward(): callers batch and forward() once.

        For a liquid effect body the velocity triples are the packed shape and are decoded
        into the geoms here, the chokepoint every MuJoCo-side path goes through.
        """
        qadr, dadr = self.free_joint_adr(body)
        self._data.qpos[qadr:qadr + 3] = pos
        self._data.qpos[qadr + 3:qadr + 7] = quat if quat is not None else (1.0, 0.0, 0.0, 0.0)
        self._data.qvel[dadr:dadr + 3] = lin_vel if lin_vel is not None else 0.0
        self._data.qvel[dadr + 3:dadr + 6] = ang_vel if ang_vel is not None else 0.0
        if lin_vel is not None and self._is_effect_body(body):
            self.apply_effect_channel(
                body, list(self._data.qvel[dadr:dadr + 6]))

    def write_articulation_state(self, body: str, joint_positions) -> None:
        """Write named child-joint positions for one object and clear their velocity."""
        allowed = {
            name: (qadr, qwidth, dadr, dwidth)
            for name, qadr, qwidth, dadr, dwidth
            in self.articulation_joint_adrs(body)
        }
        for name, value in (joint_positions or {}).items():
            spec = allowed.get(name)
            if spec is None:
                continue
            qadr, qwidth, dadr, dwidth = spec
            values = np.asarray(value, dtype=float).reshape(-1)
            if values.size != qwidth:
                raise ValueError(
                    f"joint {name!r} expects {qwidth} qpos values, got {values.size}"
                )
            self._data.qpos[qadr:qadr + qwidth] = values
            self._data.qvel[dadr:dadr + dwidth] = 0.0

    # ---- cloth: a flex under a jointless root ------------------------------------------
    def flex_roots(self) -> dict[str, int]:
        """{body name: body id} for every jointless body whose children are a flex's vertices.

        Such a body is a FRAME with no qpos: moved through write_flex_root_pose, its vertices
        restored as `parts` (write_part_pose). Cached: topology is immutable.
        """
        cached = getattr(self, "_flex_roots_cache", None)
        if cached is not None:
            return cached
        m = self._model
        out: dict[str, int] = {}
        for flex_id in range(int(m.nflex)):
            n = int(m.flex_vertnum[flex_id])
            if not n:
                continue
            parent = int(m.body_parentid[int(m.flex_vertbodyid[int(m.flex_vertadr[flex_id])])])
            if parent > 0 and int(m.body_jntnum[parent]) == 0:
                name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, parent)
                if name:
                    out[name] = parent
        self._flex_roots_cache = out
        return out

    def flex_vertex_qpos_adr(self) -> dict[int, int]:
        """{vertex body id: qpos address of its x slide} for every flex vertex body."""
        cached = getattr(self, "_flex_vertex_qadr_cache", None)
        if cached is not None:
            return cached
        m = self._model
        out: dict[int, int] = {}
        for flex_id in range(int(m.nflex)):
            adr, n = int(m.flex_vertadr[flex_id]), int(m.flex_vertnum[flex_id])
            for bid in m.flex_vertbodyid[adr:adr + n]:
                bid = int(bid)
                jnt = int(m.body_jntadr[bid])
                if int(m.body_jntnum[bid]) == 3 and jnt >= 0 \
                        and m.jnt_type[jnt] == mujoco.mjtJoint.mjJNT_SLIDE:
                    out[bid] = int(m.jnt_qposadr[jnt])
        self._flex_vertex_qadr_cache = out
        return out

    def write_flex_root_pose(self, body: str, pos, quat=None) -> None:
        """Move a cloth root's frame to a world pose (`data.mocap_pos/quat`; `model.body_pos`
        for a non-mocap root). Does NOT forward. Restore this BEFORE the vertices: their
        recorded poses are converted against the root's current frame."""
        bid = self.flex_roots().get(body)
        if bid is None:
            raise KeyError(f"{body!r} is not a cloth root")
        mocap = int(self._model.body_mocapid[bid])
        if mocap >= 0:
            # A mocap root: a world pose in `data`, seen by every kinematics pass even when asleep.
            self._data.mocap_pos[mocap] = np.asarray(pos, dtype=float)
            if quat is not None:
                self._data.mocap_quat[mocap] = np.asarray(quat, dtype=float)
            return
        pid = int(self._model.body_parentid[bid])
        p_pos = np.asarray(self._data.xpos[pid], dtype=float)
        p_mat = np.asarray(self._data.xmat[pid], dtype=float).reshape(3, 3)
        self._model.body_pos[bid] = p_mat.T @ (np.asarray(pos, dtype=float) - p_pos)
        if quat is not None:
            p_q = np.zeros(4); mujoco.mju_mat2Quat(p_q, self._data.xmat[pid])
            inv = np.zeros(4); mujoco.mju_negQuat(inv, p_q)
            local = np.zeros(4)
            mujoco.mju_mulQuat(local, inv, np.asarray(quat, dtype=float))
            self._model.body_quat[bid] = local

    def write_part_pose(self, part: str, pos, quat=None) -> None:
        """Move a JOINTLESS child body to a world pose by editing its offset from its parent.

        World pose, converted against the parent's CURRENT frame (restore the parent first); writes
        `model.body_pos/quat`, so forward() afterwards. A cloth vertex's three slides are set directly.
        """
        bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, part)
        if bid < 0:
            raise KeyError(f"no body named {part!r}")
        qadr = self.flex_vertex_qpos_adr().get(bid)
        if qadr is not None:
            # A cloth vertex: three unnamed slide joints (x, y, z) in the root's frame hold its position
            pid = self._model.body_parentid[bid]
            p_pos = np.asarray(self._data.xpos[pid], dtype=float)
            p_mat = np.asarray(self._data.xmat[pid], dtype=float).reshape(3, 3)
            local = p_mat.T @ (np.asarray(pos, dtype=float) - p_pos) - self._model.body_pos[bid]
            self._data.qpos[qadr:qadr + 3] = local
            dadr = int(self._model.jnt_dofadr[int(self._model.body_jntadr[bid])])
            self._data.qvel[dadr:dadr + 3] = 0.0
            return
        if self._model.body_jntnum[bid]:
            raise JointedPartError(
                f"{part!r} has {self._model.body_jntnum[bid]} joint(s); its pose belongs to "
                f"write_articulation_state. write_part_pose is for jointless parts only.")
        pid = self._model.body_parentid[bid]
        p_pos = np.asarray(self._data.xpos[pid], dtype=float)
        p_mat = np.asarray(self._data.xmat[pid], dtype=float).reshape(3, 3)
        self._model.body_pos[bid] = p_mat.T @ (np.asarray(pos, dtype=float) - p_pos)
        if quat is not None:
            p_q = np.zeros(4); mujoco.mju_mat2Quat(p_q, self._data.xmat[pid])
            inv = np.zeros(4); mujoco.mju_negQuat(inv, p_q)
            local = np.zeros(4)
            mujoco.mju_mulQuat(local, inv, np.asarray(quat, dtype=float))
            self._model.body_quat[bid] = local
