"""Combinatorics helpers, asset path resolution, and XML utilities for BHDDL."""

import copy
import json
from pathlib import Path

import yaml

from bhddl.config import ASSET_REGISTRY_DIR, HOLDOUT_DIR, ASSET_ROOT as _ASSET_ROOT
from bhddl.object_taxonomy import ObjectTaxonomy, HOLDOUT_HIERARCHY_FILE


ASSET_ROOT = Path(_ASSET_ROOT)
ASSET_REGISTRY_PATH = Path(ASSET_REGISTRY_DIR)
#: Generated from object_inventory.yaml; category -> repo-relative USD.
USD_MANIFEST_PATH = ASSET_REGISTRY_PATH / "usd_manifest.json"
#: Held-out half of the USD manifest; merged by load_usd_manifest when present.
HOLDOUT_MANIFEST_PATH = Path(HOLDOUT_DIR) / "usd_manifest.json"
#: Held-out objects, spliced into the taxonomy at load (see bhddl.object_taxonomy).
HOLDOUT_HIERARCHY_PATH = Path(HOLDOUT_HIERARCHY_FILE)
OBJECT_INVENTORY_PATH = ASSET_REGISTRY_PATH / "object_inventory.yaml"
#: Held-out half of the inventory; merged by load_object_inventory when present.
HOLDOUT_INVENTORY_PATH = Path(HOLDOUT_DIR) / "object_inventory.yaml"


def load_usd_manifest() -> dict:
    """category (body_name) -> repo-relative .usd path, held-out objects included when present."""
    manifest = json.loads(USD_MANIFEST_PATH.read_text())
    if HOLDOUT_MANIFEST_PATH.exists():
        manifest.update(json.loads(HOLDOUT_MANIFEST_PATH.read_text()))
    return manifest


def load_object_inventory() -> dict:
    """Map each category to its `path` under assets/ and optional `usd` and `architecture`
    fields. Include held-out objects when present."""
    with open(OBJECT_INVENTORY_PATH) as f:
        inventory = yaml.safe_load(f) or {}
    if HOLDOUT_INVENTORY_PATH.exists():
        with open(HOLDOUT_INVENTORY_PATH) as f:
            inventory.update(yaml.safe_load(f) or {})
    return inventory


class TranslationError(RuntimeError):
    """A BHDDL synset / body_name could not be resolved to a concrete object. Raised
    instead of silently falling back to a wrong/None body (fail loud)."""


OBJECT_TAXONOMY = ObjectTaxonomy()
OBJECT_INVENTORY = load_object_inventory()


def _build_body_to_synset():
    """One-time reverse index: body_name -> synset. Raises on a duplicate body_name (a real
    taxonomy data bug that would otherwise be resolved silently by iteration order)."""
    index = {}
    for synset in OBJECT_TAXONOMY.taxonomy.nodes:
        for body in OBJECT_TAXONOMY.get_categories(synset):
            if body in index:
                raise TranslationError(
                    f"duplicate category {body!r} on synsets {index[body]!r} and {synset!r}")
            index[body] = synset
    return index


_BODY_TO_SYNSET = _build_body_to_synset()


def body_name_to_synset(body_name):
    """Return the concrete taxonomy synset for an uninstanced MuJoCo body name."""
    return _BODY_TO_SYNSET.get(body_name)


def synset_to_body_names(synset):
    """A BHDDL synset -> the SORTED concrete body names it can be realized as: the node's own
    categories, else those of its leaf descendants. Raises TranslationError for an unknown
    synset or one resolving to no body. The single synset->body resolver."""
    if not OBJECT_TAXONOMY.is_valid_class(synset):
        raise TranslationError(f"unknown synset {synset!r} (not in the object taxonomy)")
    direct = OBJECT_TAXONOMY.get_categories(synset)
    if direct:
        return tuple(sorted(direct))
    bodies = sorted(
        b for leaf in OBJECT_TAXONOMY.get_leaf_descendants(synset)
        for b in OBJECT_TAXONOMY.get_categories(leaf))
    if not bodies:
        raise TranslationError(f"synset {synset!r} resolves to no body_name (no leaf variants)")
    return tuple(bodies)


def find_object_xml_path(object_name):
    """Locate an object's XML via the taxonomy and inventory: the path string, or None if the
    body is unknown, is architecture, or its asset file is absent. The robot is not handled."""
    entry = OBJECT_INVENTORY.get(object_name)
    if entry is None or not entry.get("path") or object_name not in _BODY_TO_SYNSET:
        return None
    if entry.get("architecture"):
        # Architecture is placed by the layout, never injected, so there is no object XML.
        return None
    object_dir = ASSET_ROOT / entry["path"]
    candidates = (
        object_dir / f"{object_name}.xml",
        object_dir / object_name / "model.xml",
    )
    return next((str(path) for path in candidates if path.exists()), None)


def materialize_xml_defaults(source_root, element):
    """Apply the source MJCF's default classes directly to an extracted element tree, so a
    body copied into another scene without its ``<default>`` section stays self-contained."""
    base_defaults = {}
    class_defaults = {}

    def collect(default_element, inherited):
        current = copy.deepcopy(inherited)
        for child in default_element:
            if child.tag == "default":
                continue
            current.setdefault(child.tag, {}).update(child.attrib)
        class_name = default_element.get("class")
        if class_name:
            class_defaults[class_name] = copy.deepcopy(current)
        else:
            for tag, attrs in current.items():
                base_defaults.setdefault(tag, {}).update(attrs)
        for child in default_element.findall("default"):
            collect(child, current)

    for default_element in source_root.findall("default"):
        collect(default_element, base_defaults)

    def apply(node, inherited_class=None):
        explicit_class = node.get("class")
        active_class = explicit_class or inherited_class
        attrs = dict(base_defaults.get(node.tag, {}))
        if active_class in class_defaults:
            attrs.update(class_defaults[active_class].get(node.tag, {}))
        attrs.update(node.attrib)
        if (
            node.tag == "joint"
            and attrs.get("type", "hinge") in {"hinge", "slide"}
            and "actuatorfrclimited" not in attrs
            and "actuatorfrcrange" not in attrs
        ):
            # Keep the robot's global actuator-force default from invalidating passive imported joints.
            attrs["actuatorfrclimited"] = "false"
        child_class = attrs.pop("childclass", None)
        if explicit_class in class_defaults:
            attrs.pop("class", None)
        node.attrib.clear()
        node.attrib.update(attrs)
        inherited_for_children = child_class or inherited_class
        for child in node:
            apply(child, inherited_for_children)

    apply(element)
    return element


def bhddl_to_object_mapping(activity_conditions):
    """Each declared BHDDL synset -> its sorted-first concrete body name (deterministic; variant
    randomization belongs to VariantSwitch). Raises on an unresolvable synset."""
    return {synset: synset_to_body_names(synset)[0]
            for synset in activity_conditions.objects}


def instance_to_declared_type(conditions):
    """Instance name -> its declared synset from the task's :objects block."""
    out = {}
    for type_synset, instances in conditions.objects.items():
        for inst_name in instances:
            out[inst_name] = type_synset
    return out


def prefix_xml_element_names(element, prefix, elements_to_prefix=None):
    """Recursively prefix 'name' attributes on XML elements to ensure uniqueness."""
    if elements_to_prefix is None:
        elements_to_prefix = ['site', 'joint', 'freejoint', 'geom', 'sensor',
                              'actuator', 'camera', 'light', 'body']

    if element.get('name') and element.tag in elements_to_prefix:
        element.set('name', f"{prefix}_{element.get('name')}")

    for child in element:
        prefix_xml_element_names(child, prefix, elements_to_prefix)

    return element


class UncontrolledCategoryError(Exception):
    """A predicate argument is neither a declared object nor a variable bound by an enclosing quantifier."""

class UnsupportedPredicateError(Exception):
    def __init__(self, predicate):
        self.predicate = predicate
