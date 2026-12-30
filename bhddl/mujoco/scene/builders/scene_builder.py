"""Compose a MuJoCo scene XML from per-object XML files.

A scene is described either by a subclass that composes it in code, or by a `layout` id
whose placements are read from `assets/scenes/<layout>/layout.json` (see `load_layout`).
"""

import colorsys
import logging
import copy
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation

from bhddl.config import ASSET_ROOT
from bhddl.utils import materialize_xml_defaults

log = logging.getLogger("bhddl")


@dataclass
class ObjectInstance:
    """Represents a single instance of an object in the scene."""
    object_id: str  # Reference to ObjectDefinition
    instance_name: str  # Unique name for this instance
    pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # w, x, y, z
    scale: float = 1.0  # Optional uniform scale


@dataclass
class ObjectDefinition:
    """Defines a reusable object with its XML file path."""
    object_id: str
    xml_path: str  # Relative to assets/scenes/ or absolute path
    base_body_name: Optional[str] = None  # Name of the main body in the XML (auto-detected if None)
    default_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    default_quat: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)


class SceneBuilder:
    """Builds MuJoCo XML scenes from object definitions and instances."""

    def __init__(self, scene_name: Optional[str] = None,
                 base_room_path: str = "objects/rooms/base_room.xml",
                 layout: Optional[str] = None,
                 layout_path: Optional[str] = None,
                 ground_boxes: Optional[List[dict]] = None,
                 fixtures: Optional[List[dict]] = None):
        """Build from a ``layout`` id (placements read from ``assets/scenes/<layout>/layout.json``)
        or let a subclass register and place objects. ``ground_boxes`` add colliders for walkable
        surfaces; ``fixtures`` are taxonomy objects placed here, welded unless ``"free": true``."""
        self.ground_boxes = list(ground_boxes or [])
        self.fixtures = list(fixtures or [])
        self.scene_name = scene_name or layout or "scene"
        self.base_room_path = base_room_path
        self.enable_base_room = True
        self.object_definitions: Dict[str, ObjectDefinition] = {}
        self.instances: List[ObjectInstance] = []
        self.assets_root = Path(ASSET_ROOT)  # <repo>/assets for base_room and g1
        self.asset_dir = self.assets_root / "scenes"
        self._parsed_bodies: Dict[str, ET.Element] = {}  # Cache parsed body structures
        # Each object's <default> classes, renamed into its own namespace (_absorb_defaults).
        self._object_defaults: Dict[str, ET.Element] = {}
        self._parsed_root_sites: Dict[str, Tuple[ET.Element, ...]] = {}
        # Each object's top-level <equality> children, re-emitted per instance with renamed refs.
        self._parsed_equalities: Dict[str, Tuple[ET.Element, ...]] = {}
        # Each object's top-level <contact> children, re-emitted per instance likewise.
        self._parsed_contacts: Dict[str, Tuple[ET.Element, ...]] = {}
        self.cardinal_frame_quat = (1.0, 0.0, 0.0, 0.0)
        # When True (e.g. warehouse), each <site> gets a distinct hue and fixed alpha for debugging.
        self.site_semi_transparent_palette = False
        self.site_palette_alpha = 0.5
        self._site_palette_index = 0

        self.layout_id = layout
        self.layout_path: Optional[Path] = None
        self.layout: Optional[dict] = None
        self.ground_object_ids: frozenset[str] = frozenset()
        # Set by load_layout; a code-composed scene always wants the ground plane.
        self.provides_ground = False
        if layout or layout_path:
            self.load_layout(layout, layout_path)

    # ------------------------------------------------------------------ layout

    def load_layout(self, layout: Optional[str] = None,
                    layout_path: Optional[str] = None):
        """Take placements from ``assets/scenes/<layout>/layout.json`` instead of from Python.
        Architecture (walls, floors) is placed from the layout's ``architecture`` list, with
        paths inside the scene folder; an entry marked ``provides_ground`` replaces the plane."""
        self.layout_id = layout or self.layout_id
        self.layout_path = Path(layout_path) if layout_path else (
            self.assets_root / "scenes" / self.layout_id / "layout.json")
        if not self.layout_path.exists():
            raise FileNotFoundError(
                f"no layout at {self.layout_path}; the asset checkout has no scene "
                f"{self.layout_id!r} (set BHDDL_ASSET_ROOT if the assets live elsewhere)")
        with open(self.layout_path) as fh:
            self.layout = json.load(fh)
        if not self.layout.get("instances"):
            raise ValueError(f"{self.layout_path} places nothing")

        # A layout with architecture describes the room itself.
        self.enable_base_room = False
        # A floor in the architecture replaces the procedural ground plane (bhddl.mujoco.scene.room).
        architecture = self.layout.get("architecture") or []
        self.ground_object_ids = frozenset(
            entry["body_name"]
            for entry in architecture
            if entry.get("provides_ground")
        )
        self.provides_ground = bool(self.ground_object_ids)
        self._register_from_layout()

    def _register_from_layout(self):
        """One ObjectDefinition per distinct body in the layout, path from the taxonomy."""
        from bhddl.utils import find_object_xml_path

        # Architecture is not in the taxonomy; its path comes from the layout entry.
        for entry in self.layout.get("architecture") or []:
            body = entry["body_name"]
            if body in self.object_definitions:
                continue
            path = self.layout_path.parent / entry["asset"]
            if not path.exists():
                raise FileNotFoundError(
                    f"{self.layout_path.name} places architecture {body!r} but "
                    f"{path} is absent from the asset checkout")
            self.register_object(ObjectDefinition(
                object_id=body, xml_path=str(path), base_body_name=body))

        missing = {}
        for entry in self.layout["instances"]:
            body = entry["body_name"]
            if body in self.object_definitions or body in missing:
                continue
            path = find_object_xml_path(body)
            if path is None:
                missing[body] = entry.get("vendor_id", "?")
                continue
            self.register_object(ObjectDefinition(
                object_id=body, xml_path=path, base_body_name=body))

        if missing:
            # A missing asset would leave the scene short an object: fail loudly.
            lines = "\n".join(f"    {b}  (vendor {v})" for b, v in sorted(missing.items()))
            raise FileNotFoundError(
                f"{len(missing)} bodies in {self.layout_path.name} have no asset:\n{lines}")

        for entry in self.fixtures:
            body = entry["body_name"]
            path = find_object_xml_path(body)
            if path is None:
                raise FileNotFoundError(f"fixture {body!r} has no asset in the taxonomy")
            self.register_object(ObjectDefinition(
                object_id=body, xml_path=path, base_body_name=body))
            if entry.get("free"):
                continue
            parsed = self._parsed_bodies[body]
            for joint in parsed.findall("joint") + parsed.findall("freejoint"):
                if joint.tag == "freejoint" or joint.get("type") == "free":
                    parsed.remove(joint)

    def build_scene(self):
        """Place every instance the layout lists, in the vendor's order (``add_object`` numbers
        instances in call order). Subclasses that compose a room in code override this."""
        if self.layout is None:
            raise NotImplementedError(
                f"{type(self).__name__} was given no layout and does not override "
                f"build_scene(); pass layout=<id> or implement the method")

        # Architecture first, so the room exists before its contents.
        arch = self.layout.get("architecture") or []
        for entry in arch:
            self.add_object(entry["body_name"],
                            pos=tuple(entry["pos"]),
                            quat=tuple(entry["quat"]))
        for entry in self.layout["instances"]:
            self.add_object(entry["body_name"],
                            pos=tuple(entry["pos"]),
                            quat=tuple(entry["quat"]))
        for entry in self.fixtures:
            self.add_object(entry["body_name"],
                            pos=tuple(entry["pos"]),
                            quat=tuple(entry["quat"]))

        log.info("[%s] %d objects + %d architecture placed",
                 self.layout_id, len(self.layout['instances']), len(arch))
        skipped = self.layout.get("unconverted") or []
        if skipped:
            names = ", ".join(sorted({e["vendor_id"] for e in skipped}))
            log.warning("[%s] %d instances dropped (%s)", self.layout_id, len(skipped), names)

    # ------------------------------------------------------------------ objects


    def register_object(self, obj_def: ObjectDefinition):
        """Register an object definition for reuse."""
        self.object_definitions[obj_def.object_id] = obj_def
        # Parse and cache the body structure
        self._parse_object_xml(obj_def)

    def _parse_object_xml(self, obj_def: ObjectDefinition):
        """Parse an object XML and extract the main body structure."""
        xml_path = self._resolve_path(obj_def.xml_path)

        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"Object XML not found: {xml_path}")

        tree = ET.parse(xml_path)
        root = tree.getroot()

        # Find worldbody
        worldbody = root.find('worldbody')
        if worldbody is None:
            raise ValueError(f"No worldbody found in {xml_path}")

        # Find the main body
        if obj_def.base_body_name:
            body_name = obj_def.base_body_name
        else:
            # Auto-detect: find the first body that's not a frame marker
            body_name = None
            for body in worldbody.findall('body'):
                name = body.get('name', '')
                if name and not name.endswith('_frame'):
                    body_name = name
                    break

        if body_name is None:
            raise ValueError(f"Could not determine base body name in {xml_path}")

        # Find the body
        body = worldbody.find(f'body[@name="{body_name}"]')
        if body is None:
            raise ValueError(f"Body '{body_name}' not found in {xml_path}")

        # Materialize the source default classes: they are not copied into the scene.
        parsed_body = materialize_xml_defaults(root, copy.deepcopy(body))
        if obj_def.object_id in self.ground_object_ids:
            ground_geoms = [
                geom
                for geom in parsed_body.iter("geom")
                if float(geom.get("priority", "0")) > 0
                and not (
                    geom.get("contype") == "0"
                    and geom.get("conaffinity") == "0"
                )
            ]
            if not ground_geoms:
                raise ValueError(
                    f"Layout marks {obj_def.object_id!r} as providing ground, "
                    "but its asset has no priority-marked collision geom"
                )
            for index, geom in enumerate(ground_geoms, start=1):
                geom.set(
                    "name",
                    "room_floor"
                    if len(ground_geoms) == 1
                    else f"room_floor_{index}_room_floor",
                )
        self._parsed_bodies[obj_def.object_id] = parsed_body
        self._parsed_root_sites[obj_def.object_id] = tuple(
            materialize_xml_defaults(root, copy.deepcopy(site))
            for site in worldbody.findall('site')
        )
        equality_elem = root.find('equality')
        self._parsed_equalities[obj_def.object_id] = tuple(
            copy.deepcopy(child) for child in (equality_elem if equality_elem is not None else ())
        )
        contact_elem = root.find('contact')
        self._parsed_contacts[obj_def.object_id] = tuple(
            copy.deepcopy(child) for child in (contact_elem if contact_elem is not None else ())
        )
        self._absorb_defaults(obj_def.object_id, root)

        # Extract quaternion from XML body tag if present
        quat_str = body.get('quat', None)
        if quat_str:
            try:
                quat_values = [float(x) for x in quat_str.split()]
                if len(quat_values) == 4:
                    # MuJoCo format: [w, x, y, z]
                    obj_def.default_quat = tuple(quat_values)
            except (ValueError, AttributeError):
                # If parsing fails, keep default identity quaternion
                pass

        # Update obj_def with detected body name
        if obj_def.base_body_name is None:
            obj_def.base_body_name = body_name

    def _absorb_defaults(self, object_id: str, root: ET.Element):
        """Take an object's `<default>` classes into the scene under its own namespace: class
        names are one flat namespace per model, so each is renamed `<object_id>_<class>` and
        the cached body is retargeted to match."""
        default_elem = root.find('default')
        if default_elem is None:
            return

        renamed: Dict[str, str] = {}

        def namespace(elem: ET.Element):
            old = elem.get('class')
            if old:
                renamed[old] = f'{object_id}_{old}'
                elem.set('class', renamed[old])
            for child in elem:
                if child.tag == 'default':
                    namespace(child)

        copied = copy.deepcopy(default_elem)
        namespace(copied)
        if renamed:
            self._retarget_classes(self._parsed_bodies[object_id], renamed)
        self._object_defaults[object_id] = copied

    def _retarget_classes(self, elem: ET.Element, renamed: Dict[str, str]):
        """Point `class`/`childclass` references at the renamed classes, recursively."""
        for attr in ('class', 'childclass'):
            if elem.get(attr) in renamed:
                elem.set(attr, renamed[elem.get(attr)])
        for child in elem:
            self._retarget_classes(child, renamed)

    def _resolve_path(self, path: str) -> str:
        """Resolve a path (relative or absolute)."""
        if os.path.isabs(path):
            return path
        return str(self.asset_dir / path)

    def _resolve_base_room_path(self) -> str:
        """Resolve base room path (relative to assets root or absolute)."""
        if os.path.isabs(self.base_room_path):
            return self.base_room_path
        return str(self.assets_root / self.base_room_path)

    def _parse_base_room(self):
        """Parse the base_room XML; return (asset_element, worldbody_body, visual_element)
        with asset file paths made absolute."""
        path = self._resolve_base_room_path()
        if not os.path.exists(path):
            return None, None, None
        try:
            tree = ET.parse(path)
            root = tree.getroot()
            base_dir = os.path.dirname(os.path.abspath(path))

            asset_elem = root.find("asset")
            if asset_elem is not None:
                self._absolutify_file_attrs(asset_elem, base_dir)

            visual_elem = root.find("visual")

            wb = root.find("worldbody")
            if wb is None:
                return (asset_elem, None, visual_elem)
            body = wb.find("body")
            if body is not None:
                floor = body.find(".//geom[@name='room_floor']")
                if floor is not None:
                    floor.set("contype", "1")
                    floor.set("conaffinity", "1")
            return (asset_elem, body, visual_elem)
        except Exception:
            return None, None, None

    def _absolutify_file_attrs(self, elem: ET.Element, base_dir: str):
        """Recursively convert relative 'file' attributes to absolute paths."""
        file_attr = elem.get("file")
        if file_attr and not os.path.isabs(file_attr):
            normalized = file_attr.strip().replace("\\", "/")
            # A path that resolves under assets/ is relative to it; others to the naming file (MJCF).
            from_assets = os.path.normpath(os.path.join(str(self.assets_root), normalized))
            if os.path.exists(from_assets):
                abs_path = from_assets
            else:
                abs_path = os.path.normpath(os.path.join(base_dir, file_attr))
            elem.set("file", abs_path)
        for child in elem:
            self._absolutify_file_attrs(child, base_dir)

    def add_instance(self, instance: ObjectInstance):
        """Add an object instance to the scene."""
        if instance.object_id not in self.object_definitions:
            raise ValueError(f"Object '{instance.object_id}' not registered. "
                           f"Available: {list(self.object_definitions.keys())}")
        self.instances.append(instance)

    def add_object(self, object_id: str, instance_name: Optional[str] = None,
                   pos: Optional[Tuple[float, float, float]] = None,
                   quat: Optional[Tuple[float, float, float, float]] = None,
                   scale: float = 1.0):
        """Add an instance of a registered object. The name defaults to ``<object_id>_<n>``;
        ``quat`` is composed on top of the XML body's own quaternion."""
        obj_def = self.object_definitions[object_id]

        if instance_name is None:
            # Auto-generate <object_id>_<n>, numbered in call order.
            count_same = sum(1 for inst in self.instances if inst.object_id == object_id)
            base_name = obj_def.object_id
            instance_name = f"{base_name}_{count_same + 1}"

        if quat is not None:
            # result = builder_quat * xml_quat, via scipy's [x, y, z, w] order.
            xml_quat_scipy = np.array([obj_def.default_quat[1], obj_def.default_quat[2],
                                      obj_def.default_quat[3], obj_def.default_quat[0]])
            builder_quat_scipy = np.array([quat[1], quat[2], quat[3], quat[0]])

            r_xml = Rotation.from_quat(xml_quat_scipy)
            r_builder = Rotation.from_quat(builder_quat_scipy)
            r_result = r_builder * r_xml

            # Convert back to MuJoCo format [w, x, y, z]
            result_quat_scipy = r_result.as_quat()  # [x, y, z, w]
            final_quat = (result_quat_scipy[3], result_quat_scipy[0],
                         result_quat_scipy[1], result_quat_scipy[2])  # [w, x, y, z]
        else:
            final_quat = obj_def.default_quat

        instance = ObjectInstance(
            object_id=object_id,
            instance_name=instance_name,
            pos=pos if pos is not None else obj_def.default_pos,
            quat=final_quat,
            scale=scale
        )
        self.add_instance(instance)

    def _make_name_unique(self, name: str, used_names: set, prefix: str = "") -> str:
        """Make a name unique by appending a counter."""
        if prefix:
            name = f"{prefix}_{name}"
        counter = 1
        unique_name = name
        while unique_name in used_names:
            unique_name = f"{name}_{counter}"
            counter += 1
        used_names.add(unique_name)
        return unique_name

    def generate_xml(self, output_path: Optional[str] = None) -> str:
        """Generate the MuJoCo XML string for the composed scene; also write it to
        ``output_path`` when given."""
        lines = []
        lines.append(f'<mujoco model="{self.scene_name}">')
        lines.append('')
        self._emit_layout_pointer(lines)

        # Parse and inject base room (assets + worldbody body + visual)
        if self.enable_base_room:
            base_room_asset, base_room_body, base_room_visual = self._parse_base_room()
        else:
            base_room_asset, base_room_body, base_room_visual = None, None, None

        object_xml_paths = self._object_xml_paths()

        # Visual settings from base room (shadow quality, etc.)
        if base_room_visual is not None:
            self._elem_to_lines(base_room_visual, lines, indent=2)
            lines.append('')

        # Provisional arena size; bhddl.mujoco.scene.room sets the final one.
        lines.append('  <size memory="64M"/>')

        self._emit_defaults(lines, object_xml_paths)
        self._emit_assets(lines, base_room_asset, object_xml_paths)

        # World body: base room first, then object instances
        lines.append('  <worldbody>')
        cardinal_quat = ' '.join(f'{x:.8f}' for x in self.cardinal_frame_quat)
        lines.append(
            f'    <body name="scene_cardinal_frame" quat="{cardinal_quat}"/>'
        )
        if base_room_body is not None:
            lines.append('    <!-- Base room (floor, walls, ceiling) -->')
            self._elem_to_lines(base_room_body, lines, indent=4)
            lines.append('')
        lines.append('    <!-- Object instances -->')
        lines.append('')

        used_names = set()
        self._site_palette_index = 0
        equality_lines: List[str] = []
        contact_lines: List[str] = []
        for instance in self.instances:
            self._emit_instance(instance, lines, used_names, equality_lines, contact_lines)

        lines.append('  </worldbody>')
        if contact_lines:
            lines.append('')
            lines.append('  <contact>')
            lines.extend(contact_lines)
            lines.append('  </contact>')
        if equality_lines:
            lines.append('')
            lines.append('  <equality>')
            lines.extend(equality_lines)
            lines.append('  </equality>')
        lines.append('</mujoco>')

        xml_str = '\n'.join(lines)

        if output_path:
            with open(output_path, 'w') as f:
                f.write(xml_str)

        return xml_str

    def _emit_layout_pointer(self, lines: List[str]) -> None:
        """Record the source layout in <custom><text>, which survives compilation, for the renderers."""
        if self.layout_path is not None:
            rel = os.path.relpath(str(self.layout_path), str(self.assets_root.parent))
            lines.append('  <custom>')
            lines.append(f'    <text name="bh_scene_layout" data="{rel}"/>')
            lines.append('  </custom>')
            lines.append('')

    def _object_xml_paths(self) -> Dict[str, str]:
        """object_id -> XML path, once per object type in first-instance order."""
        included_objects = set()
        object_xml_paths = {}
        for instance in self.instances:
            obj_def = self.object_definitions[instance.object_id]
            if obj_def.object_id not in included_objects:
                object_xml_paths[obj_def.object_id] = obj_def.xml_path
                included_objects.add(obj_def.object_id)
        return object_xml_paths

    def _emit_defaults(self, lines: List[str], object_xml_paths: Dict[str, str]) -> None:
        """The namespaced default classes; these must precede the bodies that use them."""
        default_ids = [oid for oid in object_xml_paths if oid in self._object_defaults]
        if default_ids:
            lines.append('  <default>')
            for obj_id in default_ids:
                for child in self._object_defaults[obj_id]:
                    self._elem_to_lines(child, lines, indent=4)
            lines.append('  </default>')
            lines.append('')

    def _emit_assets(self, lines: List[str], base_room_asset, object_xml_paths: Dict[str, str]) -> None:
        """The <asset> block: base room assets, then each object type's assets once."""
        lines.append('  <asset>')

        # Base room assets first (floor/wall materials, textures)
        if base_room_asset is not None:
            lines.append('    <!-- Base room assets -->')
            for child in base_room_asset:
                self._elem_to_lines(child, lines, indent=4)
            lines.append('')

        for obj_id, xml_path in object_xml_paths.items():
            lines.append(f'    <!-- Assets from {obj_id} (deduplicated - only one copy per object type) -->')
            asset_content = self._extract_asset_section(xml_path)
            if asset_content:
                # Indent the asset content
                for line in asset_content.split('\n'):
                    if line.strip():
                        lines.append(f'    {line}')
            lines.append('')

        lines.append('    <!-- Additional scene materials can be added here -->')
        lines.append('  </asset>')
        lines.append('')

    def _emit_instance(self, instance, lines: List[str], used_names: set,
                       equality_lines: List[str], contact_lines: List[str]) -> None:
        """One instance body with renamed contents, plus its equality and contact rows."""
        obj_def = self.object_definitions[instance.object_id]
        body_template = self._parsed_bodies[obj_def.object_id]
        # Seed the rename map with the root body, which this method emits itself.
        renames: Dict[str, str] = {obj_def.base_body_name: instance.instance_name}

        pos_str = ' '.join(f'{x:.8f}' for x in instance.pos)
        quat_str = ' '.join(f'{x:.8f}' for x in instance.quat)

        lines.append(f'    <!-- {obj_def.object_id} instance: {instance.instance_name} -->')
        lines.append(f'    <body name="{instance.instance_name}" pos="{pos_str}" quat="{quat_str}">')

        # Copy body contents (inertial, geoms, etc.) with renamed elements
        self._write_body_contents(body_template, lines, instance.instance_name,
                                 obj_def.base_body_name, used_names, indent=6,
                                 renames=renames)
        if self._parsed_root_sites[obj_def.object_id]:
            site_container = ET.Element('body')
            for site in self._parsed_root_sites[obj_def.object_id]:
                site_container.append(copy.deepcopy(site))
            self._write_body_contents(
                site_container, lines, instance.instance_name,
                obj_def.base_body_name, used_names, indent=6, renames=renames,
            )

        lines.append('    </body>')
        lines.append('')

        self._collect_equalities(
            obj_def.object_id, instance.instance_name, renames,
            used_names, equality_lines)
        self._collect_refs(
            self._parsed_contacts.get(obj_def.object_id, ()), obj_def.object_id,
            instance.instance_name, renames, used_names, contact_lines,
            self.CONTACT_REFS)

    def _next_site_palette_rgba(self) -> str:
        """Distinct saturated color per site; alpha from `site_palette_alpha`."""
        i = self._site_palette_index
        self._site_palette_index += 1
        h = (i * 0.618033988749895) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, 0.72, 0.92)
        a = float(self.site_palette_alpha)
        return f"{r:.4f} {g:.4f} {b:.4f} {a:.4f}"

    def _write_body_contents(self, body_elem: ET.Element, lines: List[str],
                            instance_name: str, base_name: str, used_names: set, indent: int = 6,
                            renames: Optional[Dict[str, str]] = None):
        """Write body contents (inertial, geoms, etc.) with unique names. `renames` collects
        {asset name: scene name} for every element renamed, for <equality>/<contact> rewriting."""
        indent_str = ' ' * indent
        if renames is None:
            renames = {}

        for child in body_elem:
            tag = child.tag
            name_attr = child.get('name')

            if tag == 'inertial':
                # Copy inertial as-is (usually no name)
                lines.append(f'{indent_str}<{tag} {self._attrs_to_str(child.attrib)}/>')
            elif tag == 'geom':
                # Rename geom
                attrs = child.attrib.copy()
                if name_attr:
                    new_name = self._make_name_unique(
                        name_attr.replace(base_name, instance_name),
                        used_names
                    )
                    attrs['name'] = new_name
                    renames[name_attr] = new_name
                lines.append(f'{indent_str}<{tag} {self._attrs_to_str(attrs)}/>')
            elif tag == 'site':
                # Copy sites with instance prefix for uniqueness
                attrs = child.attrib.copy()
                if name_attr:
                    # Prefix site name with instance_name (e.g., "ontop_13" -> "empty_shelf_1_ontop_13")
                    prefixed_name = f"{instance_name}_{name_attr}"
                    new_name = self._make_name_unique(prefixed_name, used_names)
                    attrs['name'] = new_name
                    renames[name_attr] = new_name
                if self.site_semi_transparent_palette:
                    attrs['rgba'] = self._next_site_palette_rgba()
                lines.append(f'{indent_str}<{tag} {self._attrs_to_str(attrs)}/>')
            elif tag == 'body':
                # Recursively handle nested bodies
                nested_name = name_attr.replace(base_name, instance_name) if name_attr else None
                if nested_name:
                    nested_name = self._make_name_unique(nested_name, used_names)
                    attrs = child.attrib.copy()
                    attrs['name'] = nested_name
                    renames[name_attr] = nested_name
                    lines.append(f'{indent_str}<{tag} {self._attrs_to_str(attrs)}>')
                    self._write_body_contents(child, lines, instance_name, base_name,
                                             used_names, indent + 2, renames)
                    lines.append(f'{indent_str}</{tag}>')
                else:
                    # No name, just copy
                    lines.append(f'{indent_str}<{tag} {self._attrs_to_str(child.attrib)}>')
                    self._write_body_contents(child, lines, instance_name, base_name,
                                             used_names, indent + 2, renames)
                    lines.append(f'{indent_str}</{tag}>')
            else:
                # Other elements (site, etc.)
                attrs = child.attrib.copy()
                if name_attr:
                    new_name = self._make_name_unique(
                        name_attr.replace(base_name, instance_name),
                        used_names
                    )
                    attrs['name'] = new_name
                    renames[name_attr] = new_name
                if len(child) == 0:
                    lines.append(f'{indent_str}<{tag} {self._attrs_to_str(attrs)}/>')
                else:
                    lines.append(f'{indent_str}<{tag} {self._attrs_to_str(attrs)}>')
                    # Recursively handle children
                    for subchild in child:
                        self._write_body_contents(subchild, lines, instance_name, base_name,
                                                 used_names, indent + 2, renames)
                    lines.append(f'{indent_str}</{tag}>')

    #: Attributes of an <equality> child that name something the body walk renamed.
    EQUALITY_REFS = ("joint1", "joint2", "body1", "body2",
                     "site1", "site2", "tendon1", "tendon2")
    #: The same, for <contact> children (<pair>, <exclude>).
    CONTACT_REFS = ("body1", "body2", "geom1", "geom2")

    def _collect_equalities(self, object_id: str, instance_name: str,
                            renames: Dict[str, str], used_names: set,
                            out: List[str]):
        """Emit this instance's <equality> children with their references rewritten."""
        self._collect_refs(self._parsed_equalities.get(object_id, ()), object_id,
                           instance_name, renames, used_names, out, self.EQUALITY_REFS)

    def _collect_refs(self, templates, object_id: str, instance_name: str,
                      renames: Dict[str, str], used_names: set, out: List[str],
                      ref_attrs):
        """Emit one instance's copies of a top-level section with references rewritten. A
        reference not in `renames` names something the asset does not define, so it raises."""
        for template in templates:
            elem = copy.deepcopy(template)
            for attr in ref_attrs:
                ref = elem.get(attr)
                if ref is None:
                    continue
                if ref not in renames:
                    raise ValueError(
                        f"{object_id}: <{elem.tag} {attr}=\"{ref}\"> names something the "
                        f"asset does not define (instance {instance_name!r})")
                elem.set(attr, renames[ref])
            if elem.get("name"):
                elem.set("name", self._make_name_unique(
                    elem.get("name").replace(object_id, instance_name), used_names))
            self._elem_to_lines(elem, out, indent=4)

    def _attrs_to_str(self, attrs: Dict[str, str]) -> str:
        """Convert attribute dict to XML attribute string."""
        return ' '.join(f'{k}="{v}"' for k, v in attrs.items())

    def _elem_to_lines(self, elem: ET.Element, lines: List[str], indent: int = 0):
        """Serialize an ElementTree element to XML lines with indentation."""
        indent_str = ' ' * indent
        attrs_str = self._attrs_to_str(elem.attrib)
        tag = elem.tag
        attrs_part = f' {attrs_str}' if attrs_str else ''
        if len(elem) == 0 and (elem.text is None or not (elem.text or '').strip()):
            lines.append(f'{indent_str}<{tag}{attrs_part}/>')
        else:
            lines.append(f'{indent_str}<{tag}{attrs_part}>')
            for child in elem:
                self._elem_to_lines(child, lines, indent + 2)
            lines.append(f'{indent_str}</{tag}>')

    def _extract_asset_section(self, xml_path: str) -> str:
        """Return the children of an XML file's <asset> section as text (without the <asset>
        tags), with file paths made absolute."""
        xml_path = self._resolve_path(xml_path)

        if not os.path.exists(xml_path):
            return ""

        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()

            # Find asset section
            asset = root.find('asset')
            if asset is None:
                return ""

            xml_abs = os.path.abspath(xml_path)
            object_xml_dir = os.path.dirname(xml_abs)

            asset_lines = []
            for child in asset:
                child_copy = copy.deepcopy(child)
                # Resolve mesh/texture paths so the scene loads from any working directory.
                self._absolutify_file_attrs(child_copy, object_xml_dir)
                child_str = ET.tostring(child_copy, encoding='unicode')
                lines = [line.strip() for line in child_str.split('\n') if line.strip()]
                formatted = '\n'.join(lines)
                asset_lines.append(formatted)

            return '\n'.join(asset_lines)
        except ET.ParseError as e:
            raise ValueError(f"object XML {xml_path} does not parse: {e}") from e
