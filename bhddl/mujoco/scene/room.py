"""Room-level scene composition.

Selects the scene builder for a task, builds the room, and applies the default
simulation settings. Depends only on the scene builders and the assets, never on the
robot.
"""

import json
import logging
import os
from pathlib import Path
from bhddl.config import TASK_TO_SCENE_MAPPING_PATH
import xml.etree.ElementTree as ET
from typing import Dict, Any

from bhddl.mujoco.scene.builders.scene_builder import SceneBuilder

log = logging.getLogger("bhddl")


# Ground friction the policies were tuned against; priority=1 makes it win over a vendor floor's.
GROUND_FRICTION = "1.6"
GROUND_PRIORITY = "1"
SCENE_BUILDERS = {
    "SceneBuilder": SceneBuilder,
}


def _get_scene_builder_for_task(task_name: str):
    """Resolve task_name through task_to_scene_mapping.json to (builder class, kwargs, scene_type).

    A scene maps to a builder class name, or to {"builder": name, ...kwargs for its constructor}.
    """
    mapping_file = Path(TASK_TO_SCENE_MAPPING_PATH)
    with open(mapping_file, 'r') as f:
        config = json.load(f)

    task_to_scene = config.get("task_to_scene_mapping", {})
    scene_to_builder = config.get("scene_to_builder_mapping", {})

    if task_name not in task_to_scene:
        raise ValueError(
            f"no scene mapping for task {task_name!r} in task_to_scene_mapping.json "
            f"(known tasks: {sorted(task_to_scene)})")
    scene_type = task_to_scene[task_name]

    if scene_type not in scene_to_builder:
        raise ValueError(
            f"no builder mapping for scene type {scene_type!r} "
            f"(known scenes: {sorted(scene_to_builder)})")
    spec = scene_to_builder[scene_type]

    if isinstance(spec, str):
        builder_class_name, builder_kwargs = spec, {}
    else:
        builder_kwargs = dict(spec)
        builder_class_name = builder_kwargs.pop("builder", None)
        if builder_class_name is None:
            raise ValueError(
                f"scene type {scene_type!r} maps to an object without a \"builder\" key")

    if builder_class_name not in SCENE_BUILDERS:
        raise ValueError(
            f"unknown scene builder {builder_class_name!r} "
            f"(registered: {sorted(SCENE_BUILDERS)})")
    return SCENE_BUILDERS[builder_class_name], builder_kwargs, scene_type


def compose_scene(
    task_name,
    robot_file: str = 'g1_29dof_with_twist2_neck.xml'
) -> str:
    """Compose the room for a task and apply the simulation settings; returns the MJCF string.

    The robot is merged later, by ``bhddl.mujoco.scene.scene``. `robot_file` is unused (kept for callers).
    """
    builder_class, builder_kwargs, _ = _get_scene_builder_for_task(task_name)

    builder = builder_class(**builder_kwargs)
    builder.build_scene()

    scene_xml_str = builder.generate_xml()
    scene_tree = ET.fromstring(scene_xml_str)

    simulation_settings = _get_default_simulation_settings()

    # A scene that ships its own floor must not also get the procedural plane: two coplanar
    # floors double every resting contact.
    if getattr(builder, "provides_ground", False):
        simulation_settings['worldbody']['geoms'] = [
            g for g in simulation_settings['worldbody']['geoms'] if g.get('name') != 'floor']

    _apply_simulation_settings(scene_tree, simulation_settings)
    _add_ground_boxes(scene_tree, getattr(builder, "ground_boxes", ()))

    xml_string = ET.tostring(scene_tree, encoding='unicode')
    return xml_string


def _add_ground_boxes(scene_tree: ET.Element, boxes) -> None:
    """Add box colliders for walkable surfaces the vendor only drew.

    Each box is ``{"name", "min": [x, y, z], "max": [x, y, z]}`` in world metres; ``"standable":
    false`` keeps the contact at priority 0, so `onfloor` will not place anything over it.
    """
    worldbody = scene_tree.find('worldbody')
    for box in boxes:
        lo, hi = [float(v) for v in box['min']], [float(v) for v in box['max']]
        ET.SubElement(worldbody, 'geom', {
            'name': box['name'],
            'type': 'box',
            'pos': ' '.join(f'{(a + b) / 2:g}' for a, b in zip(lo, hi)),
            'size': ' '.join(f'{(b - a) / 2:g}' for a, b in zip(lo, hi)),
            'group': '3',
            'contype': '1',
            'conaffinity': '0',
            'condim': '3',
            'friction': GROUND_FRICTION,
            'priority': GROUND_PRIORITY if box.get('standable', True) else '0',
            'rgba': '1 1 1 0.5',
        })


# Constraint solver override; unset leaves whatever <option> the robot XML brought.
BH_SOLVER_ENV = "BH_PHYSICS_SOLVER"
_SOLVERS = {"pgs": "PGS", "newton": "Newton", "cg": "CG"}

# Solver residual tolerance override (MuJoCo default 1e-8); unset leaves the robot XML's.
BH_TOLERANCE_ENV = "BH_PHYSICS_TOLERANCE"


def apply_solver_choice(scene_tree: ET.Element) -> None:
    """Override <option solver=...> from BH_PHYSICS_SOLVER, if it is set.

    Call AFTER the robot is merged: it brings its own <option>, which is edited in place.
    """
    want = (os.environ.get(BH_SOLVER_ENV) or "").strip().lower()
    if not want:
        return
    if want not in _SOLVERS:
        raise ValueError(
            f"{BH_SOLVER_ENV}={want!r} is not one of {sorted(_SOLVERS)}")
    opt = scene_tree.find("option")
    if opt is None:
        opt = ET.SubElement(scene_tree, "option")
    opt.set("solver", _SOLVERS[want])
    log.info("constraint solver: %s (from %s)", _SOLVERS[want], BH_SOLVER_ENV)


def apply_tolerance_choice(scene_tree: ET.Element) -> None:
    """Override <option tolerance=...> from BH_PHYSICS_TOLERANCE, if it is set.

    Same contract as apply_solver_choice: unset leaves whatever the robot XML brought,
    one <option> element edited in place.
    """
    want = (os.environ.get(BH_TOLERANCE_ENV) or "").strip()
    if not want:
        return
    try:
        value = float(want)
    except ValueError:
        raise ValueError(f"{BH_TOLERANCE_ENV}={want!r} is not a number")
    if not 0.0 < value < 1.0:
        raise ValueError(f"{BH_TOLERANCE_ENV}={want!r} must be in (0, 1)")
    opt = scene_tree.find("option")
    if opt is None:
        opt = ET.SubElement(scene_tree, "option")
    opt.set("tolerance", repr(value))
    log.info("solver tolerance: %g (from %s)", value, BH_TOLERANCE_ENV)

BH_SLEEP_ENV = "BH_PHYSICS_SLEEP"
_FALSEY = {"0", "off", "false", "no"}


def apply_sleep_choice(scene_tree: ET.Element) -> None:
    """Enable tree sleeping unless BH_PHYSICS_SLEEP says otherwise.

    Same contract as apply_solver_choice: called after the robot is merged, one <option>
    element edited in place.
    """
    want = (os.environ.get(BH_SLEEP_ENV) or "").strip().lower()
    if want in _FALSEY:
        log.info("tree sleeping: OFF (from %s)", BH_SLEEP_ENV)
        return
    opt = scene_tree.find("option")
    if opt is None:
        opt = ET.SubElement(scene_tree, "option")
    flag = opt.find("flag")
    if flag is None:
        flag = ET.SubElement(opt, "flag")
    flag.set("sleep", "enable")


def _get_default_simulation_settings() -> Dict[str, Any]:
    """Default MuJoCo visual/size/statistic settings (high-quality render preset)."""
    return {
        'size': {
            # The arena must survive layout DRAFTS too (a rejected draw is still computed);
            # an overflow aborts the process.
            'memory': '512M'
        },
        'statistic': {
            'center': '1.0 0.7 1.0',
            'extent': '0.8'
        },
        'visual': {
            'quality': {
                'shadowsize': '16384',
                'offsamples': '4',
                'numslices': '64',
                'numstacks': '64',
                'numquads': '16'
            },
            'headlight': {
                'diffuse': '0.6 0.6 0.6',
                'ambient': '0.4 0.4 0.4',
                'specular': '0.9 0.9 0.9',
                'active': '1'
            },
            'rgba': {
                'haze': '0.1 0.15 0.2 1'
            },
            'map': {
                'znear': '0.01',
                'zfar': '100',
                'fogstart': '30',
                'fogend': '60'
            },
            'global': {
                'offwidth': '3840',
                'offheight': '2160',
                'elevation': '-20',
                'azimuth': '120',
                'fovy': '45'
            }
        },
        'asset': {
            'textures': [
                {'type': 'skybox', 'builtin': 'gradient', 'rgb1': '1 1 1', 'rgb2': '1 1 1', 'width': '800', 'height': '800'},
                {'type': '2d', 'name': 'groundplane', 'builtin': 'checker', 'mark': 'edge', 'rgb1': '1 1 1', 'rgb2': '1 1 1', 'markrgb': '0 0 0', 'width': '300', 'height': '300'}
            ],
            'materials': [
                {'name': 'groundplane', 'texture': 'groundplane', 'texuniform': 'true', 'texrepeat': '5 5', 'reflectance': '0'}
            ]
        },
        'worldbody': {
            'geoms': [
                {'name': 'floor', 'size': '0 0 0.01', 'type': 'plane', 'material': 'groundplane', 'contype': '1', 'conaffinity': '0', 'priority': GROUND_PRIORITY, 'friction': GROUND_FRICTION, 'condim': '3'}
            ],
            'lights': [
                {'diffuse': '.5 .5 .5', 'pos': '0 0 5', 'dir': '0 0 -1', 'castshadow': 'true'}
            ]
        }
    }


def _apply_simulation_settings(scene_tree: ET.Element, settings: Dict[str, Any]) -> None:
    """Append <size>, <statistic>, <visual>, <asset> and <worldbody> built from `settings`."""
    if 'size' in settings:
        size_elem = ET.SubElement(scene_tree, 'size')
        for key, value in settings['size'].items():
            size_elem.set(key, str(value))

    if 'statistic' in settings:
        stat_elem = ET.SubElement(scene_tree, 'statistic')
        for key, value in settings['statistic'].items():
            stat_elem.set(key, str(value))

    if 'visual' in settings:
        visual_elem = ET.SubElement(scene_tree, 'visual')
        visual_settings = settings['visual']

        if 'quality' in visual_settings:
            quality_elem = ET.SubElement(visual_elem, 'quality')
            for key, value in visual_settings['quality'].items():
                quality_elem.set(key, str(value))

        if 'headlight' in visual_settings:
            headlight_elem = ET.SubElement(visual_elem, 'headlight')
            for key, value in visual_settings['headlight'].items():
                headlight_elem.set(key, str(value))

        if 'rgba' in visual_settings:
            rgba_elem = ET.SubElement(visual_elem, 'rgba')
            for key, value in visual_settings['rgba'].items():
                rgba_elem.set(key, str(value))

        if 'map' in visual_settings:
            map_elem = ET.SubElement(visual_elem, 'map')
            for key, value in visual_settings['map'].items():
                map_elem.set(key, str(value))

        if 'global' in visual_settings:
            global_elem = ET.SubElement(visual_elem, 'global')
            for key, value in visual_settings['global'].items():
                global_elem.set(key, str(value))

    if 'asset' in settings:
        asset_elem = ET.SubElement(scene_tree, 'asset')
        asset_settings = settings['asset']

        if 'textures' in asset_settings:
            for tex in asset_settings['textures']:
                tex_elem = ET.SubElement(asset_elem, 'texture')
                for key, value in tex.items():
                    tex_elem.set(key, str(value))

        if 'materials' in asset_settings:
            for mat in asset_settings['materials']:
                mat_elem = ET.SubElement(asset_elem, 'material')
                for key, value in mat.items():
                    mat_elem.set(key, str(value))

    if 'worldbody' in settings:
        worldbody_elem = ET.SubElement(scene_tree, 'worldbody')
        worldbody_settings = settings['worldbody']

        if 'geoms' in worldbody_settings:
            for geom in worldbody_settings['geoms']:
                geom_elem = ET.SubElement(worldbody_elem, 'geom')
                for key, value in geom.items():
                    geom_elem.set(key, str(value))

        if 'lights' in worldbody_settings:
            for light in worldbody_settings['lights']:
                light_elem = ET.SubElement(worldbody_elem, 'light')
                for key, value in light.items():
                    light_elem.set(key, str(value))
