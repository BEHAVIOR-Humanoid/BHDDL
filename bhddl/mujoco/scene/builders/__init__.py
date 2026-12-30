"""Scene builders for MuJoCo XML composition.

``SceneBuilder`` composes a room from a layout (``assets/scenes/<scene>/layout.json``) plus
per-object XML; a scene needs a Python subclass only if a layout file cannot express it.
"""

from .scene_builder import SceneBuilder, ObjectDefinition, ObjectInstance

__all__ = [
    'SceneBuilder',
    'ObjectDefinition',
    'ObjectInstance',
]
