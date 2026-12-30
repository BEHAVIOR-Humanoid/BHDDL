"""Names the stack agrees on: BEHAVIOR's own synsets for the agent and the floor, and the
robot root body (the G1's pelvis), imported rather than spelled out."""
import re

AGENT_SYNSET = "agent.n.01"
FLOOR_SYNSET = "floor.n.01"

ROBOT_ROOT_BODY = "pelvis"
_FLOOR_BODY = "floor"

_NON_OBJECT_BODIES = frozenset({ROBOT_ROOT_BODY, _FLOOR_BODY})


def is_non_object_body(body_name: str) -> bool:
    """True for a body a task may reference but cannot manipulate: the robot and the ground."""
    return body_name in _NON_OBJECT_BODIES


_INSTANCE_SUFFIX = re.compile(r"_\d+$")


def asset_stem(body_name):
    """A body name with its instance suffix stripped: crushed_water_bottle_7 -> crushed_water_bottle."""
    return _INSTANCE_SUFFIX.sub("", str(body_name)) if body_name else ""


def site_stem(site_name):
    """A site name without its instance prefix and index: `pot_2_inside_1` -> `pot_inside`,
    `shelf_1_ontop_3__a` -> `shelf_ontop`. The `__` tail is a per-scene disambiguator the
    assembly adds; what precedes the last `_` is the affordance the asset declared."""
    return site_name.split("__")[0].rsplit("_", 1)[0]
