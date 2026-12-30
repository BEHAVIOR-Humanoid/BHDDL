"""Scene-relative cardinal direction constants."""

import numpy as np


SCENE_CARDINAL_FRAME_BODY = "scene_cardinal_frame"

# Negative sentinel IDs distinguish symbolic directions from MuJoCo bodies.
#: A direction word with no fixed XY: `(toward x random)` draws a fresh yaw per episode.
RANDOM_DIRECTION = "random"

CARDINAL_DIRECTION_IDS = {
    "north": -1001,
    "east": -1002,
    "south": -1003,
    "west": -1004,
    RANDOM_DIRECTION: -1005,
}
CARDINAL_ID_TO_DIRECTION = {
    direction_id: name for name, direction_id in CARDINAL_DIRECTION_IDS.items()
}

CARDINAL_LOCAL_XY = {
    "north": np.array([0.0, 1.0]),
    "east": np.array([1.0, 0.0]),
    "south": np.array([0.0, -1.0]),
    "west": np.array([-1.0, 0.0]),
}
