"""What every mechanism manager shares: it borrows the backend and reads the live
model/data through it, so a manager never holds a stale MjModel of its own."""
from collections.abc import Mapping



class Mechanism:
    """Base of every mechanism manager: borrows the backend and reads its live model and data."""

    def __init__(self, backend):
        self.backend = backend

    @property
    def model(self):
        return self.backend.model

    @property
    def data(self):
        return self.backend.data


def child_bodies(model, body_id):
    """Ids of the bodies whose parent is `body_id`, ascending. MuJoCo numbers a child after
    its parent, so the scan starts just past it."""
    body_id = int(body_id)
    return [bid for bid in range(body_id + 1, model.nbody) if int(model.body_parentid[bid]) == body_id]


def known_config(config, defaults, state):
    """`config` as a dict, checked to be a mapping whose keys are all in `defaults`.

    For the small states (flippable, shakeable) whose config is a handful of numbers: a typo
    in a key must not silently leave the default in place.
    """
    if not isinstance(config, Mapping):
        raise ValueError(f"{state} state configuration must be an object")
    unknown = set(config) - set(defaults)
    if unknown:
        raise ValueError(f"{state} state configuration has unknown keys {sorted(unknown)}")
    return dict(config)
