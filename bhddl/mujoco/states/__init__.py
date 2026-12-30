"""One module per object state: the predicate that reads it and, where physics alone does not
produce it, the mechanism that drives it (a `Mechanism` from `base`, with `rebind()`,
`reset()` and `advance()`). Each module registers itself in `registry`; the backend builds its
predicate table and mechanism list from there, so a new state is one module here plus its
`prop_param_annots/<key>.yaml`.

The import order below IS the order mechanisms rebind, reset and advance in. A mechanism that
reads another's output in the same pass declares it in `State.after` (flip reads heat's sear,
pour reads attach's mounts); `registry.check_order` enforces it.
"""
from bhddl.mujoco.states import registry  # noqa: F401
from bhddl.mujoco.states import dusty  # noqa: F401
from bhddl.mujoco.states import conveyor  # noqa: F401
from bhddl.mujoco.states import cooked  # noqa: F401
from bhddl.mujoco.states import scanned  # noqa: F401
from bhddl.mujoco.states import attached  # noqa: F401
from bhddl.mujoco.states import filled  # noqa: F401
from bhddl.mujoco.states import sliced  # noqa: F401
from bhddl.mujoco.states import shaken  # noqa: F401
from bhddl.mujoco.states import flipped  # noqa: F401
from bhddl.mujoco.states import taped  # noqa: F401
from bhddl.mujoco.states import squeezed  # noqa: F401
from bhddl.mujoco.states import nudge  # noqa: F401
from bhddl.mujoco.states import robot_vacuum  # noqa: F401
from bhddl.mujoco.states import vacuumed  # noqa: F401
from bhddl.mujoco.states import weigh  # noqa: F401
from bhddl.mujoco.states import ontop  # noqa: F401
from bhddl.mujoco.states import inside  # noqa: F401
from bhddl.mujoco.states import under  # noqa: F401
from bhddl.mujoco.states import nextto  # noqa: F401
from bhddl.mujoco.states import onfloor  # noqa: F401
from bhddl.mujoco.states import grasped  # noqa: F401
from bhddl.mujoco.states import openness  # noqa: F401
from bhddl.mujoco.states import upright  # noqa: F401
from bhddl.mujoco.states import alike  # noqa: F401
from bhddl.mujoco.states import toward  # noqa: F401
from bhddl.mujoco.states import sampled  # noqa: F401
from bhddl.mujoco.states import absent  # noqa: F401
from bhddl.mujoco.states import toggled_on  # noqa: F401

__all__ = ["registry"] + ['dusty', 'conveyor', 'cooked', 'scanned', 'attached', 'filled', 'sliced', 'shaken', 'flipped', 'taped', 'squeezed', 'nudge', 'robot_vacuum', 'vacuumed', 'weigh', 'ontop', 'inside', 'under', 'nextto', 'onfloor', 'grasped', 'openness', 'upright', 'alike', 'toward', 'sampled', 'absent', 'toggled_on']

registry.check_order()
