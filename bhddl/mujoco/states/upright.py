"""Which local axis of an asset points up at identity, and the rotation that stands it up."""

from bhddl.naming import asset_stem
import numpy as np
import mujoco
from bhddl.errors import SamplingError
from bhddl.logic_base import UnaryAtomicFormula
from bhddl.mujoco.states.registry import State, register


#: Body-frame wxyz quaternion carrying local axis i (0=x, 1=y, 2=z) onto local +z.
_SQRT_HALF = float(np.sqrt(0.5))
STAND_AXIS_QUAT = (
    np.array([_SQRT_HALF, 0.0, -_SQRT_HALF, 0.0]),
    np.array([_SQRT_HALF, _SQRT_HALF, 0.0, 0.0]),
    np.array([1.0, 0.0, 0.0, 0.0]),
)

#: Assets whose identity pose is not z-up, keyed by asset stem: the local axis (0=x, 1=y) along them.
# Listed per asset, not derived from the bounding box: a handle is not an axis to stand on.
UP_AXIS_AT_IDENTITY = {
    # 0.090 x 0.214 x 0.095: authored lying down along local y.
    "crushed_water_bottle": 1,
}

def identity_up_axis(body_name):
    """Which LOCAL axis points up when this asset sits at identity. 2 (z) unless listed."""
    return UP_AXIS_AT_IDENTITY.get(asset_stem(body_name), 2)


def stand_up_correction(body_name):
    """Body-frame quaternion standing this asset up, or None when identity already does."""
    axis = identity_up_axis(body_name)
    return None if axis == 2 else STAND_AXIS_QUAT[axis]


class UprightPredicate(UnaryAtomicFormula):
    """The object stands on its end: its LONGEST bounding-box axis is vertical (either end
    counts) within ANGLE_THRESHOLD. A shape with no distinguished long axis is upright by
    definition. Write `(upright x)` AFTER any placement atom for x: `inside` and `onfloor`
    write an orientation without composing, so they discard what this predicate set."""

    predicate = 'upright'
    POSE_ONLY = True

    #: Max lean of the long axis from vertical, rad (15 deg).
    ANGLE_THRESHOLD = np.pi / 12.0
    EPS = 1e-9

    def _long_axis(self, body_name):
        """Which LOCAL axis of this asset points up, from `identity_up_axis` (the same table
        `inside` stands objects up with). Never None: an unlisted asset's up is local z."""
        return identity_up_axis(body_name)

    def _axis_in_world(self, obj_id, axis):
        quat = self.backend.utils.get_body_quaternion(obj_id)
        if quat is None:
            return None
        rotation = self.backend.utils._quat_to_matrix(np.asarray(quat, dtype=float))
        return np.asarray(rotation[:, axis], dtype=float)

    def _evaluate(self, obj_id, sub_predicate=None):
        if sub_predicate:
            raise ValueError(f"upright takes no sub-predicate, got {sub_predicate}")
        if self.backend.model is None or self.backend.data is None:
            return False
        body_name = self.backend.id_to_object.get(obj_id)
        if body_name is None:
            return False
        direction = self._axis_in_world(obj_id, self._long_axis(body_name))
        if direction is None:
            return False
        norm = float(np.linalg.norm(direction))
        if norm <= self.EPS:
            return False
        lean = abs(float(direction[2]) / norm)
        return bool(lean >= np.cos(self.ANGLE_THRESHOLD) - 1e-12)

    def _sample(self, obj_id, binary_state, sub_predicate=None):
        """Turn the long axis vertical, or horizontal for the negation, by the MINIMAL
        rotation, so the body's heading about world z is preserved."""
        if sub_predicate:
            raise ValueError(f"upright takes no sub-predicate, got {sub_predicate}")
        if self.backend.model is None or self.backend.data is None:
            return
        body_name = self.backend.id_to_object.get(obj_id)
        if body_name is None:
            raise SamplingError(f"upright: unresolved body (id={obj_id})")
        if not self.backend.utils.is_movable_body(obj_id):
            raise SamplingError(f"upright: '{body_name}' is not movable")

        current = self._axis_in_world(obj_id, self._long_axis(body_name))
        norm = float(np.linalg.norm(current)) if current is not None else 0.0
        if norm <= self.EPS:
            raise SamplingError(f"upright: '{body_name}' has a degenerate orientation")
        current = current / norm

        if binary_state:
            target = np.array([0.0, 0.0, 1.0 if float(current[2]) >= 0.0 else -1.0])
        else:
            horizontal = np.array([float(current[0]), float(current[1]), 0.0])
            h_norm = float(np.linalg.norm(horizontal))
            target = horizontal / h_norm if h_norm > self.EPS else np.array([1.0, 0.0, 0.0])
        self._rotate_axis_to(obj_id, current, target)

    def _rotate_axis_to(self, obj_id, current, target):
        """Apply the minimal world rotation carrying `current` onto `target`."""
        utils = self.backend.utils
        dot = float(np.clip(np.dot(current, target), -1.0, 1.0))
        if dot >= 1.0 - 1e-12:
            return
        if dot <= -1.0 + 1e-12:
            # Antiparallel: the rotation axis is not unique, so any perpendicular will do.
            helper = np.array([0.0, 1.0, 0.0]) if abs(float(current[0])) > 0.9 \
                else np.array([1.0, 0.0, 0.0])
            rot_axis = np.cross(current, helper)
            angle = np.pi
        else:
            rot_axis = np.cross(current, target)
            angle = float(np.arccos(dot))
        axis_norm = float(np.linalg.norm(rot_axis))
        if axis_norm <= self.EPS:
            return
        rot_axis = rot_axis / axis_norm

        half = 0.5 * angle
        delta = np.concatenate(([np.cos(half)], np.sin(half) * rot_axis))
        quaternion = utils._multiply_quaternions(
            delta, np.asarray(self.backend.data.xquat[int(obj_id)], dtype=float))
        q_norm = float(np.linalg.norm(quaternion))
        if q_norm <= self.EPS:
            raise SamplingError("upright: produced a zero quaternion")
        utils.set_body_quaternion(obj_id, quaternion / q_norm)
        mujoco.mj_kinematics(self.backend.model, self.backend.data)


register(State(
    name='upright',
    predicates={'upright': UprightPredicate},
    doc='the authored up axis points up',
))
