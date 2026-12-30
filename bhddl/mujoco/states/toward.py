"""`toward`: obj1 faces an object or a scene cardinal direction."""

import numpy as np
import mujoco
from bhddl.errors import SamplingError
from bhddl.mujoco.scene.cardinal import CARDINAL_ID_TO_DIRECTION, RANDOM_DIRECTION
from bhddl.logic_base import BinaryAtomicFormula
from bhddl.mujoco.states.registry import State, register


class TowardPredicate(BinaryAtomicFormula):
    """obj1 faces an object or a scene cardinal direction."""
    predicate = 'toward'
    POSE_ONLY = True

    ANGLE_THRESHOLD = np.pi / 6.0
    SAMPLE_ANGLE_LIMIT = np.pi / 72.0
    SAMPLE_MARGIN = 1e-6
    POSITION_EPSILON = 1e-6

    @staticmethod
    def _validate_subpredicate(sub_predicate):
        if sub_predicate:
            raise ValueError("toward does not support subpredicates")

    def _target_center(self, obj2_id, body2_name):
        box = self.backend.utils.get_body_world_box(obj2_id, body2_name)
        if box is not None:
            return box.center
        return np.asarray(self.backend.data.xpos[obj2_id], dtype=float)

    def _target_direction(self, obj1_id, obj2_id, body2_name):
        cardinal = self.backend.utils.scene_cardinal_direction_xy(body2_name)
        if cardinal is not None:
            return cardinal, True

        origin_xy = np.asarray(self.backend.data.xpos[obj1_id, :2], dtype=float)
        direction_xy = self._target_center(obj2_id, body2_name)[:2] - origin_xy
        direction_norm = np.linalg.norm(direction_xy)
        if direction_norm < self.POSITION_EPSILON:
            return None, False
        return direction_xy / direction_norm, False

    def _evaluate(self, obj1_id, obj2_id, sub_predicate=None):
        self._validate_subpredicate(sub_predicate)
        if self.backend.model is None or self.backend.data is None:
            return False

        body1_name = self.backend.id_to_object.get(obj1_id)
        body2_name = (
            self.backend.id_to_object.get(obj2_id)
            or CARDINAL_ID_TO_DIRECTION.get(obj2_id)
        )
        if body1_name is None or body2_name is None:
            return False

        if body2_name == RANDOM_DIRECTION:
            # `random` means any heading is acceptable, so every heading satisfies it.
            return True
        direction_xy, _ = self._target_direction(
            obj1_id, obj2_id, body2_name
        )
        if direction_xy is None:
            return True

        forward_xy = self.backend.utils.semantic_forward_xy(
            obj1_id, body1_name
        )
        alignment = float(np.clip(np.dot(forward_xy, direction_xy), -1.0, 1.0))
        return bool(alignment >= np.cos(self.ANGLE_THRESHOLD) - 1e-12)

    def _sample(self, obj1_id, obj2_id, binary_state, sub_predicate=None):
        """Rotate obj1 inside or outside the Toward acceptance cone."""
        self._validate_subpredicate(sub_predicate)
        if self.backend.model is None or self.backend.data is None:
            return

        mujoco.mj_kinematics(self.backend.model, self.backend.data)

        body1_name = self.backend.id_to_object.get(obj1_id)
        body2_name = (
            self.backend.id_to_object.get(obj2_id)
            or CARDINAL_ID_TO_DIRECTION.get(obj2_id)
        )
        if body1_name is None or body2_name is None:
            raise SamplingError(
                f"toward: unresolved body (obj1 id={obj1_id}->{body1_name}, "
                f"obj2 id={obj2_id}->{body2_name})")
        if not self.backend.utils.is_movable_body(obj1_id):
            raise SamplingError(f"toward: '{body1_name}' is not movable")

        if body2_name == RANDOM_DIRECTION:
            # Uniform yaw about WORLD z; rotate_body_about_world_z leaves the other axes alone.
            if not binary_state:
                raise SamplingError(
                    "toward: `(not (toward x random))` asks for a heading that is not any "
                    "heading, which no orientation can satisfy")
            self.backend.utils.rotate_body_about_world_z(
                obj1_id, float(self.backend.rng.uniform(-np.pi, np.pi)))
            return

        direction_xy, is_cardinal = self._target_direction(
            obj1_id, obj2_id, body2_name
        )
        if direction_xy is None:
            raise SamplingError(
                f"toward: '{body2_name}' sits at the same XY as the robot, so there is "
                f"no direction to face")

        if is_cardinal:
            angular_error = 0.0 if binary_state else np.pi
        elif binary_state:
            limit = self.SAMPLE_ANGLE_LIMIT - self.SAMPLE_MARGIN
            angular_error = self.backend.rng.uniform(-limit, limit)
        else:
            magnitude = self.backend.rng.uniform(
                self.ANGLE_THRESHOLD + self.SAMPLE_MARGIN, np.pi
            )
            sign = -1.0 if self.backend.rng.integers(0, 2) == 0 else 1.0
            angular_error = sign * magnitude

        target_angle = np.arctan2(direction_xy[1], direction_xy[0])
        desired_angle = target_angle + angular_error
        desired_forward = np.array([
            np.cos(desired_angle), np.sin(desired_angle)
        ])
        current_forward = self.backend.utils.semantic_forward_xy(
            obj1_id, body1_name
        )
        cross = current_forward[0] * desired_forward[1] - current_forward[1] * desired_forward[0]
        dot = np.dot(current_forward, desired_forward)
        delta_yaw = np.arctan2(cross, dot)
        self.backend.utils.rotate_body_about_world_z(obj1_id, delta_yaw)


register(State(
    name='toward',
    predicates={'toward': TowardPredicate},
    doc='the robot faces an object or a cardinal direction',
))
