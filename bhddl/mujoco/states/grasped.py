"""`grasped`, `pickupfrom` and `release`: what the robot's hand holds, took from where, and let go."""

from bhddl.naming import ROBOT_ROOT_BODY, FLOOR_SYNSET, site_stem
import numpy as np
import mujoco
from bhddl.errors import SamplingError
from bhddl.logic_base import BinaryAtomicFormula, UnaryAtomicFormula
from bhddl.mujoco.states.onfloor import OnFloorPredicate
from bhddl.mujoco.states.ontop import OntopPredicate
from bhddl.mujoco.states.inside import InsidePredicate
from bhddl.mujoco.states.placement import _site_owner_body
from bhddl.mujoco.states.registry import State, register


class GrabPredicate(UnaryAtomicFormula):
    """grasped(obj): agent hand is near the grab region of obj."""
    predicate = 'grasped'
    POSE_ONLY = True
    HAND_PROXIMITY_THRESHOLD = 0.04 # metres

    def _grab_sites(self, body_name):
        """Every `grab_N` site the asset authored, sorted; matched on the site stem because names
        come back instance-prefixed."""
        names = [n for n in (self.backend.region_manager.get_all_site_names(body_name) or [])
                 if n and site_stem(n).endswith('grab')]
        return sorted(names)

    def _is_hand_near_grab_site(self, obj_id):
        """True if any fingertip is within HAND_PROXIMITY_THRESHOLD of any grab site."""
        finger_ids = self.backend.finger_body_ids
        if not finger_ids:
            return False
        data = self.backend.data
        obj_body_name = self.backend.id_to_object.get(obj_id)
        if obj_body_name is None:
            return False
        rm = self.backend.region_manager
        for site_name in self._grab_sites(obj_body_name):
            for fid in finger_ids:
                dist = rm.min_distance_to_site_surface(
                    data.xpos[fid], obj_body_name, data.xpos[obj_id],
                    data.xquat[obj_id], site_name
                )
                if dist < self.HAND_PROXIMITY_THRESHOLD:
                    return True
        return False

    def _evaluate(self, obj_id, sub_predicate=None):
        if self.backend.model is None or self.backend.data is None:
            return False
        # No mj_forward here: TaskEvaluator.evaluate forwards once before the goal tree.
        return self._is_hand_near_grab_site(obj_id)

    def _sample(self, obj_id, binary_state, sub_predicate=None):
        if self.backend.model is None or self.backend.data is None:
            raise SamplingError("grasped: MuJoCo model or data is unavailable")
        body2_name = self.backend.id_to_object.get(obj_id)
        if not binary_state:
            raise SamplingError(
                f"grasped cannot be sampled negatively: the robot NOT reaching "
                f"'{body2_name}' is not a placement")
        pelvis_id = mujoco.mj_name2id(self.backend.model, mujoco.mjtObj.mjOBJ_BODY,
                                      ROBOT_ROOT_BODY)
        if pelvis_id < 0:
            raise SamplingError(f"grasped: the scene has no robot body {ROBOT_ROOT_BODY!r}")
        pos2 = self.backend.data.xpos[obj_id]
        quat2 = self.backend.data.xquat[obj_id]
        pos1 = self.backend.data.xpos[pelvis_id].copy()
        if body2_name is None:
            raise SamplingError(f"grasped: body id {obj_id} is not a task object")
        sites = self._grab_sites(body2_name)
        if not sites:
            raise SamplingError(f"grasped: {body2_name!r} has no grab site to stand beside")
        for site_name in sites:
            site_info = self.backend.region_manager.get_site_info(body2_name, site_name)
            if site_info is None:
                continue
            world_bounds = self.backend.region_manager.transform_site_to_world(
                site_info['pos'], site_info['size'], pos2, quat2
            )
            clipped = self.backend.region_manager.clip_3d_bounds(
                world_bounds, ROBOT_ROOT_BODY,
                self.backend.data.xquat[pelvis_id] if self.backend.data is not None else np.array([1.0, 0.0, 0.0, 0.0])
            )
            min_b = np.array(clipped['min'])
            max_b = np.array(clipped['max'])
            sampled_xy = self.backend.rng.uniform(min_b[:2], max_b[:2])
            self.backend.utils.place_body_at_position(
                ROBOT_ROOT_BODY, pelvis_id, np.array([sampled_xy[0], sampled_xy[1], pos1[2]])
            )
            mujoco.mj_kinematics(self.backend.model, self.backend.data)
            return


class PickupFromPredicate(BinaryAtomicFormula):
    """pickupfrom(obj1, obj2): a hand takes obj1 off obj2.

    The default uses bounding-box proximity and `_has_left`. With (lift), check
    fingertip collision geometry and vertical clearance above the support.
    """
    predicate = 'pickupfrom'
    POSE_ONLY = True

    HAND_PROXIMITY_THRESHOLD = 0.04 # metres
    LIFT_FINGERTIP_GAP = 0.005  # metres

    def __init__(self, scope, backend, body, object_map):
        super().__init__(scope, backend, body, object_map)
        # The predicates `_has_left` negates; instances, so their constants resolve where they are defined.
        self._ontop = OntopPredicate(scope, backend, body, object_map)
        self._inside = InsidePredicate(scope, backend, body, object_map)
        self._onfloor = OnFloorPredicate(scope, backend, body, object_map)

    def _is_hand_near_object(self, target_body_id):
        """True if any fingertip is within HAND_PROXIMITY_THRESHOLD of the object surface."""
        finger_ids = self.backend.finger_body_ids
        if not finger_ids:
            return False
        data = self.backend.data
        obj_body_name = self.backend.id_to_object.get(target_body_id)
        if obj_body_name is None:
            return False
        for fid in finger_ids:
            dist = self.backend.region_manager.min_distance_to_bbox_surface(
                data.xpos[fid], obj_body_name, data.xpos[target_body_id], data.xquat[target_body_id]
            )
            if dist < self.HAND_PROXIMITY_THRESHOLD:
                return True
        return False

    #: `(arm)` also accepts contact with any part of the robot.
    ARM_SUBPREDICATE = 'arm'
    #: `(lift)` requires vertical clearance even past the edge of a placement site.
    LIFT_SUBPREDICATE = 'lift'

    def _is_robot_touching(self, target_body_id):
        """True if any geom of the robot's tree is in contact with obj1's tree."""
        model, data = self.backend.model, self.backend.data
        root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ROBOT_ROOT_BODY)
        if root < 0:
            return False
        tree = lambda gid: int(model.body_rootid[model.geom_bodyid[gid]])
        want = int(model.body_rootid[target_body_id])
        for i in range(data.ncon):
            g1, g2 = int(data.contact.geom1[i]), int(data.contact.geom2[i])
            if g1 < 0 or g2 < 0:
                continue                    # a flex (cloth) side has no geom
            a, b = tree(g1), tree(g2)
            if (a == root and b == want) or (b == root and a == want):
                return True
        return False

    def _evaluate(self, obj1_id, obj2_id, sub_predicate=None):
        if self.backend.model is None or self.backend.data is None:
            return False

        # No mj_forward here (TaskEvaluator.evaluate already forwarded; state is unchanged).

        names = ([sub_predicate] if isinstance(sub_predicate, str)
                 else list(sub_predicate or ()))
        unknown = [n for n in names if n not in (self.ARM_SUBPREDICATE, self.LIFT_SUBPREDICATE)]
        if unknown:
            raise ValueError(f"pickupfrom takes only (arm) and (lift), got {names}")

        arm_contact = self.ARM_SUBPREDICATE in names and self._is_robot_touching(obj1_id)
        if self.LIFT_SUBPREDICATE in names:
            if not arm_contact and not self.backend.utils.fingertip_within(obj1_id, self.LIFT_FINGERTIP_GAP):
                return False
            return self._lifted_above(obj1_id, obj2_id)
        return (arm_contact or self._is_hand_near_object(obj1_id)) and self._has_left(obj1_id, obj2_id)

    def _lifted_above(self, item, support):
        """Clear the highest tabletop, including gaps between its placement regions."""
        backend = self.backend
        name = backend.id_to_object.get(support)
        if not name:
            return False
        bottom = backend.utils.lowest_collision_point(item, (0.0, 0.0, 1.0))
        if bottom is None:
            return False
        rm, data = backend.region_manager, backend.data
        heights = []
        for site in rm.resolve_ontop_sites(name):
            owner = _site_owner_body(backend.model, support, name, site)
            bounds = rm.get_ontop_site_world_bounds(name, site, data.xpos[owner], data.xquat[owner])
            if bounds is not None:
                heights.append(bounds["z_max"])
        return bool(heights) and bottom[2] > max(heights) + self._ontop.ONTOP_Z_TOL_ABOVE

    def _has_left(self, obj1_id, obj2_id):
        """obj1 no longer rests on obj2 by the predicates that define "rests on": `inside`, `ontop`'s geometry
        (`_on_surface`, without the contact veto) or, for the floor, any standable level.
        Every surface and cavity of obj2 counts; a support with neither kind of site keeps the bbox overlap test.
        """
        body1_name = self.backend.id_to_object.get(obj1_id)
        body2_name = self.backend.id_to_object.get(obj2_id)
        if body1_name is None or body2_name is None:
            return False
        if self.backend.id_to_synset.get(int(obj2_id)) == FLOOR_SYNSET:
            return not self._onfloor._on_any_level(obj1_id)
        rm = self.backend.region_manager
        if not rm.resolve_ontop_sites(body2_name) and not rm.resolve_inside_sites(body2_name):
            data = self.backend.data
            return not rm.bboxes_overlap(
                body1_name, data.xpos[obj1_id], data.xquat[obj1_id],
                body2_name, data.xpos[obj2_id], data.xquat[obj2_id],
            )
        return not (self._inside._evaluate(obj1_id, obj2_id)
                    or self._ontop._on_surface(obj1_id, obj2_id))

    def _sample(self, obj1_id, obj2_id, binary_state, sub_predicate=None):
        raise SamplingError(
            f"{self.predicate} is a goal-only predicate (it watches a motion); it cannot be "
            f"sampled in :init")


class ReleasePredicate(BinaryAtomicFormula):
    """release(agent, obj): the agent has released obj from its hands.

    Evaluates True when NO agent hand is within HAND_RELEASE_THRESHOLD of obj.
    For articulated assets, measure the gap to the moving parts' collision surfaces.
    """
    predicate = 'release'
    POSE_ONLY = True

    HAND_RELEASE_THRESHOLD = 0.05  # metres

    def _is_hand_near_object(self, target_body_id):
        """True if any fingertip is within HAND_RELEASE_THRESHOLD of the object surface."""
        finger_ids = self.backend.finger_body_ids
        if not finger_ids:
            return False
        data = self.backend.data
        obj_body_name = self.backend.id_to_object.get(target_body_id)
        if obj_body_name is None:
            return False
        for fid in finger_ids:
            dist = self.backend.region_manager.min_distance_to_bbox_surface(
                data.xpos[fid], obj_body_name, data.xpos[target_body_id], data.xquat[target_body_id]
            )
            if dist < self.HAND_RELEASE_THRESHOLD:
                return True
        return False

    def _evaluate(self, obj1_id, obj2_id, sub_predicate=None):
        """obj1_id is the agent, obj2_id is the object being released."""
        if self.backend.model is None or self.backend.data is None:
            return False

        geometry = self.backend.get_state_config(obj2_id, "geometry") or {}
        if (sub_predicate and 'articulated' in sub_predicate) or geometry.get("articulated"):
            return not self.backend.utils.fingertip_within(obj2_id, self.HAND_RELEASE_THRESHOLD)
        return not self._is_hand_near_object(obj2_id)

    def _sample(self, obj1_id, obj2_id, binary_state, sub_predicate=None):
        raise SamplingError(
            f"{self.predicate} is a goal-only predicate (it watches a motion); it cannot be "
            f"sampled in :init")


register(State(
    name='grasped',
    configs=('geometry',),
    predicates={'grasped': GrabPredicate, 'pickupfrom': PickupFromPredicate, 'release': ReleasePredicate},
    doc="the robot's hand at a grab site; lifted off a support; set back down",
))
