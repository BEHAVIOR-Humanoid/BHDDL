"""`nextto` and the four directional placements (`infront`, `behind`, `onleft`, `onright`):
obj1 beside obj2, optionally on a named side."""

import numpy as np
import mujoco
from bhddl.errors import SamplingError
from bhddl.logic_base import BinaryAtomicFormula
from bhddl.mujoco.states.registry import State, register


class NextToPredicate(BinaryAtomicFormula):
    """Scale-aware horizontal proximity in an optional local direction."""
    predicate = 'nextto'
    POSE_ONLY = True

    DISTANCE_SCALE = 1.0 / 6.0
    SECTOR_MARGIN = 1e-6
    #: Redraws allowed while the sector keeps pointing somewhere with no ground under it.
    GROUND_TRIES = 12
    #: How far (m) below the SUPPORT's centre the ground may be and still count.
    GROUND_REACH_M = 5.0
    #: Direction -> unit xy in obj2's OWN frame: `front` is -y (the face one walks up to), `right` is -x.
    LOCAL_DIRECTIONS = {
        'front': np.array([0.0, -1.0]),
        'rear': np.array([0.0, 1.0]),
        'right': np.array([-1.0, 0.0]),
        'left': np.array([1.0, 0.0]),
    }

    @classmethod
    def _parse_subpredicate(cls, sub_predicate):
        """The direction names in the request, canonical order: none is any direction, one is that
        sector, several are their INTERSECTION. An opposite pair (`front rear`) is rejected here."""
        if not sub_predicate:
            return ()
        names = [sub_predicate] if isinstance(sub_predicate, str) else list(sub_predicate)
        unknown = [n for n in names if n not in cls.LOCAL_DIRECTIONS]
        if unknown:
            raise ValueError(
                f"nextto directions are {sorted(cls.LOCAL_DIRECTIONS)}, got {names}"
            )
        names = sorted(set(names))
        for a, b in (('front', 'rear'), ('left', 'right')):
            if a in names and b in names:
                raise ValueError(
                    f"nextto ({' '.join(names)}): '{a}' and '{b}' are opposite "
                    f"half-planes; their intersection is empty")
        return tuple(names)

    @classmethod
    def _distance_threshold(cls, box1, box2):
        return float(np.mean(box1.dimensions + box2.dimensions) * cls.DISTANCE_SCALE)

    def _evaluate(self, obj1_id, obj2_id, sub_predicate=None):
        if self.backend.model is None or self.backend.data is None:
            return False

        body1_name = self.backend.id_to_object.get(obj1_id)
        body2_name = self.backend.id_to_object.get(obj2_id)
        box1 = self.backend.utils.get_body_world_box(obj1_id, body1_name)
        box2 = self.backend.utils.get_body_world_box(obj2_id, body2_name)
        if box1 is None or box2 is None:
            return False

        if not self.backend.utils.vertical_overlap(box1, box2):
            return False
        threshold = self._distance_threshold(box1, box2)
        if self.backend.utils.aabb_distance(box1, box2, axes=(0, 1)) > threshold:
            return False

        requested = self._parse_subpredicate(sub_predicate)
        # No direction named: proximity alone decides.
        if not requested:
            return True

        # obj1's centre in obj2's frame, scaled by obj2's footprint so "which side" is a relative offset.
        local = self.backend.utils.relative_xy_in_body_frame(
            box1.center, box2.center, obj2_id, body2_name
        )
        half = self.backend.utils.semantic_footprint_half_extents(
            box2, obj2_id, body2_name
        )
        scaled = local / half

        # Each named direction contributes its half-plane; several intersect to a quadrant.
        for name in requested:
            if float(self.LOCAL_DIRECTIONS[name] @ scaled) <= 0.0:
                return False
        # A SINGLE name is the exclusive wedge, not the whole half-plane; ties go to front/rear.
        if len(requested) == 1:
            axis = int(np.argmax(np.abs(self.LOCAL_DIRECTIONS[requested[0]])))
            if axis == 0 and abs(scaled[0]) <= abs(scaled[1]):
                return False
            if axis == 1 and abs(scaled[1]) < abs(scaled[0]):
                return False
        return True

    def _sample(self, obj1_id, obj2_id, binary_state, sub_predicate=None):
        """Place obj1 in the requested dynamic proximity region."""
        mujoco.mj_kinematics(self.backend.model, self.backend.data)

        body1_name = self.backend.id_to_object.get(obj1_id)
        body2_name = self.backend.id_to_object.get(obj2_id)
        if body1_name is None:
            raise SamplingError(f"nextto: unresolved body (obj1 id={obj1_id})")
        if not self.backend.utils.is_movable_body(obj1_id):
            raise SamplingError(f"nextto: '{body1_name}' is not movable")

        if not binary_state:
            # Refused, like the other states no placement can express: the complement is the whole floor.
            raise SamplingError(
                f"nextto cannot be sampled negatively: '{body1_name}' being NOT next to "
                f"'{body2_name}' is satisfied by the whole floor, so there is no position "
                f"to draw. Name what it should be next to instead.")

        box1 = self.backend.utils.get_body_world_box(obj1_id, body1_name)
        box2 = self.backend.utils.get_body_world_box(obj2_id, body2_name)
        if box1 is None or box2 is None:
            raise SamplingError(
                f"nextto: missing bounding geometry for body ids {obj1_id} and/or {obj2_id}"
            )

        requested = self._parse_subpredicate(sub_predicate)
        if not requested:
            # Union of the four sectors: the full circle.
            local_direction = np.array([1.0, 0.0])
            half_angle = np.pi
        elif len(requested) == 1:
            # One sector, split from its neighbours at obj2's footprint corners.
            local_direction = self.LOCAL_DIRECTIONS[requested[0]]
            half_angle = max(
                self.backend.utils.cardinal_sector_half_angle(
                    box2, obj2_id, requested[0], body2_name
                ) - self.SECTOR_MARGIN,
                0.0,
            )
        else:
            # Adjacent pair: the quadrant, i.e. the diagonal +- 45 degrees; the margin keeps draws
            # strictly inside both half-planes so _evaluate accepts every sampled point.
            local_direction = sum(self.LOCAL_DIRECTIONS[n] for n in requested)
            half_angle = max(np.pi / 4.0 - self.SECTOR_MARGIN, 0.0)
        threshold = self._distance_threshold(box1, box2)

        # A sector is not a ray: a draw near its edge can point off the floor or into a wall, and
        # `onfloor` afterwards only adjusts Z, so the DIRECTION is redrawn here.
        # A spot can also be TAKEN: the ground rays used to start at obj2's centre height, so a bar
        # counter standing where the robot was drawn passed as ground, the layout was built, the
        # overlap check threw it out, and scoop_ice_into_shaker took 157 layouts for one seed. A
        # draw standing on something higher than obj2's own ground is kept only as the fallback,
        # used when no redraw finds a free spot, so no task that sampled before can stop sampling now.
        ground_z = self._ground_height_under(box2, obj2_id)
        grounded = False
        fallback_taken = None
        for _attempt in range(self.GROUND_TRIES):
            direction = self.backend.utils.sample_direction_in_sector(
                obj2_id, local_direction, self.backend.rng, half_angle
            )
            gap_scale = self.backend.rng.uniform(0.25, 0.75)
            separation = self.backend.utils.separation_for_aabb_gap(
                direction,
                box1.world_half_extents[:2] + box2.world_half_extents[:2],
                threshold * gap_scale,
            )
            desired_center_xy = box2.center[:2] + direction * separation
            if not self._spot_is_supported(desired_center_xy, obj1_id, box1, box2):
                continue
            if not self._spot_is_free(desired_center_xy, obj1_id, box1, ground_z):
                if fallback_taken is None:
                    fallback_taken = desired_center_xy
                continue
            grounded = True
            break
        if not grounded and fallback_taken is not None:
            desired_center_xy = fallback_taken
            grounded = True
        if not grounded:
            # Raising makes the driver re-draw the WHOLE layout, which is what helps: the support choice must change.
            raise SamplingError(
                f"nextto: no spot in the {'+'.join(requested) or 'any'} sector of "
                f"'{body2_name}' keeps enough of '{body1_name}' on its "
                f"support (tried {self.GROUND_TRIES} directions)")

        center_delta = desired_center_xy - box1.center[:2]
        final_pos = np.asarray(self.backend.data.xpos[obj1_id], dtype=float).copy()
        final_pos[:2] += center_delta
        self.backend.utils.place_body_at_position(
            body1_name, obj1_id, final_pos
        )
        mujoco.mj_kinematics(self.backend.model, self.backend.data)

    #: Ground under a drawn spot may stand this much (m) above obj2's own ground and still be ground
    #: (a rug, a pallet); higher is something standing there.
    GROUND_RISE_M = 0.05

    def _ground_height_under(self, box2, obj2_id) -> float:
        """World Z of what obj2 stands on: the first surface under obj2's centre, looking down from above
        its top with obj2's own body excluded. Its base height when nothing is found (a plane floor
        is a half-space the ray may start beneath)."""
        model, data = self.backend.model, self.backend.data
        if model is None or data is None:
            return float(box2.lower[2])
        gid = np.zeros(1, dtype=np.int32)
        start = np.array([box2.center[0], box2.center[1], float(box2.upper[2]) + 0.01])
        dist = mujoco.mj_ray(model, data, start, np.array([0.0, 0.0, -1.0]),
                             np.ones(6, dtype=np.uint8), 1, int(obj2_id), gid)
        if dist < 0:
            return float(box2.lower[2])
        return float(start[2] - dist)

    def _spot_is_free(self, center_xy, obj1_id, box1, ground_z) -> bool:
        """Is nothing standing where obj1 would stand? Looking down from above obj1's top at every corner
        of its footprint, the first surface must be no higher than GROUND_RISE_M above `ground_z`."""
        model, data = self.backend.model, self.backend.data
        if model is None or data is None:
            return True
        half = np.asarray(box1.world_half_extents, dtype=float)[:2]
        height = float(box1.upper[2] - box1.lower[2])
        gid = np.zeros(1, dtype=np.int32)
        down = np.array([0.0, 0.0, -1.0])
        top = ground_z + height + 0.01
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                start = np.array([center_xy[0] + sx * half[0], center_xy[1] + sy * half[1], top])
                dist = mujoco.mj_ray(model, data, start, down,
                                     np.ones(6, dtype=np.uint8), 1, int(obj1_id), gid)
                if dist >= 0 and top - dist > ground_z + self.GROUND_RISE_M:
                    return False
        return True

    def _spot_is_supported(self, center_xy, obj1_id, box1, box2) -> bool:
        """Which body is underneath, and which of its surfaces: both must agree with where `ontop` put obj1."""
        return (self._has_ground_under(center_xy, obj1_id, box1, box2)
                and self._on_declared_surface(center_xy, obj1_id, box1))

    def _has_ground_under(self, center_xy, obj1_id, box1, box2) -> bool:
        """Is there ground within GROUND_REACH_M under every corner of obj1's footprint at `center_xy`?

        The ground must be obj1's `placed_on` support when one is recorded. Rays start at the SUPPORT's height.
        """
        model, data = self.backend.model, self.backend.data
        if model is None or data is None:
            return True
        support = self.backend.placed_on.get(int(obj1_id))
        half = np.asarray(box1.world_half_extents, dtype=float)[:2]
        gid = np.zeros(1, dtype=np.int32)
        z0 = float(box2.center[2])
        down = np.array([0.0, 0.0, -1.0])
        # Corners, not just the centre: a wheel over the edge is how a truck starts falling.
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                start = np.array([center_xy[0] + sx * half[0],
                                  center_xy[1] + sy * half[1], z0])
                dist = mujoco.mj_ray(model, data, start, down,
                                     np.ones(6, dtype=np.uint8), 1, int(obj1_id), gid)
                if dist < 0 or dist > self.GROUND_REACH_M:
                    return False
                if support is not None and int(gid[0]) >= 0 and \
                        int(model.geom_bodyid[int(gid[0])]) != int(support):
                    return False
        return True

    #: Fraction of obj1's footprint that must stay on the surface `ontop` put it on; under 1.0 so cloth may drape.
    SURFACE_FRAC = 0.5

    def _on_declared_surface(self, center_xy, obj1_id, box1) -> bool:
        """Is at least SURFACE_FRAC of obj1's footprint still on the surface `ontop` put it on? True if none recorded.

        `_has_ground_under` asks WHICH BODY is underneath; this asks WHICH SURFACE of it (drainboard, not basin).
        """
        entry = self.backend.placed_on_surface.get(int(obj1_id))
        if entry is None:
            return True
        body2_name, members = entry
        obj2_id = self.backend.placed_on.get(int(obj1_id))
        model, data = self.backend.model, self.backend.data
        if obj2_id is None or model is None or data is None:
            return True
        body1_name = self.backend.id_to_object.get(int(obj1_id))
        if body1_name is None:
            return True
        rm = self.backend.region_manager
        quat1 = np.asarray(data.xquat[int(obj1_id)], dtype=float)
        quat2 = np.asarray(data.xquat[int(obj2_id)], dtype=float)
        bbox_rel = rm.bbox_in_body_frame(body1_name, quat1, quat2)
        if bbox_rel is None:
            return True
        half, offset = np.asarray(bbox_rel[0], dtype=float), np.asarray(bbox_rel[1],
                                                                       dtype=float)
        # Where the body ORIGIN would land: the caller moves obj1 by the bbox-centre delta.
        origin = np.asarray(data.xpos[int(obj1_id)], dtype=float).copy()
        origin[:2] += np.asarray(center_xy, dtype=float) - np.asarray(box1.center[:2],
                                                                      dtype=float)
        rot2 = rm._quat_to_rotmat(quat2)
        local = (rot2.T @ (origin - np.asarray(data.xpos[int(obj2_id)], dtype=float)))[:2]
        centre = local + offset
        corners = [(centre[0] + sx * half[0], centre[1] + sy * half[1])
                   for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
        frac = 0.0
        for site in members:
            rect = rm.ontop_site_rect_local(body2_name, site)
            if rect is None:
                continue
            pts = corners if rect.get('frame') is None else rm.to_site_xy(rect['frame'], corners)
            frac += rm.footprint_overlap_fraction(pts, np.asarray(rect['min']),
                                                  np.asarray(rect['max']))
        return frac >= self.SURFACE_FRAC


class _DirectionalPredicate(BinaryAtomicFormula):
    """obj1 lies in one of obj2's HALF-PLANES (ahead, behind, left or right), at any distance or height.

    Half-planes overlap by design: `(and (infront X C) (onleft X C))` is the front-left quadrant.
    A CONSTRAINT, not a placer: `_sample` moves nothing and raises so the whole layout is re-drawn.
    """
    POSE_ONLY = True

    #: 'front' | 'rear' | 'left' | 'right' -- the half-plane of obj2 that must contain obj1.
    DIRECTION: str = None

    #: (axis, sign) in obj2's OWN frame: -y is the side it faces, -x its right (= NextToPredicate.LOCAL_DIRECTIONS).
    _AXIS_SIGN = {"front": (1, -1.0), "rear": (1, 1.0), "right": (0, -1.0), "left": (0, 1.0)}

    def _holds(self, obj1_id, obj2_id):
        body1_name = self.backend.id_to_object.get(obj1_id)
        body2_name = self.backend.id_to_object.get(obj2_id)
        box1 = self.backend.utils.get_body_world_box(obj1_id, body1_name)
        box2 = self.backend.utils.get_body_world_box(obj2_id, body2_name)
        if box1 is None or box2 is None:
            return None
        # obj1's centre expressed in obj2's semantic heading frame
        local = self.backend.utils.relative_xy_in_body_frame(
            box1.center, box2.center, obj2_id, body2_name
        )
        axis, sign = self._AXIS_SIGN[self.DIRECTION]
        return bool(sign * local[axis] > 0.0)

    def _evaluate(self, obj1_id, obj2_id, sub_predicate=None):
        if sub_predicate:
            raise ValueError(f"{self.predicate} takes no sub-predicate, got {sub_predicate}")
        if self.backend.model is None or self.backend.data is None:
            return False
        return bool(self._holds(obj1_id, obj2_id))

    def _sample(self, obj1_id, obj2_id, binary_state, sub_predicate=None):
        """Assert, never place. Raises so the seeder's caller re-draws the layout."""
        if sub_predicate:
            raise ValueError(f"{self.predicate} takes no sub-predicate, got {sub_predicate}")
        held = self._holds(obj1_id, obj2_id)
        if held is None:
            raise SamplingError(
                f"{self.predicate}: missing bounding geometry for "
                f"{self.backend.id_to_object.get(obj1_id)}/"
                f"{self.backend.id_to_object.get(obj2_id)}")
        if held == bool(binary_state):
            return
        raise SamplingError(
            f"{self.predicate}({self.backend.id_to_object.get(obj1_id)}, "
            f"{self.backend.id_to_object.get(obj2_id)}) is "
            f"{'false' if binary_state else 'true'} for this layout — re-draw. It is a "
            f"constraint on where the placing predicates left things, not a placer; the "
            f"direction depends on obj2's heading, so any `toward` on it must come first.")


class InFrontPredicate(_DirectionalPredicate):
    """obj1 is in front of obj2, at any distance."""
    predicate = 'infront'
    DIRECTION = 'front'


class BehindPredicate(_DirectionalPredicate):
    """obj1 is behind obj2, at any distance."""
    predicate = 'behind'
    DIRECTION = 'rear'


class OnLeftPredicate(_DirectionalPredicate):
    """obj1 is to the left of obj2, at any distance."""
    predicate = 'onleft'
    DIRECTION = 'left'


class OnRightPredicate(_DirectionalPredicate):
    """obj1 is to the right of obj2, at any distance."""
    predicate = 'onright'
    DIRECTION = 'right'


register(State(
    name='nextto',
    predicates={'nextto': NextToPredicate, 'infront': InFrontPredicate, 'behind': BehindPredicate, 'onleft': OnLeftPredicate, 'onright': OnRightPredicate},
    doc='beside another object, optionally on a named side',
))
