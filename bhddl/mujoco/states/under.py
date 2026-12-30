"""`under`: obj1 sits beneath obj2. Judges the pose and samples one."""

from bhddl.naming import site_stem
import numpy as np
import mujoco
from bhddl.errors import SamplingError
from bhddl.logic_base import BinaryAtomicFormula
from bhddl.mujoco.states.placement import _side_requests, _side_band_local
from bhddl.mujoco.states.registry import State, register


class UnderPredicate(BinaryAtomicFormula):
    """obj1 is under obj2: inside one of the support's authored ``under_N`` regions.

    Sampler and evaluator read the same site, so they agree by construction; a support with
    no region falls back to an origin-radius rule.
    """
    predicate = 'under'
    POSE_ONLY = True
    #: Slack (m) around an `under_N` region's footprint and below its top.
    UNDER_CENTER_TOL = 0.04
    #: Without an authored region: obj1 at least this far below obj2's origin ...
    FALLBACK_MIN_DROP_M = 0.1
    #: ... and within this horizontal radius of it.
    FALLBACK_RADIUS_M = 0.3

    def _under_regions(self, obj2_id, sides=()):
        """World AABBs of every authored `under_N` region, in a stable order and with no rng draw; [] if none.

        `sides` narrows each box to the near half at each named side in the support's local frame first.
        """
        body2_name = self.backend.id_to_object.get(obj2_id)
        if body2_name is None:
            return []
        rm = self.backend.region_manager
        names = sorted(n for n in rm.get_all_site_names(body2_name) or []
                       if n and site_stem(n).endswith('under'))
        out = []
        for name in names:
            info = rm.get_site_info(body2_name, name)
            if info is None:
                continue
            pos, half = (_side_band_local(self.backend, info, sides) if sides
                         else (info['pos'], info['size']))
            out.append(rm.transform_site_to_world(
                pos, half,
                self.backend.data.xpos[obj2_id], self.backend.data.xquat[obj2_id]))
        return out

    def _in_region(self, pos1, bounds):
        """Centre inside the region's xy footprint (plus slack) and below its top, which keeps an object
        ON the support from reading as under it."""
        lo = np.array(bounds['min']) - self.UNDER_CENTER_TOL
        hi = np.array(bounds['max']) + self.UNDER_CENTER_TOL
        centre = np.asarray(pos1, dtype=float)
        return bool(np.all(centre[:2] >= lo[:2]) and np.all(centre[:2] <= hi[:2])
                    and centre[2] <= hi[2])

    def _evaluate(self, obj1_id, obj2_id, sub_predicate=None):
        if self.backend.model is None or self.backend.data is None:
            return False

        pos1 = self.backend.data.xpos[obj1_id]
        pos2 = self.backend.data.xpos[obj2_id]

        # No `sides` here on purpose: a side is a PLACEMENT policy, not a truth condition.
        regions = self._under_regions(obj2_id)
        if not regions:
            # No authored region: the origin-radius rule is all such a support can support.
            height_diff = pos2[2] - pos1[2]
            horizontal_dist = np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
            return height_diff > self.FALLBACK_MIN_DROP_M and horizontal_dist < self.FALLBACK_RADIUS_M
        return any(self._in_region(pos1, b) for b in regions)

    def _sample(self, obj1_id, obj2_id, binary_state, sub_predicate=None):
        """Place obj1 under obj2, resting on the ground the region stands on."""
        if self.backend.model is None or self.backend.data is None:
            raise SamplingError("under: MuJoCo model or data is unavailable")
        body1_name = self.backend.id_to_object.get(obj1_id)
        if not binary_state:
            raise SamplingError(
                f"under cannot be sampled negatively: '{body1_name}' being NOT under "
                f"something is not a placement")
        mujoco.mj_kinematics(self.backend.model, self.backend.data)
        pos2 = self.backend.data.xpos[obj2_id]

        sides = _side_requests(self.backend, sub_predicate)
        regions = self._under_regions(obj2_id)
        if not regions:
            xy = pos2[:2] + self.backend.rng.uniform(-0.1, 0.1, size=2)
            z = pos2[2] - 0.15
            self.backend.utils.place_body_at_position(body1_name, obj1_id, [xy[0], xy[1], z])
            mujoco.mj_kinematics(self.backend.model, self.backend.data)
            return

        # One draw over the regions, as ontop draws over its surfaces.
        idx = (0 if len(regions) == 1
               else int(self.backend.rng.choice(len(regions))))
        bounds = regions[idx]

        # Inset by the object's footprint so nothing is drawn inside a desk leg; the height comes from
        # `_rest_z`, not from the region's own floor.
        lo = np.array(bounds['min'], dtype=float)
        hi = np.array(bounds['max'], dtype=float)
        quat1 = self.backend.data.xquat[obj1_id]
        own = self.backend.region_manager.get_site_info(body1_name, 'bounding_box')
        if own is None:
            raise SamplingError(f"under: '{body1_name}' has no bounding_box site")
        obj = self.backend.region_manager.transform_site_to_world(
            own['pos'], own['size'], np.zeros(3), quat1)
        half = (np.array(obj['max']) - np.array(obj['min'])) / 2.0
        if sides:
            # Try the band on the chosen region, fall back to the whole region: a hint about WHERE must not fail.
            band = self._under_regions(obj2_id, sides)[idx]
            b_lo = np.array(band['min'], dtype=float)
            b_hi = np.array(band['max'], dtype=float)
            if np.all((b_hi[:2] - b_lo[:2]) >= 2.0 * half[:2]):
                lo, hi = b_lo, b_hi
        draw_lo = np.minimum(lo[:2] + half[:2], hi[:2] - half[:2])
        draw_hi = np.maximum(lo[:2] + half[:2], hi[:2] - half[:2])
        xy = self.backend.rng.uniform(draw_lo, draw_hi)
        z = self._rest_z(obj1_id, xy, lo, hi, float(half[2]))
        self.backend.utils.place_body_at_position(body1_name, obj1_id, [xy[0], xy[1], z])
        mujoco.mj_kinematics(self.backend.model, self.backend.data)

    #: Clearance (m) between the object's bounding box and the surface under it; collision geometry can exceed the box.
    REST_CLEARANCE = 0.005
    #: How far (m) above the region's own floor the real surface may sit and still be found.
    SEARCH_ABOVE = 0.05

    def _rest_z(self, obj1_id, xy, lo, hi, half_z):
        """Body-origin height that sets obj1 down on the collision surface inside the region.

        A ray cast down from SEARCH_ABOVE over the REGION'S FLOOR, not its ceiling; the region floor if nothing is hit.
        """
        model, data = self.backend.model, self.backend.data
        start = float(lo[2]) + self.SEARCH_ABOVE
        src = np.array([xy[0], xy[1], start], dtype=np.float64)
        geomid = np.zeros(1, dtype=np.int32)
        dist = mujoco.mj_ray(model, data, src, np.array([0.0, 0.0, -1.0]),
                             None, 1, int(obj1_id), geomid)
        if dist >= 0.0 and geomid[0] >= 0:
            surface = start - float(dist)
            if surface >= float(lo[2]) - self.SEARCH_ABOVE:
                return surface + half_z + self.REST_CLEARANCE
        return float(lo[2]) + half_z


register(State(
    name='under',
    predicates={'under': UnderPredicate},
    doc="beneath a support's `under_N` region",
))
