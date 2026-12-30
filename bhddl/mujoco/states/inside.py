"""`inside`: obj1 sits in a cavity of obj2. Judges the pose and samples one."""

from bhddl.naming import is_non_object_body
import numpy as np
import mujoco
from bhddl.mujoco.scene.constants import HIDDEN_Z_CUTOFF
from bhddl.errors import SamplingError
from bhddl.logic_base import BinaryAtomicFormula
from bhddl.mujoco.states.upright import stand_up_correction
from bhddl.mujoco.states.placement import _side_requests, _side_band_local, _site_owner_body
from bhddl.mujoco.states.registry import State, register


_DOWN = np.array([0.0, 0.0, -1.0])


def _in_circle(p, circle, half):
    """Is `p` a legal centre in a ROUND cavity? `circle` is (centre_xy, radius), inset by the object's
    own horizontal half-diagonal."""
    if circle is None:
        return True
    cxy, r = circle
    lim = float(r) - (float(np.hypot(half[0], half[1])) if half is not None else 0.0)
    if lim <= 0.0:
        # An object wider than the cavity has no legal centre but the axis.
        return float(np.hypot(p[0] - cxy[0], p[1] - cxy[1])) <= 1e-3
    return float(np.hypot(p[0] - cxy[0], p[1] - cxy[1])) <= lim


def _pull_into_circle(draw, circle, half):
    """`draw` moved radially back onto the largest legal circle when it lies outside it."""
    cxy, r = circle
    lim = max(float(r) - float(np.hypot(half[0], half[1])), 0.0)
    v = np.asarray(draw[:2], dtype=float) - np.asarray(cxy, dtype=float)
    n = float(np.linalg.norm(v))
    if n > lim and n > 1e-9:
        draw = np.array([cxy[0] + v[0] / n * lim, cxy[1] + v[1] / n * lim, draw[2]])
    return draw


class InsidePredicate(BinaryAtomicFormula):
    """obj1 is inside obj2 (region-based)."""
    predicate = 'inside'
    POSE_ONLY = True
    #: Slack (m) on the whole-box test; NEGATIVE, so the box must sit 5 mm INSIDE the cavity (rim-perched is out).
    INSIDE_AABB_TOL = -0.005
    #: Per-axis slack (m) on the centre test: 5 mm inside the walls horizontally, 4 cm above the cavity top.
    INSIDE_CENTER_TOL = (-0.005, -0.005, 0.04)
    #: Minimum fraction of its possible descent into the cavity (RegionManager.site_contains_body).
    INSIDE_OVERLAP_FRAC = 0.5

    def _evaluate(self, obj1_id, obj2_id, sub_predicate=None):
        if self.backend.model is None or self.backend.data is None:
            return False

        body1_name = self.backend.id_to_object.get(obj1_id)
        body2_name = self.backend.id_to_object.get(obj2_id)
        if body1_name is None or body2_name is None:
            return False

        names = (sub_predicate,) if isinstance(sub_predicate, str) else sub_predicate or ()
        geometry = self.backend.get_state_config(obj1_id, "geometry") or {}
        if 'articulated' in names or geometry.get("articulated"):
            selectors = [s for s in names if s != 'articulated']
            sites = self.backend.region_manager.resolve_inside_sites(body2_name, selectors)
            for site in sites:
                sid = mujoco.mj_name2id(self.backend.model, mujoco.mjtObj.mjOBJ_SITE, site)
                if self.backend.utils.articulated_inside_box(obj1_id, sid):
                    return True
            return False

        data = self.backend.data
        # Each cavity in the frame of the body that carries it (see `_site_owner_body`);
        # the containment test itself lives in RegionManager, shared with `scanned`.
        frames = {}

        def _frame(site_name):
            owner = _site_owner_body(self.backend.model, obj2_id, body2_name, site_name)
            if owner not in frames:
                frames[owner] = (data.xpos[owner], data.xquat[owner])
            return frames[owner]

        return any(
            self.backend.region_manager.site_contains_body(
                body2_name, site_name, *_frame(site_name),
                body1_name, data.xpos[obj1_id], data.xquat[obj1_id],
                aabb_tol=self.INSIDE_AABB_TOL, center_tol=self.INSIDE_CENTER_TOL,
                overlap_frac=self.INSIDE_OVERLAP_FRAC)
            for site_name in self.backend.region_manager.resolve_inside_sites(
                body2_name, sub_predicate)
        )

    #: Redraws allowed before a cavity is accepted as full and the last draw is kept.
    CROWD_TRIES = 24
    #: Gap (m) left above the surface an object is set down on; collision geometry can stand proud of `bounding_box`.
    REST_CLEARANCE = 0.003
    #: Rays per axis `_free_spot` casts at each geom under a footprint, inset by RAY_INSET (m) from the edges.
    RAY_GRID = 3
    RAY_INSET = 0.001

    def _free_spot(self, obj1_id, body1_name, obj2_id, quat1, bounds,
                   circle=None):
        """A draw inside `bounds` whose bounding box clears everything already placed, set down on what is under it.

        Rejection sampling against the other bodies' `bounding_box` sites; after CROWD_TRIES the last draw is kept.
        """
        region = self.backend.region_manager
        lo, hi = np.array(bounds['min']), np.array(bounds['max'])
        own_root = int(self.backend.model.body_rootid[obj1_id])
        others = self._placed_boxes(obj1_id, obj2_id, own_root)
        own = region.get_site_info(body1_name, 'bounding_box')
        half = (None if own is None else
                np.array(region.transform_site_to_world(
                    own['pos'], own['size'], np.zeros(3), quat1)['size']))
        own_ext, scene = self._container_geoms(obj1_id, obj2_id, own_root, lo, hi)

        draw = self._settle(self.backend.rng.uniform(lo, hi), obj1_id, half, hi, own_ext, scene)
        if half is None or (not others and circle is None):
            return draw
        # The fallback has to be inside the wall too: `best` is only ever an in-circle draw.
        best = None
        for _ in range(self.CROWD_TRIES):
            if _in_circle(draw, circle, half) and all(
                    np.any((draw + half <= o_lo) | (draw - half >= o_hi))
                    for o_lo, o_hi in others):
                return draw
            if _in_circle(draw, circle, half):
                best = draw             # at worst crowded, but never through the wall
            draw = self._settle(self.backend.rng.uniform(lo, hi), obj1_id, half, hi, own_ext, scene)
        if best is not None:
            return best
        if circle is None:
            return draw
        return _pull_into_circle(draw, circle, half)

    def _placed_boxes(self, obj1_id, obj2_id, own_root):
        """World AABBs (lo, hi) of every other placed object's `bounding_box`: what a draw must clear."""
        region = self.backend.region_manager
        data = self.backend.data
        others = []
        for other_id, other_name in self.backend.id_to_object.items():
            if other_id in (obj1_id, obj2_id):
                continue
            if int(self.backend.model.body_rootid[other_id]) == own_root:
                continue
            if float(data.xpos[other_id][2]) < HIDDEN_Z_CUTOFF:
                continue
            info = region.get_site_info(other_name, 'bounding_box')
            if info is None:
                continue
            box = region.transform_site_to_world(
                info['pos'], info['size'], data.xpos[other_id], data.xquat[other_id])
            others.append((np.array(box['min']), np.array(box['max'])))
        return others

    def _container_geoms(self, obj1_id, obj2_id, own_root, lo, hi):
        """obj1's collision extent about its origin (or None), and the container's collision geoms a draw
        from `lo..hi` can land on, as (aabb_lo, aabb_hi, geom_ids) in world coordinates."""
        model = self.backend.model
        data = self.backend.data
        coll = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        g_c = np.einsum('gij,gj->gi', data.geom_xmat.reshape(-1, 3, 3), model.geom_aabb[:, :3])
        g_c = g_c + data.geom_xpos
        g_h = np.einsum('gij,gj->gi', np.abs(data.geom_xmat.reshape(-1, 3, 3)),
                        model.geom_aabb[:, 3:])
        mine = model.body_rootid[model.geom_bodyid] == own_root
        # The CONTAINER's own geoms only (floor, walls, tines); placed objects are the `others` test's job.
        pick = coll & (model.body_rootid[model.geom_bodyid]
                       == int(model.body_rootid[obj2_id]))
        own_ext = None
        if np.any(coll & mine):
            origin = np.asarray(data.xpos[obj1_id], dtype=float)
            own_ext = ((g_c - g_h)[coll & mine].min(0) - origin,
                       (g_c + g_h)[coll & mine].max(0) - origin)
        if own_ext is not None:
            # Only geoms that can be under SOME draw from `bounds`: the rest never are.
            reach_lo = lo[:2] + own_ext[0][:2]
            reach_hi = hi[:2] + own_ext[1][:2]
            pick &= ((g_c[:, 0] + g_h[:, 0] > reach_lo[0]) & (g_c[:, 0] - g_h[:, 0] < reach_hi[0])
                     & (g_c[:, 1] + g_h[:, 1] > reach_lo[1]) & (g_c[:, 1] - g_h[:, 1] < reach_hi[1])
                     & (g_c[:, 2] + g_h[:, 2] <= float(hi[2])))
        return own_ext, ((g_c - g_h)[pick], (g_c + g_h)[pick], np.flatnonzero(pick))

    def _settle(self, p, obj1_id, half, hi, own_ext, scene):
        """`p` with its z put down on whatever is under it, or unchanged if nothing is.

        A centre ray, then the highest collision top under the whole footprint, against obj1's collision bottom.
        """
        if half is None:
            return p
        model = self.backend.model
        data = self.backend.data
        scene_lo, scene_hi, scene_ids = scene
        src = np.array([p[0], p[1], float(hi[2])], dtype=np.float64)
        gid = np.zeros(1, dtype=np.int32)
        dist = mujoco.mj_ray(self.backend.model, data, src,
                             np.array([0.0, 0.0, -1.0]), None, 1, int(obj1_id), gid)
        surface = None if (dist < 0.0 or gid[0] < 0) else float(src[2]) - float(dist)
        if own_ext is None:
            if surface is None:
                return p
            return np.array([p[0], p[1], max(
                float(p[2]), surface + float(half[2]) + self.REST_CLEARANCE)])
        e_lo, e_hi = own_ext
        f_lo = np.asarray(p[:2], dtype=float) + e_lo[:2]
        f_hi = np.asarray(p[:2], dtype=float) + e_hi[:2]
        under = ((scene_hi[:, 0] > f_lo[0]) & (scene_lo[:, 0] < f_hi[0])
                 & (scene_hi[:, 1] > f_lo[1]) & (scene_lo[:, 1] < f_hi[1])
                 & (scene_hi[:, 2] <= float(hi[2])))
        if surface is not None:
            # Only a geom rising above what the centre ray found can lift the object (a tine, not the floor).
            under &= scene_hi[:, 2] > surface + 1e-4
        # The AABBs only PICK candidate geoms; a ray grid against them gives their real (sloped) surface.
        for g in scene_ids[under]:
            g = int(g)
            k = np.searchsorted(scene_ids, g)
            o_lo = np.maximum(f_lo, scene_lo[k, :2])
            o_hi = np.minimum(f_hi, scene_hi[k, :2])
            inset = np.minimum(self.RAY_INSET, 0.25 * (o_hi - o_lo))
            o_lo, o_hi = o_lo + inset, o_hi - inset
            for x in np.linspace(o_lo[0], o_hi[0], self.RAY_GRID):
                for y in np.linspace(o_lo[1], o_hi[1], self.RAY_GRID):
                    pnt = np.array([x, y, float(hi[2])], dtype=np.float64)
                    if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                        t = mujoco.mj_rayMesh(model, data, g, pnt, _DOWN)
                    else:
                        t = mujoco.mju_rayGeom(data.geom_xpos[g], data.geom_xmat[g],
                                               model.geom_size[g], pnt, _DOWN,
                                               int(model.geom_type[g]))
                    if t >= 0.0:
                        z = float(hi[2]) - float(t)
                        surface = z if surface is None else max(surface, z)
        if surface is None:
            return p
        return np.array([p[0], p[1], max(
            float(p[2]), surface - float(e_lo[2]) + self.REST_CLEARANCE)])

    YAW_TRIES = 8
    #: Height of the band `inside` seeds an object in, above the cavity floor; see _sample.
    INSIDE_STACK_BAND = 0.10

    def _side_band_local(self, site_info, sides):
        """The side band of this cavity; see the module-level `_side_band_local`."""
        return _side_band_local(self.backend, site_info, sides)

    def _orientation_that_fits(self, obj1_id, body1_name, world_bounds):
        """(quat, clipped bounds) of an UPRIGHT orientation keeping obj1's bbox inside `world_bounds`, or None.

        A random yaw on `stand_up_correction` (bare yaws if nothing stands), never composed with the current quat.
        """
        rng = self.backend.rng
        region = self.backend.region_manager
        quarter = (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi)
        yaws = list(rng.uniform(0.0, 2.0 * np.pi, size=self.YAW_TRIES)) + list(quarter)

        stand = stand_up_correction(body1_name)
        corrections = [stand] if stand is not None else []
        corrections.append(None)        # bare yaw: the fallback, and the only pass for balls

        for correction in corrections:
            fitting = []
            for yaw in yaws:
                quat = np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)])
                if correction is not None:
                    spun = np.zeros(4)
                    mujoco.mju_mulQuat(spun, quat, correction)
                    quat = spun
                bounds = region.clip_3d_bounds(world_bounds, body1_name, quat)
                if bounds is None:
                    continue
                # clip_3d_bounds collapses an axis to a point when the object is too wide: strict min < max IS the fit.
                if np.all(np.array(bounds['max']) > np.array(bounds['min'])):
                    fitting.append((quat, bounds))
            if fitting:
                return fitting[int(rng.integers(len(fitting)))]
        return None

    def _sample(self, obj1_id, obj2_id, binary_state, sub_predicate=None):
        """Place obj1 inside obj2."""
        if sub_predicate and 'articulated' in sub_predicate:
            raise SamplingError("inside (articulated) is a goal-only test of the current joint poses")
        if self.backend.model is None or self.backend.data is None:
            raise SamplingError("inside: MuJoCo model or data is unavailable")
        body1_name = self.backend.id_to_object.get(obj1_id)
        body2_name = self.backend.id_to_object.get(obj2_id)
        if body1_name is None or body2_name is None:
            raise SamplingError(
                f"inside: unresolved body (obj1 id={obj1_id}, obj2 id={obj2_id})")
        if not binary_state:
            raise SamplingError(
                f"inside cannot be sampled negatively: '{body1_name}' being NOT inside "
                f"'{body2_name}' is not a placement")

        mujoco.mj_kinematics(self.backend.model, self.backend.data)
        pos2 = self.backend.data.xpos[obj2_id]

        sites = self.backend.region_manager.resolve_inside_sites(
            body2_name, sub_predicate)

        if sites:
            sampled_site = str(self.backend.rng.choice(sites))
            quat2 = self.backend.data.xquat[obj2_id]
            site_info = self.backend.region_manager.get_site_info(body2_name, sampled_site)

            if site_info is not None:
                # A ROUND CAVITY IS NOT ITS BOUNDING BOX: its box corners lie outside the wall (see `circle` below).
                size = np.asarray(site_info['size'], dtype=float)
                round_cavity = str(site_info.get('type')) in ('cylinder', 'capsule')
                world_bounds = self.backend.region_manager.transform_site_to_world(
                    site_info['pos'], size, pos2, quat2
                )
                sides = _side_requests(self.backend, sub_predicate)
                if sides:
                    # Try the band, fall back to the whole cavity: a hint about WHERE must not fail the layout.
                    band_pos, band_half = self._side_band_local(site_info, sides)
                    band = self.backend.region_manager.transform_site_to_world(
                        band_pos, band_half, pos2, quat2)
                    if self._orientation_that_fits(obj1_id, body1_name, band) is not None:
                        world_bounds = band
                # Turn the object to something the cavity can hold, then inset by its half-extents. The robot
                # is exempt: its heading is the task's to set.
                chosen = (None if is_non_object_body(body1_name)
                          else self._orientation_that_fits(
                              obj1_id, body1_name, world_bounds))
                if chosen is not None:
                    quat1, bounds = chosen
                    self.backend.utils.set_body_quaternion(obj1_id, quat1)
                    mujoco.mj_kinematics(self.backend.model, self.backend.data)
                else:
                    quat1 = self.backend.data.xquat[obj1_id]
                    bounds = self.backend.region_manager.clip_3d_bounds(
                        world_bounds, body1_name, quat1
                    )
                if bounds is None:
                    bounds = world_bounds
                # On the CAVITY FLOOR, not up the wall: `clip_3d_bounds` has inset the box by the object's
                # half-height, so the floor of `bounds` IS the resting height.
                bounds = {"min": np.asarray(bounds["min"], dtype=float).copy(),
                          "max": np.asarray(bounds["max"], dtype=float).copy()}
                # A BAND above the floor, not a plane, so several objects can stack; capped for tall cavities.
                lo_z = float(bounds["min"][2])
                band = 0.34 * (float(bounds["max"][2]) - lo_z)
                bounds["max"][2] = lo_z + min(band, self.INSIDE_STACK_BAND)
                circle = None
                if round_cavity:
                    c = (np.asarray(bounds["min"], dtype=float)
                         + np.asarray(bounds["max"], dtype=float)) / 2.0
                    circle = (c[:2], float(np.asarray(site_info['size'],
                                                      dtype=float)[0]))
                sample_pos = self._free_spot(
                    obj1_id, body1_name, obj2_id, quat1, bounds, circle=circle)
            else:
                raise SamplingError(
                    f"inside: '{body2_name}' has no site info for cavity {sampled_site!r}")
        else:
            raise SamplingError(
                f"inside: '{body2_name}' has no cavity site matching "
                f"{sub_predicate or 'inside'} for '{body1_name}'")

        self.backend.utils.place_body_at_position(body1_name, obj1_id, sample_pos)
        mujoco.mj_kinematics(self.backend.model, self.backend.data)


register(State(
    name='inside',
    configs=('geometry',),
    predicates={'inside': InsidePredicate},
    doc="within a container's `inside_N` cavity",
))
