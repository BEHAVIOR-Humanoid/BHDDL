"""`ontop`: obj1 rests on a support surface of obj2. Judges the pose and samples one."""

from bhddl.naming import is_non_object_body
from bhddl.mujoco.scene.constants import HIDDEN_Z_CUTOFF
from typing import NamedTuple
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from bhddl.errors import SamplingError
from bhddl.logic_base import BinaryAtomicFormula
from bhddl.mujoco.states.placement import _side_requests, _body_subtree, _site_owner_body
from bhddl.mujoco.states.registry import State, register


_CONTACT_CACHE: dict = {}


def _fresh_contact_bodies(backend):
    """{(body_a, body_b)} for every rigid contact in the scene, with SLEEP disabled for this one `mj_collision`.

    Sleeping trees report no contacts otherwise; the probe wakes nothing. A flex (cloth) side of a
    contact has no geom (-1) and is left out. Cached on (data, time, tick).
    """
    model, data = backend.model, backend.data
    key = (float(data.time), int(getattr(backend, "current_tick", -1)))
    got = _CONTACT_CACHE.get(id(data))
    if got is not None and got[0] is data and got[1] == key:
        return got[2]
    flags = int(model.opt.enableflags)
    sleep = int(getattr(mujoco.mjtEnableBit, "mjENBL_SLEEP", 0))
    try:
        if sleep:
            model.opt.enableflags = flags & ~sleep
        mujoco.mj_collision(model, data)
        pairs = {(int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2]))
                 for g1, g2 in zip(data.contact.geom1[:data.ncon], data.contact.geom2[:data.ncon])
                 if g1 >= 0 and g2 >= 0}
    finally:
        model.opt.enableflags = flags
    _CONTACT_CACHE[id(data)] = (data, key, pairs)
    return pairs


class _Bands(NamedTuple):
    """Rectangles obj1's centre may be drawn in on a surface (support-local XY), their cumulative areas,
    the plane of each, the surface's plane, and the bounds of their union."""
    rects: list
    weights: "np.ndarray | None"
    planes: list
    plane: tuple
    lo: "np.ndarray"
    hi: "np.ndarray"


def _plane_z(plane, lx, ly):
    """Height of the plane (a, b, c) at local (lx, ly)."""
    a, b, c = plane
    return a * lx + b * ly + c


def _bbox_bottom_offset(site_info, quat1):
    """z of the bounding box's lowest point relative to the body origin, with the body at `quat1`."""
    bbox_local_pos = np.array(site_info['pos'])
    bbox_local_size = np.array(site_info['size'])
    quat_scipy = np.array([quat1[1], quat1[2], quat1[3], quat1[0]])
    rot_matrix = Rotation.from_quat(quat_scipy).as_matrix()
    bbox_world_pos = rot_matrix @ bbox_local_pos
    bbox_world_size = np.abs(rot_matrix) @ bbox_local_size
    return bbox_world_pos[2] - bbox_world_size[2]


class OntopPredicate(BinaryAtomicFormula):
    """obj1 on obj2: height uses the lowest point of obj1's COLLISION geometry down the surface's normal
    (bbox-face corner mean when it has none); XY uses the bbox resting face's footprint overlap with the patch."""
    predicate = 'ontop'
    POSE_ONLY = True
    ONTOP_Z_TOL_BELOW = 0.01
    ONTOP_Z_TOL_ABOVE = 0.01
    #: Fraction of the resting face's projection that must fall on the surface; invariant under yaw.
    ONTOP_XY_FRACTION = 0.5
    MAX_PLACEMENT_TRIES = 20      # redraws allowed before accepting an overlapping XY

    def _side_requests(self, sub_predicate):
        """The side names in the request (front/rear/left/right), canonical order."""
        return _side_requests(self.backend, sub_predicate)

    def _evaluate(self, obj1_id, obj2_id, sub_predicate=None):
        return (self._on_surface(obj1_id, obj2_id, sub_predicate)
                and self._resting_on(obj1_id, obj2_id))

    def _on_surface(self, obj1_id, obj2_id, sub_predicate=None):
        """The geometric half of `ontop`: obj1's support point is at the height of one of
        obj2's surfaces and over half its resting face is over it. `_evaluate` adds the
        contact veto; `pickupfrom` asks this alone (see PickupFromPredicate._has_left)."""
        if self.backend.model is None or self.backend.data is None:
            return False

        body1_name = self.backend.id_to_object.get(obj1_id)
        body2_name = self.backend.id_to_object.get(obj2_id)
        if body1_name is None or body2_name is None:
            return False

        pos1 = self.backend.data.xpos[obj1_id]
        pos2 = self.backend.data.xpos[obj2_id]
        quat1 = self.backend.data.xquat[obj1_id]
        quat2 = self.backend.data.xquat[obj2_id]

        bbox_site_info = self.backend.region_manager.get_site_info(body1_name, "bounding_box")
        if bbox_site_info is None:
            return False
        rm = self.backend.region_manager
        # The support point depends on obj1 and the NORMAL only, so parallel sites share one answer.
        lowest_memo = {}
        # Each site is read in the frame of the body that carries it (see `_site_owner_body`).
        frames = {int(obj2_id): self._carrier_frame(pos2, quat2)}

        # Which surfaces the sub-predicate names is decided from their coordinates (RegionManager.resolve_ontop_sites).
        # A side sub-predicate is a PLACEMENT policy, not a truth condition, so it is not tested here.
        for site_name in rm.resolve_ontop_sites(body2_name, sub_predicate):
            rect = rm.ontop_site_rect_local(body2_name, site_name)
            if rect is None:
                continue
            owner = _site_owner_body(self.backend.model, obj2_id, body2_name, site_name)
            frame = frames.get(owner)
            if frame is None:
                frame = frames[owner] = self._carrier_frame(
                    self.backend.data.xpos[owner], self.backend.data.xquat[owner])
            if self._rests_on_site(obj1_id, body1_name, pos1, quat1, rect, frame, owner, lowest_memo):
                return True
        return False

    def _carrier_frame(self, pos, quat):
        """(pos, quat, pos as float array, R, R.T) of the body that carries a surface."""
        rot = self.backend.region_manager._quat_to_rotmat(quat)
        return (pos, quat, np.asarray(pos, dtype=float), rot, rot.T)

    def _rests_on_site(self, obj1_id, body1_name, pos1, quat1, rect, frame, owner, lowest_memo):
        """Is obj1's support point at this surface's height, with over ONTOP_XY_FRACTION of its face over it?"""
        rm = self.backend.region_manager
        a, b, c = rect['plane']
        pos2, quat2, pos2f, rot2, rot2T = frame
        # HEIGHT from the collision support point (exact for round objects), FOOTPRINT from the bbox face.
        normal_world = rot2 @ np.array([-a, -b, 1.0])
        if normal_world[2] < 0.0:
            normal_world = -normal_world
        if abs(float(normal_world[2])) > 1e-6:
            # Keyed on the carrier body too: the local image depends on its frame.
            nkey = (owner, normal_world.tobytes())
            hit = lowest_memo.get(nkey)
            if hit is None:
                lowest = self.backend.utils.lowest_collision_point(obj1_id, normal_world)
                hit = (lowest, None if lowest is None else rot2T @ (lowest - pos2f))
                lowest_memo[nkey] = hit
            lowest, lowest_local = hit
        else:
            lowest = None
        # The bbox face is only needed up front when there is no collision geometry to give the bottom.
        face = None
        if lowest is not None:
            bbox1_centre_xy = lowest_local[:2]
            bbox1_bottom_z = float(lowest[2])
        else:
            face = rm.resting_face_on_plane(
                body1_name, pos1, quat1, pos2, quat2, rect['plane'])
            bbox1_corners_xy, bbox1_centre_xy, bbox1_bottom_z = face
        # The plane lives in the carrier's frame; the comparison happens in WORLD z.
        lx, ly = float(bbox1_centre_xy[0]), float(bbox1_centre_xy[1])
        surface_world = pos2f + rot2 @ np.array(
            [lx, ly, a * lx + b * ly + c])
        z_surface = float(surface_world[2])
        on_plane = (
            bbox1_bottom_z >= z_surface - self.ONTOP_Z_TOL_BELOW
            and bbox1_bottom_z <= z_surface + self.ONTOP_Z_TOL_ABOVE
        )
        if not on_plane:
            return False
        # HOW MUCH of the face is over the surface, not how many corners: stable under rotation.
        if face is None:
            face = rm.resting_face_on_plane(
                body1_name, pos1, quat1, pos2, quat2, rect['plane'])
            bbox1_corners_xy = face[0]
        corners_xy = (bbox1_corners_xy if rect.get('frame') is None
                      else rm.to_site_xy(rect['frame'], bbox1_corners_xy))
        overlap = rm.footprint_overlap_fraction(
            corners_xy, rect['min'], rect['max'])
        return overlap > self.ONTOP_XY_FRACTION

    def _resting_on(self, obj1_id, obj2_id):
        """Is obj1 actually carried by obj2 (touching it), or is something in between?

        Contacts, not a downward ray. True when the contact set cannot answer (obj1 touching nothing at all).
        """
        model, data = self.backend.model, self.backend.data
        if model is None or data is None:
            return True
        pairs = _fresh_contact_bodies(self.backend)
        obj = _body_subtree(model, obj1_id)
        touching = {b for a, b in pairs if a in obj} | {a for a, b in pairs if b in obj}
        if not touching:
            return True                     # touching nothing: not a verdict
        return bool(touching & _body_subtree(model, obj2_id))

    def _sample(self, obj1_id, obj2_id, binary_state, sub_predicate=None):
        """Place obj1 on top of obj2."""
        mujoco.mj_kinematics(self.backend.model, self.backend.data)
        body1_name = self.backend.id_to_object.get(obj1_id)
        body2_name = self.backend.id_to_object.get(obj2_id)
        if not binary_state:
            # Refused, like the other placements: "not on it" is the whole rest of the scene.
            raise SamplingError(
                f"ontop cannot be sampled negatively: '{body1_name}' being NOT on "
                f"'{body2_name}' is not a placement")
        # The declaration of record for "obj1 is on obj2". See `placed_on`.
        self.backend.placed_on[int(obj1_id)] = int(obj2_id)
        if body1_name is None or body2_name is None:
            raise SamplingError(
                f"ontop: unresolved body (obj1 id={obj1_id}->{body1_name}, "
                f"obj2 id={obj2_id}->{body2_name})")
        pos2 = self.backend.data.xpos[obj2_id]
        quat2 = self.backend.data.xquat[obj2_id]

        # SURFACES, not sites: coplanar touching tiles are one surface, banded as one
        # (RegionManager.ontop_group_rects_local).
        regions = self.backend.region_manager.resolve_ontop_regions(
            body2_name, sub_predicate)
        if not regions:
            raise SamplingError(
                f"ontop: '{body2_name}' has no surface matching {list(sub_predicate or [])} "
                f"(its ontop sites: "
                f"{self.backend.region_manager.resolve_ontop_sites(body2_name)})")

        choice = str(self.backend.rng.choice([m[0] for m in regions]))
        members = next(m for m in regions if m[0] == choice)
        sampled_site = choice
        rm = self.backend.region_manager
        if binary_state:
            # The SURFACE too, where `placed_on` records only the body: a later `nextto` must stay on it.
            self.backend.placed_on_surface[int(obj1_id)] = (body2_name, tuple(members))

        # World bounds only supply the surface's Z; the XY region is computed in the support's LOCAL frame.
        surface_bounds = rm.get_ontop_site_world_bounds(
            body2_name, sampled_site, pos2, quat2
        )
        if surface_bounds is None:
            raise SamplingError(
                f"ontop: no surface bounds for site '{sampled_site}' on '{body2_name}'")

        quat1 = self.backend.data.xquat[obj1_id] if self.backend.data is not None else np.array([1.0, 0.0, 0.0, 0.0])

        # XY is drawn in the SUPPORT's local frame (side bands name local axes) and rotated out through its quaternion.
        sides = self._side_requests(sub_predicate)
        site_frame, frame_quat = self._oriented_site_frame(body2_name, sampled_site, members, quat2)
        bbox_rel = rm.bbox_in_body_frame(body1_name, quat1, frame_quat)
        if bbox_rel is None:
            raise SamplingError(f"ontop: '{body1_name}' has no bounding_box site")
        bands = self._surface_bands(body2_name, sampled_site, members, bbox_rel, sides)

        site_info = rm.get_site_info(body1_name, "bounding_box")
        if site_info is None:
            raise SamplingError(f"ontop: '{body1_name}' has no bounding_box site")
        obj1_height_offset = _bbox_bottom_offset(site_info, quat1)
        z_offset = 0.01  # small gap to avoid initial collision

        rot2 = rm._quat_to_rotmat(quat2)
        placed = {}

        def draw_xy():
            if bands.weights is None:
                idx = 0
            else:
                # Area-weighted strip choice; a zero-area strip can never be chosen.
                u = self.backend.rng.uniform() * bands.weights[-1]
                idx = min(int(np.searchsorted(bands.weights, u, side='right')), len(bands.rects) - 1)
            r_lo, r_hi = bands.rects[idx]
            local = self.backend.rng.uniform(r_lo, r_hi)
            if site_frame is not None:
                local = rm.from_site_xy(site_frame, local)
            world = pos2 + rot2 @ np.array(
                [local[0], local[1], _plane_z(bands.planes[idx], local[0], local[1])])
            placed["z"] = float(world[2]) - obj1_height_offset + z_offset
            return world[:2]

        # `draw_xy` records the height of its LAST draw (the accepted one); the overlap test only needs the mid height.
        mid_local = 0.5 * (np.asarray(bands.lo, dtype=float) + np.asarray(bands.hi, dtype=float))
        if site_frame is not None:
            mid_local = rm.from_site_xy(site_frame, mid_local)
        z_mid = float((pos2 + rot2 @ np.array(
            [mid_local[0], mid_local[1], _plane_z(bands.plane, mid_local[0], mid_local[1])]))[2])
        xy = self._sample_free_xy(draw_xy, body1_name, obj1_id, obj2_id, quat1,
                                  z_mid - obj1_height_offset + z_offset)
        z = placed["z"]

        self.backend.utils.place_body_at_position(body1_name, obj1_id, [xy[0], xy[1], z])
        mujoco.mj_kinematics(self.backend.model, self.backend.data)

    def _oriented_site_frame(self, body2_name, sampled_site, members, quat2):
        """(site_frame, frame_quat): a yaw-turned single site is banded and drawn in its own frame."""
        rm = self.backend.region_manager
        site_frame = rm.site_frame2d(body2_name, sampled_site) if len(members) == 1 else None
        frame_quat = quat2
        if site_frame is not None:
            yaw = float(np.arctan2(site_frame['R'][1, 0], site_frame['R'][0, 0]))
            frame_quat = np.zeros(4)
            mujoco.mju_mulQuat(frame_quat, np.asarray(quat2, dtype=float),
                               np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)]))
        return site_frame, frame_quat

    def _surface_bands(self, body2_name, sampled_site, members, bbox_rel, sides):
        """Where obj1's centre may land on the chosen surface: a merged surface's rects, the named side
        band, or the ring of all four bands, in the support's local frame."""
        rm = self.backend.region_manager
        if len(members) > 1:
            # A merged surface: band its outline, then cut the band back to the members.
            group = rm.ontop_group_rects_local(
                body2_name, members, bbox_rel[0], bbox_rel[1], sides)
            if group is None:
                raise SamplingError(
                    f"ontop: no usable surface among {list(members)} on '{body2_name}'")
            areas = np.array([float(np.prod(np.maximum(r_hi - r_lo, 0.0)))
                              for r_lo, r_hi in group['rects']])
            # Area-weighted, so a surface's own tiling cannot change where things land.
            weights = np.cumsum(areas) if float(areas.sum()) > 0.0 else None
            return _Bands(group['rects'], weights, group['planes'], group['planes'][0],
                          group['min'], group['max'])
        if sides:
            region = rm.ontop_band_region_local(
                body2_name, sampled_site, bbox_rel[0], bbox_rel[1], sides)
            if region is None:
                raise SamplingError(
                    f"ontop: no site info for '{sampled_site}' on '{body2_name}'")
            rects = [(np.asarray(region['min'], dtype=float),
                      np.asarray(region['max'], dtype=float))]
            return _Bands(rects, None, [region['plane']], region['plane'], region['min'], region['max'])
        # No side named: the RING, the union of the four bands ("near some edge", not "anywhere").
        # One strip by area, then uniform inside it: exactly uniform over the union in two draws.
        ring = rm.ontop_ring_rects_local(
            body2_name, sampled_site, bbox_rel[0], bbox_rel[1])
        if ring is None:
            raise SamplingError(
                f"ontop: no site info for '{sampled_site}' on '{body2_name}'")
        areas = np.array([float(np.prod(np.maximum(r_hi - r_lo, 0.0)))
                          for r_lo, r_hi in ring['rects']])
        if float(areas.sum()) > 0.0:
            rects = ring['rects']
            weights = np.cumsum(areas)
        else:
            # Collapsed to a line/point (object outsizes the surface on an axis): the degenerate rect IS the union.
            rects = [(np.asarray(ring['min'], dtype=float),
                      np.asarray(ring['max'], dtype=float))]
            weights = None
        return _Bands(rects, weights, [ring['plane']] * len(rects), ring['plane'], ring['min'], ring['max'])

    def _occupied_bodies(self, obj1_id, obj2_id):
        """(name, body id) of the task objects already placed this episode, which a new placement must avoid.

        Skips the object being placed, its support, the agent/floor, and anything still parked at HIDDEN_POS.
        """
        data = self.backend.data
        out = []
        for bid, name in self.backend.id_to_object.items():
            if bid in (obj1_id, obj2_id) or is_non_object_body(name):
                continue
            if float(data.xpos[bid][2]) < HIDDEN_Z_CUTOFF:
                continue
            out.append((name, bid))
        return out

    def _sample_free_xy(self, draw_xy, body1_name, obj1_id, obj2_id, quat1, z):
        """World XY from ``draw_xy()``, redrawn while obj1's bbox would land on an object already there.

        Redraws stay inside the band ``draw_xy`` samples. Gives up after MAX_PLACEMENT_TRIES and keeps the last draw.
        """
        rm = self.backend.region_manager
        data = self.backend.data
        xy = draw_xy()
        others = self._occupied_bodies(obj1_id, obj2_id)
        if not others:
            return xy
        for _ in range(self.MAX_PLACEMENT_TRIES):
            pos = np.array([xy[0], xy[1], z])
            if not any(rm.bboxes_overlap(body1_name, pos, quat1, other, data.xpos[bid], data.xquat[bid])
                       for other, bid in others):
                return xy
            xy = draw_xy()
        return xy


register(State(
    name='ontop',
    predicates={'ontop': OntopPredicate},
    doc="resting on a support's `ontop_N` surface",
))
