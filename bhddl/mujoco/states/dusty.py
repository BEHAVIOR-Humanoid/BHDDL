"""Persistent visual surface states for the MuJoCo backend."""

from collections.abc import Mapping
from dataclasses import dataclass

import mujoco
import numpy as np

from bhddl.errors import SamplingError
from bhddl.mujoco.scene.constants import HIDDEN_POS, HIDDEN_Z_CUTOFF
from bhddl.mujoco.geometry import first_collidable_hit
from bhddl.mujoco.states.base import Mechanism, child_bodies
from bhddl.logic_base import NoHold, UnaryAtomicFormula
from bhddl.mujoco.states.registry import State, register


class SurfaceStateError(RuntimeError):
    """Surface-state metadata or compiled geometry is unusable."""


@dataclass(frozen=True)
class DustConfig:
    """How a dust object BEHAVES; what it looks like is geometry in its asset."""

    cluster_radius_m: float
    normal_offset_m: float
    remaining_threshold: float
    #: Clear space required above the cluster, or the layout is rejected and reset re-draws.
    min_headroom_m: float = 0.5
    #: Lay each patch on the support's drawn mesh, tilted to its normal, anywhere on the `ontop` site.
    conform: bool = False
    #: Highest a conforming patch may land above where `ontop` put the dust body (in a bowl, not its rim).
    max_rise_m: float = 0.0
    #: Extra reach of a cleaner's box, for the gap between its collider and the drawn surface.
    wipe_margin_m: float = 0.0

    @classmethod
    def from_mapping(cls, config):
        if not isinstance(config, Mapping):
            raise SurfaceStateError("dusty state configuration must be an object")
        required = ("cluster_radius_m", "normal_offset_m", "remaining_threshold")
        missing = [key for key in required if key not in config]
        if missing:
            raise SurfaceStateError(
                f"dusty state configuration is missing: {', '.join(missing)}")
        cluster_radius = float(config["cluster_radius_m"])
        if cluster_radius <= 0.0:
            raise SurfaceStateError("dusty cluster_radius_m must be positive")
        threshold = float(config["remaining_threshold"])
        if not 0.0 <= threshold < 1.0:
            raise SurfaceStateError("dusty remaining_threshold must be in [0, 1)")
        return cls(
            cluster_radius_m=cluster_radius,
            normal_offset_m=float(config["normal_offset_m"]),
            remaining_threshold=threshold,
            min_headroom_m=float(config.get("min_headroom_m", 0.5)),
            conform=bool(config.get("conform", False)),
            max_rise_m=float(config.get("max_rise_m", 0.0)),
            wipe_margin_m=float(config.get("wipe_margin_m", 0.0)),
        )


@dataclass
class _DustState:
    """One dust object's patches. A patch's POSITION is its state: wiped means parked out of
    the world. It lives in `model.body_pos`, not `data.qpos`, and the `parts` channel (not a
    qpos snapshot) is what records and replays it."""

    instance: str
    body_id: int                       # the dust object's own body
    patch_body_ids: np.ndarray         # its jointless child bodies, one per patch
    weights: np.ndarray                # patch area, so a big patch counts for more
    remaining_threshold: float
    contact_geom_ids: frozenset[int] = frozenset()
    #: The body this cluster settled on if it can move (else -1), and the dust's pose in its frame.
    carrier_body_id: int = -1
    carrier_rel_pos: tuple = (0.0, 0.0, 0.0)
    carrier_rel_quat: tuple = (1.0, 0.0, 0.0, 0.0)
    wipe_margin_m: float = 0.0


@dataclass(frozen=True)
class _Cleaner:
    """What does the wiping: rigid geoms whose world boxes sweep patches out, or one
    deformable sheet that wipes under whichever vertices are pressed against the surface."""

    geom_ids: tuple = ()
    flex_id: int = -1
    #: Half the flex's grid pitch, measured at rebind, so the discs under adjacent vertices meet.
    wipe_radius_m: float = 0.0


class SurfaceDustManager(Mechanism):
    """Own dust coverage, patch visuals, and cleaner-surface interaction."""

    CONTACT_HEIGHT_TOLERANCE = 0.03

    def __init__(self, backend):
        super().__init__(backend)
        self._states: dict[str, _DustState] = {}
        self._cleaners = ()

    def rebind(self):
        """Refresh cleaner bodies after a variant switch."""
        cleaners = []
        for instance, (_body_name, body_id) in self.backend.bhddl_to_object.items():
            synset = self.backend.bhddl_to_synset.get(instance)
            if synset is None:
                continue
            config = self.backend.object_taxonomy.get_state_config(
                synset, "cleaner"
            )
            if config is None:
                continue
            if not isinstance(config, dict):
                raise SurfaceStateError(
                    f"cleaner state for {instance!r} must be an object"
                )
            if config.get("flex"):
                flex_id = self._flex_of_body(body_id)
                if flex_id < 0:
                    raise SurfaceStateError(
                        f"cleaner state for {instance!r} says `flex` but its body owns no "
                        f"deformable -- the asset is not a cloth"
                    )
                cleaners.append(_Cleaner(flex_id=flex_id,
                                         wipe_radius_m=self._flex_pitch(flex_id) / 2.0))
                continue
            suffixes = config.get("geom_suffixes", ())
            geom_ids = self.backend.utils.geom_ids_with_suffixes(body_id, suffixes)
            if not geom_ids:
                raise SurfaceStateError(
                    f"cleaner state for {instance!r} matched no geoms: "
                    f"{list(suffixes)}"
                )
            cleaners.append(_Cleaner(geom_ids=tuple(geom_ids)))
        self._cleaners = tuple(cleaners)

    def _flex_of_body(self, body_id):
        """The flex whose vertices hang off `body_id`, or -1 (MuJoCoUtils.flex_of_body)."""
        return self.backend.utils.flex_of_body(body_id)

    def _flex_pitch(self, flex_id):
        """Longest edge of the flex at the pose it is bound in, i.e. its grid pitch. Read from
        `data.flexvert_xpos`: for a `dof="full"` flex the model-side rest array is all zero."""
        model, data = self.model, self.data
        adr, n = int(model.flex_vertadr[flex_id]), int(model.flex_vertnum[flex_id])
        eadr, enum = int(model.flex_edgeadr[flex_id]), int(model.flex_edgenum[flex_id])
        if not enum or not n:
            return 0.0
        v = np.asarray(data.flexvert_xpos, dtype=float).reshape(-1, 3)[adr:adr + n]
        e = np.asarray(model.flex_edge, dtype=int).reshape(-1, 2)[eadr:eadr + enum]
        e = e - adr if e.max() >= n else e
        return float(np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1).max())

    def reset(self):
        """Park every patch and drop episode state. scatter() puts them back."""
        self._wipe_tick = 0
        for state in self._states.values():
            self.model.body_pos[state.patch_body_ids, 2] = self.PARKED_Z
        self._states.clear()

    def _state_config(self, instance):
        synset = self.backend.bhddl_to_synset.get(instance)
        if synset is None:
            return None
        return self.backend.object_taxonomy.get_state_config(synset, "dusty")

    def _patch_bodies(self, body_id):
        """The dust object's jointless children, in name order, one per patch."""
        found = []
        for bid in child_bodies(self.model, body_id):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if name:
                found.append((name, bid))
        return np.asarray([bid for _, bid in sorted(found)], dtype=int)

    def _support_under(self, position, exclude_body_id):
        """(geom_id, hit_point) for the first COLLIDABLE thing straight down from `position`:
        what a patch lies on, and the geom the wipe tests contacts against. A visual mesh at
        the same height as the collider is masked off by render group and the ray recast."""
        return self._first_collidable(position, np.array([0.0, 0.0, -1.0]), exclude_body_id)

    def _first_collidable(self, position, direction, exclude_body_id):
        """(geom_id, hit_point) for the first COLLIDABLE geom along `direction`, or (None, None),
        peeling visual render groups off one pass at a time. Used downward and upward."""
        start = np.asarray(position, dtype=float)
        direction = np.asarray(direction, dtype=float)
        gid, distance = first_collidable_hit(self.model, self.data, start, direction,
                                             exclude_body=exclude_body_id, passes=self.RAY_PASSES)
        if gid is None:
            return None, None
        return gid, start + direction * distance

    def scatter(self, rng):
        """Re-draw every placed dust object's cluster; called once per reset, after the init
        predicates have placed each dust body. Only how the patches lie WITHIN the cluster is
        decided here. Sorted instances and the threaded rng keep it reproducible from the seed.
        A seed retry re-draws without a `reset` in between, so the last draw is parked first:
        a patch whose rays missed this time must not keep last time's offsets."""
        for state in self._states.values():
            self.model.body_pos[state.patch_body_ids, 2] = self.PARKED_Z
        self._states.clear()
        for instance in sorted(self.backend.bhddl_to_object):
            config = self._state_config(instance)
            if config is None:
                continue
            dust_config = DustConfig.from_mapping(config)
            body_name, body_id = self.backend.bhddl_to_object[instance]
            patches = self._patch_bodies(body_id)
            if not len(patches):
                raise SurfaceStateError(
                    f"dusty: {instance!r} ({body_name}) has no patch child bodies — "
                    f"its asset is not a dust asset")
            centre = np.asarray(self.data.xpos[body_id], dtype=float)
            if centre[2] < HIDDEN_Z_CUTOFF:
                continue                     # an `or` branch did not choose this one

            geom_ids = np.asarray(
                [int(self.model.body_geomadr[bid]) for bid in patches], dtype=int)
            weights = np.pi * np.square(self.model.geom_size[geom_ids, 0])
            contact_geoms = set()
            rotation = np.asarray(self.data.xmat[body_id], dtype=float).reshape(3, 3)

            # What the cluster lies on; every patch has to land on this same geom. Cast from above.
            support, _ = self._support_under(
                centre + rotation @ np.array([0.0, 0.0, self.PROBE_RISE_M]), body_id)
            # Nothing under the dust, or a shelf over it, is a layout that cannot host the task.
            probe = centre + rotation @ np.array([0.0, 0.0, self.PROBE_RISE_M])
            above, hit_up = self._first_collidable(probe, np.array([0.0, 0.0, 1.0]), body_id)
            headroom = float(hit_up[2] - probe[2]) if above is not None else np.inf
            if support is None or headroom < dust_config.min_headroom_m:
                raise SamplingError(
                    f"dusty: {instance!r} ({body_name}) has "
                    + ("no surface beneath it" if support is None
                       else f"only {headroom:.3f} m of headroom (needs "
                            f"{dust_config.min_headroom_m})")
                    + " — the predicates left it where nobody can see or reach it. Re-draw.")
            # What the dust was PUT ON (`ontop`) beats what a ray finds: stacked plates share one answer.
            declared = self.backend.placed_on.get(int(body_id))
            if declared is not None and int(declared) > 0:
                support_body = int(declared)
                on_support = lambda g: int(self.model.geom_bodyid[int(g)]) == support_body
            else:
                support_body = -1
                on_support = lambda g: g == support
            contact_geoms.add(support)

            # Patches stay parked until every ray is cast; a placed one would block its neighbours.
            placed = {}
            if dust_config.conform:
                if support_body <= 0:
                    raise SurfaceStateError(
                        f"dusty: {instance!r} conforms to a surface, so `ontop` has to name it")
                contact_geoms.update(self._collision_geoms_of(support_body))
                self._scatter_conforming(
                    rng, dust_config, body_name, body_id, centre, rotation, support_body, patches)
            for index, patch_bid in enumerate(() if dust_config.conform else patches):
                radius = float(self.model.geom_size[geom_ids[index], 0])
                limit = max(dust_config.cluster_radius_m - radius, 0.0)
                for _ in range(self.SCATTER_DRAWS):
                    angle = rng.uniform(-np.pi, np.pi)
                    offset = limit * np.sqrt(rng.uniform()) * np.array(
                        [np.cos(angle), np.sin(angle)])
                    probe = centre + rotation @ np.array(
                        [offset[0], offset[1], self.PROBE_RISE_M])
                    geom, hit = self._support_under(probe, body_id)
                    if geom is not None and on_support(geom):
                        contact_geoms.add(geom)
                        world = hit + np.array([0.0, 0.0, dust_config.normal_offset_m])
                        placed[patch_bid] = rotation.T @ (world - centre)
                        break
                # No else: a patch that never found its support stays parked; mid-air dust is worse.
            for patch_bid, local in placed.items():
                self.model.body_pos[patch_bid] = local

            carrier, rel_pos, rel_quat = self._carrier_of(
                body_id, support, declared_body=support_body)
            self._states[instance] = _DustState(
                instance=instance,
                body_id=body_id,
                patch_body_ids=patches,
                weights=weights,
                remaining_threshold=dust_config.remaining_threshold,
                contact_geom_ids=frozenset(contact_geoms),
                carrier_body_id=carrier,
                carrier_rel_pos=rel_pos,
                carrier_rel_quat=rel_quat,
                wipe_margin_m=dust_config.wipe_margin_m,
            )
        mujoco.mj_kinematics(self.model, self.data)

    def _collision_geoms_of(self, body_id):
        """Every collidable geom of one body: a cleaner may touch any hull of a curved support."""
        return {g for g in range(int(self.model.body_geomadr[body_id]),
                                 int(self.model.body_geomadr[body_id])
                                 + int(self.model.body_geomnum[body_id]))
                if self.model.geom_contype[g] or self.model.geom_conaffinity[g]}

    def _drawn_surface(self, xy, top_z, support_body):
        """World point where a ray straight down first meets the support's drawn mesh, or None."""
        groups = np.zeros(6, dtype=np.uint8)
        groups[self.VISUAL_GEOM_GROUP] = 1
        geom_id = np.zeros(1, dtype=np.int32)
        start = np.array([xy[0], xy[1], top_z], dtype=float)
        distance = mujoco.mj_ray(self.model, self.data, start, np.array([0.0, 0.0, -1.0]),
                                 groups, 1, -1, geom_id)
        if distance < 0.0 or int(self.model.geom_bodyid[int(geom_id[0])]) != support_body:
            return None
        return start - np.array([0.0, 0.0, distance])

    def _conforming_spot(self, xy, top_z, ceiling, support_body):
        """(point, normal) of the drawn surface under `xy`, or None where no patch can lie."""
        hit = self._drawn_surface(xy, top_z, support_body)
        if hit is None or hit[2] > ceiling:
            return None
        step = self.CONFORM_NORMAL_STEP_M
        along_x = self._drawn_surface(xy + [step, 0.0], top_z, support_body)
        along_y = self._drawn_surface(xy + [0.0, step], top_z, support_body)
        if along_x is None or along_y is None:
            return None
        normal = np.cross(along_x - hit, along_y - hit)
        normal /= np.linalg.norm(normal)
        # Near-vertical: a downward ray samples such a wall too sparsely to lie on it.
        if normal[2] < self.CONFORM_MIN_NORMAL_Z:
            return None
        return hit, normal

    def _scatter_conforming(self, rng, config, body_name, body_id, centre, rotation,
                            support_body, patches):
        """Move the cluster to a random spot of the `ontop` site and lay its patches there."""
        support_name, sites = self.backend.placed_on_surface[int(body_id)]
        bounds = self.backend.region_manager.get_ontop_site_world_bounds(
            support_name, sites[0], self.data.xpos[support_body], self.data.xquat[support_body])
        top_z = float(centre[2]) + self.CONFORM_PROBE_RISE_M
        ceiling = float(centre[2]) + config.max_rise_m
        radii = self.model.geom_size[self.model.body_geomadr[patches], 0]
        for _ in range(self.CONFORM_DRAWS):
            anchor = rng.uniform(np.asarray(bounds["min"], dtype=float)[:2],
                                 np.asarray(bounds["max"], dtype=float)[:2])
            if self._conforming_spot(anchor, top_z, ceiling, support_body) is None:
                continue
            spots = []
            for radius in radii:
                limit = max(config.cluster_radius_m - float(radius), 0.0)
                for _ in range(self.SCATTER_DRAWS):
                    angle = rng.uniform(-np.pi, np.pi)
                    spot = self._conforming_spot(
                        anchor + limit * np.sqrt(rng.uniform()) * np.array(
                            [np.cos(angle), np.sin(angle)]),
                        top_z, ceiling, support_body)
                    if spot is not None:
                        spots.append(spot)
                        break
            if len(spots) == len(patches):
                break
        else:
            raise SamplingError(f"dusty: no spot on {support_name!r} holds all of {body_name!r}")

        # The body goes with its patches, so its recorded pose says where the dirt is.
        origin = self._conforming_spot(anchor, top_z, ceiling, support_body)[0]
        self.backend.utils.place_body_at_position(body_name, body_id, origin)
        mujoco.mj_kinematics(self.model, self.data)
        inverse = np.zeros(4, dtype=float)
        mujoco.mju_negQuat(inverse, np.asarray(self.data.xquat[body_id], dtype=float))
        for patch_bid, (hit, normal) in zip(patches, spots):
            tilt, local_quat = np.zeros(4, dtype=float), np.zeros(4, dtype=float)
            mujoco.mju_quatZ2Vec(tilt, normal)
            mujoco.mju_mulQuat(local_quat, inverse, tilt)
            world = hit + normal * config.normal_offset_m
            self.model.body_pos[patch_bid] = rotation.T @ (world - origin)
            self.model.body_quat[patch_bid] = local_quat

    def _alive(self, state):
        """Patches still in the world. Position IS the state — nothing else records it."""
        return self.model.body_pos[state.patch_body_ids, 2] > self.PARKED_Z / 2.0

    def remaining_fraction(self, instance):
        state = self._states.get(instance)
        if state is None or not np.any(state.weights):
            return 0.0
        return float(np.dot(self._alive(state), state.weights) / np.sum(state.weights))

    def is_dusty(self, instance):
        state = self._states.get(instance)
        if state is None:
            return False
        return self.remaining_fraction(instance) > state.remaining_threshold

    def _heads_contacting(self, head_geom_ids, target_geom_ids):
        # One array pass over the contacts; lookup tables offset by one so a flex's geom -1 reads False.
        model, data = self.model, self.data
        ncon = int(data.ncon)
        if not ncon:
            return set()
        size = int(model.ngeom) + 1
        is_head = np.zeros(size, dtype=bool)
        is_target = np.zeros(size, dtype=bool)
        is_head[np.fromiter((int(g) + 1 for g in head_geom_ids), dtype=int)] = True
        is_target[np.fromiter((int(g) + 1 for g in target_geom_ids), dtype=int)] = True
        geom1 = np.asarray(data.contact.geom1[:ncon], dtype=int)
        geom2 = np.asarray(data.contact.geom2[:ncon], dtype=int)
        first = is_head[geom1 + 1] & is_target[geom2 + 1]
        second = (~first) & is_head[geom2 + 1] & is_target[geom1 + 1]
        touching = set(geom1[first].tolist())
        touching.update(geom2[second].tolist())
        return touching

    #: Local z a parked patch is pushed to: the only thing that says "wiped", there is no flag.
    PARKED_Z = HIDDEN_POS[2]

    #: Re-draws for one patch that keeps landing off its cluster's support.
    SCATTER_DRAWS = 16

    #: MJCF group of the meshes an asset draws, as opposed to the ones it collides with.
    VISUAL_GEOM_GROUP = 2
    #: How far above the dust body a conforming ray starts: clear of the rim of a bowl.
    CONFORM_PROBE_RISE_M = 0.3
    #: Cluster centres to try before the layout is given up and redrawn.
    CONFORM_DRAWS = 64
    #: Spacing of the two extra rays that measure the surface normal under a patch.
    CONFORM_NORMAL_STEP_M = 0.004
    #: Steepest surface a patch may lie on (normal z of 0.2 is about 78 degrees).
    CONFORM_MIN_NORMAL_Z = 0.2

    #: Visual layers a downward ray may pass through before giving up.
    RAY_PASSES = 8

    #: How far above the dust body a support ray starts: clear of its own box, under any deck overhead.
    PROBE_RISE_M = 0.05

    def _flex_verts_contacting(self, flex_id, target_geom_ids):
        """World positions of the cloth where it is pressed against the dust's OWN support. A
        flex contact names either the vertex (against a plane) or the element (against a mesh,
        `vert` is -1), so both are read; vectorised over `data.contact`."""
        model, data = self.model, self.data
        ncon = int(data.ncon)
        if not ncon:
            return np.empty((0, 3))
        con = data.contact
        flex = np.asarray(con.flex[:ncon], dtype=int)
        geom = np.asarray(con.geom[:ncon], dtype=int)
        # Membership by lookup table, offset by one so a flex contact's geom -1 lands on a False slot.
        targets = np.fromiter((int(g) for g in target_geom_ids), dtype=int)
        is_target = np.zeros(int(model.ngeom) + 1, dtype=bool)
        is_target[targets + 1] = True
        vert = np.asarray(con.vert[:ncon], dtype=int)
        elem = np.asarray(con.elem[:ncon], dtype=int)
        vadr = int(model.flex_vertadr[flex_id])
        per = int(model.flex_dim[flex_id]) + 1          # verts per element
        eadr = int(model.flex_elemdataadr[flex_id])
        hits = []
        for near, far in ((0, 1), (1, 0)):
            sel = (flex[:, near] == flex_id) & is_target[geom[:, far] + 1]
            if not sel.any():
                continue
            v = vert[sel, near]
            hits.append(vadr + v[v >= 0])
            e = elem[sel, near]
            e = e[e >= 0]
            if e.size:
                base = eadr + e[:, None] * per + np.arange(per)[None, :]
                hits.append(vadr + np.asarray(model.flex_elem, dtype=int)[base.ravel()])
        if not hits:
            return np.empty((0, 3))
        idx = np.unique(np.concatenate(hits))
        if not idx.size:
            return np.empty((0, 3))
        return np.asarray(data.flexvert_xpos, dtype=float).reshape(-1, 3)[idx]

    def _wipe_with_flex(self, cleaner, state):
        """Park every patch under a contacting piece of cloth. True if anything moved."""
        centres = self._flex_verts_contacting(cleaner.flex_id, state.contact_geom_ids)
        if not len(centres):
            return False
        active = np.flatnonzero(self._alive(state))
        if not len(active):
            return False
        patches = np.asarray(self.data.xpos[state.patch_body_ids[active]], dtype=float)
        radii = self.model.geom_size[
            self.model.body_geomadr[state.patch_body_ids[active]], 0]
        # One disc per contacting vertex; a patch goes when any disc covers it.
        planar = np.linalg.norm(
            patches[None, :, :2] - centres[:, None, :2], axis=2)
        near_z = np.abs(patches[None, :, 2] - centres[:, None, 2]) <= \
            self.CONTACT_HEIGHT_TOLERANCE
        covered = np.any((planar <= cleaner.wipe_radius_m + radii[None, :]) & near_z, axis=0)
        affected = active[covered]
        if not len(affected):
            return False
        self.model.body_pos[state.patch_body_ids[affected], 2] = self.PARKED_Z
        return True

    def _carrier_of(self, body_id, support_geom, declared_body=-1):
        """(carrier body, dust pose in its frame) when the support can move, else (-1, ...).
        "Can move" means the support body has a joint: a plate carries its dirt, a table cannot."""
        if declared_body > 0:
            carrier = int(declared_body)
        elif support_geom is None:
            return -1, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
        else:
            carrier = int(self.model.geom_bodyid[int(support_geom)])
        if carrier <= 0 or int(self.model.body_jntnum[carrier]) == 0:
            return -1, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
        cpos = np.asarray(self.data.xpos[carrier], dtype=float)
        cmat = np.asarray(self.data.xmat[carrier], dtype=float).reshape(3, 3)
        rel_pos = cmat.T @ (np.asarray(self.data.xpos[body_id], dtype=float) - cpos)
        cq = np.asarray(self.data.xquat[carrier], dtype=float)
        inv = np.zeros(4, dtype=float)
        mujoco.mju_negQuat(inv, cq)
        rel_q = np.zeros(4, dtype=float)
        mujoco.mju_mulQuat(rel_q, inv, np.asarray(self.data.xquat[body_id], dtype=float))
        return carrier, tuple(float(v) for v in rel_pos), tuple(float(v) for v in rel_q)

    def _ride_carriers(self):
        """Put each carried cluster back on its carrier, before anything reads positions."""
        for state in self._states.values():
            if state.carrier_body_id < 0:
                continue
            body_id = int(state.body_id)
            joint = int(self.model.body_jntadr[body_id])
            if joint < 0 or int(self.model.jnt_type[joint]) != mujoco.mjtJoint.mjJNT_FREE:
                continue
            carrier = int(state.carrier_body_id)
            cpos = np.asarray(self.data.xpos[carrier], dtype=float)
            cmat = np.asarray(self.data.xmat[carrier], dtype=float).reshape(3, 3)
            qadr = int(self.model.jnt_qposadr[joint])
            dadr = int(self.model.jnt_dofadr[joint])
            self.data.qpos[qadr:qadr + 3] = cpos + cmat @ np.asarray(
                state.carrier_rel_pos, dtype=float)
            out = np.zeros(4, dtype=float)
            mujoco.mju_mulQuat(out, np.asarray(self.data.xquat[carrier], dtype=float),
                               np.asarray(state.carrier_rel_quat, dtype=float))
            self.data.qpos[qadr + 3:qadr + 7] = out
            # Zeroed: the dust is gravity-compensated and would otherwise drift off its carrier.
            self.data.qvel[dadr:dadr + 6] = 0.0

    #: Run the wipe every Nth substep; coarser than this misses a towel swept across a patch.
    WIPE_EVERY = 5

    def advance(self):
        """Remove every patch touched by a cleaner contacting its surface."""
        self._wipe_tick = getattr(self, "_wipe_tick", 0) + 1
        if self._wipe_tick % self.WIPE_EVERY:
            return
        self._ride_carriers()
        for state in self._states.values():
            if not np.any(self._alive(state)) or not state.contact_geom_ids:
                continue
            changed = False
            for cleaner in self._cleaners:
                if cleaner.flex_id >= 0:
                    changed |= self._wipe_with_flex(cleaner, state)
                    continue
                touching = self._heads_contacting(
                    cleaner.geom_ids, state.contact_geom_ids
                )
                for geom_id in touching:
                    box = self.backend.utils.get_geom_world_box(geom_id)
                    if box is None:
                        continue

                    active = np.flatnonzero(self._alive(state))
                    patch_positions = np.asarray(
                        self.data.xpos[state.patch_body_ids[active]], dtype=float
                    )
                    head_local = (patch_positions - box.center) @ box.rotation
                    half = 0.5 * np.asarray(box.dimensions, dtype=float)
                    radii = self.model.geom_size[
                        self.model.body_geomadr[state.patch_body_ids[active]], 0]
                    tolerance = state.wipe_margin_m + np.column_stack((
                        radii,
                        radii,
                        np.full(len(active), self.CONTACT_HEIGHT_TOLERANCE),
                    ))
                    covered = np.all(np.abs(head_local) <= half + tolerance, axis=1)
                    affected = active[covered]
                    if len(affected) == 0:
                        continue
                    # Wiping is a move, not a flag: the patch leaves the world the way it came in.
                    self.model.body_pos[state.patch_body_ids[affected], 2] = self.PARKED_Z
                    changed = True

            if changed:
                mujoco.mj_forward(self.model, self.data)


class DustyPredicate(NoHold, UnaryAtomicFormula):
    """This dust object still has patches left (SurfaceDustManager). Where the dust lies is
    set by the predicate that placed it, so there is no sub-predicate."""

    predicate = 'dusty'

    def _evaluate(self, obj_id, sub_predicate=None):
        if sub_predicate:
            raise ValueError(
                f"dusty takes no sub-predicate, got {sub_predicate} — where the dust lies "
                f"is set by the predicate that placed it")
        if self.backend.model is None or self.backend.data is None:
            return False
        return self.backend.surface_states.is_dusty(self.input)

    def _sample(self, obj_id, binary_state, sub_predicate=None):
        """Nothing to place: a dust object is born dusty; sampling it clean is unsupported."""
        if not binary_state:
            raise SamplingError(
                "dusty: sampling a dust object CLEAN is not supported — leave it out of "
                ":init instead of asking for (not (dusty ...))")


register(State(
    name='dusty',
    predicates={'dusty': DustyPredicate},
    mechanism=SurfaceDustManager,
    attr='surface_states',
    configs=('dusty', 'cleaner'),
    doc='dust patches on a surface; a cleaner wiping over them removes them',
))
