"""Cutting: a knife blade held down on a vegetable swaps it for its two authored pieces.
Every piece of a cut tree is compiled into the model; a cut parks the parent and unparks
its two children at its pose. The tree is ``states.sliceable.pieces`` (key -> two bodies);
the cut plane between two children is measured from their visual meshes. A cut needs blade
contact, edge pointing down, blade within ``max_offcentre_m`` of the seam, held for
``hold_substeps``; a knife re-arms against the pieces it made once it has risen clear."""
from __future__ import annotations


import numpy as np

import mujoco

from bhddl.mujoco.scene.constants import HIDDEN_POS, HIDDEN_Z_CUTOFF
from bhddl.mujoco.states.base import Mechanism
from bhddl.errors import SamplingError
from bhddl.logic_base import NoHold, UnaryAtomicFormula
from bhddl.mujoco.states.registry import State, register


class CutError(RuntimeError):
    """An asset or taxonomy entry that cannot support cutting. Raised at rebind."""


class _Knife:
    __slots__ = ("body_id", "body_name", "site_id", "blade_geoms", "blade_half",
                 "min_edge_down", "hold_substeps", "blade_verts")

    def __init__(self, body_id, body_name, site_id, blade_geoms, blade_half,
                 min_edge_down, hold_substeps, blade_verts=None):
        self.body_id = body_id
        self.body_name = body_name
        self.site_id = site_id
        self.blade_geoms = blade_geoms
        #: Half the blade's thickness, m, off its mesh vertices; the split gap must clear it.
        self.blade_half = blade_half
        self.min_edge_down = min_edge_down
        self.hold_substeps = hold_substeps
        #: Every blade collision vertex in the KNIFE BODY's frame, for `_blade_reach`.
        self.blade_verts = blade_verts


class _Piece:
    """One node of a cut tree: a body, the two it becomes, and the plane between them."""
    __slots__ = ("body_id", "key", "root_id", "children", "axis", "seam", "geoms",
                 "max_offcentre")

    def __init__(self, body_id, key, root_id, children, axis, seam, geoms, max_offcentre):
        self.body_id = body_id
        self.key = key
        self.root_id = root_id
        #: (body_id, body_id) this splits into, or None for a bottom piece.
        self.children = children
        #: Local axis (0..2) the cut plane's normal lies along, measured by `_seam_plane`.
        self.axis = axis
        #: Middle of the cut face in this body's frame; `max_offcentre` is measured from here.
        self.seam = seam
        self.geoms = geoms
        self.max_offcentre = max_offcentre


class CutManager(Mechanism):
    #: Minimum half-gap the two pieces are opened by along the cut normal, m.
    SEPARATION_M = 0.004
    #: Free space left between the blade and each cut face when opening the gap, m.
    CLEARANCE_M = 0.002
    #: Knife/piece pairs further apart than this skip the contact test, m.
    BROAD_PHASE_M = 0.3
    #: Default `min_edge_down`: cos of the edge-direction cone about straight down (69.5 deg).
    MIN_EDGE_DOWN = 0.35
    HOLD_SUBSTEPS = 20
    MAX_OFFCENTRE_M = 0.015

    def __init__(self, backend):
        super().__init__(backend)
        self._knives: tuple = ()
        #: body id -> _Piece, for every node of every tree that is cuttable.
        self._pieces: dict = {}
        #: root body id -> the yaw applied at its first cut, so deeper cuts inherit it.
        self._aligned: dict = {}
        #: (knife body, piece body) -> consecutive substeps the conditions have held.
        self._hold: dict = {}
        #: knife body -> {piece body: blade-site z when it was made}; see `REARM_RISE_M`.
        self._rearm: dict = {}
        #: root body -> may it be spun to meet the knife; `_spin_is_free`, decided once per bind.
        self._rotatable: dict = {}
        #: piece body -> substeps of speed cap left after its knife has cleared (ramps out).
        self._cooldown: dict = {}
        #: body id -> consecutive substeps with no blade contact, for the fresh-cut cap.
        self._blade_idle: dict = {}
        #: body id -> its geom ids, rebuilt by `rebind`; empty until then.
        self._body_geoms: dict = {}
        #: root body id -> its visual vertices in its own frame, and a KD-tree over them.
        self._root_points: dict = {}
        self._root_tree: dict = {}


    # ------------------------------------------------------------------ binding

    def rebind(self) -> None:
        """Resolve knives and cut trees from the taxonomy against this episode's bodies."""
        self._knives = ()
        self._pieces = {}
        self._root_points = {}
        self._root_tree = {}
        self._rotatable = {}
        self.reset()
        if self.model is None:
            return

        # body -> its geoms, built once per rebind for the per-piece lookups below.
        self._body_geoms = {}
        for geom in range(self.model.ngeom):
            self._body_geoms.setdefault(int(self.model.geom_bodyid[geom]), []).append(geom)

        knives = []
        for body_id in sorted(self.backend.id_to_object):
            cfg = self.backend.get_state_config(body_id, "slicer")
            if not cfg:
                continue
            name = self.backend.id_to_object.get(body_id, str(body_id))
            site = str(cfg.get("blade_site") or "")
            site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE,
                                        f"{name}_{site}") if site else -1
            if site_id < 0 and site:
                site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site)
            if site_id < 0:
                raise CutError(
                    f"slicer {name!r} names blade_site {site!r} and no such site exists. "
                    f"The site is WHERE the edge is, and only the asset knows that.")
            geoms = tuple(self.backend.utils.geom_ids_with_suffixes(
                body_id, cfg.get("geom_suffixes") or ()))
            if not geoms:
                raise CutError(
                    f"slicer {name!r} matched no geom for suffixes "
                    f"{tuple(cfg.get('geom_suffixes') or ())!r}. Without them the trigger "
                    f"would accept the handle, and setting the knife down would cut.")
            knives.append(_Knife(body_id, name, site_id, geoms,
                                 self._blade_half_thickness(body_id, geoms),
                                 float(cfg.get("min_edge_down", self.MIN_EDGE_DOWN)),
                                 int(cfg.get("hold_substeps", self.HOLD_SUBSTEPS)),
                                 self._blade_vertices(geoms)))
        self._knives = tuple(knives)
        if not self._knives:
            return

        for body_id in sorted(self.backend.id_to_object):
            cfg = self.backend.get_state_config(body_id, "sliceable")
            if not cfg:
                continue
            self._bind_tree(body_id, cfg)
            self._cache_root_shape(body_id)

    def _bind_tree(self, root_id, cfg):
        """Walk `states.sliceable.pieces` and register every cuttable node of one tree."""
        name = self.backend.id_to_object.get(root_id, "")
        asset, _, index = name.rpartition("_")
        if not index.isdigit():
            raise CutError(
                f"sliceable body {name!r} does not end in an instance index, so its "
                f"pieces cannot be matched to it by name")
        table = dict(cfg.get("pieces") or {})
        if not table:
            raise CutError(f"sliceable {name!r} has an empty `pieces` table")
        offcentre = float(cfg.get("max_offcentre_m", self.MAX_OFFCENTRE_M))

        def body_of(piece_asset):
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                    f"{piece_asset}_{index}")
            if bid < 0:
                raise CutError(
                    f"sliceable {name!r} wants piece body {piece_asset}_{index!s} and the "
                    f"scene has none. Every piece must be declared in the activity's "
                    f":objects and parked with `(absent ...)` in its :init -- there is no "
                    f"other way into the model.")
            return int(bid)

        pending = [("_", root_id)]
        while pending:
            key, body_id = pending.pop()
            kids = table.get(key)
            children = None
            if kids:
                children = tuple(body_of(k) for k in kids)
            axis, seam = self._seam_plane(body_id, children) if children else (0, None)
            self._pieces[body_id] = _Piece(
                body_id, key, root_id, children, axis, seam,
                self._collision_geoms(body_id),
                offcentre)
            if children:
                for tag, child in zip(kids, children):
                    child_key = tag[len(asset) + 1:] if tag.startswith(asset) else tag
                    pending.append((child_key, child))

    def _visual_points(self, body_id):
        """A body's VISUAL mesh vertices in its own frame, from the compiled arrays."""
        out = []
        for geom in self._body_geoms.get(int(body_id), ()):
            if int(self.model.geom_group[geom]) != 2:
                continue
            mesh = int(self.model.geom_dataid[geom])
            if mesh < 0:
                continue
            adr = int(self.model.mesh_vertadr[mesh])
            num = int(self.model.mesh_vertnum[mesh])
            verts = np.asarray(self.model.mesh_vert[adr:adr + num]).reshape(-1, 3)
            # Same re-centre-and-rotate undo as `_blade_half_thickness`, same reason.
            mat = np.zeros(9, dtype=float)
            mujoco.mju_quat2Mat(mat, np.asarray(self.model.geom_quat[geom], float))
            out.append(verts @ mat.reshape(3, 3).T + np.asarray(self.model.geom_pos[geom]))
        return np.vstack(out) if out else np.empty((0, 3))

    def _visual_bounds(self, body_id):
        """AABB of a body's VISUAL meshes in its own frame."""
        pts = self._visual_points(body_id)
        if not len(pts):
            return np.full(3, np.inf), np.full(3, -np.inf)
        return pts.min(axis=0), pts.max(axis=0)

    #: Rise of the blade site from where it cut before it may cut that cut's children, m.
    REARM_RISE_M = 0.010

    def _cache_root_shape(self, root_id):
        """Keep a whole vegetable's surface, and a tree over it, for `_spin_is_free`."""
        pts = self._visual_points(root_id)
        if len(pts) < 4:
            return
        self._root_points[int(root_id)] = pts
        try:
            from scipy.spatial import cKDTree
        except ImportError:                      # `_spin_is_free` falls back to brute force
            return
        self._root_tree[int(root_id)] = cKDTree(pts)

    #: Furthest the SPUN surface may land from the original one for the spin to apply, m.
    SPIN_FREE_M = 0.010

    def _spin_is_free(self, root_id, before, after):
        """Does turning this vegetable from `before` to `after` leave its surface within
        `SPIN_FREE_M` of where it was? True for round produce, False for long produce."""
        pts = self._root_points.get(int(root_id))
        if pts is None:
            return True
        r0 = np.zeros(9, dtype=float)
        r1 = np.zeros(9, dtype=float)
        mujoco.mju_quat2Mat(r0, np.asarray(before, dtype=float))
        mujoco.mju_quat2Mat(r1, np.asarray(after, dtype=float))
        # The turn in the body's own frame: p sits at R0 p before and R1 p after.
        moved = pts @ (r0.reshape(3, 3).T @ r1.reshape(3, 3)).T
        tree = self._root_tree.get(int(root_id))
        if tree is not None:
            return float(tree.query(moved)[0].max()) <= self.SPIN_FREE_M
        gap = np.sqrt(((moved[:, None, :] - pts[None, :, :]) ** 2).sum(-1)).min(axis=1)
        return float(gap.max()) <= self.SPIN_FREE_M

    #: Two children must be disjoint along the seam axis and overlap along the other two, m.
    SEAM_DISJOINT_M = 0.001
    SEAM_OVERLAP_M = 0.010

    def _seam_plane(self, body_id, children):
        """(local axis, point) of the plane between two children, from their VISUAL mesh
        bounds: disjoint along the axis, co-extensive along the other two. Colliders are
        hulls that bulge past the cut and would pick the wrong axis."""
        bounds = [self._visual_bounds(child) for child in children]
        if not all(np.isfinite(lo).all() for lo, _hi in bounds):
            raise CutError(
                f"cut piece {self.backend.id_to_object.get(int(children[0]))!r} has no "
                f"visual mesh geoms, so the plane it was cut on cannot be measured.")
        overlap = (np.minimum(bounds[0][1], bounds[1][1])
                   - np.maximum(bounds[0][0], bounds[1][0]))
        axis = int(np.argmin(overlap))
        others = [overlap[i] for i in range(3) if i != axis]
        if overlap[axis] > self.SEAM_DISJOINT_M or min(others) < self.SEAM_OVERLAP_M:
            raise CutError(
                f"cut pieces {[self.backend.id_to_object.get(int(c)) for c in children]} "
                f"do not meet on one plane: overlaps {np.round(overlap * 1000, 2)} mm. "
                f"Two children of a cut must be disjoint along the plane's normal and "
                f"overlap along the other two.")
        # Middle of the cut face: the parent's midpoint, moved to where the children meet.
        lo, hi = self._visual_bounds(body_id)
        seam = (lo + hi) / 2.0
        seam[axis] = float(min(bounds[0][1][axis], bounds[1][1][axis]))
        return axis, seam

    def _blade_half_thickness(self, body_id, geoms):
        """Half the blade's thickness along the body's local z, m, from the collision mesh
        vertices (`geom_size` means nothing for a mesh geom)."""
        half = 0.0
        for geom in geoms:
            mesh = int(self.model.geom_dataid[int(geom)])
            if mesh < 0:
                continue
            adr = int(self.model.mesh_vertadr[mesh])
            num = int(self.model.mesh_vertnum[mesh])
            verts = np.asarray(self.model.mesh_vert[adr:adr + num]).reshape(-1, 3)
            # `mesh_vert` is re-centred and rotated at compile; `geom_pos`/`geom_quat` undo it.
            mat = np.zeros(9, dtype=float)
            mujoco.mju_quat2Mat(mat, np.asarray(self.model.geom_quat[int(geom)], float))
            local = verts @ mat.reshape(3, 3).T + np.asarray(self.model.geom_pos[int(geom)])
            half = max(half, float(np.max(np.abs(local[:, 2]))))
        return half

    def _blade_vertices(self, geoms):
        """Every blade collision vertex in the knife BODY's frame (or None), for `_blade_reach`."""
        out = []
        for geom in geoms:
            mesh = int(self.model.geom_dataid[int(geom)])
            if mesh < 0:
                continue
            adr = int(self.model.mesh_vertadr[mesh])
            num = int(self.model.mesh_vertnum[mesh])
            verts = np.asarray(self.model.mesh_vert[adr:adr + num]).reshape(-1, 3)
            mat = np.zeros(9, dtype=float)
            mujoco.mju_quat2Mat(mat, np.asarray(self.model.geom_quat[int(geom)], float))
            out.append(verts @ mat.reshape(3, 3).T
                       + np.asarray(self.model.geom_pos[int(geom)]))
        return np.vstack(out) if out else None

    def _blade_reach(self, knife, axis_w, blade_p, span):
        """How far the blade reaches from `blade_p` along `axis_w` (world), m, over the
        vertices within `span` of the edge height; exceeds `blade_half` for a rolled knife."""
        if knife is None or knife.blade_verts is None:
            return 0.0
        mat = np.asarray(self.data.xmat[knife.body_id], dtype=float).reshape(3, 3)
        pos = np.asarray(self.data.xpos[knife.body_id], dtype=float)
        world = knife.blade_verts @ mat.T + pos
        rel = world - np.asarray(blade_p, dtype=float)
        near = np.abs(rel[:, 2]) <= float(span)
        if not near.any():
            return 0.0
        return float(np.max(np.abs(rel[near] @ np.asarray(axis_w, dtype=float))))

    def _collision_geoms(self, body_id):
        """Every geom of this body, collidable or not: parked pieces have collision switched
        off at bind time, so filtering on contype would return nothing for them."""
        return tuple(int(g) for g in self._body_geoms.get(int(body_id), ()))

    def reset(self) -> None:
        self._hold.clear()
        self._aligned.clear()
        self._rearm.clear()
        self._cooldown.clear()
        self._blade_idle.clear()

    # ----------------------------------------------------------------- querying

    def is_sliced(self, body_id) -> bool:
        """True when this body has been cut: it is parked and a descendant of it is not.
        Derived from body poses, not latched, so it reads the same on a replayed frame."""
        piece = self._pieces.get(int(body_id))
        if piece is None or not piece.children:
            return False
        if not self._parked(piece.body_id):
            return False
        return any(not self._parked(child) for child in self._descendants(piece))

    def _descendants(self, piece):
        out = []
        stack = list(piece.children or ())
        while stack:
            body_id = stack.pop()
            out.append(body_id)
            child = self._pieces.get(body_id)
            if child is not None and child.children:
                stack.extend(child.children)
        return out

    def _parked(self, body_id) -> bool:
        return float(self.data.xpos[int(body_id)][2]) < HIDDEN_Z_CUTOFF

    # ----------------------------------------------------------------- stepping

    def advance(self) -> None:
        if not self._knives or not self._pieces or self.model is None:
            return
        self._damp_fresh()
        for knife in self._knives:
            if self._parked(knife.body_id):
                continue
            blade_p = np.asarray(self.data.site_xpos[knife.site_id], dtype=float)
            mat = np.asarray(self.data.site_xmat[knife.site_id], dtype=float).reshape(3, 3)
            edge = -mat[:, 1]
            if float(edge[2]) > -knife.min_edge_down:
                # Edge not pointing down: nothing on this knife can be cutting.
                self._forget(knife.body_id)
                continue
            normal = mat[:, 2]
            armed = self._rearm.get(knife.body_id)
            for piece in list(self._pieces.values()):
                if not piece.children or self._parked(piece.body_id):
                    continue
                centre = (np.asarray(self.data.xpos[piece.body_id], dtype=float)
                          + np.asarray(self.data.xmat[piece.body_id],
                                       dtype=float).reshape(3, 3) @ piece.seam)
                if float(np.linalg.norm(centre - blade_p)) > self.BROAD_PHASE_M:
                    self._hold.pop((knife.body_id, piece.body_id), None)
                    # `armed` is NOT cleared here: a piece thrown out of range stays blocked.
                    continue
                offcentre = abs(float(np.dot(normal, centre - blade_p)))
                if offcentre > piece.max_offcentre:
                    self._hold.pop((knife.body_id, piece.body_id), None)
                    continue
                was_armed = bool(armed is not None and piece.body_id in armed)
                if was_armed:
                    # A piece this knife made stays blocked until the knife has risen clear.
                    if float(blade_p[2]) <= armed[piece.body_id] + self.REARM_RISE_M:
                        self._hold.pop((knife.body_id, piece.body_id), None)
                        continue
                    del armed[piece.body_id]
                    # Ramp the speed cap out, unless `_damp_fresh` already has.
                    if self._blade_idle.get(piece.body_id, 0) < self.FRESH_CONTACT_IDLE:
                        self._cooldown[piece.body_id] = self.COOLDOWN_SUBSTEPS
                    self._blade_idle.pop(piece.body_id, None)
                if not self._yaw_ok(piece, normal):
                    # Blade lies across this piece's seam, not along it; see `COS_MAX_YAW`.
                    self._hold.pop((knife.body_id, piece.body_id), None)
                    continue
                touching = self._blade_touching(knife, piece)
                if not touching:
                    self._hold.pop((knife.body_id, piece.body_id), None)
                    continue
                key = (knife.body_id, piece.body_id)
                self._hold[key] = self._hold.get(key, 0) + 1
                if self._hold[key] >= knife.hold_substeps:
                    self._hold.pop(key, None)
                    self._split(piece, normal, knife.blade_half, blade_p, knife)
                    # The rise that ends the stroke is measured from here, per child.
                    made_at = float(blade_p[2])
                    self._rearm.setdefault(knife.body_id, {}).update(
                        {child: made_at for child in piece.children})

    #: Min horizontal |cos| between seam axis and blade normal for reach to widen the gap.
    REACH_ALIGN_MIN = 0.9          # ~25 degrees of YAW

    #: Hard ceiling on the half-gap whatever the blade's reach says, m.
    MAX_GAP_M = 0.012

    #: Min |cos| of blade-to-seam yaw for a vegetable that cannot spin to meet it (45 deg).
    COS_MAX_YAW = 0.707

    def _can_rotate(self, root_id) -> bool:
        """Would this vegetable turn to meet the knife? `_spin_is_free` at a quarter turn,
        the most `_align_to_blade` ever spins; cached per root."""
        key = int(root_id)
        known = self._rotatable.get(key)
        if known is None:
            quat = np.asarray(self.data.xquat[key], dtype=float)
            half = np.array([np.cos(np.pi / 4.0), 0.0, 0.0, np.sin(np.pi / 4.0)])
            spun = np.zeros(4, dtype=float)
            mujoco.mju_mulQuat(spun, half, quat)
            known = bool(self._spin_is_free(key, quat, spun))
            self._rotatable[key] = known
        return known

    def _yaw_ok(self, piece, blade_normal, limit=None) -> bool:
        """Is the blade square enough to this piece's seam to cut it?"""
        if limit is None:
            limit = self.COS_MAX_YAW
            if self._can_rotate(piece.root_id):
                return True      # it turns to meet the knife, so any yaw is a good cut
        axis = (np.asarray(self.data.xmat[piece.body_id], dtype=float).reshape(3, 3)
                [:, piece.axis]).copy()
        axis[2] = 0.0
        flat = np.asarray(blade_normal, dtype=float).copy()
        flat[2] = 0.0
        denom = float(np.linalg.norm(axis)) * float(np.linalg.norm(flat))
        if denom < 1e-9:
            return True
        return abs(float(np.dot(axis, flat)) / denom) >= limit

    #: Speed ceiling for a just-cut piece while the blade is still touching it, m/s.
    FRESH_CUT_SPEED = 0.25
    #: Same cap for angular rate, rad/s.
    FRESH_CUT_SPIN = 6.0

    #: Substeps over which the cap is lifted once the knife is clear.
    COOLDOWN_SUBSTEPS = 300

    #: Substeps of no blade contact after which a just-cut piece starts its cooldown.
    FRESH_CONTACT_IDLE = 100

    def _damp_fresh(self) -> None:
        """Cap the speed and spin of every just-cut piece its knife is still touching, and
        ramp the cap out over `COOLDOWN_SUBSTEPS` once contact has been gone for
        `FRESH_CONTACT_IDLE` substeps."""
        limits = {}
        for knife in self._knives:
            made = self._rearm.get(knife.body_id)
            if not made:
                continue
            for body_id in list(made):
                piece = self._pieces.get(body_id)
                if piece is None or self._parked(body_id):
                    continue
                if self._blade_touching(knife, piece):
                    self._blade_idle[body_id] = 0
                    limits[body_id] = 1.0
                    continue
                idle = self._blade_idle.get(body_id, 0) + 1
                self._blade_idle[body_id] = idle
                if idle < self.FRESH_CONTACT_IDLE:
                    limits[body_id] = 1.0
                elif idle == self.FRESH_CONTACT_IDLE:
                    self._cooldown[body_id] = self.COOLDOWN_SUBSTEPS
        for body_id, left in list(self._cooldown.items()):
            left -= 1
            if left <= 0:
                del self._cooldown[body_id]
                continue
            self._cooldown[body_id] = left
            # 1 at the moment of release, growing without bound as it runs out
            limits.setdefault(body_id, self.COOLDOWN_SUBSTEPS / max(left, 1))
        for body_id, scale in limits.items():
            joint = int(self.model.body_jntadr[int(body_id)])
            if joint < 0 or int(self.model.jnt_type[joint]) != mujoco.mjtJoint.mjJNT_FREE:
                continue
            adr = int(self.model.jnt_dofadr[joint])
            vel = self.data.qvel[adr:adr + 3]
            speed = float(np.linalg.norm(vel))
            cap = self.FRESH_CUT_SPEED * scale
            if speed > cap:
                vel *= cap / speed
            spin = self.data.qvel[adr + 3:adr + 6]
            rate = float(np.linalg.norm(spin))
            if rate > self.FRESH_CUT_SPIN * scale:
                spin *= (self.FRESH_CUT_SPIN * scale) / rate

    def _forget(self, knife_body):
        for key in [k for k in self._hold if k[0] == knife_body]:
            del self._hold[key]

    def _blade_touching(self, knife, piece) -> bool:
        """Is there a live `data.contact` between a blade geom and a geom of this piece?"""
        blade = knife.blade_geoms
        mine = piece.geoms
        for i in range(int(self.data.ncon)):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in blade and g2 in mine) or (g2 in blade and g1 in mine):
                return True
        return False

    # ------------------------------------------------------------------ cutting

    def _split(self, piece, blade_normal, knife_half, blade_p, knife) -> None:
        """Park this piece and open its two children about its own pose along the authored
        seam. `blade_p`/`knife` only widen the gap for a rolled blade (`_blade_reach`);
        the first cut of a tree may spin it about world z to meet the blade."""
        pos = np.asarray(self.data.xpos[piece.body_id], dtype=float).copy()
        quat = np.asarray(self.data.xquat[piece.body_id], dtype=float).copy()

        if piece.root_id not in self._aligned:
            spun = self._align_to_blade(quat, piece.axis, blade_normal)
            # Round produce turns to meet the knife; long produce is cut where it lies.
            if self._spin_is_free(piece.root_id, quat, spun):
                quat = spun
            # Marked either way: a tree gets one chance to meet the knife.
            self._aligned[piece.root_id] = True

        # The seam normal in world, from the pose the children will be given.
        mat = np.zeros(9, dtype=float)
        mujoco.mju_quat2Mat(mat, quat)
        axis_w = mat.reshape(3, 3)[:, piece.axis]

        gap = max(self.SEPARATION_M, knife_half + self.CLEARANCE_M)
        if blade_p is not None and knife is not None:
            # Widen for the blade's reach only when its normal lies (horizontally) along the seam.
            flat = np.asarray(blade_normal, dtype=float).copy()
            flat[2] = 0.0
            flat_axis = np.asarray(axis_w, dtype=float).copy()
            flat_axis[2] = 0.0
            nf = float(np.linalg.norm(flat)) * float(np.linalg.norm(flat_axis))
            if nf > 1e-9 and abs(float(np.dot(flat_axis, flat)) / nf) >= self.REACH_ALIGN_MIN:
                lo, hi = self._visual_bounds(piece.body_id)
                span = 0.5 * float(hi[2] - lo[2]) if np.all(np.isfinite(lo)) else 0.03
                reach = self._blade_reach(knife, axis_w, blade_p, span)
                gap = min(max(gap, reach + self.CLEARANCE_M), self.MAX_GAP_M)
        # The pieces open where the vegetable is, not where the blade is.
        seam = pos
        for child, sign in zip(piece.children, (1.0, -1.0)):
            self._place(child, seam + axis_w * (sign * gap), quat)
        self._place(piece.body_id, HIDDEN_POS, quat)

        # Kinematics first (`xpos` is still pre-swap), then collision flags for the parked set.
        mujoco.mj_kinematics(self.model, self.data)
        sync = getattr(self.backend, "parked_collision_sync", None)
        if callable(sync):
            sync()

    def _align_to_blade(self, quat, axis, blade_normal):
        """Spin `quat` about world z so local `axis` lands on the horizontal part of
        `blade_normal`; never more than a quarter turn."""
        want = np.array([float(blade_normal[0]), float(blade_normal[1]), 0.0])
        length = float(np.linalg.norm(want))
        if length < 1e-6:
            return quat
        want /= length
        mat = np.zeros(9, dtype=float)
        mujoco.mju_quat2Mat(mat, quat)
        have = mat.reshape(3, 3)[:, axis]
        have = np.array([float(have[0]), float(have[1]), 0.0])
        if float(np.linalg.norm(have)) < 1e-6:
            return quat
        have /= float(np.linalg.norm(have))
        delta = float(np.arctan2(float(np.cross(have, want)[2]), float(np.dot(have, want))))
        # The plane is two-sided: a half-turn is the same cut, so take the nearer one.
        if delta > np.pi / 2.0:
            delta -= np.pi
        elif delta < -np.pi / 2.0:
            delta += np.pi
        spin = np.array([np.cos(delta / 2.0), 0.0, 0.0, np.sin(delta / 2.0)], dtype=float)
        out = np.zeros(4, dtype=float)
        mujoco.mju_mulQuat(out, spin, np.asarray(quat, dtype=float))
        return out

    def _place(self, body_id, pos, quat):
        joint = int(self.model.body_jntadr[int(body_id)])
        if joint < 0 or int(self.model.jnt_type[joint]) != mujoco.mjtJoint.mjJNT_FREE:
            raise CutError(
                f"cut piece {self.backend.id_to_object.get(int(body_id))!r} has no free "
                f"joint; the manager moves it by writing qpos")
        qadr = int(self.model.jnt_qposadr[joint])
        dadr = int(self.model.jnt_dofadr[joint])
        self.data.qpos[qadr:qadr + 3] = pos
        self.data.qpos[qadr + 3:qadr + 7] = quat
        # A parked body has been in free fall all episode; it must not keep that velocity.
        self.data.qvel[dadr:dadr + 6] = 0.0


class SlicedPredicate(NoHold, UnaryAtomicFormula):
    """This object has been cut open: it is parked and something it became is not.
    Reads CutManager; the state is DERIVED from where the bodies are, not latched, so a
    reset needs no undo and a replayed frame evaluates the same as the live one."""

    predicate = 'sliced'

    def _evaluate(self, obj_id, sub_predicate=None):
        if sub_predicate:
            raise ValueError(f"sliced takes no sub-predicate, got {sub_predicate}")
        if self.backend.model is None or self.backend.data is None:
            return False
        return self.backend.cut.is_sliced(obj_id)

    def _sample(self, obj_id, binary_state, sub_predicate=None):
        """Nothing to place: `(not (sliced ...))` is the compiled default."""
        if binary_state:
            raise SamplingError(
                "sliced cannot be sampled: a vegetable is cut by the knife, not by "
                "placement - put `(sliced ...)` in the goal, not the init")


register(State(
    name='sliced',
    predicates={'sliced': SlicedPredicate},
    mechanism=CutManager,
    attr='cut',
    configs=('sliceable', 'slicer'),
    doc='a blade pressed through a sliceable object splits it into its authored pieces',
))
