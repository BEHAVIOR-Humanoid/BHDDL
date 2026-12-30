"""MuJoCo geometry and body-state utilities."""

import re
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from bhddl.mujoco.scene.cardinal import CARDINAL_LOCAL_XY, SCENE_CARDINAL_FRAME_BODY
from bhddl.utils import load_usd_manifest
from bhddl.config import ASSET_ROOT_PARENT

# MJCF group 4 is reserved for physics-only supports, outside the scored outline.
_AUXILIARY_GEOM_GROUP = 4

#: Sign pattern of a box's eight corners, for `_box_corners`.
_BOX_CORNER_SIGNS = np.array([
    [-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
    [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1],
], dtype=float)

#: `_quat_to_matrix` memo: the quaternion's float64 bytes -> rotation matrix. See it.
_QUAT_MATRIX_CACHE = {}
_QUAT_MATRIX_CAP = 4096


def _in_subtree(model, body, root):
    """Is `body` `root` or one of its descendants?"""
    while body > 0:
        if body == root:
            return True
        body = int(model.body_parentid[body])
    return body == root


def first_collidable_hit(model, data, start, direction, *, exclude_body=-1, reach=np.inf,
                         passes=8, normal=None):
    """(geom id, distance) of the first COLLIDABLE geom along the ray from `start`, or (None, None).

    `mj_ray` reports the nearest geom of any render group, so a visual mesh drawn at the same
    height as its collider can shadow it: each pass masks off the render group just hit and
    casts again, up to `passes` times. `exclude_body` and its whole subtree are skipped (mj_ray's
    own bodyexclude is one body; a hinged or multi-part object is several), the ray resuming just
    past each such hit. A hit farther than `reach` ends the search. `normal`, if given, is the
    length-3 array mj_ray fills with the hit normal. `distance` is measured from `start`.
    """
    start = np.asarray(start, dtype=float)
    direction = np.asarray(direction, dtype=float)
    geom_id = np.zeros(1, dtype=np.int32)
    groups = np.ones(6, dtype=np.uint8)
    exclude_body = int(exclude_body)
    offset = 0.0                                     # distance already walked past own-subtree hits
    for _ in range(passes):
        origin = start + direction * offset
        if normal is None:
            distance = mujoco.mj_ray(model, data, origin, direction, groups, 1, exclude_body, geom_id)
        else:
            distance = mujoco.mj_ray(model, data, origin, direction, groups, 1, exclude_body,
                                     geom_id, normal)
        gid = int(geom_id[0])
        if distance < 0.0 or gid < 0 or offset + distance > reach:
            return None, None
        distance += offset
        if exclude_body >= 0 and _in_subtree(model, int(model.geom_bodyid[gid]), exclude_body):
            offset = distance + 1e-6                 # step past the object's own part and look again
            continue
        if model.geom_contype[gid] or model.geom_conaffinity[gid]:
            return gid, float(distance)
        group = int(model.geom_group[gid])
        if group >= len(groups) or not groups[group]:
            return None, None
        groups[group] = 0
    return None, None


def clip_float(x, lo, hi):
    """`np.clip(x, lo, hi)` for one float, bit for bit (numpy's NaN and tie rules), without the
    ufunc dispatch."""
    y = x if (x != x or x > lo) else lo
    return y if (y != y or y < hi) else hi


@dataclass(frozen=True)
class WorldBox:
    """Live oriented box and its enclosing world AABB."""

    center: np.ndarray
    dimensions: np.ndarray
    rotation: np.ndarray
    corners: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    @property
    def world_half_extents(self):
        return 0.5 * (self.upper - self.lower)


@dataclass(frozen=True)
class SurfaceFrame:
    """Finite top surface expressed by two tangents and an outward normal."""

    center: np.ndarray
    tangent_u: np.ndarray
    tangent_v: np.ndarray
    normal: np.ndarray
    half_extents: np.ndarray

    @property
    def rotation(self):
        """Matrix whose columns are tangent U, tangent V, and the normal."""
        return np.column_stack((self.tangent_u, self.tangent_v, self.normal))

    @property
    def corners(self):
        u = self.tangent_u * self.half_extents[0]
        v = self.tangent_v * self.half_extents[1]
        return np.asarray([
            self.center - u - v,
            self.center - u + v,
            self.center + u - v,
            self.center + u + v,
        ])

    @property
    def lower(self):
        return np.min(self.corners, axis=0)

    @property
    def upper(self):
        return np.max(self.corners, axis=0)


@dataclass(frozen=True)
class LimitedHinge:
    """A limited scalar joint (hinge or slide) whose travel is one number with zero at the shut end."""

    joint_id: int
    name: str
    qpos_address: int
    dof_address: int
    closed_position: float
    open_position: float
    #: True when zero is the interior of the travel and both ends are open (opt-in per synset).
    two_sided: bool = False


class MuJoCoUtils:
    """Geometry and body-state operations over the backend's live model."""

    #: Body name -> 2x2 matrix mapping semantic +X/+Y onto the body's physical local XY.
    SEMANTIC_FRAME_OVERRIDES = {
        "pelvis": np.array([[0.0, -1.0], [1.0, 0.0]]),
    }

    def __init__(self, backend):
        self._backend = backend
        self._subtree_bodies = {}
        self._subtree_geoms = {}
        self._fingertip_geoms = None
        self._subtree_mesh = {}
        #: (body, normal) -> support point, valid for one evaluation pass (see lowest_collision_point).
        self._lcp_cache = {}
        self._lcp_stamp = None
        #: Jointless parent body -> flex whose vertex bodies hang off it. See flex_of_body.
        self._flex_roots = None
        self._flex_roots_model = None
        #: Jointless parent body -> every flex under it. See flex_ids_of_root.
        self._flex_root_members = {}
        #: Cloth root -> root-frame vertex positions it starts from. See _flex_start_pose.
        self._flex_start_poses = {}

    @property
    def model(self):
        return self._backend.model

    @property
    def data(self):
        return self._backend.data

    # ---- deformables ------------------------------------------------------------------
    # A cloth is a `flexcomp dof="full"` under a MOCAP body: its vertices are bodies on slide joints
    # in the root's frame, and the root is moved through mocap_pos/mocap_quat (a static body's
    # `body_pos` is not re-read while tree sleeping is on). `follow_flex_roots` keeps it on the sheet.

    def flex_of_body(self, body_id):
        """The flex whose vertex bodies are children of `body_id`, or -1; only a jointless parent counts."""
        model = self.model
        if model is None:
            return -1
        if self._flex_roots is None or self._flex_roots_model is not model:
            roots = {}
            members = {}
            for flex_id in range(int(model.nflex)):
                n = int(model.flex_vertnum[flex_id])
                if not n:
                    continue
                adr = int(model.flex_vertadr[flex_id])
                parent = int(model.body_parentid[int(model.flex_vertbodyid[adr])])
                if parent > 0 and int(model.body_jntnum[parent]) == 0:
                    roots.setdefault(parent, flex_id)
                    members.setdefault(parent, []).append(flex_id)
            self._flex_roots = roots
            self._flex_root_members = members
            self._flex_start_poses = {}
            self._flex_roots_model = model
        return self._flex_roots.get(int(body_id), -1)

    def is_movable_body(self, body_id):
        """Whether a placement sampler can move this body: it has a joint, or it is a
        cloth root (moved through its mocap frame)."""
        if self.model is None:
            return False
        return int(self.model.body_jntadr[int(body_id)]) >= 0 or self.flex_of_body(body_id) >= 0

    def flex_vertex_bodies(self, flex_id):
        """Body ids of the flex's vertices (a `dof="full"` flex has one body per vertex)."""
        model = self.model
        adr, n = int(model.flex_vertadr[flex_id]), int(model.flex_vertnum[flex_id])
        return np.asarray(model.flex_vertbodyid[adr:adr + n], dtype=int)

    def flex_vertex_qpos_index(self, flex_id):
        """qpos indices of the vertices' slide joints, (nvert, 3) in x, y, z order."""
        model = self.model
        bodies = self.flex_vertex_bodies(flex_id)
        qadr = np.asarray(model.jnt_qposadr[model.body_jntadr[bodies]], dtype=int)
        return qadr[:, None] + np.arange(3)[None, :]

    def flex_ids_of_root(self, body_id):
        """Every flex under a cloth root. A towel has one; a garment is several stitched
        patches, and a root move that compensated only the first would shift the others."""
        self.flex_of_body(body_id)
        return tuple(self._flex_root_members.get(int(body_id), ()))

    def _flex_root_vertices(self, body_id):
        """(vertex bodies, their qpos indices) across every flex under a cloth root."""
        flex_ids = self.flex_ids_of_root(body_id)
        return (np.concatenate([self.flex_vertex_bodies(f) for f in flex_ids]),
                np.concatenate([self.flex_vertex_qpos_index(f) for f in flex_ids]))

    def _flex_start_pose(self, body_id, bodies):
        """Root-frame vertex positions a cloth starts from (`<asset>_start.npz` beside the .usd),
        or None to start as authored."""
        body_id = int(body_id)
        if body_id in self._flex_start_poses:
            return self._flex_start_poses[body_id]
        model = self.model
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(b)) for b in bodies]
        pose = None
        match = re.match(r"(.+)_p\d+_\d+$", names[0] or "")
        if match:
            repo = Path(ASSET_ROOT_PARENT)
            manifest = load_usd_manifest()
            usd = manifest.get(match.group(1))
            path = repo / usd.replace(".usd", "_start.npz") if usd else None
            if path is not None and path.exists():
                with np.load(path) as z:
                    saved = dict(zip(z["parts"].tolist(), z["pos"]))
                pose = np.array([saved[n] for n in names], dtype=float)
        self._flex_start_poses[body_id] = pose
        return pose

    def _set_flex_root_pose(self, body_id, position=None, quaternion=None):
        """Write a cloth root's frame and still its vertices."""
        model, data = self.model, self.data
        body_id = int(body_id)
        parent = int(model.body_parentid[body_id])
        mocap = int(model.body_mocapid[body_id])
        if position is not None:
            world = np.asarray(position, dtype=float)
            if mocap >= 0:
                data.mocap_pos[mocap] = world
            elif parent == 0:
                model.body_pos[body_id] = world
            else:
                p_mat = np.asarray(data.xmat[parent], dtype=float).reshape(3, 3)
                model.body_pos[body_id] = p_mat.T @ (world - np.asarray(data.xpos[parent]))
        if quaternion is not None:
            quat = np.asarray(quaternion, dtype=float)
            if mocap >= 0:
                data.mocap_quat[mocap] = quat
            elif parent == 0:
                model.body_quat[body_id] = quat
            else:
                p_q = np.zeros(4); mujoco.mju_mat2Quat(p_q, data.xmat[parent])
                inv = np.zeros(4); mujoco.mju_negQuat(inv, p_q)
                local = np.zeros(4); mujoco.mju_mulQuat(local, inv, quat)
                model.body_quat[body_id] = local
        bodies, qidx = self._flex_root_vertices(body_id)
        dadr = np.asarray(model.jnt_dofadr[model.body_jntadr[bodies]], dtype=int)
        data.qvel[(dadr[:, None] + np.arange(3)[None, :]).ravel()] = 0.0
        pose = self._flex_start_pose(body_id, bodies)
        if pose is not None:
            data.qpos[qidx.ravel()] = (pose - model.body_pos[bodies]).ravel()

    def follow_flex_roots(self):
        """Move every cloth root onto its vertex centroid, leaving the vertices where they
        are. Call once per evaluation, before the kinematics pass that the predicates read.
        Returns the number of roots moved."""
        model, data = self.model, self.data
        if model is None or data is None or not int(model.nflex):
            return 0
        self.flex_of_body(0)                       # populate the cache
        moved = 0
        for root in self._flex_roots:
            bodies, qidx = self._flex_root_vertices(root)
            delta_world = np.asarray(data.xpos[bodies], dtype=float).mean(axis=0) \
                - np.asarray(data.xpos[root], dtype=float)
            if float(np.abs(delta_world).max()) < 1e-6:
                continue
            rot = np.asarray(data.xmat[root], dtype=float).reshape(3, 3)
            delta_local = rot.T @ delta_world
            parent = int(model.body_parentid[root])
            mocap = int(model.body_mocapid[root])
            if mocap >= 0:
                data.mocap_pos[mocap] += delta_world
            elif parent == 0:
                model.body_pos[root] += delta_world
            else:
                p_mat = np.asarray(data.xmat[parent], dtype=float).reshape(3, 3)
                model.body_pos[root] += p_mat.T @ delta_world
            data.qpos[qidx.ravel()] -= np.tile(delta_local, len(bodies))
            moved += 1
        return moved

    def get_body_position(self, body_id):
        if self.data is None:
            return None
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.xpos[body_id].copy()

    def get_body_quaternion(self, body_id):
        if self.data is None:
            return None
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.xquat[body_id].copy()

    @staticmethod
    def _quat_to_matrix(quat):
        """MuJoCo wxyz quaternion -> rotation matrix, memoized on its bytes; always a fresh copy."""
        arr = np.asarray(quat, dtype=float)
        cacheable = arr.shape == (4,)
        if cacheable:
            key = arr.tobytes()
            hit = _QUAT_MATRIX_CACHE.get(key)
            if hit is not None:
                return hit.copy()
        w, x, y, z = arr
        norm = np.linalg.norm([w, x, y, z])
        if norm <= 1e-12:
            out = np.eye(3)
        else:
            w, x, y, z = np.array([w, x, y, z]) / norm
            out = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ])
        if cacheable:
            if len(_QUAT_MATRIX_CACHE) >= _QUAT_MATRIX_CAP:
                _QUAT_MATRIX_CACHE.clear()
            _QUAT_MATRIX_CACHE[key] = out
            return out.copy()
        return out

    @staticmethod
    def _box_corners(center, rotation, half_size):
        return (np.asarray(center)
                + (_BOX_CORNER_SIGNS * np.asarray(half_size)) @ np.asarray(rotation).T)

    @staticmethod
    def matrix_to_quaternion(rotation):
        """Convert a 3x3 rotation matrix to a normalized MuJoCo wxyz quaternion."""
        matrix = np.asarray(rotation, dtype=float).reshape(3, 3)
        quat = np.empty(4, dtype=float)
        mujoco.mju_mat2Quat(quat, matrix.ravel())
        return quat

    def _body_ids_for_subtree(self, body_id):
        body_id = int(body_id)
        cached = self._subtree_bodies.get(body_id)
        if cached is not None:
            return cached

        descendants = []
        for candidate in range(self.model.nbody):
            current = candidate
            while True:
                if current == body_id:
                    descendants.append(candidate)
                    break
                if current == 0:
                    break
                current = int(self.model.body_parentid[current])

        body_ids = np.asarray(descendants, dtype=int)
        self._subtree_bodies[body_id] = body_ids
        return body_ids

    def _geom_ids_for_subtree(self, body_id):
        body_id = int(body_id)
        cached = self._subtree_geoms.get(body_id)
        if cached is not None:
            return cached

        geom_ids = np.flatnonzero(
            np.isin(
                np.asarray(self.model.geom_bodyid),
                self._body_ids_for_subtree(body_id),
            )
        )
        self._subtree_geoms[body_id] = geom_ids
        return geom_ids

    def articulated_inside_box(self, body_id, site_id):
        """Test the current part centres of mass in a box site's own frame.

        A folding object's root can stay on a hinge far from its panels.
        mj_kinematics refreshes xipos, but not subtree_com.
        """
        model, data = self.model, self.data
        if site_id < 0 or model.site_type[site_id] != mujoco.mjtGeom.mjGEOM_BOX:
            return False
        parts = self._body_ids_for_subtree(body_id)
        masses = model.body_mass[parts]
        total = masses.sum()
        if total <= 0:
            return False
        local = ((data.xipos[parts] - data.site_xpos[site_id])
                 @ data.site_xmat[site_id].reshape(3, 3))
        half = model.site_size[site_id]
        if not np.all(np.abs(masses @ local / total) <= half):
            return False
        # Exclude an object straddling the rim with only a few flaps inside.
        inside = (np.abs(local) <= half).all(axis=1)
        return bool(masses[inside].sum() >= 0.5 * total)

    def fingertip_within(self, body_id, distance):
        """Whether a fingertip and the object's subtree have collision surfaces this close."""
        model, data = self.model, self.data
        if self._fingertip_geoms is None:
            self._fingertip_geoms = tuple(
                int(g) for finger in self._backend.finger_body_ids
                for g in self._geom_ids_for_subtree(finger)
            )
        # Read the live masks: parked objects can have collisions disabled.
        types, affinities = model.geom_contype, model.geom_conaffinity
        for obj in self._geom_ids_for_subtree(body_id):
            if not (types[obj] or affinities[obj]):
                continue
            for tip in self._fingertip_geoms:
                if not ((types[tip] & affinities[obj]) or (types[obj] & affinities[tip])):
                    continue
                # Use the threshold as the query cutoff. MuJoCo returns the
                # cutoff for out-of-range pairs, so the comparison is strict.
                if mujoco.mj_geomDistance(model, data, tip, obj, distance, None) < distance:
                    return True
        return False

    def geom_ids_with_suffixes(self, body_id, suffixes):
        """Subtree geoms whose names end with one of ``suffixes`` (body 0 is the world: every geom)."""
        suffixes = tuple(str(suffix) for suffix in suffixes)
        if not suffixes:
            return ()
        out = []
        for geom_id in self._geom_ids_for_subtree(int(body_id)):
            name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, int(geom_id)
            ) or ""
            if any(name.endswith(suffix) for suffix in suffixes):
                out.append(int(geom_id))
        return tuple(out)

    def get_geom_world_box(self, geom_id):
        """Return the live oriented local-AABB of one MuJoCo geom."""
        if self.model is None or self.data is None or int(geom_id) < 0:
            return None
        geom_id = int(geom_id)
        local_center = np.asarray(self.model.geom_aabb[geom_id, :3], dtype=float)
        local_half = np.asarray(self.model.geom_aabb[geom_id, 3:], dtype=float)
        rotation = np.asarray(
            self.data.geom_xmat[geom_id], dtype=float
        ).reshape(3, 3)
        center = (
            np.asarray(self.data.geom_xpos[geom_id], dtype=float)
            + rotation @ local_center
        )
        corners = self._box_corners(center, rotation, local_half)
        return WorldBox(
            center=center,
            dimensions=2.0 * local_half,
            rotation=rotation,
            corners=corners,
            lower=np.min(corners, axis=0),
            upper=np.max(corners, axis=0),
        )

    @staticmethod
    def _top_surface_from_box(box):
        """Return the box face whose normal points most toward world +Z."""
        world_z = np.array([0.0, 0.0, 1.0])
        alignment = np.asarray(box.rotation).T @ world_z
        normal_axis = int(np.argmax(np.abs(alignment)))
        sign = 1.0 if alignment[normal_axis] >= 0.0 else -1.0
        normal = sign * box.rotation[:, normal_axis]
        tangent_axes = [axis for axis in range(3) if axis != normal_axis]
        tangent_u = box.rotation[:, tangent_axes[0]].copy()
        tangent_v = np.cross(normal, tangent_u)
        tangent_v /= np.linalg.norm(tangent_v)
        half = 0.5 * np.asarray(box.dimensions, dtype=float)
        center = box.center + normal * half[normal_axis]
        return SurfaceFrame(
            center=center,
            tangent_u=tangent_u,
            tangent_v=tangent_v,
            normal=normal,
            half_extents=np.asarray([
                half[tangent_axes[0]], half[tangent_axes[1]]
            ]),
        )

    def get_site_top_surface_frame(self, body_id, body_name, site_name):
        """Return a site's upper box face, honoring body and site quaternions."""
        site = self._backend.region_manager.get_site_info(body_name, site_name)
        if site is None or site.get("type", "box") not in ("box", "plane"):
            return None
        body_rotation = np.asarray(
            self.data.xmat[int(body_id)], dtype=float
        ).reshape(3, 3)
        site_rotation = self._quat_to_matrix(site["quat"])
        rotation = body_rotation @ site_rotation
        center = (
            np.asarray(self.data.xpos[int(body_id)], dtype=float)
            + body_rotation @ np.asarray(site["pos"], dtype=float)
        )
        half = np.asarray(site["size"], dtype=float)
        if site.get("type") == "plane":
            half = half.copy()
            half[2] = max(half[2], 1e-6)
        corners = self._box_corners(center, rotation, half)
        box = WorldBox(
            center=center,
            dimensions=2.0 * half,
            rotation=rotation,
            corners=corners,
            lower=np.min(corners, axis=0),
            upper=np.max(corners, axis=0),
        )
        return self._top_surface_from_box(box)

    def get_limited_hinges(self, root_body_id, joint_suffixes=None, two_sided=False):
        """The limited hinge and slide joints in a body subtree, optionally filtered by name suffix.
        qpos 0 is the closed end, always; a range straddling zero is an error unless `two_sided`, in
        which case both ends are open. Raises ValueError for a suffix that matches nothing."""
        if self.model is None or int(root_body_id) < 0:
            return ()

        suffixes = None
        if joint_suffixes is not None:
            suffixes = tuple(str(suffix) for suffix in joint_suffixes)
            if not suffixes or any(not suffix for suffix in suffixes):
                raise ValueError("joint_suffixes must contain non-empty strings")

        body_ids = self._body_ids_for_subtree(root_body_id)
        joint_ids = np.flatnonzero(
            np.isin(np.asarray(self.model.jnt_bodyid), body_ids)
        )
        hinges = []
        matched_suffixes = set()
        endpoint_epsilon = 1e-8

        for joint_id_value in joint_ids:
            joint_id = int(joint_id_value)
            if self.model.jnt_type[joint_id] not in (mujoco.mjtJoint.mjJNT_HINGE,
                                                     mujoco.mjtJoint.mjJNT_SLIDE):
                continue
            if not bool(self.model.jnt_limited[joint_id]):
                continue

            name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id
            ) or f"joint_{joint_id}"
            if suffixes is not None:
                matches = [suffix for suffix in suffixes if name.endswith(suffix)]
                if not matches:
                    continue
                matched_suffixes.update(matches)

            lower, upper = np.asarray(self.model.jnt_range[joint_id], dtype=float)
            lower_is_closed = abs(lower) <= endpoint_epsilon
            upper_is_closed = abs(upper) <= endpoint_epsilon
            straddles = lower < -endpoint_epsilon and upper > endpoint_epsilon
            if lower_is_closed == upper_is_closed:
                if not (two_sided and straddles):
                    raise ValueError(
                        f"joint '{name}' must have zero at exactly one range endpoint; "
                        f"got [{lower}, {upper}]"
                    )
                # Both ends open: the travel is the longer arm.
                open_position = float(upper if abs(upper) >= abs(lower) else lower)
            else:
                straddles = False
                open_position = float(upper if lower_is_closed else lower)

            hinges.append(LimitedHinge(
                joint_id=joint_id,
                name=name,
                qpos_address=int(self.model.jnt_qposadr[joint_id]),
                dof_address=int(self.model.jnt_dofadr[joint_id]),
                closed_position=0.0,
                open_position=open_position,
                two_sided=straddles,
            ))

        if suffixes is not None:
            missing = sorted(set(suffixes) - matched_suffixes)
            if missing:
                raise ValueError(
                    f"limited joint suffixes not found under body {int(root_body_id)}: "
                    f"{missing}"
                )
        return tuple(hinges)

    def hinge_open_fraction(self, hinge):
        """Return normalized hinge travel where zero is closed and one is open."""
        position = float(self.data.qpos[hinge.qpos_address])
        span = hinge.open_position - hinge.closed_position
        # `clip_float`, not `np.clip`: same bits, no ufunc dispatch on this per-substep path.
        if hinge.two_sided:
            # Magnitude, because both ends are open.
            return float(clip_float(
                abs(position - hinge.closed_position) / abs(span), 0.0, 1.0
            ))
        return float(clip_float(
            (position - hinge.closed_position) / span, 0.0, 1.0
        ))

    def set_hinge_open_fraction(self, hinge, fraction):
        """Set normalized hinge travel and clear its scalar velocity."""
        fraction = float(fraction)
        if not 0.0 <= fraction <= 1.0:
            raise ValueError(f"hinge fraction must be in [0, 1], got {fraction}")
        if hinge.two_sided and fraction != 0.0:
            raise ValueError(
                f"hinge '{hinge.name}' has a two-sided range, so only fraction 0 -- the "
                f"rest pose -- can be written. Which way such a crease folds belongs to "
                f"the whole linkage. Setting individual joints can break loop closure."
            )
        self.data.qpos[hinge.qpos_address] = (
            hinge.closed_position
            + fraction * (hinge.open_position - hinge.closed_position)
        )
        self.data.qvel[hinge.dof_address] = 0.0

    def _placement_geoms(self, body_id):
        """Active colliders defining the object's outline for placement predicates."""
        geom_ids = self._geom_ids_for_subtree(body_id)
        model = self.model
        active = (model.geom_contype[geom_ids] != 0) | (model.geom_conaffinity[geom_ids] != 0)
        return geom_ids[active & (model.geom_group[geom_ids] != _AUXILIARY_GEOM_GROUP)]

    def _collision_subtree_box(self, body_id):
        geom_ids = self._placement_geoms(body_id)
        if len(geom_ids) == 0:
            geom_ids = self._geom_ids_for_subtree(body_id)
            geom_ids = geom_ids[self.model.geom_group[geom_ids] != _AUXILIARY_GEOM_GROUP]
        if len(geom_ids) == 0:
            return None

        lower = np.full(3, np.inf)
        upper = np.full(3, -np.inf)
        for geom_id in geom_ids:
            local_center = np.asarray(self.model.geom_aabb[geom_id, :3], dtype=float)
            local_half = np.asarray(self.model.geom_aabb[geom_id, 3:], dtype=float)
            rotation = np.asarray(self.data.geom_xmat[geom_id], dtype=float).reshape(3, 3)
            center = np.asarray(self.data.geom_xpos[geom_id], dtype=float) + rotation @ local_center
            half = np.abs(rotation) @ local_half
            lower = np.minimum(lower, center - half)
            upper = np.maximum(upper, center + half)

        center = 0.5 * (lower + upper)
        half_size = 0.5 * (upper - lower)
        return WorldBox(
            center=center,
            dimensions=upper - lower,
            rotation=np.eye(3),
            corners=self._box_corners(center, np.eye(3), half_size),
            lower=lower,
            upper=upper,
        )

    #: Geom types `lowest_collision_point` has a support function for (no plane, hfield or SDF).
    _SUPPORT_GEOM_TYPES = (
        mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE,
        mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_CYLINDER,
        mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_MESH,
    )

    def _subtree_mesh_index(self, body_id, mesh_ids):
        """(vertex rows into `mesh_vert`, index into `mesh_ids`) for a subtree's mesh geoms; static,
        keyed on the geom set as well as the body."""
        key = (int(body_id), mesh_ids.tobytes())
        hit = self._subtree_mesh.get(key)
        if hit is not None:
            return hit
        model = self.model
        vidx, owner = [], []
        for k, g in enumerate(mesh_ids):
            mesh = model.geom_dataid[g]
            adr, num = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            vidx.append(np.arange(adr, adr + num))
            owner.append(np.full(num, k, dtype=int))
        hit = (np.concatenate(vidx), np.concatenate(owner))
        self._subtree_mesh[key] = hit
        return hit

    def lowest_collision_point(self, body_id, normal_world):
        """The world point of a body's placement geometry furthest down `normal_world`: the
        point that touches first when the body is lowered onto a plane with that normal. Exact for
        every supported geom type (mesh: all vertices). None if the subtree has no such geom."""
        geom_ids = self._placement_geoms(body_id)
        if len(geom_ids) == 0:
            return None
        model, data = self.model, self.data
        n = np.asarray(normal_world, dtype=float)
        norm = float(np.linalg.norm(n))
        if norm < 1e-12:
            return None
        n = n / norm
        # Memoized for one evaluation pass: keyed on the backend's evaluation tick AND data.time, so
        # the cache cannot outlive the frames it was computed from.
        key = (int(body_id), n[0], n[1], n[2])
        stamp = (getattr(self._backend, "current_tick", None), float(data.time))
        if self._lcp_stamp != stamp:
            self._lcp_cache.clear()
            self._lcp_stamp = stamp
        elif key in self._lcp_cache:
            hit = self._lcp_cache[key]
            # A copy: the uncached path hands back a fresh array and a caller may write to it.
            return None if hit is None else hit.copy()
        best, best_h = None, np.inf
        # Every mesh vertex of the subtree in one pass: height = v . (R^T n) + c . n per geom, and only
        # the winner is transformed to world. `mesh_vert` is read live (a liquid's mesh can change).
        is_mesh = model.geom_type[geom_ids] == mujoco.mjtGeom.mjGEOM_MESH
        mesh_ids = geom_ids[is_mesh]
        if len(mesh_ids):
            vidx, owner = self._subtree_mesh_index(body_id, mesh_ids)
            rots = np.asarray(data.geom_xmat)[mesh_ids].reshape(-1, 3, 3)
            centres = np.asarray(data.geom_xpos)[mesh_ids]
            n_local = rots.transpose(0, 2, 1) @ n                  # (G, 3)
            verts = np.asarray(model.mesh_vert)[vidx]              # (N, 3), live
            heights = np.einsum("nj,nj->n", verts, n_local[owner]) + (centres @ n)[owner]
            i = int(np.argmin(heights))
            g = owner[i]
            best_h = float(heights[i])
            best = rots[g] @ verts[i] + centres[g]
        for g in geom_ids[~is_mesh]:
            gtype = model.geom_type[g]
            if gtype not in self._SUPPORT_GEOM_TYPES:
                continue
            centre = np.asarray(data.geom_xpos[g], dtype=float)
            rot = np.asarray(data.geom_xmat[g], dtype=float).reshape(3, 3)
            size = np.asarray(model.geom_size[g], dtype=float)
            if gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
                point = centre - size[0] * n
            elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
                point = centre + rot @ (-np.sign(rot.T @ n) * size)
            elif gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
                axis = rot[:, 2]
                end = centre - np.sign(float(axis @ n)) * size[1] * axis
                point = end - size[0] * n
            elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
                axis = rot[:, 2]
                end = centre - np.sign(float(axis @ n)) * size[1] * axis
                radial = n - float(n @ axis) * axis
                radial_norm = float(np.linalg.norm(radial))
                point = end - size[0] * radial / radial_norm if radial_norm > 1e-9 else end
            else:                                         # ellipsoid
                n_g = rot.T @ n
                point = centre + rot @ (-(size * size * n_g) / np.linalg.norm(size * n_g))
            height = float(point @ n)
            if height < best_h:
                best_h, best = height, point
        self._lcp_cache[key] = best
        return best

    def get_body_world_box(self, body_id, body_name=None):
        """Build a live world box from ``bounding_box`` or collision geometry."""
        if self.model is None or self.data is None or int(body_id) < 0:
            return None

        body_id = int(body_id)
        if body_name is None:
            body_name = self._backend.id_to_object.get(body_id)
        if body_name is None:
            body_name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_BODY, body_id
            )

        site = (
            self._backend.region_manager.get_site_info(body_name, "bounding_box")
            if body_name else None
        )
        if site is None or site.get("type", "box") != "box":
            return self._collision_subtree_box(body_id)

        body_rotation = np.asarray(self.data.xmat[body_id], dtype=float).reshape(3, 3)
        site_rotation = self._quat_to_matrix(site["quat"])
        rotation = body_rotation @ site_rotation
        center = (
            np.asarray(self.data.xpos[body_id], dtype=float)
            + body_rotation @ np.asarray(site["pos"], dtype=float)
        )
        half_size = np.asarray(site["size"], dtype=float)
        corners = self._box_corners(center, rotation, half_size)
        return WorldBox(
            center=center,
            dimensions=2.0 * half_size,
            rotation=rotation,
            corners=corners,
            lower=np.min(corners, axis=0),
            upper=np.max(corners, axis=0),
        )

    @staticmethod
    def aabb_distance(box1, box2, axes=(0, 1)):
        """Closest AABB surface distance over selected world axes."""
        axes = np.asarray(axes, dtype=int)
        later_start = np.maximum(box1.lower[axes], box2.lower[axes])
        earlier_end = np.minimum(box1.upper[axes], box2.upper[axes])
        gaps = np.maximum(0.0, later_start - earlier_end)
        return float(np.linalg.norm(gaps))

    @staticmethod
    def vertical_overlap(box1, box2, minimum=1e-6):
        """Return whether the boxes overlap positively along world Z."""
        overlap = min(box1.upper[2], box2.upper[2]) - max(box1.lower[2], box2.lower[2])
        return bool(overlap >= minimum)

    @staticmethod
    def box_base_corners(box):
        """Return the four corners of the box face nearest world -Z."""
        rotation = np.asarray(box.rotation, dtype=float).reshape(3, 3)
        half = 0.5 * np.asarray(box.dimensions, dtype=float)
        vertical_alignment = rotation.T @ np.array([0.0, 0.0, 1.0])
        vertical_axis = int(np.argmax(np.abs(vertical_alignment)))
        base_sign = -1.0 if vertical_alignment[vertical_axis] >= 0.0 else 1.0
        horizontal_axes = [axis for axis in range(3) if axis != vertical_axis]

        local_offsets = []
        for first_sign in (-1.0, 1.0):
            for second_sign in (-1.0, 1.0):
                offset = np.zeros(3, dtype=float)
                offset[vertical_axis] = base_sign * half[vertical_axis]
                offset[horizontal_axes[0]] = first_sign * half[horizontal_axes[0]]
                offset[horizontal_axes[1]] = second_sign * half[horizontal_axes[1]]
                local_offsets.append(offset)
        return np.asarray(box.center, dtype=float) + np.asarray(local_offsets) @ rotation.T

    def semantic_footprint_half_extents(
        self, box, reference_body_id, reference_body_name=None
    ):
        """Return physical footprint half-extents along semantic right and front."""
        corners = self.box_base_corners(box)
        corner_rays_xy = corners[:, :2] - np.asarray(box.center, dtype=float)[:2]
        semantic_axes = self.semantic_heading_xy(
            reference_body_id, reference_body_name
        )
        half_extents = np.max(np.abs(corner_rays_xy @ semantic_axes), axis=0)
        return np.maximum(half_extents, 1e-12)

    def relative_xy_in_body_frame(
        self, point, reference_point, reference_body_id, reference_body_name=None
    ):
        """Express a world XY displacement in a body's semantic heading frame."""
        displacement = np.asarray(point, dtype=float)[:2] - np.asarray(
            reference_point, dtype=float
        )[:2]
        return self.semantic_heading_xy(
            reference_body_id, reference_body_name
        ).T @ displacement

    def body_heading_xy(self, body_id):
        """Return horizontal local X/Y axes with world Z fixed as up."""
        rotation = np.asarray(
            self.data.xmat[int(body_id)], dtype=float
        ).reshape(3, 3)
        x_axis = rotation[:2, 0]
        norm = np.linalg.norm(x_axis)
        if norm > 1e-12:
            x_axis = x_axis / norm
            y_axis = np.array([-x_axis[1], x_axis[0]])
        else:
            y_axis = rotation[:2, 1]
            norm = np.linalg.norm(y_axis)
            if norm <= 1e-12:
                raise ValueError("body has no horizontal heading axis")
            y_axis = y_axis / norm
            x_axis = np.array([y_axis[1], -y_axis[0]])
        return np.column_stack((x_axis, y_axis))

    def semantic_heading_xy(self, body_id, body_name=None):
        """Return world XY axes for semantic +X right and +Y forward."""
        if body_name is None:
            body_name = self._backend.id_to_object.get(int(body_id))
        if body_name is None:
            body_name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_BODY, int(body_id)
            )
        physical_axes = self.body_heading_xy(body_id)
        transform = self.SEMANTIC_FRAME_OVERRIDES.get(body_name)
        return physical_axes if transform is None else physical_axes @ transform

    def semantic_forward_xy(self, body_id, body_name=None):
        """The direction a body faces, in world XY: its semantic -Y. Assets author the front at local
        -y, so `toward` and the `front` sub-predicate name the same side."""
        return -self.semantic_heading_xy(body_id, body_name)[:, 1]

    def scene_cardinal_direction_xy(self, name):
        """Return a scene cardinal direction in world XY, or None."""
        local_direction = CARDINAL_LOCAL_XY.get(name)
        if local_direction is None:
            return None
        frame_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, SCENE_CARDINAL_FRAME_BODY
        )
        frame_axes = (
            self.body_heading_xy(frame_id) if frame_id >= 0 else np.eye(2)
        )
        direction = frame_axes @ local_direction
        return direction / np.linalg.norm(direction)

    def cardinal_sector_half_angle(
        self, box, reference_body_id, direction, reference_body_name=None
    ):
        """Return the center-to-corner half-angle for a cardinal footprint sector."""
        half_x, half_y = self.semantic_footprint_half_extents(
            box, reference_body_id, reference_body_name
        )
        if direction in ("front", "rear"):
            return float(np.arctan2(half_x, half_y))
        if direction in ("left", "right"):
            return float(np.arctan2(half_y, half_x))
        raise ValueError(f"unsupported cardinal direction: {direction!r}")

    def sample_direction_in_sector(
        self, reference_body_id, local_direction, rng, half_angle,
        reference_body_name=None,
    ):
        """Sample a world XY unit vector inside a local angular sector."""
        local_direction = np.asarray(local_direction, dtype=float)
        norm = np.linalg.norm(local_direction)
        if norm <= 1e-12:
            raise ValueError("local_direction must be non-zero")
        local_direction /= norm
        base_angle = np.arctan2(local_direction[1], local_direction[0])
        angle = base_angle + rng.uniform(-half_angle, half_angle)
        local_vector = np.array([np.cos(angle), np.sin(angle)])
        world_xy = self.semantic_heading_xy(
            reference_body_id, reference_body_name
        ) @ local_vector
        world_norm = np.linalg.norm(world_xy)
        if world_norm <= 1e-12:
            raise ValueError("reference body has no horizontal local direction")
        return world_xy / world_norm

    @staticmethod
    def separation_for_aabb_gap(direction, half_extent_sum, desired_gap):
        """Return center separation for a requested AABB surface gap."""
        direction = np.abs(np.asarray(direction, dtype=float))
        direction /= np.linalg.norm(direction)
        half_extent_sum = np.asarray(half_extent_sum, dtype=float)
        desired_gap = max(float(desired_gap), 0.0)

        def gap_at(distance):
            gaps = np.maximum(distance * direction - half_extent_sum, 0.0)
            return float(np.linalg.norm(gaps))

        nonzero = direction > 1e-12
        lower = float(np.min(half_extent_sum[nonzero] / direction[nonzero]))
        upper = max(lower + desired_gap, 1e-6)
        while gap_at(upper) < desired_gap:
            upper *= 2.0
        for _ in range(40):
            middle = 0.5 * (lower + upper)
            if gap_at(middle) < desired_gap:
                lower = middle
            else:
                upper = middle
        return upper

    def set_body_position(self, body_id, position):
        """Set body position via qpos (skips fixed bodies; a cloth root goes through
        `model.body_pos`, see flex_of_body)."""
        if self.model is None or self.data is None:
            return
        try:
            body = self.model.body(body_id)
            if body.jntadr[0] < 0:
                if self.flex_of_body(body_id) >= 0:
                    self._set_flex_root_pose(body_id, position=position)
                return  # Fixed body

            joint_id = body.jntadr[0]
            joint = self.model.joint(joint_id)

            if joint.type == mujoco.mjtJoint.mjJNT_FREE:
                qpos_idx = joint.qposadr[0]
                self.data.qpos[qpos_idx:qpos_idx+3] = [float(position[0]), float(position[1]), float(position[2])]
                qvel_idx = self.model.jnt_dofadr[joint_id]
                if qvel_idx >= 0:
                    self.data.qvel[qvel_idx:qvel_idx+6] = 0.0
            elif joint.type == mujoco.mjtJoint.mjJNT_BALL:
                qpos_idx = joint.qposadr[0]
                self.data.qpos[qpos_idx:qpos_idx+3] = [float(position[0]), float(position[1]), float(position[2])]
        except (AttributeError, IndexError, TypeError):
            pass

    def set_body_quaternion(self, body_id, quaternion):
        """Set body quaternion [w,x,y,z] via qpos (skips fixed bodies; a cloth root goes
        through `model.body_quat`, see flex_of_body)."""
        if self.model is None or self.data is None:
            return
        try:
            body = self.model.body(body_id)
            if body.jntadr[0] < 0:
                if self.flex_of_body(body_id) >= 0:
                    self._set_flex_root_pose(body_id, quaternion=quaternion)
                return  # Fixed body

            joint_id = body.jntadr[0]
            joint = self.model.joint(joint_id)

            if joint.type == mujoco.mjtJoint.mjJNT_FREE:
                qpos_idx = joint.qposadr[0]
                self.data.qpos[qpos_idx+3:qpos_idx+7] = [float(quaternion[0]), float(quaternion[1]),
                                                          float(quaternion[2]), float(quaternion[3])]
                qvel_idx = self.model.jnt_dofadr[joint_id]
                if qvel_idx >= 0:
                    self.data.qvel[qvel_idx+3:qvel_idx+6] = 0.0
            elif joint.type == mujoco.mjtJoint.mjJNT_BALL:
                qpos_idx = joint.qposadr[0]
                self.data.qpos[qpos_idx:qpos_idx+4] = [float(quaternion[0]), float(quaternion[1]),
                                                        float(quaternion[2]), float(quaternion[3])]
        except (AttributeError, IndexError, TypeError):
            pass

    @staticmethod
    def _multiply_quaternions(quat1, quat2):
        """Multiply MuJoCo wxyz quaternions."""
        w1, x1, y1, z1 = np.asarray(quat1, dtype=float)
        w2, x2, y2, z2 = np.asarray(quat2, dtype=float)
        return np.array([
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ])

    def rotate_body_about_world_z(self, body_id, delta_yaw):
        """Apply a world-Z yaw delta while preserving position and tilt."""
        half = 0.5 * float(delta_yaw)
        yaw_quat = np.array([np.cos(half), 0.0, 0.0, np.sin(half)])
        current = np.asarray(self.data.xquat[int(body_id)], dtype=float)
        quaternion = self._multiply_quaternions(yaw_quat, current)
        norm = np.linalg.norm(quaternion)
        if norm <= 1e-12:
            raise ValueError("cannot apply yaw to a zero quaternion")
        self.set_body_quaternion(body_id, quaternion / norm)
        mujoco.mj_kinematics(self.model, self.data)

    def place_body_at_position(self, body_name, body_id, final_pos):
        """Write a body's position, re-resolving the body by name. Does not refresh the frames; the
        caller does that once after all its placements."""
        obj_id_new = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name) if body_name else -1
        if obj_id_new < 0:
            obj_id_new = body_id

        self.set_body_position(obj_id_new, final_pos)
