"""Region manager — reads site info from object XMLs and transforms to world coordinates."""

import xml.etree.ElementTree as ET
from pathlib import Path

import re

import numpy as np
from bhddl.naming import asset_stem, site_stem
from bhddl.utils import find_object_xml_path
from bhddl.config import ASSET_ROOT
from scipy.spatial.transform import Rotation


#: Sign triples of a box's eight corners, in resting_face_on_plane's order (x outer, z inner).
_BBOX_CORNER_SIGNS = np.array([[sx, sy, sz] for sx in (-1.0, 1.0)
                               for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)])
#: Distinguishes "cached a None" from "not cached" in the resting_face_on_plane memo.
_MISS = object()


class RegionManager:
    """Manages reading and transforming site regions from object XML files."""

    def __init__(self, assets_dir=None, xml_string=None):
        if assets_dir is None:
            self.assets_dir = Path(ASSET_ROOT) / "objects"
        else:
            self.assets_dir = Path(assets_dir)

        self._xml_cache = {}
        self._site_info_cache = {}   # (body_name, site_name) -> result (incl. None); sites are static
        self._site_names_cache = {}  # body_name -> [site names]; the scene tree is static
        self._ontop_sites_cache = {} # (body_name, tuple(sub_predicates)) -> [site names]
        self._ontop_regions_cache = {}  # same key -> [(member site names), ...]
        #: exact-argument memo for min_distance_to_bbox_surface (see it).
        self._bbox_dist_cache = {}
        #: quaternion bytes -> rotation matrix; see _quat_to_rotmat.
        self._rotmat_cache = {}
        self._inside_sites_cache = {}   # (body_name, tuple(sub_predicates)) -> [site names]
        #: (body_name, site_name) -> ontop_site_rect_local's dict; static, so never invalidated.
        self._ontop_rect_cache = {}
        #: body_name -> the eight bbox corners in the body's frame (static site data).
        self._bbox_corners_local_cache = {}
        #: resting_face_on_plane memo, keyed on every live input; capped, never invalidated.
        self._rfop_cache = {}

        # Parse scene XML once; only keep the ET root (no raw string stored)
        self._loaded_model_root = None
        if xml_string:
            try:
                self._loaded_model_root = ET.fromstring(xml_string)
            except ET.ParseError as e:
                raise ValueError(f"RegionManager: the scene XML does not parse: {e}") from e

    def _parse_xml(self, xml_path):
        """Parse and cache an object XML file."""
        xml_path_str = str(xml_path)
        if xml_path_str in self._xml_cache:
            return self._xml_cache[xml_path_str]
        try:
            root = ET.parse(xml_path).getroot()
        except ET.ParseError as e:
            raise ValueError(f"RegionManager: object XML {xml_path} does not parse: {e}") from e
        self._xml_cache[xml_path_str] = root
        return root

    def _extract_site_attrs(self, site_elem):
        """Parse pos/size/type (and optional quat for plane) from an XML site element."""
        try:
            pos = np.array([float(x) for x in site_elem.get('pos', '0 0 0').split()])
            stype = site_elem.get('type', 'box')
            parts = site_elem.get('size', '0.1 0.1 0.1').split()
            vals = [float(x) for x in parts]
            if stype == 'plane':
                if len(vals) == 2:
                    vals.append(0.0)
                elif len(vals) != 3:
                    return None
            elif stype in ('cylinder', 'capsule'):
                # MJCF spells these (radius, half-length); every consumer indexes size[0..2].
                if len(vals) == 2:
                    vals = [vals[0], vals[0], vals[1]]
                elif len(vals) == 1:
                    vals = [vals[0], vals[0], vals[0]]
                elif len(vals) != 3:
                    return None
            else:
                if len(vals) == 1:
                    vals = [vals[0], vals[0], vals[0]]
                elif len(vals) != 3:
                    return None
            size = np.array(vals)
            quat_str = site_elem.get('quat')
            if quat_str:
                quat = np.array([float(x) for x in quat_str.split()])
            else:
                quat = np.array([1.0, 0.0, 0.0, 0.0])
            raw = {'size': np.array(size, dtype=float),
                   'quat': np.array(quat, dtype=float)}
            if stype == 'box':
                size, quat = self._axis_align_box(size, quat)
            return {'pos': pos, 'size': size, 'type': stype, 'quat': quat, 'raw': raw}

        except ValueError:
            return None

    @staticmethod
    def _axis_align_box(size, quat):
        """Re-express a rotated box site as an axis-aligned one in the body frame.
        ``abs(R) @ size`` is the enclosing box: exact for 90/180-degree turns, wider otherwise;
        non-box sites pass through untouched."""
        w, x, y, z = quat
        if abs(abs(w) - 1.0) < 1e-9 and max(abs(x), abs(y), abs(z)) < 1e-9:
            return size, quat
        rot = Rotation.from_quat([x, y, z, w]).as_matrix()
        return np.abs(rot) @ np.asarray(size, dtype=float), np.array([1.0, 0.0, 0.0, 0.0])
    @staticmethod
    def _find_body_by_name(worldbody, body_name):
        for b in worldbody.iter('body'):
            if b.get('name') == body_name:
                return b
        return None

    def get_site_info(self, body_name, site_name):
        """Site pos/size/type/quat for (body, site), memoized; sites are static XML data."""
        key = (body_name, site_name)
        if key not in self._site_info_cache:
            info = self._compute_site_info(body_name, site_name)
            if info is not None and str(site_name).endswith(self.ORIENTED_TAG):
                info = dict(info, yaw_frame=self._yaw_frame(info, site_name))
            self._site_info_cache[key] = info
        return self._site_info_cache[key]

    #: Suffix for an ontop box site turned about z: sampled and tested in its own XY, never merged.
    ORIENTED_TAG = "__oriented"

    @staticmethod
    def _yaw_frame(info, site_name):
        """{'centre', 'R', 'half'} of a tagged site in its body's XY: p_body = centre + R @ p_site."""
        if info.get('type', 'box') != 'box':
            raise ValueError(f"{site_name}: only box sites can be {RegionManager.ORIENTED_TAG}")
        w, x, y, z = np.asarray(info['raw']['quat'], dtype=float)
        rot = Rotation.from_quat([x, y, z, w]).as_matrix()
        if abs(rot[2, 2] - 1.0) > 1e-6:
            raise ValueError(f"{site_name}: an {RegionManager.ORIENTED_TAG} site may only be "
                             f"turned about z (yaw); this one is tilted")
        return {'centre': np.asarray(info['pos'], dtype=float)[:2].copy(),
                'R': rot[:2, :2].copy(),
                'half': np.asarray(info['raw']['size'], dtype=float)[:2].copy()}

    def site_frame2d(self, body_name, site_name):
        """The yaw frame of an `ORIENTED_TAG` site, or None for every other site."""
        info = self.get_site_info(body_name, site_name)
        return None if info is None else info.get('yaw_frame')

    @staticmethod
    def to_site_xy(frame, pts_xy):
        """Body-frame XY point(s) -> the site's own XY."""
        return (np.asarray(pts_xy, dtype=float) - frame['centre']) @ frame['R']

    @staticmethod
    def from_site_xy(frame, pts_xy):
        """The site's own XY point(s) -> body-frame XY."""
        return np.asarray(pts_xy, dtype=float) @ frame['R'].T + frame['centre']

    def get_site_frame(self, body_name, site_name):
        """The authored site frame, (pos, unit quat wxyz) in the body's frame, read from
        ``info['raw']`` so a box site's folded quat is not used. None if the site is absent."""
        info = self.get_site_info(body_name, site_name)
        if info is None:
            return None
        quat = np.asarray(info['raw']['quat'], dtype=float)
        norm = float(np.linalg.norm(quat))
        if norm <= 1e-12:
            return None
        return np.asarray(info['pos'], dtype=float), quat / norm

    def _compute_site_info(self, body_name, site_name):
        """Read a site's pos/size/type from the loaded model XML first, then the original
        object XML. Returns a dict with 'pos','size','type','quat' (MuJoCo wxyz), or None."""
        # 1) Try loaded model XML (instance-prefixed name, then plain name)
        if self._loaded_model_root is not None:
            worldbody = self._loaded_model_root.find('worldbody')
            if worldbody is not None:
                body = self._find_body_by_name(worldbody, body_name)
                if body is not None:
                    for candidate in [f"{body_name}_{site_name}", site_name]:
                        site = next(
                            (s for s in body.iter('site') if s.get('name') == candidate),
                            None,
                        )
                        if site is not None:
                            result = self._extract_site_attrs(site)
                            if result is not None:
                                return result
                for candidate in [f"{body_name}_{site_name}", site_name]:
                    site = next(
                        (s for s in worldbody.findall('site') if s.get('name') == candidate),
                        None,
                    )
                    if site is not None:
                        result = self._extract_site_attrs(site)
                        if result is not None:
                            return result

        # 2) Fallback: original object XML file
        base_name = asset_stem(body_name)
        xml_path = find_object_xml_path(base_name)
        if xml_path is None:
            return None

        root = self._parse_xml(xml_path)
        if root is None:
            return None

        worldbody = root.find('worldbody')
        if worldbody is None:
            return None

        site = next(
            (s for s in worldbody.findall('site') if s.get('name') == site_name),
            None,
        )
        if site is not None:
            return self._extract_site_attrs(site)

        base_body_name = base_name
        body = worldbody.find(f'body[@name="{base_body_name}"]')
        if body is None:
            bodies = worldbody.findall('body')
            body = bodies[0] if bodies else None
        if body is None:
            return None

        site = next(
            (s for s in body.iter('site') if s.get('name') == site_name),
            None,
        )
        if site is None:
            return None

        return self._extract_site_attrs(site)

    #: Surfaces whose centres are within this height (m) belong to one shelf level.
    LEVEL_TOL = 0.02

    #: Side word -> (local axis, sign) in the support's frame; `front` is -y, as in NextToPredicate.
    SIDE_AXES = {'front': (1, -1.0), 'rear': (1, 1.0),
                 'left': (0, 1.0), 'right': (0, -1.0)}
    #: Coplanar tiles this close (m) are one surface; also the seam-closing gap of the rect algebra.
    MERGE_GAP = 1e-4
    #: Two surface planes this close are one plane: height (m) and slope (dimensionless).
    PLANE_TOL_Z = 5e-3
    PLANE_TOL_SLOPE = 1e-3

    def resolve_ontop_sites(self, body_name, sub_predicates=None):
        """Memoized `_resolve_ontop_sites`; the answer depends only on the static scene XML."""
        key = (body_name, tuple(sub_predicates) if sub_predicates else None)
        if key not in self._ontop_sites_cache:
            self._ontop_sites_cache[key] = self._resolve_ontop_sites(body_name, sub_predicates)
        return self._ontop_sites_cache[key]

    def _resolve_ontop_sites(self, body_name, sub_predicates=None):
        """The `ontop` sites of this body a sub-predicate names, by geometry: level_N counts up from
        the floor, top/bottom are the extremes, sides (SIDE_AXES) are decided over merged surfaces.
        Sub-predicates intersect. Returns [] when nothing matches: no such surface, not "anywhere"."""
        names = [n for n in self.get_all_site_names(body_name) or []
                 if n and site_stem(n).endswith('ontop')]
        if not names:
            return []
        info = {n: self.get_site_info(body_name, n) for n in names}
        centres = {n: np.asarray(i['pos'], dtype=float)
                   for n, i in info.items() if i is not None}
        if not centres:
            return []
        if not sub_predicates:
            return sorted(centres)

        # Distinct heights, lowest first: index 0 is level_1.
        zs = sorted(c[2] for c in centres.values())
        levels = []
        for z in zs:
            if not levels or abs(levels[-1] - z) > self.LEVEL_TOL:
                levels.append(z)
        level_of = {n: min(range(len(levels)), key=lambda i: abs(levels[i] - c[2])) + 1
                    for n, c in centres.items()}

        sizes = {n: np.asarray(info[n]['size'], dtype=float)
                 for n in centres}

        keep = set(centres)
        side_subs = []
        for sub in sub_predicates:
            # `level3` and `level_3` are the same request.
            sub = re.sub(r'^level_?(\d+)$', r'level_\1', str(sub).strip())
            if sub in self.SIDE_AXES:
                side_subs.append(sub)
            elif sub == 'top':
                keep &= {n for n in keep if level_of[n] == len(levels)}
            elif sub == 'bottom':
                keep &= {n for n in keep if level_of[n] == 1}
            elif sub.startswith('level_'):
                keep &= {n for n in keep if level_of[n] == int(sub[6:])}
            else:
                # An unknown sub-predicate must not silently widen the selection.
                raise ValueError(
                    f"unknown ontop sub-predicate {sub!r}; "
                    f"expected one of level_1..level_{len(levels)}, top, bottom, "
                    f"left, right, front, rear")
        # Sides are decided over merged surfaces, so the answer does not depend on the tiling.
        if side_subs:
            comps = self._merge_coplanar_connected(keep, centres, sizes)
            ids = set(range(len(comps)))
            comp_c, comp_s = {}, {}
            for i, members in enumerate(comps):
                lo = np.min([centres[n] - sizes[n] for n in members], axis=0)
                hi = np.max([centres[n] + sizes[n] for n in members], axis=0)
                comp_c[i], comp_s[i] = (lo + hi) / 2.0, (hi - lo) / 2.0
            for sub in sorted(side_subs):
                ids = self._sites_on_side(ids, comp_c, comp_s, sub)
            keep = {n for i in ids for n in comps[i]}
        return sorted(keep)

    def resolve_inside_sites(self, body_name, sub_predicates=None):
        """Memoized `_resolve_inside_sites`; the answer depends only on the static scene XML."""
        key = (body_name, tuple(sub_predicates) if sub_predicates else None)
        if key not in self._inside_sites_cache:
            self._inside_sites_cache[key] = self._resolve_inside_sites(body_name, sub_predicates)
        return self._inside_sites_cache[key]

    def _resolve_inside_sites(self, body_name, sub_predicates=None):
        """The `inside` cavities of this body a sub-predicate names, by geometry: level_N counts up,
        top/bottom are the extremes, a side selects between sibling cavities disjoint along that axis
        (otherwise it is a band InsidePredicate applies). No sub-predicates: every cavity; [] if none."""
        names = [n for n in self.get_all_site_names(body_name) or []
                 if n and site_stem(n).endswith('inside')]
        if not names:
            return []
        info = {n: self.get_site_info(body_name, n) for n in names}
        centres = {n: np.asarray(i['pos'], dtype=float)
                   for n, i in info.items() if i is not None}
        if not centres:
            return []
        if not sub_predicates:
            return sorted(centres)

        zs = sorted(c[2] for c in centres.values())
        levels = []
        for z in zs:
            if not levels or abs(levels[-1] - z) > self.LEVEL_TOL:
                levels.append(z)
        level_of = {n: min(range(len(levels)), key=lambda i: abs(levels[i] - c[2])) + 1
                    for n, c in centres.items()}

        sizes = {n: np.asarray(i['size'], dtype=float)
                 for n, i in info.items() if i is not None}
        keep = set(centres)
        for sub in sub_predicates:
            sub = re.sub(r'^level_?(\d+)$', r'level_\1', str(sub).strip())
            if sub in self.SIDE_AXES:
                # A side selects between sibling cavities only where their extents are disjoint.
                keep &= set(self._sites_on_side(sorted(keep), centres, sizes, sub))
                continue
            if sub == 'top':
                keep &= {n for n in keep if level_of[n] == len(levels)}
            elif sub == 'bottom':
                keep &= {n for n in keep if level_of[n] == 1}
            elif sub.startswith('level_'):
                keep &= {n for n in keep if level_of[n] == int(sub[6:])}
            else:
                raise ValueError(
                    f"unknown inside sub-predicate {sub!r}; "
                    f"expected one of level_1..level_{len(levels)}, top, bottom, "
                    f"left, right, front, rear")
        return sorted(keep)

    def resolve_ontop_regions(self, body_name, sub_predicates=None):
        """The candidate surfaces, each as the tuple of sites that make it up (the sampler bands a
        merged surface as one tile). Memoized; depends only on static XML."""
        key = (body_name, tuple(sub_predicates) if sub_predicates else None)
        if key not in self._ontop_regions_cache:
            names = self.resolve_ontop_sites(body_name, sub_predicates)
            info = {n: self.get_site_info(body_name, n) for n in names}
            centres = {n: np.asarray(info[n]['pos'], dtype=float)
                       for n in names if info[n] is not None}
            sizes = {n: np.asarray(info[n]['size'], dtype=float)
                     for n in names if info[n] is not None}
            comps = self._merge_coplanar_connected(set(centres), centres, sizes)
            self._ontop_regions_cache[key] = [tuple(c) for c in comps]
        return self._ontop_regions_cache[key]

    def _merge_coplanar_connected(self, names, centres, sizes):
        """Group sites into surfaces: coplanar (one level) and touching in XY. Returns sorted
        member-name lists ordered by first member; deterministic, as the sampler draws from it."""
        ordered = sorted(names)
        parent = {n: n for n in ordered}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for i, a in enumerate(ordered):
            for b in ordered[i + 1:]:
                if str(a).endswith(self.ORIENTED_TAG) or str(b).endswith(self.ORIENTED_TAG):
                    continue        # a turned tile is its own surface (see ORIENTED_TAG)
                if abs(float(centres[a][2] - centres[b][2])) > self.LEVEL_TOL:
                    continue
                if all(min(centres[a][k] + sizes[a][k], centres[b][k] + sizes[b][k])
                       - max(centres[a][k] - sizes[a][k], centres[b][k] - sizes[b][k])
                       >= -self.MERGE_GAP for k in (0, 1)):
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[ra] = rb

        groups = {}
        for n in ordered:
            groups.setdefault(find(n), []).append(n)
        return sorted((sorted(v) for v in groups.values()), key=lambda g: g[0])

    def _sites_on_side(self, names, centres, sizes, side):
        """The subset of `names` that is the requested side, decided by whether candidates' extents
        along that axis are disjoint: where none are, the support does not split and every name is
        kept (the side is then a band); otherwise the comparable sites with none strictly beyond."""
        axis, sign = self.SIDE_AXES[side]
        iv = {n: (float(centres[n][axis] - sizes[n][axis]),
                  float(centres[n][axis] + sizes[n][axis])) for n in names}

        def disjoint(a, b):
            return iv[a][1] < iv[b][0] or iv[b][1] < iv[a][0]

        comparable = {n for n in names
                      if any(disjoint(n, m) for m in names if m != n)}
        if not comparable:
            return set(names)

        def strictly_beyond(a, b):
            """a's whole extent lies on the requested side of b's."""
            return iv[a][1] < iv[b][0] if sign < 0 else iv[a][0] > iv[b][1]

        return {n for n in comparable
                if not any(strictly_beyond(m, n) for m in comparable if m != n)}

    def get_all_site_names(self, body_name):
        """All site names of a body, memoized (static scene XML)."""
        if body_name not in self._site_names_cache:
            names = []
            if self._loaded_model_root is not None:
                worldbody = self._loaded_model_root.find('worldbody')
                if worldbody is not None:
                    body = self._find_body_by_name(worldbody, body_name)
                    if body is not None:
                        names = [s.get('name') for s in body.iter('site') if s.get('name')]
            self._site_names_cache[body_name] = names
        return self._site_names_cache[body_name]

    # ------------------------------------------------------------------
    # Coordinate transforms
    # ------------------------------------------------------------------

    #: Entries kept before `_rotmat_cache` is dropped wholesale.
    _ROTMAT_CAP = 4096

    def _quat_to_rotmat(self, body_quat):
        """MuJoCo [w,x,y,z] quaternion -> 3x3 rotation matrix, memoized on the quaternion's bytes.
        Always hands back a fresh copy."""
        arr = np.asarray(body_quat, dtype=float)
        cacheable = arr.shape == (4,)
        if cacheable:
            key = arr.tobytes()
            hit = self._rotmat_cache.get(key)
            if hit is not None:
                return hit.copy()
        quat_scipy = np.array([body_quat[1], body_quat[2], body_quat[3], body_quat[0]])
        out = Rotation.from_quat(quat_scipy).as_matrix()
        if cacheable:
            if len(self._rotmat_cache) >= self._ROTMAT_CAP:
                self._rotmat_cache.clear()
            self._rotmat_cache[key] = out
            return out.copy()
        return out

    def transform_site_to_world(self, site_pos_local, site_size, body_pos, body_quat):
        """Local site -> world-space AABB: dict with 'center', 'size' (half-extents), 'min', 'max'.
        Site rotation is not composed here: `_axis_align_box` already folded it into `size`."""
        rot_matrix = self._quat_to_rotmat(body_quat)
        center = body_pos + rot_matrix @ site_pos_local
        size_world = np.abs(rot_matrix) @ site_size  # AABB half-extents
        return {
            'center': center,
            'size': size_world,
            'min': center - size_world,
            'max': center + size_world,
        }

    def _top_face_bounds_for_site_box(self, site_pos, site_half_size, body_pos, rot):
        """Thin box ontop site: use upper face (max mean world Z). MuJoCo sites must be box/sphere/cylinder/capsule, not plane."""
        site_pos = np.asarray(site_pos, dtype=float)
        site_half_size = np.asarray(site_half_size, dtype=float)
        thin_ax = int(np.argmin(site_half_size))
        other = [i for i in range(3) if i != thin_ax]
        j, k = other[0], other[1]

        best_mean_z = -np.inf
        best_corners = None

        for sign in (-1.0, 1.0):
            face_center = site_pos.copy()
            face_center[thin_ax] += sign * site_half_size[thin_ax]
            corners_w = []
            for sj in (-1.0, 1.0):
                for sk in (-1.0, 1.0):
                    p = face_center.copy()
                    p[j] += sj * site_half_size[j]
                    p[k] += sk * site_half_size[k]
                    corners_w.append(body_pos + rot @ p)
            corners_w = np.asarray(corners_w)
            mean_z = float(np.mean(corners_w[:, 2]))
            if mean_z > best_mean_z:
                best_mean_z = mean_z
                best_corners = corners_w

        z_min = float(np.min(best_corners[:, 2]))
        z_max = float(np.max(best_corners[:, 2]))
        xy = best_corners[:, :2]
        xy_min = np.min(xy, axis=0)
        xy_max = np.max(xy, axis=0)
        return {
            'min': xy_min.tolist(),
            'max': xy_max.tolist(),
            'height': z_max,
            'z_min': z_min,
            'z_max': z_max,
            'surface_z_ref': float(np.mean(best_corners[:, 2])),
        }

    def _top_face_bounds_for_site_cylinder(self, site_pos, site_size, site_quat,
                                           body_pos, rot):
        """Round ontop site: the upper disc, reduced to its inscribed axis-aligned square (side
        r*sqrt(2)), so nothing is ever placed off the rim. Composes the site quat with the body's;
        None when the cylinder axis is more than ~30 degrees from vertical."""
        site_pos = np.asarray(site_pos, dtype=float)
        radius = float(site_size[0])
        half_height = float(site_size[2])
        axis_local = self._quat_to_rotmat(site_quat) @ np.array([0.0, 0.0, 1.0])
        axis_world = rot @ axis_local
        if abs(float(axis_world[2])) < 0.866:          # cos 30 degrees
            return None

        sign = 1.0 if axis_world[2] > 0.0 else -1.0
        face_center = body_pos + rot @ (site_pos + sign * half_height * axis_local)
        other_center = body_pos + rot @ (site_pos - sign * half_height * axis_local)
        half = radius / np.sqrt(2.0)
        return {
            'min': [float(face_center[0] - half), float(face_center[1] - half)],
            'max': [float(face_center[0] + half), float(face_center[1] + half)],
            'height': float(face_center[2]),
            'z_min': float(min(face_center[2], other_center[2])),
            'z_max': float(max(face_center[2], other_center[2])),
            'surface_z_ref': float(face_center[2]),
        }

    def _world_bounds_ontop_plane(self, site_pos, site_half_size, site_quat, body_pos, rot):
        """Optional: finite patch if type=plane (not valid on MJCF ``<site>`` in many MuJoCo builds)."""
        site_pos = np.asarray(site_pos, dtype=float)
        sx, sy = float(site_half_size[0]), float(site_half_size[1])
        r_site = self._quat_to_rotmat(site_quat)
        corners_w = []
        for sxs in (-1.0, 1.0):
            for sys in (-1.0, 1.0):
                p_site = np.array([sxs * sx, sys * sy, 0.0])
                p_body = site_pos + r_site @ p_site
                corners_w.append(body_pos + rot @ p_body)
        corners_w = np.asarray(corners_w)
        z_min = float(np.min(corners_w[:, 2]))
        z_max = float(np.max(corners_w[:, 2]))
        xy = corners_w[:, :2]
        xy_min = np.min(xy, axis=0)
        xy_max = np.max(xy, axis=0)
        return {
            'min': xy_min.tolist(),
            'max': xy_max.tolist(),
            'height': z_max,
            'z_min': z_min,
            'z_max': z_max,
            'surface_z_ref': float(np.mean(corners_w[:, 2])),
        }

    def get_ontop_site_world_bounds(self, body_name, site_name, body_pos, body_quat):
        """World footprint + Z range for one ontop site (``box`` slab, round ``cylinder``
        top, or legacy ``plane`` attrs). Anything else returns None, and OntopPredicate
        turns that into a SamplingError naming the site rather than placing blind."""
        site_info = self.get_site_info(body_name, site_name)
        if site_info is None:
            return None
        rot = self._quat_to_rotmat(body_quat)
        st = site_info.get('type', 'box')
        if st == 'plane':
            return self._world_bounds_ontop_plane(
                site_info['pos'],
                site_info['size'],
                site_info['quat'],
                body_pos,
                rot,
            )
        if st == 'box':
            return self._top_face_bounds_for_site_box(
                site_info['pos'], site_info['size'], body_pos, rot
            )
        if st == 'cylinder':
            return self._top_face_bounds_for_site_cylinder(
                site_info['pos'], site_info['size'], site_info['quat'], body_pos, rot
            )
        return None

    def _bbox_world(self, obj_body_name, obj_quat, axes='xy'):
        """``(half_extents, center_offset)`` of the object's bbox in world axes; the offset runs from
        the body origin to the bbox centre. None if the bbox site is missing."""
        site_info = self.get_site_info(obj_body_name, "bounding_box")
        if site_info is None:
            return None

        bbox_local_size = np.array(site_info['size'])
        bbox_local_pos = np.array(site_info.get('pos', [0.0, 0.0, 0.0]))

        if obj_quat is not None:
            rot_matrix = self._quat_to_rotmat(obj_quat)
            half = np.abs(rot_matrix) @ bbox_local_size
            offset = rot_matrix @ bbox_local_pos
        else:
            half = bbox_local_size
            offset = bbox_local_pos

        if axes == 'xy':
            return half[:2], offset[:2]
        return half, offset

    def bbox_in_body_frame(self, obj_body_name, obj_quat, frame_quat):
        """The object's bbox in another body's frame: ``(half_xy, offset_xy)``, footprint half-extents
        along the frame's axes and the body-origin-to-bbox-centre vector. None if no bbox site."""
        site_info = self.get_site_info(obj_body_name, 'bounding_box')
        if site_info is None:
            return None
        r_rel = self._quat_to_rotmat(frame_quat).T @ self._quat_to_rotmat(obj_quat)
        half = np.abs(r_rel) @ np.asarray(site_info['size'], dtype=float)
        offset = r_rel @ np.asarray(site_info.get('pos', [0.0, 0.0, 0.0]), dtype=float)
        return half[:2], offset[:2]

    def ontop_band_region_local(self, body_name, site_name, obj_half_xy, obj_offset_xy,
                                sides=()):
        """Valid body-origin positions on one ontop site, in the support's frame, restricted to the
        requested side band(s). A band's depth is the object's own footprint extent on that axis
        (size-relative); sides on different axes intersect. ``{'min','max','plane','frame'}``/None."""
        rect = self._ontop_origin_rect_local(body_name, site_name, obj_half_xy,
                                             obj_offset_xy)
        if rect is None:
            return None
        lo, hi, plane = rect
        obj_half = np.asarray(obj_half_xy, dtype=float)

        for side in sides:
            axis, sign = self.SIDE_AXES[side]
            depth = 2.0 * float(obj_half[axis])
            if sign < 0.0:
                hi[axis] = min(lo[axis] + depth, hi[axis])
            else:
                lo[axis] = max(hi[axis] - depth, lo[axis])

        return {'min': lo, 'max': hi, 'plane': plane,
                'frame': self.site_frame2d(body_name, site_name)}

    # ---- rectilinear set algebra, for merged surfaces -----------------------------
    # Every step below works on the UNION of a surface's pieces, never on a piece, so the result
    # does not depend on how the surface was tiled.

    @staticmethod
    def _disjoint_rects(rects, axis=0, gap=0.0):
        """Any axis-aligned rects -> the same region as disjoint rects (sweep along `axis`, merge the
        intervals on the other). `gap` closes hairline seams."""
        if not rects:
            return []
        other = 1 - axis
        cuts = sorted({float(v) for r in rects for v in (r[0][axis], r[1][axis])})
        edges = [cuts[0]]
        for v in cuts[1:]:
            if v - edges[-1] > gap:
                edges.append(v)
        out = []
        for a, b in zip(edges, edges[1:]):
            mid = 0.5 * (a + b)
            spans = sorted((float(r[0][other]), float(r[1][other])) for r in rects
                           if r[0][axis] - gap <= mid <= r[1][axis] + gap)
            merged = []
            for lo, hi in spans:
                if merged and lo <= merged[-1][1] + gap:
                    merged[-1][1] = max(merged[-1][1], hi)
                else:
                    merged.append([lo, hi])
            for lo, hi in merged:
                p, q = np.empty(2), np.empty(2)
                p[axis], q[axis] = a, b
                p[other], q[other] = lo, hi
                out.append((p, q))
        return out

    @classmethod
    def _erode_rects(cls, rects, half, gap=0.0):
        """Where the object's origin may sit: the region shrunk by `half` per axis, as two separable
        1-D passes on the union (so an origin over a seam survives)."""
        cur = list(rects)
        for axis in (0, 1):
            cur = cls._disjoint_rects(cur, axis=1 - axis, gap=gap)
            kept = []
            for lo, hi in cur:
                a, b = lo[axis] + half[axis], hi[axis] - half[axis]
                if b > a:
                    p, q = lo.copy(), hi.copy()
                    p[axis], q[axis] = a, b
                    kept.append((p, q))
            cur = kept
            if not cur:
                return []
        return cls._disjoint_rects(cur, axis=0, gap=gap)

    @staticmethod
    def _clip_rects(rects, lo, hi):
        out = []
        for a, b in rects:
            p = np.maximum(a, lo)
            q = np.minimum(b, hi)
            if np.all(q > p):
                out.append((p, q))
        return out

    @classmethod
    def _cluster_by_plane(cls, found):
        """[(lo, hi, plane)] -> [(rects, plane)], one entry per distinct surface plane, clustered
        within PLANE_TOL_Z / PLANE_TOL_SLOPE."""
        groups = []      # [[planes], [rects]]
        for lo, hi, plane in sorted(found, key=lambda t: (t[2][0], t[2][1], t[2][2])):
            a, b, c = (float(v) for v in plane)
            for rep, rects, members in groups:
                if (abs(rep[0] - a) <= cls.PLANE_TOL_SLOPE
                        and abs(rep[1] - b) <= cls.PLANE_TOL_SLOPE
                        and abs(rep[2] - c) <= cls.PLANE_TOL_Z):
                    rects.append((lo, hi))
                    members.append((a, b, c))
                    break
            else:
                groups.append([(a, b, c), [(lo, hi)], [(a, b, c)]])
        out = []
        for _rep, rects, members in groups:
            # Mean of the cluster, so a group is not biased to whichever member sorted first.
            plane = tuple(float(np.mean([m[k] for m in members])) for k in (0, 1, 2))
            out.append((rects, plane))
        return out

    def _ontop_surface_rect_local(self, body_name, site_name, obj_offset_xy):
        """One site's own surface rectangle in origin coordinates, with NO inset."""
        rect = self._ontop_origin_rect_local(body_name, site_name, (0.0, 0.0), obj_offset_xy)
        return rect

    def ontop_group_rects_local(self, body_name, members, obj_half_xy, obj_offset_xy,
                                sides=()):
        """Where an object may be placed on one merged surface, as disjoint rectangles: split by
        plane, then union -> erode -> band -> disjoint decomposition. No side means the four edge bands.
        Returns ``{'rects', 'planes', 'min', 'max'}``, or None if nothing is placeable."""
        obj_half = np.asarray(obj_half_xy, dtype=float)
        found = []
        for name in members:
            rect = self._ontop_surface_rect_local(body_name, name, obj_offset_xy)
            if rect is not None:
                lo, hi, plane = rect
                found.append((np.asarray(lo, dtype=float)[:2],
                              np.asarray(hi, dtype=float)[:2], plane))
        if not found:
            return None

        eroded = []      # [(rects, plane), ...]
        for rects, plane in self._cluster_by_plane(found):
            got = self._erode_rects(rects, obj_half, gap=self.MERGE_GAP)
            if not got:
                # The object outsizes this surface on some axis: collapse to the centred line, as the
                # single-tile path does (see _ontop_origin_rect_local).
                lo = np.min([r[0] for r in rects], axis=0)
                hi = np.max([r[1] for r in rects], axis=0)
                a, b = lo + obj_half, hi - obj_half
                bad = a >= b
                mid = 0.5 * (lo + hi)
                a[bad] = mid[bad]
                b[bad] = mid[bad]
                got = [(a, b)]
            eroded.append((got, plane))
        if not eroded:
            return None

        every = [r for rects, _ in eroded for r in rects]
        lo = np.min([r[0] for r in every], axis=0)
        hi = np.max([r[1] for r in every], axis=0)

        def band_of(named):
            a, b = lo.copy(), hi.copy()
            for side in named:
                axis, sign = self.SIDE_AXES[side]
                depth = 2.0 * float(obj_half[axis])
                if sign < 0.0:
                    b[axis] = min(a[axis] + depth, b[axis])
                else:
                    a[axis] = max(b[axis] - depth, a[axis])
            return a, b

        if sides:
            # Progressively weaker: the joint corner patch, then the named sides' own bands, then all.
            ladder = [[band_of(sides)]]
            if len(sides) > 1:
                ladder.append([band_of([one]) for one in sides])
            band_lo, band_hi = band_of(sides)
        else:
            # No side: the four edge bands, unioned through the same disjoint decomposition.
            windows = []
            for side in self.SIDE_AXES:
                axis, sign = self.SIDE_AXES[side]
                a, b = lo.copy(), hi.copy()
                depth = 2.0 * float(obj_half[axis])
                if sign < 0.0:
                    b[axis] = min(a[axis] + depth, b[axis])
                else:
                    a[axis] = max(b[axis] - depth, a[axis])
                windows.append((a, b))
            ladder = [windows]
            band_lo, band_hi = lo, hi

        rects, planes = [], []
        for windows in ladder + [None]:
            rects, planes = [], []
            for got, plane in eroded:
                if windows is None:
                    pieces = list(got)          # last resort: the whole surface
                else:
                    pieces = []
                    for w_lo, w_hi in windows:
                        pieces.extend(self._clip_rects(got, w_lo, w_hi))
                for r in self._disjoint_rects(pieces, axis=0, gap=self.MERGE_GAP):
                    rects.append(r)
                    planes.append(plane)
            if rects:
                break
        if not rects:
            return None
        return {'rects': rects, 'planes': planes, 'min': band_lo, 'max': band_hi}

    def ontop_site_rect_local(self, body_name, site_name):
        """The ontop site's own rectangle in the support's frame, with no inset:
        ``{'min', 'max', 'plane', 'frame'}``. Memoized; the dict is shared, so do not mutate it."""
        key = (body_name, site_name)
        if key in self._ontop_rect_cache:
            return self._ontop_rect_cache[key]
        rect = self._ontop_origin_rect_local(body_name, site_name, (0.0, 0.0), (0.0, 0.0))
        if rect is None:
            self._ontop_rect_cache[key] = None
            return None
        lo, hi, plane = rect
        # For an ORIENTED_TAG site 'frame' is set and min/max are in the site's XY (see to_site_xy).
        out = {'min': lo, 'max': hi, 'plane': plane,
               'frame': self.site_frame2d(body_name, site_name)}
        self._ontop_rect_cache[key] = out
        return out

    def bottom_face_in_frame(self, obj_body_name, obj_pos, obj_quat, frame_pos, frame_quat):
        """The bbox bottom face in another body's frame: ``(corners_xy, centre_xy, world_z)``, the four
        of the eight real corners lowest in world z. None if the bbox site is missing."""
        site_info = self.get_site_info(obj_body_name, "bounding_box")
        if site_info is None:
            return None
        half = np.asarray(site_info['size'], dtype=float)
        centre = np.asarray(site_info.get('pos', [0.0, 0.0, 0.0]), dtype=float)
        r_site = self._quat_to_rotmat(site_info.get('quat', [1.0, 0.0, 0.0, 0.0]))
        signs = np.array([[sx, sy, sz] for sx in (-1.0, 1.0)
                          for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)])
        local = centre + (r_site @ (signs * half).T).T          # in the object's body frame
        world = np.asarray(obj_pos, dtype=float) + (self._quat_to_rotmat(obj_quat) @ local.T).T
        in_frame = (self._quat_to_rotmat(frame_quat).T
                    @ (world - np.asarray(frame_pos, dtype=float)).T).T
        # Lowest in WORLD z, not the frame's: several support bodies carry a 90-degree body quat.
        order = np.argsort(world[:, 2])[:4]
        return in_frame[order][:, :2], in_frame[order][:, :2].mean(axis=0), float(world[order][:, 2].mean())

    #: Entries kept in the resting_face_on_plane memo before it is dropped.
    _RFOP_CACHE_MAX = 2048

    def resting_face_on_plane(self, obj_body_name, obj_pos, obj_quat,
                              frame_pos, frame_quat, plane):
        """The bbox face resting on one tilted surface: ``(corners_xy, centre_xy, world_z)``, the four
        corners nearest `plane` (``(a, b, c)`` in the frame's coordinates, as `ontop_site_rect_local`
        gives it). Same as `bottom_face_in_frame` on a level support; differs on a slope."""
        # Memoized on every live input as raw bytes, so a hit is bit-identical; the cap is hygiene.
        _key = (obj_body_name,
                np.asarray(obj_pos, dtype=float).tobytes(),
                np.asarray(obj_quat, dtype=float).tobytes(),
                np.asarray(frame_pos, dtype=float).tobytes(),
                np.asarray(frame_quat, dtype=float).tobytes(),
                np.asarray(plane, dtype=float).tobytes())
        _hit = self._rfop_cache.get(_key, _MISS)
        if _hit is not _MISS:
            if _hit is None:
                return None
            # Copies: the uncached path returns fresh arrays and a caller may write to them.
            return (_hit[0].copy(), _hit[1].copy(), _hit[2])
        if len(self._rfop_cache) > self._RFOP_CACHE_MAX:
            self._rfop_cache.clear()

        local = self._bbox_corners_local(obj_body_name)
        if local is None:
            self._rfop_cache[_key] = None
            return None
        rot_frame = self._quat_to_rotmat(frame_quat)
        world = np.asarray(obj_pos, dtype=float) + (self._quat_to_rotmat(obj_quat) @ local.T).T
        in_frame = (rot_frame.T @ (world - np.asarray(frame_pos, dtype=float)).T).T
        a, b, c = (float(v) for v in plane)
        # Gap in WORLD z, at each corner's own xy: one height for the whole face breaks on a slope.
        frame_origin = np.asarray(frame_pos, dtype=float)
        plane_world_z = np.array([
            (frame_origin + rot_frame @ np.array([cx, cy, a * cx + b * cy + c]))[2]
            for cx, cy in in_frame[:, :2]])
        order = np.argsort(world[:, 2] - plane_world_z)[:4]
        # One fancy-index for the face: its mean is the mean of the same four rows.
        face_xy = in_frame[order][:, :2]
        result = (face_xy, face_xy.mean(axis=0), float(world[order][:, 2].mean()))
        self._rfop_cache[_key] = result
        return (result[0].copy(), result[1].copy(), result[2])

    def _bbox_corners_local(self, obj_body_name):
        """The eight `bounding_box` corners in the body's frame, memoized per body; None without the
        site. The array is shared: read only."""
        hit = self._bbox_corners_local_cache.get(obj_body_name, _MISS)
        if hit is not _MISS:
            return hit
        site_info = self.get_site_info(obj_body_name, "bounding_box")
        if site_info is None:
            local = None
        else:
            half = np.asarray(site_info['size'], dtype=float)
            centre = np.asarray(site_info.get('pos', [0.0, 0.0, 0.0]), dtype=float)
            r_site = self._quat_to_rotmat(site_info.get('quat', [1.0, 0.0, 0.0, 0.0]))
            local = centre + (r_site @ (_BBOX_CORNER_SIGNS * half).T).T
        self._bbox_corners_local_cache[obj_body_name] = local
        return local

    @staticmethod
    def _shoelace_area(p):
        """Half the absolute shoelace sum of an (n, 2) ring; 0.0 under three points."""
        if len(p) < 3:
            return 0.0
        x, y = p[:, 0], p[:, 1]
        return 0.5 * abs(float(np.dot(x, np.concatenate((y[1:], y[:1])))
                               - np.dot(y, np.concatenate((x[1:], x[:1])))))

    @staticmethod
    def footprint_overlap_fraction(corners_xy, lo_xy, hi_xy):
        """Fraction (0..1) of a convex footprint inside an axis-aligned rect: Sutherland-Hodgman clip
        against the rect's four half-planes, then shoelace area over the input area.
        Returns 0.0 for a degenerate footprint."""
        poly = np.asarray(corners_xy, dtype=float)
        if len(poly) < 3:
            return 0.0
        # The corners arrive as a set; sort by angle about the centroid so shoelace sees a ring.
        centre = np.add.reduce(poly, axis=0) / len(poly)
        poly = poly[np.argsort(np.arctan2(poly[:, 1] - centre[1], poly[:, 0] - centre[0]))]

        full = RegionManager._shoelace_area(poly)
        if full <= 1e-12:
            return 0.0
        lo = np.asarray(lo_xy, dtype=float)
        hi = np.asarray(hi_xy, dtype=float)
        clipped = poly.tolist()
        for axis, bound, keep_above in ((0, float(lo[0]), True), (0, float(hi[0]), False),
                                        (1, float(lo[1]), True), (1, float(hi[1]), False)):
            if not clipped:
                return 0.0
            out = []
            n = len(clipped)
            for i in range(n):
                a = clipped[i]
                b = clipped[i + 1 if i + 1 < n else 0]
                a_ax = a[axis]
                b_ax = b[axis]
                if keep_above:
                    a_in = a_ax >= bound
                    b_in = b_ax >= bound
                else:
                    a_in = a_ax <= bound
                    b_in = b_ax <= bound
                if a_in:
                    out.append(a)
                if a_in != b_in:
                    denom = b_ax - a_ax
                    if abs(denom) > 1e-12:
                        s = (bound - a_ax) / denom
                        out.append([a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])])
            clipped = out
        return RegionManager._shoelace_area(np.asarray(clipped, dtype=float)) / full

    def site_contains_body(self, container_body, site_name, container_pos, container_quat,
                           obj_body, obj_pos, obj_quat, *, aabb_tol, center_tol,
                           overlap_frac=0.0):
        """Is obj_body's world AABB inside container_body's `site_name` region: AABB within `aabb_tol`,
        OR centre within `center_tol` (scalar or per-axis). `overlap_frac` > 0 also requires that
        fraction of vertical overlap. False when either site is missing."""
        site_info = self.get_site_info(container_body, site_name)
        if site_info is None:
            return False
        bbox_site_info = self.get_site_info(obj_body, "bounding_box")
        if bbox_site_info is None:
            return False
        obj_world = self.transform_site_to_world(
            bbox_site_info['pos'], bbox_site_info['size'], obj_pos, obj_quat)
        site_world = self.transform_site_to_world(
            site_info['pos'], site_info['size'], container_pos, container_quat)
        bbox_min = obj_world['min']
        bbox_max = obj_world['max']
        bbox_center = obj_world['center']
        container_min = site_world['min']
        container_max = site_world['max']
        aabb_inside = ((bbox_min >= container_min - aabb_tol).all()
                       and (bbox_max <= container_max + aabb_tol).all())
        # center_tol is a scalar or a per-axis triple; numpy broadcasts it against the 3-vectors.
        center_tol = np.asarray(center_tol, dtype=float)
        center_inside = ((bbox_center >= container_min - center_tol).all()
                         and (bbox_center <= container_max + center_tol).all())
        if overlap_frac > 0.0:
            # The object must have descended into the cavity: vertical overlap as a fraction of the
            # shorter of the two extents.
            lo = max(float(bbox_min[2]), float(container_min[2]))
            hi = min(float(bbox_max[2]), float(container_max[2]))
            span = min(float(container_max[2] - container_min[2]),
                       float(bbox_max[2] - bbox_min[2]))
            if (hi - lo) < overlap_frac * span:
                return False
        return bool(aabb_inside or center_inside)

    def _ontop_origin_rect_local(self, body_name, site_name, obj_half_xy, obj_offset_xy):
        """The full valid-origin rectangle on one ontop site, ``(lo, hi, plane)`` in the support's
        frame: no overhang, and an axis the object outsizes collapses to the centred position. `plane`
        is ``z = a*x + b*y + c`` of the top face, so a ramp is honoured. None if the site is unknown."""
        site_info = self.get_site_info(body_name, site_name)
        if site_info is None:
            return None
        centre = np.asarray(site_info['pos'], dtype=float)
        raw = site_info.get('raw') or {}
        half = np.asarray(raw.get('size', site_info['size']), dtype=float)
        obj_half = np.asarray(obj_half_xy, dtype=float)
        obj_offset = np.asarray(obj_offset_xy, dtype=float)

        # The site's own rotation matters for a ramp: the top face is returned as a plane (level: a=b=0).
        rot = self._quat_to_rotmat(raw.get('quat', [1.0, 0.0, 0.0, 0.0]))
        thin = int(np.argmin(half))
        axis = rot[:, thin]
        sign = 1.0 if axis[2] >= 0.0 else -1.0
        normal = sign * axis
        face_centre = centre + sign * half[thin] * axis
        # Footprint on the support's XY; for an ORIENTED_TAG site, the rectangle in the site's own XY.
        yaw_frame = site_info.get('yaw_frame')
        if yaw_frame is not None:
            span = np.asarray(yaw_frame['half'], dtype=float)
            centre_xy = np.zeros(2)
        else:
            span = (np.abs(rot) @ half)[:2]
            centre_xy = centre[:2]

        lo = centre_xy - span + obj_half - obj_offset
        hi = centre_xy + span - obj_half - obj_offset
        invalid = lo >= hi
        if np.any(invalid):
            mid = centre_xy - obj_offset
            lo[invalid] = mid[invalid]
            hi[invalid] = mid[invalid]

        if abs(float(normal[2])) < 1e-9:
            # A face standing on edge has no z over its footprint; nothing rests on it.
            return None
        a = -float(normal[0]) / float(normal[2])
        b = -float(normal[1]) / float(normal[2])
        c = float(face_centre[2]) - a * float(face_centre[0]) - b * float(face_centre[1])
        return lo, hi, (a, b, c)

    def ontop_ring_rects_local(self, body_name, site_name, obj_half_xy, obj_offset_xy):
        """The union of the four side bands on one ontop site as four disjoint rectangles (what `ontop`
        with no side samples from), each band as deep as the object's footprint on that axis. Returns
        ``{'rects', 'min', 'max', 'plane', 'frame'}`` (min/max: the full rectangle); None if unknown."""
        rect = self._ontop_origin_rect_local(body_name, site_name, obj_half_xy,
                                             obj_offset_xy)
        if rect is None:
            return None
        lo, hi, plane = rect
        obj_half = np.asarray(obj_half_xy, dtype=float)
        dx = 2.0 * float(obj_half[0])
        dy = 2.0 * float(obj_half[1])

        # Clamped band edges; each max/min keeps the strips disjoint when the bands overlap.
        y_f = min(lo[1] + dy, hi[1])
        y_r = max(hi[1] - dy, y_f)
        x_l = min(lo[0] + dx, hi[0])
        x_r = max(hi[0] - dx, x_l)

        rects = [
            (np.array([lo[0], lo[1]]), np.array([hi[0], y_f])),   # front strip
            (np.array([lo[0], y_r]), np.array([hi[0], hi[1]])),   # rear strip
            (np.array([lo[0], y_f]), np.array([x_l, y_r])),       # left strip of middle
            (np.array([x_r, y_f]), np.array([hi[0], y_r])),       # right strip of middle
        ]
        return {'rects': rects, 'min': lo, 'max': hi, 'plane': plane,
                'frame': self.site_frame2d(body_name, site_name)}

    # ------------------------------------------------------------------
    # Spatial queries used by predicates
    # ------------------------------------------------------------------

    #: Entries kept before the memo below is dropped wholesale.
    _BBOX_DIST_CAP = 4096

    def min_distance_to_bbox_surface(self, point, obj_body_name, obj_pos, obj_quat):
        """Memoizing front end for `_min_distance_to_bbox_surface`, keyed on the argument bytes."""
        key = (obj_body_name, np.asarray(point, dtype=float).tobytes(),
               np.asarray(obj_pos, dtype=float).tobytes(),
               np.asarray(obj_quat, dtype=float).tobytes())
        hit = self._bbox_dist_cache.get(key)
        if hit is not None:
            return hit
        out = self._min_distance_to_bbox_surface(point, obj_body_name, obj_pos, obj_quat)
        if len(self._bbox_dist_cache) >= self._BBOX_DIST_CAP:
            self._bbox_dist_cache.clear()
        self._bbox_dist_cache[key] = out
        return out

    def _min_distance_to_bbox_surface(self, point, obj_body_name, obj_pos, obj_quat):
        """Minimum distance from *point* to the surface of the object's oriented bounding box;
        ``float('inf')`` if it has no bounding_box site."""
        site_info = self.get_site_info(obj_body_name, "bounding_box")
        if site_info is None:
            return float('inf')

        half = np.asarray(site_info['size'], dtype=float)
        local_center = np.asarray(site_info['pos'], dtype=float)
        rot = self._quat_to_rotmat(obj_quat)

        # World-space centre of the bbox
        bbox_center_world = np.asarray(obj_pos, dtype=float) + rot @ local_center

        # Transform point into the bbox's local (axis-aligned) frame
        local_pt = rot.T @ (np.asarray(point, dtype=float) - bbox_center_world)

        # Clamp to box extents -> nearest point *on or inside* the box
        clamped = np.clip(local_pt, -half, half)

        # `np.allclose(local_pt, clamped)` spelled out: same operands, same verdict.
        delta = local_pt - clamped
        if (np.abs(delta) <= 1e-8 + 1e-5 * np.abs(clamped)).all():
            # Point is inside the box -> distance to nearest face
            face_dists = np.minimum(half - local_pt, local_pt + half)
            return float(np.min(face_dists))

        return float(np.linalg.norm(delta))

    def min_distance_to_site_surface(self, point, obj_body_name, obj_pos, obj_quat, site_name):
        """Minimum distance from *point* to the surface of a named site (box, sphere, cylinder or
        capsule), honouring the site's own rotation and the body's. ``float('inf')`` if absent."""
        site_info = self.get_site_info(obj_body_name, site_name)
        if site_info is None:
            return float('inf')

        half = np.asarray(site_info['size'], dtype=float)
        stype = site_info.get('type', 'box')
        rot = self._quat_to_rotmat(obj_quat)
        # Site rotation composes with the body's (identity for boxes: _axis_align_box folded it).
        site_rot = self._quat_to_rotmat(np.asarray(site_info.get('quat', (1, 0, 0, 0))))
        world_center = np.asarray(obj_pos, dtype=float) + rot @ np.asarray(site_info['pos'],
                                                                           dtype=float)
        p = (rot @ site_rot).T @ (np.asarray(point, dtype=float) - world_center)

        if stype == 'sphere':
            r = float(half[0])
            return float(abs(np.linalg.norm(p) - r))

        if stype in ('cylinder', 'capsule'):
            # Local z is the axis; (radial, axial) is the natural 2-D reduction.
            r, hl = float(half[0]), float(half[2])
            radial = float(np.hypot(p[0], p[1]))
            if stype == 'capsule':
                # The caps are spheres centred at +-hl on the axis.
                axial = abs(p[2]) - hl
                if axial > 0.0:
                    return float(abs(np.hypot(radial, axial) - r))
                return float(abs(radial - r))
            dr, dz = radial - r, abs(p[2]) - hl
            if dr <= 0.0 and dz <= 0.0:
                return float(min(-dr, -dz))          # inside: distance to the nearest wall
            return float(np.hypot(max(dr, 0.0), max(dz, 0.0)))

        clamped = np.clip(p, -half, half)
        if np.allclose(p, clamped):
            return float(np.min(np.minimum(half - p, p + half)))
        return float(np.linalg.norm(p - clamped))

    def bboxes_overlap(self, body1_name, pos1, quat1, body2_name, pos2, quat2):
        """Return True if body1's and body2's bounding boxes overlap in world space."""
        s1 = self.get_site_info(body1_name, "bounding_box")
        s2 = self.get_site_info(body2_name, "bounding_box")
        if s1 is None or s2 is None:
            return False
        w1 = self.transform_site_to_world(s1["pos"], s1["size"], pos1, quat1)
        w2 = self.transform_site_to_world(s2["pos"], s2["size"], pos2, quat2)
        min1, max1 = np.array(w1["min"]), np.array(w1["max"])
        min2, max2 = np.array(w2["min"]), np.array(w2["max"])
        if np.any(max1 < min2) or np.any(min1 > max2):
            return False
        return True

    # ------------------------------------------------------------------
    # Bound clipping helpers
    # ------------------------------------------------------------------

    def clip_3d_bounds(self, world_bounds, obj_body_name, obj_quat=None):
        """Shrink 3D bounds to valid body-origin positions for the placed object, accounting for the
        bbox site's offset from the body origin. Returns the original bounds if no bbox is found."""
        if world_bounds is None:
            return None

        bbox = self._bbox_world(obj_body_name, obj_quat, axes='xyz')
        if bbox is None:
            return world_bounds
        bbox_half, bbox_offset = bbox

        min_bounds = np.array(world_bounds['min'])
        max_bounds = np.array(world_bounds['max'])

        adjusted_min = min_bounds + bbox_half - bbox_offset
        adjusted_max = max_bounds - bbox_half - bbox_offset

        invalid = adjusted_min >= adjusted_max
        if np.any(invalid):
            centers = 0.5 * (min_bounds + max_bounds) - bbox_offset
            adjusted_min[invalid] = centers[invalid]
            adjusted_max[invalid] = centers[invalid]

        return {
            'min': adjusted_min.tolist(),
            'max': adjusted_max.tolist(),
        }
