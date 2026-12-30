"""One fixed-topology liquid mesh, generated from the pour channel.

A closed surface of revolution with a fixed vertex count (bottom pole, `rings * segs` wall
vertices, top pole); only the coordinates move. A fill (anchor +1) stands on the cavity
floor, cut level by a world-horizontal plane; a stream (anchor -1) hangs from the spout with
the continuity taper. The five channel radii are interpolated as a profile (see `points`)."""

from __future__ import annotations

import numpy as np

#: Azimuthal segments and wall rings; changing either means regenerating the mesh assets (vertex count is baked in).
SEGS = 32
RINGS = 8

#: Exit speed (m/s) a falling stream leaves its spout at; `PourManager` imports it so both renderers share one law.
STREAM_SPEED_MPS = 0.35
GRAVITY = 9.81


def stream_radius_at(r0, z, v0=STREAM_SPEED_MPS):
    """Radius of a falling jet `z` below its spout. Continuity: Q = pi r^2 v is constant,
    so r(z) = r0 * sqrt(v0 / v(z)) with v(z) = sqrt(v0^2 + 2 g z)."""
    v = np.sqrt(v0 * v0 + 2.0 * GRAVITY * np.maximum(np.asarray(z, dtype=float), 0.0))
    return float(r0) * np.sqrt(v0 / v)


class LiquidTemplate:
    """Fixed topology plus the index arrays every frame reuses."""

    def __init__(self, segs: int = SEGS, rings: int = RINGS):
        self.segs = int(segs)
        self.rings = int(rings)
        self.nvert = 1 + self.rings * self.segs + 1
        self.bottom = 0
        self.top = self.nvert - 1
        self._cos = np.cos(2.0 * np.pi * np.arange(self.segs) / self.segs)
        self._sin = np.sin(2.0 * np.pi * np.arange(self.segs) / self.segs)
        self.faces = self._build_faces()
        # Per-vertex normal accumulation, as a sparse scatter: one row per (face, corner).
        self._fv = self.faces.reshape(-1)

    def _wall(self, ring: int, seg: int) -> int:
        return 1 + ring * self.segs + (seg % self.segs)

    def _build_faces(self) -> np.ndarray:
        f = []
        for s in range(self.segs):
            f.append((self.bottom, self._wall(0, s + 1), self._wall(0, s)))
        for r in range(self.rings - 1):
            for s in range(self.segs):
                a, b = self._wall(r, s), self._wall(r, s + 1)
                c, d = self._wall(r + 1, s + 1), self._wall(r + 1, s)
                f.append((a, b, c))
                f.append((a, c, d))
        for s in range(self.segs):
            f.append((self.top, self._wall(self.rings - 1, s), self._wall(self.rings - 1, s + 1)))
        return np.asarray(f, dtype=np.int32)

    # ---- per-frame ---------------------------------------------------------------

    def points(self, radii, height, cos_t=1.0, sin_t=0.0, anchor=1.0) -> np.ndarray:
        """Vertices in the body frame, z along the cavity axis, +x down-slope; `cos_t`/`sin_t`
        are the cavity axis against world up (ignored for a stream). Fill: radii = inner wall
        at 0, 1/4 .. 1 of `height` = z_top, the highest wet point. Stream: taper and drop."""
        radii = np.asarray(radii, dtype=np.float64).reshape(-1)
        height = max(float(height), 1e-5)
        anchor = 1.0 if float(anchor) >= 0.0 else -1.0
        p = np.zeros((self.nvert, 3), dtype=np.float64)

        if anchor > 0.0:
            return self._fill(p, radii, height, cos_t, sin_t)

        # A stream is profiled by absolute depth, with quadratic ring spacing bunched near the spout where it necks.
        fr = (np.arange(self.rings) / max(self.rings - 1, 1)) ** 2
        zc = fr * height
        prof = stream_radius_at(radii[0], zc)
        p[1:self.nvert - 1, 0] = (prof[:, None] * self._cos[None, :]).reshape(-1)
        p[1:self.nvert - 1, 1] = (prof[:, None] * self._sin[None, :]).reshape(-1)
        p[1:self.nvert - 1, 2] = (-zc[:, None] * np.ones((1, self.segs))).reshape(-1)
        p[self.bottom] = (0.0, 0.0, 0.0)
        p[self.top] = (0.0, 0.0, -height)
        return p

    #: Fixed-point sweeps for the wall/surface intersection in `_fill`; six converge to well under 0.1 mm.
    _WALL_SWEEPS = 6

    def _fill(self, p, radii, z_top, cos_t, sin_t):
        """The liquid in a tilted vessel: the wall profile cut by the level plane z = L + tan_t * x,
        L = z_top - tan_t * radii[-1] (+x down-slope). Each column's wet height is where its own
        wall meets that plane; a dry column collapses onto the wet edge x = -L / tan_t."""
        cos_t = float(min(1.0, max(1e-3, abs(float(cos_t)))))
        sin_t = float(min(1.0, max(0.0, abs(float(sin_t)))))
        tan_t = sin_t / cos_t
        zs = np.linspace(0.0, z_top, radii.size)
        r_top, r_floor = float(radii[-1]), float(radii[0])
        L = z_top - tan_t * r_top
        slope = tan_t * self._cos                                            # (segs,)
        h = np.clip(L + slope * r_top, 0.0, z_top)
        for _ in range(self._WALL_SWEEPS):
            h = np.clip(L + slope * np.interp(h, zs, radii), 0.0, z_top)
        x_e = (-L / tan_t) if tan_t > 1e-9 else -np.inf                       # wet edge

        fr = (np.arange(self.rings) / max(self.rings - 1, 1))[:, None]        # (rings,1)
        z = fr * h[None, :]                                                   # (rings,segs)
        r = np.interp(z, zs, radii)                                           # wall at own z
        x = r * self._cos[None, :]
        y = r * self._sin[None, :]
        dry = h <= 1e-9
        if dry.any():
            if L > 0.0:
                # The axis is wet, so a dry column has cos(theta) < 0: pull its ring onto the wet edge x = x_e.
                c = np.where(self._cos < 0.0, self._cos, -1e-9)
                r_dry = np.clip(x_e / c, 0.0, r_floor)
                x[:, dry] = (r_dry * self._cos)[dry][None, :]
                y[:, dry] = (r_dry * self._sin)[dry][None, :]
            else:
                x[:, dry] = min(max(x_e, 0.0), r_floor)
                y[:, dry] = 0.0
            z[:, dry] = 0.0
        p[1:self.nvert - 1, 0] = x.reshape(-1)
        p[1:self.nvert - 1, 1] = y.reshape(-1)
        p[1:self.nvert - 1, 2] = z.reshape(-1)
        if L > 0.0:
            p[self.bottom] = (0.0, 0.0, 0.0)
            p[self.top] = (0.0, 0.0, L)
        else:
            edge = min(max(x_e, 0.0), r_floor)
            p[self.bottom] = (edge, 0.0, 0.0)
            p[self.top] = (edge, 0.0, 0.0)
        return p

    def normals(self, points) -> np.ndarray:
        """Area-weighted per-vertex normals. MuJoCo keeps `mesh_normal` 1:1 with
        `mesh_vert` for these and does NOT recompute them after an upload."""
        p = np.asarray(points, dtype=np.float64)
        tri = p[self.faces]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        acc = np.zeros_like(p)
        np.add.at(acc, self._fv, np.repeat(fn, 3, axis=0))
        n = np.linalg.norm(acc, axis=1, keepdims=True)
        return acc / np.where(n > 1e-12, n, 1.0)


#: One template per (segs, rings), built once.
_CACHE: dict = {}


def template(segs: int = SEGS, rings: int = RINGS) -> LiquidTemplate:
    key = (int(segs), int(rings))
    got = _CACHE.get(key)
    if got is None:
        got = _CACHE[key] = LiquidTemplate(segs, rings)
    return got


# =============================================================================
# MuJoCo upload side
# =============================================================================

import threading

import mujoco

#: `model.mesh_vert` is shared by every renderer in the process; each uploads for itself, the write is serialised.
_UPLOAD_LOCK = threading.Lock()

#: Bodies with these suffixes carry a packed shape in their root velocity, not a velocity (see `PourManager`).
_EFFECT_SUFFIXES = ("_stream", "_fill")


def _is_effect(name: str) -> bool:
    base = str(name)
    stem, _, tail = base.rpartition("_")
    if stem and tail.isdigit():
        base = stem
    return base.endswith(_EFFECT_SUFFIXES)


class LiquidMeshSync:
    """Redraw every mesh-backed liquid in a model, then upload it to one render context.
    Call `upload(context)` on the thread that owns that context, right before `update_scene`:
    `mjr_uploadMesh` needs the GL context, and writing `mesh_vert` alone does not reach the
    picture. Normals are rewritten too, since MuJoCo does not recompute them after an upload."""

    def __init__(self, model, data):
        self.model, self.data = model, data
        self.tmpl = template()
        self.plan = []                      # (body_id, mesh_id, dofadr, anchor, R, pos)
        for bid in range(1, int(model.nbody)):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if not _is_effect(name):
                continue
            adr, num = int(model.body_geomadr[bid]), int(model.body_geomnum[bid])
            gid = next((g for g in range(adr, adr + num)
                        if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH)), None)
            if gid is None:
                continue                    # still a disc stack; the channel decode draws it
            mid = int(model.geom_dataid[gid])
            if int(model.mesh_vertnum[mid]) != self.tmpl.nvert:
                continue                    # not this template: leave it alone
            jnt = int(model.body_jntadr[bid])
            if jnt < 0 or model.jnt_type[jnt] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            # The compiler re-frames a mesh onto its inertial axes: compiled = R(mesh_quat).T @ (authored - mesh_pos).
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, model.mesh_quat[mid])
            self.plan.append((bid, mid, int(model.jnt_dofadr[jnt]),
                              1.0 if float(model.geom_pos[gid][2]) >= 0.0 else -1.0,
                              rot.reshape(3, 3), np.asarray(model.mesh_pos[mid], dtype=float)))

    def __bool__(self):
        return bool(self.plan)

    def _points_for(self, bid, dofadr, anchor):
        """Authored-frame vertices from the channel, or None if this effect is parked."""
        ch = self.data.qvel[dofadr:dofadr + 6]
        height = float(ch[5])
        if height <= 1e-5:
            return None                     # a reset frame ships a zeroed channel
        radii = [max(float(v), 1e-4) for v in ch[:5]]
        # Tilt from the body's own orientation; a stream has no surface to keep level, so it stays upright.
        cos_t, sin_t = self._tilt(bid) if anchor > 0.0 else (1.0, 0.0)
        return self.tmpl.points(radii, height, cos_t, sin_t, anchor)

    def upload(self, context) -> int:
        """Rewrite and upload every mesh-backed liquid. Returns how many were uploaded."""
        if not self.plan or context is None:
            return 0
        model = self.model
        done = 0
        with _UPLOAD_LOCK:
            for bid, mid, dofadr, anchor, rot, mpos in self.plan:
                pts = self._points_for(bid, dofadr, anchor)
                if pts is None:
                    continue
                comp = (rot.T @ (pts - mpos).T).T
                a = int(model.mesh_vertadr[mid])
                model.mesh_vert[a:a + self.tmpl.nvert] = comp.astype(np.float32)
                na = int(model.mesh_normaladr[mid])
                if int(model.mesh_normalnum[mid]) == self.tmpl.nvert:
                    nrm = self.tmpl.normals(comp)
                    model.mesh_normal[na:na + self.tmpl.nvert] = nrm.astype(np.float32)
                mujoco.mjr_uploadMesh(model, context, mid)
                done += 1
        return done

    def _tilt(self, bid):
        """(cos, sin) of the effect body's own axis against world up."""
        mat = np.asarray(self.data.xmat[bid], dtype=float).reshape(3, 3)
        c = float(min(1.0, max(-1.0, abs(mat[2, 2]))))
        return c, float(np.sqrt(max(1.0 - c * c, 0.0)))
