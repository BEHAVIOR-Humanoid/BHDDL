"""Object-to-object fastening: inert `<equality>` rows emitted at assembly, toggled here.

WHERE lives in the asset as `attach_N` sites; HOW in the female synset's `states.attach`.
This manager is the sole writer of `data.eq_active` on the `attach__*` rows (and of the
heading-lock weld's `eq_data`). Classes: `rigid` is one weld, `axial` two connects on the
mating axis, `pivot` one connect."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

import mujoco

from bhddl.naming import asset_stem
from bhddl.utils import body_name_to_synset
from bhddl.mujoco.states.base import Mechanism
from bhddl.errors import SamplingError
from bhddl.logic_base import BinaryAtomicFormula
from bhddl.mujoco.states.registry import State, register


class AttachError(RuntimeError):
    """Attach metadata and compiled geometry disagree."""


#: solref / solimp written on every attach equality row at assembly.
ATTACH_SOLREF = "0.004 1"
ATTACH_SOLIMP = "0.998 0.998"

#: Anchor separation along the socket's +z for the axial class, m; keep >= 5x the gate.
DEFAULT_SPAN_M = 0.2

#: Formation gate: max world distance over the class's probe points, m.
DEFAULT_GATE_M = 0.02

#: Consecutive substeps the residual must stay under the gate before binding.
DEFAULT_HOLD_SUBSTEPS = 100

#: Break force read off the coupling's own equality rows, N; zero means never breaks.
DEFAULT_BREAK_FORCE_N = 0.0

#: Consecutive substeps over `break_force_n` before releasing (the snap itself is a spike).
DEFAULT_BREAK_HOLD_SUBSTEPS = 20

#: Substeps a broken coupling refuses to re-form, so a squeezing hand does not re-capture.
DEFAULT_RECAPTURE_LOCKOUT_SUBSTEPS = 500

ATTACH_CLASSES = ("rigid", "axial", "pivot")
#: Rows one socket emits; also how many anchor-site pairs the connect classes need.
ROWS_PER_CLASS = {"rigid": 1, "axial": 2, "pivot": 1}

#: The male's one mating frame. Sockets on the female are attach_1..attach_k.
MALE_SITE = "attach_1"

_ROW_PREFIX = "attach__"


def attach_row_name(male_body: str, female_body: str, socket: str, index: int) -> str:
    """Equality row name; `__` is the field separator, so body names must not use it."""
    for name in (male_body, female_body):
        if "__" in name:
            raise AttachError(
                f"attach cannot address body {name!r}: '__' is the row-name field "
                f"separator")
    return f"{_ROW_PREFIX}{male_body}__{female_body}__{socket}__r{index}"


def attach_anchor_name(prefixed_site: str, index: int) -> str:
    """Derived anchor site name, from the instance-prefixed attach site it belongs to."""
    return f"{prefixed_site}__a{index}"


@dataclass(frozen=True)
class AttachStateConfig:
    """The `states.attach` block as the taxonomy spells it. The class and every tuning
    field live on the FEMALE (the socket knows what joint it forms); `role` is the only
    male-side field."""

    role: str
    cls: str = ""                       # female only; one of ATTACH_CLASSES
    span_m: float = DEFAULT_SPAN_M
    gate_m: float = DEFAULT_GATE_M
    capture_hold_substeps: int = DEFAULT_HOLD_SUBSTEPS
    #: Female, `axial` only: an extra weld row pins the arrival twist about the mating axis.
    lock_heading: bool = False
    #: Female only. Pull force that releases the fastening, N; 0 never releases.
    break_force_n: float = DEFAULT_BREAK_FORCE_N
    break_hold_substeps: int = DEFAULT_BREAK_HOLD_SUBSTEPS
    recapture_lockout_substeps: int = DEFAULT_RECAPTURE_LOCKOUT_SUBSTEPS

    @classmethod
    def from_mapping(cls, config):
        if not isinstance(config, Mapping):
            raise AttachError("attach state configuration must be an object")
        role = config.get("role")
        if role not in ("male", "female"):
            raise AttachError(f"attach role must be 'male' or 'female', got {role!r}")
        if role == "male":
            extras = sorted(set(config) - {"role"})
            if extras:
                raise AttachError(
                    f"attach male side carries only 'role'; class/span/gate belong to "
                    f"the female socket (got {extras})")
            return cls(role="male")
        joint_cls = config.get("class")
        if joint_cls not in ATTACH_CLASSES:
            raise AttachError(
                f"attach class must be one of {ATTACH_CLASSES}, got {joint_cls!r}")
        span = float(config.get("span", DEFAULT_SPAN_M))
        gate = float(config.get("gate_m", DEFAULT_GATE_M))
        hold = int(config.get("capture_hold_substeps", DEFAULT_HOLD_SUBSTEPS))
        if span <= 0.0 or gate <= 0.0 or hold <= 0:
            raise AttachError("attach span/gate_m/capture_hold_substeps must be positive")
        break_force = float(config.get("break_force_n", DEFAULT_BREAK_FORCE_N))
        break_hold = int(config.get("break_hold_substeps", DEFAULT_BREAK_HOLD_SUBSTEPS))
        lockout = int(config.get("recapture_lockout_substeps",
                                 DEFAULT_RECAPTURE_LOCKOUT_SUBSTEPS))
        if break_force < 0.0 or break_hold <= 0 or lockout < 0:
            raise AttachError(
                "attach break_force_n must be >= 0 (0 = never breaks), "
                "break_hold_substeps > 0, recapture_lockout_substeps >= 0")
        if joint_cls == "axial" and span < 5.0 * gate:
            raise AttachError(
                f"attach span {span} < 5x gate {gate}: axis tolerance is gate/span to "
                f"2*gate/span radians (A2), so a short span admits gross tilt")
        return cls(role="female", cls=joint_cls, span_m=span, gate_m=gate,
                   lock_heading=bool(config.get("lock_heading", False)),
                   capture_hold_substeps=hold, break_force_n=break_force,
                   break_hold_substeps=break_hold,
                   recapture_lockout_substeps=lockout)


def attach_config_for_body(body_name: str):
    """`states.attach` for a concrete body (`water_dispenser_1` -> its synset), or None.

    Looked up by body name, not through `backend.get_state_config`: scene assembly emits
    the equality rows before any backend exists, and the manager reads the same function
    so the rows it finds and the config it checks them against cannot disagree."""
    from bhddl.utils import OBJECT_TAXONOMY
    synset = body_name_to_synset(asset_stem(body_name))
    if synset is None:
        return None
    raw = OBJECT_TAXONOMY.get_state_config(synset, "attach")
    if raw is None:
        return None
    return AttachStateConfig.from_mapping(raw)


@dataclass
class _Coupling:
    """One (male body, female body, socket) row group in the compiled model."""

    male_body: str
    female_body: str
    socket: str                         # unprefixed stem, e.g. "attach_2"
    cls: str
    rows: tuple                         # equality row ids, len ROWS_PER_CLASS[cls]
    #: Row index of the heading-lock weld, or None. Its relpose is written at bind.
    lock_row: int | None = None
    #: (male site id, female site id) pairs, the class's probe points, for axial/pivot.
    anchor_ids: tuple = ()
    #: rigid probes: (male, female) 3x3 local points per body frame; see `_rigid_probe_points`.
    rigid_pts: tuple = ()
    gate_m: float = DEFAULT_GATE_M
    hold: int = DEFAULT_HOLD_SUBSTEPS
    male_id: int = -1
    female_id: int = -1
    debounce: int = field(default=0)
    #: 0 = this socket never releases. See DEFAULT_BREAK_FORCE_N.
    break_force_n: float = DEFAULT_BREAK_FORCE_N
    break_hold: int = DEFAULT_BREAK_HOLD_SUBSTEPS
    lockout_substeps: int = DEFAULT_RECAPTURE_LOCKOUT_SUBSTEPS
    #: Consecutive substeps the measured row force has been over `break_force_n`.
    break_debounce: int = field(default=0)
    #: Substeps left before this coupling may re-form after a break.
    lockout: int = field(default=0)


class AttachManager(Mechanism):
    """Every attach row group in the scene: who is fastened to whom, and the gate that
    forms and breaks fastenings. Sole writer of `data.eq_active` on the `attach__*` rows."""

    def __init__(self, backend):
        super().__init__(backend)
        self._eq_data0 = None
        self._eq_model = None              # the model `_eq_data0` was read from
        self._couplings: tuple[_Coupling, ...] = ()
        #: male body id -> the coupling holding it: a part is fastened to at most one mount.
        self._bound: dict[int, _Coupling] = {}


    # ------------------------------------------------------------------ discovery

    def rebind(self):
        """Rediscover the attach rows in the CURRENT model. Called on variant rebinds."""
        self._couplings = ()
        self._bound = {}
        model = self.model
        if model is None or model.neq == 0:
            return

        groups: dict[str, list[int]] = {}
        for eq in range(model.neq):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, eq) or ""
            if not name.startswith(_ROW_PREFIX):
                continue
            key, _, row = name.rpartition("__")
            if not row.startswith("r"):
                raise AttachError(f"attach row {name!r} does not end in __r<i>")
            groups.setdefault(key, []).append(eq)

        couplings = []
        for key in sorted(groups):
            fields = key[len(_ROW_PREFIX):].split("__")
            if len(fields) != 3:
                raise AttachError(
                    f"attach row group {key!r} does not parse as male__female__socket")
            male_body, female_body, socket = fields
            rows = tuple(sorted(groups[key]))
            couplings.append(self._build_coupling(male_body, female_body, socket, rows))
        self._couplings = tuple(couplings)
        if self._eq_model is not model:
            # The compiled rows, read once per model: a rebind after `bind` wrote a relpose must not keep it.
            self._eq_data0 = np.array(model.eq_data, copy=True)
            self._eq_model = model

    def _build_coupling(self, male_body, female_body, socket, rows):
        model = self.model
        cfg = attach_config_for_body(female_body)
        if cfg is None or cfg.role != "female":
            raise AttachError(
                f"attach rows exist for {female_body!r} but its synset declares no "
                f"female states.attach — assembly and the taxonomy disagree")
        cls = cfg.cls
        expected = ROWS_PER_CLASS[cls] + (1 if cfg.lock_heading else 0)
        if len(rows) != expected:
            raise AttachError(
                f"attach group {male_body}->{female_body}:{socket} has {len(rows)} rows, "
                f"class {cls!r}{' + heading lock' if cfg.lock_heading else ''} emits "
                f"{expected}")
        #: The lock weld is emitted last, so it is the highest row index in the group.
        lock_row = rows[-1] if cfg.lock_heading else None

        male_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, male_body)
        female_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, female_body)
        if male_id < 0 or female_id < 0:
            raise AttachError(
                f"attach group {male_body}->{female_body}:{socket} names a body the "
                f"model does not have")

        anchor_ids = ()
        rigid_pts = ()
        if cls in ("axial", "pivot"):
            pairs = []
            for i in range(ROWS_PER_CLASS[cls]):
                m_site = attach_anchor_name(f"{male_body}_{MALE_SITE}", i)
                f_site = attach_anchor_name(f"{female_body}_{socket}", i)
                mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, m_site)
                fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f_site)
                if mid < 0 or fid < 0:
                    raise AttachError(
                        f"attach group {male_body}->{female_body}:{socket}: anchor site "
                        f"{m_site if mid < 0 else f_site!r} missing from the compiled "
                        f"scene — assembly emitted rows without their anchors")
                pairs.append((mid, fid))
            anchor_ids = tuple(pairs)
        else:
            rigid_pts = self._rigid_probe_points(male_body, female_body, socket)

        return _Coupling(
            male_body=male_body, female_body=female_body, socket=socket, cls=cls,
            rows=rows, anchor_ids=anchor_ids, rigid_pts=rigid_pts,
            gate_m=cfg.gate_m, hold=cfg.capture_hold_substeps,
            break_force_n=cfg.break_force_n, break_hold=cfg.break_hold_substeps,
            lockout_substeps=cfg.recapture_lockout_substeps,
            male_id=male_id, female_id=female_id, lock_row=lock_row)

    def _rigid_probe_points(self, male_body, female_body, socket):
        """The rigid class's probe points in each body's frame: origin, +r*x, +r*z of the
        authored mating frame, r the male's largest bounding-box half-extent, so
        orientation error is charged by how far it moves the surface."""
        rm = self.backend.region_manager
        male_frame = rm.get_site_frame(male_body, MALE_SITE)
        female_frame = rm.get_site_frame(female_body, socket)
        if male_frame is None or female_frame is None:
            raise AttachError(
                f"attach group {male_body}->{female_body}:{socket}: an attach site "
                f"frame is unreadable for the rigid probe")
        bbox = rm.get_site_info(male_body, "bounding_box")
        if bbox is None:
            raise AttachError(f"rigid attach part {male_body!r} has no bounding_box site")
        radius = float(np.max(np.asarray(bbox["raw"]["size"], dtype=float)))

        def local_points(frame):
            pos, quat = frame
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, np.asarray(quat, dtype=float))
            rot = rot.reshape(3, 3)
            return np.stack([pos,
                             pos + radius * rot[:, 0],
                             pos + radius * rot[:, 2]])

        return (local_points(male_frame), local_points(female_frame))

    # ------------------------------------------------------------------ episode state

    def reset(self):
        """Back to the compiled default (`eq_active0`, `eq_data` as bound): every attach row
        inactive, nothing bound. Nothing else clears these rows between episodes."""
        data, model = self.data, self.model
        if data is not None:
            for c in self._couplings:
                for row in c.rows:
                    data.eq_active[row] = model.eq_active0[row]
                c.debounce = 0
                c.break_debounce = 0
                c.lockout = 0
        if self._eq_data0 is not None and model is not None:
            # Undo `_capture_heading`'s relpose writes.
            model.eq_data[:] = self._eq_data0
        self._bound = {}

    # ------------------------------------------------------------------ writes

    def bind(self, coupling: _Coupling):
        """Fasten one coupling: activate its row group, releasing whatever else held the
        male. Idempotent, so re-seeding the same :init atom accumulates nothing."""
        held = self._bound.get(coupling.male_id)
        if held is not None and held is not coupling:
            self._deactivate(held)
        if coupling.lock_row is not None:
            self._capture_heading(coupling)
        for row in coupling.rows:
            self.data.eq_active[row] = 1
        self._wake(coupling.male_id)
        coupling.debounce = 0
        self._bound[coupling.male_id] = coupling

    def _capture_heading(self, coupling: _Coupling):
        """Write the lock weld's relpose: the exact mating frames composed with only the
        current twist about the mating axis, so translation and tilt error inside the
        gate are not captured along with the heading."""
        data, model = self.data, self.model
        rm = self.backend.region_manager
        male_frame = rm.get_site_frame(coupling.male_body, MALE_SITE)
        female_frame = rm.get_site_frame(coupling.female_body, coupling.socket)
        if male_frame is None or female_frame is None:
            raise AttachError("heading lock requires both authored mating frames")
        p_m, q_m = (np.asarray(value, dtype=float) for value in male_frame)
        p_f, q_f = (np.asarray(value, dtype=float) for value in female_frame)
        world_m, world_f = np.zeros(4), np.zeros(4)
        mujoco.mju_mulQuat(world_m, data.xquat[coupling.male_id], q_m)
        mujoco.mju_mulQuat(world_f, data.xquat[coupling.female_id], q_f)
        inv_m, delta = np.zeros(4), np.zeros(4)
        mujoco.mju_negQuat(inv_m, world_m)
        mujoco.mju_mulQuat(delta, inv_m, world_f)
        twist = np.array([delta[0], 0.0, 0.0, delta[3]])
        norm = float(np.linalg.norm(twist))
        if norm < 1e-12:
            raise AttachError("cannot capture heading for opposing mating axes")
        twist /= norm
        inv_f, rotated_m, rel_q = np.zeros(4), np.zeros(4), np.zeros(4)
        mujoco.mju_negQuat(inv_f, q_f)
        mujoco.mju_mulQuat(rotated_m, q_m, twist)
        mujoco.mju_mulQuat(rel_q, rotated_m, inv_f)
        offset = np.zeros(3)
        mujoco.mju_rotVecQuat(offset, p_f, rel_q)
        model.eq_data[coupling.lock_row, 3:6] = p_m - offset
        model.eq_data[coupling.lock_row, 6:10] = rel_q

    def _wake(self, body_id):
        """Nudge the part's tree awake with a 1e-9 m/s qvel write: toggling `eq_active`
        does not wake a sleeping tree, so the constraint would otherwise do nothing."""
        model = self.model
        jnt = int(model.body_jntadr[body_id])
        if jnt < 0 or model.jnt_type[jnt] != mujoco.mjtJoint.mjJNT_FREE:
            return
        self.data.qvel[int(model.jnt_dofadr[jnt]) + 2] += 1e-9

    def _deactivate(self, coupling: _Coupling):
        for row in coupling.rows:
            self.data.eq_active[row] = 0
        # A part asleep at the mate would stay frozen mid-air; see `_wake`.
        self._wake(coupling.male_id)
        coupling.debounce = 0
        coupling.break_debounce = 0
        self._bound.pop(coupling.male_id, None)

    def detach(self, male_id: int, female_id: int) -> bool:
        """Release the (part, mount) pair if fastened. True when something released."""
        released = False
        for c in self._couplings_for(male_id, female_id):
            if any(self.data.eq_active[row] for row in c.rows):
                self._deactivate(c)
                released = True
        return released

    # ------------------------------------------------------------------ queries

    def _couplings_for(self, male_id: int, female_id: int):
        """Row groups joining these two bodies, matched by body name (rows were emitted per
        concrete body), sorted by socket."""
        male_body = self.backend.id_to_object.get(male_id)
        female_body = self.backend.id_to_object.get(female_id)
        if male_body is None or female_body is None:
            return ()
        return tuple(sorted(
            (c for c in self._couplings
             if c.male_body == male_body and c.female_body == female_body),
            key=lambda c: c.socket))

    def couplings_between(self, male_id: int, female_id: int):
        return self._couplings_for(male_id, female_id)

    def mount_of(self, male_id: int):
        """Body id of the mount this part is fastened to, or None."""
        held = self._bound.get(int(male_id))
        return None if held is None else held.female_id

    def holds(self, female_id: int) -> bool:
        """Is anything fastened TO this mount? The mirror of `is_bound` (a capped shaker)."""
        fid = int(female_id)
        return any(c.female_id == fid for c in self._bound.values())

    def is_bound(self, male_id: int) -> bool:
        """Is this part fastened to ANY mount?"""
        return int(male_id) in self._bound

    def is_attached(self, male_id: int, female_id: int) -> bool:
        """Is a row group joining these two bodies active? State truth, never a pose test:
        a part leaning on its mount is not attached."""
        data = self.data
        if data is None:
            return False
        return any(
            all(data.eq_active[row] for row in c.rows)
            for c in self._couplings_for(male_id, female_id))

    # ------------------------------------------------------------------ per-substep rule

    def row_force_n(self, coupling: _Coupling) -> float:
        """Force the coupling's rows are transmitting, N: the vector sum of each row's first
        three `efc_force` entries (the translational ones for connect and weld alike).
        Looked up afresh each call, since the efc layout is rebuilt by every `mj_step`."""
        data = self.data
        n = int(data.nefc)
        if n == 0:
            return 0.0
        is_eq = data.efc_type[:n] == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
        ids = data.efc_id[:n]
        total = np.zeros(3)
        for row in coupling.rows:
            idx = np.flatnonzero(is_eq & (ids == row))
            if idx.size >= 3:
                total += data.efc_force[idx[:3]]
        return float(np.linalg.norm(total))

    def advance(self):
        """One substep of the formation and release rules: an unbound coupling binds once
        its probe residual stays under the gate for `hold` substeps; a bound one with a
        break force releases once its row force stays over it for `break_hold` substeps."""
        if not self._couplings:
            return
        data = self.data
        if data is None:
            return
        for c in self._couplings:
            if c.lockout > 0:
                c.lockout -= 1
            # Already fastened: the release test; break_force_n = 0 skips the efc scan.
            if self._bound.get(c.male_id) is c:
                if c.break_force_n > 0.0:
                    if self.row_force_n(c) > c.break_force_n:
                        c.break_debounce += 1
                        if c.break_debounce >= c.break_hold:
                            # Set before _deactivate: it clears break_debounce, not this.
                            c.lockout = c.lockout_substeps
                            self._deactivate(c)
                    else:
                        c.break_debounce = 0
                continue
            # Sorted order is the arbitration: the first socket to bind a male wins.
            if c.male_id in self._bound:
                continue
            # A coupling that just broke must not re-form while the part sits in the gate.
            if c.lockout > 0:
                c.debounce = 0
                continue
            if c.cls == "rigid":
                male_pts = (data.xpos[c.male_id]
                            + c.rigid_pts[0] @ data.xmat[c.male_id].reshape(3, 3).T)
                female_pts = (data.xpos[c.female_id]
                              + c.rigid_pts[1] @ data.xmat[c.female_id].reshape(3, 3).T)
                residual = float(np.max(
                    np.linalg.norm(male_pts - female_pts, axis=1)))
            else:
                residual = max(
                    float(np.linalg.norm(data.site_xpos[m] - data.site_xpos[f]))
                    for m, f in c.anchor_ids)
            if residual >= c.gate_m:
                c.debounce = 0
                continue
            c.debounce += 1
            if c.debounce >= c.hold:
                self.bind(c)


class AttachPredicate(BinaryAtomicFormula):
    """obj1 (part) is FASTENED to obj2 (mount): the coupling holds after the hand leaves.
    Truth is the state of the pair's equality rows (AttachManager.is_attached), never a
    pose test, so adjacency alone does not count."""
    predicate = 'attached'

    def _evaluate(self, obj1_id, obj2_id, sub_predicate=None):
        if sub_predicate:
            raise ValueError(f"attached takes no sub-predicate, got {sub_predicate}")
        if self.backend.model is None or self.backend.data is None:
            return False
        return self.backend.attach.is_attached(obj1_id, obj2_id)

    def _sample(self, obj1_id, obj2_id, binary_state, sub_predicate=None):
        """Pose obj1 exactly mated to one of obj2's sockets and activate the coupling. The
        mount must already be placed (init atoms sample in file order); both frames are read
        through get_site_frame, since the folded AABB fields drop the authored rotation."""
        if sub_predicate:
            raise ValueError(f"attached takes no sub-predicate, got {sub_predicate}")
        if not binary_state:
            # Unattached is the compiled default; there is nothing to place.
            self.backend.attach.detach(obj1_id, obj2_id)
            return
        mujoco.mj_kinematics(self.backend.model, self.backend.data)
        body1_name = self.backend.id_to_object.get(obj1_id)
        body2_name = self.backend.id_to_object.get(obj2_id)
        couplings = self.backend.attach.couplings_between(obj1_id, obj2_id)
        if not couplings:
            raise SamplingError(
                f"attach: no coupling rows for ({body1_name}, {body2_name}) — the "
                f"assembled scene carries no attach rows for this pair (missing "
                f"attach_N site or states.attach would have raised at assembly)")
        chosen = (couplings[0] if len(couplings) == 1
                  else couplings[int(self.backend.rng.integers(0, len(couplings)))])

        rm = self.backend.region_manager
        male_frame = rm.get_site_frame(body1_name, "attach_1")
        socket_frame = rm.get_site_frame(body2_name, chosen.socket)
        if male_frame is None or socket_frame is None:
            missing = "attach_1" if male_frame is None else chosen.socket
            raise SamplingError(
                f"attach: site {missing!r} unreadable on "
                f"{body1_name if male_frame is None else body2_name!r}")
        p_site, q_site = male_frame
        p_sock, q_sock = socket_frame

        # Socket frame in world: mount pose (X_B) composed with the authored local frame.
        data = self.backend.data
        q_world = np.zeros(4)
        mujoco.mju_mulQuat(q_world, data.xquat[obj2_id], q_sock)
        p_world = np.zeros(3)
        mujoco.mju_rotVecQuat(p_world, p_sock, data.xquat[obj2_id])
        p_world += data.xpos[obj2_id]
        # Part pose that puts its attach_1 frame ON the socket frame.
        q_site_inv = np.zeros(4)
        mujoco.mju_negQuat(q_site_inv, q_site)
        quat1 = np.zeros(4)
        mujoco.mju_mulQuat(quat1, q_world, q_site_inv)
        offset = np.zeros(3)
        mujoco.mju_rotVecQuat(offset, p_site, quat1)
        pos1 = p_world - offset

        self.backend.utils.set_body_quaternion(obj1_id, quat1)
        self.backend.utils.place_body_at_position(body1_name, obj1_id, pos1)
        mujoco.mj_kinematics(self.backend.model, self.backend.data)
        self.backend.attach.bind(chosen)


register(State(
    name='attached',
    predicates={'attached': AttachPredicate},
    mechanism=AttachManager,
    attr='attach',
    configs=('attach',),
    doc='a part snaps onto a mount when brought to its socket',
))
