"""Sealing a closed carton by running a tape gun along its seam.

Dust run backwards: the strip is a row of segments parked out of the world and moved onto the
seam as the gun's applicator passes over them; a segment's position in `model.body_pos` is
whether it has been laid. `tape_gun` on the gun names the applicator site; `tapeable` on the carton
gives the coverage a goal needs and the head's reach. Flaps must be shut for a segment to take."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from bhddl.mujoco.scene.constants import HIDDEN_Z_CUTOFF
from bhddl.mujoco.states.base import Mechanism, child_bodies
from bhddl.mujoco.states.openness import close_threshold
from bhddl.errors import SamplingError
from bhddl.logic_base import NoHold, UnaryAtomicFormula
from bhddl.mujoco.states.registry import State, register


class TapeError(RuntimeError):
    """Tape metadata or compiled geometry is unusable."""


@dataclass(frozen=True)
class ApplicatorConfig:
    """Where a tape gun lays tape down. What it looks like is in its asset."""

    site: str = "tape_head"

    @classmethod
    def from_mapping(cls, config):
        if not isinstance(config, Mapping):
            raise TapeError("tape_gun state configuration must be an object")
        site = str(config.get("site", cls.site))
        if not site:
            raise TapeError("tape_gun 'site' must be a non-empty site name")
        return cls(site=site)


@dataclass(frozen=True)
class TapeConfig:
    """How a carton's seam BEHAVES. Where the seam is, is geometry in its asset."""

    #: Fraction of the strip that has to be down for `(taped carton)`; under 1.0, the ends overhang.
    covered_threshold: float
    #: How far the head may be from a segment, across and above the seam, and still lay it.
    reach_m: float
    #: Slack past a segment's end ALONG the seam (not `reach_m`): the strip grows a segment at a time.
    along_tolerance_m: float = 0.01

    @classmethod
    def from_mapping(cls, config):
        if not isinstance(config, Mapping):
            raise TapeError("tape state configuration must be an object")
        missing = [key for key in ("covered_threshold", "reach_m") if key not in config]
        if missing:
            raise TapeError(f"tape state configuration is missing: {', '.join(missing)}")
        threshold = float(config["covered_threshold"])
        if not 0.0 < threshold <= 1.0:
            raise TapeError("tape covered_threshold must be in (0, 1]")
        reach = float(config["reach_m"])
        if reach <= 0.0:
            raise TapeError("tape reach_m must be positive")
        along = float(config.get("along_tolerance_m", 0.01))
        if along < 0.0:
            raise TapeError("tape along_tolerance_m must be non-negative")
        return cls(covered_threshold=threshold, reach_m=reach, along_tolerance_m=along)


@dataclass
class _Applicator:
    """One tape gun: its body and the applicator point in that body's frame."""

    instance: str
    body_name: str
    body_id: int
    head_local: np.ndarray


@dataclass
class _Seam:
    """One carton's strip. Positions ARE the state; nothing else records it. `home` is the
    authored pose read from `model.body_pos` at bind time, before `reset` parks the segments."""

    instance: str
    body_id: int
    segment_body_ids: np.ndarray
    home: np.ndarray                   # (n, 3) in the carton's frame
    half_length: float                 # half a segment's extent along the seam
    half_width: float                  # half the strip's width, across the seam
    seam_axis: int                     # 0 or 1, the carton-frame axis the strip runs along
    across_axis: int
    config: TapeConfig
    hinges: tuple
    closed_bar: float                  # hinge open fraction at or below which a flap is shut: `closed`'s own bar


class TapeManager(Mechanism):
    """Own the strip on every tapeable carton and the guns that lay it."""

    #: Where an unapplied segment waits, matching the asset and `SurfaceDustManager`.
    PARKED_Z = -100.0
    #: Vertical slack below a segment: a plate pressed into the cardboard, not a gun inside the box.
    BELOW_TOLERANCE_M = 0.012

    def __init__(self, backend):
        super().__init__(backend)
        self._seams: dict[str, _Seam] = {}
        self._applicators: tuple = ()
        self._home_cache: tuple = (None, {})
        #: Each seam's segment order along its own axis, for the gap fill in `advance`.
        self._ranks: dict = {}

    def _state_config(self, instance, state):
        synset = self.backend.bhddl_to_synset.get(instance)
        if synset is None:
            return None
        return self.backend.object_taxonomy.get_state_config(synset, state)

    def _segment_bodies(self, body_id):
        """The carton's `*_tape_NNN` children, in name order, one per segment."""
        import mujoco

        found = []
        for bid in child_bodies(self.model, body_id):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if "_tape_" in name:
                found.append((name, bid))
        return np.asarray([bid for _name, bid in sorted(found)], dtype=int)

    def _homes(self, segment_body_ids):
        """Authored segment positions, cached per compiled model. Read once, because `reset`
        overwrites the same array and a later read would cache the parked pose as home."""
        model, cache = self._home_cache
        if model is not self.model:
            cache = {}
            self._home_cache = (self.model, cache)
        key = tuple(int(bid) for bid in segment_body_ids)
        home = cache.get(key)
        if home is None:
            home = np.array(self.model.body_pos[segment_body_ids], dtype=float)
            if np.any(home[:, 2] < self.PARKED_Z / 2.0):
                raise TapeError(
                    "Tape segments were already parked at first bind. In the MJCF, "
                    "place each `*_tape_NNN` child body on the carton seam.")
            cache[key] = home
        return home

    def rebind(self):
        """Refresh guns and tapeable cartons after a variant switch."""
        self._ranks = {}
        if self.model is None:
            self._applicators, self._seams = (), {}
            return
        applicators = []
        seams = {}
        for instance, (body_name, body_id) in self.backend.bhddl_to_object.items():
            gun_config = self._state_config(instance, "tape_gun")
            if gun_config is not None:
                cfg = ApplicatorConfig.from_mapping(gun_config)
                info = self.backend.region_manager.get_site_info(body_name, cfg.site)
                if info is None:
                    raise TapeError(
                        f"tape_gun state for {instance!r} ({body_name}) found no {cfg.site!r} "
                        f"site on that body — this asset carries no applicator. Sites "
                        f"present: "
                        f"{sorted(self.backend.region_manager.get_all_site_names(body_name) or [])}")
                applicators.append(_Applicator(
                    instance=instance, body_name=body_name, body_id=int(body_id),
                    head_local=np.asarray(info["pos"], dtype=float)))
            seam_config = self._state_config(instance, "tapeable")
            if seam_config is None:
                continue
            config = TapeConfig.from_mapping(seam_config)
            segments = self._segment_bodies(body_id)
            if not len(segments):
                raise TapeError(
                    f"tape state for {instance!r} ({body_name}) found no `_tape_NNN` child "
                    f"bodies: its asset carries no seam strip")
            home = self._homes(segments)
            # The segments run along one carton-frame axis and are wider across it than long.
            spread = home.max(0) - home.min(0)
            seam_axis = int(np.argmax(spread[:2]))
            across_axis = 1 - seam_axis
            sizes = np.array([self.model.geom_size[int(self.model.body_geomadr[bid])]
                              for bid in segments], dtype=float)
            # Hinges say when the seam is closed; a carton with no `open` state has a one-piece lid.
            open_config = self._state_config(instance, "open")
            hinges = ()
            if isinstance(open_config, Mapping):
                hinges = self.backend.utils.get_limited_hinges(
                    body_id, open_config.get("joint_suffixes"))
                if not hinges:
                    raise TapeError(
                        f"tape state for {instance!r} ({body_name}) declares an `open` "
                        f"state but matched no flap hinges")
            seams[instance] = _Seam(
                instance=instance, body_id=int(body_id), segment_body_ids=segments,
                home=home, half_length=float(sizes[:, seam_axis].max()),
                half_width=float(sizes[:, across_axis].max()),
                seam_axis=seam_axis, across_axis=across_axis,
                config=config, hinges=tuple(hinges),
                closed_bar=close_threshold(self.backend, body_id))
        self._applicators = tuple(applicators)
        self._seams = seams

    def reset(self):
        """Park every segment and drop episode state. `advance` puts them back one by one."""
        self._ranks = {}
        for seam in self._seams.values():
            self.model.body_pos[seam.segment_body_ids, 2] = self.PARKED_Z

    def _applied(self, seam):
        """Segments already laid down. Position IS the state."""
        return self.model.body_pos[seam.segment_body_ids, 2] > self.PARKED_Z / 2.0

    def _flaps_shut(self, seam):
        """No hinges means a one-piece lid, which is shut by construction."""
        return all(self.backend.utils.hinge_open_fraction(hinge) <= seam.closed_bar
                   for hinge in seam.hinges)

    def advance(self):
        """Lay down every segment an applicator head is over, once per substep. A sphere test
        per carton gates the per-segment work."""
        if not self._applicators or not self._seams:
            return
        heads = []
        for gun in self._applicators:
            origin = np.asarray(self.data.xpos[gun.body_id], dtype=float)
            if origin[2] < HIDDEN_Z_CUTOFF:
                continue                 # an `or` branch did not choose this gun
            rot = np.asarray(self.data.xmat[gun.body_id], dtype=float).reshape(3, 3)
            heads.append(origin + rot @ gun.head_local)
        if not heads:
            return

        for seam in self._seams.values():
            unapplied = ~self._applied(seam)
            if not np.any(unapplied):
                continue
            origin = np.asarray(self.data.xpos[seam.body_id], dtype=float)
            if origin[2] < HIDDEN_Z_CUTOFF:
                continue
            config = seam.config
            rot = np.asarray(self.data.xmat[seam.body_id], dtype=float).reshape(3, 3)
            centre = seam.home.mean(0)
            span = float(np.linalg.norm(seam.home.max(0) - seam.home.min(0))) / 2.0
            reach = span + seam.half_length + seam.half_width + config.reach_m
            shut = None
            for head in heads:
                local = rot.T @ (head - origin)
                if float(np.linalg.norm(local - centre)) > reach:
                    continue
                if shut is None:
                    shut = self._flaps_shut(seam)
                if not shut:
                    break                # one answer for the carton, not per gun
                delta = seam.home - local
                hit = (
                    unapplied
                    & (np.abs(delta[:, seam.seam_axis])
                       <= seam.half_length + config.along_tolerance_m)
                    & (np.abs(delta[:, seam.across_axis])
                       <= seam.half_width + config.reach_m)
                    & (delta[:, 2] <= self.BELOW_TOLERANCE_M)
                    & (delta[:, 2] >= -config.reach_m)
                )
                if np.any(hit):
                    chosen = seam.segment_body_ids[hit]
                    self.model.body_pos[chosen] = seam.home[hit]
                    unapplied = unapplied & ~hit

            # One unbroken strip: segments between the ends of the laid run go down too, never beyond.
            applied = ~unapplied
            if np.any(applied) and not np.all(applied):
                rank = self._ranks.get(seam.instance)
                if rank is None:
                    order = np.argsort(seam.home[:, seam.seam_axis])
                    rank = np.empty(len(order), dtype=int)
                    rank[order] = np.arange(len(order))
                    self._ranks[seam.instance] = rank
                inside = rank[applied]
                fill = (rank >= inside.min()) & (rank <= inside.max()) & ~applied
                if np.any(fill):
                    self.model.body_pos[seam.segment_body_ids[fill]] = seam.home[fill]

    def covered_fraction(self, instance):
        """Share of the strip that is down, by count: the segments are equal in length."""
        seam = self._seams.get(instance)
        if seam is None or not len(seam.segment_body_ids):
            return 0.0
        return float(np.count_nonzero(self._applied(seam)) / len(seam.segment_body_ids))

    def is_taped(self, instance):
        seam = self._seams.get(instance)
        if seam is None:
            return False
        return self.covered_fraction(instance) >= seam.config.covered_threshold


class TapePredicate(NoHold, UnaryAtomicFormula):
    """This carton's seam has been sealed with tape. Reads TapeManager; coverage is derived
    from where the tape segments are, not latched. Being taped implies having been closed."""

    predicate = 'taped'

    def _evaluate(self, obj_id, sub_predicate=None):
        if sub_predicate:
            raise ValueError(f"taped takes no sub-predicate, got {sub_predicate}")
        if self.backend.model is None or self.backend.data is None:
            return False
        return self.backend.tape.is_taped(self.input)

    def _sample(self, obj_id, binary_state, sub_predicate=None):
        """Nothing to place: `(not (taped ...))` is the compiled default."""
        if binary_state:
            raise SamplingError(
                "taped cannot be sampled: a carton is sealed by the tape gun, not by "
                "placement - put `(taped ...)` in the goal, not the init")


register(State(
    name='taped',
    predicates={'taped': TapePredicate},
    mechanism=TapeManager,
    attr='tape',
    configs=('tapeable', 'tape_gun'),
    doc="a tape gun run along a shut carton's seam lays the strip",
))
