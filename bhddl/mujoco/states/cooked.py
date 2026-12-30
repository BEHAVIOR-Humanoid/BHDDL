"""Heating: a source warms what sits in its cavity; `cooked` is a threshold on the peak
temperature ever reached, so it latches. Per object one temperature, a first-order lag
toward the source (``T += (T_src - T) * heating_rate * dt``) or toward ``AMBIENT_C`` when
nothing heats it, plus its running max. WHERE heat acts is the source's ``inside_N`` site;
HOW is ``states.heat_source`` on the source (gates ``requires_inside`` / ``requires_closed``
/ ``requires_on``) and ``states.cooked`` on whatever can cook."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import math

import mujoco
import numpy as np

from bhddl.naming import AGENT_SYNSET
from bhddl.mujoco.scene.constants import HIDDEN_POS, HIDDEN_Z_CUTOFF
from bhddl.mujoco.states.base import Mechanism
from bhddl.mujoco.states.openness import close_threshold
from bhddl.logic_base import NoHold, UnaryAtomicFormula
from bhddl.mujoco.states.registry import State, register


class HeatError(RuntimeError):
    """Heat metadata is malformed."""


@dataclass(frozen=True)
class HeatSourceConfig:
    """How a source HEATS. Where it heats is its ``inside`` cavity, authored in the asset."""

    temperature: float
    heating_rate: float
    requires_inside: bool
    requires_closed: bool
    #: The source must be switched on: ANY of the `on_suffixes` hinges off its shut stop.
    requires_on: bool
    on_suffixes: tuple
    #: Switch hinge suffix per ring, IN BURNER ORDER (model order is not burner order).
    burner_suffixes: tuple
    sites: tuple
    #: Indicator lamp colours for the `lights` channel; off is black (renderers only recolour).
    on_rgb: tuple = (1.0, 0.72, 0.15)
    off_rgb: tuple = (0.0, 0.0, 0.0)
    #: Lamp size and intensity: small, so it reads as an oven lamp, not a key light.
    lamp_radius_m: float = 0.03
    lamp_intensity: float = 6000.0
    #: Name suffixes of the hinges this source spins while working (a microwave's tray).
    turntable_suffixes: tuple = ()
    #: Revolutions per minute of that tray.
    turntable_rpm: float = 5.0
    #: Name suffix of a spring-loaded lever (toaster) that latches down to switch on; "" = none.
    latch_suffix: str = ""
    #: The longest a latched run lasts, for a source with something inside that never cooks.
    latch_max_seconds: float = 30.0

    @classmethod
    def from_mapping(cls, config):
        if not isinstance(config, Mapping):
            raise HeatError("heat_source state configuration must be an object")
        sites = config.get("sites", ("inside_1",))
        if isinstance(sites, str) or not isinstance(sites, Sequence) or not sites:
            raise HeatError("heat_source 'sites' must be a non-empty list of site stems")
        try:
            temperature = float(config["temperature"])
            heating_rate = float(config["heating_rate"])
        except KeyError as exc:
            raise HeatError(f"heat_source is missing {exc.args[0]!r}") from exc
        except (TypeError, ValueError) as exc:
            raise HeatError(f"heat_source has a non-numeric value: {exc}") from exc
        if not 0.0 < heating_rate <= 1.0:
            raise HeatError(
                f"heat_source heating_rate must be in (0, 1] -- it is a FRACTION of the "
                f"remaining difference closed per second, not a slope; got {heating_rate}")
        return cls(
            temperature=temperature,
            heating_rate=heating_rate,
            requires_inside=bool(config.get("requires_inside", False)),
            requires_closed=bool(config.get("requires_closed", False)),
            requires_on=bool(config.get("requires_on", False)),
            on_suffixes=tuple(str(x) for x in config.get("on_suffixes", ())),
            burner_suffixes=tuple(str(x) for x in config.get("burner_suffixes", ())),
            sites=tuple(str(site) for site in sites),
            on_rgb=tuple(config.get("on_rgb", cls.on_rgb)),
            off_rgb=tuple(config.get("off_rgb", cls.off_rgb)),
            lamp_radius_m=float(config.get("lamp_radius_m", cls.lamp_radius_m)),
            lamp_intensity=float(config.get("lamp_intensity", cls.lamp_intensity)),
            turntable_suffixes=tuple(
                str(x) for x in config.get("turntable_suffixes", cls.turntable_suffixes)),
            turntable_rpm=float(config.get("turntable_rpm", cls.turntable_rpm)),
            latch_suffix=str(config.get("latch_suffix", cls.latch_suffix)),
            latch_max_seconds=float(config.get("latch_max_seconds", cls.latch_max_seconds)),
        )


@dataclass(frozen=True)
class _Source:
    instance: str
    body_name: str
    body_id: int
    config: HeatSourceConfig


class HeatManager(Mechanism):
    """Integrate every heatable task body's temperature once per physics substep.
    The sources are every placed instance whose synset carries a ``heat_source`` state;
    with none, ``advance`` returns on its first line."""

    #: Room temperature, degrees Celsius. iGibson's DEFAULT_TEMPERATURE.
    AMBIENT_C = 23.0
    #: Fraction of the gap to ambient closed per second when nothing is heating the object.
    DECAY_PER_S = 0.02
    #: iGibson's _DEFAULT_COOK_TEMPERATURE, overridable per synset.
    DEFAULT_COOK_C = 70.0
    #: A hinge at or under this fraction of its travel is shut; equals _OpennessPredicate's.
    CLOSED_FRACTION = 0.05
    #: Fraction of travel a lever must go down to latch, and come back up to re-arm.
    LATCH_FRACTION = 0.85
    LATCH_REARM_FRACTION = 0.3
    #: Minimum time a latched lever stays down, s (an empty toaster still visibly runs).
    LATCH_MIN_SECONDS = 1.5
    #: Servo holding the lever down, in N/m and N*s/m: stiff against the spring's 6.6 N.
    LATCH_KP = 3000.0
    LATCH_KV = 30.0
    #: How far above the hob surface a burner lamp sits, m, so it is inside the flame.
    FLAME_LIFT_M = 0.045
    #: Containment slack, m. Deliberately looser than InsidePredicate's (which insets by 5 mm):
    #: a heat region is where heat reaches, not a cavity the food has to fit in.
    INSIDE_AABB_TOL = 0.04
    INSIDE_CENTER_TOL = (0.0, 0.0, 0.04)
    #: Broad phase: slack between a body ORIGIN and a heat region, beyond its half-extent, m.
    BROAD_MARGIN_M = 0.75
    #: Velocity-servo gain on the turntable, N*m per rad/s.
    TURNTABLE_KV = 20.0

    def __init__(self, backend):
        super().__init__(backend)
        self._sources: tuple = ()
        #: body id -> [current temperature, max ever reached], C; created on first warming.
        self._temps: dict = {}
        self._last_time = None
        #: source instance -> is it warming something not yet cooked. Written by `advance`.
        self._heating: dict = {}
        #: source instance -> dof addresses of its turntable hinges. See _resolve_turntable.
        self._turntables: dict = {}
        #: source instance -> (its openness hinges, the open fraction at or below which they are shut). See _lid_shut.
        self._close_hinges: dict = {}
        self._on_hinges: dict = {}
        self._broad_radius: dict = {}
        self._burner_site_cache: dict = {}
        #: (body_id, body_name) for every body that passes _heatable's MODEL-only filter.
        self._heat_candidates: tuple = ()
        #: source instance -> (qpos address, dof address, bottom of travel). See _update_latches.
        self._latches: dict = {}
        #: source instance -> sim time the lever latched. Absent while it is up.
        self._latched_at: dict = {}
        #: source instances whose lever has to come back up before it can latch again.
        self._latch_spent: set = set()
        #: body id -> the bodies that show it cooked. See _show_cooked.
        self._cooked_parts: dict = {}


    # ------------------------------------------------------------------ discovery

    def rebind(self):
        """Rediscover the sources in the CURRENT model. Called on every variant rebind."""
        self._sources = ()
        self._temps = {}
        self._last_time = None
        self._heating = {}
        self._close_hinges = {}
        self._on_hinges = {}
        self._burner_hinges = {}
        self._broad_radius = {}
        self._burner_site_cache = {}
        self._heat_candidates = ()
        if self.model is None:
            return
        found = []
        for instance, (body_name, body_id) in self.backend.bhddl_to_object.items():
            config = self.backend.get_state_config(body_id, "heat_source")
            if config is None:
                continue
            found.append(_Source(instance, body_name, int(body_id),
                                 HeatSourceConfig.from_mapping(config)))
        self._sources = tuple(found)
        # Everything that depends only on the model and taxonomy is resolved here, once.
        self._turntables = {s.instance: self._resolve_turntable(s) for s in found}
        self._close_hinges = {s.instance: self._resolve_close_hinges(s) for s in found}
        self._on_hinges = {s.instance: self._resolve_on_hinges(s) for s in found}
        self._burner_hinges = {s.instance: self._resolve_burner_hinges(s) for s in found}
        self._broad_radius = {s.instance: self._resolve_broad_radius(s) for s in found}
        self._heat_candidates = self._resolve_heat_candidates()
        self._cooked_parts = self._resolve_cooked_parts()
        self._latches = {s.instance: self._resolve_latch(s) for s in found
                         if s.config.latch_suffix}

    def _resolve_broad_radius(self, source):
        """This source's heat regions as (local centre, half-extent + BROAD_MARGIN_M) pairs."""
        rm = self.backend.region_manager
        out = []
        for site in source.config.sites:
            info = rm.get_site_info(source.body_name, site)
            if info is None:
                raise HeatError(
                    f"heat_source for {source.instance!r} ({source.body_name}) names site "
                    f"{site!r}, which the asset does not have; sites present: "
                    f"{sorted(rm.get_all_site_names(source.body_name))}")
            pos = np.asarray(info["pos"], dtype=float)
            size = np.asarray(info["size"], dtype=float)
            out.append((pos, float(np.linalg.norm(size)) + self.BROAD_MARGIN_M))
        return tuple(out)

    def _resolve_turntable(self, source):
        """dof addresses of this source's tray hinges, in model order. Not via
        `get_limited_hinges`: a tray is an unlimited hinge."""
        if not source.config.turntable_suffixes:
            return ()
        model = self.model
        bodies = set(self.backend.utils._body_ids_for_subtree(source.body_id))
        out = []
        for joint in range(model.njnt):
            if int(model.jnt_bodyid[joint]) not in bodies:
                continue
            if int(model.jnt_type[joint]) != mujoco.mjtJoint.mjJNT_HINGE:
                continue
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint) or ""
            if any(name.endswith(x) for x in source.config.turntable_suffixes):
                out.append(int(model.jnt_dofadr[joint]))
        return tuple(out)

    def reset(self):
        """Forget every temperature and max, release the levers, hide the cooked parts."""
        self._temps = {}
        self._last_time = None
        self._heating = {}
        if self.data is not None:
            for _qpos, dof, _bottom in self._latches.values():
                self.data.qfrc_applied[dof] = 0.0
            for dofs in self._turntables.values():
                for dof in dofs:
                    self.data.qfrc_applied[dof] = 0.0   # the tray servo's last torque would act on the next episode
        self._latched_at = {}
        self._latch_spent = set()
        if self.model is not None:
            for part in self._cooked_parts.values():
                self.model.body_pos[part] = HIDDEN_POS

    # ------------------------------------------------------------------ gates

    def _resolve_close_hinges(self, source):
        """(the source's openness hinges in model order, their shut bar). Model + taxonomy only, so cached."""
        config = self.backend.get_state_config(source.body_id, "close")
        suffixes = (config or {}).get("joint_suffixes") if isinstance(config, Mapping) else None
        hinges = tuple(self.backend.utils.get_limited_hinges(source.body_id, suffixes))
        return hinges, close_threshold(self.backend, source.body_id)

    def _resolve_on_hinges(self, source):
        """The source's switch hinges, in model order. Model + taxonomy only, so cached."""
        return tuple(self.backend.utils.get_limited_hinges(
            source.body_id, source.config.on_suffixes or None))

    def _resolve_burner_hinges(self, source):
        """One hinge per ring, in `burner_suffixes` order (not model order), None where a
        knob is missing."""
        out = []
        for suffix in source.config.burner_suffixes:
            got = self.backend.utils.get_limited_hinges(source.body_id, (suffix,))
            out.append(got[0] if got else None)
        return tuple(out)

    def burner_levels(self, instance):
        """How far each ring's knob is turned, 0..1, in burner order."""
        hinges = self._burner_hinges.get(instance, ())
        return tuple(0.0 if h is None else
                     float(self.backend.utils.hinge_open_fraction(h)) for h in hinges)

    def burners(self) -> dict:
        """`{body name: [lit, ...]}` in burner order for every source that declares rings;
        empty when none does."""
        out = {}
        for source in self._sources:
            if not source.config.burner_suffixes:
                continue
            levels = self.burner_levels(source.instance)
            out[source.body_name] = [bool(v > self.CLOSED_FRACTION) for v in levels]
        return out

    def _is_on(self, source):
        """At least one switch hinge is off its shut stop (or the lever is latched). A
        source with no switch hinges is OFF, the opposite default from `_is_closed`."""
        if source.config.latch_suffix:
            return source.instance in self._latched_at
        hinges = self._on_hinges.get(source.instance, ())
        if not hinges:
            return False
        return any(self.backend.utils.hinge_open_fraction(h) > self.CLOSED_FRACTION
                   for h in hinges)

    def _resolve_latch(self, source):
        """(qpos address, dof address, bottom of travel) of the source's lever."""
        model = self.model
        for joint in range(model.njnt):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint) or ""
            if name.startswith(source.body_name) and name.endswith(source.config.latch_suffix):
                return (int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint]),
                        float(model.jnt_range[joint][0]))
        raise HeatError(f"{source.body_name} has no joint ending {source.config.latch_suffix!r}")

    def _update_latches(self, now):
        """Latch a lever pushed to the bottom, hold it with a `qfrc_applied` servo, and zero
        the servo when the work is done or `latch_max_seconds` is up."""
        for source in self._sources:
            latch = self._latches.get(source.instance)
            if latch is None:
                continue
            qpos, dof, bottom = latch
            position = float(self.data.qpos[qpos])
            started = self._latched_at.get(source.instance)
            if started is None:
                if position > bottom * self.LATCH_REARM_FRACTION:
                    self._latch_spent.discard(source.instance)
                elif (position <= bottom * self.LATCH_FRACTION
                      and source.instance not in self._latch_spent):
                    self._latched_at[source.instance] = now
                continue
            elapsed = now - started
            done = elapsed >= self.LATCH_MIN_SECONDS and not self._heating.get(source.instance)
            if done or elapsed >= source.config.latch_max_seconds:
                del self._latched_at[source.instance]
                self._latch_spent.add(source.instance)
                self.data.qfrc_applied[dof] = 0.0
                continue
            self.data.qfrc_applied[dof] = (self.LATCH_KP * (bottom - position)
                                           - self.LATCH_KV * float(self.data.qvel[dof]))

    def is_running(self, body_id):
        """Is this source switched on right now? For `toggled_on`."""
        for source in self._sources:
            if source.body_id == int(body_id):
                return self._is_on(source)
        return False

    def _resolve_cooked_parts(self):
        """body id -> bodies in its tree whose names hold `cooked.done_part`, moved onto it
        when it is cooked."""
        parts = {}
        model = self.model
        for _instance, (body_name, body_id) in self.backend.bhddl_to_object.items():
            config = self.backend.get_state_config(body_id, "cooked")
            marker = config.get("done_part") if isinstance(config, Mapping) else None
            if not marker:
                continue
            found = [child for child in range(model.nbody)
                     if int(model.body_rootid[child]) == int(model.body_rootid[body_id])
                     and str(marker) in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, child) or "")]
            if not found:
                raise HeatError(f"{body_name} has no body named with {marker!r}")
            parts[int(body_id)] = np.array(found, dtype=int)
        return parts

    def _show_cooked(self):
        """Move each cooked object's browned copies onto it (a pose write, so it replays)."""
        for body_id, part in self._cooked_parts.items():
            if self.model.body_pos[part[0]][2] < HIDDEN_Z_CUTOFF and self.is_cooked(body_id):
                self.model.body_pos[part] = (0.0, 0.0, 0.0)

    def _is_closed(self, source):
        """Every openness hinge of the source is at its shut end (the `closed` predicate's own
        bar for this asset); with none, it counts as shut."""
        hinges, bar = self._close_hinges.get(source.instance, ((), 0.0))
        if not hinges:
            return True
        return all(self.backend.utils.hinge_open_fraction(hinge) <= bar for hinge in hinges)

    def _contains(self, source, body_name, body_id):
        rm = self.backend.region_manager
        data = self.data
        return any(
            rm.site_contains_body(
                source.body_name, site,
                data.xpos[source.body_id], data.xquat[source.body_id],
                body_name, data.xpos[body_id], data.xquat[body_id],
                aabb_tol=self.INSIDE_AABB_TOL, center_tol=self.INSIDE_CENTER_TOL)
            for site in source.config.sites)

    def _resolve_heat_candidates(self):
        """`_heatable`'s model-only half: non-agent task bodies that are free (a free joint,
        or a flex root whose vertices carry the dofs), in bhddl_to_object order."""
        model = self.model
        out = []
        for instance, (body_name, body_id) in self.backend.bhddl_to_object.items():
            if self.backend.bhddl_to_synset.get(instance) == AGENT_SYNSET:
                continue
            if self.backend.utils.flex_of_body(body_id) < 0:
                if int(model.body_jntnum[body_id]) != 1:
                    continue
                joint = int(model.body_jntadr[body_id])
                if int(model.jnt_type[joint]) != mujoco.mjtJoint.mjJNT_FREE:
                    continue
            out.append((int(body_id), body_name))
        return tuple(out)

    def _near_region(self, source, xpos):
        """Broad phase: is world point `xpos` within reach of one of `source`'s heat regions?"""
        regions = self._broad_radius.get(source.instance, ())
        if not regions:
            return True                   # no region resolved: let `_contains` decide
        origin = self.data.xpos[source.body_id]
        rot = self.data.xmat[source.body_id].reshape(3, 3)
        for local, reach in regions:
            delta = xpos - (origin + rot @ local)
            if float(delta @ delta) <= reach * reach:
                return True
        return False

    def _heatable(self):
        """Free task bodies that could be in a cavity, as (body_id, body_name): the candidates
        minus whatever is parked below `HIDDEN_Z_CUTOFF`."""
        xpos = self.data.xpos
        return [(body_id, body_name) for body_id, body_name in self._heat_candidates
                if float(xpos[body_id][2]) >= HIDDEN_Z_CUTOFF]

    # ------------------------------------------------------------------ integration

    def advance(self):
        """One substep of heat transfer. Cheap and first-order; see the module docstring."""
        if not self._sources or self.model is None or self.data is None:
            return
        now = float(self.data.time)
        if self._last_time is None:
            self._last_time = now
            return
        dt = now - self._last_time
        self._last_time = now
        if dt <= 0.0:
            return

        self._update_latches(now)
        active = [s for s in self._sources
                  if (not s.config.requires_closed or self._is_closed(s))
                  and (not s.config.requires_on or self._is_on(s))]
        # Recomputed each substep so the lamp goes off on the tick the heating stops.
        heating = {s.instance: False for s in self._sources}
        data = self.data
        for body_id, body_name in self._heatable():
            source = None
            for candidate in active:
                if not self._near_region(candidate, data.xpos[body_id]):
                    continue
                if candidate.config.requires_inside and not self._contains(
                        candidate, body_name, body_id):
                    continue
                source = candidate
                break

            if source is not None and not self.is_cooked(body_id):
                # "Still working on something": a cooked meal no longer lights the lamp.
                heating[source.instance] = True

            state = self._temps.get(body_id)
            if source is None and state is None:
                continue                      # never warmed, nothing warming it
            temperature = self.AMBIENT_C if state is None else state[0]
            if source is not None:
                temperature += ((source.config.temperature - temperature)
                                * source.config.heating_rate * dt)
            else:
                temperature += (self.AMBIENT_C - temperature) * self.DECAY_PER_S * dt
            if state is None:
                self._temps[body_id] = [temperature, temperature]
            else:
                state[0] = temperature
                if temperature > state[1]:
                    state[1] = temperature

        self._heating = heating
        self._spin(heating, dt)
        self._show_cooked()

    def _spin(self, heating, dt):
        """Velocity-servo each working source's tray to `turntable_rpm` through `qfrc_applied`
        (so the meal rides with it); write zero when it stops, since that array persists."""
        omega = self.data.qvel
        force = self.data.qfrc_applied
        for source in self._sources:
            dofs = self._turntables.get(source.instance) or ()
            if not dofs:
                continue
            target = (source.config.turntable_rpm * 2.0 * math.pi / 60.0
                      if heating.get(source.instance) else 0.0)
            for dof in dofs:
                force[dof] = (self.TURNTABLE_KV * (target - float(omega[dof]))
                              if target else 0.0)

    # ------------------------------------------------------------------ lights

    def _burner_sites(self, source):
        """Ring centres in the source body's frame, from its `burner_N` sites, or ()."""
        key = source.instance
        got = self._burner_site_cache.get(key)
        if got is None:
            out = []
            for i in range(1, len(source.config.burner_suffixes) + 1):
                info = self.backend.region_manager.get_site_info(
                    source.body_name, f"burner_{i}")
                if info is None:
                    out = []
                    break
                out.append(np.asarray(info["pos"], dtype=float))
            got = tuple(out)
            self._burner_site_cache[key] = got
        return got

    def lights(self) -> dict:
        """Indicator lamps, {name: {type, pos, color, ...}}, as ScanManager.lights: one per
        ring where `burner_N` sites exist, else one at the first cavity site, lit while the
        source is working (a hob: while any ring knob is on)."""
        if self.model is None or self.data is None:
            return {}
        out = {}
        for source in self._sources:
            site = source.config.sites[0] if source.config.sites else None
            if site is None:
                continue
            info = self.backend.region_manager.get_site_info(source.body_name, site)
            if info is None:
                continue
            local = np.asarray(info["pos"], dtype=float)
            cfg = source.config
            rot0 = self.data.xmat[source.body_id].reshape(3, 3)
            org0 = np.asarray(self.data.xpos[source.body_id], dtype=float)
            # One lamp per ring when the asset carries `burner_N` sites.
            rings = self._burner_sites(source)
            if rings:
                levels = self.burner_levels(source.instance)
                for i, ring_local in enumerate(rings):
                    lit = i < len(levels) and levels[i] > self.CLOSED_FRACTION
                    q = np.asarray(ring_local, dtype=float).copy()
                    q[2] += self.FLAME_LIFT_M
                    out[f"heat:{source.body_name}:{i}"] = {
                        "type": "sphere",
                        "pos": [float(v) for v in (org0 + rot0 @ q)],
                        "color": list(cfg.on_rgb if lit else cfg.off_rgb),
                        "radius": float(cfg.lamp_radius_m),
                        "intensity": float(cfg.lamp_intensity),
                        "normalize": True,
                        "emitter_visible": False,
                    }
                continue
            if cfg.burner_suffixes:
                # A hob without ring sites: one lamp, lit by the ring knobs (the same gate as
                # `burners()`), placed on the bottom face of the region, which is the hob.
                on = any(v > self.CLOSED_FRACTION
                         for v in self.burner_levels(source.instance))
                local = local.copy()
                local[2] -= float(np.asarray(info["size"], dtype=float)[2])
                local[2] += self.FLAME_LIFT_M
            else:
                on = bool(self._heating.get(source.instance, False))
            rot = self.data.xmat[source.body_id].reshape(3, 3)
            pos = np.asarray(self.data.xpos[source.body_id], dtype=float) + rot @ local
            out[f"heat:{source.body_name}"] = {
                "type": "sphere",
                "pos": [float(v) for v in pos],
                "color": list(cfg.on_rgb if on else cfg.off_rgb),
                "radius": float(cfg.lamp_radius_m),
                "intensity": float(cfg.lamp_intensity),
                "normalize": True,
                "emitter_visible": False,
            }
        return out

    # ------------------------------------------------------------------ queries

    def cook_threshold(self, body_id):
        config = self.backend.get_state_config(int(body_id), "cooked")
        if isinstance(config, Mapping) and "cook_temperature" in config:
            return float(config["cook_temperature"])
        return self.DEFAULT_COOK_C

    def temperature(self, body_id):
        state = self._temps.get(int(body_id))
        return state[0] if state else self.AMBIENT_C

    def max_temperature(self, body_id):
        state = self._temps.get(int(body_id))
        return state[1] if state else self.AMBIENT_C

    def is_cooked(self, body_id):
        return self.max_temperature(body_id) >= self.cook_threshold(body_id)

    def precook(self, body_id):
        """Start the episode already cooked, for an :init that says so: raises the MAX to the
        cook threshold and leaves the current temperature alone (cooked and cold)."""
        body_id = int(body_id)
        target = self.cook_threshold(body_id)
        state = self._temps.get(body_id)
        if state is None:
            self._temps[body_id] = [self.AMBIENT_C, target]
        else:
            state[1] = max(state[1], target)


class CookedPredicate(NoHold, UnaryAtomicFormula):
    """This object's peak temperature has passed its cook point. Reads HeatManager, which
    integrates heat once per physics substep; computes nothing itself."""

    predicate = 'cooked'

    def _evaluate(self, obj_id, sub_predicate=None):
        if sub_predicate:
            raise ValueError(f"cooked takes no sub-predicate, got {sub_predicate}")
        if self.backend.model is None or self.backend.data is None:
            return False
        return self.backend.heat.is_cooked(obj_id)

    def _sample(self, obj_id, binary_state, sub_predicate=None):
        """`(cooked X)` in :init starts X already cooked; the negative is the default, a no-op."""
        if sub_predicate:
            raise ValueError(f"cooked takes no sub-predicate, got {sub_predicate}")
        if binary_state:
            self.backend.heat.precook(obj_id)


register(State(
    name='cooked',
    predicates={'cooked': CookedPredicate},
    mechanism=HeatManager,
    attr='heat',
    configs=('heat_source', 'cooked'),
    doc='food heats while a lit source reaches it; cooked past its threshold',
))
