"""An upright vacuum cleaner: a trigger under the handle, suction at the nozzle while it is held.

The trigger is a sprung slide joint (`trigger_suffix`): the vacuum runs once it is pulled past
PRESS_FRACTION of its travel and stops once released under RELEASE_FRACTION. While on, any
`targets` body with a part inside `intake_site` (read from `data.site_xpos`, so it follows the
hinged nozzle) is parked out of the world until reset. `toggled_on` and `vacuumed` read it."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

import mujoco

from bhddl.mujoco.states.robot_vacuum import Parker
from bhddl.mujoco.scene.constants import HIDDEN_Z_CUTOFF
from bhddl.mujoco.states.base import Mechanism
from bhddl.errors import SamplingError
from bhddl.logic_base import BinaryAtomicFormula, NoHold
from bhddl.mujoco.states.registry import State, register


class VacuumError(RuntimeError):
    """Vacuum metadata is unusable."""


@dataclass(frozen=True)
class VacuumConfig:
    """What the vacuum takes in, the trigger that runs it and where it sucks."""

    #: Synsets it can take in.
    targets: tuple
    trigger_suffix: str
    intake_site: str

    @classmethod
    def from_mapping(cls, config):
        if not isinstance(config, Mapping):
            raise VacuumError("vacuum state configuration must be an object")
        missing = [k for k in ("targets", "trigger_suffix", "intake_site") if k not in config]
        if missing:
            raise VacuumError(f"vacuum configuration is missing: {', '.join(missing)}")
        targets = config["targets"]
        if isinstance(targets, str):
            targets = [targets]
        return cls(targets=tuple(str(t) for t in targets),
                   trigger_suffix=str(config["trigger_suffix"]),
                   intake_site=str(config["intake_site"]))


@dataclass
class _Vacuum:
    body_id: int
    config: VacuumConfig
    #: (qpos address, travel) of the trigger's slide.
    trigger: tuple
    site_id: int
    target_body_ids: frozenset = frozenset()
    on: bool = False
    taken: set = field(default_factory=set)


class VacuumManager(Mechanism):
    """Own whether each upright vacuum is running and what it has taken in."""

    #: Fraction of the trigger's travel past which the vacuum runs.
    PRESS_FRACTION = 0.6
    #: Fraction below which it stops; the gap keeps a finger resting at the edge from chattering.
    RELEASE_FRACTION = 0.3

    def __init__(self, backend):
        super().__init__(backend)
        self._vacuums: dict[int, _Vacuum] = {}
        self._parker = Parker(backend)
        #: Target root -> the vacuum that took it in.
        self._taken_by: dict[int, int] = {}

    def rebind(self):
        """Refresh the vacuums after a variant switch."""
        if self.model is None:
            self._vacuums = {}
            return
        found = {}
        for instance, (body_name, body_id) in self.backend.bhddl_to_object.items():
            synset = self.backend.bhddl_to_synset.get(instance)
            if synset is None:
                continue
            raw = self.backend.object_taxonomy.get_state_config(synset, "vacuum")
            if raw is None:
                continue
            config = VacuumConfig.from_mapping(raw)
            trigger = self._slide(body_id, body_name, config.trigger_suffix)
            if trigger is None:
                raise VacuumError(f"vacuum {instance!r} ({body_name}) has no joint ending "
                                  f"{config.trigger_suffix!r}")
            qadr, joint = trigger
            travel = float(self.model.jnt_range[joint][1] - self.model.jnt_range[joint][0])
            found[int(body_id)] = _Vacuum(
                body_id=int(body_id), config=config, trigger=(qadr, travel),
                site_id=self._site(body_name, config.intake_site),
                target_body_ids=frozenset(
                    int(bid) for other, (_n, bid) in self.backend.bhddl_to_object.items()
                    if self.backend.bhddl_to_synset.get(other) in config.targets))
        self._vacuums = found

    def _slide(self, body_id, body_name, suffix):
        """(qpos address, joint id) of the vacuum's joint ending `suffix`."""
        model = self.model
        for joint in range(model.njnt):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint) or ""
            if (int(model.body_rootid[model.jnt_bodyid[joint]]) == int(body_id)
                    and name.startswith(body_name) and name.endswith(suffix)):
                return int(model.jnt_qposadr[joint]), joint
        return None

    def _site(self, body_name, site_name):
        for candidate in (f"{body_name}_{site_name}", site_name):
            site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, candidate)
            if site >= 0:
                return int(site)
        raise VacuumError(f"vacuum {body_name} declares intake site {site_name!r}, which is not "
                          f"in the compiled model. Author the site on the asset.")

    def reset(self):
        """Off, nothing taken in, and every parked thing back in the world."""
        self._parker.restore()
        self._taken_by.clear()
        for state in self._vacuums.values():
            state.on = False
            state.taken = set()

    def is_on(self, body_id):
        """Whether this vacuum is running: its trigger is held. For `toggled_on`."""
        state = self._vacuums.get(int(body_id))
        return bool(state is not None and state.on)

    def took_in(self, target_id, body_id):
        """Whether vacuum `body_id` has taken `target_id` in. For `vacuumed`."""
        return self._taken_by.get(int(target_id)) == int(body_id)

    def advance(self):
        if not self._vacuums:
            return
        data = self.data
        for state in self._vacuums.values():
            if float(data.xpos[state.body_id][2]) < HIDDEN_Z_CUTOFF:
                continue                 # an `or` branch did not choose this one
            qadr, travel = state.trigger
            pulled = float(data.qpos[qadr]) / travel if travel > 0.0 else 0.0
            if pulled > self.PRESS_FRACTION:
                state.on = True
            elif pulled < self.RELEASE_FRACTION:
                state.on = False
            if state.on:
                self._suck(state)

    def _suck(self, state):
        """Take in each target with a part inside the intake box, in the box's live frame."""
        model, data = self.model, self.data
        centre = np.asarray(data.site_xpos[state.site_id], dtype=float)
        frame = np.asarray(data.site_xmat[state.site_id], dtype=float).reshape(3, 3)
        half = np.asarray(model.site_size[state.site_id], dtype=float)
        for root in state.target_body_ids:
            if root in self._taken_by:
                continue
            parts = np.flatnonzero(np.asarray(model.body_rootid) == root)
            # A flex's mocap root stays where it was placed; only its moving parts reach the nozzle.
            moving = parts[np.asarray(model.body_mocapid)[parts] < 0]
            if moving.size:
                parts = moving
            local = (np.asarray(data.xpos[parts], dtype=float) - centre) @ frame
            if (np.abs(local) <= half).all(axis=1).any():
                self._parker.park(int(root))
                self._taken_by[int(root)] = state.body_id
                state.taken.add(int(root))


class VacuumedPredicate(NoHold, BinaryAtomicFormula):
    """vacuumed(obj, vacuum): this vacuum has taken obj in, either through a handheld's
    intake (VacuumManager) or by a robot vacuum driving into it (RobotVacuumManager).
    Both managers latch, so no hold delay here."""

    predicate = 'vacuumed'

    def _evaluate(self, obj1_id, obj2_id, sub_predicate=None):
        if sub_predicate:
            raise ValueError(f"vacuumed takes no sub-predicate, got {sub_predicate}")
        return (self.backend.vacuum.took_in(obj1_id, obj2_id)
                or self.backend.robot_vacuum.took_in(obj1_id, obj2_id))

    def _sample(self, obj1_id, obj2_id, binary_state, sub_predicate=None):
        if binary_state:
            raise SamplingError(
                "vacuumed cannot be sampled: it is a history, not a pose -- put "
                "`(vacuumed ...)` in the goal, not the init")


register(State(
    name='vacuumed',
    predicates={'vacuumed': VacuumedPredicate},
    mechanism=VacuumManager,
    attr='vacuum',
    configs=('vacuum',),
    doc='a hand vacuum, switched on, takes in debris at its nozzle',
))
