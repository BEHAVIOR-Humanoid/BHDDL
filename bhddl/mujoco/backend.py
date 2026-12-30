"""MuJoCo backend: predicate implementations for BHDDL evaluation and sampling."""

import mujoco
from bhddl.backend_abc import BHDDLBackend
from bhddl.errors import SamplingError   # re-exported; part of this module's public API
from bhddl.mujoco.regions import RegionManager
from bhddl.mujoco.states import registry as _registry   # importing the package registers every state
from bhddl.mujoco.geometry import MuJoCoUtils
from bhddl.mujoco.scene.constants import HIDDEN_Z_CUTOFF
from bhddl.utils import OBJECT_TAXONOMY
from bhddl.mujoco.states.upright import (  # noqa: F401  re-exported; this module is their public home
    STAND_AXIS_QUAT,
    UP_AXIS_AT_IDENTITY,
    identity_up_axis,
    stand_up_correction,
)
from bhddl.mujoco.states.onfloor import (  # noqa: F401  re-exported; this module is their public home
    standable_levels,
    floor_under,
    OnFloorPredicate,
)
from bhddl.mujoco.states.ontop import (  # noqa: F401  re-exported; this module is their public home
    OntopPredicate,
)
from bhddl.mujoco.states.inside import (  # noqa: F401  re-exported; this module is their public home
    InsidePredicate,
)
from bhddl.mujoco.states.grasped import (  # noqa: F401  re-exported; this module is their public home
    GrabPredicate,
    PickupFromPredicate,
    ReleasePredicate,
)
from bhddl.mujoco.states.nextto import (  # noqa: F401  re-exported; this module is their public home
    NextToPredicate,
    InFrontPredicate,
    BehindPredicate,
    OnLeftPredicate,
    OnRightPredicate,
)
from bhddl.mujoco.states.under import (  # noqa: F401  re-exported; this module is their public home
    UnderPredicate,
)
from bhddl.mujoco.states.openness import (  # noqa: F401  re-exported; this module is their public home
    OpenPredicate,
    ClosePredicate,
)
from bhddl.mujoco.states.dusty import (  # noqa: F401  re-exported; this module is their public home
    DustyPredicate,
)
from bhddl.mujoco.states.cooked import (  # noqa: F401  re-exported; this module is their public home
    CookedPredicate,
)
from bhddl.mujoco.states.absent import (  # noqa: F401  re-exported; this module is their public home
    AbsentPredicate,
)
from bhddl.mujoco.states.scanned import (  # noqa: F401  re-exported; this module is their public home
    ScanPredicate,
)
from bhddl.mujoco.states.alike import (  # noqa: F401  re-exported; this module is their public home
    AlikePredicate,
)
from bhddl.mujoco.states.toward import (  # noqa: F401  re-exported; this module is their public home
    TowardPredicate,
)
from bhddl.mujoco.states.upright import (  # noqa: F401  re-exported; this module is their public home
    UprightPredicate,
)
from bhddl.mujoco.states.attached import (  # noqa: F401  re-exported; this module is their public home
    AttachPredicate,
)
from bhddl.mujoco.states.sampled import (  # noqa: F401  re-exported; this module is their public home
    SampledPredicate,
)
from bhddl.mujoco.states.flipped import (  # noqa: F401  re-exported; this module is their public home
    FlippedPredicate,
)
from bhddl.mujoco.states.shaken import (  # noqa: F401  re-exported; this module is their public home
    ShakenPredicate,
)
from bhddl.mujoco.states.sliced import (  # noqa: F401  re-exported; this module is their public home
    SlicedPredicate,
)
from bhddl.mujoco.states.squeezed import (  # noqa: F401  re-exported; this module is their public home
    SqueezedPredicate,
)
from bhddl.mujoco.states.toggled_on import (  # noqa: F401  re-exported; this module is their public home
    ToggledOnPredicate,
)
from bhddl.mujoco.states.vacuumed import (  # noqa: F401  re-exported; this module is their public home
    VacuumedPredicate,
)
from bhddl.mujoco.states.taped import (  # noqa: F401  re-exported; this module is their public home
    TapePredicate,
)
from bhddl.mujoco.states.filled import (  # noqa: F401  re-exported; this module is their public home
    FilledPredicate,
)

#: Public names; the predicate classes and ground helpers are re-exported from bhddl.mujoco.states.*.
__all__ = [
    "MuJoCoBHDDLBackend",
    "SUPPORTED_PREDICATES",
    "MECHANISMS",
    "MECHANISM_REBIND_ORDER",
    "MECHANISM_RESET_ORDER",
    "MECHANISM_ADVANCE_ORDER",
    "SamplingError",
    "STAND_AXIS_QUAT",
    "UP_AXIS_AT_IDENTITY",
    "identity_up_axis",
    "stand_up_correction",
    "standable_levels",
    "floor_under",
    "OnFloorPredicate",
    "OntopPredicate",
    "InsidePredicate",
    "GrabPredicate",
    "NextToPredicate",
    "InFrontPredicate",
    "BehindPredicate",
    "OnLeftPredicate",
    "OnRightPredicate",
    "UnderPredicate",
    "PickupFromPredicate",
    "ReleasePredicate",
    "OpenPredicate",
    "ClosePredicate",
    "DustyPredicate",
    "CookedPredicate",
    "AbsentPredicate",
    "ScanPredicate",
    "AlikePredicate",
    "TowardPredicate",
    "UprightPredicate",
    "AttachPredicate",
    "SampledPredicate",
    "FlippedPredicate",
    "ShakenPredicate",
    "SlicedPredicate",
    "SqueezedPredicate",
    "ToggledOnPredicate",
    "VacuumedPredicate",
    "TapePredicate",
    "FilledPredicate",
]


#: The mechanism managers a backend owns, as (attribute, class), from the state registry.
MECHANISMS = _registry.mechanisms()
#: Mechanisms rebind, reset and advance in registration order (`bhddl.mujoco.states.__init__`);
#: `State.after` names the cross-reads that order honours. weigh has no advance.
MECHANISM_REBIND_ORDER = MECHANISM_RESET_ORDER = _registry.mechanism_order()
MECHANISM_ADVANCE_ORDER = _registry.mechanism_order(advancing_only=True)


class MuJoCoBHDDLBackend(BHDDLBackend):
    """Predicate evaluation and sampling against a compiled MuJoCo scene.

    model/data/xml_string are borrowed from the owning task object; see bhddl.mujoco.task."""

    # G1 fingertip bodies used by grab/pickupfrom/release proximity checks.
    G1_FINGER_BODY_NAMES = frozenset({
        "left_hand_thumb_2_link", "left_hand_middle_1_link", "left_hand_index_1_link",
        "right_hand_thumb_2_link", "right_hand_middle_1_link", "right_hand_index_1_link",
    })

    def __init__(self, task_ref=None, bhddl_to_object=None, id_to_synset=None,
                 bhddl_to_synset=None, object_taxonomy=None):
        self._task_ref = task_ref
        self.object_taxonomy = (
            object_taxonomy if object_taxonomy is not None else OBJECT_TAXONOMY
        )
        self._rng = None   # numpy Generator threaded in for sampling; see the rng property
        self._finger_body_ids = None   # built once from THIS model; see finger_body_ids
        self.current_tick = 0   # sim-tick clock for predicate holds; set by TaskEvaluator.evaluate

        # Reverse mapping: body_id -> body_name (refreshed when bhddl_to_object changes after randomize)
        self.id_to_object = {}
        self.id_to_synset = {}
        self.bhddl_to_object = {}
        self.bhddl_to_synset = {}
        self.rebind_objects(bhddl_to_object, id_to_synset, bhddl_to_synset)
        self.utils = MuJoCoUtils(self)
        self.region_manager = RegionManager(
            xml_string=task_ref.xml_string if task_ref else None
        )
        #: BHDDL instances the drawn `or` branches name; empty means "not sampled", never "nothing".
        self.active_instances = frozenset()
        #: body id -> body id of what a placement predicate PUT it on (a ray cannot tell, once stacked).
        self.placed_on = {}
        self.placed_on_surface = {}
        for name, cls in MECHANISMS:
            setattr(self, name, cls(self))
        # Constructors only allocate; the one binding pass runs here, in dependency order,
        # so a backend is complete as built (a driver need not call rebind first).
        for name in MECHANISM_REBIND_ORDER:
            getattr(self, name).rebind()

    @property
    def rng(self):
        """The numpy Generator predicate _sample methods draw from; set by
        TaskEvaluator.sample_initial_conditions. Raises if a sampler runs without one."""
        if self._rng is None:
            raise SamplingError(
                "predicate sampling requires an rng; none was set "
                "(TaskEvaluator.sample_initial_conditions must set backend.rng first)")
        return self._rng

    @rng.setter
    def rng(self, value):
        self._rng = value

    @property
    def finger_body_ids(self):
        """Body ids of the G1 fingertips in THIS model, built once. Instance-scoped (not a
        class cache) so two backends over different compiled models can't reuse stale ids."""
        if self._finger_body_ids is None:
            model = self.model
            self._finger_body_ids = {
                i for i in range(model.nbody)
                if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) in self.G1_FINGER_BODY_NAMES
            }
        return self._finger_body_ids

    def _update_id_to_object(self, bhddl_to_object):
        """Refresh body_id -> body_name from current bhddl_to_object (e.g. after randomize)."""
        self.rebind_objects(
            bhddl_to_object, self.id_to_synset, self.bhddl_to_synset
        )

    def rebind_objects(
        self, bhddl_to_object, id_to_synset=None, bhddl_to_synset=None
    ):
        """Refresh runtime body-name and concrete-synset mappings."""
        self.id_to_object.clear()
        self.bhddl_to_object = dict(bhddl_to_object or {})
        if bhddl_to_object is not None:
            for _, (body_name, body_id) in bhddl_to_object.items():
                self.id_to_object[body_id] = body_name
        self.id_to_synset = dict(id_to_synset or {})
        self.bhddl_to_synset = dict(bhddl_to_synset or {})
        # __init__ calls this before the managers exist and binds them itself afterwards.
        for name in MECHANISM_REBIND_ORDER:
            manager = getattr(self, name, None)
            if manager is not None:
                manager.rebind()

    def get_state_config(self, body_id, state):
        """Return hierarchy configuration for a body's supported state."""
        synset = self.id_to_synset.get(int(body_id))
        if synset is None:
            return None
        return self.object_taxonomy.get_state_config(synset, state)

    def describe(self, body_id):
        """What this body can do: {"body", "synset", "states": {state key: its parameters},
        "mechanisms": [backend attrs that act on it]}. The one place to ask what an object is."""
        body_id = int(body_id)
        synset = self.id_to_synset.get(body_id)
        states = self.object_taxonomy.get_states(synset) if synset else {}
        return {
            "body": self.id_to_object.get(body_id),
            "synset": synset,
            "states": states,
            "mechanisms": [s.attr for s in _registry.STATES.values()
                           if s.mechanism is not None and any(k in states for k in s.configs)],
        }

    @property
    def mechanisms(self):
        """{backend attr: manager}, in driving order."""
        return {name: getattr(self, name) for name in MECHANISM_REBIND_ORDER}

    @property
    def model(self):
        return self._task_ref.model if self._task_ref else None

    @property
    def data(self):
        return self._task_ref.data if self._task_ref else None

    @property
    def xml_string(self):
        return self._task_ref.xml_string if self._task_ref else None

    def get_predicate_class(self, predicate_name):
        return SUPPORTED_PREDICATES[predicate_name]

    def parked_key(self, obj_ids):
        """Which of `obj_ids` are parked out of play, or None if none is. A parked body stays
        below HIDDEN_Z_CUTOFF all episode, so a POSE_ONLY predicate over it can reuse its answer."""
        data = self.data
        if data is None:
            return None
        key = tuple(i for i in obj_ids
                    if i >= 0 and float(data.xpos[i][2]) < HIDDEN_Z_CUTOFF)
        return key or None

#: Predicate name in a task file -> its class, from the state registry. `get_predicate_class` is the only reader.
SUPPORTED_PREDICATES = _registry.predicates()
_registry.check_vocabulary()
