"""`toggled_on`: a heat source or vacuum is switched on right now."""

from bhddl.errors import SamplingError
from bhddl.logic_base import UnaryAtomicFormula
from bhddl.mujoco.states.registry import State, register


class ToggledOnPredicate(UnaryAtomicFormula):
    """This heat source or vacuum is switched on right now. Reads HeatManager and
    VacuumManager, so the goal and the machine agree on what counts as on."""

    predicate = 'toggled_on'

    def _evaluate(self, obj_id, sub_predicate=None):
        if sub_predicate:
            raise ValueError(f"toggled_on takes no sub-predicate, got {sub_predicate}")
        if self.backend.model is None or self.backend.data is None:
            return False
        return self.backend.heat.is_running(obj_id) or self.backend.vacuum.is_on(obj_id)

    def _sample(self, obj_id, binary_state, sub_predicate=None):
        if binary_state:
            raise SamplingError(
                "toggled_on cannot be sampled: a source is switched on during the episode - "
                "put `(toggled_on ...)` in the goal, not the init")


register(State(
    name='toggled_on',
    predicates={'toggled_on': ToggledOnPredicate},
    doc='an appliance is running',
))
