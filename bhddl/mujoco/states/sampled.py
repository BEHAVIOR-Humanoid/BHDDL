"""`sampled`: the :init `or` branch drawn this episode names this object."""

from bhddl.errors import SamplingError
from bhddl.logic_base import NoHold, UnaryAtomicFormula
from bhddl.mujoco.states.registry import State, register


class SampledPredicate(NoHold, UnaryAtomicFormula):
    """`(sampled X)`: the :init `or` branch drawn this episode names X. Reads
    `backend.active_instances` (see `condition_evaluation.active_instances`); an EMPTY set
    means the draw is unknown, not that nothing was drawn, and then every instance passes
    so a paired goal stays reachable in dataset-seeded replay."""

    predicate = 'sampled'

    def _evaluate(self, obj_id, sub_predicate=None):
        if sub_predicate:
            raise ValueError(f"sampled takes no sub-predicate, got {sub_predicate}")
        drawn = getattr(self.backend, "active_instances", None) or frozenset()
        if not drawn:
            return True
        return str(self.input) in drawn

    def _sample(self, obj_id, binary_state, sub_predicate=None):
        raise SamplingError(
            "`sampled` describes the draw :init has already made, so it cannot itself be "
            "sampled. It belongs in the GOAL, as the anchor of a paired branch.")


register(State(
    name='sampled',
    predicates={'sampled': SampledPredicate},
    doc='the :init draw chose this branch',
))
