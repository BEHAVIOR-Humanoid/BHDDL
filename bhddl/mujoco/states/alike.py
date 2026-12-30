"""`alike`: two instances of an abstract synset resolved to the same concrete object."""

from bhddl.logic_base import BinaryAtomicFormula
from bhddl.mujoco.states.registry import State, register


class AlikePredicate(BinaryAtomicFormula):
    """obj1 and obj2 resolve to the same concrete leaf of an abstract synset: one draw shared
    by several slots. The tie is applied at assembly time (VariantSwitch), before any init
    sampler runs, so `_sample` is a no-op and `_evaluate` checks the binding's synset map.
    Write the atoms at the top level of :init, outside any `or`."""

    predicate = 'alike'

    def _evaluate(self, obj1_id, obj2_id, sub_predicate=None):
        if sub_predicate:
            raise ValueError(f"alike takes no sub-predicate, got {sub_predicate}")
        a = self.backend.id_to_synset.get(obj1_id)
        b = self.backend.id_to_synset.get(obj2_id)
        return a is not None and a == b

    def _sample(self, obj1_id, obj2_id, binary_state, sub_predicate=None):
        """Nothing to place: the variant chooser already applied this before sampling
        began (scene._linked_slots -> VariantSwitch._enforce_links)."""
        return


register(State(
    name='alike',
    predicates={'alike': AlikePredicate},
    doc='two slots show the same variant (a recorded draw)',
))
