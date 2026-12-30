from abc import abstractmethod, ABCMeta

from bhddl.utils import UncontrolledCategoryError

# Sim ticks (not wall-clock) a predicate must stay True before evaluate() does; 0.2 s at 50 Hz.
PREDICATE_HOLD_TICKS = 10


class Expression(metaclass=ABCMeta):
    def __init__(self, scope, backend, body, object_map):
        self.children = []
        self.child_values = []
        self.body = body
        self.scope = scope
        self.backend = backend
        self.object_map = object_map

    @abstractmethod
    def evaluate(self):
        pass

    def sample(self, binary_state):
        """Place the scene so this holds (or fails to). Only `and`/`or`/`not` and the atomic
        predicates can; the quantifiers and `seq`/`imply` are for :goal."""
        raise NotImplementedError(
            f"{type(self).__name__} cannot be sampled: it may only appear in :goal, not :init")

    def is_vacuous(self):
        """Would this be satisfied WITHOUT the robot doing anything, because the objects it
        names are not in play this episode? Only `absent` and the pure logic nodes over it
        can be vacuous; `not` deliberately does not propagate. Sequence.mark_live asks."""
        return False


class AtomicFormula(Expression):
    def __init__(self, scope, backend, body, object_map):
        super().__init__(scope, backend, body, object_map)
        # Sim tick at which _evaluate first returned True in the current streak; None while False.
        self._first_true_tick = None
        # (parked_key, raw) from the last evaluate that found an object parked; see POSE_ONLY.
        self._parked = None

    HOLD_TICKS = PREDICATE_HOLD_TICKS

    def _resolve_name(self, name):
        """A parameter label -> the object name it is bound to; an object name stays itself."""
        try:
            bound = self.scope[name]
        except KeyError:
            raise UncontrolledCategoryError(
                f"predicate '{self.predicate}' names '{name}', which is neither a declared "
                f"object nor a variable bound by an enclosing quantifier") from None
        return bound if isinstance(bound, str) else name

    #: True for a predicate computed only from body poses; its answer over a parked object is reused (see _raw).
    POSE_ONLY = False

    def _raw(self, obj_ids, compute):
        """compute(), or its answer from the last evaluate if the same objects are parked."""
        key = self.backend.parked_key(obj_ids) if self.POSE_ONLY else None
        if key is None:
            self._parked = None
            return compute()
        if self._parked is None or self._parked[0] != key:
            self._parked = (key, compute())
        return self._parked[1]

    def reset_episode(self):
        """Forget the hold streak and the parked-answer cache; the tick clock restarts with the episode."""
        self._first_true_tick = None
        self._parked = None

    def _apply_hold(self, raw):
        """Gate raw _evaluate() by this predicate's HOLD_TICKS on the sim-tick clock."""
        if not raw:
            self._first_true_tick = None
            return False
        now = self.backend.current_tick
        if self._first_true_tick is None:
            self._first_true_tick = now
        return (now - self._first_true_tick) >= self.HOLD_TICKS


class NoHold:
    """Mixed into a predicate whose raw answer cannot flicker -- a recorded draw, a cut that
    cannot be undone, a temperature that only rises, a position rather than a contact --
    so the HOLD_TICKS debounce would only add dead time. Must come first in the bases."""

    def _apply_hold(self, raw):
        return bool(raw)


class BinaryAtomicFormula(AtomicFormula):
    predicate = None
    sub_predicate = None
    sites = ()

    def __init__(self, scope, backend, body, object_map):
        super().__init__(scope, backend, body, object_map)
        assert len(body) == 2, 'Param list should have 2 args'
        self.input1, self.input2 = [inp.strip('?') for inp in body]
        self.scope = scope
        self.input1 = self._resolve_name(self.input1)
        self.input2 = self._resolve_name(self.input2)


    @abstractmethod
    def _evaluate(self, obj1, obj2, sub_predicate=None):
        pass

    def evaluate(self):
        if self.scope[self.input1] is None or self.scope[self.input2] is None:
            raise ValueError(
                f"predicate '{self.predicate}': {self.input1} and/or {self.input2} not mapped "
                f"to simulator objects in scope (a binding/rebind bug — Binding.build should "
                f"have raised earlier)")
        obj1, obj2 = self.scope[self.input1], self.scope[self.input2]
        raw = self._raw((obj1, obj2),
                        lambda: self._evaluate(obj1, obj2, sub_predicate=self.sub_predicate))
        return self._apply_hold(raw)

    @abstractmethod
    def _sample(self, obj1, obj2, binary_state, sub_predicate=None):
        pass

    def sample(self, binary_state):
        if self.scope[self.input1] is None or self.scope[self.input2] is None:
            raise ValueError(
                f"predicate '{self.predicate}': {self.input1} and/or {self.input2} not mapped "
                f"to simulator objects in scope (a binding/rebind bug)")
        return self._sample(self.scope[self.input1], self.scope[self.input2], binary_state, sub_predicate=self.sub_predicate)


class UnaryAtomicFormula(AtomicFormula):
    predicate = None
    sub_predicate = None
    sites = ()

    def __init__(self, scope, backend, body, object_map):
        super().__init__(scope, backend, body, object_map)
        assert len(body) == 1, 'Param list should have 1 arg'
        self.input = body[0].strip('?')
        self.scope = scope
        self.input = self._resolve_name(self.input)


    @abstractmethod
    def _evaluate(self, obj, sub_predicate=None):
        pass

    def evaluate(self):
        if self.scope[self.input] is None:
            raise ValueError(
                f"predicate '{self.predicate}': {self.input} not mapped to a simulator object "
                f"in scope (a binding/rebind bug — Binding.build should have raised earlier)")
        obj = self.scope[self.input]
        raw = self._raw((obj,), lambda: self._evaluate(obj, sub_predicate=self.sub_predicate))
        return self._apply_hold(raw)

    @abstractmethod
    def _sample(self, obj, binary_state, sub_predicate=None):
        pass

    def sample(self, binary_state):
        if self.scope[self.input] is None:
            raise ValueError(
                f"predicate '{self.predicate}': {self.input} not mapped to a simulator object "
                f"in scope (a binding/rebind bug)")
        return self._sample(self.scope[self.input], binary_state, sub_predicate=self.sub_predicate)

