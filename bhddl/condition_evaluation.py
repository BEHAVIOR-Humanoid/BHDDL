from collections import ChainMap

import numpy as np

from bhddl.logic_base import AtomicFormula, Expression
from bhddl.utils import UnsupportedPredicateError

#################### RECURSIVE PREDICATES ####################

# -JUNCTIONS


class Conjunction(Expression):
    """True if ALL child conditions are satisfied (BHDDL `and`)."""

    def __init__(self, scope, backend, body, object_map):
        super().__init__(scope, backend, body, object_map)

        # Pass scope by reference so body IDs stay current after randomize/find_id_mapping
        child_predicates = [
            _instantiate_predicate(scope, backend, subexpression, object_map)
            for subexpression in body
        ]
        self.children.extend(child_predicates)


    def is_vacuous(self):
        return all(child.is_vacuous() for child in self.children)

    def evaluate(self):
        self.child_values = [child.evaluate() for child in self.children]
        assert all([val is not None for val in self.child_values]), "child_values has NoneTypes"
        return all(self.child_values)

    def sample(self, binary_state):
        """Apply every child (BHDDL `and` in :init) in file order; a later clause refines
        what an earlier one placed, so constraint predicates come after placements."""
        for child in self.children:
            child.sample(binary_state)


class Disjunction(Expression):
    """True if ANY child condition is satisfied (BHDDL `or`)."""

    def __init__(self, scope, backend, body, object_map):
        super().__init__(scope, backend, body, object_map)

        # body = [[predicate1], [predicate2], ..., [predicateN]]
        # Pass scope by reference so body IDs stay current after randomize/find_id_mapping
        child_predicates = [
            _instantiate_predicate(scope, backend, subexpression, object_map)
            for subexpression in body
        ]
        self.children.extend(child_predicates)
        self.sampled_index = None


    def is_vacuous(self):
        return any(child.is_vacuous() for child in self.children)

    def evaluate(self):
        self.child_values = [child.evaluate() for child in self.children]
        assert all([val is not None for val in self.child_values]), "child_values has NoneTypes"
        return any(self.child_values)

    def sample(self, binary_state):
        """Apply ONE branch drawn with the backend's seeded rng (BHDDL `or` in :init).
        Every branch must place the SAME objects: one a branch omits keeps its qpos0."""
        index = int(self.backend.rng.integers(0, len(self.children)))
        self.sampled_index = index
        self.children[index].sample(binary_state)


class Sequence(Expression):
    """Ordered stages: true once all stages complete in order; progress is sticky (BHDDL `seq`)."""

    def __init__(self, scope, backend, body, object_map):
        super().__init__(scope, backend, body, object_map)
        # Pass scope by reference so body IDs stay current after randomize/find_id_mapping
        child_predicates = [
            _instantiate_predicate(scope, backend, subexpression, object_map)
            for subexpression in body
        ]
        self.children.extend(child_predicates)
        self._prev_child_values = None
        #: Indices of the children that are real steps this episode; None until mark_live.
        self._live = None

    @property
    def live_children(self):
        """The children that are real steps THIS episode, in order: a step made vacuous by
        `(or (absent obj_k) <work>)` is not counted. Before mark_live every child counts."""
        if self._live is None:
            # Not marked yet (env never reset): every child is the only answer available.
            return list(self.children)
        return [self.children[i] for i in self._live]

    def mark_live(self):
        """Decide which children are real steps THIS episode. Call AFTER the layout is
        sampled and BEFORE anything reads `stage`, `progress` or the labels. Side-effect
        free: only `absent` predicates are evaluated (see Expression.is_vacuous)."""
        self._live = tuple(i for i, c in enumerate(self.children) if not c.is_vacuous())

    def evaluate(self):
        # Only evaluate up to the next unfinished stage
        if self._prev_child_values is None:
            self._prev_child_values = [False] * len(self.children)
            if self._live is None:
                self.mark_live()          # fallback for callers that never went through reset

        prev_stage = next((i for i, v in enumerate(self._prev_child_values) if not v), len(self._prev_child_values))

        # Completed stages are sticky in _prev_child_values; only the frontier is re-evaluated.
        self.child_values = []
        for i, child in enumerate(self.children):
            if i == prev_stage:
                self.child_values.append(child.evaluate())
            else:
                self.child_values.append(False)

        # Advance if the current unfinished stage is now True
        if prev_stage < len(self.child_values) and self.child_values[prev_stage]:
            self._prev_child_values[prev_stage] = True

        done = next((i for i, v in enumerate(self._prev_child_values) if not v),
                    len(self._prev_child_values))
        # Count only LIVE children below the frontier; an empty tuple is a real answer.
        live = self._live if self._live is not None else tuple(range(len(self.children)))
        self.stages_completed = sum(1 for i in live if i < done)
        return all(self._prev_child_values)


# QUANTIFIERS
class Universal(Expression):
    """True if the predicate holds for ALL objects of a category (BHDDL `forall`)."""

    def __init__(self, scope, backend, body, object_map):
        super().__init__(scope, backend, body, object_map)
        iterable, subexpression = body
        param_label, __, category = iterable
        param_label = param_label.strip("?")
        assert __ == "-", "Middle was not a hyphen"
        for obj_name, obj in scope.items():
            if obj_name in object_map[category]:
                new_scope = ChainMap({}, scope)
                new_scope[param_label] = obj_name
                self.children.append(
                    _instantiate_predicate(new_scope, backend, subexpression, object_map)
                )


    def evaluate(self):
        self.child_values = [child.evaluate() for child in self.children]
        assert all([val is not None for val in self.child_values]), "child_values has NoneTypes"
        return all(self.child_values)


class Existential(Expression):
    """True if the predicate holds for AT LEAST ONE object of a category (BHDDL `exists`)."""

    def __init__(self, scope, backend, body, object_map):
        super().__init__(scope, backend, body, object_map)
        iterable, subexpression = body
        param_label, __, category = iterable
        param_label = param_label.strip("?")
        assert __ == "-", "Middle was not a hyphen"
        for obj_name, obj in scope.items():
            if obj_name in object_map[category]:
                new_scope = ChainMap({}, scope)
                new_scope[param_label] = obj_name
                # body = [["param_label", "-", "category"], [predicate]]
                self.children.append(
                    _instantiate_predicate(new_scope, backend, subexpression, object_map)
                )


    def evaluate(self):
        self.child_values = [child.evaluate() for child in self.children]
        assert all([val is not None for val in self.child_values]), "child_values has NoneTypes"
        return any(self.child_values)


class NQuantifier(Expression):
    """True if EXACTLY N objects of a category satisfy the predicate (BHDDL `forn`)."""

    def __init__(self, scope, backend, body, object_map):
        super().__init__(scope, backend, body, object_map)

        N, iterable, subexpression = body
        self.N = _count(N)
        param_label, __, category = iterable
        param_label = param_label.strip("?")
        assert __ == "-", "Middle was not a hyphen"
        for obj_name, obj in scope.items():
            if obj_name in object_map[category]:
                new_scope = ChainMap({}, scope)
                new_scope[param_label] = obj_name
                self.children.append(
                    _instantiate_predicate(new_scope, backend, subexpression, object_map)
                )


    def evaluate(self):
        self.child_values = [child.evaluate() for child in self.children]
        assert all([val is not None for val in self.child_values]), "child_values has NoneTypes"
        return sum(self.child_values) == self.N


class ForPairs(Expression):
    """Match each left object to a distinct right object. Exclude self-edges."""

    def __init__(self, scope, backend, body, object_map):
        super().__init__(scope, backend, body, object_map)
        left, right, expr = body
        xs, ys = object_map[left[2]], object_map[right[2]]
        self.N = len(xs)
        self._shape = (len(xs), len(ys))
        self._edges = []
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                if x == y:
                    continue
                bindings = {left[0].lstrip("?"): x, right[0].lstrip("?"): y}
                self._edges.append((i, j))
                self.children.append(_instantiate_predicate(
                    ChainMap(bindings, scope), backend, expr, object_map))

    def evaluate(self):
        from scipy.optimize import linear_sum_assignment
        # A flat tree keeps traversal, live labels and episode resets consistent.
        self.child_values = [child.evaluate() for child in self.children]
        valid = np.zeros(self._shape, dtype=np.int8)
        for edge, value in zip(self._edges, self.child_values):
            valid[edge] = value
        matching = linear_sum_assignment(valid, maximize=True)
        return int(valid[matching].sum()) >= self.N


class ForNPairs(ForPairs):
    """Require at least N disjoint pairs across the two roles."""

    def __init__(self, scope, backend, body, object_map):
        super().__init__(scope, backend, body[1:], object_map)
        self.N = _count(body[0])


# NEGATION
class Negation(Expression):
    """True if the child condition is NOT satisfied (BHDDL `not`)."""

    def __init__(self, scope, backend, body, object_map):
        super().__init__(scope, backend, body, object_map)

        # body = [[predicate]]
        subexpression = body[0]
        self.children.append(
            _instantiate_predicate(scope, backend, subexpression, object_map)
        )
        assert len(self.children) == 1, "More than one child."


    def evaluate(self):
        self.child_values = [child.evaluate() for child in self.children]
        assert len(self.child_values) == 1, "More than one child value"
        assert all([val is not None for val in self.child_values]), "child_values has NoneTypes"
        return not self.child_values[0]

    def sample(self, binary_state):
        """Sample the child with the opposite truth value for `not` in :init."""
        return self.children[0].sample(binary_state=not binary_state)


# IMPLICATION
class Implication(Expression):
    """True if the antecedent is False OR the consequent is True (BHDDL `imply`)."""

    def __init__(self, scope, backend, body, object_map):
        super().__init__(scope, backend, body, object_map)

        # body = [[antecedent], [consequent]]
        antecedent, consequent = body
        self.children.append(
            _instantiate_predicate(scope, backend, antecedent, object_map)
        )
        self.children.append(
            _instantiate_predicate(scope, backend, consequent, object_map)
        )


    def evaluate(self):
        self.child_values = [child.evaluate() for child in self.children]
        assert all([val is not None for val in self.child_values]), "child_values has NoneTypes"
        ante, cons = self.child_values
        return (not ante) or cons


# HEAD


class HEAD(Expression):
    """Top-level wrapper for a single compiled BHDDL condition; tracks satisfaction and ground options."""

    def __init__(self, scope, backend, body, object_map):
        super().__init__(scope, backend, body, object_map)

        self.children.append(
            _instantiate_predicate(scope, backend, body, object_map)
        )

        self.terms = [term.lstrip("?") for term in list(flatten_list(self.body))]


    def evaluate(self):
        self.child_values = [child.evaluate() for child in self.children]
        assert len(self.child_values) == 1, "More than one child value"
        self.currently_satisfied = self.child_values[0]
        return self.currently_satisfied


#################### CHECKING ####################


def _count(token):
    """Parse the count for `forn` or `fornpairs` as `(N)` or `N`."""
    return int(token[0] if isinstance(token, list) else token)


def create_scope(object_terms):
    """Build an empty scope mapping every BHDDL object instance name to None."""
    scope = {}
    for object_cat in object_terms:
        for object_inst in object_terms[object_cat]:
            scope[object_inst] = None
    return scope


def compile_state(parsed_state, backend, scope=None, object_map=None):
    """Compile a list of parsed BHDDL conditions into HEAD expression objects."""
    compiled_state = []
    for parsed_condition in parsed_state:
        scope = scope if scope is not None else {}
        compiled_state.append(HEAD(scope, backend, parsed_condition, object_map))
    return compiled_state

def reset_sequences(compiled_state):
    """Reset every Sequence's sticky state and every predicate's hold streak for a new episode.

    A hold streak is measured on the caller's tick clock, which restarts with the episode;
    a streak left over from the last episode would otherwise read as thousands of ticks of
    back-dated truth (or, started late, as a stage that cannot complete until the clock
    catches up with it).
    """
    if compiled_state is None:
        return
    for condition in compiled_state:
        _reset_sequences_recursive(condition)

def _reset_sequences_recursive(expr):
    """Recursively walk the expression tree and reset all Sequence and predicate nodes."""
    if isinstance(expr, Sequence):
        expr._prev_child_values = None
        expr.stages_completed = 0
        expr._live = None
    elif isinstance(expr, AtomicFormula):
        expr.reset_episode()
    for c in getattr(expr, 'children', []):
        if isinstance(c, list):
            for sub in c:
                _reset_sequences_recursive(sub)
        else:
            _reset_sequences_recursive(c)

def mark_live_steps(compiled_state):
    """Mark the live steps of every Sequence in a compiled goal. See Sequence.mark_live."""
    for condition in compiled_state or []:
        _mark_live_recursive(condition)


def _mark_live_recursive(expr):
    if isinstance(expr, Sequence):
        expr.mark_live()
    for c in getattr(expr, 'children', []):
        if isinstance(c, list):
            for sub in c:
                _mark_live_recursive(sub)
        else:
            _mark_live_recursive(c)


def _find_sequence(expr):
    """Return the first Sequence node found in the expression tree, or None."""
    if isinstance(expr, Sequence):
        return expr
    for c in expr.children:
        seq = _find_sequence(c)
        if seq is not None:
            return seq
    return None

_NO_SEQUENCE_YET = object()


def _get_sequence_cached(expr):
    """Return the first Sequence in expr, cached on the node (None too: a compiled tree is fixed)."""
    cached = getattr(expr, "_cached_sequence", _NO_SEQUENCE_YET)
    if cached is not _NO_SEQUENCE_YET:
        return cached
    seq = _find_sequence(expr)
    expr._cached_sequence = seq
    return seq

def evaluate_state(compiled_state):
    """Evaluate all compiled conditions; return (all_satisfied: bool, results: dict)."""
    results = {"satisfied": [], "unsatisfied": [], "stage": 0, "progress": 0.0}
    for i, compiled_condition in enumerate(compiled_state):
        if compiled_condition.evaluate():
            results["satisfied"].append(i)
        else:
            results["unsatisfied"].append(i)

        seq = _get_sequence_cached(compiled_condition)
        if seq is not None:
            live = len(seq.live_children)
            results["stage"] = seq.stages_completed
            results["progress"] = seq.stages_completed / live if live else 0.0

    return not bool(results["unsatisfied"]), results


#################### UTIL ######################


def flatten_list(li):
    """Recursively flatten a nested list into a flat generator."""
    for elem in li:
        if isinstance(elem, list):
            yield from flatten_list(elem)
        else:
            yield elem


#################### TOKEN MAPPING ####################

def _instantiate_predicate(scope, backend, subexpression, object_map):
    """
    Instantiate a predicate from a parsed subexpression, handling sub-predicates.
    """
    predicate_name = subexpression[0]
    predicate_args = subexpression[1:]

    sub_predicates = None
    if predicate_name not in TOKEN_MAPPING:
        if predicate_args and isinstance(predicate_args[0], list):
            sub_predicates = predicate_args[0]
            predicate_args = predicate_args[1:]

    predicate_class = _get_predicate(predicate_name, backend)
    predicate_instance = predicate_class(scope, backend, predicate_args, object_map)

    if sub_predicates is not None:
        predicate_instance.sub_predicate = sub_predicates
    else:
        predicate_instance.sub_predicate = None

    return predicate_instance


TOKEN_MAPPING = {
    # BHDDL
    "forall": Universal,
    "exists": Existential,
    "and": Conjunction,
    "or": Disjunction,
    "seq": Sequence,
    "not": Negation,
    "imply": Implication,
    # BHDDL extensions
    "forn": NQuantifier,
    "forpairs": ForPairs,
    "fornpairs": ForNPairs,
}


def _get_predicate(token, backend):
    """Resolve a BHDDL token string to its Expression or predicate class."""
    if token in TOKEN_MAPPING:
        return TOKEN_MAPPING[token]
    else:
        try:
            return backend.get_predicate_class(token)
        except KeyError as e:
            raise UnsupportedPredicateError(e)


def active_instances(conditions) -> frozenset:
    """BHDDL instance names mentioned by the :init branches actually drawn this episode:
    descend the sampled branch at every `or`, all branches of everything else. Returns an
    empty set when nothing has been sampled, which callers must read as "unknown"."""
    out = set()

    def visit(node):
        if node is None:
            return
        if isinstance(node, Disjunction):
            if node.sampled_index is None:
                return
            visit(node.children[node.sampled_index])
            return
        for attr in ("input", "input1", "input2"):
            name = getattr(node, attr, None)
            if isinstance(name, str):
                out.add(name)
        for child in getattr(node, "children", ()) or ():
            if isinstance(child, list):
                for c in child:
                    visit(c)
            else:
                visit(child)

    for condition in conditions or ():
        visit(condition)
    return frozenset(out)


# ----------------------------------------------------------------------------
# Human-readable labels for a goal's steps
# ----------------------------------------------------------------------------

#: How many branches of a compound step to spell out before summarising the rest.
STEP_LABEL_BRANCHES = 3

STEP_CONNECTIVES = {
    "Disjunction": ("any", " | "),
    "Existential": ("any", " | "),
    "Conjunction": ("all", " & "),
    "Universal": ("all", " & "),
}


def describe_condition(node) -> str:
    """A one-line label for one goal step. Compound steps are summarised, never flattened."""
    predicate = getattr(node, "predicate", None)
    if predicate is not None:                    # a predicate is a leaf: do not descend
        args = [a for a in (getattr(node, "input1", None),
                            getattr(node, "input2", None),
                            getattr(node, "input", None)) if a]
        sub = getattr(node, "sub_predicate", None)
        return (f"{predicate}{'(' + ' '.join(sub) + ')' if sub else ''} "
                f"{' '.join(str(a) for a in args)}").strip()

    children = [c for ch in getattr(node, "children", [])
                for c in (ch if isinstance(ch, list) else [ch])]
    # `sampled` is a branch selector, not work: drop it when the conjunction says more.
    if len(children) > 1:
        rest = [c for c in children if getattr(c, "predicate", None) != "sampled"]
        if rest:
            children = rest
    kind = type(node).__name__
    if not children:
        return kind.lower()
    if kind == "Negation":
        return f"not {describe_condition(children[0])}"
    opener, joiner = STEP_CONNECTIVES.get(kind, (kind.lower(), " & "))
    shown = [describe_condition(c) for c in children[:STEP_LABEL_BRANCHES]]
    hidden = len(children) - len(shown)
    if hidden > 0:
        shown.append(f"\u2026 +{hidden}")
    return f"{opener}({joiner.join(shown)})"


def goal_step_labels(conditions) -> list:
    """One label per sub-goal of the task's `(seq ...)`, in order. A step is a DIRECT CHILD
    of the sequence, whatever shape it has, so the count matches `stage` (see
    `evaluate_state`). Read off the compiled tree, not the .bhddl text."""
    conditions = conditions or []
    sequence = next((s for s in (_get_sequence_cached(c) for c in conditions) if s), None)
    if sequence is not None:
        return [describe_condition(child) for child in sequence.live_children]
    # No `seq`: an unordered goal has no stages, so label the top-level conjuncts.
    return [describe_condition(child)
            for cond in conditions
            for child in (getattr(cond, "children", None) or [cond])]

