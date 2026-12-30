from bhddl.condition_evaluation import compile_state
from bhddl.config import get_definition_filename
from bhddl.parsing import (
    parse_domain,
    parse_problem,
)
from bhddl.validation import validate_problem


class Conditions(object):
    """A parsed and checked problem: its objects, :init and :goal.

    Raises ParseError for a malformed file and ValidationError for a well-formed one that names
    an unknown predicate, an undeclared object, a type outside the taxonomy, a wrong argument
    count or an unknown sub-predicate; the message names the file and the offending expression.
    """

    def __init__(self, activity, definition, simulator_name, predefined_problem=None):
        self.activity = activity
        self.definition = definition
        domain_name, _requirements, _types, _actions, predicates = parse_domain(simulator_name)
        self._lines = {}
        __, self.objects, self.init_conditions, self.goal_conditions = parse_problem(
            self.activity, self.definition, domain_name, predefined_problem=predefined_problem,
            lines=self._lines,
        )
        where = (get_definition_filename(activity, definition) if predefined_problem is None
                 else f"<{activity} problem {definition}>")
        self._where = where
        self._predicates = predicates
        self.validate()

    def validate(self):
        """Recheck this definition after editing it in memory."""
        validate_problem(self._where, self._predicates, self.objects,
                         self.init_conditions, self.goal_conditions, lines=self._lines)

    @property
    def scene(self):
        from bhddl.catalog import scene_for
        return scene_for(self.activity)

    @property
    def goal(self):
        return self.goal_conditions


######## API ########


#: :init atoms the scene consumes (room, lighting rig, texture pool); they place nothing, so
#: the evaluator never compiles them.
SCENE_ONLY_PREDICATES = ("inroom", "lighting", "textures")


def get_initial_conditions(conds, backend, scope):
    if conds.init_conditions and conds.init_conditions[0]:
        return compile_state(
            [cond for cond in conds.init_conditions if cond[0] not in SCENE_ONLY_PREDICATES],
            backend,
            scope=scope,
            object_map=conds.objects,
        )


def get_goal_conditions(conds, backend, scope):
    if conds.goal_conditions and conds.goal_conditions[0]:
        return compile_state(
            conds.goal_conditions, backend, scope=scope, object_map=conds.objects
        )
