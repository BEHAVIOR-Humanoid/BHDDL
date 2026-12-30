"""Checks a parsed problem against the domain, the object taxonomy and the predicate
vocabulary before anything is compiled, so a mistake in a .bhddl file is reported as
"<file>: in :init: (ontop mug.n.01_2 table.n.01_1): object mug.n.01_2 is not declared in
:objects" instead of failing somewhere inside the simulator."""

import json
import re

from bhddl.config import PREDICATE_HIERARCHY_PATH
from bhddl.errors import ValidationError

#: Connectives a sampler exists for (anything in :init must be placeable).
INIT_CONNECTIVES = frozenset({"and", "or", "not"})
#: Connectives the goal evaluator understands.
GOAL_CONNECTIVES = INIT_CONNECTIVES | {"seq", "imply", "forall", "exists", "forn", "forpairs", "fornpairs"}
#: Domain parameters named like this must be bound to a declared object (or a quantified variable).
OBJECT_PARAM_PREFIX = "?obj"
#: Room annotations that the parser ignores in :init.
IGNORED_INIT_PREDICATES = frozenset({"inroom"})


def validate_problem(where, domain_predicates, objects, init, goal, taxonomy=None, *, lines=None):
    """Raise ValidationError on the first problem found; return None when the problem is sound.

    `where` names the file in messages; `domain_predicates` is parse_domain's {name: {param: type}};
    `objects`, `init`, `goal` are parse_problem's; `taxonomy` defaults to the package's ObjectTaxonomy.
    """
    if taxonomy is None:
        from bhddl.utils import OBJECT_TAXONOMY
        taxonomy = OBJECT_TAXONOMY
    checker = _Checker(where, domain_predicates, objects, taxonomy, _sub_predicate_vocabulary())
    checker.lines = lines or {}
    checker.check_objects()
    if not init:
        raise ValidationError(f"{where}: :init is empty")
    if not goal:
        raise ValidationError(f"{where}: :goal is empty")
    for expr in init:
        if isinstance(expr, list) and expr and expr[0] in IGNORED_INIT_PREDICATES:
            continue
        checker.check_expression(expr, ":init", INIT_CONNECTIVES, bound=frozenset())
    for expr in goal:
        checker.check_expression(expr, ":goal", GOAL_CONNECTIVES, bound=frozenset())


def _sub_predicate_vocabulary():
    """{predicate: frozenset(sub-predicate names)} from predicate_hierarchy.json."""
    with open(PREDICATE_HIERARCHY_PATH) as fh:
        tree = json.load(fh)
    out = {}

    def walk(node):
        children = node.get("children", [])
        if "predicate_type" in node:          # a predicate; its children are its sub-predicates
            out[node["name"]] = frozenset(child["name"] for child in children)
            return
        for child in children:                # the root and its unary/binary groups
            walk(child)

    walk(tree)
    return out


def render(expr):
    """An expression back as .bhddl text, for messages."""
    if isinstance(expr, list):
        return "(" + " ".join(render(e) for e in expr) + ")"
    return str(expr)


class _Checker:
    def __init__(self, where, domain_predicates, objects, taxonomy, sub_vocabulary):
        self.where = where
        self.predicates = domain_predicates
        self.objects = objects
        self.taxonomy = taxonomy
        self.sub_vocabulary = sub_vocabulary
        self.instances = {name for names in objects.values() for name in names}

    def fail(self, section, expr, reason):
        line = self.lines.get(id(expr))
        where = f"{self.where}:{line}" if line else self.where
        head = f"{where}: in {section}"
        if expr is not None:
            head += f": {render(expr)}"
        raise ValidationError(f"{head}: {reason}")

    # ------------------------------------------------------------------ :objects
    def check_objects(self):
        if not self.objects:
            raise ValidationError(f"{self.where}: :objects is empty")
        seen = {}
        for type_name, names in self.objects.items():
            if not self.taxonomy.is_valid_class(type_name):
                self.fail(":objects", None, f"type {type_name} is not a synset of the object taxonomy")
            for name in names:
                if name in seen and seen[name] != type_name:
                    self.fail(":objects", None, f"object {name} is declared as both {seen[name]} and {type_name}")
                seen[name] = type_name
                if not re.fullmatch(re.escape(type_name) + r"_\d+", name):
                    self.fail(":objects", None,
                              f"object {name} must be named <type>_<k>, here {type_name}_1, {type_name}_2, ...")

    # ------------------------------------------------------------------ expressions
    def check_expression(self, expr, section, connectives, bound):
        if not isinstance(expr, list) or not expr:
            self.fail(section, expr, "expected a parenthesised expression")
        head = expr[0]
        if not isinstance(head, str):
            self.fail(section, expr, "an expression must start with a predicate or connective name")
        if head in GOAL_CONNECTIVES:
            if head not in connectives:
                self.fail(section, expr, f"`{head}` is only allowed in :goal (it cannot be sampled)")
            return self.check_connective(expr, section, connectives, bound)
        return self.check_atom(expr, section, bound)

    def check_connective(self, expr, section, connectives, bound):
        head, args = expr[0], expr[1:]
        if head == "not":
            if len(args) != 1:
                self.fail(section, expr, "`not` takes exactly one expression")
            return self.check_expression(args[0], section, connectives, bound)
        if head in ("and", "or", "seq"):
            if not args:
                self.fail(section, expr, f"`{head}` needs at least one expression")
            for arg in args:
                self.check_expression(arg, section, connectives, bound)
            return
        if head == "imply":
            if len(args) != 2:
                self.fail(section, expr, "`imply` takes exactly two expressions")
            for arg in args:
                self.check_expression(arg, section, connectives, bound)
            return
        if head in ("forall", "exists"):
            if len(args) != 2:
                self.fail(section, expr, f"`{head}` is written ({head} (?x - type) expression)")
            var = self.check_binder(args[0], section, expr)
            return self.check_expression(args[1], section, connectives, bound | {var})
        if head == "forpairs":
            if len(args) != 3:
                self.fail(section, expr, "`forpairs` is written (forpairs (?x - type) (?y - type) expression)")
            vars_ = {self.check_binder(args[0], section, expr), self.check_binder(args[1], section, expr)}
            if len(vars_) != 2:
                self.fail(section, expr, "pair variables must have different names")
            return self.check_expression(args[2], section, connectives, bound | vars_)
        if head in ("forn", "fornpairs"):
            n_binders = 1 if head == "forn" else 2
            if len(args) != 2 + n_binders:
                shape = "(forn (N) (?x - type) expression)" if head == "forn" else \
                    "(fornpairs (N) (?x - type) (?y - type) expression)"
                self.fail(section, expr, f"`{head}` is written {shape}")
            self.check_count(args[0], section, expr)
            vars_ = {self.check_binder(b, section, expr) for b in args[1:1 + n_binders]}
            if len(vars_) != n_binders:
                self.fail(section, expr, "pair variables must have different names")
            return self.check_expression(args[-1], section, connectives, bound | vars_)
        self.fail(section, expr, f"unknown connective `{head}`")

    def check_count(self, token, section, expr):
        raw = token[0] if isinstance(token, list) and len(token) == 1 else token
        if not isinstance(raw, str) or not raw.isdigit():
            self.fail(section, expr, f"the count must be a non-negative integer, got {render(token)}")

    def check_binder(self, binder, section, expr):
        """`(?x - type)` -> `x`; the type must have declared objects."""
        if not (isinstance(binder, list) and len(binder) == 3 and binder[1] == "-"
                and isinstance(binder[0], str) and binder[0].startswith("?")):
            self.fail(section, expr, f"expected a binder (?x - type), got {render(binder)}")
        var, _, type_name = binder
        if type_name not in self.objects:
            self.fail(section, expr, f"no object of type {type_name} is declared in :objects")
        return var.lstrip("?")

    # ------------------------------------------------------------------ atoms
    def check_atom(self, expr, section, bound):
        name, args = expr[0], expr[1:]
        if name not in self.predicates:
            self.fail(section, expr,
                      f"unknown predicate `{name}`; the domain declares: {', '.join(sorted(self.predicates))}")
        params = list(self.predicates[name])
        sub = None
        if args and isinstance(args[0], list):
            sub, args = args[0], args[1:]
            allowed = self.sub_vocabulary.get(name, frozenset())
            if not allowed:
                self.fail(section, expr, f"`{name}` takes no sub-predicate")
            for token in sub:
                if not isinstance(token, str) or token not in allowed:
                    self.fail(section, expr,
                              f"`{name}` has no sub-predicate {render(token)}; allowed: {', '.join(sorted(allowed))}")
        if len(args) != len(params):
            self.fail(section, expr, f"`{name}` takes {len(params)} argument(s) {tuple(params)}, got {len(args)}")
        for param, arg in zip(params, args):
            if isinstance(arg, list):
                self.fail(section, expr, f"argument {render(arg)} must be a name, not a list")
            if arg in self.instances or arg.lstrip("?") in bound:
                continue
            if param.startswith(OBJECT_PARAM_PREFIX):
                self.fail(section, expr, f"object {arg} is not declared in :objects")
            if "." in arg:
                self.fail(section, expr, f"{arg} looks like an object but is not declared in :objects")
