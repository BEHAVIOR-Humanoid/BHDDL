"""The catalogue of object states: what each `bhddl.mujoco.states` module adds to the world.

A state module ends with one `register(State(...))` call naming the predicates it reads
(task-file name -> class), the mechanism that drives it (if physics alone does not), the
backend attribute that mechanism lives at, and the taxonomy keys it is configured by. The
backend builds its predicate table and its mechanism list from this registry, so adding a
state is one module here plus one `prop_param_annots/<key>.yaml`: nothing else to edit.

Order: mechanisms rebind, reset and advance in REGISTRATION order, which is the import order
in `states/__init__.py`. A mechanism that reads another's output in the same pass names it in
`after`; `check_order` fails loudly if the import order ever stops honouring that.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class State:
    #: The state's name: the module name, and how the docs refer to it.
    name: str
    #: Task-file predicate name -> the class that evaluates (and samples) it.
    predicates: dict = field(default_factory=dict)
    #: The Mechanism subclass that drives the state each physics substep, or None.
    mechanism: type | None = None
    #: Backend attribute the mechanism instance lives at (`backend.heat`).
    attr: str | None = None
    #: Mechanisms (by attr) whose advance this one reads in the same pass: must come earlier.
    after: tuple = ()
    #: Taxonomy state keys (`prop_param_annots/<key>.yaml`) the predicates and mechanism read.
    configs: tuple = ()
    #: False for a mechanism with no per-substep work (a scale reads its load when asked).
    advances: bool = True
    #: One line for the catalogue.
    doc: str = ""


STATES: dict[str, State] = {}


def register(state: State) -> State:
    if state.name in STATES:
        raise ValueError(f"state {state.name!r} registered twice")
    if (state.mechanism is None) != (state.attr is None):
        raise ValueError(f"state {state.name!r}: a mechanism needs a backend attr and vice versa")
    for other in STATES.values():
        for name, cls in state.predicates.items():
            if name in other.predicates:
                raise ValueError(f"predicate {name!r} claimed by both {other.name} and {state.name}")
        if state.attr is not None and state.attr == other.attr:
            raise ValueError(f"backend attr {state.attr!r} claimed by both {other.name} and {state.name}")
    STATES[state.name] = state
    return state


def predicates() -> dict:
    """Task-file predicate name -> class, over every registered state."""
    return {name: cls for s in STATES.values() for name, cls in s.predicates.items()}


def mechanisms() -> tuple:
    """(backend attr, Mechanism class) in registration order."""
    return tuple((s.attr, s.mechanism) for s in STATES.values() if s.mechanism is not None)


def mechanism_order(advancing_only: bool = False) -> tuple:
    """Backend attrs in the order mechanisms rebind, reset and (with `advancing_only`) advance."""
    return tuple(s.attr for s in STATES.values()
                 if s.mechanism is not None and (s.advances or not advancing_only))


def check_order() -> None:
    """Every `after` dependency is satisfied by the registration order."""
    seen = []
    for s in STATES.values():
        if s.mechanism is None:
            continue
        for dep in s.after:
            if dep not in seen:
                raise ImportError(
                    f"state {s.name!r} ({s.attr}) must be registered after {dep!r}; fix the import "
                    f"order in bhddl.mujoco.states.__init__")
        seen.append(s.attr)


def check_vocabulary(domain: str = "mujoco") -> None:
    """The registry, the domain file and predicate_hierarchy.json agree on every predicate and its arity."""
    import json
    from bhddl.config import PREDICATE_HIERARCHY_PATH
    from bhddl.logic_base import BinaryAtomicFormula, UnaryAtomicFormula
    from bhddl.parsing import parse_domain
    from bhddl.activity import SCENE_ONLY_PREDICATES

    registered = predicates()
    _, _, _, _, declared = parse_domain(domain)
    domain_preds = set(declared) - set(SCENE_ONLY_PREDICATES)
    if set(registered) != domain_preds:
        raise ImportError(
            f"domain_{domain}.bhddl and the state registry disagree: only in domain "
            f"{sorted(domain_preds - set(registered))}, only registered {sorted(set(registered) - domain_preds)}")
    with open(PREDICATE_HIERARCHY_PATH) as fh:
        tree = json.load(fh)
    arity = {}

    def walk(node):
        if "predicate_type" in node:
            arity[node["name"]] = node["predicate_type"]
        for child in node.get("children", []):
            if child.get("predicate_type") == node.get("predicate_type") and "predicate_type" in node:
                continue                       # a sub-predicate (ontop/front), not a predicate
            walk(child)
    walk(tree)
    for name, cls in registered.items():
        want = ("binary" if issubclass(cls, BinaryAtomicFormula)
                else "unary" if issubclass(cls, UnaryAtomicFormula) else None)
        if name not in arity:
            raise ImportError(f"predicate {name!r} is registered but missing from predicate_hierarchy.json")
        if arity[name] != want:
            raise ImportError(f"predicate {name!r} is {want} in code but {arity[name]!r} in predicate_hierarchy.json")
    extra = set(arity) - set(registered)
    if extra:
        raise ImportError(f"predicate_hierarchy.json lists predicates no state implements: {sorted(extra)}")


def catalog() -> list:
    """One row per state, for the docs: name, predicates, mechanism, backend attr, configs, module."""
    rows = []
    for s in STATES.values():
        rows.append({
            "state": s.name, "predicates": sorted(s.predicates),
            "mechanism": s.mechanism.__name__ if s.mechanism else "",
            "attr": s.attr or "", "configs": list(s.configs), "doc": s.doc,
            "module": next(iter(s.predicates.values())).__module__ if s.predicates else s.mechanism.__module__,
        })
    return rows


def catalog_markdown() -> str:
    head = "| state | predicates | mechanism (`backend.<attr>`) | configured by `prop_param_annots/` | what it is |\n|---|---|---|---|---|\n"
    body = ""
    for r in catalog():
        mech = f"{r['mechanism']} (`{r['attr']}`)" if r["mechanism"] else "pose only"
        body += (f"| `{r['state']}` | {', '.join(f'`{p}`' for p in r['predicates']) or '-'} | {mech} | "
                 f"{', '.join(f'`{c}.yaml`' for c in r['configs']) or '-'} | {r['doc']} |\n")
    return head + body

