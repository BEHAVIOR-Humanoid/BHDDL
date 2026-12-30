from pathlib import Path

import pytest

import bhddl
from bhddl.activity import Conditions, get_goal_conditions
from bhddl.config import ACTIVITY_CONFIGS_PATH
from bhddl.condition_evaluation import create_scope, evaluate_state, reset_sequences
from bhddl.errors import ParseError, ValidationError
from bhddl.logic_base import BinaryAtomicFormula, NoHold

OBJECTS = """folder.n.01_1 folder.n.01_2 folder.n.01_3 - folder.n.01
             cup.n.01_1 cup.n.01_2 cup.n.01_3 - cup.n.01"""


def parse(goal, objects=OBJECTS):
    text = f"""(define (problem check) (:domain mujoco)
        (:objects {objects})
        (:init (open cup.n.01_1))
        (:goal {goal}))"""
    return Conditions("check", 0, "mujoco", predefined_problem=text)


@pytest.mark.parametrize("goal", ["", "()", "(and)", "(open cup.n.01_1) (typo x)"])
def test_invalid_goal(goal):
    with pytest.raises(ParseError, match=r"check.*:goal"):
        parse(goal)


@pytest.mark.parametrize("objects", [OBJECTS + " -", OBJECTS.replace("folder.n.01_2", "folder.n.01_1")])
def test_invalid_objects(objects):
    with pytest.raises(ParseError, match=r"check.*:objects"):
        parse("(open cup.n.01_1)", objects)


def test_invalid_predicate():
    with pytest.raises(ValidationError, match="unknown predicate"):
        parse("(typo cup.n.01_1)")


def test_asset_registry_names():
    import json
    import yaml
    from bhddl.config import ASSET_REGISTRY_DIR, HOLDOUT_DIR
    from bhddl.object_taxonomy import ObjectTaxonomy

    taxonomy = ObjectTaxonomy()
    inventory = {}
    states = {}
    for root in (Path(ASSET_REGISTRY_DIR), Path(HOLDOUT_DIR)):
        if not root.is_dir():
            continue
        assets = yaml.safe_load((root / "object_inventory.yaml").read_text())
        manifest = json.loads((root / "usd_manifest.json").read_text())
        assert manifest == {k: v["usd"] for k, v in assets.items() if "usd" in v}
        inventory.update(assets)
        for source in (root / "prop_param_annots").glob("*.yaml"):
            for synset, config in (yaml.safe_load(source.read_text()) or {}).items():
                states[synset, source.stem] = config

    # A stale name in both the YAML and generated JSON can silently disable a mechanism.
    assert states == {(name, state): config for name in taxonomy.taxonomy
                      for state, config in taxonomy.get_states(name).items()}
    for name in taxonomy.taxonomy:
        assert set(taxonomy.get_categories(name)) <= inventory.keys() | {"agent", "floor"}
    for (name, state), config in states.items():
        if state == "nudge" and name.startswith("sealed_carton_"):
            assert config["support"] in taxonomy.get_categories("steel_shelving_unit.n.01")
            assert config["surface"] == "level_4"


class Edge(NoHold, BinaryAtomicFormula):
    def _evaluate(self, x, y, sub_predicate=None):
        return (x, y) in self.backend.edges

    def _sample(self, *args):
        raise AssertionError


class Graph:
    def get_predicate_class(self, token):
        return Edge


@pytest.mark.parametrize("head", ["forpairs", "fornpairs (3)"])
def test_distinct_pairs(head):
    task = parse(f"({head} (?x - folder.n.01) (?y - cup.n.01) (inside ?x ?y))")
    graph = Graph()
    graph.edges = {(1, 4), (2, 4), (3, 5), (3, 6)}
    scope = {name: i for i, name in enumerate(create_scope(task.objects), 1)}
    goals = get_goal_conditions(task, graph, scope)
    assert not evaluate_state(goals)[0]
    reset_sequences(goals)
    graph.edges.add((2, 5))
    assert evaluate_state(goals)[0]


def test_release_catalog():
    root = Path(ACTIVITY_CONFIGS_PATH)
    names = {p.parent.name for p in root.glob("*/problem0.bhddl")}
    assert set(bhddl.list_tasks()) == names
    assert len(names) == 50
    assert len(bhddl.list_scenes()) == 5
    for name in names:
        task = bhddl.load(name)
        assert name in bhddl.list_tasks(scene=task.scene)
        assert task.goal
        task.validate()


def test_readme_examples():
    readme = (Path(__file__).parents[1] / "README.md").read_text()
    text = readme.split("```lisp\n")[1].split("```")[0]
    source = Path(ACTIVITY_CONFIGS_PATH) / "load_paper_to_printer/problem0.bhddl"
    # The README omits blank lines between stages but preserves indentation.
    assert [line for line in text.splitlines() if line] == [
        line for line in source.read_text().splitlines() if line
    ]
    example = bhddl.build_problem("example", objects={"folder.n.01": 2},
                                  init=["(absent folder.n.01_2)"],
                                  goal="(grasped folder.n.01_1)")
    assert "folder.n.01_1 folder.n.01_2 - folder.n.01" in example
    with pytest.raises(ValidationError, match=r":\d+: in :goal"):
        parse("(invalid_predicate cup.n.01_1)")


def test_optional_steps_and_episode_reset():
    from bhddl.condition_evaluation import goal_step_labels, mark_live_steps
    from bhddl.logic_base import UnaryAtomicFormula

    class Absent(NoHold, UnaryAtomicFormula):
        predicate = "absent"

        def _evaluate(self, obj, sub_predicate=None):
            return obj in self.backend.parked

        def is_vacuous(self):
            return self.evaluate()

        def _sample(self, *args):
            raise AssertionError

    class Backend(Graph):
        def get_predicate_class(self, token):
            return Absent if token == "absent" else Edge

    task = parse("""(seq (inside folder.n.01_1 cup.n.01_1)
                       (or (absent folder.n.01_2) (inside folder.n.01_2 cup.n.01_1)))""")
    graph = Backend()
    graph.parked, graph.edges = {2}, {(1, 4)}
    scope = {name: i for i, name in enumerate(create_scope(task.objects), 1)}
    goals = get_goal_conditions(task, graph, scope)
    mark_live_steps(goals)
    assert len(goal_step_labels(goals)) == 1
    assert evaluate_state(goals)[1]["progress"] == 1
    assert evaluate_state(goals)[0]
    reset_sequences(goals)
    graph.parked.clear()
    mark_live_steps(goals)
    assert len(goal_step_labels(goals)) == 2
    assert evaluate_state(goals)[1]["progress"] == 0.5
    assert not evaluate_state(goals)[0]
    graph.edges = {(2, 4)}
    assert evaluate_state(goals)[0]
