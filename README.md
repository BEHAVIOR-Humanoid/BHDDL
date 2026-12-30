# BEHAVIOR Humanoid Domain Definition Language (BHDDL)

**BHDDL** defines the objects, starting conditions and goals for [all 50 tasks](bhddl/activity_definitions/) in [BEHAVIOR Humanoid](https://arxiv.org/abs/2612.44088).
It extends [BDDL](https://github.com/StanfordVL/bddl-100) with placement modifiers, alternative starting conditions and ordered goals.

## <sub><img src="docs/readme/sections/trajectory.svg" width="38" height="29" alt=""/></sub>Quick start

### Install BHDDL

Use Python 3.10 or newer. You can load and validate tasks without MuJoCo or scene assets.

```bash
git clone https://github.com/Behavior-Humanoid/BHDDL.git
cd BHDDL
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

### Load the task

List the Office tasks, then load [the printer task](bhddl/activity_definitions/load_paper_to_printer/problem0.bhddl).
`bhddl.load` validates the problem and returns its objects, initial conditions and goal.

```python
import bhddl

print(bhddl.list_tasks(scene="Office"))
task = bhddl.load("load_paper_to_printer", problem=0)
sequence, = task.goal
print([stage[0] for stage in sequence[1:]])
# ['nextto', 'pickupfrom', 'nextto', 'open', 'inside', 'closed']
```

The robot must complete these six stages in order. The [full problem](#structure-of-a-bhddl-problem) shows which objects each stage uses.

> **Already using the [Benchmark](https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid/tree/main)?**
> Run `./bh` and choose **Install Environment → Simulator** to install BHDDL with the simulator.
> From the Benchmark root, run `./bh info load_paper_to_printer --problem 0` to inspect the task or `./bh validate --all` to check every task.
> For simulation, open `./bh` and choose **Download → Simulation Assets**.

### Simulate one step

For a standalone BHDDL checkout, install MuJoCo and the Hugging Face CLI.
Set `BHDDL_ASSET_ROOT` to the folder containing `g1/`, `objects/` and `scenes/`.
Skip `hf download` if you already have the [assets](https://huggingface.co/datasets/Stanford-Behavior-Humanoid/Assets).

```bash
python -m pip install -e ".[mujoco]" "mujoco==3.11.0" huggingface_hub
export BHDDL_ASSET_ROOT="$HOME/Behavior-Humanoid/assets"
hf download Stanford-Behavior-Humanoid/Assets --repo-type dataset \
  --local-dir "$BHDDL_ASSET_ROOT"
```

Run the printer task in the same environment. `reset()` samples a starting layout and `step()` advances one control step.

```python
from bhddl.mujoco import make_task

env = make_task("load_paper_to_printer", problem=0)
labels = env.reset(seed=0)
print(labels[0])
# nextto agent.n.01_1 paper.n.01_1

result = env.step(env.data.ctrl.copy())
print(result.stage, result.progress, result.success)
# 0 0.0 False
```

The first stage requires the robot to approach the paper. This step holds the initial controls, so progress stays at zero. Try `env.reset(seed=1)` to sample another layout.

See [BHDDL](https://behavior-humanoid.stanford.edu/documentation/#bhddl) for more details.

## <sub><img src="docs/readme/sections/overview.svg" width="38" height="29" alt=""/></sub>Structure of a BHDDL Problem

A `.bhddl` file defines one problem inside a single `(define ...)` block. The [printer task](bhddl/activity_definitions/load_paper_to_printer/problem0.bhddl) illustrates its five parts.

| Part | Purpose | Printer example |
| --- | --- | --- |
| `problem` | Names the task and its problem variant. | `(problem load_paper_to_printer_0)` |
| `:domain` | Selects the vocabulary of predicates. | `(:domain mujoco)` |
| `:objects` | Declares each instance and its type. | `paper.n.01_1 - paper.n.01` |
| `:init` | Sets the conditions for sampling the starting scene. | `(ontop paper.n.01_1 wooden_desk.n.01_6)` |
| `:goal` | Specifies the conditions for success. | `(inside paper.n.01_1 printer.n.01_1)` |

```lisp
(define
    (problem load_paper_to_printer_0)
    (:domain mujoco)

    (:objects
        wooden_desk.n.01_6 - wooden_desk.n.01
        printer.n.01_1 - printer.n.01
        paper.n.01_1 - paper.n.01
        agent.n.01_1 - agent.n.01
        floor.n.01_1 - floor.n.01
    )

    (:init
        (ontop paper.n.01_1 wooden_desk.n.01_6)
        (toward paper.n.01_1 random)
        (closed printer.n.01_1)
        (nextto (front) agent.n.01_1 wooden_desk.n.01_6)
        (toward agent.n.01_1 paper.n.01_1)
        (onfloor agent.n.01_1 floor.n.01_1)
        (lighting fix)
    )

    (:goal
        (seq
            (nextto agent.n.01_1 paper.n.01_1)
            (pickupfrom paper.n.01_1 wooden_desk.n.01_6)
            (nextto agent.n.01_1 printer.n.01_1)
            (open printer.n.01_1)
            (inside paper.n.01_1 printer.n.01_1)
            (closed printer.n.01_1)
        )
    )
)
```

The same predicate can serve different purposes. In `:init`, `(closed printer.n.01_1)` sets the tray’s starting state. At the end of `:goal`, it requires the robot to close the tray again after loading the paper.

See [Task definitions](https://behavior-humanoid.stanford.edu/documentation/#task-library) for more details. To write your own problem, follow [Create a task](https://behavior-humanoid.stanford.edu/documentation/#custom-task).

## <sub><img src="docs/readme/sections/structure.svg" width="38" height="29" alt=""/></sub>Repository Structure

```text
bhddl/                          Provides the Python API for working with tasks.
    activity_definitions/       Contains the domain and one folder per task.
    task_to_scene_mapping.json  Maps each task to its scene.
    catalog.py                  Lists tasks, loads problems, and builds new definitions.
    parsing.py                  Parses domain and problem files.
    validation.py               Checks objects, predicates, and placement modifiers.
    predicate_hierarchy.json    Lists predicates and their allowed modifiers.
    condition_evaluation.py     Evaluates logical conditions and tracks ordered stages.
    assets/                     Stores the object taxonomy, inventory, and state parameters.
    mujoco/                     Connects BHDDL to the MuJoCo simulator.
        scene/                  Builds scenes and samples object variants.
        states/                 Implements predicates and interaction mechanisms.
        runtime.py              Resets tasks and advances the simulation.
        task.py                 Tracks progress, success, and failure conditions.
test/                           Tests the task language and MuJoCo runtime.
patches/                        Contains a clearance fix for the house garage.
pyproject.toml                  Declares package dependencies and the optional MuJoCo extra.
```

## <sub><img src="docs/readme/sections/quotes.svg" width="38" height="29" alt=""/></sub>Citation

[Paper · arXiv:2612.44088](https://arxiv.org/abs/2612.44088)

```bibtex
@misc{mo2026behaviorhumanoid,
  title = {{BEHAVIOR Humanoid}: A Large-scale Loco-manipulation
           Simulation Benchmark for Whole-body Intelligence},
  author = {Mo, Pengyu and Cheng, Po-Yun and Cheng, Chao-Chin and Lin, Yu-Wei
            and Wang, Junying and Han, Evans and Xu, Peter and Yin, Shaofeng
            and Wang, Yue and Zhang, Ruohan and Liu, C. Karen and Ze, Yanjie and Wu, Jiajun},
  year = {2026},
  eprint = {2612.44088},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2612.44088}
}
```

## <sub><img src="docs/readme/sections/thanks.svg" width="38" height="29" alt=""/></sub>Acknowledgements

BHDDL builds on Stanford Vision and Learning Lab’s [BDDL](https://github.com/StanfordVL/bddl-100).
See [BEHAVIOR-1K](https://github.com/StanfordVL/BEHAVIOR-1K) for later BDDL development.

## <sub><img src="docs/readme/sections/license.svg" width="38" height="29" alt=""/></sub>License

The code is released under the [MIT License](LICENSE) and retains the [original BDDL notice](LICENSE.bddl).
Assets, datasets, and checkpoints have separate terms.

<p align="center">
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-475569?style=flat-square&amp;labelColor=334155&amp;logo=python&amp;logoColor=ffda55" height="22" alt="Python 3.10+"/></a>
  <a href="https://github.com/Behavior-Humanoid/Behavior-Humanoid/blob/main/constraints.txt"><img src="https://img.shields.io/badge/MuJoCo-3.11.0-475569?style=flat-square&amp;labelColor=334155" height="22" alt="MuJoCo 3.11.0 (optional)"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square&amp;labelColor=334155" height="22" alt="License MIT"/></a>
</p>
