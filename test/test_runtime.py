from pathlib import Path

import numpy as np
import pytest

from bhddl.config import ASSET_ROOT


@pytest.mark.parametrize("activity,count,placements", [
    ("pour_wine_into_glass", 7, {5: "stemware", 7: "bottle_of_red_wine"}),
    ("serve_dish", 2, {2: "serving_tray"}),
    ("shake_cocktail", 11, {11: "cocktail_shaker"}),
    ("tap_beer", 4, {4: "drinking_glass"}),
])
def test_restaurant_placements_require_release(activity, count, placements):
    import bhddl

    sequence, = bhddl.load(activity).goal
    assert sequence[0] == "seq" and len(sequence) == count + 1
    for step, item in placements.items():
        goal = sequence[step]
        assert goal[0] == "and"
        assert ["release", "agent.n.01_1", f"{item}.n.01_1"] in goal
        if activity == "serve_dish":
            assert ["ontop", "plate.n.01_1", "serving_tray.n.01_1"] in goal
            tables, = [part for part in goal[1:] if part[0] == "or"]
            assert len(tables[1:]) == 9
            for branch in tables[1:]:
                table = branch[1][1]
                assert ["ontop", "serving_tray.n.01_1", table] in branch
        else:
            assert goal[1][0] == "ontop"
            assert goal[1][-2:] == [f"{item}.n.01_1", "bar_counter.n.01_1"]


def test_physics_support_does_not_change_placement_bounds():
    from types import SimpleNamespace
    mujoco = pytest.importorskip("mujoco")
    from bhddl.mujoco.geometry import MuJoCoUtils

    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <body name="panel" pos="0 0 1">
            <geom type="box" size=".1 .1 .01" group="3"/>
            <geom type="box" size=".1 .1 .02" group="4" contype="4" conaffinity="0" mass="0"/>
          </body>
        </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    utils = MuJoCoUtils(SimpleNamespace(model=model, data=data))
    panel = model.body("panel").id
    assert utils.lowest_collision_point(panel, (0, 0, 1))[2] == pytest.approx(.99)
    assert utils._collision_subtree_box(panel).lower[2] == pytest.approx(.99)


def test_fingertip_gap_uses_collidable_surfaces():
    from types import SimpleNamespace
    mujoco = pytest.importorskip("mujoco")
    from bhddl.mujoco.geometry import MuJoCoUtils

    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <body name="tip">
            <geom size=".01"/>
            <geom size=".03" contype="0" conaffinity="0"/>
          </body>
          <body name="item"><freejoint/>
            <geom size=".02"/>
          </body>
        </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    utils = MuJoCoUtils(SimpleNamespace(
        model=model, data=data, finger_body_ids={model.body("tip").id}))
    item = model.body("item").id
    for gap, expected in [(0.0051, False), (0.0049, True), (0.0, True), (-0.001, True)]:
        data.qpos[0] = 0.01 + 0.02 + gap
        mujoco.mj_forward(model, data)
        assert utils.fingertip_within(item, 0.005) is expected


@pytest.mark.skipif(
    not all((Path(ASSET_ROOT) / path).is_dir() for path in ("g1", "scenes/supermarket")),
    reason="needs G1 and Supermarket assets",
)
def test_checkout_pickup_requires_lift():
    import mujoco
    from bhddl.logic_base import PREDICATE_HOLD_TICKS
    from bhddl.mujoco import make_task

    task = make_task("checkout_grocery_at_checkout_counter")
    task.reset(seed=2)
    model, data = task.model, task.data
    backend = task.evaluator.backend
    name, item = backend.bhddl_to_object["grocery.n.01_1"]
    counter = backend.placed_on[item]
    mujoco.mj_forward(model, data)
    box = model.site(name + "_bounding_box").id
    half = np.abs(data.site_xmat[box].reshape(3, 3)) @ model.site_size[box]
    finger = min(backend.finger_body_ids, key=lambda i: data.xpos[i, 2])
    tick = 0

    def stage_after_hold():
        nonlocal tick
        for _ in range(PREDICATE_HOLD_TICKS + 1):
            tick += 1
            result = task.evaluator.evaluate(tick)
        return result.stage

    # This pose leaves about 3 mm between the distal finger and the avocado.
    data.qpos[:3] += data.site_xpos[box] + [0, 0, half[2] + 0.017] - data.xpos[finger]
    mujoco.mj_forward(model, data)
    assert backend.utils.fingertip_within(item, 0.005)
    assert stage_after_hold() == 0

    # The belt carries the item beyond the spawn rectangle, still at counter height.
    axis = data.xmat[counter].reshape(3, 3)[:, 0].copy()
    delta = (-0.18 - (data.xpos[item] - data.xpos[counter]) @ axis) * axis
    backend.utils.set_body_position(item, data.xpos[item] + delta)
    data.qpos[:3] += delta
    mujoco.mj_forward(model, data)
    assert stage_after_hold() == 0

    # A lifted item under a hovering hand passed the old 4 cm bounding-box check.
    backend.utils.set_body_position(item, data.xpos[item] + [0, 0, 0.06])
    data.qpos[2] += 0.06 + 0.004
    mujoco.mj_forward(model, data)
    assert not backend.utils.fingertip_within(item, 0.005)
    assert stage_after_hold() == 0

    data.qpos[2] -= 0.004
    mujoco.mj_forward(model, data)
    for _ in range(PREDICATE_HOLD_TICKS):
        tick += 1
        assert task.evaluator.evaluate(tick).stage == 0
    assert task.evaluator.evaluate(tick + 1).stage == 1


@pytest.mark.skipif(
    not all((Path(ASSET_ROOT) / path).is_dir() for path in ("g1", "scenes/office")),
    reason="needs G1 and Office assets",
)
def test_stapler_must_be_released_on_desk():
    import mujoco
    from bhddl.logic_base import PREDICATE_HOLD_TICKS
    from bhddl.mujoco import make_task

    task = make_task("pick_up_stapler_from_ground_and_put_on_desk")
    task.reset(seed=1)
    model, data = task.model, task.data
    backend = task.evaluator.backend
    sequence = task.evaluator.goal_conditions[0].children[0]
    assert len(sequence.live_children) == 3
    final = sequence.live_children[-1]
    _, stapler = backend.bhddl_to_object["stapler.n.01_1"]
    addr = model.jnt_qposadr[model.body_jntadr[stapler]]

    def check():
        backend.current_tick += 1
        return final.evaluate()

    mujoco.mj_forward(model, data)
    assert not any(check() for _ in range(PREDICATE_HOLD_TICKS + 1))
    desk = model.site("wooden_desk_4_ontop_1").id
    support = backend.utils.lowest_collision_point(stapler, [0, 0, 1])
    data.qpos[addr:addr + 2] = data.site_xpos[desk, :2] + [0.4, -0.15]
    surface_z = data.site_xpos[desk, 2] + model.site_size[desk, 2]
    data.qpos[addr + 2] += surface_z - support[2] - 1e-4
    mujoco.mj_forward(model, data)
    root = data.qpos[:3].copy()
    finger = min(backend.finger_body_ids, key=lambda i: data.xpos[i, 2])
    data.qpos[:3] += data.xpos[stapler] + [0, 0, 0.075] - data.xpos[finger]
    mujoco.mj_forward(model, data)
    assert not any(check() for _ in range(PREDICATE_HOLD_TICKS + 1))
    assert final.child_values == [True, False]
    data.qpos[:3] = root
    mujoco.mj_forward(model, data)
    assert not any(check() for _ in range(PREDICATE_HOLD_TICKS))
    assert check()


@pytest.mark.skipif(
    not all((Path(ASSET_ROOT) / path).is_dir() for path in ("g1", "scenes/supermarket")),
    reason="needs G1 and Supermarket assets",
)
def test_freezer_single_carton_requires_release():
    import mujoco
    from bhddl.logic_base import PREDICATE_HOLD_TICKS
    from bhddl.mujoco import make_task

    task = make_task("load_grocery_from_storage_to_freezer_shelf")
    task.reset(seed=0)
    model, data = task.model, task.data
    backend = task.evaluator.backend
    sequence = task.evaluator.goal_conditions[0].children[0]
    assert len(sequence.children) == len(sequence.live_children) == 8
    assert [k for k in backend.bhddl_to_object if k.startswith("carton.n.01_")] == ["carton.n.01_1"]
    final = sequence.live_children[-1]
    name, carton = backend.bhddl_to_object["carton.n.01_1"]
    addr = model.jnt_qposadr[model.body_jntadr[carton]]
    half = model.site(name + "_bounding_box").size
    root = data.qpos[:3].copy()

    def placed_and_released():
        mujoco.mj_forward(model, data)
        for _ in range(PREDICATE_HOLD_TICKS + 1):
            backend.current_tick += 1
            satisfied = final.evaluate()
        return satisfied

    assert not placed_and_released()
    shelf = model.site("freezer_wall_1_ontop_6").id
    height = half[2] + model.site_size[shelf, 2]
    data.qpos[addr:addr + 3] = data.site_xpos[shelf] + [0, 0, height]
    data.qpos[addr + 3:addr + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)
    # Put one fingertip 2 cm from the carton while it rests on the freezer shelf.
    finger = next(iter(backend.finger_body_ids))
    data.qpos[:3] += data.xpos[carton] + [half[0] + 0.02, 0, 0] - data.xpos[finger]
    assert not placed_and_released()
    data.qpos[:3] = root
    assert placed_and_released()


@pytest.mark.skipif(
    not all((Path(ASSET_ROOT) / path).is_dir() for path in ("g1", "scenes/warehouse")),
    reason="needs G1 and Warehouse assets",
)
def test_pressed_carton_flap_stays_visible(monkeypatch):
    import mujoco
    from bhddl.mujoco import make_task

    monkeypatch.setenv("BH_PHYSICS_SOLVER", "newton")  # live teleop
    task = make_task("flatten_carton_into_bin")
    model, data = task.model, task.data
    for seed, force, lid, inverted in [(1584636414, 30, 4, False),
                                       (1538027518, 60, 4, False),
                                       (896667278, 3, 7, True)]:
        task.reset(seed=seed)
        backend = task.evaluator.backend
        name, carton = backend.bhddl_to_object["cardboard_box.n.01_1"]
        table = backend.id_to_object[backend.placed_on[carton]]
        top = model.geom(table + "_top").id
        table_z = data.geom_xpos[top, 2] + model.geom_size[top, 2]
        if inverted:
            _invert_carton(model, data, name, carton, top)
        mujoco.mj_forward(model, data)
        panels = [_panel_vertices(model, data, i, top)
                  for i in np.flatnonzero(model.body_rootid == carton) if i != carton]
        mujoco.mj_step(model, data, nstep=180 if inverted else 350)
        flap = model.body(f"{name}_cardboard_box_Lid{lid:03}").id
        data.xfrc_applied[flap, 2] = -force
        for _ in range(95 if inverted else 190):
            mujoco.mj_step(model, data)
            for visual, vertices in panels:
                z_axis = data.geom_xmat[visual].reshape(3, 3)[2]
                assert data.geom_xpos[visual, 2] + (vertices @ z_axis).min() > table_z


def _panel_vertices(model, data, panel, top):
    import mujoco

    geoms = np.flatnonzero(model.geom_bodyid == panel)
    support, = [g for g in geoms if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
    assert model.geom_group[support] == 4
    # Only the worktops should see these extra boxes, including after a reset.
    partners = ((model.geom_contype[support] & model.geom_conaffinity)
                | (model.geom_conaffinity[support] & model.geom_contype))
    assert partners[top]
    assert all(model.geom(g).name.endswith("_top") for g in np.flatnonzero(partners))
    visual, = [g for g in geoms if model.geom_group[g] == 2]
    mesh = model.geom_dataid[visual]
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
    world = vertices @ data.geom_xmat[visual].reshape(3, 3).T + data.geom_xpos[visual]
    local = (world - data.geom_xpos[support]) @ data.geom_xmat[support].reshape(3, 3)
    # A collider shortened at the hinge can leave 4 mm of visible material unsupported.
    assert np.all(np.abs(local) <= model.geom_size[support] + 0.00005)
    return visual, vertices


def _invert_carton(model, data, name, carton, top):
    # Recorded inverted pose with an open flap resting on its hinge.
    q = model.jnt_qposadr[model.body_jntadr[carton]]
    data.qpos[q:q+3] = data.geom_xpos[top] + [-0.084, 0.132, 0.138]
    quat = np.array([0.004495, -0.750031, -0.661373, 0.004395])
    data.qpos[q+3:q+7] = quat / np.linalg.norm(quat)
    for part, angles in [('Prop', [0, -0.0147, 0.0147, -0.0148]),
                         ('Lid', [4.337, 0.001, 4.095, -4.067, -4.342, 0, -4.125, 4.363])]:
        for number, angle in enumerate(angles, 1):
            data.joint(f"{name}_cardboard_box_{part}{number:03}_joint").qpos[0] = angle


@pytest.mark.skipif(
    not all((Path(ASSET_ROOT) / path).is_dir() for path in ("g1", "scenes/warehouse")),
    reason="needs G1 and Warehouse assets",
)
def test_folded_carton_release():
    import mujoco
    from bhddl.logic_base import PREDICATE_HOLD_TICKS
    from bhddl.mujoco import make_task

    task = make_task("flatten_carton_into_bin")
    task.reset(seed=552979614)
    model, data = task.model, task.data
    backend = task.evaluator.backend
    name, carton = backend.bhddl_to_object["cardboard_box.n.01_1"]
    table = backend.placed_on[carton]
    bins = [v for k, (_, v) in backend.bhddl_to_object.items()
            if k.startswith("blue_recycling_bin.")]
    target = min(bins, key=lambda bid: np.linalg.norm(data.xpos[bid] - data.xpos[table]))
    other = next(bid for bid in bins if bid != target)
    finger = min(backend.finger_body_ids, key=lambda bid: data.xpos[bid, 2])
    tick = 0

    def hold():
        nonlocal tick
        for _ in range(PREDICATE_HOLD_TICKS + 1):
            tick += 1
            result = task.evaluator.evaluate(tick)
        return result.stage

    # Reach the bin after picking up the box.
    data.qpos[:3] += data.xpos[carton] + [0, 0, 0.25] - data.xpos[finger]
    backend.utils.set_body_position(carton, data.xpos[carton] + [0, 0, 0.13])
    assert hold() == 1
    data.qpos[:3] = data.xpos[target] + [0, -0.42, 0.53]
    assert hold() == 2
    data.qpos[:3] += [0, -1, 0]

    # A settled fold from a MuJoCo drop. The root is outside the cavity
    # even though all twelve panel centres are in it.
    q = model.jnt_qposadr[model.body_jntadr[carton]]
    quat = np.array([-0.6859, 0.7045, 0.0901, 0.1585])
    data.qpos[q + 3:q + 7] = quat / np.linalg.norm(quat)
    for part, angles in [('Prop', [0, -1.15, 1.15, -1.15]),
                         ('Lid', [4.34, -3.95, 4.36, -4.16, -4.25, 4.15, -3.91, 4.01])]:
        for number, angle in enumerate(angles, 1):
            data.joint(f"{name}_cardboard_box_{part}{number:03}_joint").qpos[0] = angle

    offset = np.array([-0.201, 0.021, 0.145])
    # The wrong bin, a box above the opening and a hand still on a panel.
    data.qpos[q:q + 3] = data.xpos[other] + offset
    assert hold() == 2
    data.qpos[q:q + 3] = data.xpos[target] + offset + [0, 0, 0.32]
    assert hold() == 2
    data.qpos[q:q + 3] = data.xpos[target] + offset
    mujoco.mj_kinematics(model, data)
    panel = model.body(f"{name}_cardboard_box_Prop003").id
    data.qpos[:3] += data.xipos[panel] - data.xpos[finger]
    assert hold() == 2
    assert backend.utils.fingertip_within(carton, 0.05)
    data.qpos[2] += 1
    assert hold() == 3
    assert task.evaluator.evaluate(tick + task.config.goal_hold_ticks).success


@pytest.mark.skipif(
    not all((Path(ASSET_ROOT) / path).is_dir() for path in ("g1", "scenes/warehouse")),
    reason="needs G1 and Warehouse assets",
)
def test_lower_shelf_release_requires_both_hands_clear():
    import mujoco
    from bhddl.logic_base import PREDICATE_HOLD_TICKS
    from bhddl.mujoco import make_task

    task = make_task("put_box_to_lower_level", seed=0)
    task.reset()
    model, data = task.model, task.data
    backend = task.evaluator.backend
    (name, carton), = [pair for key, pair in backend.bhddl_to_object.items()
                       if key.startswith("sealed_carton_") and pair[1] in backend.placed_on]
    sequence = task.evaluator._goal_conditions[0].children[0]
    branches = sequence.live_children[-1].children
    release, = [term for branch in branches for term in branch.children
                if getattr(term, "predicate", None) == "release" and term.scope[term.input2] == carton]
    tips = {side: [model.body(f"{side}_hand_{link}_link").id
                   for link in ("thumb_2", "index_1", "middle_1")]
            for side in ("left", "right")}
    assert set(tips["left"] + tips["right"]) == backend.finger_body_ids
    mujoco.mj_forward(model, data)
    box = model.site(name + "_bounding_box").id
    half = np.abs(data.site_xmat[box].reshape(3, 3)) @ model.site_size[box]
    root = data.qpos[:3].copy()
    for side, other in (("left", "right"), ("right", "left")):
        # Bring one hand close to the outer face, leaving the other hand clear.
        data.qpos[:3] = root
        mujoco.mj_forward(model, data)
        axis = data.xpos[tips[side]].mean(0) - data.xpos[tips[other]].mean(0)
        axis /= np.linalg.norm(axis)
        finger = max(tips[side], key=lambda f: data.xpos[f] @ axis)
        dim = np.argmax(np.abs(axis))
        offset = np.zeros(3)
        offset[dim] = -np.sign(axis[dim]) * (half[dim] + 0.04)
        data.qpos[:3] += data.site_xpos[box] + offset - data.xpos[finger]
        mujoco.mj_forward(model, data)
        assert all(backend.region_manager.min_distance_to_bbox_surface(
            data.xpos[f], name, data.xpos[carton], data.xquat[carton]) >= 0.05
            for f in tips[other])
        backend.current_tick += 1
        assert not release.evaluate()
        data.qpos[:3] += axis * -1.0
        mujoco.mj_forward(model, data)
        for _ in range(PREDICATE_HOLD_TICKS):
            backend.current_tick += 1
            assert not release.evaluate()
        backend.current_tick += 1
        assert release.evaluate()


@pytest.mark.skipif(
    not all((Path(ASSET_ROOT) / path).is_dir() for path in ("g1", "scenes/warehouse")),
    reason="needs G1 and Warehouse assets",
)
@pytest.mark.parametrize("activity, should_push", [
    ("catch_falling_box_from_shelf", True),
    ("put_box_to_lower_level", False),
])
def test_shelf_push(activity, should_push):
    from bhddl.mujoco import make_task

    task = make_task(activity, seed=0)
    task.reset()
    backend = task.evaluator.backend
    cartons = [bid for name, (_, bid) in backend.bhddl_to_object.items()
               if name.startswith("sealed_carton_") and bid in backend.placed_on]
    assert len(cartons) == 1
    carton = cartons[0]
    robot = backend.bhddl_to_object["agent.n.01_1"][1]
    direction = task.data.xpos[robot, :2] - task.data.xpos[carton, :2]

    # Exercise the sampled support and surface without simulating five idle seconds.
    backend.nudge.advance()
    task.data.time = 4.99
    backend.nudge.advance()
    assert not task.data.xfrc_applied[carton].any()
    task.data.time = 5.01
    backend.nudge.advance()
    force = task.data.xfrc_applied[carton]
    if should_push:
        assert force[:2] @ direction > 0
    else:
        assert not force.any()


@pytest.mark.skipif(
    not all((Path(ASSET_ROOT) / path).is_dir() for path in ("g1", "scenes/house")),
    reason="needs G1 and House assets",
)
def test_house_garage_door_clearance():
    import mujoco

    from bhddl.mujoco import CompiledScene, assemble_scene

    scene = CompiledScene.compile(assemble_scene("clean_up_dog_poop"))
    model, data = scene.model, scene.data
    right = model.joint("garage_door_1_Door001_joint")
    left = model.joint("garage_door_1_Door002_joint")
    for fraction in np.linspace(0, 1, 61):
        data.joint(right.id).qpos[0] = fraction * right.range[1]
        data.joint(left.id).qpos[0] = fraction * left.range[0]
        mujoco.mj_forward(model, data)
        for contact in data.contact:
            if contact.dist >= 0:
                continue
            a, b = sorted(model.geom(i).name for i in contact.geom)
            if a.startswith("garage_door_1_") and b.startswith("lawn_1_"):
                pytest.fail(f"{a} penetrates {b} by {-contact.dist:.6f} m at {fraction:.1%} open")


@pytest.mark.skipif(not (Path(ASSET_ROOT) / 'g1').is_dir(), reason="needs G1 and scene assets")
def test_step_clock_and_reset():
    from bhddl.mujoco import make_task
    task = make_task("tap_beer")
    with pytest.raises(RuntimeError):
        task.step()
    labels = task.reset()
    initial = task.data.qpos.copy()
    with pytest.raises(ValueError):
        task.step([np.nan])
    result = task.step(task.data.ctrl.copy())
    assert task.data.time == pytest.approx(0.02)
    assert task.tick == 1 and not result.success
    assert task.reset(seed=0) == labels
    np.testing.assert_array_equal(initial, task.data.qpos)


@pytest.mark.skipif(not (Path(ASSET_ROOT) / "g1").is_dir(), reason="needs G1 and scene assets")
def test_goal_hold_clock(monkeypatch):
    from bhddl.mujoco import make_task
    from bhddl.mujoco import task as evaluator_module
    task = make_task("tap_beer")
    task.reset()
    # Keep goal truth independent of an uncontrolled G1 falling during the hold.
    truth = True

    def evaluate(_):
        return truth, {"stage": 1, "progress": 1.0, "satisfied": [0], "unsatisfied": []}

    monkeypatch.setattr(evaluator_module, "evaluate_state", evaluate)
    evaluator = task.evaluator
    assert not evaluator.evaluate(0).success
    assert not evaluator.evaluate(99).success
    assert evaluator.evaluate(100).success
    truth = False
    assert not evaluator.evaluate(101).success
    truth = True
    assert not evaluator.evaluate(102).success
    evaluator.set_goal_hold_ticks(50)
    evaluator.reset()
    assert not evaluator.evaluate(0).success
    assert not evaluator.evaluate(49).success
    assert evaluator.evaluate(50).success
