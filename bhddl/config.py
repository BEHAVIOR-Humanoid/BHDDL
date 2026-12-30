import os

# PATHS
PACKAGE_ROOT = os.path.dirname(__file__)
ACTIVITY_CONFIGS_PATH = os.path.join(PACKAGE_ROOT, 'activity_definitions')
#: Taxonomy, inventory and state annotations (YAML sources and generated JSON; the runtime reads the JSON).
ASSET_REGISTRY_DIR = os.path.join(PACKAGE_ROOT, 'assets')
#: The evaluation half, laid out like the package itself: held-out synsets, inventory and state
#: parameters with their generated JSON (assets/ -> holdout/) and every evaluation problem
#: (activity_definitions/<task>/problem1.bhddl -> holdout/activity_definitions/...). Optional:
#: without the folder the package knows no held-out object and no evaluation problem.
HOLDOUT_DIR = os.path.join(PACKAGE_ROOT, 'holdout')
HOLDOUT_ACTIVITY_CONFIGS_PATH = os.path.join(HOLDOUT_DIR, 'activity_definitions')
#: Assets checkout (MJCF, meshes, USD); default ../../assets from this package, override with BHDDL_ASSET_ROOT.
ASSET_ROOT = os.path.normpath(
    os.environ.get('BHDDL_ASSET_ROOT') or os.path.join(PACKAGE_ROOT, '..', '..', 'assets'))
#: The directory that holds assets/: paths recorded as "assets/..." (layout pointers, the USD
#: manifest) resolve against it.
ASSET_ROOT_PARENT = os.path.dirname(ASSET_ROOT)
TASK_TO_SCENE_MAPPING_PATH = os.path.join(PACKAGE_ROOT, 'task_to_scene_mapping.json')
PREDICATE_HIERARCHY_PATH = os.path.join(PACKAGE_ROOT, 'predicate_hierarchy.json')

# BHDDL
SUPPORTED_BHDDL_REQUIREMENTS = [':strips', ':negative-preconditions', ':typing', ':adl']


def get_definition_filename(behavior_activity, instance, domain=False):
    """`activity_definitions/<activity>/problem<instance>.bhddl`, or the same path under holdout/
    when only that one exists (the evaluation problems live there)."""
    if domain:
        return os.path.join(ACTIVITY_CONFIGS_PATH, 'domain_mujoco.bhddl')
    rel = os.path.join(behavior_activity, f"problem{instance}.bhddl")
    main, held_out = os.path.join(ACTIVITY_CONFIGS_PATH, rel), os.path.join(HOLDOUT_ACTIVITY_CONFIGS_PATH, rel)
    return held_out if not os.path.isfile(main) and os.path.isfile(held_out) else main


def get_domain_filename(domain_name):
    return os.path.join(ACTIVITY_CONFIGS_PATH, f"domain_{domain_name}.bhddl")

