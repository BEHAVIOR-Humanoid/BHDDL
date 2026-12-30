"""`python -m bhddl.mujoco.states` prints the state catalogue as a Markdown table."""
from bhddl.mujoco.states import registry

print(registry.catalog_markdown())
