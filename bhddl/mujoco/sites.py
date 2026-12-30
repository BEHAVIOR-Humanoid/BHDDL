"""Maps predicates + sub-predicates to MuJoCo site names via predicate_hierarchy.json."""

import json
from pathlib import Path

from bhddl.config import PREDICATE_HIERARCHY_PATH


class PredicateManager:
    """Looks up site names for a given predicate (and optional sub-predicates)."""

    def __init__(self):
        with open(Path(PREDICATE_HIERARCHY_PATH), 'r') as f:
            self._hierarchy = json.load(f)

    def _find_predicate_node(self, hierarchy, predicate_name):
        """Recursively find a node by name."""
        if hierarchy["name"] == predicate_name:
            return hierarchy
        for child in hierarchy.get("children", []):
            result = self._find_predicate_node(child, predicate_name)
            if result is not None:
                return result
        return None

    def _get_all_descendants(self, node):
        """Collect all descendant nodes (depth-first)."""
        descendants = []
        for child in node.get("children", []):
            descendants.append(child)
            descendants.extend(self._get_all_descendants(child))
        return descendants

    def _get_leaf_descendants(self, predicate_name, hierarchy):
        """Return leaf-only descendants of a predicate node."""
        predicate_node = self._find_predicate_node(hierarchy, predicate_name)
        if predicate_node is None:
            return []
        return [n for n in self._get_all_descendants(predicate_node) if not n.get("children")]

    def get_sites_for_condition(self, predicate_name, sub_predicates=None):
        """Site names for a predicate: the union of its leaf-descendant sites, or with
        sub-predicates the intersection of theirs."""
        predicate_node = self._find_predicate_node(self._hierarchy, predicate_name)

        if not sub_predicates:
            # Union of all leaf-descendant sites + main node sites
            all_sites = set()
            for leaf in self._get_leaf_descendants(predicate_name, self._hierarchy):
                all_sites.update(leaf.get("sites", []))
            if predicate_node is not None:
                all_sites.update(predicate_node.get("sites", []))
            return sorted(all_sites)

        # Intersection of sub-predicate sites
        site_sets = []
        for sub_pred_name in sub_predicates:
            sub_node = self._find_predicate_node(predicate_node, sub_pred_name)
            if sub_node is None:
                return []
            sites = sub_node.get("sites", [])
            if not sites:
                return []
            site_sets.append(set(sites))

        if not site_sets:
            return []

        return sorted(site_sets[0].intersection(*site_sets[1:]))
