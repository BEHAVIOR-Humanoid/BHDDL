"""Object taxonomy backed by a synset hierarchy.

Loads ``assets/output_hierarchy_properties.json`` plus ``holdout/output_hierarchy_properties.json``
(the held-out subtrees, as splices) when that folder is present.
Each node carries ``categories`` (asset folder names realising the synset; several make a
variant set), ``abilities``, per-state ``states`` parameters, ``semantic_name`` and ``abstract``.
"""
import copy
import json
import os

import networkx as nx

from bhddl.config import ASSET_REGISTRY_DIR, HOLDOUT_DIR

DEFAULT_HIERARCHY_FILE = os.path.join(ASSET_REGISTRY_DIR, "output_hierarchy_properties.json")
#: Held-out objects, as a list of splices grafted onto the main tree at load.
HOLDOUT_HIERARCHY_FILE = os.path.join(HOLDOUT_DIR, "output_hierarchy_properties.json")


def _find_synset(node, name):
    if node.get("name") == name:
        return node
    for child in node.get("children") or ():
        found = _find_synset(child, name)
        if found is not None:
            return found
    return None


def load_hierarchy_with_holdout(hierarchy_file=DEFAULT_HIERARCHY_FILE, holdout_file=HOLDOUT_HIERARCHY_FILE):
    """The hierarchy as a dict, with every held-out ``{"parent", "node"}`` splice attached
    under the parent it names (a single splice dict is accepted too)."""
    with open(hierarchy_file) as f:
        tree = json.load(f)
    if holdout_file and os.path.exists(holdout_file):
        with open(holdout_file) as f:
            holdout = json.load(f)
        for splice in holdout if isinstance(holdout, list) else [holdout]:
            parent = _find_synset(tree, splice["parent"])
            if parent is None:
                raise ValueError(f"{os.path.basename(holdout_file)}: {splice['node']['name']} hangs off "
                                 f"{splice['parent']!r}, which is not in {os.path.basename(hierarchy_file)}")
            parent.setdefault("children", []).append(splice["node"])
    return tree


class ObjectTaxonomy(object):
    def __init__(self, hierarchy_type="default", hierarchy_file=None):
        """``hierarchy_file``: path to a hierarchy JSON file, or the JSON text itself as bytes;
        defaults to the generated hierarchy plus its holdout half."""
        if hierarchy_file is None:
            hierarchy_data = json.dumps(load_hierarchy_with_holdout())
        elif isinstance(hierarchy_file, (bytes, bytearray)):
            hierarchy_data = hierarchy_file.decode()
        else:
            with open(hierarchy_file, 'r') as f:
                hierarchy_data = f.read()
        self.taxonomy = self._parse_taxonomy(hierarchy_data)

    @staticmethod
    def _parse_taxonomy(json_str):
        """Parse the hierarchy JSON into a networkx.DiGraph: classes as nodes, parent -> child edges."""

        json_obj = json.loads(json_str)

        taxonomy = nx.DiGraph()
        nodes = [(json_obj, None)]
        while len(nodes) > 0:
            next_nodes = []
            for node, parent in nodes:
                children_names = set()
                if 'children' in node:
                    for child in node['children']:
                        next_nodes.append((child, node))
                        children_names.add(child['name'])

                categories = list(node.get('categories', []))
                if 'body_name' in node and node['body_name'] not in categories:   # older files
                    categories.append(node['body_name'])
                node_attrs = {
                    'categories': categories,
                    'abilities': node.get('abilities', {}),
                    'states': node.get('states', {}),
                    'semantic_name': node.get('semantic_name'),
                    # A grouping that owns no asset folder of its own. See is_abstract.
                    'abstract': node.get('abstract', False),
                }
                taxonomy.add_node(node['name'], **node_attrs)
                for child_name in children_names:
                    taxonomy.add_edge(node['name'], child_name)
            nodes = next_nodes
        return taxonomy

    def is_abstract(self, synset):
        """True when this class only groups others (``abstract: true``): a task may name it to
        mean "any of its leaves"; it has no asset of its own."""
        return bool(self.taxonomy.nodes[synset].get('abstract', False))

    def _get_class_by_filter(self, filter_fn):
        """The single class name for which filter_fn is True, or None; ValueError on several."""
        matched = [
            class_name for class_name in self.taxonomy.nodes if filter_fn(class_name)]

        if not matched:
            return None
        elif len(matched) > 1:
            raise ValueError("Multiple classes matched: %s" %
                             ", ".join(matched))

        return matched[0]

    def is_valid_class(self, class_name):
        """Whether class_name exists in the taxonomy."""
        return self.taxonomy.has_node(class_name)

    def get_descendants(self, class_name):
        """The descendant class names of class_name."""
        assert self.is_valid_class(class_name)
        return list(nx.algorithms.dag.descendants(self.taxonomy, class_name))

    def get_leaf_descendants(self, class_name):
        """The descendant class names of class_name that are leaves."""
        return [node for node in self.get_descendants(class_name) if self.taxonomy.out_degree(node) == 0]

    def get_ancestors(self, class_name):
        """The ancestor class names of class_name."""
        assert self.is_valid_class(class_name)
        return list(nx.algorithms.dag.ancestors(self.taxonomy, class_name))

    def get_abilities(self, class_name):
        """The abilities of class_name as {ability: {param: value}}."""
        assert self.is_valid_class(class_name), f"Invalid class name: {class_name}"
        return copy.deepcopy(self.taxonomy.nodes[class_name].get('abilities', {}))

    def get_states(self, class_name):
        """Return state configuration declared for ``class_name``."""
        assert self.is_valid_class(class_name), f"Invalid class name: {class_name}"
        return copy.deepcopy(self.taxonomy.nodes[class_name].get('states', {}))

    def get_supported_states(self, class_name):
        """Return predicate state names supported by ``class_name``."""
        return set(self.get_states(class_name))

    def get_state_config(self, class_name, state):
        """Return configuration for ``state``, or ``None`` when unsupported."""
        return self.get_states(class_name).get(state)

    def get_categories(self, class_name):
        """The categories (MuJoCo body / asset folder names) that realise a synset."""
        assert self.is_valid_class(class_name)
        return list(self.taxonomy.nodes[class_name].get('categories', []))

    def get_parent(self, class_name):
        """The immediate parent class name of class_name, or None at the root."""
        assert self.is_valid_class(class_name)

        in_degree = self.taxonomy.in_degree(class_name)
        assert in_degree <= 1

        return next(self.taxonomy.predecessors(class_name)) if in_degree else None

    def is_leaf(self, class_name):
        """Whether class_name has no descendants."""
        assert self.is_valid_class(class_name), "{} is not a valid class name".format(class_name)
        return self.taxonomy.out_degree(class_name) == 0


