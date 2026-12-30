'''
This code is lightly adapted from https://github.com/pucrs-automated-planning/pddl-parser
'''

import os
import re

from bhddl.config import SUPPORTED_BHDDL_REQUIREMENTS as supported_requirements
from bhddl.config import (ACTIVITY_CONFIGS_PATH, HOLDOUT_ACTIVITY_CONFIGS_PATH, get_domain_filename,
                          get_definition_filename)
from bhddl.errors import ParseError, TaskNotFoundError


def scan_tokens(filename=None, string=None, *, lines=None, source=None):
    if filename is not None:
        with open(filename, 'r') as f:
            # Remove single line comments
            raw_str = f.read()
    elif string is not None:
        raw_str = string
    else:
        raise ValueError("No input BHDDL provided.")
    where = source or filename or "<string>"
    stack = []
    tokens = []
    for line, raw in enumerate(raw_str.splitlines(), 1):
        for token in re.findall(r'[()]|[^\s()]+', raw.split(';', 1)[0].lower()):
            if token == '(':
                stack.append((tokens, line))
                tokens = []
                if lines is not None:
                    lines[id(tokens)] = line
            elif token == ')':
                if not stack:
                    raise ParseError(f"{where}:{line}: unmatched ')'")
                parent, _ = stack.pop()
                parent.append(tokens)
                tokens = parent
            else:
                tokens.append(token)
    if stack:
        raise ParseError(f"{where}:{stack[-1][1]}: missing close parenthesis")
    if len(tokens) != 1:
        raise ParseError(f'{where}: expected exactly one top-level (define ...) form')
    return tokens[0]


def _activities():
    return sorted(d for d in os.listdir(ACTIVITY_CONFIGS_PATH)
                  if os.path.isdir(os.path.join(ACTIVITY_CONFIGS_PATH, d)))


def domain_path(domain):
    """Path of `domain_<domain>.bhddl`; TaskNotFoundError names the domains that exist."""
    path = get_domain_filename(domain)
    if not os.path.isfile(path):
        have = sorted(f[len("domain_"):-len(".bhddl")] for f in os.listdir(ACTIVITY_CONFIGS_PATH)
                      if f.startswith("domain_") and f.endswith(".bhddl"))
        raise TaskNotFoundError(f"no domain {domain!r}; available: {have}")
    return path


def problem_path(activity, index):
    """Path of `<activity>/problem<index>.bhddl`, under activity_definitions/ or holdout/;
    TaskNotFoundError names what exists instead."""
    folder = os.path.join(ACTIVITY_CONFIGS_PATH, activity)
    if not os.path.isdir(folder):
        raise TaskNotFoundError(
            f"no activity {activity!r} under {ACTIVITY_CONFIGS_PATH}; "
            f"{len(_activities())} available, e.g. {_activities()[:5]}")
    path = get_definition_filename(activity, index)
    if not os.path.isfile(path):
        folders = (folder, os.path.join(HOLDOUT_ACTIVITY_CONFIGS_PATH, activity))
        have = sorted(int(m.group(1)) for d in folders if os.path.isdir(d) for f in os.listdir(d)
                      for m in [re.fullmatch(r"problem(\d+)\.bhddl", f)] if m)
        raise TaskNotFoundError(f"{activity!r} has no problem {index}; it has {have}")
    return path


def parse_domain(domain):
    domain_filename = domain_path(domain)
    tokens = scan_tokens(filename=domain_filename)
    if isinstance(tokens, list) and tokens and tokens.pop(0) == 'define':
        domain_name = 'unknown'
        requirements = []
        types = []
        actions = []
        predicates = {}
        while tokens:
            group = tokens.pop(0)
            t = group.pop(0)
            if t == 'domain':
                domain_name = group[0]
            elif t == ':requirements':
                for req in group:
                    if not req in supported_requirements:
                        raise ParseError('Requirement %s not supported' % req)
                requirements = group
            elif t == ':predicates':
                declared = parse_predicates(group)
                twice = sorted(set(declared) & set(predicates))
                if twice:
                    raise ParseError('Predicate %s defined multiple times' % ', '.join(twice))
                predicates.update(declared)
            elif t == ':types':
                types = group
            elif t == ':action':
                name = group.pop(0)
                for act in actions:
                    if act.name == name:
                        raise ParseError(
                            'Action %s is defined multiple times' % name)
                actions.append(parse_action(group))
            else:
                raise ParseError('%s is not recognized in domain' % t)
        return domain_name, requirements, types, actions, predicates
    else:
        raise ParseError('File %s does not match domain pattern' %
                        domain_filename)


def parse_predicates(group):
    """The ``:predicates`` section as {name: {parameter: type}}, in declaration order."""
    predicates = {}
    for pred in group:
        predicate_name = pred.pop(0)
        if predicate_name in predicates:
            raise ParseError('Predicate %s defined multiple times' % predicate_name)
        arguments = {}
        untyped_variables = []
        while pred:
            t = pred.pop(0)
            if t == '-':
                if not untyped_variables:
                    raise ParseError('Unexpected hyphen in predicates')
                var_type = pred.pop(0)
                while untyped_variables:
                    arguments[untyped_variables.pop(0)] = var_type
            else:
                untyped_variables.append(t)
        while untyped_variables:
            arguments[untyped_variables.pop(0)] = 'object'
        predicates[predicate_name] = arguments
    return predicates


def parse_action(group):
    name = group.pop(0)
    if not isinstance(name, str):
        raise ParseError('Action without name definition')
    parameters = []
    positive_preconditions = []
    negative_preconditions = []
    add_effects = []
    del_effects = []
    while group:
        t = group.pop(0)
        if t == ':parameters':
            if not isinstance(group, list):
                raise ParseError('Error with %s parameters' % name)
            parameters = []
            untyped_parameters = []
            p = group.pop(0)
            while p:
                t = p.pop(0)
                if t == '-':
                    if not untyped_parameters:
                        raise ParseError(
                            'Unexpected hyphen in %s parameters' % name)
                    param_type = p.pop(0)
                    while untyped_parameters:
                        parameters.append(
                            [untyped_parameters.pop(0), param_type])
                else:
                    untyped_parameters.append(t)
            while untyped_parameters:
                parameters.append([untyped_parameters.pop(0), 'object'])
        elif t == ':precondition':
            split_predicates(group.pop(0), positive_preconditions,
                             negative_preconditions, name, ' preconditions')
        elif t == ':effect':
            split_predicates(group.pop(0), add_effects,
                             del_effects, name, ' effects')
        else:
            raise ParseError('%s is not recognized in action' % t)
    return Action(name, parameters, positive_preconditions, negative_preconditions, add_effects, del_effects)


def parse_problem(behavior_activity, activity_definition, domain_name, predefined_problem=None, *, lines=None):
    lines = {} if lines is None else lines
    if predefined_problem is not None:
        where = f"<{behavior_activity} problem {activity_definition}>"
        tokens = scan_tokens(string=predefined_problem, lines=lines, source=where)
    else:
        where = problem_path(behavior_activity, activity_definition)
        tokens = scan_tokens(filename=where, lines=lines)
    if not isinstance(tokens, list) or tokens[:1] != ["define"]:
        raise ParseError(f"{where}: expected (define ...)")
    problem_name = "unknown"
    objects, initial_state, goal_state = {}, [], []
    seen = set()
    # Keep the original traversal order for deterministic binding.
    for group in reversed(tokens[1:]):
        location = f"{where}:{lines.get(id(group), 1)}"
        if not isinstance(group, list) or not group or not isinstance(group[0], str):
            raise ParseError(f"{location}: expected a named section, got {group!r}")
        head, *args = group
        if head in seen:
            raise ParseError(f"{location}: duplicate {head} section")
        seen.add(head)
        if head in ("problem", ":domain"):
            if len(args) != 1 or not isinstance(args[0], str):
                raise ParseError(f"{location}: {head} requires one name")
            if head == "problem":
                problem_name = args[0]
            elif args[0] != domain_name:
                raise ParseError(f"{location}: expected :domain {domain_name}, got {args[0]}")
        elif head == ":requirements":
            continue
        elif head == ":objects":
            names = []
            terms = iter(args)
            for name in terms:
                if not isinstance(name, str):
                    raise ParseError(f"{location}: expected a name in :objects, got {name!r}")
                if name == "-":
                    kind = next(terms, None)
                    if not names or not isinstance(kind, str) or kind == "-":
                        raise ParseError(f"{location}: :objects expects 'name ... - type'")
                    _declare_objects(objects, kind, names, location)
                    names = []
                else:
                    names.append(name)
            if names:
                _declare_objects(objects, "object", names, location)
        elif head == ":init":
            initial_state = args
        elif head == ":goal":
            if (len(args) != 1 or not isinstance(args[0], list)
                    or not args[0] or args[0] == ["and"]):
                raise ParseError(f"{location}: :goal needs one expression, wrap multiple goals in (and ...)")
            package_predicates(args[0], goal_state, "", "goals")
        else:
            raise ParseError(f"{location}: unknown section {head!r}")
    return problem_name, objects, initial_state, goal_state


def _declare_objects(objects, type_name, names, where):
    declared = {name for group in objects.values() for name in group}
    for name in names:
        if name in declared:
            raise ParseError(f"{where}: object {name} declared twice in :objects")
        declared.add(name)
    objects.setdefault(type_name, []).extend(names)


def split_predicates(group, pos, neg, name, part):
    if not isinstance(group, list):
        raise ParseError('Error with ' + name + part)
    if group[0] == 'and':
        group.pop(0)
    else:
        group = [group]
    for predicate in group:
        if predicate[0] == 'not':
            if len(predicate) != 2:
                raise ParseError('Unexpected not in ' + name + part)
            neg.append(predicate[-1])
        else:
            pos.append(predicate)


def package_predicates(group, goals, name, part):
    if not isinstance(group, list):
        raise ParseError('Error with ' + name + part)
    if group[0] == 'and':
        group.pop(0)
    else:
        group = [group]
    for predicate in group:
        goals.append(predicate)


class Action(object):

    def __init__(self, name, parameters, positive_preconditions, negative_preconditions, add_effects, del_effects):
        self.name = name
        self.parameters = parameters
        self.positive_preconditions = positive_preconditions
        self.negative_preconditions = negative_preconditions
        self.add_effects = add_effects
        self.del_effects = del_effects

    def __str__(self):
        return 'action: ' + self.name + \
            '\n  parameters: ' + str(self.parameters) + \
            '\n  positive_preconditions: ' + str(self.positive_preconditions) + \
            '\n  negative_preconditions: ' + str(self.negative_preconditions) + \
            '\n  add_effects: ' + str(self.add_effects) + \
            '\n  del_effects: ' + str(self.del_effects) + '\n'

    def __eq__(self, other):
        return self.__dict__ == other.__dict__



