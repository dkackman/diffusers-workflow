"""The plan's `licenses`: the terms a run's models are licensed under, as the
catalog declares them (#2020).

A workflow declares its terms as a top-level `license` string - documentation,
so it is one of the plan's DOCUMENTATION_KEYS and never moves the fingerprint.
A run loads the models of every workflow it composes, so the plan collects the
root's `license` first, then each composed child's in the order the expansion
composes them, depth first - a 'preference:' step is already rewritten to the
workflow it resolved to (dw/workflow_preferences.py), so a preference-resolved
target is read like any other child. Each distinct string is kept once, where
it was first seen.

Nothing here knows a model or a licence: it relays the strings the catalog
declares, as the estimate relays a `cost` block.
"""

from .plan_downloads import _sub_workflow_paths


def plan_licenses(definition, nested):
    """The distinct `license` strings of `definition` and of every child
    `nested` (plan._Nested, over the same workflow and arguments) composes,
    in first-seen order; empty when none declares one."""
    found = []
    _collect(definition, nested, found)
    return list(dict.fromkeys(found))


def _collect(definition, nested, found):
    license_ = definition.get("license") if isinstance(definition, dict) else None
    if isinstance(license_, str) and license_:
        found.append(license_)
    try:
        expanded = nested.workflow.expanded_definition(nested.arguments)
    except Exception:  # noqa: BLE001 - validation reports an unexpandable workflow
        return
    for path, step_arguments in _sub_workflow_paths(expanded):
        # None when the child cannot be opened or is past the nesting bound,
        # which the plan's other readers already report
        opened = nested._child(path, step_arguments)
        if opened is not None:
            child, _, child_nested = opened
            _collect(child.workflow_definition, child_nested, found)
