"""The plan's `licenses`: the terms a run's models are licensed under, as the
catalog and the task commands declare them (#2020, #2356).

A workflow declares its terms as a top-level `license` string - documentation,
so it is one of the plan's DOCUMENTATION_KEYS and never moves the fingerprint.
A run loads the models of every workflow it composes, so the plan collects the
root's `license` first, then each composed child's in the order the expansion
composes them, depth first - a 'preference:' step is already rewritten to the
workflow it resolved to (dw/workflow_preferences.py), so a preference-resolved
target is read like any other child. Each distinct string is kept once, where
it was first seen.

A task command that loads weights with their own terms has no workflow to
declare them, so its module does (`license_terms` on its registration,
`dw/tasks/registry.py`), by the step's arguments; a task step that is elided
runs nothing and adds nothing. A workflow's lines come before its task steps'.

Nothing here knows a model or a licence: it relays what is declared, as the
estimate relays a `cost` block.
"""

import copy
import logging

from .elision import elide_unreferenced_steps
from .plan_children import sub_workflow_paths

logger = logging.getLogger("dw")


def plan_licenses(definition, nested):
    """The distinct license lines of `definition` and of every child `nested`
    (plan._Nested, over the same workflow and arguments) composes - each
    workflow's `license`, then its task steps' - in first-seen order; empty
    when none declares one."""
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
    _collect_tasks(expanded, found)
    for path, step_arguments in sub_workflow_paths(expanded):
        # None when the child cannot be opened or is past the nesting bound,
        # which the plan's other readers already report
        opened = nested._child(path, step_arguments)
        if opened is not None:
            child, _, child_nested = opened
            _collect(child.workflow_definition, child_nested, found)


def _collect_tasks(expanded, found):
    """The terms each task step that runs declares for the weights it loads."""
    kept, _ = elide_unreferenced_steps(expanded.get("steps"))
    for step in kept or []:
        task = step.get("task") if isinstance(step, dict) else None
        if not isinstance(task, dict):
            continue
        arguments = task.get("arguments")
        license_ = _task_license(
            task.get("command"), arguments if isinstance(arguments, dict) else {}
        )
        if license_:
            found.append(license_)


def _task_license(command, arguments):
    # Imported here, as in plan_children: the registry loads task modules only
    # for a workflow that has a task step
    from .tasks.registry import license_terms_hook

    try:
        hook = license_terms_hook(command)
        return hook(copy.deepcopy(arguments)) if hook is not None else None
    except Exception as error:  # noqa: BLE001 - costs the line, never the validate
        logger.debug(f"license_terms for task {command!r} failed: {error}")
        return None
