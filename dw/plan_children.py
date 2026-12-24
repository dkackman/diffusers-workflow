"""The composing steps of a workflow: which steps run a child workflow, and
whether a parent does nothing but assemble its children. Shared by the plan
(`dw/plan.py`), its downloads walk (`dw/plan_downloads.py`) and its licence
walk (`dw/plan_licenses.py`) and the composed host-RAM check
(`dw/host_ram_declared.py`), and importing none of them."""

from . import references


def sub_workflow_paths(expanded):
    """`composing_steps` without the step names."""
    for _name, path, arguments in composing_steps(expanded):
        yield path, arguments


def composing_steps(expanded, include_builtin=False):
    """Every composing step with a local (non-builtin) sub-workflow - a
    `builtin:` one too with `include_builtin` - as
    (step name, path, arguments) - `expanded` has already substituted and
    expanded `for_each`, so each occurrence carries the concrete arguments
    that step actually passes the child (#341)."""
    for step in expanded.get("steps") or []:
        reference = step.get("workflow") if isinstance(step, dict) else None
        path = reference.get("path") if isinstance(reference, dict) else None
        if isinstance(path, str) and (
            include_builtin or not references.is_ref(references.BUILTIN, path)
        ):
            arguments = reference.get("arguments")
            yield (
                step.get("name"),
                path,
                arguments if isinstance(arguments, dict) else {},
            )


# Task commands that only cut or join text in memory: no model, no media, no
# loop over one, so a parent whose own steps are these plus child workflows
# has no uncosted work of its own (#1222: narration-long's `split`).
TEXT_GLUE_TASKS = frozenset({"split_takes"})


def _is_text_glue(step):
    """Whether `step` is a TEXT_GLUE_TASKS task run once (no for_each)."""
    task = step.get("task") if isinstance(step, dict) else None
    return (
        isinstance(task, dict)
        and task.get("command") in TEXT_GLUE_TASKS
        and not step.get("for_each")
    )


def only_composes_children(definition):
    """Whether every step the workflow *declares* is a `workflow` step -
    i.e. the parent does no work of its own beyond assembling children.

    Distinguishes an uncosted parent that is pure composition (#268: its
    children's figures are the whole story) from one with real uncosted work
    of its own, such as a `for_each` task step with no `cost` block (#242:
    a priced child there still leaves a genuine gap). Reads the *written*
    definition rather than `expanded`: a step that saves nothing and that
    nothing reads is elided from the run (#122), and an elided own step is
    still work the author declared - it must not be mistaken for pure
    composition just because it would not execute.
    """
    steps = definition.get("steps") or []
    if not steps:
        return False
    for step in steps:
        if _is_text_glue(step):
            continue
        reference = step.get("workflow") if isinstance(step, dict) else None
        if not isinstance(reference, dict) or not isinstance(
            reference.get("path"), str
        ):
            return False
    return True
