"""The plan's walks of a definition tree for what its own pipeline steps do not
name: the composing steps (which run a child workflow, and whether a parent
does nothing but assemble its children) and the weights its task steps declare
(`collect_task_weights`). Shared by the plan (`dw/plan.py`), its downloads walk
(`dw/plan_downloads.py`) and its licence walk (`dw/plan_licenses.py`) and the
composed host-RAM check (`dw/host_ram_declared.py`), and importing none of them."""

import copy
import logging

from . import references
from .pipeline_processors.h3_rules import HYBRID_WINDOWS_INPUT
from .security import validate_url

logger = logging.getLogger("dw")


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


def collect_task_weights(tree, names, files, urls, whole=None):
    """Every repo, file or URL a task step in a tree declares, appended after
    the pipeline sources and deduplicated against them - a file as a
    `(repo, filename, revision)` key in `files`. Each `task` block's
    command is looked up by name and its hook called on the block's
    arguments - expanded at the top level; a composed child's are its raw
    definition, so a `variable:` value there is no repo and gives no entry.

    A hook that raises costs its entries, never the validate: the plan
    answers what it can name, and the run still loads what it loads.
    """
    if isinstance(tree, dict):
        task = tree.get("task")
        if isinstance(task, dict) and isinstance(task.get("command"), str):
            arguments = task.get("arguments")
            _add_weights(
                _task_weights(
                    task["command"], arguments if isinstance(arguments, dict) else {}
                ),
                names,
                files,
                urls,
                whole,
            )
        chain = tree.get("chain")
        if isinstance(chain, dict) and _chain_checked(chain.get("check")):
            _add_weights(_chain_check_weights(), names, files, urls, whole)
        if _anchors_on_a_face(tree.get(HYBRID_WINDOWS_INPUT)):
            _add_weights(_face_anchor_weights(), names, files, urls, whole)
        for value in tree.values():
            collect_task_weights(value, names, files, urls, whole)
    elif isinstance(tree, list):
        for value in tree:
            collect_task_weights(value, names, files, urls, whole)


def _add_weights(entries, names, files, urls, whole=None):
    """Weight entries into the walk's lists, deduplicated: a file as a
    `(repo, filename, revision)` key, a whole repo by name, a bare URL."""
    for entry in entries:
        repo, url = entry.get("repo"), entry.get("url")
        filename = entry.get("filename")
        if isinstance(repo, str) and isinstance(filename, str):
            key = (repo, filename, entry.get("revision"))
            if key not in files:
                files.append(key)
        elif isinstance(repo, str):
            if repo not in names:
                names.append(repo)
            if whole is not None:
                whole.add(repo)
        elif repo is None and isinstance(url, str) and is_url(url):
            if url not in urls:
                urls.append(url)


def _chain_checked(check):
    """Whether a chain's `check` is on: true or an object. A reference left
    unresolved (a composed child's raw definition) is not known to be."""
    return check is True or isinstance(check, dict)


def _anchors_on_a_face(settings):
    """Whether a windowed generation's settings ask for `keystone_face`."""
    return isinstance(settings, dict) and settings.get("anchor") == "keystone_face"


def _face_anchor_weights():
    """`keystone_face` finds its face with YuNet, loaded before the call
    (`h3_windows.load_keystone_face_detector`), so the plan lists it."""
    from .tasks.face_track import required_weights

    return required_weights({})


def _chain_check_weights():
    """A checked chain's face_drop reads YuNet and SFace, fetched at run time
    like a task's (`chain_check.face_base`), so the plan lists them too."""
    from .tasks.face_drift import required_weights

    try:
        return [entry for entry in required_weights({}) if isinstance(entry, dict)]
    except Exception as error:
        logger.debug(f"required_weights for the chain check failed: {error}")
        return []


def _task_weights(command, arguments):
    # Imported here: the registry loads task modules only when a workflow has
    # a task step, so a pipeline-only validate pays nothing for it
    from .tasks.registry import required_weights_hook

    try:
        hook = required_weights_hook(command)
        entries = hook(copy.deepcopy(arguments)) if hook is not None else []
    except Exception as error:
        logger.debug(f"required_weights for task {command!r} failed: {error}")
        return []
    return [entry for entry in entries or [] if isinstance(entry, dict)]


def is_url(value):
    """Whether a string is an http(s) URL the location policy accepts."""
    if not value.startswith(("http://", "https://")):
        return False
    try:
        validate_url(value)
        return True
    except Exception:
        return False
