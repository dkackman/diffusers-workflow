"""One modular pipeline's `load_components()` call, checked (#1219, #1877).

diffusers' `ModularPipeline.load_components` catches whatever a component's
`spec.load()` raises and only logs "Failed to create component X", leaving X
None; the first block to touch X then dies with an error that points away from
the cause (`NoneType`, a missing LoRA adapter). `load_checked` reads the set of
components the call is asked to load before it runs, and fails the load with
one error naming every one still None after it - its repo and the error
diffusers swallowed, read off that warning. An out-of-memory keeps its own
advice (#1219). One left None because the Hub could not be reached is retried
from the local cache before that (#1877, `dw.hub_outage`). What diffusers skips
on purpose stays tolerated: a spec with no pretrained path, a component a
`workflow=` selection leaves out, and one already registered (reused from an
earlier step, or a quantized-cache hit).

`names_to_load` and `per_component` read the call the way diffusers does;
`dw.quantized_cache` and `dw.plan_downloads` share them.
"""

import logging
import re

from . import hub_outage

logger = logging.getLogger("dw")

# ComponentSpec fields a load_components() keyword overrides, as diffusers
# reads them (ComponentSpec.load)
SPEC_FIELDS = ("pretrained_model_name_or_path", "subfolder", "revision", "variant")


def per_component(arguments, name):
    """The keywords diffusers' load_components() hands one component: a dict
    value is per name with a `default`, any other value is for all of them."""
    resolved = {}
    for key, value in arguments.items():
        if not isinstance(value, dict):
            resolved[key] = value
        elif name in value:
            resolved[key] = value[name]
        elif "default" in value:
            resolved[key] = value["default"]
    return resolved


def names_to_load(pipeline, arguments):
    """The components load_components() is about to load, as it chooses them."""
    specs = pipeline._component_specs
    workflow = arguments.get("workflow")
    expected = None
    if workflow is not None:
        expected = {
            spec.name
            for spec in pipeline.blocks.get_workflow(workflow).expected_components
        }
    registered = {name for name in specs if getattr(pipeline, name, None) is not None}
    return choose_names(specs, arguments.get("names"), expected, registered)


def choose_names(specs, names, expected, registered):
    """load_components()'s choice of components, given what it reads off the
    pipeline: its component `specs` by name, the call's `names` (None for
    every spec it can load), the `expected` component names of the call's
    `workflow` (None for no `workflow`) and the names already `registered` on
    the pipeline. The live load (`names_to_load`) and the host-RAM gate, which
    has only the definition (dw/host_ram_declared.py, #1905), both choose
    through it."""
    if names is None:
        names = [
            name
            for name, spec in specs.items()
            if spec.default_creation_method == "from_pretrained"
            and spec.pretrained_model_name_or_path is not None
            and name not in registered
        ]
    elif isinstance(names, str):
        names = [names]
    if expected is not None:
        names = [name for name in names if name in expected]
    return [name for name in names if name in specs]


def folder_source(repo, component, resolved):
    """The `(repo, subfolder, revision, variant, component)` of a component
    `load_components` moves to `repo`, from its `resolved` keywords (#1835):
    its own `subfolder` (`""` is the repo root), or with none the folder
    named as the component, where its spec puts it (#1899). None when a part
    is not shaped to look up: they come from the request, so neither may
    climb out of the repo's cache folder."""
    subfolder = resolved.get("subfolder", str(component))
    revision = resolved.get("revision")
    variant = resolved.get("variant")
    if not isinstance(subfolder, str):
        return None
    revision = revision if isinstance(revision, str) and revision else None
    for part in (subfolder, revision or ""):
        if part and not (
            re.fullmatch(r"[\w.\-]+(/[\w.\-]+)*/?", part)
            and not {".", ".."} & set(part.split("/"))
        ):
            return None
    return (
        repo,
        subfolder.rstrip("/"),
        revision,
        variant if isinstance(variant, str) else None,
        str(component),
    )


# diffusers' warnings for a component whose load it caught and swallowed: the
# ordinary one, and the one for a remote-code component from another repo.
# Leading whitespace and a quoted name tolerated: the wording is diffusers'
# own, and a newline before it would defeat a bare match
_FAILED_COMPONENT = re.compile(
    r"\s*(?:Failed to create component [`']?(\S+?)[`']?:"
    r"|Failed to load component `(\S+?)`)"
)
_TRACEBACK_HEAD = "Traceback (most recent call last):"
_SWALLOWED_DETAIL_CHARS = 400


def _swallowed_error(message):
    """The exception line(s) a diffusers "Failed to create component" warning
    carries: the unindented text after the last traceback's frames, on one
    line. Without a traceback, the warning's own first line."""
    head, separator, tail = message.rpartition(_TRACEBACK_HEAD)
    if not separator:
        return message.strip().splitlines()[0].strip()
    lines = tail.splitlines()
    start = next(
        (i for i, line in enumerate(lines) if line.strip() and not line[0].isspace()),
        None,
    )
    if start is None:
        return "no exception was recorded"
    detail = " ".join(line.strip() for line in lines[start:] if line.strip())
    if len(detail) > _SWALLOWED_DETAIL_CHARS:
        detail = detail[:_SWALLOWED_DETAIL_CHARS] + "..."
    return detail


def _is_oom(message):
    lowered = message.lower()
    return "outofmemoryerror" in lowered or "out of memory" in lowered


class _SwallowedFailures(logging.Handler):
    """Diffusers' modular `load_components` catches whatever a component's load
    raises and only logs "Failed to create component X", leaving X unset - the
    job then dies later, at the first block that touches X, with an error that
    points away from the cause. This keeps each failed component's swallowed
    error so `load_checked` can fail the load naming it."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.errors = {}
        self.messages = {}
        self.oom = []

    def emit(self, record):
        try:
            message = record.getMessage()
        except Exception:
            return
        match = _FAILED_COMPONENT.match(message)
        if match is None:
            return
        name = match.group(1) or match.group(2)
        self.errors[name] = _swallowed_error(message)
        # Whole, for the Hub-outage test: the shortened text is for display
        self.messages[name] = message
        if _is_oom(message) and name not in self.oom:
            self.oom.append(name)


def _asked_to_load(pipeline, arguments):
    """The components this load_components() call has to leave loaded, read
    before it runs (the default set filters on "still None"): what diffusers
    will load, less the specs it skips on purpose - no pretrained path, or not
    created from_pretrained. None where the pipeline has no specs to read."""
    specs = getattr(pipeline, "_component_specs", None)
    if not isinstance(specs, dict):
        return None
    try:
        names = names_to_load(pipeline, arguments)
    except Exception as e:
        # diffusers raises its own error for an argument this can't read
        logger.debug(f"Could not read the components to load: {e}")
        return None
    return [
        name
        for name in names
        if specs[name].pretrained_model_name_or_path
        and specs[name].default_creation_method == "from_pretrained"
    ]


def _component_fields(spec, arguments, name):
    """The spec fields one component loads with, the call's overrides applied."""
    fields = {field: getattr(spec, field, None) for field in SPEC_FIELDS}
    fields.update(
        per_component({k: v for k, v in arguments.items() if k in SPEC_FIELDS}, name)
    )
    return fields


def _component_source(spec, arguments, name):
    """`repo` or `repo@revision` (and `/subfolder`) one component loads from."""
    fields = _component_fields(spec, arguments, name)
    source = str(fields["pretrained_model_name_or_path"])
    if fields["subfolder"]:
        source += f"/{fields['subfolder']}"
    if fields["revision"]:
        source += f" at revision {fields['revision']}"
    return source


def _raise_failed(pipeline, arguments, asked, handler):
    """One RuntimeError for every component this load asked for that is still
    None, naming each, where it loads from and what diffusers swallowed. A
    swallowed out-of-memory keeps its own advice (#1219)."""
    failed = list(handler.oom)
    if asked is not None:
        failed += [
            name
            for name in asked
            if name not in failed and getattr(pipeline, name, None) is None
        ]
    if not failed:
        return
    oom = [name for name in failed if name in handler.oom]
    parts = []
    if oom:
        parts.append(
            f"CUDA out of memory while loading component(s) {', '.join(oom)}: the "
            "component was not loaded. Free GPU memory first, e.g. add "
            "release_models to earlier steps, or quantize/offload the component."
        )
    others = [name for name in failed if name not in handler.oom]
    if others:
        specs = pipeline._component_specs
        lines = [
            f"{name} from {_component_source(specs[name], arguments, name)}: "
            + handler.errors.get(name, "diffusers left it unset and logged no error")
            for name in others
        ]
        parts.append(f"Component(s) failed to load: {'; '.join(lines)}")
    raise RuntimeError(" ".join(parts))


def _load_capturing(pipeline, arguments):
    """`pipeline.load_components(**arguments)`, returning what it swallowed."""
    handler = _SwallowedFailures()
    diffusers_logger = logging.getLogger("diffusers")
    previous_level = diffusers_logger.level
    if previous_level == logging.NOTSET or previous_level > logging.WARNING:
        diffusers_logger.setLevel(logging.WARNING)
    diffusers_logger.addHandler(handler)
    try:
        pipeline.load_components(**arguments)
    finally:
        diffusers_logger.removeHandler(handler)
        diffusers_logger.setLevel(previous_level)
    return handler


def _unreachable(pipeline, arguments, asked, handler):
    """The asked-for components left unset because the Hub could not be
    reached, read off diffusers' whole swallowed message, that a cache-only
    retry hasn't been tried for (the call didn't set `local_files_only`)."""
    return [
        name
        for name in asked
        if getattr(pipeline, name, None) is None
        and name not in handler.oom
        and name in handler.messages
        and not per_component(arguments, name).get("local_files_only")
        and hub_outage.is_connection_message(handler.messages[name])
    ]


def _retry_unreachable(pipeline, arguments, asked, handler):
    """Load once more from the local cache only what failed because the Hub
    could not be reached (#1877). A component the retry loads is reported as
    `hub_unreachable_cached`; one it can't is "not fully in the local cache",
    with the Hub error it first failed on."""
    if asked is None:
        return
    names = _unreachable(pipeline, arguments, asked, handler)
    if not names:
        return
    logger.warning(
        f"The Hub was unreachable loading {', '.join(names)}; retrying from the "
        "local cache"
    )
    retry_arguments = {
        key: value
        for key, value in arguments.items()
        if key not in ("names", "workflow", "local_files_only")
    }
    retry = _load_capturing(
        pipeline, {**retry_arguments, "names": names, "local_files_only": True}
    )
    specs = pipeline._component_specs
    for name in names:
        fields = _component_fields(specs[name], arguments, name)
        repo, revision = fields["pretrained_model_name_or_path"], fields["revision"]
        if getattr(pipeline, name, None) is not None:
            handler.errors.pop(name, None)
            hub_outage.report_cached(
                name, repo, revision, fields["subfolder"], arguments.get("cache_dir")
            )
        elif name in retry.oom:
            handler.oom.append(name)
        else:
            network = hub_outage.connection_error_line(handler.messages[name])
            not_cached = hub_outage.not_cached_message(
                repo, revision, retry.errors.get(name)
            )
            handler.errors[name] = f"{not_cached} (the Hub error: {network.strip()})"


def load_checked(pipeline, arguments):
    """`pipeline.load_components`, failing the load when a component it was
    asked for is left unset - diffusers swallows a component's load error and
    only logs it, and the job would otherwise die later on the missing one. A
    component the Hub being unreachable left unset is retried from the local
    cache first (`dw.hub_outage`)."""
    asked = _asked_to_load(pipeline, arguments)
    handler = _load_capturing(pipeline, arguments)
    _retry_unreachable(pipeline, arguments, asked, handler)
    _raise_failed(pipeline, arguments, asked, handler)
