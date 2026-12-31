"""The task command registry: `register_command` and the tables it fills.

Split from `dw/tasks/task.py` so a task module can register its own handler
(`dw/tasks/beats.py`) without growing that file or importing it, which would
be a cycle - task.py imports this module and every self-registering task
module, and re-exports the tables under their old names.

A command's validate-time rules - its argument domains and choices, its
cross-argument check, the arguments that name a file to read - are declared
on its registration too (#692). `TASK_ARGUMENT_DOMAINS`,
`TASK_ARGUMENT_CHOICES` and `TASK_MEDIA_ARGUMENTS` are `RegistryTable` views
of them, so a command cannot be registered and miss a table: before, each was
a hand-kept dict, and a command left out of one lost that check silently.

This module imports nothing from `dw`: `dw/locations.py` reads its tables,
and the task modules import the location policy, so a task import from here
(even a lazy one - grimp counts those) is a cycle. A task module it needs
something from registers that thing here instead (`register_command`,
`register_weights_fallback`), or is named by a dotted path and imported
when a lookup needs it.
"""

import importlib
import logging
from collections.abc import Mapping
from types import MappingProxyType
from typing import Callable, Dict

logger = logging.getLogger("dw")


# Command registry: maps command names to handler functions
_COMMAND_REGISTRY: Dict[str, Callable] = {}

# What each command's arguments actually are. The handlers forward
# **arguments into an implementation function, so that function's signature
# is the command's argument schema - registering its dotted path here (a
# string, to preserve the lazy-import discipline) lets the introspection
# layer read the same signature the runtime calls. 'provided' names the
# parameters the dispatch supplies itself, which are not workflow arguments.
_COMMAND_INFO: Dict[str, dict] = {}

# command -> the validate-time rules its registration declared: any of
# 'domains', 'choices', 'static_check', 'media_arguments' and
# 'whole_numbers'. Kept apart from
# _COMMAND_INFO, whose entries describe the signature and stay plain data
_COMMAND_RULES: Dict[str, dict] = {}

# The module whose import registers every command - itself, and each
# self-registering task module through its own import lines
_REGISTERING_MODULE = "dw.tasks.task"

# command -> its `required_weights(arguments)` hook, for the names that are
# commands of a workflow step but not registrations: `process_image`'s
# processors, dispatched by dw/tasks/image_utils.py from its own table. That
# module registers a resolver here when it is imported (which importing
# _REGISTERING_MODULE does), so this module never imports it: it imports
# torch and the media loaders, which import the location policy, which
# imports this module - a cycle the architecture ratchet counts
_WEIGHTS_FALLBACKS: list = []


class RegistryTable(Mapping):
    """A read-only {command: value} view of one rule the registrations declare.

    Built on each read rather than once at import: a table read before a
    self-registering module was imported would otherwise come out without
    its commands. Reading imports `dw.tasks.task` first - the module every
    registration is reached through, and the path validation takes - so the
    view is never partial. A value that is a dict is handed out read-only.
    """

    def __init__(self, rule):
        self._rule = rule

    def _table(self):
        importlib.import_module(_REGISTERING_MODULE)
        return {
            command: (
                MappingProxyType(rules[self._rule])
                if isinstance(rules[self._rule], dict)
                else rules[self._rule]
            )
            for command, rules in _COMMAND_RULES.items()
            if self._rule in rules
        }

    def __getitem__(self, command):
        return self._table()[command]

    def __iter__(self):
        return iter(self._table())

    def __len__(self):
        return len(self._table())

    def __repr__(self):
        return f"RegistryTable({self._rule!r}, {self._table()!r})"


def _named_arguments(**rules):
    """The rules that are a list of argument names, as tuples, without the
    empty ones."""
    return {rule: tuple(names) for rule, names in rules.items() if names}


COST_KEYS = ("fixed_seconds", "per_input_second")


def _checked_cost(command_name, cost, consumes_device):
    """A declared task rate as a plain dict, or None - refused when the
    command runs a model or the rate is not two non-negative numbers."""
    if cost is None:
        return None
    if consumes_device:
        raise ValueError(
            f"{command_name}: a command that consumes a device runs a model, "
            "whose time the catalog measures - it may not declare a cost"
        )
    if not isinstance(cost, dict) or set(cost) != set(COST_KEYS):
        raise ValueError(f"{command_name}: cost must name exactly {COST_KEYS}")
    for key in COST_KEYS:
        value = cost[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"{command_name}: cost {key} must be a number >= 0")
    return {key: float(cost[key]) for key in COST_KEYS}


def _command_rules(
    cost,
    domains,
    choices,
    static_check,
    required_weights,
    media_alternatives=None,
    result_kind=None,
    outputs=(),
    license_terms=None,
):
    """The value rules a command registers with, each only when given.

    `register_command` takes them by these names (the file, still, weight
    file and whole-number ones are built by `_named_arguments`):

    Args:
        domains: {argument: domain} - the numeric domain of each argument
            whose range is not a judgement call (`dw/task_domains.py`'s
            POSITIVE, NON_NEGATIVE, ...), refused at validation and read by
            the command's own run-time `check_arguments`
        choices: {argument: (values...)} - the literal values an argument
            accepts, refused at validation and listed by `get_task`
        static_check: `arguments -> [(argument, message)]` - the command's
            cross-argument rules a literal workflow can break before it runs
            (`task_problems.cuts_errors`), called by `task_argument_errors`
            with the step's expanded arguments
        media_arguments: Names of arguments that name a file to read but not
            by the media-key convention (`dw/locations.py`) - confined like
            a media key at validation (#630)
        still_arguments: Names of arguments that load one still picture, a
            video file named for one is refused at validation (#1893)
        weight_file_arguments: Names of arguments that name a file inside
            the command's model repo (a `filename` the Hub download
            joins onto the cache) - refused at validation unless a plain relative
            name, like a `weight_name` (`dw/locations.py`,
            GHSA-ch56-2p9f-95cg)
        whole_numbers: Names of the arguments with a domain that the command
            reads as whole numbers (`task_domains.whole_number`): 3, 3.0,
            "3" and "3.0" are 3, and 3.5 is refused - at validation as at
            run time. Every other argument with a domain is a real number
        required_weights: Dotted path to the task module's
            `required_weights(arguments)` - the hub repos the command fetches,
            listed in the plan's `downloads_required` (`dw/tasks/weights.py`,
            #975). A string, so the plan path imports the module only for a
            workflow that has the command
        license_terms: Dotted path to the task module's
            `license_terms(arguments)` - the sentence stating the terms of the
            weights this call loads, or None when they carry none worth
            quoting. Relayed in `plan.licenses` (`dw/plan_licenses.py`, #2356)
        cost: {"fixed_seconds": F, "per_input_second": R} - the declared rate
            a task-only workflow's plan prices this command at before it has
            run history of its own (`dw/task_rate_pricing.py` `task_rate_price`,
            #1619): F seconds plus R seconds for every second of input media.
            Only a command that runs no model may declare one - a model's
            time is the catalog's to measure, so `consumes_device=True` with
            a cost is refused here. Read as `RegistryTable("cost")`
        media_alternatives: {argument: {kind: command}} - a media kind
            ("image" or "video") the argument refuses at validation, and the
            command that takes that kind instead, named in the refusal
            (`dw/media_alternatives.py`, #2052): `matte_video`'s
            {"video": {"image": "remove_background"}}
        result_kind: "image" or "video" - the media kind the command hands on
            to a `previous_result:` reference when its step declares no
            `result.content_type`, so validate can refuse it where a
            `media_alternatives` argument does not take that kind (#2052):
            `video_frames`' frames are a clip. A `result_content_type` of
            `video/...` declares "video" itself. Read as `TASK_RESULT_KINDS`
        outputs: The keys of a command that returns several named values,
            each `"key"` or `"key (when it is there)"` - `get_task` lists them
            with the `previous_result:<step>.<key>` form a later step reads
            one by (#2221). Read as `TASK_OUTPUTS`
    """
    rules = {}
    if result_kind:
        rules["result_kind"] = result_kind
    if outputs:
        rules["outputs"] = tuple(outputs)
    if media_alternatives:
        rules["media_alternatives"] = {
            argument: dict(kinds) for argument, kinds in media_alternatives.items()
        }
    if domains:
        rules["domains"] = dict(domains)
    if choices:
        rules["choices"] = {name: tuple(values) for name, values in choices.items()}
    if static_check is not None:
        rules["static_check"] = static_check
    if required_weights:
        rules["required_weights"] = required_weights
    if license_terms:
        rules["license_terms"] = license_terms
    if cost is not None:
        rules["cost"] = cost
    return rules


_RESULT_KINDS = ("image", "video")


def _checked_result_kind(command_name, result_kind, result_content_type):
    """The media kind a command hands on: the one it declares, else "video"
    for a `video/...` `result_content_type` - refused when it is neither
    kind or contradicts that content type."""
    implied = None
    if isinstance(result_content_type, str):
        implied = result_content_type.split("/", 1)[0]
        implied = implied if implied in _RESULT_KINDS else None
    if result_kind is None:
        return implied
    if result_kind not in _RESULT_KINDS:
        raise ValueError(
            f"{command_name}: result_kind must be one of {_RESULT_KINDS}, "
            f"not {result_kind!r}"
        )
    if implied is not None and implied != result_kind:
        raise ValueError(
            f"{command_name}: result_kind {result_kind!r} contradicts "
            f"result_content_type {result_content_type!r}"
        )
    return result_kind


def _command_info(
    implementation,
    provided,
    returns,
    result_content_type,
    assessment,
    summary,
    parameter_descriptions,
):
    """The `get_task` record of a registered command."""
    info = {
        "kind": "command",
        "implementation": implementation,
        "provided": tuple(provided),
        "returns": returns,
    }
    if result_content_type:
        info["result_content_type"] = result_content_type
    if assessment:
        info["assessment"] = True
    if summary:
        info["summary"] = summary
    if parameter_descriptions:
        info["parameter_descriptions"] = dict(parameter_descriptions)
    return info


def register_command(
    command_name: str,
    implementation=None,
    provided=(),
    consumes_device=False,
    returns="artifact",
    summary=None,
    parameter_descriptions=None,
    assessment=False,
    domains=None,
    choices=None,
    static_check=None,
    media_arguments=(),
    still_arguments=(),
    weight_file_arguments=(),
    whole_numbers=(),
    required_weights=None,
    result_content_type=None,
    cost=None,
    media_alternatives=None,
    result_kind=None,
    outputs=(),
    license_terms=None,
):
    """
    Decorator to register a command handler function.

    Args:
        command_name: The command name to register
        implementation: Dotted path to the function whose signature defines
            the command's arguments (None for a command that consumes a
            free-form dict)
        provided: Parameter names the dispatch supplies itself
        consumes_device: True for a handler that calls task.device_for(arguments)
            itself, to pick the accelerator a model-backed task runs on. False
            (the default) is for a task that runs no model: device is a
            universal argument (dw/introspection.py), so the handler drops it
            rather than pass it on to the implementation (#185)
        returns: "artifact" (the default - an image/video/audio/frames object
            `Result.save` knows how to write), "scalar" for a bare number with
            no file to save (`judge`; a `result` block on it is refused in
            `validation_errors`, dw/scalar_result_validation.py, #212), or
            "json" for a JSON-safe dict (the assessment probes,
            `attribute_voices`): its `result` may only be `application/json`
        summary: Overrides the command's `get_task` summary, which otherwise
            reads the implementation's docstring - for a command that runs
            its implementation per video frame (`image_ops.per_frame`), whose
            docstring describes the single frame (#366, #383)
        parameter_descriptions: Overrides one or more of the implementation's
            per-parameter `get_task` descriptions by name, for the same reason
        assessment: True for an assessment probe (`dw/tasks/assess.py`) - a
            command that measures a finished cut, listed in `list_tasks`'
            `assessment`. Declared, not inferred from `returns="json"` (#485)
        result_content_type: The one content type the command's `result` may
            name, for a command that writes a single fixed container
            (`export_timeline`'s .otioz): any other is refused at validation
            (dw/scalar_result_validation.py, #1302) rather than saved as an
            extensionless file
        domains, choices, static_check, media_arguments, still_arguments,
        weight_file_arguments, whole_numbers, required_weights, cost,
        media_alternatives, result_kind, outputs, license_terms: The
            command's value rules - each is described on `_command_rules`

    Returns:
        Decorator function
    """

    cost = _checked_cost(command_name, cost, consumes_device)
    result_kind = _checked_result_kind(command_name, result_kind, result_content_type)
    rules = _command_rules(
        cost,
        domains,
        choices,
        static_check,
        required_weights,
        media_alternatives,
        result_kind,
        outputs,
        license_terms,
    ) | _named_arguments(
        media_arguments=media_arguments,
        still_arguments=still_arguments,
        weight_file_arguments=weight_file_arguments,
        whole_numbers=whole_numbers,
    )

    def decorator(func: Callable) -> Callable:
        if consumes_device:
            handler = func
        else:

            def handler(task, arguments, previous_pipelines, _func=func):
                if isinstance(arguments, dict):
                    arguments.pop("device", None)
                return _func(task, arguments, previous_pipelines)

            # get_task reads a free-form command's summary off the handler (#2230)
            handler.__doc__ = func.__doc__

        _COMMAND_REGISTRY[command_name] = handler
        info = _command_info(
            implementation,
            provided,
            returns,
            result_content_type,
            assessment,
            summary,
            parameter_descriptions,
        )
        _COMMAND_INFO[command_name] = info
        _COMMAND_RULES[command_name] = rules
        logger.debug(f"Registered command handler: {command_name}")
        return func

    return decorator


def register_processor_rules(
    processor,
    choices=None,
    static_check=None,
    media_alternatives=None,
    outputs=(),
    license_terms=None,
):
    """Declare the value rules of an image processor - a name
    `process_image` dispatches (dw/tasks/image_utils.py) rather than a
    registered command - so validate refuses a literal outside its choices
    and get_task reports them, the way a registered command's are (#2051),
    and a media kind it refuses for the command that takes it (#2052).
    What it fetches stays with `register_weights_fallback`."""
    _COMMAND_RULES[processor] = _command_rules(
        None,
        None,
        choices,
        static_check,
        None,
        media_alternatives,
        outputs=outputs,
        license_terms=license_terms,
    )


def register_weights_fallback(resolver):
    """Add a `resolver(command) -> hook | None` consulted by
    `required_weights_hook` for a command no registration declares - the
    way a dispatch table outside the registry (image_utils' processors)
    declares what its commands fetch. Registered once per resolver; a
    re-import of the registering module is not a second entry."""
    if resolver not in _WEIGHTS_FALLBACKS:
        _WEIGHTS_FALLBACKS.append(resolver)
    return resolver


def required_weights_hook(command):
    """The `required_weights(arguments)` callable for `command`, or None when
    it fetches nothing the plan lists - a registered command's declared hook,
    else the first answer from a resolver `register_weights_fallback` holds
    (an image processor's: `process_image`'s names are commands of their
    own, dispatched by `dw/tasks/image_utils.py` rather than registered; one
    with `register_processor_rules` but no weights path falls through to
    them)."""
    if not isinstance(command, str):
        return None
    importlib.import_module(_REGISTERING_MODULE)
    if command in _COMMAND_RULES:
        path = _COMMAND_RULES[command].get("required_weights")
        if path is not None:
            module_path, _, name = path.rpartition(".")
            return getattr(importlib.import_module(module_path), name)
    for resolver in _WEIGHTS_FALLBACKS:
        hook = resolver(command)
        if hook is not None:
            return hook
    return None


def license_terms_hook(command):
    """The `license_terms(arguments)` callable `command` - a registered command
    or an image processor - declared, or None."""
    if not isinstance(command, str):
        return None
    importlib.import_module(_REGISTERING_MODULE)
    path = _COMMAND_RULES.get(command, {}).get("license_terms")
    if path is None:
        return None
    module_path, _, name = path.rpartition(".")
    return getattr(importlib.import_module(module_path), name)
