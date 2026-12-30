"""Checks on the class names a workflow definition writes.

`component_type_errors` refuses a `*_type` or `constant:` value the run itself
could not load, and `component_name_errors` a component name a step's
`component_type` does not register - both before the job is queued, so a
misspelling does not die after a checkpoint has loaded (#345, #409, #442).
The class catalog they check against is `dw.introspection`'s.
"""

import difflib
import re

from . import references
from .argument_media import is_media_reference
from .arguments import (
    FROM_CONFIG_ARGS_KEY,
    fetch_constant,
    is_constant_reference,
    is_escaped,
)
from .for_each import render_path
from .introspection import (
    CLASS_NAME_PATTERN,
    list_classes,
    list_pipelines,
    unknown_pipeline_components,
)
from .quantizer_requirements import missing_from_diffusers
from .security import InvalidInputError, UntrustedWorkflowError
from .type_helpers import NON_TYPE_KEYS, accepts_dtype, load_type_from_name

_TYPE_REFERENCE_KEYS = ("component_type", "scheduler_type", "config_type")

# A class-name-shaped string, bare or dotted - excludes a {}-escaped literal
# and a variable:/constant:/asset:/... reference, which use ':' or braces
# and are checked elsewhere
_DOTTED_NAME_PATTERN = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$"
)

# Only identifier characters and dots, with at least one dot: a dotted name
# as an author writes one. When it fails _DOTTED_NAME_PATTERN it is malformed
# (an empty segment, a leading or trailing dot, a segment starting with a
# digit), and the run cannot import it - so a component_type/scheduler_type/
# config_type shaped like this is refused rather than skipped (#1341)
_DOTTED_SHAPE_PATTERN = re.compile(r"^[A-Za-z0-9_.]*\.[A-Za-z0-9_.]*$")


def _type_reference_candidates(key):
    """Names to suggest a close match from, keyed by which field was wrong."""
    if key == "component_type":
        return list_pipelines() + list_classes("models")
    if key == "scheduler_type":
        return list_classes("schedulers")
    return list_classes("quantization")


def _type_reference_error(key, value, path):
    """One component_type/scheduler_type/config_type value, checked against
    the resolver the run itself uses for a '*_type' value
    (type_helpers.load_type_from_name) - not load_allowed_class's narrower
    ALLOWED_MODULES, which would refuse names the catalog already relies on
    (e.g. 'transformers.AutoProcessor', 'dw.community_pipelines...') that
    TRUSTED_TOP_LEVEL_PACKAGES lets the run itself load. Using the real
    resolver is what makes #345's own invariant hold: this can never refuse
    a name that would in fact have run.

    A dotted name with an empty segment or a trailing dot
    ('diffusers.models..X', 'diffusers.models.') is refused as malformed:
    the run's import cannot load it either (#1341).

    Returns an error dict ({path, message}), or None if `value` would resolve.
    """
    if not isinstance(value, str):
        return None
    if not _DOTTED_NAME_PATTERN.match(value):
        if _DOTTED_SHAPE_PATTERN.match(value):
            return {
                "path": path,
                "message": (
                    f"{key} {value!r} is not a valid dotted name: every "
                    "segment between dots has to be a Python identifier "
                    "(no empty segment, and no leading or trailing dot)"
                ),
            }
        return None

    try:
        load_type_from_name(value, key)
    except UntrustedWorkflowError as e:
        return {"path": path, "message": str(e), "refusal": e}
    except (ImportError, AttributeError, ValueError):
        if missing_from_diffusers(value):
            # quantizer_requirement_errors says which release has it
            return None
        class_name = value.rsplit(".", 1)[-1]
        suggestions = difflib.get_close_matches(
            class_name, _type_reference_candidates(key), n=3, cutoff=0.6
        )
        message = f"{key} {value!r} does not exist"
        if suggestions:
            message += f" (closest matches: {', '.join(suggestions)})"
        return {"path": path, "message": message}
    return None


def _is_type_key(key):
    """Whether realize_args loads this key's value as a type - the same test
    it applies at run time, so validation refuses only what the run would."""
    return (
        isinstance(key, str)
        and key not in NON_TYPE_KEYS
        and (key.endswith("_type") or key.endswith("_dtype") or key == "dtype")
    )


def _loose_type_reference_error(key, value, path, warnings=None):
    """Any other '*_type' / '*_dtype' / 'dtype' value the run loads as a type
    (a pipeline's torch_dtype, say), put to the same untrusted gate. Only the
    gate's refusal is an error: a name that merely fails to resolve is left
    to the run, since realize_args reads some of these keys as something
    other than a type. A dotted name under a dtype key is the exception:
    `torch.bfloat61` can only be a misspelled dtype, so it is an error here as
    it is in a per-component dict.

    That rule stops short of a bare, undotted name (#926): a type or
    quantization name written without braces (`weights_dtype: "int8"`) loads
    as a diffusers attribute and dies after the model has loaded, so one that
    fails to resolve is reported to `warnings` (when given) with its braced
    spelling - a warning, since the key may still be read as something else."""
    if key == "torch_dtype" and isinstance(value, dict):
        return _per_component_dtype_error(key, value, path, warnings)
    if not isinstance(value, str) or not _DOTTED_NAME_PATTERN.match(value):
        return None

    try:
        load_type_from_name(value, key)
    except UntrustedWorkflowError as e:
        return {"path": path, "message": str(e), "refusal": e}
    except (ImportError, AttributeError, ValueError):
        if "." in value and accepts_dtype(key):
            return {
                "path": path,
                "message": (
                    f"{key} names an unknown dtype {value!r}; use a torch dtype "
                    "such as torch.float32"
                ),
            }
        if warnings is not None and "." not in value:
            warnings.append(
                {
                    "path": path,
                    "message": (
                        f"{key} {value!r} is not a diffusers type, and a "
                        f"'{key}' value loads as one; a type or quantization "
                        f'name that is only a name needs braces: "{{{value}}}"'
                    ),
                }
            )
    return None


def _per_component_dtype_error(key, value, path, warnings=None):
    """diffusers' per-component torch_dtype dict ({"default": ..., "vocoder":
    ...}): every value is loaded as a dtype at run time (arguments.
    realize_per_component_dtype), so one that is escaped or names no dtype is
    refused here, at the component's own path, rather than after the job is
    queued. A value a variable fills is checked once it is substituted. A dict
    without 'default' is legal - diffusers loads every component it does not
    name as float32 - so that is a warning, not an error."""
    for component, dtype in value.items():
        component_path = path + (component,)
        if not isinstance(dtype, str):
            return {
                "path": component_path,
                "message": (
                    f"{key} for component '{component}' has to be a dtype name "
                    f"such as torch.float32, not {dtype!r}"
                ),
            }
        if references.is_ref(references.VARIABLE, dtype):
            continue
        if is_escaped(dtype):
            return {
                "path": component_path,
                "message": (
                    f"{key} for component '{component}' is {{}}-escaped "
                    f"({dtype!r}): a per-component dtype has to name a dtype, "
                    "such as torch.float32"
                ),
            }
        try:
            load_type_from_name(dtype, key)
        except UntrustedWorkflowError as e:
            return {"path": component_path, "message": str(e), "refusal": e}
        except (ImportError, AttributeError, ValueError):
            return {
                "path": component_path,
                "message": (
                    f"{key} for component '{component}' names an unknown dtype "
                    f"{dtype!r}; use a torch dtype such as torch.float32"
                ),
            }
    if "default" not in value and warnings is not None:
        warnings.append(
            {
                "path": path,
                "message": (
                    f"{key} names no 'default': every component it does not name "
                    "(" + ", ".join(repr(c) for c in value) + " are named) "
                    "loads as torch.float32"
                ),
            }
        )
    return None


def _constant_reference_error(value, path):
    """One literal 'constant:' value, resolved the way the run resolves it
    (arguments.fetch_constant) - so the untrusted walk rules, a callable and
    a name that does not exist are each refused here rather than after the
    job is queued. A 'variables' default is resolved earlier, by
    expanded_definition, and reported at 'variables.<name>'."""
    if not is_constant_reference(value):
        return None
    try:
        fetch_constant(value)
    except UntrustedWorkflowError as e:
        return {"path": path, "message": str(e), "refusal": e}
    except (ValueError, InvalidInputError) as e:
        return {"path": path, "message": str(e)}
    return None


def _walk_type_references(node, path, errors, warnings=None):
    # A {media_type, location} dict is loaded as media, and its media_type
    # names a kind rather than a type - realize_args never reads it as one
    if isinstance(node, dict) and not is_media_reference(node):
        # A scheduler's from_config_args are literal config values: a
        # '*_type' key there ('algorithm_type') is a string option, never a type
        literal_values = bool(path) and path[-1] == FROM_CONFIG_ARGS_KEY
        for k, v in node.items():
            if literal_values:
                error = _constant_reference_error(v, path + (k,))
            elif k in _TYPE_REFERENCE_KEYS:
                error = _type_reference_error(k, v, path + (k,))
            elif _is_type_key(k):
                error = _loose_type_reference_error(k, v, path + (k,), warnings)
            else:
                error = _constant_reference_error(v, path + (k,))
            if error is not None:
                errors.append(error)
            else:
                _walk_type_references(v, path + (k,), errors, warnings)
    elif isinstance(node, list):
        for i, item in enumerate(node):
            error = _constant_reference_error(item, path + (i,))
            if error is not None:
                errors.append(error)
            else:
                _walk_type_references(item, path + (i,), errors, warnings)


def component_type_errors(workflow_definition, source_indices=None):
    """Every component_type/scheduler_type/config_type in a step's pipeline
    naming a class the run itself could not load, as [{path, message}] - a
    misspelled class used to validate clean and only die ~3s into the run,
    after the worker had already loaded a checkpoint the plan's
    downloads_required quoted for a pipeline that could never exist (#345).
    Every other key the run loads as a type ('torch_dtype', any '*_type')
    and every literal 'constant:' value in the step are checked the same way,
    so the untrusted gate refuses them here rather than after the queue
    (#409).

    A class outside the trusted ecosystem entirely (UntrustedWorkflowError,
    see _type_reference_error) is reported with a distinct message from one
    that is merely spelled wrong - "not allowed" is not "does not exist".

    The definition handed here has already been substituted and expanded,
    matching task_signature_errors; source_indices maps each expanded step
    back to the step the author wrote.
    """
    errors = []
    for _, step, _, source, where in references.iter_steps(
        workflow_definition.get("steps"), source_indices
    ):
        found = []
        # The whole step, since realize_args loads a type or a constant
        # wherever one sits in it - a task's arguments as much as a pipeline
        _walk_type_references(step, (), found)
        for error in found:
            full_message = f"{error['message']}{where}"
            if not full_message.endswith("."):
                full_message += "."
            errors.append(
                {
                    "path": render_path(("steps", source) + error["path"]),
                    "message": full_message,
                }
            )
    return errors


def require_trusted_type_references(steps):
    """component_type_errors' trust refusals over expanded steps, raised: a
    dotted type or a 'constant:' outside the ecosystem, as the run's realize
    pass would refuse it. The worker's check before it releases the warm
    models (workflow_probes.require_trusted_steps, #1511); a name that merely
    fails to resolve is left for the run to report.

    Raises:
        UntrustedWorkflowError: The first refusal found
    """
    for step in steps or []:
        found = []
        _walk_type_references(step, (), found)
        for error in found:
            if "refusal" in error:
                raise error["refusal"]


def unbraced_type_warnings(workflow_definition, source_indices=None):
    """Every bare name handed to a `*_type`/`*_dtype`/`dtype` key that is not
    a diffusers type, as warning strings (#926) - found by the same walk and
    resolver `component_type_errors` uses, on the substituted definition, so a
    value a `variable:` supplied is covered."""
    found = []
    for _, step, _, source, where in references.iter_steps(
        workflow_definition.get("steps"), source_indices
    ):
        entries = []
        _walk_type_references(step, (), [], entries)
        found.extend(
            f"{render_path(('steps', source) + e['path'])}: {e['message']}{where}"
            for e in entries
        )
    return found


def component_name_errors(workflow_definition, source_indices=None):
    """Every name under a step's `pipeline.configuration.components` that
    the named component_type's constructor does not register, as
    [{path, message}] - a component name it does not have was previously
    caught only ~3s into the run's `loading` phase, after a checkpoint (and
    for an IC-LoRA step, the LoRA weights) the plan had already quoted for
    downloading (#442). Checked the same way `workflow_argument_warnings`
    checks a `__call__` argument: against the class's own constructor
    signature, so the rule can never refuse a name that would in fact have
    worked, and only for a bare, loadable component_type - escaped and
    dotted ones are left alone.

    `reused_components` names are excluded: those are configured by the step
    that shared them, not loaded here, so a name only valid because it was
    reused is not a mistake.

    The definition handed here has already been substituted and expanded,
    matching component_type_errors; source_indices maps each expanded step
    back to the step the author wrote.
    """
    errors = []
    for _, step, pipeline, source, where in references.iter_steps(
        workflow_definition.get("steps"), source_indices, "pipeline"
    ):
        configuration = pipeline.get("configuration")
        if not isinstance(configuration, dict):
            continue
        component_type = configuration.get("component_type")
        if not isinstance(component_type, str) or not CLASS_NAME_PATTERN.match(
            component_type
        ):
            continue
        components = configuration.get("components")
        if not isinstance(components, dict):
            continue
        reused = set(configuration.get("reused_components") or [])
        component_names = [name for name in components if name not in reused]
        unknown = unknown_pipeline_components(component_type, component_names)
        if not unknown:
            continue
        for component_name in unknown:
            errors.append(
                {
                    "path": render_path(
                        (
                            "steps",
                            source,
                            "pipeline",
                            "configuration",
                            "components",
                            component_name,
                        )
                    ),
                    "message": (
                        f"Step '{step.get('name')}': {component_type} has no "
                        f"component '{component_name}'{where}."
                    ),
                }
            )
    return errors


def _single_file_blocks(node, path):
    """(path, block) for every dict under `node` that declares a bare
    `configuration.component_type` and a `from_pretrained_arguments` holding
    `from_single_file` - a pipeline or one of its component blocks."""
    if isinstance(node, dict):
        configuration = node.get("configuration")
        arguments = node.get("from_pretrained_arguments")
        if (
            isinstance(configuration, dict)
            and isinstance(arguments, dict)
            and "from_single_file" in arguments
        ):
            yield path, configuration.get("component_type")
        for key, value in node.items():
            yield from _single_file_blocks(value, path + (key,))


def single_file_loader_errors(workflow_definition, source_indices=None):
    """Every `from_single_file` block whose class has no `from_single_file`
    loader, as [{path, message}] - the run's load died on a raw AttributeError
    after releasing the warm models (#2046). Whether a class can load a single
    file is known from the class alone. A class that does not resolve is left
    to component_type_errors."""
    errors = []
    for _, step, pipeline, source, where in references.iter_steps(
        workflow_definition.get("steps"), source_indices, "pipeline"
    ):
        for path, component_type in _single_file_blocks(
            pipeline, ("steps", source, "pipeline")
        ):
            if not isinstance(component_type, str) or not _DOTTED_NAME_PATTERN.match(
                component_type
            ):
                continue
            try:
                cls = load_type_from_name(component_type, "component_type")
            except Exception:
                continue
            if hasattr(cls, "from_single_file"):
                continue
            errors.append(
                {
                    "path": render_path(path + ("from_pretrained_arguments",)),
                    "message": (
                        f"Step '{step.get('name')}': {component_type} has no "
                        "single-file loader, so 'from_single_file' cannot load "
                        f"it; load it with 'model_name' instead{where}."
                    ),
                }
            )
    return errors
