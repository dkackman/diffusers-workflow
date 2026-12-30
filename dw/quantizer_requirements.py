"""What a quantization config class needs from the server, refused by validation
before a download or a queue wait rather than at the component's load.

`REQUIREMENTS` names the diffusers class and what it needs: the first diffusers
release that has it, and the device types it runs on. A class not named here is
only checked for existing (`type_references.component_type_errors`, which leaves
a missing class named here to this check).

When the component is one a preset switched on (`enabled`,
dw/component_switch.py), the refusal names the selector values that leave it
off, so the caller knows what to pass instead.
"""

from dataclasses import dataclass

import diffusers

from . import references
from .component_switch import ENABLED_KEY
from .presets import coerced_bundles
from .references import render_path


@dataclass(frozen=True)
class Requirement:
    diffusers: str
    devices: tuple


REQUIREMENTS = {
    # comfy-kitchen's int8 kernels have only been run on CUDA (#2338)
    "ComfyQuantizationConfig": Requirement("0.44.0", ("cuda",)),
}


def requirement(config_type):
    """The Requirement of a `config_type` value, bare or dotted, or None."""
    if not isinstance(config_type, str):
        return None
    return REQUIREMENTS.get(config_type.strip("{}").rpartition(".")[2])


def missing_from_diffusers(config_type):
    """Whether `config_type` names a class here that the installed diffusers
    doesn't have."""
    name = config_type.strip("{}").rpartition(".")[2]
    return requirement(config_type) is not None and not hasattr(diffusers, name)


def _config_types(node, path=()):
    if isinstance(node, list):
        for index, item in enumerate(node):
            yield from _config_types(item, path + (index,))
    elif isinstance(node, dict):
        for key, value in node.items():
            if key == "config_type" and requirement(value) is not None:
                yield path + (key,), value
            else:
                yield from _config_types(value, path + (key,))


def _selections_without(definition, source, component):
    """`selector="value"` for every preset bundle that switches `component` of
    written step `source` off."""
    try:
        enabled = definition["steps"][source]["pipeline"][component][ENABLED_KEY]
    except (KeyError, IndexError, TypeError):
        return []
    variable = references.ref_name(references.VARIABLE, enabled)
    if variable is None:
        return []
    return [
        f'{selector}="{value}"'
        for selector, value, bundle in coerced_bundles(definition)
        if bundle.get(variable) is False
    ]


def quantizer_requirement_errors(
    workflow_definition, definition, device_type, source_indices=None
):
    """Every quantization config this server can't load, as [{path, message}].
    `workflow_definition` is the expanded definition, `definition` the written
    one, which still holds the switch a preset set."""
    errors = []
    for _, step, pipeline, source, where in references.iter_steps(
        workflow_definition.get("steps"), source_indices, "pipeline"
    ):
        for path, config_type in _config_types(pipeline):
            needs = requirement(config_type)
            reasons = []
            if device_type not in needs.devices:
                reasons.append(
                    f"needs {' or '.join(needs.devices).upper()}, and this server "
                    f"is '{device_type}'"
                )
            if missing_from_diffusers(config_type):
                reasons.append(
                    f"needs diffusers {needs.diffusers} or newer, and this server "
                    f"has {diffusers.__version__}"
                )
            if not reasons:
                continue
            instead = _selections_without(definition, source, path[0])
            advice = f"; use {' or '.join(instead)}" if instead else ""
            errors.append(
                {
                    "path": render_path(("steps", source, "pipeline") + path),
                    "message": (
                        f"Step '{step.get('name')}': {config_type} "
                        f"{'; it also '.join(reasons)}{advice}{where}."
                    ),
                }
            )
    return errors
