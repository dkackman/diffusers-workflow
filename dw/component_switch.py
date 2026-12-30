"""The `enabled` key of a declared pipeline component: one place says what it
means, and every reader of a definition gets it from here.

A component block (`steps[].pipeline.<name>`, an object with
`from_pretrained_arguments`) may carry `"enabled"`: a boolean, or a `variable:`
holding one. False drops the block, so what is left is the definition without
it: the load, the download plan, the memory history and the caches all see no
such component. True drops the key only, so the block equals a plain one.

`replace_variables` (dw/variables.py) applies it as it substitutes, which covers
the run, validation and the readers that substitute a stored definition
themselves. `settle_component_switches` is the same rule for a definition that
declares no variables, and for a reader that wants the blocks a run would load
with their other references as written.

Any other value - a null, a string - stays where it is: a switch that can't be
read is refused (`component_switch_errors`; the loader and the schema refuse it
too), never guessed, and each says so in `not_a_boolean`'s words. A step's own
`pipeline` block has no switch.
"""

from . import references
from .references import render_path

ENABLED_KEY = "enabled"


def is_component_block(value):
    """Whether `value` has the shape the schema takes as a component."""
    return isinstance(value, dict) and "from_pretrained_arguments" in value


def has_switch(name, value):
    """Whether the entry `name: value` is a component block with a switch."""
    return name != "pipeline" and is_component_block(value) and ENABLED_KEY in value


def settled(block):
    """`block` as its switch leaves it: None when off, a copy without the key
    when on, and `block` itself when the switch isn't a boolean."""
    enabled = block[ENABLED_KEY]
    if enabled is False:
        return None
    if enabled is True:
        return {name: item for name, item in block.items() if name != ENABLED_KEY}
    return block


def settle_component_switches(node, variables=None):
    """`node` with every component switch under it applied, as a new
    structure and with nothing else substituted. A switch naming one of
    `variables` takes its value; any other reference is left as written."""
    if isinstance(node, list):
        return [settle_component_switches(item, variables) for item in node]
    if not isinstance(node, dict):
        return node
    result = {}
    for name, value in node.items():
        value = settle_component_switches(value, variables)
        if has_switch(name, value):
            switch = references.ref_name(references.VARIABLE, value[ENABLED_KEY])
            if switch is not None and switch in (variables or {}):
                value[ENABLED_KEY] = variables[switch]
            value = settled(value)
            if value is None:
                continue
        result[name] = value
    return result


def component_switch_errors(workflow_definition, source_indices=None):
    """Every component switch that isn't a boolean, as [{path, message}].
    Takes the expanded definition, where a switch that is one is gone."""
    errors = []
    for _, step, pipeline, source, where in references.iter_steps(
        workflow_definition.get("steps"), source_indices, "pipeline"
    ):
        for name, block in pipeline.items():
            if has_switch(name, block):
                errors.append(
                    {
                        "path": render_path(
                            ("steps", source, "pipeline", name, ENABLED_KEY)
                        ),
                        "message": (
                            f"Step '{step.get('name')}': "
                            f"{not_a_boolean(name, block[ENABLED_KEY])}{where}."
                        ),
                    }
                )
    return errors


def not_a_boolean(name, value):
    return (
        f"'enabled' of component '{name}' must be true or false, or a "
        f"'variable:' holding one, not {value!r}"
    )
