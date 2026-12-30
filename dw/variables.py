import copy
import logging
from . import references
from .component_switch import ENABLED_KEY, has_switch, is_component_block, settled
from .references import (
    FROM_ARGUMENTS_KEY,
    FROM_FILE_KEY,
    FROM_PREVIOUS_RESULT_KEY,
)
from .security import (
    validate_variable_name,
    validate_string_input,
    SecurityError,
    MAX_VARIABLE_VALUE_LENGTH,
)

logger = logging.getLogger("dw")

# The keys an object description names its media with. A `variable:` under one
# of these that resolves to null has to stay present-and-null for
# realize_object to read it as an omitted optional reference
MEDIA_SOURCE_KEYS = (FROM_FILE_KEY, FROM_PREVIOUS_RESULT_KEY, FROM_ARGUMENTS_KEY)


class ConstantError(ValueError):
    """A 'constant:' variable default that failed to resolve during
    validation, with the 'variables.<name>' path at fault."""

    def __init__(self, path, message):
        super().__init__(message)
        self.path = path


class VariableNotFoundError(ValueError):
    """Raised when a workflow references a "variable:name" that isn't declared."""


class VariableCycleError(ValueError):
    """Raised when a list- or dict-valued variable references itself, directly
    or through others, inside `resolve_variable_values`."""


def same_number(value):
    """`value` with every integral float spelled as an int, so 12.0 and 12
    compare and digest alike - the same value to the run (and to the step
    cache's equality), but a JSON round trip through a client can respell one
    as the other (#905, #908). A bool is left alone: True is not 1.0 here."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: same_number(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [same_number(item) for item in value]
    return value


def _resolve_variable_reference(value, variables):
    """
    If value is a "variable:name" reference, look it up and return (True, resolved).
    Otherwise return (False, None) so the caller knows to recurse instead.

    Raises:
        VariableNotFoundError: if the referenced name isn't in variables, naming the
            variables that are actually available.
    """
    variable_name = references.ref_name(references.VARIABLE, value)
    if variable_name is not None:
        logger.debug(f"Replacing variable reference: {variable_name}")
        if variable_name not in variables:
            available = ", ".join(sorted(variables.keys())) or "<none>"
            message = f"Variable <{variable_name}> not found; available variables: {available}"
            raise VariableNotFoundError(message)
        return True, variables[variable_name]
    return False, None


def replace_variables(data, variables):
    """
    Recursively replaces variable references in data structures with their actual values.

    Does not mutate its input - a new structure is returned and `data` is left as it
    was passed in, so callers don't have to deep-copy defensively before calling.

    Args:
        data: The data structure (dict or list) containing variable references
        variables: Dictionary of variable names and their values
    Returns:
        A new structure with "variable:name" references replaced. Any part of `data`
        that isn't a dict/list/reference string is returned as-is. A component
        block's `enabled` switch is applied on the way (dw/component_switch.py),
        so one that is off is not in the result.
    """
    if variables is None:
        return data

    logger.debug(f"Processing variables: {list(variables.keys())}")

    # Handle lists - replace any "variable:name" strings with their values
    if isinstance(data, list):
        logger.debug(f"Processing list of length {len(data)}")
        result = []
        for item in data:
            matched, resolved = _resolve_variable_reference(item, variables)
            if matched:
                result.append(resolved)
            else:
                # Recursively process nested structures
                result.append(replace_variables(item, variables))
        return result

    # Handle dictionaries - replace values that are variable references
    if isinstance(data, dict):
        logger.debug(f"Processing dictionary with keys: {list(data.keys())}")
        result = {}
        for k, v in data.items():
            matched, resolved = _resolve_variable_reference(v, variables)
            if matched:
                # A variable: reference that resolves to null is dropped as
                # if the key had never been passed - an optional argument
                # left at its unset default (e.g. select's threshold/index)
                # shouldn't count as "present" just because a variable named
                # it. A literal null written inline in the workflow JSON
                # never goes through this branch, so its meaning elsewhere
                # (a declared-but-unset default) is untouched.
                #
                # Except where the key itself is how an object description
                # names its media: realize_object reads a present-and-null
                # 'from_file'/'from_previous_result'/'from_arguments' as
                # OMITTED - an optional reference this run was given nothing
                # for (names_no_media in arguments.py). Dropping the key
                # there turns that into a media-less stub that reaches the
                # pipeline instead.
                #
                # A composed child's `seed` is held as null before this pass
                # (dw/workflow.py: hold_null_seed_arguments), so the child
                # takes the parent's run seed rather than its own default.
                #
                # A component's `enabled` is held as null too: dropped, it
                # would read as a block with no switch, which is on.
                if (
                    resolved is None
                    and k not in MEDIA_SOURCE_KEYS
                    and not (k == ENABLED_KEY and is_component_block(data))
                ):
                    continue
                result[k] = resolved
            else:
                # Recursively process nested structures in dictionary values
                value = replace_variables(v, variables)
                if has_switch(k, value):
                    value = settled(value)
                    if value is None:
                        continue
                result[k] = value
        return result

    # Scalars (and anything else) pass through unchanged and shared. Every dict
    # and list above is rebuilt, which is all the no-mutation promise needs,
    # and a leaf here can be realized media that copying would duplicate (or
    # fail on). A substituted value is shared the same way, as it always was.
    # Where a leaf can be edited in place - conform_artifact stamps fps and
    # fitted audio onto an artifact - isolation is the composed-child
    # boundary's job: a child copies what its parent hands it once, on entry
    # (Workflow._composed), so sharing past that point edits only its own copy
    return data


def resolve_variable_values(variables):
    """A copy of `variables` in which every "variable:name" inside a list-
    or dict-valued variable is replaced by that variable's value. The copy's
    dicts and lists are its own; its leaves are shared with `variables`.

    A list-driven step reads its entries from a variable, and an entry that
    says "from_file": "variable:character_a_voice" is how one variable sets
    a voice in every shot the character speaks in. replace_variables only
    walks the definition, so those references would reach the step as the
    literal strings; this resolves them once, before realize_args, so a
    reference type inside an entry is a type name by the time it is loaded.

    Only list and dict values are walked. A scalar value that begins with
    `variable:` is passed through as it always was.

    Raises:
        VariableNotFoundError: a reference names nothing declared
        VariableCycleError: a value references itself, directly or through others
    """
    resolved = {}

    def resolve(name, chain):
        if name in resolved:
            return resolved[name]
        if name in chain:
            loop = " -> ".join(chain[chain.index(name) :] + [name])
            raise VariableCycleError(
                f"Variable '{name}' references itself through: {loop}"
            )
        value = variables[name]
        if isinstance(value, (list, dict)):
            value = walk(value, chain + [name])
        resolved[name] = value
        return value

    def walk(node, chain):
        matched, _ = _resolve_variable_reference(node, variables)
        if matched:
            return resolve(references.ref_name(references.VARIABLE, node), chain)
        if isinstance(node, list):
            return [walk(item, chain) for item in node]
        if isinstance(node, dict):
            return {key: walk(item, chain) for key, item in node.items()}
        # A leaf is shared, not copied: the containers above are the copy's
        # own, and a leaf can be media a composing parent already realized
        return node

    for name in variables:
        resolve(name, [])
    return resolved


def undeclared_variable_references(definition):
    """The "variable:name" references in a workflow definition that name no
    entry of its `variables` - the ones `replace_variables` will refuse at run
    time, found before anything loads.

    Walks everything but `variables` itself, plus the inside of every list-
    or dict-valued variable, the way `resolve_variable_values` and
    `replace_variables` together do. Returns a list of (path, name) pairs,
    path being where the reference sits (`steps[0].pipeline.arguments.prompt`)
    and name what it asked for - which is the whole remainder of the string,
    since a reference is the entire value and nothing is interpolated
    around it.
    """
    declared = definition.get("variables") or {}
    found = [
        (path, name)
        for key, value in definition.items()
        if key != "variables"
        for path, name in variable_references(value, key)
        if name not in declared
    ]
    if isinstance(declared, dict):
        for name, value in declared.items():
            if isinstance(value, (list, dict)):
                found.extend(
                    (path, wanted)
                    for path, wanted in variable_references(value, f"variables.{name}")
                    if wanted not in declared
                )
    return found


def variable_references(node, path):
    """(path, name) for every "variable:name" value under `node`."""
    name = references.ref_name(references.VARIABLE, node)
    if name is not None:
        yield path, name
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from variable_references(v, f"{path}.{k}" if path else k)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from variable_references(v, f"{path}[{i}]")


def _validated_strings(value):
    """A copy of a list- or dict-valued caller argument with every string
    leaf passed through `validate_string_input` - the same check a
    top-level string argument gets in `set_variables` below. A for_each
    entry's `prompt` or `from_file` is exactly as reachable to an attacker
    as a top-level variable, and `isinstance(v, str)` alone would skip it.

    Non-string leaves (numbers, bools, None, nested lists/dicts) pass
    through unchanged; only str is validated.
    """
    if isinstance(value, str):
        return validate_string_input(
            value, max_length=MAX_VARIABLE_VALUE_LENGTH, allow_empty=True
        )
    if isinstance(value, list):
        return [_validated_strings(item) for item in value]
    if isinstance(value, dict):
        return {key: _validated_strings(item) for key, item in value.items()}
    return value


# Predicates over a declared default: one that answers True means the variable
# also takes `true` or `false`. The owner of such a field registers its own
# rule (`chain_rules.is_check_object`), since importing it here closes a cycle
_SWITCH_DEFAULTS = []


def register_switch_default(predicate):
    """Let a variable whose declared default satisfies `predicate` take a bool."""
    _SWITCH_DEFAULTS.append(predicate)


def set_variables(values, variables):
    """
    Sets the values of variables from a dictionary of new values with validation
    Args:
        values: Dictionary of new values to set
        variables: Dictionary of existing variables with their default values/types
    """
    logger.debug(f"Setting variables: {list(values.keys())}")

    if not isinstance(values, dict) or not isinstance(variables, dict):
        logger.error("Both values and variables must be dictionaries")
        raise TypeError("Both values and variables must be dictionaries")

    for k, v in values.items():
        try:
            # Validate variable name
            validated_name = validate_variable_name(k)

            # The workflow must have already declared this variable (with a default
            # value/type) - reject unknown names instead of raising a bare KeyError
            if validated_name not in variables:
                declared = ", ".join(sorted(variables.keys()))
                logger.error(
                    f"Unknown variable '{validated_name}'; declared variables: {declared}"
                )
                raise ValueError(
                    f"Unknown variable '{validated_name}'; declared variables: {declared}"
                )

            # Validate string values - including strings nested inside a
            # list- or dict-valued argument, which a for_each entry's
            # prompt or from_file always is
            if isinstance(v, str):
                validated_value = validate_string_input(
                    v, max_length=MAX_VARIABLE_VALUE_LENGTH, allow_empty=True
                )
            elif isinstance(v, (list, dict)):
                validated_value = _validated_strings(v)
            else:
                validated_value = v

            logger.debug(
                f"Setting variable {validated_name} to value: {validated_value}"
            )
            # Use the type of the existing variable to convert the new value.
            # A registered switch default (a chain `check` object) is the
            # exception: the field it feeds also takes true/false, so those
            # are converted as a bool (#2142)
            desired_type = type(variables[validated_name])
            switch = any(
                is_switch(variables[validated_name]) for is_switch in _SWITCH_DEFAULTS
            )
            if switch and (
                isinstance(validated_value, bool)
                or str(validated_value).lower() in ("true", "false")
            ):
                desired_type = bool
            variables[validated_name] = get_value(
                validated_value, desired_type, validated_name, switch=switch
            )

        except SecurityError as e:
            logger.error(f"Security validation failed for variable {k}: {e}")
            raise


def _refusal_reason(desired_type, switch, error):
    """Why a value did not convert. dict(0) and list(0) fail with "'int' object
    is not iterable", which says nothing about what to pass, so a container
    names what the variable takes instead (#2188)"""
    if desired_type is dict:
        takes = (
            "an object, true, false or null"
            if switch
            else "an object, a string (a path or a reference) or null"
        )
        return f"this variable is typed object by its default and takes {takes}"
    if desired_type is list:
        return (
            "this variable is typed list by its default and takes a list, "
            "a comma-separated string or null"
        )
    return str(error)


def get_value(v, desired_type, name=None, switch=False):
    """
    Converts a value to the desired type, with special handling for booleans
    Args:
        v: Value to convert
        desired_type: Target type for conversion
        name: Name of the variable being converted, used for error messages
        switch: Whether the variable's default also takes true/false, so a
            refusal of its object says so
    Returns:
        Converted value

    Raises:
        ValueError: if v cannot be converted to desired_type, naming the variable,
            its target type, and the offending value.
    """
    logger.debug(f"Converting value {v} to type {desired_type}")

    # A variable declared null is an optional one the workflow states no type
    # for - passing a value to it is the expected case, not a suspicious one
    if desired_type is None or desired_type is type(None):
        logger.debug("Variable has no declared type, using the value as given")
        return v

    # A value already realized by an earlier step (an AudioTrack, an
    # AudioVideo, a PIL.Image, ...) is a live object, not a JSON literal -
    # 'previous_result:' resolves it to this before set_variables ever sees
    # it, so a sibling step's task argument receives it unchanged. A
    # sub-workflow's declared variable must too, rather than being coerced
    # through the type of the variable's own default (usually a string
    # 'asset:'/'output:' reference): desired_type(v) on one of these called
    # str() on an AudioTrack and got its Python repr, which then reached
    # slice_audio looking like a bogus path (#404)
    if not isinstance(v, (str, int, float, bool, list, dict)):
        logger.debug(
            f"Value for variable '{name}' is an already-realized {type(v).__name__}; "
            "using it as given"
        )
        return v

    # An escaped value ("{int8}" for a *_dtype argument, already unbraced by
    # the parent's realize pass) keeps its marker when handed to a composed
    # child: str(v) returns a plain str, and the child's own realize pass
    # would then load the bare name as a type (#1228)
    if desired_type is str and isinstance(v, str) and type(v) is not str:
        return v

    # Special handling for boolean string values - bool("0") and bool("no") are
    # both truthy in Python, which would silently invert the user's intent, so
    # only a known set of true/false spellings is accepted here
    if isinstance(v, str) and desired_type is bool:
        lowered = v.lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off"):
            return False
        var_label = name if name is not None else "<unknown>"
        message = f"Cannot interpret '{v}' as true/false for variable '{var_label}'"
        logger.error(message)
        raise ValueError(message)

    # A dict or list for a variable typed bool by its default would fold to
    # True through bool(v) with no word (#1250): refuse it, naming the variable
    if isinstance(v, (dict, list)) and desired_type is bool:
        var_label = name if name is not None else "<unknown>"
        message = (
            f"Cannot convert variable '{var_label}' value {v!r} to type bool: "
            f"this variable is typed bool by its default and takes true or "
            f"false, not an object or list"
        )
        logger.error(message)
        raise ValueError(message)

    # Special handling for list string values - list("cat") would mangle the
    # string into ['c', 'a', 't'], so a comma-separated string is split instead
    if isinstance(v, str) and desired_type is list:
        return [item.strip() for item in v.split(",")]

    # A variable typed int by its default (e.g. `"score_gain": 1`) silently
    # truncates a fractional override - int(0.3) == 0, with no error - which
    # reads as a valid, if small, argument rather than the wrong type. Refuse
    # it instead of truncating; the fix is to declare the default as a float
    # (`1.0`) if the variable is meant to accept fractions
    if desired_type is int and isinstance(v, float) and not v.is_integer():
        var_label = name if name is not None else "<unknown>"
        message = (
            f"{var_label} {v!r} would be realized as {int(v)}: this variable "
            f"is typed integer by its default; declare its default as a float "
            f"(e.g. {float(int(v))!r}) to accept fractional values"
        )
        logger.error(message)
        raise ValueError(message)

    # A JSON boolean for a variable typed float by its default would be taken
    # as 1.0/0.0 through float(True) with no word (#1354): refuse it
    if desired_type is float and isinstance(v, bool):
        var_label = name if name is not None else "<unknown>"
        message = (
            f"Cannot convert variable '{var_label}' value {v!r} to type float: "
            f"this variable is typed float by its default and takes a number, "
            f"not true or false"
        )
        logger.error(message)
        raise ValueError(message)

    # A string cannot be coerced into a dict or a None - dict('/a/b.png') is
    # nonsense, NoneType('x') a TypeError. Those defaults are how media
    # variables ({'location': ...}) and optional inputs (null) are declared,
    # and a string override is a path or a reference that realize_args
    # resolves later, so it passes through as written
    if isinstance(v, str) and desired_type in (dict, type(None)):
        return v

    # A dict or list cannot be coerced into a string - str({...}) never
    # raises, it just stringifies the Python repr, so a caller passing the
    # old {"location": ...} object for a variable now declared as a plain
    # string (e.g. templates/ltx2/keyframes' first_image/last_image, #433)
    # sailed through validation and only failed at run time with a path
    # built from the dict's repr
    if isinstance(v, (dict, list)) and desired_type is str:
        var_label = name if name is not None else "<unknown>"
        message = (
            f"Cannot convert variable '{var_label}' value {v!r} to type str: "
            f"this variable takes a plain string (a URL, or an 'asset:'/"
            f"'output:' reference), not an object"
        )
        logger.error(message)
        raise ValueError(message)

    # Attempt type conversion. A failure here is surfaced immediately with a clear,
    # named error instead of silently passing the unconverted value through - letting
    # it through would fail several layers later inside diffusers/torch with a
    # confusing traceback that doesn't mention the variable at fault.
    try:
        converted = desired_type(v)
        logger.debug(f"Successfully converted to {desired_type.__name__}: {converted}")
        return converted
    except Exception as e:
        var_label = name if name is not None else "<unknown>"
        message = (
            f"Cannot convert variable '{var_label}' value {v!r} to type "
            f"{desired_type.__name__}: {_refusal_reason(desired_type, switch, e)}"
        )
        logger.error(message)
        raise ValueError(message) from e


def argument_errors(definition, arguments):
    """What is wrong with a caller's `arguments` for this workflow, before
    anything is queued.

    Exactly the check `set_variables` makes at the top of a run - an
    undeclared name, a value that will not coerce to the type the default
    declares - made against a copy, so nothing is mutated and the answer
    costs no GPU time. A workflow that declares no variables at all takes no
    arguments: today those are dropped in silence (`Workflow.run` only
    substitutes when a `variables` block exists), which is the one case the
    run itself does not report.

    Args:
        definition: A workflow definition
        arguments: The caller's argument dict; empty or None means no errors

    Returns:
        [{"path": "arguments.<name>", "message": str}, ...], one per bad
        argument, in the order they were given
    """
    if not arguments:
        return []
    if not isinstance(arguments, dict):
        return [{"path": "arguments", "message": "arguments must be an object"}]

    declared = definition.get("variables") if isinstance(definition, dict) else None
    if not isinstance(declared, dict) or not declared:
        return [
            {
                "path": f"arguments.{name}",
                "message": f"This workflow declares no variables, so '{name}' "
                "has nowhere to land - it would be ignored by the run",
            }
            for name in arguments
        ]

    errors = []
    for name, value in arguments.items():
        # One at a time against a fresh copy, so each bad argument is
        # reported with its own name rather than the first one stopping the
        # rest from being checked
        try:
            set_variables({name: value}, copy.deepcopy(declared))
        except (ValueError, TypeError, SecurityError) as e:
            errors.append({"path": f"arguments.{name}", "message": str(e)})
    return errors
