"""Expand a step's 'for_each' list into one ordinary step per entry.

A template that generates one shot per entry of a list is otherwise written
the long way - 'shot_1', 'shot_2', ... each a near-copy of the one before -
and a six-shot episode is a different file from a five-shot one. This pass
runs on the definition after variable substitution and before the run id is
computed (Workflow.run) and before the reference check (validation_errors),
and produces a definition with no 'for_each' in it: every member is an
ordinary step, so the step loop, the step cache, the manifest and the
reference checker never learn a new reference kind.

Inside a member:
  - 'item:'       is the whole entry; 'item:field' one field of an object
                  entry, spliced in whole whatever its type
  - {"item": "field", "default": X}
                  the same field, optional: an entry without it gets X (an
                  object with only "item" is the plain required read)
  - a reference to another for_each group over the SAME list resolves to
    the member with the same key ('slice' inside 'shot@open' -> 'slice@open')
Outside (or inside, for any other group):
  - 'gather:shot' is the list of every member's result, as explicit
    'previous_result:shot@<key>' strings; inside a list it splices
  - 'previous_result:shot' naming a group is an error that says to gather

Members are named '<group>@<key>' - the entry's own 'name' when it carries
one, else its index - and '@' is reserved in every step name. Names rather
than indexes because the step cache (dw/step_cache.py) keys on the step
name: inserting a shot in the middle of a list must not shift every later
member onto a different entry's cache line.
"""

import copy
import re

from . import references
from .references import MEMBER_SEPARATOR as MEMBER_SEPARATOR
from .references import render_path as render_path
from .references import FROM_PREVIOUS_RESULT_KEY
from .security import InvalidInputError, validate_variable_name
from .step_cache import reference_resolves_to
from .presets import apply_presets
from .variables import argument_errors, set_variables

FOR_EACH_KEY = "for_each"
# {"item": "<field>", "default": <value>}: a field an entry may leave out
OPTIONAL_ITEM_KEY = "item"
OPTIONAL_DEFAULT_KEY = "default"
# Each entry is a full generation. Stated against the step cache's bound
# (DEFAULT_MAX_ENTRIES = 128): a run whose expanded steps exceed the cache
# evicts its own earlier members, so this is kept well under it
MAX_FOR_EACH_ENTRIES = 32
# release_pipeline / release_models would drop the model after the first
# member and reload it for the second, so they are carried onto the last one
_LAST_MEMBER_ONLY = ("release_pipeline", "release_models")


class ForEachError(ValueError):
    """A for_each step that cannot be expanded, with the JSON path at fault."""

    def __init__(self, path, message):
        super().__init__(message)
        self.path = path


def member_name(group, key):
    return f"{group}{MEMBER_SEPARATOR}{key}"


def is_member_name(name):
    """Whether a step name is a for_each member's (built by `member_name`)."""
    return isinstance(name, str) and MEMBER_SEPARATOR in name


def group_of(name):
    """The authored step a name stands for: a member's group, else the name
    itself (the inverse of `member_name`; a step name never holds the
    separator, so the first split is the group)."""
    name = str(name)
    return name.split(MEMBER_SEPARATOR)[0] if is_member_name(name) else name


def cross_entry_key(reference, step_name):
    """The key of the sibling entry a member's previous-result reference
    reads, or None (#1101).

    `reference` is a literal previous-result name (no prefix, any
    `.property` kept); `step_name` is the step holding it. A sibling is a
    member of the same group (`group_of`) under a different key
    (`member_keys`): `shot@a` or `shot@a.frames` read from `shot@b`. Entries
    of one list can't read each other, so validation refuses that. The same
    key, another group (`trim@b` reading `shot@a`) or a step outside every
    group is None."""
    if not isinstance(reference, str) or not is_member_name(step_name):
        return None
    if not is_member_name(reference) or group_of(reference) != group_of(step_name):
        return None
    own, read = references.member_keys(step_name), references.member_keys(reference)
    if not own or not read or own[0] == read[0]:
        return None
    return read[0]


def expand_for_each(definition, source_indices=None):
    """The definition with every 'for_each' step replaced by its members.

    Returns a new structure; `definition` is left as it was passed in.
    Raises ForEachError for anything that cannot be expanded.

    `source_indices`, when a list is passed, has the index of the step each
    expanded step was written as appended to it, so a later check can report
    an error at a path in the file the author wrote rather than at an
    expanded index that exists nowhere. A parallel list rather than a key on
    the step: step_data is what the step cache keys on and what the schema
    validates, and neither may learn a new field.
    """
    steps = definition.get("steps") if isinstance(definition, dict) else None
    if not isinstance(steps, list):
        return definition

    # group name -> {"keys": [...], "entries": [...]} for every group
    # expanded so far, in step order, so a reference can only reach an
    # earlier group - the same rule previous_result: has always had
    groups = {}
    expanded = []
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            expanded.append(copy.deepcopy(step))
            _record(source_indices, index)
            continue
        path = ("steps", index)
        name = step.get("name")
        if isinstance(name, str) and MEMBER_SEPARATOR in name:
            raise ForEachError(
                render_path(path + ("name",)),
                f"Step name '{name}' contains '{MEMBER_SEPARATOR}', which is "
                f"reserved for the members of a for_each step",
            )
        if FOR_EACH_KEY not in step:
            expanded.append(_rewrite(step, path, groups, member=None))
            _record(source_indices, index)
            continue

        entries = step[FOR_EACH_KEY]
        keys = _entry_keys(entries, path + (FOR_EACH_KEY,))
        template = {k: v for k, v in step.items() if k != FOR_EACH_KEY}
        fields = {field for field, _, _ in _item_fields(template) if field}
        last = len(keys) - 1
        for position, (key, entry) in enumerate(zip(keys, entries)):
            member = {
                "group": name,
                "key": key,
                "entry": entry,
                "entries": entries,
                "index": position,
                "fields": fields,
            }
            expanded_step = _rewrite(template, path, groups, member)
            expanded_step["name"] = member_name(name, key)
            if position != last:
                for flag in _LAST_MEMBER_ONLY:
                    expanded_step.pop(flag, None)
            expanded.append(expanded_step)
            _record(source_indices, index)
        groups[name] = {"keys": keys, "entries": entries}

    result = {k: v for k, v in definition.items() if k != "steps"}
    result["steps"] = expanded
    return result


def _record(source_indices, index):
    if source_indices is not None:
        source_indices.append(index)


def _entry_keys(entries, path):
    """The key of every entry - its 'name' when it is an object carrying
    one, else its index - validated and unique."""
    if not isinstance(entries, list):
        if references.is_ref(references.VARIABLE, entries):
            hint = f" - '{entries}' was not substituted; is the variable declared?"
        else:
            hint = ""
        raise ForEachError(
            render_path(path),
            f"for_each must be a list, got {type(entries).__name__}{hint}",
        )
    if not entries:
        raise ForEachError(
            render_path(path),
            "for_each over an empty list would run no steps - a workflow that "
            "generates nothing is never what was asked for",
        )
    if len(entries) > MAX_FOR_EACH_ENTRIES:
        raise ForEachError(
            render_path(path),
            f"for_each has {len(entries)} entries; the limit is {MAX_FOR_EACH_ENTRIES}",
        )
    keys = []
    for index, entry in enumerate(entries):
        key = str(index)
        if isinstance(entry, dict) and "name" in entry:
            key = entry["name"]
            key_path = render_path(path + (index, "name"))
            if not isinstance(key, str):
                raise ForEachError(key_path, "An entry's name must be a string")
            try:
                validate_variable_name(key)
            except InvalidInputError as e:
                raise ForEachError(key_path, f"Invalid entry name '{key}': {e}") from e
            if key in keys:
                raise ForEachError(key_path, f"Duplicate entry name '{key}'")
        keys.append(key)
    return keys


def _rewrite(value, path, groups, member):
    """Rebuild `value` with item:, gather: and group references resolved.

    `member` is None outside a for_each step; inside one it carries the
    group, key and entry of the member being built.
    """
    if isinstance(value, dict):
        optional = _optional_item(value)
        if optional is not None:
            if member is None:
                raise ForEachError(
                    render_path(path),
                    "an optional item field is only meaningful inside a for_each step",
                )
            field, has_default, default = optional
            entry = member["entry"]
            if isinstance(entry, dict) and field in entry:
                return _copy_leaf(entry[field])
            if has_default:
                _require_field(entry, field, default, path, member)
                return _rewrite(default, path + (OPTIONAL_DEFAULT_KEY,), groups, member)
            return _item(references.make_ref(references.ITEM, field), path, member)
        rebuilt = {}
        for key, item in value.items():
            if key == FROM_PREVIOUS_RESULT_KEY and isinstance(item, str):
                rebuilt[key] = _rewrite_reference(item, path + (key,), groups, member)
            else:
                rebuilt[key] = _rewrite(item, path + (key,), groups, member)
        return rebuilt
    if isinstance(value, list):
        rebuilt = []
        for index, item in enumerate(value):
            if references.is_ref(references.GATHER, item):
                # A gather inside a list splices into it
                rebuilt.extend(_gather(item, path + (index,), groups))
            else:
                rebuilt.append(_rewrite(item, path + (index,), groups, member))
        return rebuilt
    if isinstance(value, str):
        if references.is_ref(references.GATHER, value):
            return _gather(value, path, groups)
        if references.is_ref(references.ITEM, value):
            return _item(value, path, member)
        if references.is_ref(references.PREVIOUS_RESULT, value):
            reference = references.ref_name(references.PREVIOUS_RESULT, value)
            return references.make_ref(
                references.PREVIOUS_RESULT,
                _rewrite_reference(reference, path, groups, member),
            )
        return value
    # A leaf is only copied where the copy is needed: inside a member, where
    # the same template value is about to appear in every one of them.
    # Outside, the leaf is handed back as it is - this pass runs on every run
    # of every workflow, after realize_args has turned 'asset:' arguments
    # into loaded images and decoded frame lists, and copying all of that
    # would multiply the media a run holds. The 'input untouched' contract
    # still holds because nothing here ever mutates a leaf
    return _copy_leaf(value) if member is not None else value


def _require_field(entry, field, default, path, member):
    """Refuse an object entry that left out the field it stands for.

    A default of the bare 'item:' means "the entry is the value, or an object
    carrying it in this field" (#2070). An object carrying the step's other
    fields but neither this one nor a media 'location' is the second kind
    with the field forgotten: handing it on whole only fails in the task,
    after the job has started, asking for a key no entry takes (#2178).
    """
    if not (
        isinstance(default, str)
        and references.is_ref(references.ITEM, default)
        and references.ref_name(references.ITEM, default) == ""
        and isinstance(entry, dict)
        and "location" not in entry
        and set(entry) & (member["fields"] | {"name"})
    ):
        return
    # Reported at the entry, which is what its author has to change
    raise ForEachError(
        render_path(path[:2] + (FOR_EACH_KEY, member["index"])),
        f"entry {member['index']} of for_each step '{member['group']}' has no "
        f"'{field}' field, which an object entry needs; it has: {sorted(entry)}",
    )


_FOR_EACH_PATH = re.compile(rf"^steps\[(\d+)\]\.{FOR_EACH_KEY}(?![A-Za-z0-9_])(.*)$")


def expansion_error(written, error, supplied):
    """A ForEachError as a validation finding, {path, message}.

    A fault in the list itself, where `written` (the definition before
    substitution) feeds the step's for_each from 'variable:<name>', is at the
    value its author wrote - 'arguments.<name>' when the caller `supplied`
    it, else 'variables.<name>' - not at the template's step (#2178).
    """
    found = _FOR_EACH_PATH.match(error.path or "")
    if found:
        name = references.fed_variable(written, int(found[1]), (FOR_EACH_KEY,))
        if name is not None:
            where = "arguments" if name in supplied else "variables"
            return {
                "path": f"{where}.{name}{found[2]}",
                "message": f"{error} (set by variable '{name}')",
                "variable": name,
            }
    return {"path": error.path, "message": str(error)}


def _optional_item(value):
    """(field, has_default, default) when `value` is the optional item form
    {"item": "<field>", "default": ...}, else None. An object with other keys
    is an ordinary object that happens to carry an 'item' key."""
    if (
        isinstance(value, dict)
        and isinstance(value.get(OPTIONAL_ITEM_KEY), str)
        and value[OPTIONAL_ITEM_KEY] != ""
        and set(value) <= {OPTIONAL_ITEM_KEY, OPTIONAL_DEFAULT_KEY}
    ):
        return (
            value[OPTIONAL_ITEM_KEY],
            OPTIONAL_DEFAULT_KEY in value,
            value.get(OPTIONAL_DEFAULT_KEY),
        )
    return None


def _item_fields(value, in_default=False):
    """Every entry field a JSON value reads ('' for the whole entry), with
    whether the read is optional (it carries a default) and whether it sits
    inside an optional read's default. The for_each key itself is skipped."""
    if isinstance(value, str):
        if references.is_ref(references.ITEM, value):
            yield references.ref_name(references.ITEM, value), False, in_default
    elif isinstance(value, list):
        for item in value:
            yield from _item_fields(item, in_default)
    elif isinstance(value, dict):
        optional = _optional_item(value)
        if optional is not None:
            yield optional[0], optional[1], in_default
            yield from _item_fields(optional[2], True)
            return
        for key, item in value.items():
            if key != FOR_EACH_KEY:
                yield from _item_fields(item, in_default)


def _copy_leaf(value):
    """A copy of a leaf, or the leaf itself when it cannot be copied.

    An open handle or a live model object reaching a member is not a reason
    to fail a run - the step cache makes the same choice for a realized
    argument it cannot deep-copy (dw/step_cache.py, copy_containers).
    """
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


def _item(value, path, member):
    if member is None:
        raise ForEachError(
            render_path(path), f"'{value}' is only meaningful inside a for_each step"
        )
    field = references.ref_name(references.ITEM, value)
    entry = member["entry"]
    if field == "":
        return _copy_leaf(entry)
    if not isinstance(entry, dict):
        raise ForEachError(
            render_path(path),
            f"'{value}' asks for a field of entry '{member['key']}' of "
            f"for_each step '{member['group']}', which is not an object",
        )
    if field not in entry:
        raise ForEachError(
            render_path(path),
            f"'{value}' names no field of entry '{member['key']}' of for_each "
            f"step '{member['group']}'; it has: {sorted(entry)}",
        )
    return _copy_leaf(entry[field])


def _gather(value, path, groups):
    group = references.ref_name(references.GATHER, value)
    if group not in groups:
        raise ForEachError(
            render_path(path),
            f"'{value}' names no earlier for_each step. "
            f"for_each steps available here: {sorted(groups)}",
        )
    return [
        references.make_ref(references.PREVIOUS_RESULT, member_name(group, key))
        for key in groups[group]["keys"]
    ]


def _rewrite_reference(reference, path, groups, member):
    """A previous_result reference (without its prefix) as the expanded
    definition spells it: unchanged unless it names a for_each group."""
    if references.is_ref(references.VARIABLE, reference):
        return reference
    group = next((g for g in groups if reference_resolves_to(reference, g)), None)
    if group is None:
        if member is not None and reference_resolves_to(reference, member["group"]):
            raise ForEachError(
                render_path(path),
                f"'{reference}' names its own for_each step '{member['group']}'",
            )
        return reference
    if member is not None and member["entries"] == groups[group]["entries"]:
        # Same list: shot@open reads slice@open
        return member_name(group, member["key"]) + reference[len(group) :]
    where = (
        f"from inside for_each step '{member['group']}', which runs over a different list"
        if member is not None
        else "from outside a for_each step"
    )
    raise ForEachError(
        render_path(path),
        f"'{reference}' names the for_each step '{group}' {where}. Use "
        f"'{references.make_ref(references.GATHER, group)}' for every member's "
        f"result, or a reference "
        f"from a for_each step over the same list for the same-keyed member",
    )


def list_fields(definition):
    """What an entry of each list-driven variable has to carry, read off
    the definition: for every step whose for_each is 'variable:<name>',
    the fields its 'item:<field>' references name.

    Returns {<variable>: {"fields": [...] or None, "steps": [...]}} -
    fields sorted with 'name' first, or None when a step splices the
    whole entry with a bare 'item:' (the entries are values, not
    objects). A bare 'item:' that is only the default of an optional
    read ({"item": "video", "default": "item:"}) leaves the fields
    standing: an entry is then a value or an object. A literal for_each list is not an argument and is skipped.
    Reads the raw definition, no substitution, so the catalog and the
    validator derive the same answer from the file as written.
    """
    steps = definition.get("steps") if isinstance(definition, dict) else None
    if not isinstance(steps, list):
        return {}
    found = {}
    for step in steps:
        if not isinstance(step, dict):
            continue
        target = step.get(FOR_EACH_KEY)
        if not references.is_ref(references.VARIABLE, target):
            continue
        variable = references.ref_name(references.VARIABLE, target)
        entry = found.setdefault(variable, {"fields": set(), "steps": []})
        entry["steps"].append(step.get("name"))
        for field, _, in_default in _item_fields(step):
            if field == "" and in_default:
                # {"item": "video", "default": "item:"}: an entry may be
                # the value itself or an object carrying the field, so the
                # object's fields still stand (#2070)
                continue
            if field == "":
                entry["fields"] = None
            elif entry["fields"] is not None:
                entry["fields"].add(field)
    return {
        variable: {
            "fields": (
                None
                if entry["fields"] is None
                else ["name"] + sorted(entry["fields"] - {"name"})
            ),
            "steps": entry["steps"],
        }
        for variable, entry in found.items()
    }


def entry_field_warnings(definition, arguments=None):
    """Every entry key of a list-driven variable that no step reads.

    A caller who writes 'num_frame' for 'num_frames' gets the template's
    value for the field they meant to set, in silence; this names the
    key, at the entry it sits in, with the fields the list takes. A
    warning rather than an error: an entry may carry a note on purpose.
    Good `arguments` are folded in first, and a list the caller supplied
    is reported under 'arguments.', where they wrote it.
    """
    if not isinstance(definition, dict):
        return []
    variables = definition.get("variables")
    if not isinstance(variables, dict):
        return []
    variables = copy.deepcopy(variables)
    supplied = set()
    good = bool(arguments) and not argument_errors(definition, arguments)
    # the chosen bundle - the default one when no argument folds - as
    # Workflow._fold applies it
    apply_presets(definition, arguments if good else {}, variables, strict=False)
    if good:
        set_variables(arguments, variables)
        supplied = set(arguments)
    warnings = []
    for variable, spec in list_fields(definition).items():
        fields = spec["fields"]
        entries = variables.get(variable)
        if fields is None or not isinstance(entries, list):
            continue
        where = "arguments" if variable in supplied else "variables"
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                continue
            unknown = sorted(set(entry) - set(fields))
            if not unknown:
                continue
            label = repr(entry["name"]) if isinstance(entry.get("name"), str) else index
            warnings.append(
                f"{where}.{variable}[{index}]: entry {label} carries "
                f"{', '.join(repr(k) for k in unknown)}, which no step reads; "
                f"entries of '{variable}' take: {', '.join(fields)}"
            )
    return warnings
