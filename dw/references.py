"""The workflow reference prefixes, spelled once.

A string value in a workflow definition that starts with one of these is a
reference, not a literal: something to substitute (`variable:`, `item:`),
an earlier step's result (`previous_result:`, `gather:`), a file or text to
fetch (`asset:`, `output:`, `prompt:`), a python value (`constant:`), a
packaged sub-workflow (`builtin:`) or a declared rule (`constraint:`).
Every module that tests for, strips or builds one does it through this
module, and no other module spells a prefix
(`scripts/arch_metrics.py` counts any that do).

It also holds how a reference's location is written: the separator in a
for_each member's name (`<group>@<entry>`), a JSON path to a value
(`steps[3].task.arguments.videos[1]`), and the walk over an expanded
definition's steps that finds each one's author index and member
(`iter_steps`).

This module imports nothing from dw (the standard library only), so every module can import it.
"""

from inspect import Parameter, signature

ASSET = "asset:"
OUTPUT = "output:"
PROMPT = "prompt:"
VARIABLE = "variable:"
PREVIOUS_RESULT = "previous_result:"
CONSTANT = "constant:"
ITEM = "item:"
GATHER = "gather:"
BUILTIN = "builtin:"
CONSTRAINT = "constraint:"
# A sub-workflow path naming a model preference (dw/preferences.py): rewritten
# to its resolved target in Workflow._expand, before any reader of the path
# sees it, so it is never left for realization (not DEFERRED)
PREFERENCE = "preference:"
# Not a workflow reference: names a workspace as a note target (PUT /api/notes)
WORKSPACE = "workspace:"

# The key naming the file an argument object is constructed from
FROM_FILE_KEY = "from_file"

# The key naming the step whose output an argument object is constructed from
FROM_PREVIOUS_RESULT_KEY = "from_previous_result"

# The key holding the arguments an argument object is constructed from, for a type
# that takes its contents as plain fields rather than opening media itself
FROM_ARGUMENTS_KEY = "from_arguments"

# The key that repeats a step once per entry of a list
FOR_EACH_KEY = "for_each"
# {"item": "<field>", "default": <value>}: a field an entry may leave out
OPTIONAL_ITEM_KEY = "item"
OPTIONAL_DEFAULT_KEY = "default"

# Still to be substituted: what the variable and for_each passes replace.
# A check that runs on the substituted definition skips a value still
# spelled this way - it is an entry field or a variable those passes left
SUBSTITUTED = (VARIABLE, ITEM)
# Not a literal until the run reaches the step: substitution plus the
# results of earlier steps
UNRESOLVED = (VARIABLE, ITEM, PREVIOUS_RESULT, GATHER)
# Anything a value may still hold before realization: the unresolved
# prefixes plus the ones realize_args fetches or looks up
DEFERRED = UNRESOLVED + (ASSET, OUTPUT, PROMPT, CONSTANT, BUILTIN)
# The references whose text is not yet a file name (a text task's font): the
# unresolved ones plus the prompt, constant and builtin lookups
NAMES_NO_FILE = UNRESOLVED + (PROMPT, CONSTANT, BUILTIN)
# What a stored prompt's text may not begin with: it would be resolved a
# second time (or expand into iteration) once the prompt is substituted in.
# The order is the order the refusal message lists them in
RESERVED_TEXT = (PREVIOUS_RESULT, VARIABLE, CONSTANT, ASSET, OUTPUT, PROMPT)
# A media argument's value that names a file only once the run reaches the
# step: an earlier step's result or a variable
LAZY_MEDIA = (PREVIOUS_RESULT, VARIABLE)


def is_ref(kind, value):
    """Whether `value` is a reference of `kind` - one prefix, or a tuple of
    them (any of). False for anything that is not a string."""
    return isinstance(value, str) and value.startswith(kind)


def _single(kind):
    # A prefix set has no one name to strip or build with - is_ref is the
    # only helper that takes one
    if not isinstance(kind, str):
        raise TypeError(f"expected one reference prefix, got {kind!r}")


def ref_name(kind, value):
    """What follows the `kind` prefix in `value`, or None when `value` is
    not a reference of that kind. `kind` is a single prefix."""
    _single(kind)
    if not is_ref(kind, value):
        return None
    return value[len(kind) :]


def make_ref(kind, name):
    """The reference of `kind` naming `name`: make_ref(ASSET, "iris.png")
    is "asset:iris.png"."""
    _single(kind)
    return f"{kind}{name}"


def optional_item(value):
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


def author_index(source_indices, index):
    """The index, in the steps the author wrote, of expanded step `index`.

    `expand_for_each` records one source index per expanded step, so an
    error in a for_each member is reported at the template step it came
    from. Without a record (no expansion, or a list too short) the step is
    its own source."""
    if source_indices is not None and index < len(source_indices):
        return source_indices[index]
    return index


# A for_each member is named `<group>@<entry>`
MEMBER_SEPARATOR = "@"

# The characters a variable name may hold after its first.
# `security.validate_variable_name` builds its pattern from this, and a
# for_each entry's name is checked by that validator, so `member_keys` reads
# the same set to find where a member key ends - one owner for both
VARIABLE_NAME_CHARACTERS = (
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
)


def member_keys(name):
    """The for_each member keys a name carries: `cold_open` for
    `shot@cold_open` and for a file named `...-shot@cold_open.0-0.0.mp4`.
    A key is an entry's name (a variable name) or its index, so it ends at
    the first character outside `VARIABLE_NAME_CHARACTERS`. Empty for a name
    with no separator."""
    if not isinstance(name, str):
        return []
    keys = []
    for part in name.split(MEMBER_SEPARATOR)[1:]:
        end = 0
        while end < len(part) and part[end] in VARIABLE_NAME_CHARACTERS:
            end += 1
        if end:
            keys.append(part[:end])
    return keys


def member_suffix(name):
    """The `" in member '<name>'"` a message ends with when its step is a
    for_each member, else "".

    A path is reported at the step the author wrote (`author_index`), which
    every member of one group shares, so the message says which member it
    was."""
    if isinstance(name, str) and MEMBER_SEPARATOR in name:
        return f" in member '{name}'"
    return ""


def iter_steps(steps, source_indices=None, key=None):
    """Every dict step in `steps`, as `(index, step, block, source, where)`.

    The walk each validation pass over a substituted, expanded definition
    makes: `steps` is the definition's "steps" (anything but a list yields
    nothing), a step that is not a dict is skipped, and with `key` ("pipeline",
    "task", "result", ...) so is one whose `step[key]` is not a dict - `block`
    is that dict, or None without a `key`. `source` is the step's
    `author_index` and `where` its `member_suffix`, so an error lands at a
    path in the file the author wrote and names the member. One walk rather
    than a copy per pass (#790)."""
    if not isinstance(steps, list):
        return
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            continue
        block = None
        if key is not None:
            block = step.get(key)
            if not isinstance(block, dict):
                continue
        yield (
            index,
            step,
            block,
            author_index(source_indices, index),
            member_suffix(step.get("name")),
        )


def iter_list_entries(steps, source_indices=None):
    """Every entry of every list argument of the pipeline steps, as
    `(source, where, key, index, entry)`, with `source` and `where` as
    `iter_steps` gives them. An entry of any type is yielded."""
    for _, _, pipeline, source, where in iter_steps(steps, source_indices, "pipeline"):
        arguments = pipeline.get("arguments")
        if not isinstance(arguments, dict):
            continue
        for key, entries in arguments.items():
            if isinstance(entries, list):
                for index, entry in enumerate(entries):
                    yield source, where, key, index, entry


def fed_variable(written, source, path):
    """The declared variable the value at `path` in written step `source`
    came through (`"video": "variable:segment"`), or None.

    `written` is the definition as the author wrote it, before substitution,
    with its `variables` block. The validation passes walk the substituted
    definition, where a `variable:` reference already reads as its value
    (or, for a null value, is gone, #209), so this is the one place that asks
    the written step what fed a refused argument: a null required task
    argument (#364) and a wrong-media file (#1896) both name it, and their
    errors carry `variable: <name>`. None when nothing declares the name,
    when the value was literal, and when the written step can't be walked to
    `path` (a for_each member, whose written form is its template)."""
    declared = written.get("variables") if isinstance(written, dict) else None
    if not isinstance(declared, dict):
        return None
    for value in _written_values(written, source, path):
        name = ref_name(VARIABLE, value)
        if name is not None:
            return name if name in declared else None
    return None


def fed_item_field(written, source, path):
    """The entry field the value at `path` in written for_each step `source`
    is read from (`"item:at_seconds"`, or the optional form with a default),
    or None. `written` and `path` are as `fed_variable` takes them; "" is a
    read of the whole entry (`"item:"`)."""
    for value in _written_values(written, source, path):
        optional = optional_item(value)
        if optional is not None:
            return optional[0]
        field = ref_name(ITEM, value)
        if field is not None:
            return field
    return None


def _written_values(written, source, path):
    """Written step `source`, then the value at each part of `path` in turn,
    ending early where the written step cannot be walked further."""
    steps = written.get("steps") if isinstance(written, dict) else None
    if not isinstance(steps, list) or not isinstance(source, int):
        return
    if not 0 <= source < len(steps):
        return
    value = steps[source]
    yield value
    for part in path:
        if isinstance(part, int) and isinstance(value, list) and part < len(value):
            value = value[part]
        elif isinstance(part, str) and isinstance(value, dict):
            value = value.get(part)
        else:
            return
        yield value


def render_path(path):
    """'steps[3].task.arguments.videos[1]' - the same shape schema errors use."""
    rendered = ""
    for part in path:
        if isinstance(part, int):
            rendered += f"[{part}]"
        elif rendered:
            rendered += f".{part}"
        else:
            rendered = str(part)
    return rendered


def iter_previous_result_references(value, *, descend_into_from, path=()):
    """Every previous-result reference under `value`, as `(path, name, via)`.

    `path` is the tuple of keys and list indices that reaches it. `via` is
    "prefix" for a string spelled `previous_result:<name>` (`name` is what
    follows the prefix) and "key" for a `from_previous_result` string, which
    names its step bare (`name` is the string as written).

    A `from_previous_result` value that is not a string is walked like any
    other. One that is a string is yielded as "key" and, only when
    `descend_into_from` is true, walked too - so a prefixed spelling written
    there yields a second, "prefix" reference at the same path. Callers
    filter what they want: a `variable:` value, say, is yielded as written.
    """
    if isinstance(value, dict):
        for key, item in value.items():
            here = path + (key,)
            if key == FROM_PREVIOUS_RESULT_KEY and isinstance(item, str):
                yield here, item, "key"
                if not descend_into_from:
                    continue
            yield from iter_previous_result_references(
                item, descend_into_from=descend_into_from, path=here
            )
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from iter_previous_result_references(
                item, descend_into_from=descend_into_from, path=path + (index,)
            )
    elif is_ref(PREVIOUS_RESULT, value):
        yield path, ref_name(PREVIOUS_RESULT, value), "prefix"


def named_from_file_parameters(object_type):
    """The keyword names an object type's from_file() takes, or None if it takes any.

    None when from_file() has a **kwargs, which is handed every key; otherwise the
    POSITIONAL_OR_KEYWORD and KEYWORD_ONLY names of its signature. The one owner of
    which keys of a from_file description reach from_file() (`dw/arguments.py` splits
    on it; `dw/reference_limits.py` validates on it).
    """
    parameters = signature(getattr(object_type, FROM_FILE_KEY)).parameters
    if any(p.kind is Parameter.VAR_KEYWORD for p in parameters.values()):
        return None
    return {
        name
        for name, p in parameters.items()
        if p.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
    }


def has_field(target, name):
    """Whether an object (or its type) has a field by that name: the one field test.

    A dataclass field with no default is not a class attribute, so the type's
    declared fields count as well as `hasattr`.
    """
    object_type = target if isinstance(target, type) else type(target)
    return hasattr(target, name) or name in (
        getattr(object_type, "__dataclass_fields__", None) or ()
    )


def no_field_message(object_type, name):
    """The refusal for a key the type has no field for and its from_file() does not take."""
    fields = getattr(object_type, "__dataclass_fields__", None)
    takes = f" - it holds {', '.join(fields)}" if fields else ""
    return (
        f"{object_type.__name__} has no field '{name}', and its "
        f"{FROM_FILE_KEY}() does not take it either{takes}"
    )
