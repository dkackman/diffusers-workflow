"""What a variable's value is allowed to be, declared by the author.

`validate_workflow` passed `num_frames: 61` on an H3 template and answered
`valid: true`, naming `num_frames` in `checked_arguments` - so the answer
claimed to cover the caller's value. The run then spent 138.7 s loading the
weights and the turbo LoRA, entered the text encoder, and failed on a check
against two integers:

    MiniMax-H3 generates between 5.0 and 15.0 seconds at 24 fps, so
    `num_frames`, rounded up to the next `17 * n + 5` the video VAE can
    encode, must be between 120 and 360, got 61 (rounded up to 73).

Every term in that message is a property of the model. None of it needed a
loaded pipeline - and nothing reachable over the API stated it, so a consumer
reading `num_frames: 124` with no range had no way to know the rule was
`17n + 5` from 124 (#96).

The rule is declared in the workflow, where `frame_snap` already puts the
same numbers for a chain step, and the engine holds no model knowledge of its
own (CLAUDE.md). A literal H3 `num_frames`, `width` or `height` a workflow
writes with no rule is checked in dw/pipeline_limits.py, against the limits
the pipeline class publishes. One shape, not two: a `variable_constraints` entry takes
`frame_snap`'s field names, and a chain step's `frame_snap` may be the string
`"constraint:<variable>"` so a template states `17n + 5` once rather than
twice in one file.

`snap` is chosen per model, by what its pipeline does with an off-grid value.
H3 rounds up, so its templates say `snap: "up"`. LTX-2.5's templates declare
the `8 * n + 1` grid with no `snap`, because those pipelines floor an off-grid
count rather than raising: rounding up here would be a second silent change
to the length, so the value is refused instead.

A constraint key is a plain variable name, matched wherever a value by that
name sits: a top-level variable, or a field of an entry of a `for_each` list
where some step hands that field to a pipeline (#145). `dialogue-short` has
no top-level `num_frames` at all - it has a `shots` list whose entries carry
one - and the rule is the model's either way.

A composing step's arguments are held to the child's rules as well, at the
parent's variable (`composed_constraint_errors`, #1756).

Checked in three places for the reasons the task-argument domains are
(dw/task_domains.py): statically in `validation_errors`, so a stored default
or a caller's argument outside the rule is a free refusal at the JSON path it
sits at; at run time before anything loads, where a value that arrived from
somewhere the static pass cannot see is snapped or refused; and reported
beside the variable's default by the catalog, which is the half that stops
the next consumer picking 61.
"""

import logging
import math
import numbers
import re

from . import references
from .presets import PRESETS_KEY, bundle_sources, coerced_bundles, effective_variables

logger = logging.getLogger("dw")

CONSTRAINTS_KEY = "variable_constraints"
# The fields a `frame_snap` block carries, which are the fields a constraint
# is checked on - the rest of a constraint says what to do about a violation
SNAP_FIELDS = ("modulus", "remainder", "min_frames", "max_frames")
# A string value's rule: its length once surrounding whitespace is dropped.
# A Music 3 `lyrics: ""` passed validation and failed at run time - the
# pipeline refuses empty lyrics, and an instrumental is a tag-only body, which
# the template's own `reason` says (#1199). A list value is held to the same
# rule by its entry count: an edit's `images: []` has nothing to edit (#1424)
MIN_LENGTH = "min_length"
# A variable with no default: it is declared `null` and this marks the null as
# "nothing given", so an omitted value is refused by name rather than by
# whatever a placeholder default would have resolved to (#1253). A stored
# default is not judged against it - there is none to judge
REQUIRED = "required"
# A string value's words against a sibling number of seconds, warned and
# never refused: music-long cuts a section at its `seconds`, so a lyric
# longer than that fits loses its last lines, and the rate is whatever the
# workflow measured (#1199 bench). A [bracketed] tag is markup, not a word
MAX_WORDS_PER_SECOND = "max_words_per_second"
SECONDS_FROM = "seconds_from"
# A value left at the workflow's own default, warned and never refused: the
# default serves, but the author knows what it cannot do that the caller's own
# value can, and says so in `reason` (#1810)
WARN_IF_DEFAULT = "warn_if_default"
_TAG = re.compile(r"\[[^\]\n]*\]")


def word_count(text):
    """The words in `text`, a [bracketed] tag not counting as one."""
    return len(_TAG.sub(" ", text).split())


def density_notice(name, value, constraint, siblings):
    """(message, words, most words allowed) for a string with more words than
    its seconds hold at the constraint's `max_words_per_second`, or None.

    The seconds are read from `siblings[seconds_from]`: the same list entry
    for an entry field, the workflow's variables for a top-level one. A
    value that is not a string, or seconds that are not a number yet (a
    reference), is not judged.
    """
    rate = constraint.get(MAX_WORDS_PER_SECOND)
    source = constraint.get(SECONDS_FROM)
    if not isinstance(value, str) or not rate or not isinstance(source, str):
        return None
    seconds = siblings.get(source) if isinstance(siblings, dict) else None
    if isinstance(seconds, bool) or not isinstance(seconds, numbers.Real):
        try:
            seconds = float(seconds) if isinstance(seconds, str) else None
        except ValueError:
            seconds = None
    if seconds is None or not math.isfinite(seconds) or seconds <= 0:
        return None
    words = word_count(value)
    allowed = rate * seconds
    if words <= allowed:
        return None
    reason = constraint.get("reason")
    because = f" - {reason}" if reason else ""
    return (
        (
            f"'{name}' has {words} words for {seconds:g} s ('{source}'), "
            f"{words / seconds:.2f} a second, past the {rate:g} this workflow "
            f"declares (about {math.floor(allowed)} words in {seconds:g} s), so "
            f"its last lines may never be heard{because}"
        ),
        words,
        math.floor(allowed),
    )


def _declared_value(definition, name):
    """The workflow's stored value for a variable: what a null is a stand-in
    for when the refusal has to say which type was wanted."""
    declared = definition.get("variables")
    return declared.get(name) if isinstance(declared, dict) else None


def declared_constraints(definition):
    """The workflow's constraint block, or {}."""
    constraints = definition.get(CONSTRAINTS_KEY)
    return constraints if isinstance(constraints, dict) else {}


def entry_constraint_fields(definition):
    """Which declared constraints reach inside a list-driven variable, as
    {variable: [constraint name, ...]}.

    A bound is a property of the model the value is handed to, not of the
    place the JSON put it: `dialogue-short` has no top-level `num_frames`
    at all, it has a `shots` list whose entries carry one, and the same
    `17 * n + 5` rule holds for each of them (#145). So a constraint key
    stays a plain variable name and is matched wherever a value by that
    name sits.

    Matched by what a step *consumes* rather than by the key's spelling:
    `list_fields` reads the `item:<field>` references the steps make, so a
    constraint reaches an entry field only when some step hands that field
    to a pipeline. An entry key nothing reads is already a warning
    (`entry_field_warnings`) and is not silently bound here.
    """
    from .for_each import list_fields

    constraints = declared_constraints(definition)
    if not constraints:
        return {}
    matched = {}
    for variable, spec in list_fields(definition).items():
        fields = spec.get("fields")
        if not fields:
            continue
        names = sorted(field for field in fields if field in constraints)
        if names:
            matched[variable] = names
    return matched


def entry_targets(definition, values):
    """Every (variable, index, field name, entry) a list-entry constraint
    applies to - the one walk the three checking layers share."""
    for variable, names in sorted(entry_constraint_fields(definition).items()):
        entries = values.get(variable)
        if not isinstance(entries, list):
            continue
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                continue
            for name in names:
                if name in entry:
                    yield variable, index, name, entry


def snap_block(constraint):
    """The `frame_snap`-shaped part of a constraint - what a chain step needs
    when it names the constraint rather than repeating it."""
    return {
        key: constraint[key]
        for key in SNAP_FIELDS
        if isinstance(constraint, dict) and key in constraint
    }


def _as_integer(value):
    """The value as an int, or None when this is not a number to check.

    A string that is still a reference, a null, a list: not a violation, just
    not something this pass can answer about.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real) and float(value).is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _grid(constraint):
    """The constraint's (modulus, remainder) with the remainder brought into
    [0, modulus), or None when there is no grid."""
    modulus = constraint.get("modulus")
    if not modulus:
        return None
    return modulus, constraint.get("remainder", 0) % modulus


def aligned(value, constraint):
    """The smallest value on the constraint's grid that is not below `value`,
    ignoring the range, or None when there is no grid to align to.

    The range is checked against *this* number rather than against what the
    caller wrote, because that is what the pipeline does: diffusers'
    `align_num_frames` snaps first and the duration bound then holds for the
    aligned count, which is why 346 frames is refused (it becomes 362) and
    108 is accepted (it becomes 124).
    """
    number = _as_integer(value)
    grid = _grid(constraint)
    if number is None or grid is None:
        return None
    modulus, remainder = grid
    steps = math.ceil((number - remainder) / modulus)
    target = steps * modulus + remainder
    while target < number:
        target += modulus
    return target


def aligned_down(value, constraint):
    """The largest value on the constraint's grid that is not above `value`
    and not below the remainder (n >= 0), or None when there is no grid or no
    grid value fits. The floor that matches `aligned`: `plan_cuts` uses it for
    the longest render a shot may have under `max_frames`."""
    number = _as_integer(value)
    grid = _grid(constraint)
    if number is None or grid is None:
        return None
    modulus, remainder = grid
    if number < remainder:
        return None
    return modulus * ((number - remainder) // modulus) + remainder


def effective(value, constraint):
    """The number the run will actually use - `value` itself, or what
    `snap: "up"` rounds it to. None when this is not a number to check."""
    number = _as_integer(value)
    if number is None:
        return None
    if constraint.get("snap") != "up":
        return number
    target = aligned(number, constraint)
    return number if target is None else target


def snapped(value, constraint):
    """What `value` becomes, or None when it is left alone.

    Only `snap: "up"` snaps, and only off the grid: rounding is a change to
    what the caller asked for, so it happens where the author said it should
    and nowhere else. 61 frames on an H3 template is not a request for 124 -
    it rounds to 73, which the range refuses; 130 is a request for 141 (#96).
    """
    number = _as_integer(value)
    target = effective(value, constraint)
    if target is None or target == number:
        return None
    return target


def _length_violations(value, constraint):
    """Why a string or list value breaks a `min_length` rule, as phrases.

    A string is measured in characters once surrounding whitespace is
    dropped, a list in entries. A null counts as empty: a pipeline handed
    None for its lyric fails the same way as one handed "", and an edit
    handed no reference images has nothing to edit (#1424: a MiniMax-H3-Image
    multi-reference `images: []` validated clean). Anything else (a number)
    is not this rule's to judge.
    """
    minimum = constraint.get(MIN_LENGTH)
    if minimum is None:
        return []
    if isinstance(value, list):
        if len(value) >= minimum:
            return []
        if minimum == 1:
            return ["must not be empty"]
        return [f"must have at least {minimum} entries"]
    if not (value is None or isinstance(value, str)):
        return []
    if len((value or "").strip()) >= minimum:
        return []
    if minimum == 1:
        return ["must not be empty"]
    return [f"must be at least {minimum} characters"]


def violations(value, constraint):
    """Why `value` breaks `constraint`, as phrases, or [] when it does not.

    Judged on the value the run would use, so a constraint that rounds is
    only ever refused for a bound the rounded number still breaks.
    """
    if constraint.get(MIN_LENGTH) is not None:
        return _length_violations(value, constraint)
    number = effective(value, constraint)
    if number is None:
        return []
    problems = []
    modulus = constraint.get("modulus")
    remainder = constraint.get("remainder", 0)
    if modulus and (number - remainder) % modulus != 0:
        problems.append(f"must be {modulus} * n + {remainder}")
    minimum = constraint.get("min_frames")
    if minimum is not None and number < minimum:
        problems.append(f"must be at least {minimum}")
    maximum = constraint.get("max_frames")
    if maximum is not None and number > maximum:
        problems.append(f"must be at most {maximum}")
    return problems


def _accepted(constraint, value=None, like=None):
    """The rule as a phrase a consumer can act on, which is the half of #96
    that stops the next caller picking 61: the range and the step, together.
    A `min_length` reads as a list's rule when the value judged is a list, or
    a null whose declared default (`like`) is one (#1433)."""
    parts = []
    minimum = constraint.get(MIN_LENGTH)
    if isinstance(value, list) or (value is None and isinstance(like, list)):
        if minimum == 1:
            parts.append("a non-empty list")
        elif minimum is not None:
            parts.append(f"a list of at least {minimum} entries")
    elif minimum == 1:
        parts.append("a non-empty string")
    elif minimum is not None:
        parts.append(f"a string of at least {minimum} characters")
    low, high = constraint.get("min_frames"), constraint.get("max_frames")
    if low is not None and high is not None:
        parts.append(f"{low} to {high}")
    elif low is not None:
        parts.append(f"{low} or more")
    elif high is not None:
        parts.append(f"{high} or less")
    modulus = constraint.get("modulus")
    if modulus:
        parts.append(f"{modulus} * n + {constraint.get('remainder', 0)}")
    return ", ".join(parts)


def required_refusal(name, value, constraint):
    """The refusal for a `required` variable left null, or None."""
    if not constraint.get(REQUIRED) or value is not None:
        return None
    reason = constraint.get("reason")
    because = f": {reason}" if reason else ""
    return f"'{name}' is required and has no default{because}"


def refusal(name, value, constraint, like=None):
    """The one wording every layer uses for a value outside its constraint."""
    missing = required_refusal(name, value, constraint)
    if missing is not None:
        return missing
    problems = violations(value, constraint)
    if not problems:
        return None
    reason = constraint.get("reason")
    because = f" - {reason}" if reason else ""
    target = snapped(value, constraint)
    rounding = f" (rounds up to {target})" if target is not None else ""
    shown = repr(value) if value is None or isinstance(value, str) else value
    return (
        f"'{name}' is {shown}{rounding}, which this workflow does not "
        f"accept: {'; '.join(problems)}. Accepted: {_accepted(constraint, value, like)}{because}. "
        f"The rule is declared on the workflow, so it is checked before "
        f"anything loads rather than after the weights are in memory"
    )


def checked_refusal(name, value, constraint, arguments, like=None):
    """`refusal`, except that checking the document (no `arguments`) does not
    judge a required variable's stored null: it has no default to judge
    (#1253)."""
    if arguments is None and required_refusal(name, value, constraint):
        return None
    return refusal(name, value, constraint, like)


def omitted_required_errors(definition):
    """Every `required` variable that a run given no arguments would leave
    null, as [{path, message}]. Validating a stored workflow by name asks
    whether it can run, even with no `arguments` (#1758); `constraint_errors`
    leaves the same null unjudged, since it reads that as the document."""
    constraints = declared_constraints(definition)
    if not constraints:
        return []
    values = effective_variables(definition, None)
    errors = []
    for name in sorted(constraints):
        constraint = constraints[name]
        if not isinstance(constraint, dict) or name not in values:
            continue
        message = required_refusal(name, values[name], constraint)
        if message is not None:
            errors.append({"path": f"variables.{name}", "message": message})
    return errors


def snap_notice(name, value, constraint):
    """The wording for a value that will be rounded, or None.

    A value the range still refuses after rounding is not a notice - it is a
    refusal, and saying both would be two answers to one mistake.
    """
    target = snapped(value, constraint)
    if target is None or violations(value, constraint):
        return None
    reason = constraint.get("reason")
    because = f" - {reason}" if reason else ""
    return (
        f"'{name}' is {value}, which this workflow rounds up to {target}"
        f"{because}. The run generates {target}, not {value}"
    )


def constraint_errors(definition, arguments=None, supplied=()):
    """Every declared constraint a value breaks, as [{path, message}].

    A value the caller supplied is reported at `arguments.<name>`, where they
    wrote it; a stored default at `variables.<name>`; a preset bundle's value
    at `presets.<selector>.<value>.<name>` - every bundle, chosen or not. A constraint that
    declares `snap: "up"` and can reach a legal value is a warning rather
    than an error - the run will round it, and saying so is the point.
    """
    constraints = declared_constraints(definition)
    if not constraints:
        return []
    # What the run uses: the chosen preset bundle under the arguments. A
    # value the chosen bundle set is left to the every-bundle pass below,
    # so it is reported once, where its author wrote it
    values = effective_variables(definition, arguments)
    from_bundle = bundle_sources(definition, arguments)
    errors = []
    for name in sorted(constraints):
        constraint = constraints[name]
        if not isinstance(constraint, dict) or name not in values:
            continue
        if name in from_bundle:
            continue
        message = checked_refusal(
            name, values[name], constraint, arguments, _declared_value(definition, name)
        )
        if message is None:
            # Either legal, or legal once rounded - a value the workflow
            # rounds is a warning (constraint_warnings), never an error
            continue
        where = "arguments" if name in (supplied or ()) else "variables"
        errors.append({"path": f"{where}.{name}", "message": message})
    for variable, index, name, entry in entry_targets(definition, values):
        if variable in from_bundle:
            continue
        message = refusal(name, entry[name], constraints[name])
        if message is None:
            continue
        where = "arguments" if variable in (supplied or ()) else "variables"
        errors.append(
            {"path": f"{where}.{variable}[{index}].{name}", "message": message}
        )
    # Every bundle, chosen or not: a bundle is a default the author wrote,
    # so one outside a rule is as wrong as a default outside it would be
    for selector, label, bundle in coerced_bundles(definition):
        where = f"{PRESETS_KEY}.{selector}.{label}"
        for name in sorted(bundle):
            constraint = constraints.get(name)
            if not isinstance(constraint, dict):
                continue
            message = refusal(name, bundle[name], constraint)
            if message is not None:
                errors.append({"path": f"{where}.{name}", "message": message})
        for variable, index, name, entry in entry_targets(definition, bundle):
            message = refusal(name, entry[name], constraints[name])
            if message is not None:
                errors.append(
                    {
                        "path": f"{where}.{variable}[{index}].{name}",
                        "message": message,
                    }
                )
    return errors


def composed_constraint_errors(errors, parent, index, child, step, supplied=()):
    """Append to `errors` what the child's own rules refuse in the arguments a
    composing step passes it. A composed child is validated on its own
    defaults, so without this a value the parent threads down was refused only
    when the child ran, after every earlier step had spent its GPU time
    (#1756).

    `parent` and `child` are Workflows, `index` the composing step's place in
    the parent as written, `step` its expanded `workflow` block and
    `supplied` the parent variables the caller passed. An error lands on the
    parent variable the value came from, or on the step's argument when it
    came from none. A value the parent's own rule already refuses is left to
    `constraint_errors`, so it is reported once, and a variable nobody has
    given a value yet is not judged.
    """
    definition = parent.workflow_definition
    passed = step.get("arguments")
    if not isinstance(passed, dict) or not passed:
        return
    # the step as written still names the variable each value came from
    written = definition["steps"][index]["workflow"].get("arguments") or {}
    parents = declared_constraints(definition)
    for error in constraint_errors(
        child.workflow_definition, passed, supplied=set(passed)
    ):
        head, _, target = error["path"].partition(".")
        name = target.split(".", 1)[0].split("[", 1)[0]
        # the child's own defaults and bundles are its own validation's
        if head != "arguments" or name not in passed:
            continue
        variable = references.ref_name(references.VARIABLE, written.get(name))
        if variable is None:
            path = f"steps[{index}].workflow.arguments.{target}"
        elif passed[name] is None and variable not in supplied:
            continue  # no stored default to judge (#1253)
        elif variable in parents and refusal(variable, passed[name], parents[variable]):
            continue
        else:
            source = "arguments" if variable in supplied else "variables"
            path = f"{source}.{variable}{target[len(name) :]}"
        message = f"Sub-workflow '{step['path']}': {error['message']}"
        finding = {"path": path, "message": message}
        # for_each members passing one value make one finding
        if finding not in errors:
            errors.append(finding)


def constraint_warnings(definition, arguments=None):
    """Every value a declared constraint will round, as messages.

    The silent half of #96: the engine already rounded `num_frames` up to the
    VAE's grid with a `logger.warning`, which by the #82 rule does not exist
    out there - a caller got a frame count they did not ask for and nothing
    said so.
    """
    constraints = declared_constraints(definition)
    if not constraints:
        return []
    defaulted = [message for message, _ in default_notices(definition, arguments)]
    # the chosen preset bundle's values round as a caller's would
    values = effective_variables(definition, arguments)
    notices = []
    for name in sorted(constraints):
        constraint = constraints[name]
        if not isinstance(constraint, dict) or name not in values:
            continue
        notice = snap_notice(name, values[name], constraint)
        if notice is not None:
            notices.append(notice)
    for variable, index, name, entry in entry_targets(definition, values):
        notice = snap_notice(name, entry[name], constraints[name])
        if notice is not None:
            notices.append(f"{variable}[{index}]: {notice}")
    notices.extend(message for message, _ in density_notices(definition, values))
    return notices + defaulted


def default_notices(definition, arguments):
    """(message, variable) for every `warn_if_default` value a call with
    `arguments` leaves at the workflow's own default. None checks the document
    rather than a call, and draws nothing.

    Where a `for_each` list's entries take a field by the same name, only the
    entries without it use the default, so only they are named. Reads the
    definition as written: once folded, a default and a caller's value look
    the same.
    """
    from .for_each import list_fields

    constraints = declared_constraints(definition)
    declared = definition.get("variables")
    flagged = sorted(
        name
        for name, constraint in constraints.items()
        if isinstance(constraint, dict) and constraint.get(WARN_IF_DEFAULT)
    )
    if arguments is None or not flagged or not isinstance(declared, dict):
        return []
    values = effective_variables(definition, arguments)
    found = []
    for name in flagged:
        if name not in declared or values.get(name) not in (None, declared[name]):
            continue
        lists = [
            variable
            for variable, spec in sorted(list_fields(definition).items())
            if name in (spec["fields"] or ())
        ]
        without = [
            f"{variable}[{index}]"
            + (f" '{entry['name']}'" if entry.get("name") else "")
            for variable in lists
            if isinstance(values.get(variable), list)
            for index, entry in enumerate(values[variable])
            if isinstance(entry, dict) and name not in entry
        ]
        if lists and not without:
            continue
        where = f", which {', '.join(without)} will use" if without else ""
        reason = constraints[name].get("reason")
        because = f": {reason}" if reason else ""
        found.append(
            (f"'{name}' is left at this workflow's default{where}{because}", name)
        )
    return found


def warn_defaults(definition, arguments):
    """The run's half of `default_notices`, called before the arguments are
    folded into the definition."""
    from .events import emit_warning

    for message, name in default_notices(definition, arguments or {}):
        emit_warning(message, kind="value_left_at_default", variable=name)


def density_notices(definition, values):
    """Every value with more words than its seconds hold, as
    (message, fields) - the one walk the validate and run passes share."""
    constraints = declared_constraints(definition)
    found = []
    for name in sorted(constraints):
        constraint = constraints[name]
        if not isinstance(constraint, dict) or name not in values:
            continue
        answer = density_notice(name, values[name], constraint, values)
        if answer is not None:
            message, words, allowed = answer
            found.append(
                (message, {"variable": name, "words": words, "max_words": allowed})
            )
    for variable, index, name, entry in entry_targets(definition, values):
        answer = density_notice(name, entry[name], constraints[name], entry)
        if answer is not None:
            message, words, allowed = answer
            found.append(
                (
                    f"{variable}[{index}]: {message}",
                    {
                        "variable": f"{variable}[{index}].{name}",
                        "words": words,
                        "max_words": allowed,
                    },
                )
            )
    return found


def snap_constraints(definition, variables):
    """Round every value a `snap: "up"` rule rounds, in place, and say what
    changed. Pure apart from the rounding: never raises and never emits, so
    validation can see the value the run will use without the run's
    warnings or refusals (those stay in apply_constraints and
    constraint_errors)."""
    constraints = declared_constraints(definition)
    changes = []
    if not constraints or not isinstance(variables, dict):
        return changes
    for name in sorted(constraints):
        constraint = constraints[name]
        if not isinstance(constraint, dict) or name not in variables:
            continue
        notice = snap_notice(name, variables[name], constraint)
        if notice is not None:
            variables[name] = snapped(variables[name], constraint)
            changes.append((notice, name, variables[name]))
    for variable, index, name, entry in entry_targets(definition, variables):
        notice = snap_notice(name, entry[name], constraints[name])
        if notice is not None:
            entry[name] = snapped(entry[name], constraints[name])
            changes.append(
                (
                    f"{variable}[{index}]: {notice}",
                    f"{variable}[{index}].{name}",
                    entry[name],
                )
            )
    return changes


def apply_constraints(definition, variables):
    """Refuse or round the run's variable values, before anything loads.

    The run-time half, and the backstop for everything the static pass cannot
    see - an inline workflow, a value a parent workflow passed down. Rounds in
    place and emits a warning for each rounded value, so a frame count the run
    changed reaches the job's `warnings` rather than only the log; raises
    ValueError for a value no rule can reach.
    """
    from .events import emit_warning

    constraints = declared_constraints(definition)
    if not constraints or not isinstance(variables, dict):
        return
    for message, label, value in snap_constraints(definition, variables):
        emit_warning(message, kind="value_snapped", variable=label, value=value)
    for message, fields in density_notices(definition, variables):
        emit_warning(message, kind="text_may_overrun", **fields)
    for name in sorted(constraints):
        constraint = constraints[name]
        if not isinstance(constraint, dict) or name not in variables:
            continue
        message = refusal(
            name, variables[name], constraint, _declared_value(definition, name)
        )
        if message is not None:
            raise ValueError(message)
    # The same refusal for a value sitting in a list entry, where the rule
    # is the model's all the same (#145)
    for variable, index, name, entry in entry_targets(definition, variables):
        message = refusal(name, entry[name], constraints[name])
        if message is not None:
            raise ValueError(f"{variable}[{index}]: {message}")


class ConstraintReferenceError(ValueError):
    """A `frame_snap: "constraint:x"` naming nothing declared, found while
    resolving - with the JSON `path` it sits at and the `message`
    constraint_reference_errors gives it, so validation can report it as a
    finding. It is only reachable there when the name arrived through a
    'variable:', which the pre-expansion check cannot see."""

    def __init__(self, path, message):
        super().__init__(f"{path}: {message}")
        self.path = path
        self.message = message


def resolve_constraint_references(definition):
    """Replace every `"frame_snap": "constraint:<name>"` with the declared
    constraint's numbers, in place.

    So a template states `17n + 5` once - on the variable, where the catalog
    reports it and validation checks it - rather than twice, with a chain
    step's copy free to drift from it. A name that is not declared is an
    error rather than a silently absent constraint: a chain that snapped to
    nothing would stitch segments the pipeline refuses. Raises
    ConstraintReferenceError, at the first such name's path.
    """
    for problem in constraint_reference_errors(definition):
        raise ConstraintReferenceError(problem["path"], problem["message"])
    constraints = declared_constraints(definition)

    def walk(node):
        if isinstance(node, list):
            for item in node:
                walk(item)
            return
        if not isinstance(node, dict):
            return
        reference = node.get("frame_snap")
        name = references.ref_name(references.CONSTRAINT, reference)
        if name is not None:
            node["frame_snap"] = snap_block(constraints[name])
        for value in node.values():
            walk(value)

    walk(definition)
    return definition


def constraint_reference_errors(definition):
    """`frame_snap: "constraint:x"` naming nothing declared, as
    [{path, message}] - the validation-time form of the error
    resolve_constraint_references raises."""
    constraints = declared_constraints(definition)
    errors = []

    def walk(node, path):
        if isinstance(node, list):
            for index, item in enumerate(node):
                walk(item, f"{path}[{index}]")
            return
        if not isinstance(node, dict):
            return
        for key, value in node.items():
            where = f"{path}.{key}" if path else key
            name = (
                references.ref_name(references.CONSTRAINT, value)
                if key == "frame_snap"
                else None
            )
            if name is not None and name not in constraints:
                errors.append(
                    {
                        "path": where,
                        "message": (
                            f"'{value}' names no entry of this workflow's "
                            f"'variable_constraints'. Declared: "
                            + (", ".join(sorted(constraints)) or "<none>")
                        ),
                    }
                )
            walk(value, where)

    walk(definition, "")
    return errors
