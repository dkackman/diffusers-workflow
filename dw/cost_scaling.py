"""How far a run's arguments moved it from the defaults a curated `cost`
figure was measured at, and that figure scaled to match (#267, #593, #866).

A workflow's `cost` entry is measured at its variable defaults. The
variables its `cost_drivers` names are the ones the author says move that
figure: a generic diffusers driver (`num_inference_steps`, `width` and
`height`, `num_frames`, per list entry summed) scales it in proportion
(`scale_curated`), and so does any driver a `cost` entry names in its
`scales_with` (a Music 3 `audio_duration`, or that field summed over a
list driver's entries - #1199); a `denoising_step_list` driver scales by the
passes it runs, `len - 1` (#1316, `dw/step_passes.py`); any other declared driver that moved has no
rule to scale by, so the figure is kept and flagged. A `cost` entry's
`guide_factor` prices a pipeline step that lays in a `guides` clip at that
many times one without (`guide_scaling`, #1426): a ref2va guide's rows are
denoised every pass beside the target's, so it is no driver. `dw/plan.py` prices the run
and applies the answer (`_scaled`); `dw/server/deps.py` scales an inherited
figure with the same `scale_curated`, so an inline copy and its template
quote one request alike. The basis labels an estimate carries live here
because the scaled figure is the first place one is chosen.

Nothing here knows a model: the drivers are the workflow's own
declaration, and the defaults its own `variables`.
"""

import json
import math

from .presets import effective_variables
from .step_passes import STEP_LIST_KEY, step_list_passes
from .cost_chain import (  # noqa: F401 - re-exported
    CHAIN_LENGTH_DRIVERS,
    _resolved,
    _chain_blocks,
    _chain_segments,
    _chain_retries,
    _chain_checks_audio,
    _chain_checks_words,
    _is_literal_text,
    _chain_lined_segments,
    _chain_kept,
    STOP_AFTER_UNRESOLVED_NOTE,
    _chain_stop_after,
    matched_chain,
)

# The basis an estimate quotes its minutes on
UNKNOWN = "unknown"
CATALOG = "catalog"
PER_ENTRY = "per_entry"
DERIVED = "derived"
OTHER_DEVICE = "other_device"
OBSERVED = "observed"
INHERITED = "inherited"

COST_DRIVERS_KEY = "cost_drivers"


def _declared_drivers(definition):
    """The variables the author says move this workflow's cost - the same
    rule `dw/server/observed_cost.py`'s `declared_drivers` applies, kept
    local so this module does not import the server package (#267)."""
    drivers = definition.get(COST_DRIVERS_KEY)
    if not isinstance(drivers, list):
        return []
    variables = definition.get("variables") or {}
    return [name for name in drivers if isinstance(name, str) and name in variables]


def _driver_comparable(value):
    """A driver value as something hashable and stable across JSON round
    trips, mirroring `dw/server/observed_cost.py`'s `_comparable`."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return json.dumps(value, sort_keys=True, default=str)


def _numeric_fields(entries):
    """{field: {values}} over the numeric fields of a list's dict entries. A
    numeric string ("243") counts as its number, as `_driver_comparable` does
    for a scalar driver."""
    fields = {}
    if not isinstance(entries, list):
        return fields
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        for key, value in entry.items():
            number = _driver_comparable(value)
            if isinstance(number, float) and math.isfinite(number):
                fields.setdefault(key, set()).add(number)
    return fields


LIST_ENTRY_COST_FIELDS = ("num_frames",)


def _list_entry_field_shifted(default_entries, effective_entries):
    """Whether a list driver's entries carry a numeric field (a per-shot
    `num_frames`, say) with a value none of the default entries had. The
    curated figure was measured over the default entries' values, so a value
    outside them has no matching bucket - the #267 rule applied inside a
    list driver (#593)."""
    measured = _numeric_fields(default_entries)
    for field, values in _numeric_fields(effective_entries).items():
        # Only a field that sets how long a shot renders moves its cost; a
        # start_frame or cut_frames is a position that moves with the count
        if (
            field in LIST_ENTRY_COST_FIELDS
            and field in measured
            and not values <= measured[field]
        ):
            return True
    return False


# The generic diffusers argument names a curated figure scales along when a
# run moves one off the default it was measured at (#866). Any other declared
# scalar driver (H3's weights_dtype, a music audio_duration) has no rule to
# scale by, so moving it keeps the figure and flags it (`_scaled`).
STEPS_DRIVER = "num_inference_steps"
FRAMES_DRIVER = "num_frames"
SCALABLE_DRIVERS = (STEPS_DRIVER, "width", "height", FRAMES_DRIVER)


# The least a canvas may scale a figure down to, as a share of the measured
# area: below it a pass stops getting cheaper with pixels (audio tokens, the
# text encode, fixed per-pass overhead), so straight proportion quoted a 64x64
# video with audio 18 times under what it ran (#2125)
CANVAS_FLOOR_RATIO = 0.25
CANVAS_FLOOR_NOTE = "counted as 1/4 of that area, the least a smaller canvas saves"


def _positive(value):
    """A driver value as a positive finite number, or None."""
    number = _driver_comparable(value)
    if isinstance(number, float) and math.isfinite(number) and number > 0:
        return number
    return None


def _shown(number):
    return f"{round(number, 1):g}"


def _reference_label(found, factor, exponent):
    """A video reference's reason: the factor at two places, so it agrees with
    the minutes beside it (#1958)."""
    shown = " + ".join(f"{frames} of {own} frames" for frames, own in found)
    named = (
        f"video reference {shown}" if found else "no video reference of known length"
    )
    return (
        f"{named} (x{round(factor, 2):g}, "
        f"(1 + reference frames / frames) ^ {round(exponent, 2):g})"
    )


def scale_curated(minutes, defaults, effective):
    """`minutes` measured at `defaults`, scaled to a run at `effective`, as
    (minutes, axes), or None when a moved value is not a number (#866).

    Both are {driver: value} over `SCALABLE_DRIVERS`. Plain proportional
    scaling - steps/steps0 x (w.h)/(w0.h0) x frames/frames0 - with no fixed
    term for the model load and decode, so it over-quotes a little when a
    value rises and under-quotes when one falls. The canvas ratio alone is
    held at `CANVAS_FLOOR_RATIO` or more (#2125). `axes` names each axis that
    moved, for a caller to read ("steps 30 vs 9"); empty when none did.
    """
    moved = {
        name
        for name in SCALABLE_DRIVERS
        if name in effective
        and _driver_comparable(effective[name])
        != _driver_comparable(defaults.get(name))
    }
    if not moved:
        return minutes, []
    values = {}
    for name in SCALABLE_DRIVERS:
        if name not in effective:
            continue
        pair = (_positive(defaults.get(name)), _positive(effective[name]))
        if None in pair:
            if name in moved:
                return None
            continue
        values[name] = pair
    factor = 1.0
    axes = []
    if STEPS_DRIVER in moved:
        was, now = values[STEPS_DRIVER]
        factor *= now / was
        axes.append(f"steps {_shown(now)} vs {_shown(was)}")
    canvas = [name for name in ("width", "height") if name in moved]
    area = math.prod(values[name][1] / values[name][0] for name in canvas)
    floored = f" ({CANVAS_FLOOR_NOTE})" if area < CANVAS_FLOOR_RATIO else ""
    factor *= max(area, CANVAS_FLOOR_RATIO)
    if canvas and "width" in values and "height" in values:
        (w0, w), (h0, h) = values["width"], values["height"]
        axes.append(
            f"canvas {_shown(w)}x{_shown(h)} vs {_shown(w0)}x{_shown(h0)}{floored}"
        )
    else:
        axes.extend(
            f"{name} {_shown(values[name][1])} vs {_shown(values[name][0])}{floored}"
            for name in canvas
        )
    if FRAMES_DRIVER in moved:
        was, now = values[FRAMES_DRIVER]
        factor *= now / was
        axes.append(f"frames {_shown(now)} vs {_shown(was)}")
    return minutes * factor, axes


SCALES_WITH_KEY = "scales_with"


def _declared_proportional(definition):
    """The names the workflow's `cost` entries say their figure is
    proportional to (`scales_with`), beyond the generic diffusers ones. The
    model's rule, declared by the workflow: the engine knows no music
    argument of its own."""
    names = []
    for entry in definition.get("cost") or []:
        declared = entry.get(SCALES_WITH_KEY) if isinstance(entry, dict) else None
        for name in declared if isinstance(declared, list) else ():
            if isinstance(name, str) and name not in names:
                names.append(name)
    return names


def _entry_frames(entries, field=FRAMES_DRIVER):
    """The per-entry `field` (`num_frames` by default) of a list's entries
    as numbers, or None when an entry carries none (or a non-numeric one)."""
    if not isinstance(entries, list) or not entries:
        return None
    frames = []
    for entry in entries:
        number = _positive(entry.get(field)) if isinstance(entry, dict) else None
        if number is None:
            return None
        frames.append(number)
    return frames


def _field_values(entries, field):
    """Each entry's `field` as written (None where an entry has none), or
    None when `entries` is not a list."""
    if not isinstance(entries, list):
        return None
    return [entry.get(field) if isinstance(entry, dict) else None for entry in entries]


def _list_frames_scaling(
    name, default_entries, effective_entries, list_entries, field=FRAMES_DRIVER
):
    """A list driver's per-entry frames as (factor, axis) - (1.0, None)
    unmoved - or None when they moved past scaling (#593, #866). The sum
    over entries, or with the length priced already (`_repriced`, a
    `per_entry` rate) the mean per entry, and the axis names that (#1773)."""
    measured = _entry_frames(default_entries, field)
    running = _entry_frames(effective_entries, field)
    if measured is None or running is None:
        # Nothing to sum on one side: only a frame count outside the values
        # the default entries carried leaves no figure, as before (#593)
        if field == FRAMES_DRIVER:
            if _list_entry_field_shifted(default_entries, effective_entries):
                return None
        elif _field_values(default_entries, field) != _field_values(
            effective_entries, field
        ):
            # A declared scales_with field that moved where it cannot be
            # summed (an entry without it, or not a number) leaves no figure
            # to scale, rather than quoting the curated one as if unmoved
            return None
        return 1.0, None
    was, now = sum(measured), sum(running)
    if was == now:
        return 1.0, None
    factor, per = now / was, ""
    if name in list_entries:
        factor = (now / len(running)) / (was / len(measured))
        if math.isclose(factor, 1.0):
            return 1.0, None
        if len(running) != len(measured):
            # The length is named as its own ratio, so the means are (#1773)
            now, was, per = now / len(running), was / len(measured), " per entry"
    label = "frames" if field == FRAMES_DRIVER else field
    return factor, f"{label} {_shown(now)} vs {_shown(was)}{per} over {name}"


# One Whisper pass on CPU per checked attempt, at the first pass's 3.0 s on
# lem (bench/records/words.md): the warm passes are 1.3 s, so this is the
# worst case, as the re-roll count is
WORDS_CHECK_MINUTES = 0.05


def words_check_term(definition, variables):
    """(minutes, axis) the words measure adds to a checked chain's quote
    (#1262), (0.0, None) when it is off: one Whisper pass per attempt of
    each checked segment, segment 1 among them, in the worst case
    L(1 + retries) passes, L the segments past the kept ones that have a
    line (`_chain_lined_segments`). Additive, not a factor - it does not
    grow with the canvas or the steps.

    Not priced: the second pass of a failed words check on a segment with
    a head trim (`line_clipped_at_head`, #1300). It runs only on a failure,
    on a model the first pass warmed, so it stays inside the per-pass worst
    case above."""
    if not _chain_checks_words(definition, variables):
        return 0.0, None
    segments = _chain_segments(definition, variables)
    if not segments:
        return 0.0, None
    # A probe checks only the segments it renders
    stop = _chain_stop_after(definition, variables)[0]
    segments = min(segments, stop) if stop else segments
    kept = min(_chain_kept(definition, variables)[0], segments)
    lined = _chain_lined_segments(definition, variables, kept, segments)
    passes = lined * (1 + _chain_retries(definition, variables))
    if passes <= 0:
        return 0.0, None
    minutes = passes * WORDS_CHECK_MINUTES
    return minutes, f"words check: {passes} Whisper pass(es), {_shown(minutes)} min"


def with_words_check(price, definition, expanded):
    """`price` with `words_check_term` added: its minutes, a `derived`
    basis (another device's stays `other_device`), and the term named in
    `scaled`. A price with no minutes, or a chain not words-checked, is
    returned as it is."""
    minutes, axis = words_check_term(definition, expanded.get("variables") or {})
    if not minutes or price.get("minutes") is None:
        return price
    basis = OTHER_DEVICE if price["basis"] == OTHER_DEVICE else DERIVED
    scaled = price.get("scaled")
    return {
        **price,
        "minutes": price["minutes"] + minutes,
        "basis": basis,
        "scaled": f"{scaled}, {axis}"
        if scaled
        else f"from the curated {_shown(price['minutes'])} min: {axis}",
    }


def _worst_case_retries(definition, variables):
    """(factor, axes, unscaled) for the worst case of a checked chain's
    re-rolls, as `chain_check` runs them. Each checked segment may render
    1 + retries times. Segment 1 has no seam, so it is checked only for its
    generated audio's level (#1221): a chain that generates its audio costs
    up to N(1 + retries) renders, any other 1 + (N - 1)(1 + retries), where
    the curated figure, measured without re-rolls, paid N. `retries` is
    flagged unscaled when the segment count cannot be told; with no re-rolls
    nothing moves. The quote cannot tell a texture failure (warn-only, never
    re-rolled) from a jump, look, cut or audio one, so it still assumes the
    worst: every checked segment re-rolls."""
    retries = _chain_retries(definition, variables)
    segments = _chain_segments(definition, variables) if retries else None
    if not retries:
        return 1.0, [], []
    if not segments:
        return 1.0, [], ["retries"]
    checked = segments if _chain_checks_audio(definition, variables) else segments - 1
    renders = segments - checked + checked * (1 + retries)
    return (
        renders / segments,
        [
            f"worst case {retries} re-roll(s) of each of {checked} checked "
            f"segment(s): {renders} renders for {segments}"
        ],
        [],
    )


def _probe_scaling(definition, variables, stop, kept, segments):
    """(factor, axes, unscaled) for a probe that renders segments kept+1..stop:
    over the N a countable chain plans, or - a `match_audio` chain, whose N
    the track sets at run time - as that many renders of the figure, read as
    one segment's. Each checked segment may re-roll; segment 1 is checked
    only for a chain measuring its generated audio (`_worst_case_retries`),
    every resumed one is checked."""
    rendered = stop - kept
    if rendered <= 0:
        return (
            1.0,
            [],
            [
                f"resume_from keeps {kept} segment(s) and stop_after {stop} ends "
                "the take there: nothing is left to render, the run is refused"
            ],
        )
    retries = _chain_retries(definition, variables)
    checked = rendered
    if not kept and not _chain_checks_audio(definition, variables):
        checked = rendered - 1
    renders = rendered - checked + checked * (1 + retries)
    if segments:
        axis = (
            f"probe: segments {kept + 1}..{stop} of {segments}"
            if kept
            else f"probe: {stop} of {segments} segment(s)"
        )
        factor = renders / segments
    else:
        axis = (
            f"probe: segment(s) {kept + 1}..{stop}"
            if kept
            else f"probe: {stop} segment(s)"
        ) + " at the per-segment figure; the full take's length comes from the track"
        factor = float(renders)
    if retries:
        axis += (
            f", worst case {retries} re-roll(s) of each checked one: {renders} renders"
        )
    return factor, [axis], []


def _chain_render_scaling(definition, variables):
    """(factor, axes, unscaled) for the segment renders a run pays against
    the N a figure was measured over: a probe (`stop_after`) renders only
    segments up to its k (`_probe_scaling`); a resumed chain renders only
    the segments after its kept ones, every one of them after a seam and so
    checked, (N - k)(1 + retries) in the worst case; any other chain is
    `_worst_case_retries`'s."""
    kept, unscaled = _chain_kept(definition, variables)
    stop, stop_unscaled = _chain_stop_after(definition, variables)
    unscaled = unscaled + stop_unscaled
    segments = _chain_segments(definition, variables)
    if stop is not None:
        if segments and stop < segments:
            factor, axes, probe_unscaled = _probe_scaling(
                definition, variables, stop, min(kept, segments), segments
            )
            return factor, axes, probe_unscaled + unscaled
        if matched_chain(definition, variables):
            factor, axes, probe_unscaled = _probe_scaling(
                definition, variables, stop, kept, None
            )
            return factor, axes, probe_unscaled + unscaled
    if not kept:
        factor, axes, retry_unscaled = _worst_case_retries(definition, variables)
        return factor, axes, retry_unscaled + unscaled
    if not segments:
        return 1.0, [], ["resume_from", *unscaled]
    if kept >= segments:
        return (
            1.0,
            [],
            [
                f"resume_from keeps {kept} segment(s) and the chain plans "
                f"{segments}: nothing is left to render, the run is refused",
                *unscaled,
            ],
        )
    retries = _chain_retries(definition, variables)
    rendered = segments - kept
    renders = rendered * (1 + retries)
    return (
        renders / segments,
        [
            f"resumed: {kept} of {segments} segment(s) kept, {rendered} rendered"
            + (
                f", worst case {retries} re-roll(s) each: {renders} renders"
                if retries
                else ""
            )
        ],
        unscaled,
    )


# The estimate's axis for a matched take quoted at a per-segment figure
PER_SEGMENT_NOTE = "per segment; the track sets the count"
# Its note when the figure it was handed is a whole take's
WHOLE_TAKE_NOTE = (
    "the observed figure is a whole take's, not per segment, so it is not "
    "scaled by the segments rendered"
)


def observed_render_scaling(definition, variables, measured):
    """`_chain_render_scaling` for an observed or inherited estimate
    (`dw/plan_pricing.py` `_with_worst_case`). A countable chain's is unchanged. A
    matched chain's history is per segment (`observed_cost.observed_for`
    divides each take by the segments it rendered): a probe is that many
    renders of it, and a full take, whose count only the track knows, is
    quoted at the per-segment figure, said so. A matched chain handed a
    whole take's figure is not multiplied, and is flagged."""
    if not matched_chain(definition, variables):
        return _chain_render_scaling(definition, variables)
    if not measured.get("per_segment"):
        return 1.0, [], [WHOLE_TAKE_NOTE]
    factor, axes, unscaled = _chain_render_scaling(definition, variables)
    if _chain_stop_after(definition, variables)[0] is None:
        axes = [PER_SEGMENT_NOTE, *axes]
    return factor, axes, unscaled


def _declared_axis_scaling(name, default_value, value, list_entries, proportional):
    """A list driver's summed fields, or a `scales_with` scalar, as
    (factor, axes), or None when one moved in a way nothing can scale.

    A list sums its entries' `num_frames` and every `scales_with` field
    (`_list_frames_scaling`); a scalar `scales_with` driver scales by its
    own ratio to the default (#1199)."""
    if not isinstance(default_value, list):
        if _driver_comparable(value) == _driver_comparable(default_value):
            return 1.0, []
        was, now = _positive(default_value), _positive(value)
        if was is None or now is None:
            return None
        return now / was, [f"{name} {_shown(now)} vs {_shown(was)}"]
    factor = 1.0
    axes = []
    declared = [f for f in proportional if f != FRAMES_DRIVER]
    # A declared field summable on both sides (a cut's `render_frames`) is
    # what the entries cost; the `num_frames` it is later cut back to is not
    # counted a second time (#1419)
    priced = [
        f
        for f in declared
        if _entry_frames(default_value, f) is not None
        and _entry_frames(value, f) is not None
        and _entry_frames(value, f) != []
    ]
    if priced and _entry_frames(default_value, FRAMES_DRIVER) is not None:
        fields = declared
    else:
        fields = [FRAMES_DRIVER] + declared
    for field in fields:
        summed = _list_frames_scaling(name, default_value, value, list_entries, field)
        if summed is None:
            return None
        factor *= summed[0]
        if summed[1]:
            axes.append(summed[1])
    return factor, axes


def _step_list_scaling(default_value, value):
    """A `denoising_step_list` driver as (factor, axes): the ratio of the
    passes it runs, `len - 1`, to the default's, or None when either is not a
    step list (#1316)."""
    was = step_list_passes(None, {STEP_LIST_KEY: default_value})
    now = step_list_passes(None, {STEP_LIST_KEY: value})
    if was is None or now is None:
        return None
    if was == now:
        return 1.0, []
    return now / was, [f"passes {now} vs {was}"]


def chain_segment_scaling(
    was_definition, was_variables, now_definition, now_variables, drivers
):
    """The one rule for a chain's length (#1305): (ratio, reason, unscaled)
    for the run of `now_definition` at `now_variables` against the one
    measured as `was_definition` at `was_variables`. The ratio is now/was
    with the reason "segments N vs M"; when either count cannot be told and
    one of the chain-length `drivers` differs between the two, they come
    back as unscaled and the ratio stays 1.0. `_driver_scaling` (the
    catalog figure) and `dw/server/deps.py` (the inherited one) both call
    it."""
    was = _chain_segments(was_definition, was_variables)
    now = _chain_segments(now_definition, now_variables)
    if was and now:
        if was != now:
            return now / was, f"segments {now} vs {was}", []
        return 1.0, None, []
    moved = any(
        _driver_comparable(now_variables.get(name))
        != _driver_comparable(was_variables.get(name))
        for name in drivers
    )
    return 1.0, None, list(drivers) if moved else []


GUIDE_FACTOR_KEY = "guide_factor"


def declared_guide_factor(definition):
    """The `guide_factor` a workflow's `cost` entries declare (#1426): how many
    times the scaling part of the figure one pipeline step costs when it lays
    in a `guides` clip. The model's rule, declared by the workflow (a ref2va
    guide doubles the video rows every pass denoises); None when no entry
    declares a number above 1, and then a guide is not priced."""
    entries = definition.get("cost") if isinstance(definition, dict) else None
    for entry in entries if isinstance(entries, list) else ():
        value = entry.get(GUIDE_FACTOR_KEY) if isinstance(entry, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if math.isfinite(value) and value > 1:
            return float(value)
    return None


def _has_guide(step):
    """Whether one pipeline step lays in a guide, asked of the owner
    (`guides.guide_lengths`, the rule the VRAM projection counts by): its own
    non-null `guides`, or the guide a `continuity: "guide"` chain appends to
    every segment after the first. No probe is passed, so no clip is opened -
    only whether a guide is there matters to the price. A guide chain is priced
    as guided on every segment, segment 1 included: an over-quote by one
    segment's guide rows, never an under-quote."""
    from .guides import guide_lengths

    return bool(guide_lengths(step["pipeline"]))


def _guided_steps(definition, arguments):
    """(guided, total) pipeline steps of `definition` at `arguments`, `variable:`
    references resolved and `for_each` expanded, as an inherited price counts
    its steps (`vram_inheritance.pipeline_steps`)."""
    from .vram_inheritance import pipeline_steps

    steps = pipeline_steps(definition, arguments)
    return sum(1 for step in steps if _has_guide(step)), len(steps)


def guide_scaling(
    was_definition, was_arguments, now_definition, now_arguments, factor_from
):
    """The one rule for a guide's price (#1426): (ratio, reason) for the run of
    `now_definition` at `now_arguments` against the one measured as
    `was_definition` at `was_arguments`, at the `guide_factor` `factor_from`
    declares. A step with a guide costs `guide_factor` times one without, so a
    run is 1 + (factor - 1) x its guided share of pipeline steps, and the ratio
    is now's over was's. (1.0, None) when nothing declares a factor or the
    guided share did not move. `_driver_scaling` (the catalog figure and this
    box's own history) and `dw/server/deps.py` (the inherited one) both call
    it."""
    factor = declared_guide_factor(factor_from)
    if factor is None:
        return 1.0, None
    was_guided, was_total = _guided_steps(was_definition, was_arguments)
    now_guided, now_total = _guided_steps(now_definition, now_arguments)
    was_share = was_guided / was_total if was_total else 0.0
    now_share = now_guided / now_total if now_total else 0.0
    if now_share == was_share:
        return 1.0, None
    ratio = (1 + (factor - 1) * now_share) / (1 + (factor - 1) * was_share)
    return ratio, (
        f"guides on {now_guided} of {now_total} pipeline steps vs "
        f"{was_guided} of {was_total} (x{_shown(factor)} a guided step)"
    )


REFERENCE_EXPONENT_KEY = "video_reference_exponent"


def declared_reference_exponent(definition):
    """The `video_reference_exponent` a workflow's `cost` entries declare
    (#1429): the power a step's cost grows by as a video reference's frames
    grow against the step's own, `(1 + reference frames / num_frames) ** exponent`
    times the same step without one. The model's rule, declared by the
    workflow (the shape and number are its measurements); None when no entry
    declares a number above 0, and then a video reference is not priced."""
    entries = definition.get("cost") if isinstance(definition, dict) else None
    for entry in entries if isinstance(entries, list) else ():
        value = entry.get(REFERENCE_EXPONENT_KEY) if isinstance(entry, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if math.isfinite(value) and value > 0:
            return float(value)
    return None


def _authored_steps(definition, pipelines):
    """The authored steps, task steps included: a `from_previous_result` names
    a `trim_video` task step, which `pipeline_steps` leaves out."""
    return [
        step for step in (definition.get("steps") or []) if isinstance(step, dict)
    ] or pipelines


def _reference_multipliers(definition, arguments, exponent, base_dir=None):
    """(mean cost multiplier over the pipeline steps, [(reference frames,
    num_frames)] of the steps that carry a video reference of known length).
    A step's multiplier is `(1 + reference frames / its num_frames) ** exponent`,
    its frames read from the same reader the 13-frame minimum and the VRAM
    charge use (`reference_limits.video_reference_frames`); a clip whose length
    is not known before the run, or a step with no readable `num_frames`, is
    1.0 - priced as the template, never over-quoted on a guess."""
    from .media import probe_metadata
    from .reference_limits import video_reference_frames
    from .vram_inheritance import pipeline_steps, pipeline_values

    pipelines = pipeline_steps(definition, arguments)
    all_steps = _authored_steps(definition, pipelines)
    if not pipelines:
        return 1.0, []
    frames = pipeline_values(definition, "num_frames", arguments)
    total, found = 0.0, []
    for index, step in enumerate(pipelines):
        multiplier = 1.0
        own = frames[index] if index < len(frames) else None
        clips = [
            count
            for count in video_reference_frames(
                step["pipeline"], all_steps, base_dir, probe_metadata
            )
            if count
        ]
        if clips and own:
            multiplier = (1 + sum(clips) / own) ** exponent
            found.append((sum(clips), own))
        total += multiplier
    return total / len(pipelines), found


def reference_scaling(
    was_definition,
    was_arguments,
    now_definition,
    now_arguments,
    exponent_from,
    base_dir=None,
):
    """The one rule for a video reference's price (#1429): (ratio, reason) for
    the run of `now_definition` at `now_arguments` against the one measured as
    `was_definition`, at the `video_reference_exponent` `exponent_from`
    declares. A reference's frames are encoded and attended beside the target's
    every pass, so a step costs `(1 + reference frames / num_frames) ** exponent`
    times one without, a run the mean of its pipeline steps', and the ratio now's
    over was's. (1.0, None) when nothing declares an exponent or the multiplier
    did not move. Called from `_driver_scaling` (the catalog figure) and
    `dw/server/deps.py` (the inherited one), as `guide_scaling` is."""
    exponent = declared_reference_exponent(exponent_from)
    if exponent is None:
        return 1.0, None
    was, _ = _reference_multipliers(was_definition, was_arguments, exponent, base_dir)
    now, found = _reference_multipliers(
        now_definition, now_arguments, exponent, base_dir
    )
    if math.isclose(now, was):
        return 1.0, None
    return now / was, _reference_label(found, now / was, exponent)


def reference_multiplier(definition, arguments, base_dir=None):
    """(multiplier, reason) for a run's video references against the same
    run without one, by the rule `reference_scaling` applies: for a price
    fitted on runs with no video reference, a declared `per_step` (#1908).
    (1.0, None) when nothing declares an exponent or no clip's length is
    known."""
    exponent = declared_reference_exponent(definition)
    if exponent is None:
        return 1.0, None
    now, found = _reference_multipliers(definition, arguments, exponent, base_dir)
    if math.isclose(now, 1.0):
        return 1.0, None
    return now, _reference_label(found, now, exponent)


def conditioning_shape(definition, arguments, probe=None):
    """What a run at `arguments` lays in beside the target that `cost` prices,
    per pipeline step: its guide count (`guide_factor`) and the frame count of
    each video reference (`video_reference_exponent`, None when it cannot be
    told). Hashable, and () when `cost` prices neither: two runs that differ
    here are not timed as one another (#2217). Read by
    `dw/server/observed_cost.py`, by the same readers the price uses."""
    from .guides import guide_lengths
    from .media import probe_metadata
    from .reference_limits import video_reference_frames
    from .vram_inheritance import pipeline_steps

    guided = declared_guide_factor(definition) is not None
    referenced = declared_reference_exponent(definition) is not None
    if not (guided or referenced):
        return ()
    pipelines = pipeline_steps(definition, arguments)
    all_steps = _authored_steps(definition, pipelines)
    return tuple(
        (
            len(guide_lengths(step["pipeline"])) if guided else 0,
            (
                tuple(
                    video_reference_frames(
                        step["pipeline"], all_steps, None, probe or probe_metadata
                    )
                )
                if referenced
                else ()
            ),
        )
        for step in pipelines
    )


def _conditioning_scaling(definition, defaults, effective, base_dir):
    """(ratio, reasons) for the rows conditioning a run beside the target's:
    a guide's (#1426) and a video reference's frames (#1429)."""
    moved = (
        guide_scaling(definition, defaults, definition, effective, definition),
        reference_scaling(
            definition, defaults, definition, effective, definition, base_dir
        ),
    )
    reasons = [reason for _, reason in moved if reason]
    return math.prod(ratio for ratio, _ in moved), reasons


def driver_distance(declared, kept, ran, target):
    """How far apart two runs' drivers are, as the summed log ratio of the
    numeric ones, to pick the nearest run to borrow (#2207). None when they
    differ in a driver `kept`, or a list driver's length: never borrowed."""
    distance = 0.0
    for name in declared:
        was, now = ran.get(name), target.get(name)
        if name in kept or isinstance(now, list):
            shape = [len(v) if isinstance(v, list) else v for v in (was, now)]
            if _driver_comparable(shape[0]) != _driver_comparable(shape[1]):
                return None
        if all(is_number(v) and v > 0 for v in (was, now)):
            distance += abs(math.log(now / was))
    return distance


def _driver_scaling(definition, expanded, list_entries, baseline=None, base_dir=None):
    """How far the declared `cost_drivers` moved the run away from the
    defaults the curated `cost` was measured at, as (factor, axes, unscaled),
    or None when a scalable one moved to a value that is not a number, or a
    list's frames moved in a way nothing can scale (#267, #866).

    A list driver's length is `_repriced`'s to price; here only its entries'
    `num_frames` are. A scalar one in `SCALABLE_DRIVERS` scales in
    proportion. Any other scalar driver that moved has no rule to scale by,
    for every template: its name goes in `unscaled`, and the figure is kept
    but flagged (#866, Q4).

    `baseline` replaces the curated defaults as the point the movement is
    measured from (an observed run's own variables, #1236). In that mode
    `_chain_render_scaling` is skipped: the re-rolls are in both runs.
    """
    # the defaults the curated cost was measured at, the default preset
    # bundle among them
    defaults = baseline if baseline is not None else effective_variables(definition)
    effective = expanded.get("variables") or {}
    factor = 1.0
    axes = []
    at_default = {}
    running = {}
    unscaled = []
    chain_drivers = []
    proportional = _declared_proportional(definition)
    for name in _declared_drivers(definition):
        default_value = defaults.get(name)
        if name in CHAIN_LENGTH_DRIVERS:
            chain_drivers.append(name)
            continue
        if name == STEP_LIST_KEY:
            # A fixed sampler schedule: its passes, not a list's entries
            moved = _step_list_scaling(default_value, effective.get(name))
            if moved is None:
                return None
            factor *= moved[0]
            axes.extend(moved[1])
            continue
        if isinstance(default_value, list) or name in proportional:
            moved = _declared_axis_scaling(
                name, default_value, effective.get(name), list_entries, proportional
            )
            if moved is None:
                return None
            factor *= moved[0]
            axes.extend(moved[1])
            continue
        if name in list_entries:
            continue
        if name in SCALABLE_DRIVERS:
            at_default[name] = default_value
            running[name] = effective.get(name)
        elif _driver_comparable(effective.get(name)) != _driver_comparable(
            default_value
        ):
            unscaled.append(name)
    scaled = scale_curated(factor, at_default, running)
    if scaled is None:
        return None
    factor, scaled_axes = scaled
    scaled_axes = scaled_axes + axes
    if chain_drivers:
        ratio, reason, chain_unscaled = chain_segment_scaling(
            definition, defaults, definition, effective, chain_drivers
        )
        factor *= ratio
        if reason:
            scaled_axes.append(reason)
        unscaled.extend(chain_unscaled)
    # Not declared drivers: a guide is usually an argument, not a variable
    ratio, reasons = _conditioning_scaling(definition, defaults, effective, base_dir)
    factor *= ratio
    scaled_axes.extend(reasons)
    if baseline is not None:
        # A ratio between two runs: the re-rolls are in both
        return factor, scaled_axes, unscaled
    worst, worst_axes, worst_unscaled = _chain_render_scaling(definition, effective)
    return factor * worst, scaled_axes + worst_axes, unscaled + worst_unscaled


FIXED_MINUTES_KEY = "fixed_minutes"


def fixed_minutes(entry):
    """The part of one `cost` entry that does not scale (`fixed_minutes`: model
    load, encode, decode - #1224), 0.0 when it declares none. `entry` is the one
    `_choose_entry` chose to quote from; this only reads it."""
    if not isinstance(entry, dict):
        return 0.0
    value = entry.get(FIXED_MINUTES_KEY)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value) if math.isfinite(value) and value > 0 else 0.0


def _choose_entry(cost, device):
    """The `cost` entry a run on `device` is quoted from, as (entry, basis):
    this device's own (CATALOG), else the first (OTHER_DEVICE); (None, UNKNOWN)
    for no entry. The one place this choice is made - `_price` and the entry's
    `fixed_minutes` (#1224) both read it."""
    entries = [entry for entry in (cost or []) if isinstance(entry, dict)]
    if not entries:
        return None, UNKNOWN
    own = next((entry for entry in entries if entry.get("device") == device), None)
    if own is None:
        return entries[0], OTHER_DEVICE
    return own, CATALOG


def has_own_cost(definition, device):
    """Whether `definition` declares a `cost` entry measured on `device`'s
    backend - a figure of its own, which every run of it with no history is
    priced from rather than from another template's (#2218)."""
    return _choose_entry(definition.get("cost"), device)[1] == CATALOG


def fixed_share(definition, device):
    """The share of a run that does not scale: the `fixed_minutes` of the
    cost entry a run on `device` is quoted from (`_choose_entry`) over its
    `minutes`, 0.0 when it declares none. `dw/plan.py` scales this box's
    observed history holding this share of it fixed, as `_scaled` holds the
    entry's own minutes for the curated row. A share, not the minutes: the
    history can be far faster or slower than the curated card, and 10
    curated minutes held against a 5.5 minute observed run would leave none
    of it to scale."""
    entry = _choose_entry(definition.get("cost"), device)[0]
    fixed = fixed_minutes(entry)
    total = entry.get("minutes") if fixed else None
    if isinstance(total, bool) or not isinstance(total, (int, float)) or total <= 0:
        return 0.0
    return min(1.0, fixed / total)


# A `cost` entry's declared per-step price (`per_step`, #1908): one step's
# seconds are `seconds_at + per_frame_s x frames + per_reference_s x refs`,
# times the canvas over `measured_at`, floored at MIN_STEP_S because
# `seconds_at` is a fit's intercept and may be negative. A call that counts no
# image reference whose fitted step is zero or less is outside the fit and is
# priced at one reference instead (`step_outside_fit`, #2004). `frames` is
# `frames_field`'s value, `refs` the entries in `references_field`'s list:
# nothing here knows a model. `dw/plan_pricing.py` `per_step_price` prices a
# run from it; `dw/plan.py` skips the whole-job observed paths for it.
MIN_STEP_S = 1.0
PER_STEP_COEFFICIENTS = ("setup_s", "per_frame_s", "per_reference_s")
PER_STEP_FIELDS = ("frames_field", "references_field")
# Every key a block may carry: a typo ("per_refrence_s") would otherwise be
# dropped and price the run low with no word said
PER_STEP_KEYS = (
    PER_STEP_COEFFICIENTS
    + PER_STEP_FIELDS
    + (
        "seconds_at",
        "measured_at",
        "fit",
    )
)


def per_step(entry):
    """`entry`'s `per_step` block when it is a dict, else None."""
    block = entry.get("per_step") if isinstance(entry, dict) else None
    return block if isinstance(block, dict) else None


def declares_per_step(definition, device):
    """Whether the cost entry a run on `device` is quoted from declares
    `per_step`."""
    return per_step(_choose_entry(definition.get("cost"), device)[0]) is not None


def is_number(value):
    """A finite int or float, not a bool."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def per_step_block_errors(block, path):
    """One `per_step` block's problems, as {path, message}."""
    errors = []

    def refuse(key, message):
        errors.append({"path": f"{path}.{key}", "message": f"per_step.{key} {message}"})

    for key in sorted(set(block) - set(PER_STEP_KEYS)):
        refuse(key, f"is not a per_step key (one of {', '.join(PER_STEP_KEYS)})")
    for key in PER_STEP_COEFFICIENTS:
        value = block.get(key, 0)
        if not is_number(value) or value < 0:
            refuse(key, f"must be a non-negative number of seconds, got {value!r}")
    if not is_number(block.get("seconds_at")):
        refuse(
            "seconds_at",
            f"must be a number of seconds, got {block.get('seconds_at')!r}",
        )
    measured_at = block.get("measured_at")
    if not isinstance(measured_at, dict):
        refuse(
            "measured_at",
            "must be {width, height}, the canvas the coefficients were fitted at",
        )
    else:
        for key in ("width", "height"):
            value = measured_at.get(key)
            if not is_number(value) or value <= 0:
                refuse(
                    f"measured_at.{key}", f"must be a positive number, got {value!r}"
                )
    for key in PER_STEP_FIELDS:
        value = block.get(key)
        if value is not None and (not isinstance(value, str) or not value):
            refuse(key, f"must name a variable or list-entry field, got {value!r}")
    return errors


def per_step_errors(definition):
    """Every malformed `cost[].per_step`, as {path, message}: a coefficient
    that is negative or not a number, a `measured_at` that is not a positive
    canvas, a field that is not a name. `seconds_at` may be negative (a
    fit's intercept), never non-numeric."""
    cost = definition.get("cost") if isinstance(definition, dict) else None
    errors = []
    for index, entry in enumerate(cost if isinstance(cost, list) else []):
        if not isinstance(entry, dict) or "per_step" not in entry:
            continue
        path = f"cost[{index}].per_step"
        if not isinstance(entry["per_step"], dict):
            errors.append(
                {"path": path, "message": "per_step must be an object of coefficients"}
            )
            continue
        errors.extend(per_step_block_errors(entry["per_step"], path))
    return errors


def _raw_step_seconds(block, frames, refs, canvas_ratio):
    return (
        float(block.get("seconds_at", 0))
        + float(block.get("per_frame_s", 0)) * frames
        + float(block.get("per_reference_s", 0)) * refs
    ) * canvas_ratio


def step_outside_fit(block, frames, refs, canvas_ratio):
    """True when a call with no counted reference fits a step time of zero or
    less: the fit's rows all had an image reference, so the line is
    extrapolated past what it measured (#2004)."""
    return (
        refs < 1
        and float(block.get("per_reference_s", 0)) > 0
        and _raw_step_seconds(block, frames, refs, canvas_ratio) <= 0
    )


def step_seconds(block, frames, refs, canvas_ratio):
    """One denoising step's seconds for a call rendering `frames` with
    `refs` references, at `canvas_ratio` of the fitted canvas. A call outside
    the fit (`step_outside_fit`) is priced at the one-reference step time
    rather than a floor (#2004)."""
    if step_outside_fit(block, frames, refs, canvas_ratio):
        refs = 1
    return max(MIN_STEP_S, _raw_step_seconds(block, frames, refs, canvas_ratio))


def _scaled(price, scaling, fixed=0.0, repriced=None):
    """`price` scaled by a `_driver_scaling` answer (`fixed` minutes of it,
    the entry's `fixed_minutes`, stay as they are): `derived` once any axis
    moved (another device's figure stays `other_device`, as `_price` keeps it
    for a resized list - #589), with `scaled` saying from what. A driver with
    no rule to scale by that moved leaves the basis alone, and is named in
    `differs` with `low_confidence` set: the figure was measured at another
    setting of it (#866); a resized list's is `repriced`'s (#1773)."""
    if scaling is None:
        return {"minutes": None, "basis": UNKNOWN, "measured_on": None}
    factor, axes, unscaled = scaling
    if price["minutes"] is None:
        return price
    if unscaled:
        price = {**price, "differs": list(unscaled), "low_confidence": True}
    if not axes:
        return price
    if any(CANVAS_FLOOR_NOTE in axis for axis in axes):
        price = {**price, "low_confidence": True}
    basis = OTHER_DEVICE if price["basis"] == OTHER_DEVICE else DERIVED
    # The fixed share is paid once however far the drivers moved (#1224)
    fixed = min(fixed, price["minutes"])
    note = f" ({_shown(fixed)} min of it fixed)" if fixed else ""
    base, lead_note, lead = repriced or (price["minutes"], "", [])
    return {
        **price,
        "minutes": fixed + (price["minutes"] - fixed) * factor,
        "basis": basis,
        "scaled": f"scaled from the curated {_shown(base)} min{lead_note}{note}: "
        + ", ".join(lead + list(axes)),
    }


def _entry_cost_field_shifted(definition, expanded):
    """Whether any declared list driver carries a per-entry cost field outside
    the values the default entries had."""
    # the defaults the curated cost was measured at, the default preset
    # bundle among them
    defaults = effective_variables(definition)
    effective = expanded.get("variables") or {}
    return any(
        isinstance(defaults.get(name), list)
        and _list_entry_field_shifted(defaults[name], effective.get(name))
        for name in _declared_drivers(definition)
    )
