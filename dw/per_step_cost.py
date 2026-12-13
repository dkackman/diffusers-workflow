"""A cost entry's declared per-step price (`cost[].per_step`, #1908).

A workflow whose pass time moves with what each run feeds it - frames,
references, canvas - declares the coefficients rather than one measured
total, and the plan prices a run from them:

    minutes = (setup_s + steps x step_s) / 60
    step_s  = (seconds_at + per_frame_s x frames + per_reference_s x refs)
              x (width x height) / (measured_at.width x measured_at.height)

floored at `MIN_STEP_S`, so a small run is never priced at zero or below
(`seconds_at` is a fit's intercept and may be negative). `frames` is
`frames_field`'s value and `refs` the number of entries in
`references_field`'s list; nothing here knows a model or a reference class.

A list driver (a `for_each` over a list of dicts, `shots`) is priced entry by
entry - each entry's own `frames_field` and `references_field`, else the
run's - and the entries summed. `setup_s` is charged per entry: each entry is
its own pipeline call, with its own encode and decode.

A declared `per_step` replaces the whole-job paths: `dw.plan.estimate` skips
this box's observed history for it (its buckets do not split by what a shot
renders), and `dw.plan_pricing._own_price` quotes this in place of the
curated `minutes`. `per_step_errors` is the validation check.
"""

import math

from . import references
from .cost_scaling import (
    DERIVED,
    OTHER_DEVICE,
    _choose_entry,
    _declared_drivers,
    _shown,
    reference_multiplier,
)
from .presets import effective_variables

# The floor under one step's seconds, so a fit's negative intercept never
# prices a small run at nothing
MIN_STEP_S = 1.0

COEFFICIENTS = ("setup_s", "per_frame_s", "per_reference_s")
FIELDS = ("frames_field", "references_field")


def per_step(entry):
    """`entry`'s `per_step` block when it is a dict, else None."""
    block = entry.get("per_step") if isinstance(entry, dict) else None
    return block if isinstance(block, dict) else None


def declares_per_step(definition, device):
    """Whether the cost entry a run on `device` is quoted from declares
    `per_step`."""
    return per_step(_choose_entry(definition.get("cost"), device)[0]) is not None


def _is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _block_errors(block, path):
    errors = []
    for key in COEFFICIENTS:
        value = block.get(key, 0)
        if not _is_number(value) or value < 0:
            errors.append(
                {
                    "path": f"{path}.{key}",
                    "message": f"per_step.{key} must be a non-negative number of seconds, got {value!r}",
                }
            )
    if not _is_number(block.get("seconds_at")):
        errors.append(
            {
                "path": f"{path}.seconds_at",
                "message": f"per_step.seconds_at must be a number of seconds, got {block.get('seconds_at')!r}",
            }
        )
    measured_at = block.get("measured_at")
    if not isinstance(measured_at, dict):
        errors.append(
            {
                "path": f"{path}.measured_at",
                "message": "per_step.measured_at must be {width, height}, the canvas the coefficients were fitted at",
            }
        )
    else:
        for key in ("width", "height"):
            value = measured_at.get(key)
            if not _is_number(value) or value <= 0:
                errors.append(
                    {
                        "path": f"{path}.measured_at.{key}",
                        "message": f"per_step.measured_at.{key} must be a positive number, got {value!r}",
                    }
                )
    for key in FIELDS:
        value = block.get(key)
        if value is not None and (not isinstance(value, str) or not value):
            errors.append(
                {
                    "path": f"{path}.{key}",
                    "message": f"per_step.{key} must name a variable or list-entry field, got {value!r}",
                }
            )
    return errors


def per_step_errors(definition):
    """Every malformed `cost[].per_step`, as {path, message}: a coefficient
    that is negative or not a number, a `measured_at` that is not a positive
    canvas, a field that is not a name. `seconds_at` may be negative (a
    fit's intercept), never non-numeric."""
    cost = definition.get("cost") if isinstance(definition, dict) else None
    if not isinstance(cost, list):
        return []
    errors = []
    for index, entry in enumerate(cost):
        if not isinstance(entry, dict) or "per_step" not in entry:
            continue
        path = f"cost[{index}].per_step"
        block = entry["per_step"]
        if not isinstance(block, dict):
            errors.append(
                {"path": path, "message": "per_step must be an object of coefficients"}
            )
            continue
        errors.extend(_block_errors(block, path))
    return errors


def _number(value):
    return float(value) if _is_number(value) else None


def _count(value):
    return len(value) if isinstance(value, list) else None


def _step_references(expanded, field):
    """The most entries `field` carries in any pipeline step's arguments - a
    workflow whose references are written into the step, not a variable."""
    counts = [
        len(block["arguments"][field])
        for _, _, block, _, _ in references.iter_steps(
            expanded.get("steps"), key="pipeline"
        )
        if isinstance(block.get("arguments"), dict)
        and isinstance(block["arguments"].get(field), list)
    ]
    return max(counts) if counts else 0


def _list_driver(definition, variables):
    """The declared list driver whose entries are dicts (a shot list), as its
    entries, or None."""
    for name in _declared_drivers(definition):
        value = variables.get(name)
        if (
            isinstance(value, list)
            and value
            and all(isinstance(e, dict) for e in value)
        ):
            return name, value
    return None


def _shapes(definition, expanded, block):
    """Each pipeline call's (frames, references), and the list driver's name
    when there is one."""
    variables = {**effective_variables(definition), **(expanded.get("variables") or {})}
    frames_field = block.get("frames_field") or "num_frames"
    refs_field = block.get("references_field") or "references"
    run_frames = _number(variables.get(frames_field)) or 0.0
    run_refs = _count(variables.get(refs_field))
    if run_refs is None:
        run_refs = _step_references(expanded, refs_field) or _step_references(
            definition, refs_field
        )
    driver = _list_driver(definition, variables)
    if driver is None:
        return [(run_frames, run_refs)], None, variables
    name, entries = driver
    shapes = []
    for entry in entries:
        frames = _number(entry.get(frames_field))
        refs = _count(entry.get(refs_field))
        shapes.append(
            (
                run_frames if frames is None else frames,
                run_refs if refs is None else refs,
            )
        )
    return shapes, name, variables


def _canvas_ratio(block, variables):
    measured_at = block.get("measured_at") or {}
    width = _number(variables.get("width"))
    height = _number(variables.get("height"))
    if not width or not height:
        return 1.0, None
    ratio = (width * height) / (
        float(measured_at["width"]) * float(measured_at["height"])
    )
    return (
        ratio,
        f"canvas {int(width)}x{int(height)} vs {int(measured_at['width'])}x{int(measured_at['height'])}",
    )


def step_seconds(block, frames, refs, canvas_ratio):
    """One denoising step's seconds for a call rendering `frames` with
    `refs` references, at `canvas_ratio` of the fitted canvas."""
    raw = (
        float(block.get("seconds_at", 0))
        + float(block.get("per_frame_s", 0)) * frames
        + float(block.get("per_reference_s", 0)) * refs
    ) * canvas_ratio
    return max(MIN_STEP_S, raw)


def per_step_price(definition, expanded, device, base_dir=None):
    """The run priced from its cost entry's `per_step`, as {minutes, basis,
    measured_on, scaled}, or None when the entry declares none (or one
    `per_step_errors` refuses). A video reference multiplies the passes by
    the declared `video_reference_exponent` rule, never the setup (#1429)."""
    entry, chosen = _choose_entry(definition.get("cost"), device)
    block = per_step(entry)
    if block is None or _block_errors(block, "per_step"):
        return None
    shapes, driver, variables = _shapes(definition, expanded, block)
    steps = _number(variables.get("num_inference_steps")) or 1.0
    ratio, canvas = _canvas_ratio(block, variables)
    setup = float(block.get("setup_s", 0))
    video, video_reason = reference_multiplier(definition, variables, base_dir)
    passes = sum(steps * step_seconds(block, f, r, ratio) for f, r in shapes)
    seconds = setup * len(shapes) + passes * video
    frames = "+".join(_shown(f) for f, _ in shapes)
    refs = "+".join(str(r) for _, r in shapes)
    where = f" over {len(shapes)} {driver}" if driver else ""
    parts = [
        f"{_shown(steps)} steps",
        f"frames {frames}",
        f"references {refs}",
        canvas
        or f"canvas {block['measured_at']['width']}x{block['measured_at']['height']}",
    ]
    if video_reason:
        parts.append(video_reason)
    return {
        "minutes": seconds / 60.0,
        "basis": OTHER_DEVICE if chosen == OTHER_DEVICE else DERIVED,
        "measured_on": entry.get("name"),
        "scaled": f"priced per step{where} ({_shown(setup)} s setup each): "
        + ", ".join(parts),
    }
