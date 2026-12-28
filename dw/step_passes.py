"""How many transformer passes a pipeline call runs (#1316).

Most samplers take `num_inference_steps` N. A flow-matching sampler such as
MiniMax-H3's counts N sigma grid points and so runs N - 1 passes; that is the
rule the step-count consumers have read until now. A distilled sampler can
instead fix its schedule in the pipeline's config as a `denoising_step_list`
of sigma points and take no `num_inference_steps` at all: it runs one pass
between each pair of points, `len - 1`. Read without this module, every
consumer would fall back to its own default (50 steps for TST, the
`num_inference_steps` a cache declares, a bar of unknown length) and mis-key.

The rule is generic: no model is named here. The step list is looked for in
the call's arguments first, then in the pipeline's config - a loaded
pipeline's `config` (or an attribute of that name, as a modular pipeline
exposes its config values), or, at validate time, a workflow step's
`pipeline` block: its `arguments`, its `from_pretrained_arguments`, or the
block configs a modular pipeline's `configuration.configs` sets through
`update_components` (where a template states the list its blocks run).

Consumers: TST's step ramp (`pipeline_processors/h3_tst.py`), MagCache
calibration (`pipeline_processors/mag_calibration.py`), per-step progress
(`pipeline_processors/pipeline.py`), cost scaling (`cost_scaling.py`) and the
short-schedule cache warning (`acceleration_warnings.py`). A step-list
pipeline skips MagCache calibration and TST's step-keyed schedule, with
`STEP_LIST_UNSUPPORTED` said instead.

Also the price of one such pass: a cost entry's declared `per_step` block
(#1908), its validation and the seconds it gives.
"""

import math

STEP_LIST_KEY = "denoising_step_list"
STEPS_KEY = "num_inference_steps"

# The tail of the warning a step-keyed feature gives on a step-list pipeline
STEP_LIST_UNSUPPORTED = "not supported on a fixed step-list sampler"


def _as_step_list(value):
    """`value` as a list of finite numbers of at least two points, or None."""
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    for point in value:
        if isinstance(point, bool) or not isinstance(point, (int, float)):
            return None
        if not math.isfinite(point):
            return None
    return list(value)


def _config_value(pipeline):
    """The `denoising_step_list` a pipeline's config carries, as written."""
    if pipeline is None:
        return None
    if isinstance(pipeline, dict):
        # A workflow step's `pipeline` block, at validate time
        for key in ("arguments", "from_pretrained_arguments"):
            block = pipeline.get(key)
            if isinstance(block, dict) and STEP_LIST_KEY in block:
                return block[STEP_LIST_KEY]
        configuration = pipeline.get("configuration")
        configs = (
            configuration.get("configs") if isinstance(configuration, dict) else None
        )
        if isinstance(configs, dict) and STEP_LIST_KEY in configs:
            return configs[STEP_LIST_KEY]
        return None
    config = getattr(pipeline, "config", None)
    if hasattr(config, "get"):
        try:
            value = config.get(STEP_LIST_KEY)
        except Exception:
            value = None
        if value is not None:
            return value
    try:
        return getattr(pipeline, STEP_LIST_KEY, None)
    except Exception:
        return None


def step_list(pipeline, arguments=None):
    """The fixed step list a call of `pipeline` with `arguments` runs, or None
    when it runs a `num_inference_steps` schedule.

    Args:
        pipeline: A loaded pipeline, a workflow step's `pipeline` block, or
            None (only the arguments are read).
        arguments: The call's arguments, or None.
    """
    if isinstance(arguments, dict) and STEP_LIST_KEY in arguments:
        points = _as_step_list(arguments[STEP_LIST_KEY])
        if points is not None:
            return points
    return _as_step_list(_config_value(pipeline))


def step_list_passes(pipeline, arguments=None):
    """The passes a step-list pipeline runs, `len - 1`, or None when the call
    has no step list (the caller keeps its own `num_inference_steps` count)."""
    points = step_list(pipeline, arguments)
    return None if points is None else len(points) - 1


def pipeline_step_passes(pipeline, arguments=None, default=None):
    """The transformer passes a call of `pipeline` with `arguments` runs.

    A step list's `len - 1`; otherwise `num_inference_steps` N read as N - 1
    passes (N sigma points, the flow-matching rule). An N that is missing or
    not a whole number of at least 2 falls back to `default` steps, and to
    None when there is no default.
    """
    passes = step_list_passes(pipeline, arguments)
    if passes is not None:
        return passes
    steps = arguments.get(STEPS_KEY) if isinstance(arguments, dict) else None
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 2:
        steps = default
    return None if steps is None else steps - 1


# A `cost` entry's declared per-step price (`per_step`, #1908): one step's
# seconds are `seconds_at + per_frame_s x frames + per_reference_s x refs`,
# times the canvas over `measured_at`, floored at MIN_STEP_S because
# `seconds_at` is a fit's intercept and may be negative. A call that counts no
# image reference whose fitted step is zero or less is outside the fit and is
# priced at one reference instead (`step_outside_fit`, #2004). `frames` is
# `frames_field`'s value, `refs` the entries in `references_field`'s list:
# nothing here knows a model. `dw/plan_pricing.py` `per_step_price` prices a
# run from it; `dw/plan_estimate.py` skips the whole-job observed paths
# for it.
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
