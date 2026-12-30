"""What a run is estimated to take: this box's observed history set against
what the workflow's `cost` block prices the run at (`dw/plan_pricing.py`).

`estimate` picks the figure and its basis, blending a thin history toward the
curated figure (`_tempered`) and rolling composed children in
(`_rolled_up_estimate`). `_observed_block` reads the history a run's own
arguments have, and where that is missing or thin scales the default-drivers
bucket (`_scaled_observed`) or borrows the nearest run that loaded the weights
(`_nearest_observed`). `_beside_the_price` reports a run's own history beside
a declared per-step price, which it never replaces. `_unpriced_reason` says why
a run has no figure.

`dw/plan.py` calls this module to build the plan, and this module never
imports `dw.plan` back. Nothing here knows a model.
"""

import logging

from . import references
from .cost_chain import _chain_check_variables
from .cost_scaling import (
    CATALOG,
    DERIVED,
    OBSERVED,
    OTHER_DEVICE,
    UNKNOWN,
    _chain_blocks,
    _declared_drivers,
    _driver_scaling,
    _entry_cost_field_shifted,
    declares_per_step,
    driver_distance,
    fixed_share,
)
from .plan_children import composing_steps, only_composes_children
from .plan_pricing import (
    _add_children,
    _ChildTotals,
    _frames_rescaled,
    _IncludedSteps,
    _observed,
    _own_price,
    _shown_minutes,
    _unique,
    _with_worst_case,
)
from .presets import effective_variables
from .presets import selectors as preset_selectors
from .task_rate_pricing import task_rate_price, undeclared_task_commands

logger = logging.getLogger("dw")


def _observed_block(
    observed, arguments, definition=None, expanded=None, entries=None, device=None
):
    """The `observed` block for this run, from a block or from a callable
    the caller passed - best effort, since a figure is a nicety and a plan
    that raised because history could not be read would cost the caller the
    whole pre-flight.

    A run whose drivers this box has never run (a preset tier, other steps or
    a bigger canvas) has no bucket of its own. Rather than fall to the curated
    row, which can sit far from this box's speed (#1236), the history of the
    same run at the default drivers is scaled by the ratio they moved by
    (#1795). A run whose own bucket is too thin to quote alone carries that
    scaled figure as `baseline`, the one `estimate` tempers it toward in place
    of the curated row.

    With no default-drivers history either, and no curated `cost` to scale,
    the nearest run this box did load for is borrowed (`_nearest_observed`,
    #2207), read from the callable's optional `cold_arguments()`."""
    if not callable(observed):
        return observed if isinstance(observed, dict) else None
    try:
        args = arguments or {}
        block = observed(args)
        if (
            isinstance(block, dict)
            and "warm_minutes" in block
            and not isinstance(block.get("cold_minutes"), (int, float))
        ):
            # Only warm runs (the weights were resident): nothing `_observed`
            # may quote, and not a bucket either, so the neighbouring
            # history is scaled as if it had never run (#2059)
            block = None
        if definition is not None:
            if not isinstance(block, dict):
                block = _scaled_observed(
                    observed, args, definition, expanded, entries, device
                )
                if block is None and not definition.get("cost"):
                    block = _nearest_observed(
                        observed, args, definition, expanded, entries, device
                    )
            elif _thin(block):
                baseline = _scaled_observed(
                    observed, args, definition, expanded, entries, device
                )
                if baseline is not None:
                    block = {**block, "baseline": baseline}
    except Exception:
        logger.debug("No observed history for the plan", exc_info=True)
        return None
    return block if isinstance(block, dict) else None


def _thin(block):
    """Whether an observed block's cold history is below the run count
    `_tempered` quotes at full authority."""
    runs = block.get("cold_runs")
    return isinstance(runs, int) and runs < SMALL_N_THRESHOLD


def _borrowable_drivers(definition):
    """The `cost_drivers` whose moved value a history run at the default can
    stand in for (#1795). Not a variable a chain reads its `check` or
    `retries` from, whose re-rolls are priced on top, and not a variable naming which child a composing step
    runs: that is another workflow's cost, priced by resolving it (#1722)."""
    kept = set()
    for chain, _ in _chain_blocks(definition.get("steps")):
        kept.update(_chain_check_variables(chain))
        if isinstance(chain.get("check"), dict):
            kept.update(
                references.ref_name(references.VARIABLE, value)
                for value in chain["check"].values()
            )
    for _, step, *_ in references.iter_steps(definition.get("steps") or []):
        child = step.get("workflow")
        if isinstance(child, dict):
            kept.add(references.ref_name(references.VARIABLE, child.get("path")))
    return set(_declared_drivers(definition)) - kept


def _scaled_observed(observed, arguments, definition, expanded, entries, device=None):
    """History of a run near this one, scaled to `arguments`' drivers, or None
    when there is none or nothing but a selector itself moved.

    The nearest comes first: the same arguments with the preset selectors left
    at their defaults (#1236), and only when that has no history, with the
    scalar drivers a default run can stand in for left at theirs too (#1795,
    `_borrowable_drivers`). A list argument stays, since
    `_driver_scaling` prices no list's length.

    A moved driver that no rule scales (a tier's weights dtype) keeps the
    figure, named in `differs`, as the curated path keeps it (#866): the
    observed default is still far nearer this box's speed than the curated
    row (#1236, #1795)."""
    selectors = preset_selectors(definition)
    drivers = _borrowable_drivers(definition)
    tried = len(arguments)
    for dropped in (selectors, selectors | drivers):
        base_args = {
            k: v
            for k, v in arguments.items()
            if k not in dropped or (k not in selectors and isinstance(v, list))
        }
        if len(base_args) == tried:
            continue
        tried = len(base_args)
        block = observed(base_args)
        if isinstance(block, dict) and isinstance(
            block.get("cold_minutes"), (int, float)
        ):
            break
    else:
        return None
    if block.get("inherited_from"):
        # Another template's history, an approximation of its own (#797)
        return None
    baseline = effective_variables(definition, base_args)
    scaling = _driver_scaling(definition, expanded, entries, baseline=baseline)
    if scaling is None:
        return None
    factor, axes, unscaled = scaling
    # A selector itself moved by construction; what it moved is scaled
    differs = [name for name in unscaled if name not in selectors]
    if not axes and not differs:
        return None
    return _rescaled_block(block, definition, device, factor, axes, differs)


def _rescaled_block(block, definition, device, factor, axes, differs, at=""):
    """An observed `block` re-priced by `factor`, saying so in `scaled`; `at`
    names the run it was borrowed from when that is not the default one."""
    fixed = block["cold_minutes"] * fixed_share(definition, device)
    scaled = {
        **block,  # the fixed share held, as _scaled holds it (#1224)
        "cold_minutes": fixed + (block["cold_minutes"] - fixed) * factor,
        "scaled": f"scaled from the observed {round(block['cold_minutes'], 1)} min"
        + at
        + (f" ({_shown_minutes(fixed)} min of it fixed)" if fixed else "")
        + (": " + ", ".join(axes) if axes else ""),
    }
    if differs:
        scaled["differs"] = differs
    return scaled


def _nearest_observed(observed, arguments, definition, expanded, entries, device):
    """The history of the nearest run this box loaded the weights for, scaled
    to `arguments`' drivers, or None (#2207). For a workflow whose own bucket
    and default bucket have only warm runs or none.

    Nearest is the fewest moved drivers nothing scales, then the smallest
    combined ratio of the numeric ones. A run at another list length, or
    another value of a driver `_borrowable_drivers` keeps, is never borrowed."""
    cold_arguments = getattr(observed, "cold_arguments", None)
    if cold_arguments is None:
        return None
    selectors = preset_selectors(definition)
    declared = _declared_drivers(definition)
    kept = set(declared) - _borrowable_drivers(definition)
    target = expanded.get("variables") or {}
    best = None
    for theirs in cold_arguments():
        ran = effective_variables(definition, theirs)
        distance = driver_distance(declared, kept, ran, target)
        if distance is None:
            continue
        scaling = _driver_scaling(definition, expanded, entries, baseline=ran)
        if scaling is None:
            continue
        factor, axes, unscaled = scaling
        differs = [name for name in unscaled if name not in selectors]
        key = (len(differs), distance)
        if best is None or key < best[0]:
            best = (key, theirs, ran, factor, axes, differs)
    if best is None:
        return None
    _, theirs, ran, factor, axes, differs = best
    block = observed(theirs)
    if not isinstance(block, dict) or not isinstance(
        block.get("cold_minutes"), (int, float)
    ):
        return None
    shape = ", ".join(
        f"{name} {len(value) if isinstance(value, list) else value}"
        for name in declared
        for value in [ran.get(name)]
    )
    at = f" at the nearest run this box loaded for ({shape})"
    return _rescaled_block(block, definition, device, factor, axes, differs, at)


# #301: a single run is not the same statistical basis as a dozen. Below
# this many observed runs, an "observed" figure is tempered rather than
# quoted at full authority - see `_tempered`.
SMALL_N_THRESHOLD = 3


def _tempered(block, curated_minutes):
    """An `observed` estimate below `SMALL_N_THRESHOLD` runs, corrected
    toward the curated figure it might be papering over rather than
    presented as if it carried the same authority as a dozen runs (#301).

    `curated_minutes` is the figure to blend toward: the curated row scaled
    to the run, or this box's default-tier history scaled to it when a
    preset tier's own bucket is the thin one (#1236). With one, the point
    estimate is pulled toward it in proportion to how thin the history is -
    one run
    counts for a third of the blend, two for two thirds, three or more not
    at all. The blend is marked `tempered: true` with `observed_minutes`
    (the raw point figure, the same number `list_workflows`' own
    `observed_minutes` reports) and `curated_minutes` (what it blended
    toward) alongside it, so a caller can reconcile the returned `minutes`
    against either without the two disagreeing silently under the same
    `basis: "observed"` label (#319). With none to blend toward there is
    nothing to correct with, so the number is left alone and a
    `low_confidence` flag is added instead: machine-checkable without
    requiring a caller to know to inspect `runs` itself. No new
    range/uncertainty math (rejected as more surface than the problem
    needs) - just these two, approved shapes.
    """
    runs = block.get("runs")
    if (
        not isinstance(runs, int)
        or runs >= SMALL_N_THRESHOLD
        or block["minutes"] is None
    ):
        return block
    if curated_minutes is None:
        return {**block, "low_confidence": True}
    observed_minutes = block["minutes"]
    weight = runs / SMALL_N_THRESHOLD
    blended = curated_minutes * (1 - weight) + observed_minutes * weight
    return {
        **block,
        "minutes": round(blended, 1),
        "tempered": True,
        "observed_minutes": observed_minutes,
        "curated_minutes": curated_minutes,
    }


def _cached_minutes(minutes, cached_steps, total_steps):
    """The share of `minutes` a caller would actually wait for, once the
    steps already in the step cache are subtracted (#255).

    None when there is nothing to subtract from (`minutes`), no probe
    (`cached_steps` is None) or no step count to take a share of; equal to
    `minutes` itself when the probe found nothing cached, and 0.0 when it
    found the whole run cached.
    """
    if minutes is None or cached_steps is None or not total_steps:
        return None
    remaining = max(0, total_steps - cached_steps)
    return round(minutes * remaining / total_steps, 1)


def _rolled_up_estimate(own, totals, device, cached_steps, total_steps):
    """The final estimate from the parent's own price and its children's."""
    minutes = totals.minutes
    partial = totals.partial
    unpriced = totals.unpriced
    if minutes is None:
        # No number to be partial about - but a composed child that went
        # unpriced is the reason there is none, and an empty list gave the
        # caller nothing to act on (#655). The parent's own id is dropped:
        # it is only ever a contributor to a total that exists.
        partial = False
        unpriced = list(totals.unpriced_children)
    top_basis = own["basis"]
    top_measured_on = own["measured_on"]
    top_runs = None
    if (
        own["minutes"] is None
        and totals.had_child
        and totals.all_observed
        and not partial
    ):
        # Every composing child's share of the total was this box's own
        # history rather than a static figure, and the parent contributed
        # nothing of its own to disagree with that - so the whole total is
        # as good as observed rather than "unknown" (#268), mirroring the
        # existing rule that a child's catalog cost is skipped once the
        # *parent* has an observed figure, to avoid double-counting.
        # The children's own `runs`/`measured_on` come along with the
        # inherited basis (#275) - an "observed" estimate with `runs: null`
        # says it was measured but not how many times, which is the number
        # a caller uses to decide how much to trust the figure. `runs` is
        # the weakest history across children (the min), and `measured_on`
        # is named only when every child agrees on the device.
        top_basis = OBSERVED
        top_runs = min(totals.runs) if totals.runs else None
        top_measured_on = (
            next(iter(totals.measured_on)) if len(totals.measured_on) == 1 else None
        )
    if top_basis == UNKNOWN and minutes is not None and totals.bases:
        # A number must not carry the basis a caller reads as "no number":
        # the parent has no cost of its own, but its priced children do, so
        # the sum takes their basis (#593)
        kinds = {basis for basis, _ in totals.bases}
        if OTHER_DEVICE in kinds:
            top_basis = OTHER_DEVICE
        elif kinds == {CATALOG}:
            top_basis = CATALOG
        else:
            top_basis = DERIVED
        devices = {on for _, on in totals.bases}
        if len(devices) == 1:
            top_measured_on = next(iter(devices))
    if top_basis == CATALOG and any(basis == DERIVED for basis, _ in totals.bases):
        # A child scaled for the arguments its step passes is an estimate,
        # so the sum is one too (#866)
        top_basis = DERIVED
    rounded = round(minutes, 1) if minutes is not None else None
    result = {
        "minutes": rounded,
        "basis": top_basis,
        "device": device,
        "measured_on": top_measured_on,
        "partial": partial,
        "unpriced": unpriced,
        "runs": top_runs,
        "cached_minutes": _cached_minutes(rounded, cached_steps, total_steps),
    }
    scaled = ([own["scaled"]] if own.get("scaled") else []) + totals.scaled
    if scaled and minutes is not None and top_basis != OBSERVED:
        result["scaled"] = "; ".join(scaled)
    differs = _unique((own.get("differs") or []) + totals.differs)
    if differs and minutes is not None and top_basis != OBSERVED:
        # A figure, own or a child's, measured at another setting of a driver
        # nothing scales (#866)
        result["differs"] = differs
        result["low_confidence"] = True
    if top_basis == OBSERVED:
        # The rolled-up-from-children case (#268): no curated figure of the
        # parent's own exists to blend toward (that is this branch's own
        # precondition, above), so a thin roll-up gets the low_confidence
        # flag rather than a blend. Never changes `minutes`, so
        # `cached_minutes` above already reflects it.
        result = _tempered(result, None)
    return result


def estimate(
    definition,
    expanded,
    list_entries,
    device,
    base_dir,
    workflow_dir,
    measured_entries=None,
    observed=None,
    cached_steps=None,
    total_steps=None,
    observed_for_child=None,
    price_child=None,
):
    """Minutes from this box's own history when it has one, else from the
    workflow's own cost block, re-priced for the caller's list, plus each
    composed child's - except a child the row says its minutes already hold
    (`cost[].includes`, #1773).

    `basis` names where the figure came from - the honesty is in the field,
    not in a fabricated number: 'unknown' is no cost block at all (or a
    list this figure cannot honestly be re-priced for), 'other_device' a
    figure measured on a backend other than the one serving (reported so
    the agent has something to scale, flagged so it is not quoted as a
    measurement), 'catalog' the stored total for a run whose lists are the
    ones it was measured with, 'per_entry' that total re-priced from a
    measured per-entry rate, and 'derived' re-priced by extrapolating the
    stored total linearly over a list whose length the caller changed
    (#85), or scaled along the steps, canvas or frames moved off the
    defaults it was measured at (#866, `scale_curated`) - an estimate, not
    a measurement, and the only alternative to quoting a 5-shot figure for
    a 10-shot run.

    `measured_entries` is what the stored defaults carry, which is the
    list the catalog figure was measured against; without it a catalog
    figure is taken at face value.

    `observed` is this box's own history for the run being planned
    (dw/server/observed_cost.py), and it wins: `list_workflows` already
    tells a consumer to "prefer [observed] when quoting a price for this
    machine, fall back to `cost`", and `basis: "observed"` says which one
    was used, so the two claims stay distinguishable. It is quoted only
    from the *cold* median - the one figure comparable to a curated `cost`,
    wall clock including the model load - and only for the bucket the
    caller's own arguments fall in, so a resized list falls back to the
    curated figure rather than quoting the default list's minutes (#154).
    A composed child is not added to it: an observed run is the whole run,
    children included, already measured. Beside a declared `per_step` price,
    which is always the quote, it is only reported (`_beside_the_price`).
    """
    beside = {}
    if declares_per_step(definition, device):
        # A declared per-step price is the quote: this box's whole-job
        # history does not split by what each shot renders (#1908)
        beside = _beside_the_price(observed, definition, expanded, device)
        observed = None
    measured = _with_worst_case(
        _observed(observed, device), definition, expanded, device
    )
    own = _own_price(
        definition, expanded, list_entries, device, measured_entries, base_dir
    )
    if own["minutes"] is None and not definition.get("cost"):
        # A task-only workflow with no cost block of its own is priced from
        # its commands' declared rates, probed against its input media - the
        # own slot only, so this box's history above still wins (#1619)
        own = task_rate_price(expanded, base_dir) or own
    baseline = observed.get("baseline") if isinstance(observed, dict) else None
    if measured is not None and _entry_cost_field_shifted(definition, expanded):
        # The history's drivers match on the list's length, not on what each
        # entry renders, so a shot lengthened past anything it covered would
        # be quoted at the shorter run's minutes (#796): rescaled by the
        # frames its runs rendered when the bucket says, else discarded
        # (#1696)
        measured = _with_worst_case(
            _observed(_frames_rescaled(observed, definition, expanded, device), device),
            definition,
            expanded,
            device,
        )
        baseline = _frames_rescaled(baseline, definition, expanded, device)
    if measured is not None:
        # A thin bucket blends toward this box's default-drivers history
        # scaled to its own when there is one, not the curated row (#1236)
        partner = _with_worst_case(
            _observed(baseline, device),
            definition,
            expanded,
            device,
        )
        if partner is None:
            partner = own
        measured = _tempered(measured, partner["minutes"])
        if measured.get("tempered") and partner.get("scaled"):
            # What it blended toward was scaled for this run's drivers, and
            # `curated_minutes` alone does not say so (#866)
            measured["scaled"] = "; ".join(
                part for part in (measured.get("scaled"), partner["scaled"]) if part
            )
        if measured.get("tempered") and partner.get("differs"):
            # It blended toward a figure measured at another setting of a
            # driver nothing scales (#866)
            measured["differs"] = _unique(
                (measured.get("differs") or []) + partner["differs"]
            )
            measured["low_confidence"] = True
        measured["cached_minutes"] = _cached_minutes(
            measured["minutes"], cached_steps, total_steps
        )
        return measured
    # An unpriced parent (own["minutes"] is None) whose total ends up coming
    # only from a priced child is not a complete figure - the parent's own
    # steps (a for_each step with no cost block, say) contributed nothing to
    # it, so the sum understates the run rather than merely omitting a piece
    # of it (#242). `unpriced` names each contributor that landed here, so a
    # caller can tell a trivial utility step from an unpriced 12-shot loop
    # apart rather than just seeing `partial: true` (#252)
    partial = own["minutes"] is None and not only_composes_children(definition)
    unpriced = [definition.get("id", "workflow")] if partial else []
    totals = _ChildTotals(own["minutes"], partial, unpriced)
    included = _IncludedSteps(
        definition, device, own["minutes"], base_dir, workflow_dir
    )
    _add_children(
        totals,
        composing_steps(expanded),
        included,
        own["minutes"],
        device,
        base_dir,
        workflow_dir,
        observed_for_child,
        price_child,
    )
    result = _rolled_up_estimate(own, totals, device, cached_steps, total_steps)
    if own.get("task_rates") and result["minutes"] is not None:
        # A declared rate is a bound, never a measurement (#1619)
        result["low_confidence"] = True
    withheld = observed.get("withheld") if isinstance(observed, dict) else None
    if withheld and result["basis"] == UNKNOWN and result["minutes"] is None:
        # History exists but could not be re-priced for this workflow's size:
        # say which template and why, so it reads differently from no history
        result["inherited_from"] = observed.get("inherited_from")
        result["withheld"] = withheld
    elif result["basis"] == UNKNOWN and result["minutes"] is None:
        reason = _unpriced_reason(definition)
        if reason:
            result["unpriced_reason"] = reason
    return {**result, **beside}


def _beside_the_price(observed, definition, expanded, device):
    """What this box measured for this run's own cost drivers, as the fields
    reported beside a declared `per_step` price: `observed_minutes` and
    `observed_runs`, named as a workflow listing names them (#2340). The price
    was fitted at one setting of a driver it does not read (a transformer
    build, a weights dtype), so without these a run at another setting has a
    history no caller can see.

    Only the run's own bucket counts. Nothing is reported for history scaled
    from other drivers, inherited from a template, or of a shot list whose
    entries render something else than this one's (#796)."""
    if not isinstance(observed, dict):
        return {}
    if observed.get("scaled") or observed.get("inherited_from"):
        return {}
    measured = _observed(observed, device)
    if measured is None or _entry_cost_field_shifted(definition, expanded):
        return {}
    return {
        "observed_minutes": measured["minutes"],
        "observed_runs": measured["runs"],
    }


def _unpriced_reason(definition):
    """Why a workflow with no price at all has none, or None when the cause
    is not a shape this can name (#948). #797 prices an inline workflow from
    the catalog template with the same pipeline identity, so a workflow of
    task steps alone has nothing to match and its cost is simply unmeasured -
    which says nothing about whether the run is seconds or an hour. One
    whose every command declares a rate is priced from those (#1619), so
    what is left unpriced names the commands that declare none."""
    undeclared = undeclared_task_commands(definition)
    if not undeclared:
        return None
    return (
        "no declared rate: " + ", ".join(undeclared) + " - a task-only "
        "workflow with no cost block and no run history of its own, and a "
        "command with no declared task rate to price it from"
    )
