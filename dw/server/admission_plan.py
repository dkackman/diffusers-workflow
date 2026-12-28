"""The plan a valid admission carries, built for the card the run goes to.

`validation_plan` is the plan /api/validate answers with and `admit`
attaches to an admission; `bound_plan_for` is the same plan, without the
hub size lookup, that a bound acknowledgement is checked against at submit
and rerun (`admission.check_bound_acknowledgement`). Both price, probe and
bucket for the card `JobManager.route` names - the pinned one when the
request pins it (#2062) - so `plan.estimate.priced_for`, the observed-cost
bucket and the cache probe all ask about the card the job would run on.

The history lookups the planner is handed (`observed`, `seen_shapes`,
`observed_for_child`) are built here too: a saved name's own history
first; else, when it declares no `cost` for this backend (#2218), its
pipeline step's (#2060); an inline workflow's by pipeline identity (#797).
"""

import logging
import os
from types import SimpleNamespace

from .. import get_device, get_device_type
from ..cost_scaling import has_own_cost
from ..library import SubWorkflowNotFound, resolve_sub_workflow_reference
from ..plan import build_plan
from ..security import SecurityError
from .catalog import catalog_name_from_root
from .deps import (
    inherited_observed,
    inherited_seen_shapes,
    cold_arguments_for_name,
    observed_for_name,
    seen_shapes_for_name,
)

logger = logging.getLogger("dw")


def _probe_command_for(candidate, request, workspace, workflow_dir):
    """The execute-shaped command a cache probe of this validate request
    needs - the same fields _run_job sends, built from the candidate
    admission checked, so the worker builds the workflow exactly as a
    job would. Its keys must be ProbeCache's fields (dw/worker_protocol.py):
    JobManager.probe_cache builds ProbeCache(**command), so a key that
    is not one raises TypeError there and the plan comes back null."""
    command = {
        "definition": candidate.workflow_definition,
        "file_spec": candidate.file_spec,
        "source": "path" if request.workflow_path is not None else "inline",
        "arguments": request.arguments,
        "output_dir": workspace.outputs,
        "workflow_dir": workflow_dir,
    }
    if workspace.assets:
        command["asset_dir"] = workspace.assets
    return command


def _child_observer(state, candidate, workspace, card):
    """The `observed_for_child` callback: a composed child's own observed
    figure, keyed by the catalog name it resolves to - so a parent with no
    figure of its own can quote what this box's runs of the *child* took
    rather than falling back to unknown (#268).

    `arguments` are the composing step's own overrides - the same role
    `arguments` plays for the top-level `observed` callback - so a child
    whose composing step shifted a declared scalar `cost_driver` (#341) is
    bucketed against *that* value rather than always the child's stored
    defaults, which silently answered the default bucket's history for
    every override."""

    def observed_for_child(path, child_definition, arguments=None):
        base_dir = (
            os.path.dirname(os.path.abspath(candidate.file_spec))
            if candidate.file_spec
            else "."
        )
        try:
            child_path, child_root = resolve_sub_workflow_reference(
                path, base_dir, candidate.workflow_dir
            )
        except (SecurityError, OSError, ValueError, SubWorkflowNotFound):
            return None
        child_name = catalog_name_from_root(child_path, child_root)
        if not child_name:
            return None
        # The workspace's own workflows/ is the writable one (#274). The
        # root's `writable` tag is not enough: the run's own confinement
        # is tagged writable whatever directory it is, so equality with
        # the workspace's workflows/ stays the test
        child_workspace = workspace.name if child_root == workspace.workflows else None
        return observed_for_name(
            state,
            child_name,
            child_definition,
            arguments,
            workspace=child_workspace,
            card=card,
        )

    return observed_for_child


def _observed_lookup(state, workspace, source, catalog_name, definition, card):
    """The `observed` callback: what this box's own runs of this shape took
    on `card`, which is what the estimate quotes ahead of a curated figure
    (#154) - the same aggregate the listing reports, asked with the
    caller's arguments rather than the defaults."""
    if not catalog_name:
        # An inline workflow has no name to look history up by: price it
        # by pipeline identity, the way the VRAM ceiling is inherited (#797)
        return lambda arguments: inherited_observed(
            state, workspace, definition, arguments, card=card
        )
    writable = source.writable

    def observed(arguments):
        own = observed_for_name(
            state,
            catalog_name,
            definition,
            arguments,
            workspace=workspace.name if writable else None,
            card=card,
        )
        if own:
            return own
        if not writable or has_own_cost(definition, get_device_type(get_device())):
            # Its curated `cost` prices every arm with no runs, so two arms
            # of one workflow are never quoted from two bases (#2218)
            return None
        # A saved name with no runs and no cost of its own is priced by its
        # pipeline step's history, as derived (#2060)
        return inherited_observed(
            state, workspace, definition, arguments, card=card, exclude=catalog_name
        )

    # The runs `dw.plan_estimate` may borrow from when neither this shape nor the
    # default one has a run that loaded the weights (#2207)
    observed.cold_arguments = lambda: cold_arguments_for_name(
        state,
        catalog_name,
        definition,
        workspace=workspace.name if writable else None,
        card=card,
    )

    return observed


def _seen_shapes_lookup(
    state, workspace, source, catalog_name, definition, arguments, card
):
    """The `seen_shapes` callback: the shapes `card` has run this workflow
    at, from the same rows (#1615). A first pass at any other pays an
    autotune the estimate adds when the cost row declares
    `first_at_shape`. Own history first; else the pipeline template's
    (#2060)."""
    if not catalog_name:
        return lambda keys: inherited_seen_shapes(
            state, workspace, definition, arguments, keys, card=card
        )
    writable = source.writable

    def seen_shapes(keys):
        own = seen_shapes_for_name(
            state,
            catalog_name,
            definition,
            keys,
            workspace=workspace.name if writable else None,
            card=card,
        )
        if own:
            return own
        if not writable:
            return None
        return inherited_seen_shapes(
            state,
            workspace,
            definition,
            arguments,
            keys,
            card=card,
            exclude=catalog_name,
        )

    return seen_shapes


def validation_plan(
    state,
    candidate,
    vram_need,
    request,
    workspace,
    source,
    catalog_name,
    sizes,
    device=None,
):
    """The plan a valid /api/validate answer carries: what the run will
    execute for these arguments, fingerprinted so an acknowledgement can
    be bound to it (#85). Best effort - None when it cannot be built,
    since the verdict is the schema's and the planner may not change it.
    `vram_need` is admission's (`Admission.vram_need`), the need dispatch
    routes the job by. `device` is the card the run is pinned to, already
    normalized (`Submission.pin_for`): the plan is priced, probed and
    bucketed for that card rather than the one routing would pick (#2062).
    """
    source_root = source.root if source else workspace.workflows
    definition = candidate.workflow_definition
    try:
        command = _probe_command_for(candidate, request, workspace, source_root)
        # The card this run would be dispatched to now - the pinned one when
        # `device` pins it (#2062): its step cache is the one probed, and
        # its history the one the estimate quotes (#462)
        manager = state.job_manager
        card = manager.route(
            manager.identity_of(command["source"], command["file_spec"], definition),
            vram_need,
            device=device,
        )
        ordinal = card.ordinal()
        plan = build_plan(
            candidate,
            request.arguments,
            device=get_device_type(get_device()),
            prompt_dir=workspace.prompts,
            lookup_sizes=sizes,
            cache_probe=lambda arguments: manager.probe_cache(
                {**command, "arguments": arguments}, slot=card
            ),
            observed=_observed_lookup(
                state, workspace, source, catalog_name, definition, ordinal
            ),
            observed_for_child=_child_observer(state, candidate, workspace, ordinal),
            seen_shapes=_seen_shapes_lookup(
                state,
                workspace,
                source,
                catalog_name,
                definition,
                request.arguments,
                ordinal,
            ),
        )
        # Which card the estimate is for - with several, the figure is
        # that card's, and another card's may differ
        priced_for = card.label() or ordinal
        if priced_for and isinstance(plan.get("estimate"), dict):
            plan["estimate"]["priced_for"] = priced_for
        return plan
    except Exception:
        logger.exception("Plan could not be built")
        return None


def bound_plan_for(
    state, workspace, workflow_path, arguments, source, catalog_name, device=None
):
    """The `plan_for` a bound acknowledgement is checked against: the plan
    /api/validate builds for the same run, without the hub size lookup, so
    a 409 quotes the observed estimate validate would (#1038) - for the
    card `device` pins the run to, as validate quotes it (#2062)."""
    request = SimpleNamespace(workflow_path=workflow_path, arguments=arguments)

    def plan_for(candidate, vram_need=None):
        return validation_plan(
            state,
            candidate,
            vram_need,
            request,
            workspace,
            source,
            catalog_name,
            False,
            device=device,
        )

    return plan_for
