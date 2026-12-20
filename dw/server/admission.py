"""One admission service for every route that takes a job request.

`POST /api/validate`, `POST /api/jobs`, `POST /api/jobs/{id}/rerun` and
`POST /api/enhance` each admit a request through `admit()`: the workflow is
loaded once, checked once - the schema and everything validation_errors
derives from the expansion, the caller's arguments, the references they
make - and warned about once, with the workspace's asset library active for
all of it. JobManager.submit records and queues what was admitted - the
admitted Workflow's definition and file_spec travel with the job - and it
does not re-check. The worker builds that snapshot (workflow_from_snapshot)
and runs it without re-reading the file or validating it again.

The plan a valid answer carries is built here too (`validation_plan`), and
the same plan is what a bound acknowledgement is checked against
(`bound_plan_for`, `check_bound_acknowledgement`), and the record a bound
acknowledgement leaves on the job takes its unpriced reason from that plan,
never from the caller (`acknowledged_record`).
"""

import copy
import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, List, NamedTuple, Optional, Union

from fastapi import HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator

from ..assets import (
    activate_asset_dir,
    deactivate_asset_dir,
    is_asset_reference,
    resolve_asset_reference,
)
from .. import get_device_type, references, validation
from ..library import SubWorkflowNotFound, resolve_sub_workflow_reference
from ..security import InvalidInputError, SecurityError, validate_ledger_key
from ..notes import MAX_NOTE_LENGTH, NoteTooLong, clean_note
from ..plan import build_plan
from ..plan_pricing import list_entries
from ..plan_downloads import repos_named
from .. import preferences
from ..prompts import resolve_prompt_reference
from ..runs import (
    activate_output_root,
    deactivate_output_root,
    is_output_reference,
    resolve_output_reference,
)
from ..validation import WARNING, run_checks, to_warnings
from ..variable_constraints import omitted_required_errors
from ..vram_estimate import required_vram_gb
from ..workflow import Workflow, workflow_from_definition, workflow_from_file
from ..host_memory import host_memory_stats
from .host_ram_need import host_too_small, projected_peak
from .catalog import (
    catalog_name_for,
    catalog_name_from_root,
    resolve_workflow_reference,
)
from .deps import (
    ceiling_index,
    inherited_host_ram,
    inherited_observed,
    inherited_seen_shapes,
    lora_index,
    observed_for_name,
    seen_shapes_for_name,
    server_prompt_library,
    sources_for,
    workspace_for,
)
from .job_record import ACK_BOOLEAN, ACK_BOUND, ACK_NONE
from .outputs import resolution_library

logger = logging.getLogger("dw")


class ValidatorFailure(Exception):
    """The validator failing outright rather than answering: building the
    request's validation context, the gates validation_errors runs before
    its checks (schema, 'constraint:' references, the expansion) or the
    argument checks raised something they do not answer as a finding. A
    single check that raises is not this - it is an internal finding, and
    the verdict is invalid (B10). The validate route answers it as an
    invalid workflow whose detail is in the server log; a submit answers
    400 with the message, which names the failure's exception type only -
    its text can carry internals (a path, a value), so the log keeps it."""


@contextmanager
def workspace_roots(workspace):
    """Make `workspace`'s asset library and output root the active ones for
    the checks run inside. Every route that validates a definition for a
    workspace (admit, and a workflow save) does so in this scope.

    The checks resolve 'asset:' references and judge which paths may be read
    through dw.assets' default discovery, which a real deployment's
    DW_ASSET_DIR pins to the default workspace - so the request's own
    workspace is made active, the same ContextVar the worker activates before
    it runs. Its outputs are the active root for the same reason: an
    'output:' source a check probes otherwise resolves under the default
    workspace's outputs, misses, and the check stays silent (#666, #1739)."""
    token = activate_asset_dir(workspace.assets) if workspace.assets else None
    output_token = (
        activate_output_root(workspace.outputs) if workspace.outputs else None
    )
    try:
        yield
    finally:
        if output_token is not None:
            deactivate_output_root(output_token)
        if token is not None:
            deactivate_asset_dir(token)


def _validator_failure(error):
    """The ValidatorFailure for `error`, raised from inside its except
    block: logged with its traceback, answered by its type alone (as a
    check that raises is, B10)."""
    logger.exception("Validation failed outright")
    return ValidatorFailure(
        f"validation failed ({type(error).__name__}) - the server log has the detail"
    )


@dataclass
class Admission:
    workflow: Workflow  # the one instance this request builds
    arguments: dict  # as the caller sent them ({} when omitted)
    supplied: bool  # the caller sent `arguments` at all
    errors: list = field(default_factory=list)  # [{path, message}]
    warnings: list = field(default_factory=list)  # every /api/validate warning
    plan: Optional[dict] = None  # build_plan's answer, when plan_for was given
    # Whether `errors` are the definition's own (schema and expansion)
    # rather than the arguments' - validate names the checked arguments only
    # for the latter
    schema_errors: bool = False
    # What a card must hold to run it, (gb, hard) or None - the worker pool
    # dispatches on it (dw/vram_estimate.py required_vram_gb, #462)
    vram_need: Optional[tuple] = None
    # The host RAM it is projected to hold at its peak, (mb, basis, runs) -
    # plus inherited_from when basis is inherited - or None for no figure
    # (dw/server/host_ram_need.py, #869). Set by admit_for, which has the
    # server's history; a queued job carries it to the host-RAM gate
    # (pool.host_ram_wait), and validate quotes it as plan.host_memory
    host_ram_need: Optional[tuple] = None
    # The Hub repos the run names (dw.plan_downloads.repos_named) - a
    # submit hands them to the job, which stamps them in dw/model_use.py
    # when its run starts (#1445). Empty for a refused request
    repos_named: list = field(default_factory=list)
    # What each 'preference:' step resolved to, by pin key
    # (dw/preferences.py) - a submit hands the map to the job, whose worker
    # and reruns replay it rather than resolve again. Empty when none
    preferences: dict = field(default_factory=dict)

    @property
    def ok(self):
        return not self.errors

    def message(self):
        """The errors as one line, the form a 400 has always carried."""
        return "; ".join(
            problem["message"]
            if problem.get("path") is None
            else f"{problem['path']}: {problem['message']}"
            for problem in self.errors
        )


def admit(
    *,
    workflow_path,
    workflow,
    arguments,
    base_dir,
    workspace,
    ceiling_index,
    output_dir,
    workflow_dir,
    asset_library,
    prompt_library,
    supplied=True,
    plan_for=None,
    capacity_gb=None,
    capacity_label=None,
    lora_index=None,
    preferences_pinned=None,
    smallest_card_gb=None,
    default_tier=None,
):
    """Load the request's workflow once and check it once, with the
    workspace's asset library active for every check (the validate route
    used to leave it off for its warnings). `plan_for`, a callable taking
    the Workflow and the admission's `vram_need` (the need dispatch routes
    by), is called inside the same scope when the caller needs the
    plan (validate always; submit only for a bound acknowledgement) and only
    when the request is admissible.

    `asset_library` and `prompt_library` are the `LibraryPath`s the workspace's
    'asset:' and 'prompt:' references resolve over; `ceiling_index` is the
    catalog's VRAM ceilings for inherited_vram_warnings; `lora_index` the
    LoRA catalog's partitions for the adapter checks (`deps.lora_index`).

    One ValidationContext serves the whole request: the error pass and the
    warning pass (`validation.WARNING_CHECKS`) read one expansion and one
    media probe cache. A check that raises is an internal finding - an
    invalid verdict for an error check, one `internal:` warning for a
    warning source, which never refuses (B10).

    A 'preference:' step resolves inside the same scope, against this host
    (`smallest_card_gb`, the pool's smallest card, else the process's own)
    with the gated-access probe on, replaying `preferences_pinned` - a
    rerun's pinned map - where it names a path and tier
    (dw/preferences.py). `default_tier` stands in for the store's own
    default tier: a step or workflow that names its tier still wins
    (the prefetch's `tier`, #1781).

    Raises what constructing the Workflow raises (ValueError, SecurityError,
    ...) and ValidatorFailure when building the context, validation_errors'
    gates or the argument checks themselves fail.
    """
    if (workflow_path is None) == (workflow is None):
        raise ValueError("Provide exactly one of workflow_path or workflow")
    arguments = arguments if arguments is not None else {}
    if workflow_path is not None:
        candidate = workflow_from_file(workflow_path, output_dir, workflow_dir)
    else:
        candidate = workflow_from_definition(
            copy.deepcopy(workflow), output_dir, base_dir, workflow_dir
        )
    # Omitted means "check the document", explicit means "check a run with
    # these arguments" (#364) - the difference validation_errors and two of
    # the warnings draw
    checked = arguments if supplied else None
    admission = Admission(candidate, arguments, supplied)

    host = preferences.default_host()
    if smallest_card_gb:
        host.smallest_card_gb = smallest_card_gb
    host.gate_check = preferences.downloads_gate_check()
    session = preferences.Session(host=host, pinned=dict(preferences_pinned or {}))
    if default_tier is not None:
        session.store = {
            **preferences.load_preferences(),
            "default_tier": preferences.check_tier(default_tier),
        }
    with workspace_roots(workspace), preferences.activated(session):
        try:
            # Checked against the caller's arguments, not the document alone:
            # a content_type (or reference_name, ...) that only becomes
            # active once a 'variable:' resolves is caught here (#414, #415),
            # and the caller's list is the one a for_each expands over. The
            # context expands lazily, inside validation_errors' gates, so an
            # expansion failure is still answered there as a finding
            context = validation.workflow_context(
                candidate,
                checked,
                ceiling_index=ceiling_index,
                lora_index=lora_index,
                capacity_gb=capacity_gb,
                capacity_label=capacity_label,
            )
            admission.errors = candidate.validation_errors(context=context)
            # A stored workflow with `arguments` omitted is still asked about
            # as something to run, and no such run supplies a required
            # variable (#1758). An inline definition stays a document check
            if workflow_path is not None and not supplied:
                admission.errors += omitted_required_errors(
                    candidate.workflow_definition
                )
            # validation_errors reports the caller's own bad arguments (an
            # unknown name, a value that will not coerce) beside the
            # document's errors (#976), so validate and submit refuse alike;
            # these are those, the context's one memoized list
            refused = {
                (e.get("path"), e.get("message")) for e in context.argument_errors
            }
        except Exception as e:
            raise _validator_failure(e) from e
        admission.vram_need = _vram_need(candidate, context, arguments)
        # Only the document's own errors stop the warnings, which walk the
        # steps array a definition failing the schema may not have. A
        # finding at `arguments.<name>` is the caller's, wherever it was
        # found - a preset selector value no bundle names among them
        if any(
            (e.get("path"), e.get("message")) not in refused
            and not str(e.get("path") or "").startswith("arguments.")
            for e in admission.errors
        ):
            admission.schema_errors = True
            return admission

        definition = candidate.workflow_definition
        # A reference the arguments make that names nothing in this
        # workspace - the bad names and values themselves validation_errors
        # already refused. A raise here is the check failing, not the
        # Workflow failing to construct - validate answers it as a validator
        # failure, as it does one from validation_errors
        try:
            admission.errors += argument_reference_errors(
                definition,
                arguments,
                outputs=workspace.outputs,
                asset_library=asset_library,
                prompt_library=prompt_library,
            )
        except Exception as e:
            raise _validator_failure(e) from e
        # A warning never refuses: a source that fails is logged and said
        # as one internal warning, and the others still report
        admission.warnings = to_warnings(
            run_checks(context, validation.WARNING_CHECKS, WARNING, loud=admission.ok)
        )
        if admission.ok:
            admission.repos_named = _repos_named(candidate, context)
            admission.preferences = dict(session.resolved)
        if plan_for is not None and admission.ok:
            admission.plan = plan_for(candidate, admission.vram_need)
        return admission


def _repos_named(candidate, context):
    """The Hub repos the run names, read off the expansion the plan reads
    (dw.plan_downloads.repos_named) - what the job stamps in dw/model_use.py
    when its run starts (#1445). Best-effort: a walk that fails names none,
    and costs the stamp, never the request."""
    try:
        return repos_named(context.expanded, context.base_dir, candidate.workflow_dir)
    except Exception as e:
        logger.debug("repos_named failed: %s", e)
        return []


def _vram_need(candidate, context, arguments):
    """required_vram_gb over the definition the run will execute, or None
    where it cannot be read - a need that cannot be computed dispatches the
    job to any card rather than failing a request validation answered."""
    try:
        try:
            definition = context.expanded
        except Exception:
            definition = None
        if not isinstance(definition, dict):
            definition = candidate.workflow_definition
        # The context's memoized probe counts each guide clip's frames, as
        # validate just did (#694)
        return required_vram_gb(
            definition,
            arguments,
            get_device_type(),
            base_dir=context.base_dir,
            probe=context.probe,
        )
    except Exception as e:
        logger.debug(f"Could not compute the job's VRAM need: {e}")
        return None


def argument_reference_errors(
    definition, arguments, *, outputs, asset_library, prompt_library
):
    """The 'asset:', 'prompt:' and 'output:' references that name nothing
    this workspace can reach, in the values a run would actually use -
    the caller's `arguments`, every declared `variables` default the
    caller did not override, and the literals written into the steps.

    A stored default is exactly as much a promise as a caller's value:
    `validate_workflow(name="templates/ltx2/reference-sheet")` with no
    arguments at all used to answer valid because only `arguments` was
    checked, while the same call with the stored default handed back
    explicitly answered invalid - one run, two verdicts (#166). Reported
    at `variables.<name>` so the message still says whether the caller
    wrote the bad reference or merely didn't override one.

    Resolved through the engine's own resolvers over the roots this
    workspace searches (`asset_library`, `prompt_library`, and its `outputs`),
    so validation agrees with what the run would find - an asset that
    exists in another workspace is a miss here for the same reason it would
    be a miss there. Only the reference is resolved, never loaded: the point
    is to answer before any bytes move.
    """

    if arguments is not None and not isinstance(arguments, dict):
        return []
    supplied = arguments if isinstance(arguments, dict) else {}

    errors = []
    for base_path, value in _effective_values(definition, supplied):
        for path, leaf in _string_leaves(value, base_path):
            try:
                _resolve_reference(leaf, outputs, asset_library, prompt_library)
            except Exception as e:
                # Every resolver here raises with a message written for
                # the person who wrote the reference - a traversal
                # refusal from the security layer included
                errors.append({"path": path, "message": str(e)})
    return errors


def _effective_values(definition, supplied):
    """(path, value) for every value a run would use: each declared
    `variables` default the caller did not override, the caller's own
    arguments, and each step as written."""
    effective = []
    declared = definition.get("variables") if isinstance(definition, dict) else None
    if isinstance(declared, dict):
        for name, value in declared.items():
            if name not in supplied:
                effective.append((f"variables.{name}", value))
    for name, value in supplied.items():
        effective.append((f"arguments.{name}", value))
    # A reference written straight into a step is as much a promise as
    # one in a variable: `asset:cast/no-such-voice.wav` as a literal
    # attribute_voices voice validated clean and died on the step
    # (#494). Walked as written, so the path is the author's
    steps = definition.get("steps") if isinstance(definition, dict) else None
    if isinstance(steps, list):
        for index, step in enumerate(steps):
            effective.append((f"steps[{index}]", step))
    return effective


def value_paths(definition, supplied):
    """(path, string) for every string a run would use, in
    `_effective_values` order - what an error about one points at."""
    for path, value in _effective_values(definition, supplied):
        yield from _string_leaves(value, path)


def _string_leaves(value, path):
    """Every string in `value`, paired with the path it sits at.

    `value` is walked the way a for_each entry is - a list or dict
    of arbitrary nesting - so a reference inside `shots[2].
    references[1].from_file` is found the same as one at the
    argument's own top level."""
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from _string_leaves(item, f"{path}[{i}]")
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _string_leaves(item, f"{path}.{key}")


def _resolve_reference(leaf, outputs, asset_library, prompt_library):
    """Resolve `leaf` when it is an asset, prompt or output reference,
    raising the resolver's own error on a miss; any other string passes."""
    if is_asset_reference(leaf):
        if not asset_library.roots():
            # A server configured with no asset library has
            # no root to fail against: the resolver would
            # name no directory it searched
            name = references.ref_name(references.ASSET, leaf).strip()
            raise ValueError(
                f"Unknown asset {name!r}: this workspace has no asset library"
            )
        # One resolve over the whole path, the way a run does:
        # a miss names every library it looked in, the
        # workspace's own first
        resolve_asset_reference(leaf, library=asset_library)
    elif references.is_ref(references.PROMPT, leaf):
        resolve_prompt_reference(leaf, library=prompt_library)
    elif is_output_reference(leaf):
        resolve_output_reference(leaf, root=outputs)


class AcknowledgedCost(BaseModel):
    """A cost acknowledgement bound to the plan a validate call answered
    with (#85): the server refuses to queue a run whose plan no longer
    matches it. `minutes` is recorded, never compared. It declares no
    `unpriced_reason`, so one a caller sends is ignored: the stored reason
    is the server's (`acknowledged_record`, #1913)."""

    fingerprint: str = Field(description="plan.fingerprint from POST /api/validate")
    minutes: Optional[float] = Field(
        default=None, description="plan.estimate.minutes, recorded on the job"
    )
    downloads: List[Optional[str]] = Field(
        default_factory=list,
        description="The repos in plan.downloads_required that were acknowledged",
    )

    @model_validator(mode="before")
    @classmethod
    def _from_plan(cls, value):
        # The plan validate answered with, passed as-is (#975): its
        # downloads_required and estimate.minutes are what was quoted. Only
        # when `downloads` is absent - an explicit list, even an empty one,
        # is what the caller acknowledged
        if (
            not isinstance(value, dict)
            or "downloads" in value
            or not isinstance(value.get("downloads_required"), list)
        ):
            return value
        bound = {
            **value,
            "downloads": [
                entry.get("repo")
                for entry in value["downloads_required"]
                if isinstance(entry, dict)
            ],
        }
        estimate = value.get("estimate")
        if "minutes" not in value and isinstance(estimate, dict):
            bound["minutes"] = estimate.get("minutes")
        return bound

    @field_validator("downloads", mode="after")
    @classmethod
    def _drop_unnamed(cls, downloads):
        # A from_single_file URL sits in downloads_required with repo null;
        # an acknowledgement copied from the plan verbatim carries it, and
        # a URL has no repo to acknowledge
        return [repo for repo in downloads if repo]


ACKNOWLEDGED_COST_FIELD = Field(
    default=None,
    description="Cost acknowledgement: true (recorded), or an object "
    "{fingerprint, minutes, downloads} bound to the plan validate answered "
    "with - then the run is refused with 409 if its plan changed",
)


class WorkflowRequest(BaseModel):
    """The workflow a request names and the arguments it runs with: the
    fields /api/validate, a submit and the prefetch (#1781) share, and what
    `admit_request` admits."""

    workflow_path: Optional[str] = Field(
        default=None, description="Path to a workflow JSON file on the server"
    )
    workflow: Optional[Dict[str, Any]] = Field(
        default=None, description="Inline workflow definition"
    )
    arguments: Dict[str, Any] = Field(
        default_factory=dict, description="Workflow variable overrides"
    )
    base_dir: Optional[str] = Field(
        default=None,
        description="Directory relative paths in an inline workflow resolve against",
    )
    workspace: Optional[str] = Field(
        default=None,
        description="Which workspace to run or resolve in; the default when omitted",
    )


class JobRequest(WorkflowRequest):
    acknowledged_cost: Optional[Union[bool, AcknowledgedCost]] = ACKNOWLEDGED_COST_FIELD
    note: Optional[str] = Field(
        default=None,
        description=f"A note on the run, at most {MAX_NOTE_LENGTH} characters: "
        "kept with the job and written as the run note when the run opens",
    )
    request: Optional[str] = Field(
        default=None,
        description="The requests-ledger request this job serves (with `item`): "
        "an open request in the job's workspace. Refused with 422 and a "
        "`{code, message}` detail - unknown_request, request_closed, "
        "unknown_item or item_dropped - before anything queues",
    )
    item: Optional[str] = Field(
        default=None,
        description="The item key of `request` this job serves; both or neither",
    )
    device: Optional[str] = Field(
        default=None,
        description="Pin the job to one card ('cuda:0'): it waits for that card "
        "even while another is free. A card this server has no worker on is a "
        "400 naming its cards (GET /api/health lists them)",
    )

    @model_validator(mode="after")
    def _ledger_link(self):
        if (self.request is None) != (self.item is None):
            raise ValueError("request and item go together: give both or neither")
        for value, what in ((self.request, "Request"), (self.item, "Item")):
            if value is not None:
                try:
                    validate_ledger_key(value, what)
                except InvalidInputError as e:
                    raise ValueError(str(e)) from e
        return self


def admitted_note(note):
    """The job's note as it will be stored, or a 400 - checked before
    admission so an over-long note queues nothing."""
    try:
        return clean_note(note)
    except (NoteTooLong, TypeError) as e:
        raise HTTPException(status_code=400, detail=str(e))


def pool_capacity(state):
    """(GB, label) of the pool's largest card, for a declared vram_estimate's
    ceiling; the label is what a refusal calls it. (None, None) leaves
    workflow_context on the process's own device: a state without a manager
    (validate-only embeddings) or a pool where no card's size could be read
    (no torch, or the probe failed)."""
    manager = getattr(state, "job_manager", None)
    if manager is None or not hasattr(manager, "largest_ceiling"):
        return None, None
    return manager.largest_ceiling()


def admit_for(
    state, workspace, *, catalog_name=None, history_workspace=None, **request
):
    """`admit()` with this server's view of `workspace` - the asset and
    prompt search paths and the catalog's VRAM ceilings, which live on the
    app's state rather than in the request - and, for an admitted request,
    its projected host-RAM peak from this server's history.

    `catalog_name` and `history_workspace` say whose runs the fit reads, as
    `ObservedCosts.rows_for` takes them; None for an inline definition."""
    capacity_gb, capacity_label = pool_capacity(state)
    manager = getattr(state, "job_manager", None)
    smallest = getattr(manager, "smallest_card_gb", None)
    admission = admit(
        workspace=workspace,
        ceiling_index=ceiling_index(state, workspace),
        lora_index=lora_index(state),
        capacity_gb=capacity_gb,
        capacity_label=capacity_label,
        asset_library=resolution_library(state, workspace),
        prompt_library=server_prompt_library(state),
        smallest_card_gb=smallest() if callable(smallest) else None,
        **request,
    )
    if admission.ok:
        admission.host_ram_need = _host_ram_need(
            state, admission, catalog_name, history_workspace, workspace
        )
        _refuse_for_small_host(admission)
    return admission


def _refuse_for_small_host(admission):
    """A declared host-RAM need the machine's total RAM can never hold is an
    error here, at submit and validate alike (#1227). Best effort: an
    unreadable host or definition refuses nothing."""
    try:
        total = (host_memory_stats() or {}).get("total_mb")
        message = host_too_small(
            admission.workflow.workflow_definition, admission.arguments, total
        )
    except Exception:
        logger.debug("Could not check the declared host RAM", exc_info=True)
        return
    if message:
        admission.errors.append({"path": "host_ram_gb", "message": message})


def _host_ram_need(state, admission, catalog_name, history_workspace, workspace=None):
    """projected_peak for an admitted request - best effort: a projection
    that fails leaves no figure rather than refusing a request admission
    took."""
    try:
        manager = getattr(state, "job_manager", None)
        history = getattr(manager, "history", None)
        costs = getattr(state, "observed_costs", None)
        rows = (
            costs.rows_for(catalog_name, workspace=history_workspace)
            if costs is not None and catalog_name
            else []
        )
        candidate = admission.workflow
        definition = candidate.workflow_definition
        entries = list_entries(
            definition,
            {"variables": candidate.folded_variables(admission.arguments)},
        )
        need = projected_peak(
            definition,
            admission.arguments,
            history,
            rows=rows,
            list_entries=entries,
        )
        if need is None and workspace is not None:
            # No run of its own key (an inline workflow, or one whose
            # settings differ): the catalog template of the same pipeline
            # identity stands in, as for cost and VRAM (#1436)
            need = inherited_host_ram(state, workspace, definition, history)
        return need
    except Exception:
        logger.debug("Could not project the job's host-RAM peak", exc_info=True)
        return None


def acknowledgement_form(value):
    """none | boolean | bound - classified once, here, so the check and
    the record agree (#85)."""
    if isinstance(value, AcknowledgedCost):
        return ACK_BOUND
    return ACK_BOOLEAN if value is True else ACK_NONE


def check_bound_acknowledgement(current, acknowledged, workspace):
    """Refuse with 409 when `current`, the plan of the run the request
    admitted, is not the one `acknowledged` was bound to: a different
    fingerprint, or a download the caller did not acknowledge. The body
    carries the current plan so the agent re-quotes from it without a
    second validate call. A plan that could not be built (None) is a
    refusal too - never a silent pass (#85).

    The fingerprint does not cover `estimate.minutes`, so a quote can move
    between the 409 and the re-run without a second refusal: a run at a
    shape another job finishes first loses its `first_at_shape` term
    (#1615), and the minutes recorded are the quote that was acknowledged.
    """
    record = acknowledged.model_dump()

    def refuse(message, reason, plan):
        detail = {
            "message": message,
            "reason": reason,
            "acknowledged": record,
            "plan": plan,
        }
        if plan is not None:
            # What to resend, ready-made: a client re-quotes from `plan` and
            # resubmits with this rather than rebuilding it field by field
            detail["acknowledge"] = {
                "fingerprint": plan["fingerprint"],
                "minutes": (plan.get("estimate") or {}).get("minutes"),
                "downloads": [
                    entry["repo"]
                    for entry in plan.get("downloads_required") or []
                    if entry.get("repo")
                ],
            }
        raise HTTPException(status_code=409, detail=detail)

    if current is None:
        refuse(
            "The run could not be planned, so a bound acknowledgement "
            "cannot be checked; acknowledge with true or validate again",
            "unplannable",
            None,
        )
    current["workspace"] = workspace.name
    current["output_dir"] = workspace.outputs
    if current["fingerprint"] != acknowledged.fingerprint:
        refuse(
            "The run's shape changed since it was acknowledged: the "
            "workflow or its arguments differ from what was validated.",
            "fingerprint",
            current,
        )
    missing = [
        entry["repo"]
        for entry in current["downloads_required"]
        if entry.get("repo") and entry["repo"] not in acknowledged.downloads
    ]
    if missing:
        refuse(
            "The run's shape changed since it was acknowledged: it now "
            f"has to download {', '.join(missing)} first",
            "downloads",
            current,
        )


def acknowledged_record(acknowledged, plan):
    """The bound acknowledgement as the job stores it: what the caller
    acknowledged, plus - when the server's own queue-time `plan` has no
    figure and says why - that plan's `unpriced_reason` (#1913). The reason
    is never the caller's: `AcknowledgedCost` declares no such field, so
    one in the body is dropped before it gets here."""
    record = acknowledged.model_dump()
    estimate = (plan or {}).get("estimate") or {}
    reason = estimate.get("unpriced_reason")
    if estimate.get("minutes") is None and isinstance(reason, str) and reason:
        record["unpriced_reason"] = reason
    return record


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
        from .. import get_device, get_device_type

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

        def observed_for_child(path, child_definition, arguments=None):
            """A composed child's own observed figure, keyed by the
            catalog name it resolves to - so a parent with no figure of
            its own can quote what this box's runs of the *child* took
            rather than falling back to unknown (#268).

            `arguments` are the composing step's own overrides - the
            same role `arguments` plays for the top-level `observed`
            callback - so a child whose composing step shifted a
            declared scalar `cost_driver` (#341) is bucketed against
            *that* value rather than always the child's stored
            defaults, which silently answered the default bucket's
            history for every override."""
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
            child_workspace = (
                workspace.name if child_root == workspace.workflows else None
            )
            return observed_for_name(
                state,
                child_name,
                child_definition,
                arguments,
                workspace=child_workspace,
                card=card.ordinal(),
            )

        plan = build_plan(
            candidate,
            request.arguments,
            device=get_device_type(get_device()),
            prompt_dir=workspace.prompts,
            lookup_sizes=sizes,
            cache_probe=lambda arguments: manager.probe_cache(
                {**command, "arguments": arguments}, slot=card
            ),
            # What this box's own runs of this shape took, which is what
            # the estimate quotes ahead of a curated figure (#154) - the
            # same aggregate the listing reports, asked with the
            # caller's arguments rather than the defaults
            observed=(
                (
                    lambda arguments: (
                        observed_for_name(
                            state,
                            catalog_name,
                            definition,
                            arguments,
                            workspace=workspace.name if source.writable else None,
                            card=card.ordinal(),
                        )
                        # A saved name with no runs of its own is priced by its
                        # pipeline step's history, as derived (#2060)
                        or (
                            inherited_observed(
                                state,
                                workspace,
                                definition,
                                arguments,
                                card=card.ordinal(),
                                exclude=catalog_name,
                            )
                            if source.writable
                            else None
                        )
                    )
                )
                if catalog_name
                # An inline workflow has no name to look history up by:
                # price it by pipeline identity, the way the VRAM ceiling
                # is inherited (#797)
                else lambda arguments: inherited_observed(
                    state, workspace, definition, arguments, card=card.ordinal()
                )
            ),
            observed_for_child=observed_for_child,
            # The shapes this card has run this workflow at, from the same
            # rows (#1615): a first pass at any other pays an autotune the
            # estimate adds when the cost row declares `first_at_shape`
            seen_shapes=(
                (
                    lambda keys: (
                        seen_shapes_for_name(
                            state,
                            catalog_name,
                            definition,
                            keys,
                            workspace=workspace.name if source.writable else None,
                            card=card.ordinal(),
                        )
                        # own history first; else the pipeline template's (#2060)
                        or (
                            inherited_seen_shapes(
                                state,
                                workspace,
                                definition,
                                request.arguments,
                                keys,
                                card=card.ordinal(),
                                exclude=catalog_name,
                            )
                            if source.writable
                            else None
                        )
                    )
                )
                if catalog_name
                else lambda keys: inherited_seen_shapes(
                    state,
                    workspace,
                    definition,
                    request.arguments,
                    keys,
                    card=card.ordinal(),
                )
            ),
        )
        # Which card the estimate is for - with several, the figure is
        # that card's, and another card's may differ
        priced_for = card.label() or card.ordinal()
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


class AdmittedRequest(NamedTuple):
    """What `admit_request` resolved a request to: the admission, and the
    workspace, source and catalog name the plan was priced from."""

    admission: Admission
    workspace: Any
    source: Any
    catalog_name: Optional[str]


def admit_request(state, request, workspace_name, *, sizes, default_tier=None):
    """Admit a `WorkflowRequest` the way /api/validate does, plan included:
    the one request-to-admission path validate and the prefetch share
    (#1781), so the exactly-one-of rule, the workspace, the workflow's
    source and confinement, the #364 `supplied` rule and the history it is
    priced from cannot drift between them. `workspace_name` is the
    request's, else the route's selected one; `sizes` asks the hub how
    large each missing model is; `default_tier` stands in for the store's
    default tier (`admit`). Answers an `AdmittedRequest`.

    Raises HTTPException 400 for a request naming both or neither workflow,
    a SecurityError's own message, or a workflow that could not be loaded
    (its detail logged). ValidatorFailure propagates: validate answers it
    as an invalid workflow, the prefetch as a 400."""
    if (request.workflow is None) == (request.workflow_path is None):
        raise HTTPException(
            status_code=400,
            detail="Provide exactly one of workflow or workflow_path",
        )
    # The card a `device` pins the run to, priced for (#2062): a card this
    # server has no worker on is the 400 a submit answers with. The
    # prefetch's request has no `device`
    pin = None
    if getattr(request, "device", None) is not None:
        try:
            pin = state.job_manager.pin_for(request.device)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
    try:
        workspace = workspace_for(state, request.workspace or workspace_name)
        # Built from the file so relative paths inside it resolve against
        # its own directory, exactly as a run would; (None, None) for an
        # inline definition
        resolved, source = resolve_workflow_reference(
            request.workflow_path, sources_for(state, workspace)
        )
        # The listing name the job history is keyed on, so the plan can
        # quote what this box's own runs of it took (#154); an inline
        # definition has none, so no history
        catalog_name = catalog_name_for(resolved, source) if resolved else None
        admission = admit_for(
            state,
            workspace,
            workflow_path=resolved,
            workflow=request.workflow,
            arguments=request.arguments,
            base_dir=request.base_dir,
            output_dir=workspace.outputs,
            # Confined to the source it came from, not to the writable
            # root - an example is read where it lives
            workflow_dir=source.root if source else workspace.workflows,
            # `arguments` defaults to `{}` on the model, so an omitted
            # field and an explicit `{}` are otherwise indistinguishable
            # here - and the two mean different things: omitted is
            # "check the document", explicit is "check a run with these
            # arguments" (#364)
            supplied="arguments" in request.model_fields_set,
            catalog_name=catalog_name,
            history_workspace=(workspace.name if source and source.writable else None),
            default_tier=default_tier,
            plan_for=lambda candidate, vram_need: validation_plan(
                state,
                candidate,
                vram_need,
                request,
                workspace,
                source,
                catalog_name,
                sizes,
                device=pin,
            ),
        )
    except (HTTPException, ValidatorFailure):
        raise
    except SecurityError as e:
        # Messages the security layer writes itself - safe to surface
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        # Anything else could carry internals in its message; the log
        # keeps the detail, the client gets the category. What is left
        # here is resolving the request and loading the workflow (and
        # the catalog it is checked against) - a check that fails after
        # loading is a ValidatorFailure, raised above
        logger.exception("Workflow could not be loaded for validation")
        raise HTTPException(
            status_code=400,
            detail="The workflow could not be loaded - the server log has the detail",
        )
    return AdmittedRequest(admission, workspace, source, catalog_name)
