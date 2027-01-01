"""The library routes: workspaces, workflows, stored prompts and the prompt
enhancers - the three listings 3c reshapes together.

Every handler reads its state from `request.app.state`. The greedy
`{name:path}` GETs stay after their `/download` and `/variables` siblings,
since the first route that matches wins.
"""

import copy
import json
import logging
import os
import threading
from typing import Any, Dict, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from ..api_models import (
    BuiltinWorkflows,
    Deleted,
    EnhancerPresets,
    JobDetail,
    PromptList,
    PromptSaved,
    WorkflowDeleted,
    WorkflowList,
    WorkflowSaved,
    WorkspaceCopied,
    WorkspaceDeleted,
    WorkspaceFolders,
    WorkspaceInfo,
    WorkspaceList,
)

from ..api_models_requests import WorkspaceChanges
from ..jobs import SubmissionRefused
from ..changes import ASSETS, GALLERY, PROMPTS, WORKFLOWS, WORKSPACES, ChangeRoute
from ..changes import JOBS, Change, pending_change, writes
from ...argument_warnings import workflow_argument_warnings
from ...schema import format_validation_errors, load_schema, validate_data
from ... import references, validation
from ...security import (
    InvalidInputError,
    SecurityError,
    failure_reason,
    validate_prompt_reference,
)
from ...workflow import Workflow
from ...workspace_copy import CopyRefused, copy_between
from ...notes import read_workspace_note
from ...workspace_folders import forget_workspace, place_workspaces, read_placed
from ...library import (
    builtin_root,
    ReadOnlyLibraryError,
    merge_patch,
    shadowed_listing,
    workflow_names,
)
from ...workspace import (
    DEFAULT_WORKSPACE_NAME,
    NotAWorkspaceError,
    Workspace,
    create_workspace,
    delete_workspace,
    forget_workspace_usage,
    named_workspace,
    workspace_contents,
    workspace_names,
    workspace_times,
    workspace_usage,
)
from ..admission import JobRequest, admit_for, workspace_roots
from ..catalog import (
    matching_prompts,
    attach_observed,
    listed_definitions,
    prompt_details,
    resolve_prompt_name,
    resolve_readable_workflow,
    resolve_writable_workflow,
    workflow_details,
    with_times,
)
from ..catalog_shape import derive_catalog_metadata, project_listing
from ..deps import (
    internal_error,
    lora_index,
    no_such_workspace,
    workspace_for,
    observed_for_name,
    server_prompt_library,
    writable_prompt_directory,
    selected_workspace,
    sources_for,
    workspace_root,
)
from ..enhancers import build_enhance_workflow, preset_descriptions
from ..http_security import query_token_ok
from ..preconditions import (
    check_write_preconditions,
    content_etag,
    content_etag_of,
)
from ..job_record import TERMINAL_STATES

logger = logging.getLogger("dw")
router = APIRouter(route_class=ChangeRoute)


class WorkspaceRequest(BaseModel):
    name: str = Field(description="Name for the new workspace")


@router.get(
    "/api/workspaces", response_model=WorkspaceList, response_model_exclude_unset=True
)
def list_workspaces(request: Request, times: bool = False):
    """Every workspace on this server, the default first; `times` adds when
    each last changed. A namespace, not a security boundary: the API token
    is all-or-nothing, so anything that can list these can reach all of them.
    """
    state = request.app.state
    root = state.workspace_root
    # The first name is always the default (workspace_names' docstring)
    names = workspace_names(root)[1:] if root else []
    listed = [state.default_workspace]
    for name in names:
        listed.append(named_workspace(root, name, prompts_root=state.prompt_dir))
    placed = read_placed(root.root) if root else {}
    described = []
    for space in listed:
        entry = space.describe()
        # Cached for a minute: a listing is a glance, and a job moves it anyway
        entry["usage"] = workspace_usage(space)
        if times:
            entry.update(workspace_times(space))
        note = read_workspace_note(space.root) if space.root else None
        if note:
            entry["note"] = note
        if space.name in placed:
            entry["folder"] = placed[space.name]
        described.append(entry)
    return {
        "workspace_root": root.root if root else None,
        "default": DEFAULT_WORKSPACE_NAME,
        "workspaces": described,
    }


@router.get(
    "/api/workspaces/{name}/changes",
    response_model=WorkspaceChanges,
    response_model_exclude_unset=True,
)
def workspace_changes(request: Request, name: str):
    """This workspace's change counters, for a page to notice a write it
    did not make: one counter per kind of data, each only growing, and
    `epoch`, which changes when the counters start again. A page reloads
    when the counter of what it shows moves. Read-only and cheap: one
    lock, no disk. 404 for an unknown workspace."""
    state = request.app.state
    ws = workspace_for(state, name)
    return state.changes.snapshot(ws.name)


@router.post(
    "/api/workspaces",
    status_code=201,
    response_model=WorkspaceInfo,
    response_model_exclude_unset=True,
)
@writes(WORKSPACES)
def add_workspace(http_request: Request, request: WorkspaceRequest):
    """Create a workspace: its own workflows, assets and outputs, sharing
    this server's one prompt library."""
    state = http_request.app.state
    root = workspace_root(state)
    try:
        created = create_workspace(root, request.name, prompts_root=state.prompt_dir)
    except SecurityError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileExistsError as e:
        raise HTTPException(status_code=409, detail=str(e))
    forget_workspace_usage()
    state.changes.forget(created.name)
    logger.info(f"Created workspace {request.name} at {created.root}")
    return created.describe()


class WorkspaceFoldersRequest(BaseModel):
    place: Dict[str, Optional[str]] = Field(
        description="Folder by workspace name: '' takes the workspace out of "
        "its folder, null forgets it was ever placed"
    )


@router.patch(
    "/api/workspace-folders",
    response_model=WorkspaceFolders,
    response_model_exclude_unset=True,
)
@writes(WORKSPACES)
def place_in_folders(http_request: Request, request: WorkspaceFoldersRequest):
    """File workspaces in the sidebar's folders, all in one write. Display
    only: nothing on disk moves. A folder exists while a workspace is in it,
    so placing one creates it and placing its workspaces elsewhere renames
    it. The default workspace is never filed (400)."""
    root = workspace_root(http_request.app.state)
    try:
        placed = place_workspaces(root.root, request.place, workspace_names(root))
    except InvalidInputError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"placed": placed}


class WorkspaceCopyRequest(BaseModel):
    source: Optional[str] = Field(
        default=None, description="Workspace to copy from; the default when omitted"
    )
    runs: list[str] = Field(
        default_factory=list,
        description="`<workflow>/<run id>` entries, or a bare `<workflow>` for "
        "all its runs",
    )
    assets: list[str] = Field(
        default_factory=list,
        description="Asset-library files or folders, as written after `asset:` "
        "(`proj/clip.mp4`, `proj/`); each keeps its library-relative path",
    )


def _copy_side(state, root, name):
    """A workspace a copy names, by name: the default when None."""
    if name is None or name == DEFAULT_WORKSPACE_NAME:
        return named_workspace(
            root, DEFAULT_WORKSPACE_NAME, prompts_root=state.prompt_dir
        )
    try:
        known = name in workspace_names(root)
    except SecurityError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not known:
        raise no_such_workspace(name)
    try:
        return named_workspace(root, name, prompts_root=state.prompt_dir)
    except SecurityError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post(
    "/api/workspaces/{destination:path}/copy",
    response_model=WorkspaceCopied,
    response_model_exclude_unset=True,
)
@writes(GALLERY, ASSETS)
def copy_into_workspace(
    http_request: Request,
    destination: str,
    request: WorkspaceCopyRequest,
    change: Change = Depends(pending_change),
):
    """Copy runs and asset-library entries from another workspace into this one.

    Media is hard-linked where the filesystem allows, so a copy costs
    little disk; sidecars are copied, and an asset's note and kept shots are
    merged into the destination folder's. All or nothing: a run already
    here, or an asset with identical bytes, is skipped as `already_present`;
    a run whose job is still running, or a different file at an asset's
    path, refuses the whole request (409, naming each) with nothing written.
    A move is a copy, then `DELETE` of the source runs and assets.
    """
    state = http_request.app.state
    manager = state.job_manager
    root = workspace_root(state)
    if not request.runs and not request.assets:
        raise HTTPException(
            status_code=400, detail="Name at least one run or asset to copy"
        )
    source_name = request.source or DEFAULT_WORKSPACE_NAME
    if source_name == destination:
        raise HTTPException(
            status_code=400,
            detail=f"Source and destination are both '{destination}' - name "
            f"another workspace to copy into",
        )
    target = _copy_side(state, root, destination)
    source = _copy_side(state, root, source_name)
    with manager._lock:
        active = [
            job.run_dir
            for job in manager.jobs.values()
            if job.status not in TERMINAL_STATES
            and (job.spec.get("workspace") or DEFAULT_WORKSPACE_NAME) == source_name
            and getattr(job, "run_dir", None)
        ]
    try:
        copied = copy_between(
            source, target, request.runs, request.assets, active_runs=active
        )
    except CopyRefused as e:
        detail = (
            {"message": str(e), "conflicts": e.conflicts} if e.conflicts else str(e)
        )
        raise HTTPException(status_code=e.status, detail=detail)
    except (SecurityError, InvalidInputError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    done = copied["copied"]
    kinds = ((GALLERY,) if done["runs"] else ()) + ((ASSETS,) if done["assets"] else ())
    change.in_workspace(target.name).only(*kinds) if kinds else change.nothing()
    return copied


@router.delete(
    "/api/workspaces/{name}",
    response_model=WorkspaceDeleted,
    response_model_exclude_unset=True,
)
@writes(WORKSPACES)
def remove_workspace(request: Request, name: str, acknowledged: bool = False):
    """Delete a workspace and everything in it.

    Answers what it would remove and refuses until `acknowledged=true`:
    this deletes generated work, and a count is what makes it an
    informed choice rather than a surprise. The unacknowledged message
    names only what would be removed - how to proceed is left to the
    caller, since the MCP surface tells its own callers to acknowledge
    through a differently-named parameter (`acknowledged_cost`).
    """
    state = request.app.state
    manager = request.app.state.job_manager
    root = workspace_root(state)
    if name == DEFAULT_WORKSPACE_NAME:
        raise HTTPException(
            status_code=400,
            detail="The default workspace cannot be deleted - it is the "
            "workspace root itself, and holds the shared prompt library",
        )
    if name not in workspace_names(root):
        raise no_such_workspace(name)

    contents = workspace_contents(
        named_workspace(root, name, prompts_root=state.prompt_dir)
    )
    if not acknowledged:
        raise HTTPException(
            status_code=409,
            detail={
                "message": f"Deleting workspace '{name}' removes these "
                f"files permanently.",
                "contents": contents,
            },
        )
    with manager._lock:
        queued = [
            job
            for job in manager.jobs.values()
            if job.status not in TERMINAL_STATES and job.spec.get("workspace") == name
        ]
    if queued:
        raise HTTPException(
            status_code=409,
            detail=f"Workspace '{name}' has {len(queued)} job(s) queued or "
            f"running - cancel them first",
        )
    try:
        delete_workspace(root, name)
    except NotAWorkspaceError as e:
        # The directory holds more than a workspace - refused outright,
        # since what else it holds is not the caller's to acknowledge away
        raise HTTPException(
            status_code=409, detail={"message": str(e), "entries": e.entries}
        )
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    forget_workspace(root.root, name)
    forget_workspace_usage()
    manager.forget_workspace(name)
    state.changes.forget(name)
    logger.info(f"Deleted workspace {name}")
    return {"name": name, "deleted": True, "contents": contents}


# How much of a long variable default the variables route shows before
# cutting it: enough to recognize a prompt by, far short of carrying one
VARIABLE_VALUE_PREVIEW = 200


@router.get(
    "/api/workflows", response_model=WorkflowList, response_model_exclude_unset=True
)
def list_workflows(
    request: Request,
    ws: Workspace = Depends(selected_workspace),
    shape: Optional[str] = None,
    traits: Optional[str] = None,
    configures: Optional[str] = None,
    include_models: bool = False,
    view: Optional[str] = None,
    inputs: bool = False,
    times: bool = False,
):
    """Every workflow the search path offers, each detail saying which
    library it came from and whether it can be written to. 'libraries' is
    the search path in order, the writable one being what a save targets;
    'shadowed' names the later copies an earlier library hides.

    `shape`, `traits` (comma-separated, all must match) and `configures`
    narrow the listing; `view=compact` is the agent's view - summaries
    rather than descriptions, templates rather than model configs
    unless `include_models` asks for them; `inputs` adds each media
    input's kind; `times` when each file changed. `workflows` names exactly
    the entries `details` holds.
    """
    state = request.app.state
    library = sources_for(state, ws)
    found, hidden = library.entries()
    try:
        details = project_listing(
            attach_observed(
                workflow_details(found),
                getattr(state, "observed_costs", None),
                ws.name,
                definitions=listed_definitions(found),
            ),
            shape=shape,
            traits=[t.strip() for t in (traits or "").split(",") if t.strip()],
            configures=configures,
            include_models=include_models,
            view=view,
            inputs=inputs,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if times:
        details = with_times(details, found)
    answer = {
        "workspace": ws.name,
        "libraries": library.describe(),
        "workflows": sorted(details),
        "details": details,
        "shadowed": [
            entry for entry in shadowed_listing(hidden) if entry["name"] in details
        ],
        # `cost` is curated: measured once by a maintainer, never derived from
        # this box's jobs; null means nobody wrote one down (#91). `observed`
        # is the derived kind, this box's own runs (#93)
        "cost_basis": "curated",
    }
    # The agent's compact view is a different, smaller card than the one
    # WorkflowList declares; it goes out as built, outside that model
    return JSONResponse(answer) if view in ("compact", "summary") else answer


@router.get("/api/builtin-workflows", response_model=BuiltinWorkflows)
def list_builtin_workflows():
    """The packaged workflows a 'builtin:' sub-workflow step can name -
    fragments shipped inside dw/, off every workspace's search path, so the
    workflow listing never shows them. The editor offers them in a
    sub-workflow step's path field."""
    return {"workflows": [f"{name}.json" for name in workflow_names(builtin_root())]}


def _could_not_read(kind, path, error):
    """The 500 for a listed file that will not open or parse: its reason and
    the file's own name, the whole path kept for the log."""
    logger.warning("Could not read %s %s: %s", kind, path, error)
    return HTTPException(
        status_code=500, detail=f"Could not read {kind}: {failure_reason(error)}"
    )


# A save reads nothing, but a patch reads the stored version, merges and
# writes it back: one lock across both, so a save landing between a
# patch's read and its write is not silently overwritten
_WORKFLOW_WRITE_LOCK = threading.Lock()
# The same for prompts: a precondition check and the write it guards are one step
_PROMPT_WRITE_LOCK = threading.Lock()


def _write_validated(http_request, ws, name, definition):
    """Validate `definition` and write it to the writable workflow source,
    answering what a save answers. A read-only source's name gets a copy
    in the writable one, which shadows it from then on. A request's
    If-Match / If-None-Match are checked against that writable file."""
    state = http_request.app.state
    path, source = resolve_writable_workflow(sources_for(state, ws), name)
    candidate = Workflow(
        copy.deepcopy(definition),
        ws.outputs,
        path,
        ws.workflows,
    )
    # The same roots a validate or a run in this workspace reads from (#1739)
    with workspace_roots(ws):
        # A definition that fails validation is a refusal (400); validation itself
        # failing is the server's (500), its message may carry internals (log only)
        try:
            # With the LoRA catalog, as the validate route checks it - a save
            # the server would refuse to run is refused here too (#870)
            errors = candidate.validation_errors(
                context=validation.workflow_context(
                    candidate, lora_index=lora_index(state)
                )
            )
        except Exception:
            raise internal_error("Workflow validation failed outright on save")
        if errors:
            raise HTTPException(
                status_code=400, detail=format_validation_errors(errors)
            )
    check_write_preconditions(http_request, path, f"Workflow {name}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as file:
        json.dump(definition, file, indent=2)
        file.write("\n")
    logger.info(f"Saved workflow {name} to {path}")
    # What the catalog will say about it, so the author sees the match it
    # just created. An empty summary warns, never refuses: a workflow with
    # no description still runs, it is just invisible to shape-first discovery
    metadata = derive_catalog_metadata(definition)
    with workspace_roots(ws):
        warnings = list(workflow_argument_warnings(definition))
        warnings += validation.run_warning_check(
            candidate, "null_variable_argument_warnings", None
        )
        # An acceleration setting that can't pay off is said where the
        # workflow is kept, too, not only at validate and submit (#887)
        warnings += validation.run_warning_check(
            candidate, "acceleration_warnings", None
        )
    if not metadata["summary"]:
        warnings.append(
            "No summary: add a 'description' (its first sentence becomes "
            "the catalog summary) or a 'summary' so the listing can say "
            "what this workflow is for"
        )
    return path, {
        "name": name,
        "workspace": ws.name,
        "origin": source.origin,
        "warnings": warnings,
        "shape": metadata["shape"],
        "traits": metadata["traits"],
        "summary": metadata["summary"],
    }


@router.put(
    "/api/workflows/{name:path}",
    response_model=WorkflowSaved,
    response_model_exclude_unset=True,
)
@writes(WORKFLOWS)
def save_workflow(
    http_request: Request,
    response: Response,
    name: str,
    request: JobRequest,
    ws: Workspace = Depends(selected_workspace),
):
    """Write a workflow into the writable workflow directory. The
    definition must be schema-valid - the editor validates before saving,
    and a save that silently wrote a broken file would betray both.

    A name that currently resolves to a read-only source (an example, a
    builtin) is not overwritten: the copy lands in the writable source
    and shadows it from then on.
    """
    if request.workflow is None:
        raise HTTPException(
            status_code=400,
            detail='Provide the definition as {"workflow": {...}}',
        )
    with _WORKFLOW_WRITE_LOCK:
        path, saved = _write_validated(http_request, ws, name, request.workflow)
        etag = content_etag(path)
    response.headers["ETag"] = etag
    return saved


@router.patch(
    "/api/workflows/{name:path}",
    response_model=WorkflowSaved,
    response_model_exclude_unset=True,
)
@writes(WORKFLOWS)
def patch_workflow(
    http_request: Request,
    response: Response,
    name: str,
    patch: Dict[str, Any] = Body(...),
    ws: Workspace = Depends(selected_workspace),
):
    """Apply a JSON merge patch (RFC 7396) to a stored workflow: a key set
    to null is removed, an object merges, anything else replaces. The
    result is validated and saved as a save would be - a patch of an
    example writes a copy into the writable source. The read, merge and
    write happen under the lock saves take."""
    state = http_request.app.state
    with _WORKFLOW_WRITE_LOCK:
        path, _source = resolve_readable_workflow(sources_for(state, ws), name)
        try:
            with open(path, "r") as file:
                current = json.load(file)
        except (OSError, json.JSONDecodeError) as e:
            raise _could_not_read("workflow", path, e)
        path, saved = _write_validated(
            http_request, ws, name, merge_patch(current, patch)
        )
        etag = content_etag(path)
    response.headers["ETag"] = etag
    return saved


@router.delete(
    "/api/workflows/{name:path}",
    response_model=WorkflowDeleted,
    response_model_exclude_unset=True,
)
@writes(WORKFLOWS)
def delete_workflow(
    request: Request, name: str, ws: Workspace = Depends(selected_workspace)
):
    """Remove a workflow file from the writable workflow directory.

    A read-only source is refused rather than silently ignored: an
    example or a builtin is not the caller's to delete, and saying so
    is more useful than a 404 that reads like the file is missing.
    """
    state = request.app.state
    manager = request.app.state.job_manager
    library = sources_for(state, ws)
    path, source = resolve_readable_workflow(library, name)
    try:
        library.require_writable(source, name)
    except ReadOnlyLibraryError as refusal:
        raise HTTPException(status_code=403, detail=str(refusal))
    os.remove(path)
    logger.info(f"Deleted workflow {name} ({path})")
    forget_workspace_usage()
    # This identity's job history goes with it (#274), or a name reused here
    # (a regression cycle deleting and recreating a workflow) would inherit the
    # deleted copy's observed figures and host-memory history
    manager.history.orphan_workflow_history(ws.name, name)
    return {
        "name": name,
        "workspace": ws.name,
        "origin": source.origin,
        "deleted": True,
    }


@router.get("/api/workflows/{name:path}/download")
@query_token_ok
def download_workflow(
    request: Request, name: str, ws: Workspace = Depends(selected_workspace)
):
    """Serve a workflow definition as a forced download."""
    state = request.app.state
    path, _source = resolve_readable_workflow(sources_for(state, ws), name)
    return FileResponse(
        path, filename=os.path.basename(path), media_type="application/json"
    )


# Declared before the catch-all below, which would otherwise swallow
# '<name>/variables' as a workflow called that
@router.get("/api/workflows/{name:path}/variables")
def get_workflow_variables(
    request: Request,
    name: str,
    full: bool = False,
    ws: Workspace = Depends(selected_workspace),
):
    """A workflow's variables and the values they default to.

    The listing says which variables a workflow has; confirming what one
    of them defaults to meant fetching the whole definition, quantization
    blocks and all, to read a single integer. This answers that question
    by itself.

    Long strings - a shot's prompt runs to kilobytes, and a list-driven
    workflow's default list holds several - are cut to their first 200
    characters wherever they sit and named in `truncated`
    (`shots[0].prompt`), so the answer stays small for the numbers and
    names it is usually asked about; `full=true` returns them whole, and
    `GET /api/workflows/{name}` is still the definition itself.
    """
    state = request.app.state
    path, source = resolve_readable_workflow(sources_for(state, ws), name)
    try:
        # One read: the ETag is the hash of the very bytes parsed below
        with open(path, "rb") as file:
            data = file.read()
        definition = json.loads(data)
    except (OSError, ValueError) as e:
        raise _could_not_read("workflow", path, e)

    def preview(value, path):
        if isinstance(value, str) and len(value) > VARIABLE_VALUE_PREVIEW:
            truncated.append(path)
            return value[:VARIABLE_VALUE_PREVIEW]
        if isinstance(value, list):
            return [preview(item, f"{path}[{i}]") for i, item in enumerate(value)]
        if isinstance(value, dict):
            return {key: preview(item, f"{path}.{key}") for key, item in value.items()}
        return value

    variables = definition.get("variables") or {}
    values, truncated = {}, []
    for variable, value in variables.items():
        values[variable] = value if full else preview(value, variable)
    answer = {
        "name": name,
        "variables": values,
        "truncated": truncated,
        "seed": definition.get("seed"),
        "origin": source.origin,
    }
    # The rule beside the default it constrains: a consumer reading
    # `num_frames: 124` alone picked 61 and paid 138 s of loading for 17n + 5 (#96)
    constraints = definition.get("variable_constraints")
    if isinstance(constraints, dict) and constraints:
        answer["constraints"] = constraints
    # What an entry of each list-driven variable carries, with any rule
    # that reaches one of its fields stated beside it: a `shots` entry's
    # `num_frames` bound is read there, not matched to a `constraints` key
    # that names no top-level variable (#145)
    lists = derive_catalog_metadata(definition).get("lists")
    if lists:
        answer["lists"] = lists
    # What this box's own runs of it actually took, beside the defaults
    # they were run with - derived, never the curated `cost` (#93)
    observed = observed_for_name(
        state, name, definition, workspace=ws.name if source.writable else None
    )
    if observed:
        answer["observed"] = observed
    return answer


@router.get("/api/workflows/{name:path}")
def get_workflow(
    request: Request, name: str, ws: Workspace = Depends(selected_workspace)
):
    state = request.app.state
    path, source = resolve_readable_workflow(sources_for(state, ws), name)
    try:
        # One read: the ETag is the hash of the very bytes parsed below
        with open(path, "rb") as file:
            data = file.read()
        definition = json.loads(data)
    except (OSError, ValueError) as e:
        raise _could_not_read("workflow", path, e)
    # Which root it came from and whether a save would land here or
    # copy elsewhere - the editor reads these to offer save-in-place
    # only for a writable source, save-a-copy otherwise
    return JSONResponse(
        definition,
        headers={
            "X-Workflow-Origin": source.origin,
            "X-Workflow-Writable": "true" if source.writable else "false",
            "ETag": content_etag_of(data),
        },
    )


class PromptRequest(BaseModel):
    prompt: Dict[str, Any] = Field(description="The prompt definition to save")


@router.get("/api/prompt-schema")
def get_prompt_schema():
    """The JSON schema for stored prompts - the editor's diagnostics.
    Its own path, so a prompt named 'schema' cannot shadow it."""
    return JSONResponse(load_schema("prompt"))


def referenceable(name):
    try:
        validate_prompt_reference(name)
        return True
    except InvalidInputError:
        return False


def _find_prompt(state, name):
    """(path, root) for the first root on the search path that holds
    this name. 404s when no root does, the way resolve_prompt_name does
    for a name that cannot be referenced at all."""
    # a name no workflow could reference is a miss, not the 400 a save
    # would get for it
    try:
        validate_prompt_reference(name.removesuffix(".json"))
    except InvalidInputError as error:
        raise HTTPException(status_code=404, detail=str(error))
    found = server_prompt_library(state).find(name.removesuffix(".json"))
    if found is None:
        raise HTTPException(status_code=404, detail=f"Unknown prompt: {name}")
    return found


@router.get(
    "/api/prompts", response_model=PromptList, response_model_exclude_unset=True
)
def list_prompts(
    request: Request,
    tag: str | None = None,
    intended_model: str | None = None,
    include_text: bool = True,
    times: bool = False,
):
    state = request.app.state
    # A stray file too deep or oddly named can sit in the directory, but
    # no workflow could reference it - listing it would only invite that
    library = server_prompt_library(state)
    winners, hidden = library.entries(
        lambda root: [name for name in workflow_names(root) if referenceable(name)]
    )
    paths = {
        name: os.path.join(root.root, f"{name}.json") for name, root in winners.items()
    }
    details = prompt_details(paths)
    if times:
        details = with_times(details, winners)
    # Narrowing happens after the details are read (that is where a prompt
    # says what it is for) and narrows every parallel key at once: a
    # `prompts` list and `details` map that disagree is worse than no filter
    wanted = matching_prompts(details, tag, intended_model)
    if wanted is not None:
        details = {name: detail for name, detail in details.items() if name in wanted}
    # `prompts` and `details` agree: prompt_details drops a file gone since
    # the walk. Each says its library and whether a save reaches it, as a
    # workflow's does (a copy: the detail is cached)
    details = {
        name: {
            **detail,
            "origin": winners[name].origin,
            "writable": winners[name].writable,
        }
        for name, detail in details.items()
    }

    # The MCP listing cannot carry 44 prompt bodies - it exceeds a client's
    # result cap and the listing becomes uncallable - but the editors read
    # `text` as the card fallback, so the omission is opt-in and the size
    # is reported in its place
    if not include_text:
        details = {
            name: {
                **{key: value for key, value in detail.items() if key != "text"},
                "text_chars": len(detail.get("text") or ""),
            }
            for name, detail in details.items()
        }

    return {
        "libraries": library.describe(),
        "prompts": sorted(details),
        "details": details,
        "shadowed": [
            entry for entry in shadowed_listing(hidden) if entry["name"] in details
        ],
    }


@router.put(
    "/api/prompts/{name:path}",
    response_model=PromptSaved,
    response_model_exclude_unset=True,
)
@writes(PROMPTS, shared=True)
def save_prompt(
    http_request: Request, response: Response, name: str, request: PromptRequest
):
    """Write a prompt into the prompt directory. Like a workflow save,
    the definition must be schema-valid before it lands on disk."""
    state = http_request.app.state
    status, message = validate_data(request.prompt, load_schema("prompt"))
    if not status:
        raise HTTPException(status_code=400, detail=message)
    if references.is_ref(references.RESERVED_TEXT, str(request.prompt.get("text", ""))):
        raise HTTPException(
            status_code=400,
            detail="A prompt's text may not itself begin with a reference "
            f"prefix ({', '.join(references.RESERVED_TEXT)})",
        )
    path = resolve_prompt_name(
        writable_prompt_directory(state), name, allow_create=True
    )
    with _PROMPT_WRITE_LOCK:
        check_write_preconditions(http_request, path, f"Prompt {name}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as file:
            json.dump(request.prompt, file, indent=2)
            file.write("\n")
        etag = content_etag(path)
    response.headers["ETag"] = etag
    logger.info(f"Saved prompt {name} to {path}")
    return {"name": name}


@router.delete(
    "/api/prompts/{name:path}",
    response_model=Deleted,
    response_model_exclude_unset=True,
)
@writes(PROMPTS, shared=True)
def delete_prompt(request: Request, name: str):
    """Remove a prompt file from the prompt directory. A prompt that
    came from a read-only examples library is not this server's to
    delete - the same 403 a read-only workflow answers with."""
    state = request.app.state
    library = server_prompt_library(state)
    path, root = _find_prompt(state, name)
    try:
        library.require_writable(root, name)
    except ReadOnlyLibraryError as refusal:
        raise HTTPException(status_code=403, detail=str(refusal))
    os.remove(path)
    logger.info(f"Deleted prompt {name} ({path})")
    forget_workspace_usage()
    return {"name": name, "deleted": True}


@router.get("/api/prompts/{name:path}/download")
@query_token_ok
def download_prompt(request: Request, name: str):
    """Serve a stored prompt as a forced download."""
    state = request.app.state
    path, _root = _find_prompt(state, name)
    return FileResponse(
        path, filename=os.path.basename(path), media_type="application/json"
    )


@router.get("/api/prompts/{name:path}")
def get_prompt(request: Request, name: str):
    state = request.app.state
    path, root = _find_prompt(state, name)
    try:
        # One read: the ETag is the hash of the very bytes parsed here
        with open(path, "rb") as file:
            data = file.read()
        # Which library it came from, the way a workflow carries its
        # source - the editor offers delete only for a prompt this
        # server owns, and save-a-copy for a read-only one
        return JSONResponse(
            json.loads(data),
            headers={
                "X-Prompt-Origin": root.origin,
                "X-Prompt-Writable": "true" if root.writable else "false",
                "ETag": content_etag_of(data),
            },
        )
    except (OSError, ValueError) as e:
        raise _could_not_read("prompt", path, e)


class EnhanceRequest(BaseModel):
    idea: str = Field(description="The idea to expand into a full prompt")
    preset: str = Field(default="h3", description="Enhancer preset key")
    model_name: Optional[str] = Field(
        default=None, description="LLM repo id; the preset's default when omitted"
    )
    device: Optional[str] = Field(
        default=None,
        description="Device for the language model; defaults to cpu, "
        "keeping VRAM free for generation",
    )


@router.get(
    "/api/enhancers", response_model=EnhancerPresets, response_model_exclude_unset=True
)
def list_enhancers():
    return {"presets": preset_descriptions()}


@router.post(
    "/api/enhance",
    status_code=201,
    response_model=JobDetail,
    response_model_exclude_unset=True,
)
@writes(JOBS, by="the job manager")
def enhance(
    http_request: Request,
    request: EnhanceRequest,
    ws: Workspace = Depends(selected_workspace),
):
    """Queue a prompt enhancement as an ordinary job. The enhanced text
    is the job's single manifest file once it succeeds.

    Scoped like any other job: the caller reads the result back from the
    workspace it asked in, so this has to write there too."""
    state = http_request.app.state
    manager = http_request.app.state.job_manager
    try:
        definition = build_enhance_workflow(
            request.preset,
            request.idea,
            model_name=request.model_name,
            device=request.device,
        )
        # Admitted like any other job - submit records and queues what
        # was admitted, it does not check
        admission = admit_for(
            state,
            ws,
            workflow_path=None,
            workflow=definition,
            arguments={},
            base_dir=None,
            output_dir=ws.outputs,
            workflow_dir=ws.workflows,
        )
        # Refuses what admission refused, and a job too big for every card
        manager.check_fits(admission)
    except Exception as e:
        # Everything up to here is the request being refused: a preset
        # that does not exist, a definition admission will not take
        raise HTTPException(status_code=400, detail=str(e))
    # Admitted: a failure from here is the server's, and its message may
    # carry internals - the log keeps it
    try:
        job = manager.submit(
            admitted=admission.workflow,
            workflow=definition,
            arguments={},
            workflow_dir=ws.workflows,
            output_dir=ws.outputs,
            asset_dir=ws.assets,
            workspace=ws.name,
            warnings=admission.warnings,
            vram_need=admission.vram_need,
            host_ram_need=admission.host_ram_need,
            repos_named=admission.repos_named,
            preferences=admission.preferences,
        )
        return manager.describe(job)
    except SubmissionRefused as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception:
        raise internal_error("Enhance job submission failed after admission")
