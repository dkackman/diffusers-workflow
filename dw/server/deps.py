"""FastAPI dependencies and the per-request lookups the routers share.

Everything here reads `app.state` (the `state` argument, or a request's
`request.app.state`) rather than closing over an app, so two apps built in one
process each resolve their own workspaces, search paths and ceiling index.
"""

import json
import logging
import os
from typing import Optional

from fastapi import HTTPException, Request

from .. import disk_caches, references
from ..adapter_compatibility import catalog_index
from ..lora_catalog import entry_errors
from ..presets import PRESETS_KEY, effective_variables
from ..realize import strings_with_prefix
from ..security import (
    InvalidInputError,
    SecurityError,
    validate_asset_reference,
    validate_ledger_key,
)
from ..vram_inheritance import (
    build_index,
    inherited_differences,
    pipeline_frames,
    pipeline_steps,
    pipeline_values,
    sets_differently,
    template_identity,
)
from ..cost_scaling import (
    FRAMES_DRIVER,
    STEPS_DRIVER,
    CHAIN_LENGTH_DRIVERS,
    chain_segment_scaling,
    guide_scaling,
    reference_scaling,
    scale_curated,
    matched_chain,
)
from .observed_cost import declared_drivers, seen_shapes
from ..library import ASSETS_KIND, LORAS_KIND, PROMPTS_KIND, library_path
from .job_history import DELETED_SUFFIX
from ..workspace import (
    DEFAULT_WORKSPACE_NAME,
    Workspace,
    _holds_a_workspace,
    named_workspace,
)

logger = logging.getLogger("dw")


def internal_error(message):
    """Log the exception being handled with its traceback and return the
    500 that answers it: the detail is the category, never the message,
    which can carry a path or a value. Raised from inside an except block."""
    logger.exception(message)
    return HTTPException(
        status_code=500, detail="internal error - the server log has the detail"
    )


def check_ledger_filter(request_id, item):
    """Refuse a listing's requests-ledger filter: an `item` without a
    `request`, or either as a malformed ledger key, is a 422."""
    if item and not request_id:
        raise HTTPException(status_code=422, detail="item needs request")
    for value, what in ((request_id, "request"), (item, "item")):
        if value:
            try:
                validate_ledger_key(value, what)
            except InvalidInputError as e:
                raise HTTPException(status_code=422, detail=str(e))


def asset_library_missing(shared=False):
    """The 409 every asset route answers when there is no library to write
    to or read from - one wording, so upload, keep and delete cannot drift."""
    if shared:
        return HTTPException(
            status_code=409,
            detail="This server has no shared asset library - it was "
            "configured from loose directories rather than a workspace "
            "root, so there is nothing for an asset to be common to",
        )
    return HTTPException(status_code=409, detail="This workspace has no asset library")


def prompt_library_missing():
    """The 409 a prompt save answers when the server has no prompt library."""
    return HTTPException(status_code=409, detail="This server has no prompt library")


def writable_asset_directory(state, ws, shared=False):
    """The directory an asset write lands in: the writable root of the
    workspace's asset path (`LibraryPath.writable_root`), or the shared one
    when `shared`. A shared root that is not a directory yet is off the path
    but is still the workspace's to create, so it is read off the workspace.
    Raises the one 409 when there is nowhere to write."""
    root = library_path(ASSETS_KIND, ws, state.examples_dirs).writable_root(shared)
    directory = root.root if root else None
    if directory is None and shared:
        directory = getattr(ws, "common_assets", None)
    if not directory:
        raise asset_library_missing(shared=shared)
    return directory


def writable_prompt_directory(state):
    """The directory a prompt save lands in, or the one 409."""
    root = server_prompt_library(state).writable_root()
    if root is None:
        raise prompt_library_missing()
    return root.root


def workspace_root(state):
    root = state.workspace_root
    if root is None:
        raise HTTPException(
            status_code=409,
            detail="This server has no workspace root - it was started "
            "with individual directory overrides, so it has one "
            "workspace and cannot create others",
        )
    return root


def no_such_workspace(name):
    """The 404 for a workspace that does not exist, carrying the stable code
    `no_workspace` so a client can tell it from a missing file."""
    return HTTPException(
        status_code=404,
        detail={"code": "no_workspace", "message": f"No such workspace: {name}"},
    )


def workspace_for(state, name):
    """The Workspace a request names.

    No name, or the default name, is the server's own configuration -
    the directories it was started with - so every call that predates
    workspaces keeps working unchanged. A named one resolves under the
    root, and must already exist: creating a workspace by mentioning it
    would turn a typo into a directory. Checked by looking at the one
    candidate directory rather than listing the whole root - this runs
    on every gallery thumbnail request.
    """
    if not name or name == DEFAULT_WORKSPACE_NAME:
        return state.default_workspace
    root = workspace_root(state)
    try:
        # Prompts are shared by reference: a named workspace reads the one
        # library this server was started with, wherever --prompt-dir put it
        selected = named_workspace(root, name, prompts_root=state.prompt_dir)
    except SecurityError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not _holds_a_workspace(selected.root):
        raise no_such_workspace(name)
    return selected


def selected_workspace(request: Request, workspace: Optional[str] = None) -> Workspace:
    """FastAPI dependency form of workspace_for, reading the name from
    the `?workspace=` query parameter every scoped route already takes -
    used as `ws: Workspace = Depends(selected_workspace)`. Records the name
    on `request.state.dw_workspace`, the workspace a write route's declared
    change bumps (dw/server/changes.py, `ChangeRoute`)."""
    ws = workspace_for(request.app.state, workspace)
    request.state.dw_workspace = ws.name
    return ws


def job_workspace(state, job_id):
    """The workspace a job ran in, where its export belongs (#2128):
    whatever workspace the caller is scoped to, so the copy is counted in
    that workspace's usage and goes with `delete_workspace`. 404 for an
    unknown job; 409 when its workspace has since been deleted, rather
    than writing the copy somewhere nothing removes it."""
    job = state.job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown job {job_id}")
    name = job.get("workspace") if isinstance(job, dict) else job.spec.get("workspace")
    name = name or DEFAULT_WORKSPACE_NAME
    deleted = HTTPException(
        status_code=409,
        detail=f"Job {job_id} ran in a workspace that has since been deleted - "
        "there is nowhere to export it",
    )
    if name.endswith(DELETED_SUFFIX):
        raise deleted
    try:
        return workspace_for(state, name)
    except HTTPException as e:
        if e.status_code == 404:
            raise deleted
        raise


def sources_for(state, ws):
    """The workflow search path of one workspace: its own workflows
    first, then the same read-only roots every workspace shares."""
    return library_path("workflows", ws, state.examples_dirs)


def _catalog_listing(state, ws):
    """Every readable (name, definition, writable) of this workspace's
    search path, rebuilt only when a file's path or mtime changes - one
    parse of the catalog shared by the VRAM-ceiling index and the
    pipeline-identity cost lookup. A file that cannot be read contributes
    nothing."""
    paths = []
    for name, source in sources_for(state, ws).entries()[0].items():
        path = os.path.join(source.root, f"{name}.json")
        try:
            paths.append((name, path, os.path.getmtime(path), source.writable))
        except OSError:
            continue
    signature = tuple(paths)
    cached = state.catalog_listings.get(ws.name)
    if cached and cached[0] == signature:
        return cached[1]
    catalog = []
    for name, path, _, writable in paths:
        try:
            with open(path, "r") as file:
                catalog.append((name, json.load(file), writable))
        except (OSError, ValueError):
            continue
    state.catalog_listings[ws.name] = (signature, catalog)
    return catalog


def ceiling_index(state, ws):
    """The catalog's VRAM ceilings by pipeline identity, as this
    workspace's search path lists them (`dw/vram_inheritance.py`, #502).

    One index per distinct listing, kept on the app (`state.ceiling_indexes`)
    - keyed by the listing's identity, so an edited, added or removed
    template rebuilds it and nothing else does."""
    catalog = _catalog_listing(state, ws)
    cached = state.ceiling_indexes.get(ws.name)
    if cached and cached[0] is catalog:
        return cached[1]
    index = build_index([(name, definition) for name, definition, _ in catalog])
    state.ceiling_indexes[ws.name] = (catalog, index)
    return index


def catalog_entries(state):
    """(entries, roots, library): every valid entry on the search path by
    name, the root each came from, and the path. An unreadable or invalid
    file is logged and skipped - one bad file must not hide the catalog."""
    library = server_lora_library(state).existing()
    winners, _hidden = library.entries()
    entries, roots = {}, {}
    for name, root in winners.items():
        path = library.path_in(root, name)
        if path is None:
            continue
        try:
            with open(path, "r") as file:
                entry = json.load(file)
        except (OSError, ValueError) as error:
            logger.warning(f"Skipping unreadable LoRA entry {name}: {error}")
            continue
        problem = entry_errors(entry) if isinstance(entry, dict) else "not an object"
        if problem:
            logger.warning(f"Skipping invalid LoRA entry {name}: {problem}")
            continue
        entries[name] = entry
        roots[name] = root
    return entries, roots, library


def lora_index(state):
    """The LoRA catalog's partitions by file (`adapter_compatibility.
    catalog_index`), for the adapter checks: one catalog every workspace
    shares, so one index (#870).

    Built once per distinct listing and kept on the app
    (`state.lora_indexes`), as `ceiling_index` is: an edited, added or
    removed entry rebuilds it and nothing else does."""
    library = server_lora_library(state).existing()
    listing = []
    for name, root in library.entries()[0].items():
        path = library.path_in(root, name)
        if path is None:
            continue
        try:
            listing.append((name, path, os.path.getmtime(path)))
        except OSError:
            continue
    signature = tuple(listing)
    cached = getattr(state, "lora_indexes", None)
    if cached and cached[0] == signature:
        return cached[1]
    entries, _roots, _library = catalog_entries(state)
    index = catalog_index(entries)
    state.lora_indexes = (signature, index)
    return index


def asset_users(state, ws):
    """Which of this workspace's own workflows name each asset: `{asset name:
    [workflow name, ...]}`, over the writable libraries of its search path -
    the population the Workflows page lists, not the read-only examples.

    Read off every `asset:` string a definition holds, variable defaults
    included, the way an export collects them (`dw/server/exports.py`). A
    reference the definition builds at run time, or one a run passes as an
    argument, is not seen. Cached per catalog listing, as `ceiling_index` is.
    """
    catalog = _catalog_listing(state, ws)
    cached = state.asset_users.get(ws.name)
    if cached and cached[0] is catalog:
        return cached[1]
    users = {}
    for name, definition, writable in catalog:
        if not writable:
            continue
        for reference in strings_with_prefix(definition, references.ASSET):
            try:
                asset = validate_asset_reference(
                    references.ref_name(references.ASSET, reference).strip()
                )
            except SecurityError:
                continue
            users.setdefault(asset, []).append(name)
    state.asset_users[ws.name] = (catalog, users)
    return users


def _canvases(definition, arguments=None):
    """Each pipeline step's `(width, height)`, as `pipeline_values` reads
    them, None for a step that does not set both as numbers."""
    widths = pipeline_values(definition, "width", arguments)
    heights = pipeline_values(definition, "height", arguments)
    return [(w, h) if w and h else None for w, h in zip(widths, heights)]


def _means(keys, values):
    """{key: the mean over `values`}: one key per value, or a canvas's
    `("width", "height")` over its `(width, height)` pairs."""
    if len(keys) == 1:
        values = [(value,) for value in values]
    return {
        key: sum(value[index] for value in values) / len(values)
        for index, key in enumerate(keys)
    }


def _scale_past_template(definition, template, drivers, arguments, per_segment=False):
    """How the workflow's size compares to the template run the bucket was
    measured on (#821, #851, #866): (factor, reason). The factor is the
    ratio of pipeline steps, times the chain's segments ratio
    (`chain_segment_scaling`, the catalog figure's rule), times the guided-step ratio at the template's `guide_factor`
    (`guide_scaling`, #1426), times what `scale_curated` makes of the mean
    frames, inference steps and canvas per pipeline step - one rule, so the
    catalog figure and this one quote a request alike - and the reason names
    each axis that moved. (1, None) when the workflow is the template's
    size; (None, reason) when its size cannot be compared. A `per_segment`
    figure (a matched chain's) has no segment count to compare."""
    # The template as the bucket's drivers set it - its preset bundle
    # folded in under them, and the block dropped so it is not applied twice
    bucket = {key: value for key, value in template.items() if key != PRESETS_KEY}
    bucket["variables"] = effective_variables(template, drivers)
    # Counted with for_each expanded, so a list longer than the one the
    # bucket ran (a fallback to the template's default bucket) re-prices by
    # its member count
    steps = len(pipeline_steps(definition, arguments))
    template_steps = len(pipeline_steps(bucket))
    if not steps or not template_steps:
        return None, "its pipeline step count cannot be compared"
    factor, reasons = 1.0, []
    if steps != template_steps:
        factor *= steps / template_steps
        reasons.append(
            f"runs the pipeline in {steps} steps, template measured {template_steps}"
        )
    # A chain is one pipeline step however many segments it renders, so its
    # length is its own axis (#1305): a fallback to the template's default
    # bucket would otherwise quote 3 segments at the 2 it was measured on
    ratio, reason, unscaled = (
        (1.0, None, [])
        if per_segment
        else chain_segment_scaling(
            bucket,
            bucket["variables"],
            definition,
            effective_variables(definition, arguments),
            CHAIN_LENGTH_DRIVERS,
        )
    )
    factor *= ratio
    if reason:
        reasons.append(reason)
    # A guide the template's runs did not lay in (or did) at the factor the
    # template declares (#1426), the catalog figure's rule
    ratio, reason = guide_scaling(
        bucket,
        bucket["variables"],
        definition,
        effective_variables(definition, arguments),
        template,
    )
    factor *= ratio
    if reason:
        reasons.append(reason)
    # A video reference's frames, at the exponent the template declares (#1429)
    ratio, reason = reference_scaling(
        bucket,
        bucket["variables"],
        definition,
        effective_variables(definition, arguments),
        template,
    )
    factor *= ratio
    if reason:
        reasons.append(reason)
    if unscaled:
        return None, f"{', '.join(unscaled)} differ and cannot be compared"
    # Each axis read per pipeline step, the template's variables as the
    # bucket sets them, and averaged for `scale_curated`; a step that does
    # not set it as a number is left out
    measured, effective = {}, {}
    for label, keys, mine, theirs in (
        (
            "frame count",
            (FRAMES_DRIVER,),
            pipeline_frames(definition, arguments),
            pipeline_frames(bucket),
        ),
        (
            "inference steps",
            (STEPS_DRIVER,),
            pipeline_values(definition, STEPS_DRIVER, arguments),
            pipeline_values(bucket, STEPS_DRIVER),
        ),
        (
            "canvas",
            ("width", "height"),
            _canvases(definition, arguments),
            _canvases(bucket),
        ),
    ):
        mine = [value for value in mine if value]
        theirs = [value for value in theirs if value]
        if mine and theirs:
            effective.update(_means(keys, mine))
            measured.update(_means(keys, theirs))
        elif any(sets_differently(definition, bucket, key, arguments) for key in keys):
            return None, f"{label} differs and cannot be compared"
    scaled = scale_curated(factor, measured, effective)
    if scaled is None:
        return None, "its size is not a positive number"
    factor, axes = scaled
    reasons.extend(axes)
    return factor, "; ".join(reasons) or None


def _rescaled_cold(block, factor):
    """The bucket's cold minutes at `factor` times the work. A cold run is a
    warm run plus a one-off model load, and the load is paid once however many
    pipeline steps or frames the workflow renders (a second `for_each` entry
    finds the weights cached, #1037), so only the warm part scales. A bucket
    with no warm runs has no split to make and scales whole."""
    cold, warm = block["cold_minutes"], block.get("warm_minutes")
    if isinstance(warm, (int, float)) and 0 < warm < cold:
        return (cold - warm) + warm * factor
    return cold * factor


def _number(value):
    return int(value) if float(value).is_integer() else round(value, 1)


def inherited_observed(
    state, ws, definition, arguments=None, *, card=None, exclude=None
):
    """An inline workflow's `observed` block, priced by pipeline identity
    (#797): this box's runs of the catalog template that loads the same
    pipeline (`component_type` + `model_name` + `workflow`, the key
    `dw/vram_inheritance.py` matches on), when the workflow itself has no
    catalog name to look history up by.

    The block carries `inherited_from` (the template) and `differs` (what
    the inline pipeline sets differently from it - see `inherited_differences`),
    so the plan reports it as an approximation. Of several matching
    templates the one with the most cold runs wins, then the name. None when
    the workflow holds more than one pipeline identity or nothing matches."""
    identity = template_identity(definition)
    if identity is None:
        return None
    arguments = arguments or {}
    # the inline run's own values, its chosen preset bundle included
    variables = effective_variables(definition, arguments)
    # A matched chain's N is its track's: a template's takes are priced per
    # segment, each over the segments it rendered (observed_for)
    per_segment = {"per_segment": True} if matched_chain(definition, variables) else {}
    best = None
    withheld = None
    for name, template, writable in _catalog_listing(state, ws):
        if name == exclude:
            continue  # a saved workflow is not its own template (#2060)
        if not isinstance(template, dict) or template_identity(template) != identity:
            continue
        # The template's drivers (num_frames, a shot list) take the inline
        # workflow's own value where it has that variable, else the template's
        # default - so the bucket is the one the inline run would fall in
        drivers = {
            driver: variables[driver]
            for driver in declared_drivers(template)
            if driver in variables
        }
        block = observed_for_name(
            state,
            name,
            template,
            drivers,
            workspace=ws.name if writable else None,
            card=card,
            **per_segment,
        )
        if not (block and block.get("cold_runs")) and drivers:
            # No run in that bucket (a frame count the template never ran at):
            # price from the template's own default bucket and scale from it
            drivers = {}
            block = observed_for_name(
                state,
                name,
                template,
                drivers,
                workspace=ws.name if writable else None,
                card=card,
                **per_segment,
            )
        if not block or not block.get("cold_runs"):
            continue
        # The bucket above prices the drivers the inline workflow shares by
        # name; more pipeline steps or frames than that (#821) are a
        # multiple the template's minutes do not carry, so they re-price it
        # linearly (#851). A size that cannot be compared is withheld, with
        # the template and the reason named
        factor, reason = _scale_past_template(
            definition, template, drivers, arguments, bool(per_segment)
        )
        if factor is None:
            withheld = withheld or (name, reason)
            continue
        if reason:
            block = {
                **block,
                "cold_minutes": _rescaled_cold(block, factor),
                "scaled": f"scaled from {name}: {reason}",
            }
        key = (-block["cold_runs"], name)
        if best is None or key < best[0]:
            best = (key, name, template, block)
    if best is None:
        if withheld:
            # Not priced, but the plan says which template had history and why
            # it was not used
            return {
                "inherited_from": withheld[0],
                "withheld": f"not priced from {withheld[0]}: {withheld[1]}",
            }
        return None
    _, name, template, block = best
    return {
        **block,
        "inherited_from": name,
        "differs": inherited_differences(definition, template, arguments),
        # A named (saved) workflow with no runs of its own, priced from its
        # pipeline's template: the plan quotes it `derived` (#2060)
        **({"from_pipeline": True} if exclude else {}),
    }


def inherited_host_ram(state, ws, definition, history):
    """(mb, "inherited", runs, template) for an inline workflow whose own memory key has
    no run, read from this machine's runs of the catalog templates that load
    the same pipeline identity (#1436), or None. The larger peak of the
    matching templates wins: under-projecting is the failure the host-RAM
    wait exists to stop. Best effort, like the rest of the projection."""
    from .host_ram_need import memory_key

    identity = template_identity(definition)
    if identity is None or history is None:
        return None
    best = None
    for name, template, _writable in _catalog_listing(state, ws):
        if not isinstance(template, dict) or template_identity(template) != identity:
            continue
        key = memory_key(template)
        if key is None:
            continue
        peaks = history.peaks_for_key(key)
        if peaks and (best is None or max(peaks) > best[0]):
            best = (max(peaks), "inherited", len(peaks), name)
    return best


def server_prompt_library(state):
    """The prompt search path: the library this server writes to, then
    the read-only ones an --examples-dir tree brought with it. A name in
    an earlier root shadows the same name later, as on the workflow
    search path. Shared by every workspace, so it names none. The server's
    own library stays on the path before it exists - a save creates it -
    while an examples tree's that is not a directory is dropped."""
    return library_path(
        PROMPTS_KIND,
        state.default_workspace,
        state.examples_dirs,
        primary=state.prompt_dir,
    )


def observed_for_name(
    state, name, definition, arguments=None, *, workspace=None, card=None, **per_segment
):
    """One workflow's `observed` block, from the same aggregate the
    listing uses - so the figure a caller reads in the listing and the
    one they read here are the same figure.

    `arguments` narrow it to the bucket the run being planned falls in;
    without them it is the figure the stored defaults give, which is the
    listing's. `workspace` scopes it to one workspace's own writable copy
    (#274); omitted, it is a shared catalog entry's pooled figure (#154).
    `card` ('cuda:1') prices it for that card rather than the server's;
    `per_segment=True` divides each run by the segments it rendered."""
    costs = getattr(state, "observed_costs", None)
    return (
        costs.observed(
            name, definition, arguments, workspace=workspace, card=card, **per_segment
        )
        if costs
        else None
    )


def cold_arguments_for_name(state, name, definition, *, workspace=None, card=None):
    """The runs of `name` a plan may borrow history from (#2207), scoped as
    `observed_for_name` scopes them."""
    costs = getattr(state, "observed_costs", None)
    if not costs:
        return []
    return costs.cold_arguments(name, definition, workspace=workspace, card=card)


def seen_shapes_for_name(state, name, definition, keys, *, workspace=None, card=None):
    """The shapes (#1615) this card has run `name` at, for `first_at_shape`
        `keys`, read from the job rows `ObservedCosts` already holds: succeeded,
    non-partial runs on a card of this card's name, scoped by `workspace` as
    `observed_for_name` scopes them, and only those that finished after the
    `triton` cache's newest clear. None when the server keeps no history -
    the term then has nothing to judge by and adds nothing."""
    costs = getattr(state, "observed_costs", None)
    if not costs:
        return None
    return seen_shapes(
        definition,
        costs.rows_on_card(name, workspace=workspace, card=card),
        keys,
        since=disk_caches.last_cleared("triton"),
    )


def inherited_seen_shapes(
    state, ws, definition, arguments, keys, *, card=None, exclude=None
):
    """An inline workflow's seen shapes (#1615): its `inherited_from`
    template's (`inherited_observed`), each row's shape read at the
    template's own variables. An empty set when nothing is inherited - an
    inline workflow has no name of its own to have run under."""
    costs = getattr(state, "observed_costs", None)
    if not costs:
        return None
    block = (
        inherited_observed(state, ws, definition, arguments, card=card, exclude=exclude)
        or {}
    )
    name = block.get("inherited_from")
    if not name:
        return set()
    for listed, template, writable in _catalog_listing(state, ws):
        if listed == name and isinstance(template, dict):
            return seen_shapes_for_name(
                state,
                name,
                template,
                keys,
                workspace=ws.name if writable else None,
                card=card,
            )
    return set()


def lora_library_missing():
    """The 409 a LoRA save answers when the server has no LoRA library."""
    return HTTPException(
        status_code=409,
        detail="This server has no LoRA library - it was configured from "
        "loose directories rather than a workspace root",
    )


def server_lora_library(state):
    """The LoRA catalog's search path: the root's loras/ (writable), then
    each examples tree's loras/ (read-only). Shared by every workspace."""
    return library_path(
        LORAS_KIND,
        state.default_workspace,
        state.examples_dirs,
        primary=getattr(state, "lora_dir", None),
    )
