"""Read-only tools: everything an agent can look at without spending GPU
time. Each is a pass-through - the API's shapes are already the ones the
web UI consumes, and reshaping them here would only add a second thing to
keep in sync."""

from dw_mcp.client import DwApiError, api_path, clip_note, project
from dw_mcp.ledger import request_filter


def list_workflows(
    client, shape=None, traits=None, configures=None, include_models=False
):
    """Workflow names the server can reach, in the compact view: summary,
    shape, traits, cost, output kinds and variable names per workflow -
    what choosing one needs and nothing that reading one needs. Templates
    only unless `include_models` or `configures` asks for the model configs
    of one template. `get_workflow` has the full definition.

    Called with no filter at all, each entry is cut to its summary and
    shape (`view: "summary"`), because the whole catalog in full detail is
    ~6.8k tokens for a question that is really "which shape do I want"
    (#101). Pass `shape` - which the instructions ask for anyway - and the
    entries come back whole.

    `cost_basis` in the answer says what a `cost` is: `curated` means a
    maintainer measured it once, on the devices the entry names, and wrote
    it into the workflow. Nothing derives one from this server's own job
    history, so `cost: null` means nobody wrote a figure down - not that
    the run is cheap, and not that this box has never run it.

    `observed_minutes` / `observed_runs`, when present, are the other kind
    of number: what *this* box's own finished runs of that workflow actually
    took, cold (model load included, so comparable to a curated `cost`), and
    how many runs stand behind the figure. Derived, never a substitute for
    `cost` - a maintainer's claim on a named card and this machine's last
    week are different things. `get_workflow(variables_only=true)` carries
    the whole block: the cold/warm split, the argument values the figure is
    for, and `since`."""
    params = {"view": "compact"}
    if shape:
        params["shape"] = shape
    if traits:
        params["traits"] = (
            ",".join(traits) if isinstance(traits, (list, tuple)) else traits
        )
    if configures:
        params["configures"] = configures
    if include_models:
        params["include_models"] = "true"
    answer = client.get_json("/api/workflows", params=params)
    if not (shape or traits or configures or include_models):
        return _summarised(answer)
    return answer


# What a summarised entry keeps: enough to choose a shape to ask about,
# nothing that reading one needs
SUMMARY_FIELDS = ("summary", "shape")

# The unfiltered reply must stay under 32 KB as delivered while the catalog
# grows (#2009: 35.6 KB at ~158 entries), so each summary is cut shorter
# here than in a `shape` listing, which keeps the full text.
SUMMARY_VIEW_LIMIT = 48


def _short(text):
    if not isinstance(text, str) or len(text) <= SUMMARY_VIEW_LIMIT:
        return text
    cut = text[: SUMMARY_VIEW_LIMIT - 1]
    cut = cut[: cut.rfind(" ")] if " " in cut else cut
    return cut.rstrip(" ,;:-") + "…"


def _short_summary(entry):
    if "summary" in entry:
        entry["summary"] = _short(entry["summary"])
    return entry


def _summarised(answer):
    """The unfiltered listing, each entry cut to its summary and shape.

    The whole catalog in full compact detail is ~6.8k tokens - variables,
    traits, cost and list fields for every workflow on the server, when
    the question the call answers is "which of these is the shape I
    want" (#101). Asking with a `shape` still gets the full entries, and
    the note says so, so nothing is unreachable.
    """
    details = answer.get("details")
    if not isinstance(details, dict):
        return answer
    summarised = {
        name: _short_summary(project(detail, SUMMARY_FIELDS))
        for name, detail in details.items()
        if isinstance(detail, dict)
    }
    return {
        **answer,
        "details": summarised,
        "view": "summary",
        "note": (
            "Summarised because no `shape` was given: each entry is its "
            "summary (cut short) and shape only. Call list_workflows(shape=...) for "
            "the full entries - variables, traits, cost and list fields - "
            "of the shape you want."
        ),
    }


def get_workflow(client, name, variables_only=False):
    """One workflow's full JSON definition.

    With variables_only=True, just its variables and what they default to -
    confirming that a stored workflow's audio_bleed_ms is 1800 otherwise
    means pulling the whole definition, quantization blocks and all, to
    read one integer (2026-09-11). Long defaults come back cut to their
    first 200 characters, with the names of the cut ones in `truncated`,
    including strings inside a list default, named like `shots[0].prompt`.

    The full form also carries `observed` when this box has run the
    workflow (#786): the definition endpoint serves the file as stored, so
    the block is read from the variables route and added alongside.
    """
    variables_path = api_path("api", "workflows", name, "variables")
    if variables_only:
        return client.get_json(variables_path)
    try:
        observed = client.get_json(variables_path).get("observed")
    except DwApiError:
        observed = None
    definition = client.get_json(api_path("api", "workflows", name))
    if observed and isinstance(definition, dict):
        definition["observed"] = observed
    return definition


def get_schema(client, section=None):
    """The workflow JSON schema every definition is validated against.

    Whole it is ~8.6k tokens, so name the part you need: `section` takes
    `steps`, `pipelines`, `tasks`, `result`, `variables` or
    `configuration` and answers that fragment plus `elsewhere`, which says
    which section holds each definition it still references."""
    params = {"section": section} if section else None
    return client.get_json("/api/schema", params=params)


def list_pipelines(client):
    """Every diffusers pipeline class this install exports."""
    return client.get_json("/api/pipelines")


def get_pipeline_signature(client, name):
    """A pipeline's real __call__ arguments - check before proposing a fix."""
    return client.get_json(api_path("api", "pipelines", name))


def list_classes(client, kind):
    """Class names of one kind: pipelines, models, schedulers, quantization."""
    return client.get_json("/api/classes", params={"kind": kind})


def get_class(client, name, target="init"):
    """A class's argument schema. target: init, call, or load."""
    return client.get_json(api_path("api", "classes", name), params={"target": target})


def list_tasks(client):
    """Every task command a workflow's task step can name."""
    return client.get_json("/api/tasks")


def get_task(client, command):
    """A task command's argument schema."""
    return client.get_json(api_path("api", "tasks", command))


def list_models(client):
    """What the Hugging Face hub cache holds, largest repo first."""
    return client.get_json("/api/models")


def get_memory(client, device=None):
    """Worker VRAM/RAM stats - the first thing to check on an OOM. With
    `device`, that card's alone."""
    params = {"device": device} if device else None
    return client.get_json("/api/memory", params=params)


def clear_memory(client, device=None):
    """Drop every loaded pipeline and the step cache on each idle card -
    `device`'s alone when one is named. A card running a job is skipped;
    refused with a 409 when no card asked about is idle."""
    params = {"device": device} if device else None
    return client.post_json("/api/memory/clear", params=params)


def get_health(client):
    """Server liveness, plus what answered: version, device, whether a
    model process is currently resident, the job running now (`workers`: one entry per
    card, each with its current_job) and how many are queued. `worker_alive: false` is the normal idle state on a server
    that hasn't run a job yet - not a degraded server."""
    return client.get_json("/api/health")


def get_server_info(client):
    """What this installation can do and where it keeps things: the
    accelerator, the dw version, the workflow/output/prompt directories,
    and how the server is reached."""
    return client.get_json("/api/server")


def get_preferences(client, key=None):
    """The `preference:` ladders, merged (shipped, with this server's own
    replacing whole keys), and this host's pick per tier."""
    params = {"resolve": "true"}
    if key:
        params["key"] = key
    return client.get_json("/api/preferences", params=params)


def list_jobs(client, limit=20, status=None, workspace=None, request=None):
    """The live queue plus recent history, newest first and bounded.

    Bounded because the unbounded answer was a dead tool: a server with a
    few months of history spilled 176 entries past the client's tool-result
    limit, and the call failed before a single id could be read
    (2026-09-11). Newest first for the same reason the limit exists - the
    job worth looking at is almost always the last one.

    `total` is what matched before the cut, so a caller can tell a bounded
    answer from a complete one; raise `limit` or narrow with `status` /
    `workspace` to see the rest."""
    params = request_filter(request)
    if limit is not None:
        params["limit"] = limit
    if status:
        params["status"] = (
            ",".join(status) if isinstance(status, (list, tuple)) else status
        )
    if workspace:
        params["workspace"] = workspace
    body = client.get_json("/api/jobs", params=params or None)
    # The API answers oldest first - the order the web UI's list renders in.
    # An agent reads the top of a tool result, so the newest job belongs there
    jobs = [clip_note(job) for job in reversed(body.get("jobs") or [])]
    total = body.get("total", len(jobs))
    answer = {"jobs": jobs, "returned": len(jobs), "total": total}
    if total > len(jobs):
        answer["truncated"] = True
        answer["next"] = (
            f"{total - len(jobs)} older jobs were not listed - raise `limit`, "
            "or narrow with `status` or `workspace`."
        )
    return answer


def list_gallery(
    client,
    limit=50,
    subfolder=None,
    only_orphans=False,
    workspace=None,
    folder=None,
    version=None,
    media=False,
    role=None,
    request=None,
    offset=0,
):
    """Generated media in the output directory, newest first. `subfolder`
    narrows to one in-run subfolder ('final', 'intermediate', '' for files
    at a run's root); None means every file. `folder` narrows to one
    workflow and `version` to one run's ordinal, so the two together list
    the run a person calls "v4".

    `only_orphans=True` inverts the call: instead of files, it returns run
    directories holding nothing but their own bookkeeping (manifest.json,
    workflow.json, job.json) as `runs`, each `{name, mtime}` - a run whose
    output was deleted before `delete_output` could remove it by name, or
    one that failed before writing anything. A run that wrote any file at
    all, a text-shape prompt or a utility's side output included, is not
    listed. `subfolder` does not apply in this mode. `name` is exactly what
    `delete_output` accepts, so clearing one is list, then delete (#170).

    Each file entry also carries `label`, a bare display basename for a UI
    grid - it is not a valid reference on its own (two runs can write the
    same basename) and is not accepted by `get_gallery_metadata` or
    `delete_output`. Pass `name` to those, not `label`.

    `version` is that run's ordinal among the workflow's runs, and `run_id`
    the run it came from. The version is what to quote to a person - the web
    UI labels the same file `v5` - and is stable: it is assigned when the
    run opens and a deleted sibling leaves a gap rather than renumbering
    what is left - as does a run that failed, or reused every step from
    the cache, and so wrote nothing to list. Null under the flat output
    layout, which has no runs.

    `media=True` adds `duration_seconds` to each audio/video entry in the
    page returned, probed the way `get_gallery_metadata` measures a file -
    enough to pick between two takes without one metadata call per
    candidate. Off by default; a plain call carries no `duration_seconds`.

    Each file carries `role` (`final`, `intermediate`, or null when nothing
    says); `role=[...]` keeps only those, null counting as final."""
    params = {"limit": limit, **request_filter(request)}
    if offset:
        params["offset"] = offset
    if role:
        params["role"] = list(role)
    if subfolder is not None:
        params["subfolder"] = subfolder
    if folder is not None:
        params["folder"] = folder
    if version is not None:
        params["version"] = version
    if only_orphans:
        params["only_orphans"] = "true"
    if media:
        params["media"] = "true"
    result = client.get_json("/api/gallery", params=params, workspace=workspace)
    files = result.get("files") if isinstance(result, dict) else None
    if isinstance(files, list):
        result = {
            **result,
            "files": [clip_note(f) if isinstance(f, dict) else f for f in files],
        }
    return result


# Why `metadata` is null, in words true of every file it is null for: one
# saved without the flag, but also audio, a video that is not .mp4/.mov, one
# whose tagging remux failed and one whose record was over the cap (#1899)
_NO_EMBEDDED_METADATA = (
    "metadata is null: this file has no embedded metadata (only an image or "
    "an .mp4/.mov saved with `embed_metadata` carries it)"
)


def get_gallery_metadata(
    client,
    name,
    envelope=False,
    workspace=None,
    interval_seconds=None,
    include_workflow=True,
):
    """Metadata embedded in a saved file: the full workflow that made it -
    the exact workflow, arguments and seed, so a result can be reproduced
    or a failed run's definition edited and re-run - plus the job that
    produced it when history remembers one, plus for audio and video what
    the file holds - duration, sample rate, channels, fps, size, peak and
    mean level in dBFS.

    A file carries embedded metadata only when its step's result set
    `embed_metadata: true` - an image (PNG/JPEG/WebP) or a video
    (.mp4/.mov); audio never does. `job` is the fallback recipe when one is
    known - `next` then names `get_job_workflow(job_id)`, which reads the
    run's realized workflow instead. A kept asset (`source: "asset"`) carries `job` too
    when `keep_output` recorded one at keep time - `run_id`/`version` are
    that source run's own, not the asset's; a kept asset with no recorded
    job (kept before this, or from a file with no job history) still
    answers `job: null`, and `next` says so.

    `name` is a gallery name - the `name` field `list_gallery` reports, not
    its `label` (a display-only basename that is not a valid reference) -
    or an 'asset:' reference to read an input asset the same way (#127); the
    same numbers, `job` null, and `source` saying which of the two answered.

    With envelope=True the soundtrack's level is reported second by second
    as well, which is what locates something in a track rather than only
    measuring the whole of it. Opt-in: it is one number per second per
    measure, and the default answer has to stay small. `interval_seconds`
    (0.05 to 3600, default 1.0) narrows the bins; a finer-than-default width
    that would need over 2400 of them is refused with the interval that fits."""
    params = {"envelope": "true"} if envelope else {}
    if envelope and interval_seconds is not None:
        params["interval_seconds"] = interval_seconds
    if not include_workflow:
        params["include_workflow"] = "false"
    params = params or None
    body = client.get_json(
        api_path("api", "gallery", name, "metadata"),
        params=params,
        workspace=workspace,
    )
    media = body.get("media")
    job = body.get("job")
    hints = []
    if body.get("metadata") is None:
        if job and job.get("status") == "forgotten":
            hints.append(
                f"{_NO_EMBEDDED_METADATA}, and "
                f"its job {job.get('id')} is no longer in the server's "
                "history (status 'forgotten'), so get_job_workflow would "
                "answer 'Unknown job'. What remains is this file's own "
                "`note` and `inputs` when present, or get_job_workflow of "
                "an older job that is still listed."
            )
        elif job and job.get("id"):
            hints.append(
                f"{_NO_EMBEDDED_METADATA}. This file's job is known, and "
                f'get_job_workflow(job_id="{job["id"]}") returns the exact '
                "workflow, arguments and seed that produced it."
            )
        elif body.get("source") == "asset":
            hints.append(
                f"{_NO_EMBEDDED_METADATA}, and this is a kept asset with no "
                "recorded job - it was kept before provenance tracking, "
                "or from a file with no job history of its own."
            )
    if media and body.get("source") == "asset":
        hints.append(
            "These are the numbers a workflow's arguments have to match "
            "before the run, not after: frame_count and fps decide a cut's "
            "'total_frames', sample_rate decides what its audio is mixed "
            "at, and duration_seconds says whether a score reaches the "
            "length of the film it goes under - a score shorter than the "
            "cut is padded with digital silence rather than refused, so "
            "make a longer bed with the 'loop_audio' task instead."
        )
    if body.get("findings"):
        # The server measured the file against its own thresholds; each
        # finding says what crossed and what it means, so no number is
        # restated here
        hints.append(
            "`findings` names what the server measured as a problem, with "
            "its threshold and what to do."
        )
    if media and media.get("shots"):
        hints.append(
            f"This is a cut of {len(media['shots'])} shots, and whole-file "
            f'numbers cannot see inside a join: assess_output(name="{name}") '
            "measures each seam, the shots' levels and sync, and says where "
            "to look."
        )
    if hints:
        body["next"] = " ".join(hints)
    return body
