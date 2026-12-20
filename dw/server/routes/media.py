"""The media routes under `/api/gallery/{name:path}`: metadata, assessment,
audio, frames, thumbnail and download of one output or asset.

Registered before the gallery router, so these GETs sit ahead of the greedy
`DELETE /api/gallery/{name:path}`, as they always have. `video_shape` is looked
up here, at call time.
"""

import base64
import io
import logging
import mimetypes
import os
from typing import Literal, Optional, Union

import av
from PIL import Image
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from ..api_models import (
    GalleryMetadata,
)
from ...assets import is_asset_reference
from ...notes import (
    read_notes,
)
from ...media import (
    MAX_INLINE_AUDIO_BYTES,
    NoSoundtrack,
    audio_shape,
    extract_audio,
    media_duration,
    probe_media,
    projected_wav_base64_size,
    video_shape,
)
from ... import ledger, media_compare
from ...media_frames import (
    contact_sheet,
    first_frame,
    frames_at,
    resolve_crop_box,
    seam_tiles,
)
from ...writers import read_embedded_metadata
from ...runs import kept_provenance, recorded_shots, shots_beside
from ...security import (
    MAX_DECODE_PIXELS,
)
from ...workspace import Workspace
from ..assess import alpha_findings, assess, level_findings, unknown_probe
from ..changes import NO_CHANGE, ChangeRoute
from ..deps import (
    selected_workspace,
)
from ..http_security import query_token_ok
from ..inline_media import (
    encode_within_budget,
    fit_longest,
    fit_tiles_within_budget,
    open_bounded,
    png_bytes,
)
from ..outputs import (
    MEDIA_KINDS,
    asset_file,
    job_provenance,
    resolve_output_file,
    consumed_in,
    output_annotations,
    run_inputs,
    strip_output_prefix,
    validated_run_split,
)

logger = logging.getLogger("dw")

router = APIRouter(route_class=ChangeRoute)

# Longest side of an on-demand gallery thumbnail, in pixels
GALLERY_THUMBNAIL_MAX_DIM = 320


@router.get(
    "/api/gallery/{name:path}/metadata",
    response_model=GalleryMetadata,
    response_model_exclude_unset=True,
)
def gallery_metadata(
    request: Request,
    name: str,
    envelope: bool = False,
    interval_seconds: float = 1.0,
    include_workflow: bool = True,
    probe: bool = True,
    ws: Workspace = Depends(selected_workspace),
):
    """Generation metadata embedded in a saved image ('workflow' inside
    it is the full definition the editor can reopen), plus the job that
    produced the file when history remembers one, plus - for audio and
    video - what the file itself holds: duration, format and level,
    which is how an agent that cannot listen checks a track. 'metadata'
    is embedded only in a file whose step's result set `embed_metadata` -
    an image (PNG chunk or EXIF) or an .mp4/.mov (its 'dw' container tag,
    #1879); audio never carries it. When it is null, recover the recipe
    from 'job' (GET /api/jobs/{id}/workflow) when one is known, or from
    nothing when it isn't (a kept asset with no recorded job).

    `envelope=true` adds the soundtrack's level second by second, which
    is what says *where* in a track something is - whether a shot is
    still voiced at its last frame, how deep the hole at a seam goes.
    Opt-in: a ten-minute track is 600 numbers, and the default call has
    to stay small. `interval_seconds` (default 1.0, 0.05 to 3600) is
    the bin width: 0.1 places a cut on a vocal onset. A track that
    would need more than 2400 bins at a finer-than-default width is
    refused (422) with the interval that fits; the default width is
    never refused for length (#823).

    A file with a soundtrack also carries `pcm_sha256`, the SHA-256 of
    its decoded samples (native dtype, interleaved, little-endian,
    trimmed to the container duration), with the `sample_format` and
    `frames` hashed: proof two tracks are sample-identical, comparable
    only when `sample_format`, `frames`, `sample_rate` and `channels`
    all agree (#1139). Only this route computes it. `probe=false` skips
    all of that for an audio or video file - nothing is decoded or
    hashed, and `media` is null - for a caller that wants only the
    embedded `metadata`, the job and the run's inputs (#1899).

    An image's `media` is its measured `{kind, width, height, mode}`,
    read from the file header (#922) - not the width/height arguments
    the pipeline was asked for. One with transparency data (an alpha
    channel, or a `transparency` chunk) is also decoded and carries
    `alpha`: `{min, max, transparent_fraction, partial_fraction,
    opaque_fraction}` over its pixels (alpha 0, in between, 255), and
    `findings` says `alpha_opaque` when every pixel is 255 (#1735). `include_workflow=false` drops the
    embedded `metadata.workflow` (the whole definition, often 20 KB) and
    leaves the rest of `metadata` with `workflow_omitted: true`.

    `name` may also be an 'asset:' reference, and then it is the input
    asset of that name that is described rather than an output (#127).
    The numbers here - duration, frame count, fps, sample rate - are
    what decide whether a call will work at all, and for a file the
    caller is about to *consume* they were previously unobtainable:
    the only way to read a wav's length was to run a job that copied it
    into the output directory. `job` is null for an asset with no
    recorded provenance, and `source` says which of the two roots
    answered.

    A kept asset (`keep_output`) is not always provenance-blind: when
    the file it was kept from still had a job in history, `keep_output`
    recorded `{job, run_id, version}` beside it, and this route reads it
    back the same way it reads a kept file's shots (#556). `run_id`/
    `version` are that source run's own - `job.id` is still the one to
    pass `get_job_workflow`, since a pruned run leaves no `workflow.json`
    of its own to reopen. `inputs` is the source run's too (#902)."""
    name = strip_output_prefix(name)
    path, source, job, run_id, version, role, inputs, notes = _provenance(
        request, name, ws
    )
    metadata = read_embedded_metadata(path)
    if metadata is not None and not include_workflow and "workflow" in metadata:
        metadata = {
            **{k: v for k, v in metadata.items() if k != "workflow"},
            "workflow_omitted": True,
        }
    extension = os.path.splitext(path)[1].lower()
    kind = MEDIA_KINDS.get(extension)
    try:
        if kind in ("audio", "video") and not probe:
            media = None
        elif kind in ("audio", "video"):
            media = probe_media(
                path,
                envelope=envelope,
                interval_seconds=interval_seconds,
                pcm_hash=True,
            )
        elif kind == "image":
            media = _image_media(path)
        elif extension == ".otioz":
            # An editable timeline bundle: its clips, tracks and members (#1254)
            from ...tasks.timeline_export import summarize_bundle

            media = summarize_bundle(path)
        else:
            media = None
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if kind == "image" or extension == ".otioz":
        pass  # no shots in a still, and a timeline lists its own clips
    elif media is not None and source == "output":
        # Where each shot of a joined video sits, as the run that wrote
        # it recorded (dw/shots.py) - null for a file not joined from shots
        media["shots"] = recorded_shots(ws.outputs, name)
    elif media is not None and source == "asset":
        # keep_output carries the source run's shots into a sidecar
        # manifest beside the asset (#393); a file kept before that fix,
        # or never joined from shots, has none
        media["shots"] = shots_beside(path)
    return {
        "name": name,
        "source": source,
        "metadata": metadata,
        "job": job,
        "run_id": run_id,
        "version": version,
        "media": media,
        "findings": level_findings(media, (media or {}).get("shots"))
        + alpha_findings(media),
        "role": role,
        "inputs": inputs,
        **notes,
        "linked_jobs": _linked_jobs(request, name, ws) if source == "output" else [],
    }


def _linked_jobs(request, name, ws):
    """The jobs linked to a request item that published output `name`,
    newest first, each with its 1-based `attempt` among the item's linked
    jobs (null when the request no longer lists it: its history was trimmed,
    or it was linked to a deleted request whose id was reused,
    `ledger.takes`)."""
    manager = request.app.state.job_manager
    try:
        found = manager.history.jobs_publishing_file(name, ws.name)
    except Exception:
        logger.warning("Could not read the linked jobs of %s", name, exc_info=True)
        return []
    attempts = {}
    stored = ledger.read_requests(ws.root or None) if found else {}
    for request_id in {job["request"] for job in found}:
        places = {}
        linked = manager.request_jobs(ws.name, request_id)
        for job in ledger.takes(stored.get(request_id), linked):
            places.setdefault(job["item"], []).append(job["job"])
        for jobs in places.values():
            attempts.update({job_id: n for n, job_id in enumerate(jobs, 1)})
    return [{**job, "attempt": attempts.get(job["id"])} for job in found]


def _provenance(request, name, ws):
    """Where `name` lives and which run made it: `(path, source, job, run_id,
    version, role, inputs, notes)`. An `asset:` name is read from the asset
    root with the provenance `keep_output` left beside it; anything else is an
    output, with the run's manifest and the listing's annotations."""
    run_id, version = "", None
    role, inputs = None, None
    notes = {}
    if is_asset_reference(name):
        path = asset_file(request.app.state, name, ws)
        source, job = "asset", None
        # An asset's note is its own entry in its directory's notes.json;
        # an asset library has no runs, so no run note
        own = read_notes(os.path.dirname(path))["files"].get(os.path.basename(path))
        if own:
            notes = {"note": own, "note_source": "file"}
        kept = kept_provenance(path)
        if kept:
            job = kept.get("job")
            if (
                job
                and job.get("id")
                and (request.app.state.job_manager.get(job["id"]) is None)
            ):
                # Pruned from history (the cap, or a deleted workspace):
                # the id is a record, not something get_job_workflow can
                # open, so the stale status is not reported as current (#918)
                job = {**job, "status": "forgotten"}
            run_id = kept.get("run_id") or ""
            version = kept.get("version")
            inputs = kept.get("inputs") or None
    else:
        path = resolve_output_file(request.app.state, name, ws.outputs)
        source = "output"
        # Which run wrote it, and that run's ordinal - the same 'v4' the
        # listing reports. After "look at version 3" this is the next
        # call, so it confirms the right file was reached rather than
        # sending the caller back to the listing
        job, run_id, version = job_provenance(request.app.state, name, ws)
        # Split the validated path, not the raw route parameter, so the
        # run directory the manifest is read from is a validator's output
        split = validated_run_split(ws.outputs, path)
        if split:
            # The role the listing shows: demoted once a later run read
            # the file (#928)
            relative = os.path.relpath(path, os.path.realpath(ws.outputs))
            consumed = relative.replace(os.sep, "/") in consumed_in(
                request.app.state, ws
            )
            annotated = output_annotations(split[0], split[1], consumed, {})
            role = annotated["role"]
            version = annotated["version"]
            inputs = run_inputs(split[0])
            notes = {
                key: annotated[key]
                for key in ("note", "note_source", "starred", "run_note")
                if key in annotated
            }
    return path, source, job, run_id, version, role, inputs, notes


def _image_media(path):
    """An image's `media` block - kind, pixel size and mode, read from the
    header (#922), plus `alpha` for one with transparency data (#1735); None
    for a file Pillow cannot read."""
    from PIL import Image

    try:
        with Image.open(path) as image:
            media = {
                "kind": "image",
                "width": image.width,
                "height": image.height,
                "mode": image.mode,
            }
            alpha = _alpha_coverage(image)
            if alpha:
                media["alpha"] = alpha
            return media
    except (OSError, ValueError, SyntaxError):
        return None


def _alpha_coverage(image):
    """How much of an open image is transparent: the alpha range and the
    share of pixels at 0, between, and at 255. None without transparency
    data (nothing is decoded then), over MAX_DECODE_PIXELS, or when the
    pixels will not decode - the header's numbers still stand. An animated
    file is measured on its first frame."""
    if "A" not in image.getbands() and "transparency" not in image.info:
        return None
    if image.width * image.height > MAX_DECODE_PIXELS:
        return None
    try:
        counts = image.convert("RGBA").getchannel("A").histogram()
    except (OSError, ValueError, SyntaxError):
        return None
    total = sum(counts)
    present = [value for value, count in enumerate(counts) if count]
    return {
        "min": present[0],
        "max": present[-1],
        "transparent_fraction": round(counts[0] / total, 6),
        "partial_fraction": round(sum(counts[1:255]) / total, 6),
        "opaque_fraction": round(counts[255] / total, 6),
    }


@router.get("/api/gallery/{name:path}/assess")
def gallery_assess(
    request: Request,
    name: str,
    probe: Optional[str] = None,
    detail: bool = False,
    ws: Workspace = Depends(selected_workspace),
):
    """Measure a finished cut and say where to look (#388): every
    assessment probe that applies to the file, run here in the server
    process on one decode (a held-frames pass may decode the picture
    again for its cut detector) - a sync route, so it runs beside a GPU job
    rather than queueing behind it. Findings are places to look, not
    verdicts; nothing acts on one (dw/assessment_rules.py).

    The default answer merges the probes' `findings`, `rules_applied`
    and `rules_skipped`, and names each probe the file cannot feed in
    `not_applicable` (a still, no soundtrack, no picture, no recorded
    shots);
    `detail=true` adds each probe's full answer under `probes`.
    `probe` names one - analyze_shots, analyze_seams, analyze_sync_drift
    or analyze_held_frames - and answers with its full body. It is checked
    before the name is resolved. `name` may be an `asset:` reference,
    and then the shots are the ones keep_output carried beside it."""
    rejected = unknown_probe(probe)
    if rejected:
        raise HTTPException(status_code=400, detail=rejected)
    name = strip_output_prefix(name)
    if is_asset_reference(name):
        path = asset_file(request.app.state, name, ws)
        source, shots = "asset", shots_beside(path)
    else:
        path = resolve_output_file(request.app.state, name, ws.outputs)
        source, shots = "output", recorded_shots(ws.outputs, name)
    kind = MEDIA_KINDS.get(os.path.splitext(path)[1].lower())
    try:
        body = assess(path, kind, shots, probe=probe, detail=detail)
    except (ValueError, OSError) as e:
        raise HTTPException(status_code=422, detail=f"{name} could not be read: {e}")
    return {"name": name, "source": source, "kind": kind, **body}


@router.get("/api/gallery/{name:path}/audio")
def gallery_audio(
    request: Request,
    name: str,
    start: Optional[float] = None,
    duration: Optional[float] = None,
    ws: Workspace = Depends(selected_workspace),
):
    """The soundtrack of an output or asset, as WAV - a muxed video's
    track, which `get_output_audio` used to refuse outright, or an
    excerpt (`start` + `duration`, seconds) of a track too long to send
    whole (#193). An excerpt names itself in the response headers
    (`X-DW-Excerpt-Start`, `X-DW-Excerpt-Duration`) beside the whole
    track's `X-DW-Duration` - omitted only when a container carries no
    duration in its own header - so a cut is never silent (#204).

    An audio-only file asked for whole is served as its own bytes in its
    own encoding - there is nothing to extract, and a transcode would
    change what the agent hears."""
    name = strip_output_prefix(name)
    if is_asset_reference(name):
        path = asset_file(request.app.state, name, ws)
    else:
        path = resolve_output_file(request.app.state, name, ws.outputs)
    extension = os.path.splitext(path)[1].lower()
    kind = MEDIA_KINDS.get(extension)
    if kind not in ("audio", "video"):
        raise HTTPException(status_code=404, detail=f"{name} carries no soundtrack")

    excerpt = start is not None or duration is not None
    if kind == "audio" and not excerpt:
        # The container's own header has the duration - reading it does
        # not decode a single frame, unlike probe_media (which measures
        # level and would pay for a full decode just for one number).
        headers = {}
        duration_seconds = media_duration(path)
        if duration_seconds is not None:
            headers["X-DW-Duration"] = str(duration_seconds)
        if extension == ".wav":
            # mimetypes says audio/x-wav on macOS, audio/vnd.wave from
            # Python 3.14's builtin table on a box with no system mime
            # file; an extract says audio/wav, and a whole WAV must not
            # read as a different kind
            media_type = "audio/wav"
        else:
            media_type = mimetypes.guess_type(path)[0] or "application/octet-stream"
        return FileResponse(path, media_type=media_type, headers=headers)

    # A track over the cap is refused at the header, not after it has
    # been decoded and shipped: the MCP side would refuse the same bytes
    # for the same reason, having paid for all of them. An excerpt is
    # sized by its own span - `duration`, clipped to what is left of the
    # track after `start` - so a whole-length "excerpt" is not a way
    # around the gate.
    shape = audio_shape(path)
    if shape is not None and shape["duration_seconds"] is not None:
        span = shape["duration_seconds"]
        if excerpt and duration is not None:
            span = max(0.0, min(float(duration), span - float(start or 0.0)))
        projected = projected_wav_base64_size({**shape, "duration_seconds": span})
        if projected > MAX_INLINE_AUDIO_BYTES:
            what = (
                f"a {span:.1f}s excerpt of {name}"
                if excerpt
                else f"{name}'s whole soundtrack"
            )
            advice = (
                "Ask for a shorter `duration`"
                if excerpt
                else "Ask for an excerpt with `start` and `duration` (seconds)"
            )
            raise HTTPException(
                status_code=413,
                detail=(
                    f"{what} would be {projected} bytes base64-encoded as WAV "
                    f"- over the {MAX_INLINE_AUDIO_BYTES} byte limit for an "
                    f"inline clip. {advice}, or download the file."
                ),
            )

    try:
        data, info = extract_audio(path, start=start, duration=duration)
    except NoSoundtrack:
        raise HTTPException(status_code=404, detail=f"{name} carries no soundtrack")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    headers = {"X-DW-Duration": str(info["of_seconds"])}
    if info["excerpt"]:
        headers["X-DW-Excerpt-Start"] = str(info["start"])
        headers["X-DW-Excerpt-Duration"] = str(info["duration_seconds"])
    return Response(content=data, media_type="audio/wav", headers=headers)


FRAME_MIN_DIMENSION = 64
# The most moments one `at` may name: each is a seek, a decode and a
# PNG encode in the server process, and a contact sheet is the shape
# for seeing more of a clip at once
MAX_FRAME_MOMENTS = 32


def _require_one_selector(at, count, seams):
    """400 unless exactly one of `at`, `count` and `seams` was passed."""
    chosen = [
        key for key, value in (("at", at), ("count", count), ("seams", seams)) if value
    ]
    if len(chosen) != 1:
        raise HTTPException(
            status_code=400,
            detail="Pass exactly one of `at`, `count` or `seams`"
            + (f" - got {', '.join(chosen)}" if chosen else ""),
        )


def _moments_named(at):
    """The moments an `at` list names - seconds, or "frame:N" - capped at
    MAX_FRAME_MOMENTS."""
    moments = [
        m.strip() if m.strip().startswith("frame:") else float(m)
        for m in at.split(",")
        if m.strip()
    ]
    if len(moments) > MAX_FRAME_MOMENTS:
        raise HTTPException(
            status_code=400,
            detail=f"`at` names {len(moments)} moments; the most is "
            f"{MAX_FRAME_MOMENTS} - ask for a contact sheet (`count`) "
            "to see more of the clip at once",
        )
    return moments


def _seams_requested(path, name, ws, seams, boundaries, names):
    """Where each shot after the first starts, the shots' names, and which
    seams were asked for (None for every one)."""
    recorded = (
        None
        if boundaries
        else shots_beside(path)
        if is_asset_reference(name)
        else recorded_shots(ws.outputs, name)
    )
    if recorded:
        # The file's own seams, from its run's manifest (or, for
        # a linked asset, the sidecar `record_kept_shots` wrote
        # beside it)
        starts = [shot["start_frame"] for shot in recorded[1:]]
        shot_names = (
            [n.strip() for n in names.split(",")]
            if names
            else [shot["name"] for shot in recorded]
        )
    elif not boundaries:
        raise HTTPException(
            status_code=400,
            detail="`seams` needs `boundaries`: the frame index each "
            "shot after the first starts at - this file's run "
            "recorded no shots for it",
        )
    else:
        starts = [int(b) for b in boundaries.split(",") if b.strip()]
        shot_names = [n.strip() for n in names.split(",")] if names else None
    wanted = (
        None
        if seams.lower() == "true"
        else {int(s) for s in seams.split(",") if s.strip()}
    )
    if wanted is not None and not wanted:
        raise HTTPException(
            status_code=400,
            detail="`seams` names no seam - pass `true` for every seam, "
            "or seam numbers from 1",
        )
    return starts, shot_names, wanted


def _select_tiles(path, name, ws, shape, crop_box, sub_tile_width, selectors):
    """The tiles the one selector asks for: `at` moments, a `count` contact
    sheet, or the `seams`. `selectors` is (at, count, seams, boundaries,
    names) as the route received them."""
    at, count, seams, boundaries, names = selectors
    if at:
        return frames_at(path, _moments_named(at), shape=shape, crop_box=crop_box)
    if count:
        return [
            contact_sheet(
                path, count, tile_width=sub_tile_width, shape=shape, crop_box=crop_box
            )
        ]
    starts, shot_names, wanted = _seams_requested(
        path, name, ws, seams, boundaries, names
    )
    return seam_tiles(
        path,
        starts,
        names=shot_names,
        tile_width=sub_tile_width,
        shape=shape,
        wanted=wanted,
        crop_box=crop_box,
    )


def _crop_rectangle(crop_box):
    """`crop_box` (x0, y0, x1, y1) as the `x,y,width,height` the caller wrote."""
    if not crop_box:
        return None
    return [
        crop_box[0],
        crop_box[1],
        crop_box[2] - crop_box[0],
        crop_box[3] - crop_box[1],
    ]


@router.get("/api/gallery/{name:path}/frames")
def gallery_frames(
    request: Request,
    name: str,
    at: Optional[str] = None,
    count: Optional[int] = None,
    seams: Optional[str] = None,
    boundaries: Optional[str] = None,
    names: Optional[str] = None,
    max_dimension: int = 512,
    crop: Optional[str] = None,
    max_total_bytes: Optional[int] = None,
    ws: Workspace = Depends(selected_workspace),
):
    """Frames of a video output or asset, as PNG tiles - the way an
    agent with no video content type sees what a run made (#193).
    Exactly one selector: `at` (a comma list of seconds or "frame:N"),
    `count` (an evenly spaced contact sheet, `frame_grid` without a
    workflow), or `seams` ("true", or a comma list of 1-based seam
    numbers) for the last frame before and first frame after each
    boundary, side by side. `boundaries` is the comma list of frame
    indexes each shot after the first starts at, and `names` the
    shots' names. Without `boundaries`, an output's seams are the shots
    its run's manifest recorded for it (a `concat_videos`,
    `dissolve_videos` or chained step), named as recorded unless `names`
    is given; a linked asset (`keep_output(shared=true)`) uses the same
    shots `get_gallery_metadata`'s `media.shots` reports for it, from the
    sidecar manifest kept beside it. A file with none recorded still
    needs `boundaries`.
    Tiles are downscaled to `max_dimension` on their longest side.
    `crop` is `x,y,width,height` in the video's own source pixels
    (`video_shape`'s `width`/`height`) - resolved once and cut from
    every sampled frame before any stamping, fitting or composing, so
    it names the same region whatever `max_dimension` downscales the
    result to. `max_total_bytes` is a budget on the tiles' summed base64
    size: over it, every tile shrinks to one shared size (never below
    FRAME_MIN_DIMENSION) rather than any being dropped, and
    `downscaled_to` says the side they came out at (null when nothing
    had to shrink)."""
    state = request.app.state
    name = strip_output_prefix(name)
    if is_asset_reference(name):
        path = asset_file(state, name, ws)
    else:
        path = resolve_output_file(state, name, ws.outputs)
    if MEDIA_KINDS.get(os.path.splitext(path)[1].lower()) != "video":
        raise HTTPException(status_code=404, detail=f"{name} is not a video")

    _require_one_selector(at, count, seams)
    # A floor on each *sub-tile* of a composite (contact sheet / seam
    # pair) - a caller asking for a small max_dimension still gets a
    # legible grid, which is then fit to max_dimension as a whole below.
    sub_tile_width = max(FRAME_MIN_DIMENSION, int(max_dimension))
    limit = max(1, int(max_dimension))

    try:
        # Computed once and threaded through every selector: each of
        # frames_at/contact_sheet/seam_tiles would otherwise call
        # video_shape itself, opening the container (and, lacking a
        # header frame count, decoding it whole to count) a second time
        # just to answer the same frame_count/fps/width/height (#193).
        shape = video_shape(path)
        crop_box = (
            resolve_crop_box(
                [c.strip() for c in crop.split(",")], shape["width"], shape["height"]
            )
            if crop
            else None
        )
        tiles = _select_tiles(
            path,
            name,
            ws,
            shape,
            crop_box,
            sub_tile_width,
            (at, count, seams, boundaries, names),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    images = [fit_longest(tile["image"], limit) for tile in tiles]
    downscaled_to = None
    if max_total_bytes is not None:
        images, downscaled_to = fit_tiles_within_budget(
            images, limit, max_total_bytes, floor=FRAME_MIN_DIMENSION
        )
    return {
        "name": name,
        **shape,
        "tiles": [_encoded_tile(tile, image) for tile, image in zip(tiles, images)],
        "crop": _crop_rectangle(crop_box),
        "downscaled_to": downscaled_to,
    }


def _encoded_tile(tile, image):
    """A tile as the frames answer carries it: PNG, base64, and the size
    `image` - the tile's picture, already fitted - came out at."""
    encoded = {key: value for key, value in tile.items() if key != "image"}
    encoded.update(
        {
            "data": base64.b64encode(png_bytes(image)).decode("ascii"),
            "mime_type": "image/png",
            "width": image.width,
            "height": image.height,
        }
    )
    return encoded


class CompareRequest(BaseModel):
    names: list[str] = Field(
        description="2 to 8 outputs (or `asset:` references), one row each; "
        "up to 16 when all are stills, tiled in a near-square grid; "
        "1 is enough with `texture_bands`"
    )
    at: Optional[list[Union[float, str]]] = Field(
        None,
        description='1 to 8 moments - seconds, or "frame:N" - read at the same '
        "frame number in every output; default 4 evenly spaced frames",
    )
    crop: Optional[Union[list[int], list[list[int]]]] = Field(
        None,
        description="[x, y, width, height] in source pixels, the region shown "
        "and measured; or one box per name, shown only",
    )
    baseline: Optional[str] = Field(
        None,
        description="The output the others are measured against; default the first",
    )
    max_dimension: int = Field(384, description="Longest side of each grid cell")
    max_total_bytes: Optional[int] = Field(
        None, description="A budget on the grid's base64 size"
    )
    texture_bands: bool = Field(
        False,
        description="Add per-output RMS energy in the fine (2-8 px), mid "
        "(8-32) and coarse (32-128) wavelength bands of the measured region, "
        "on luma, R-G and B-G, plus each band's ratio to the baseline - a "
        "measurement, not a score. Needs one shared `crop` (or none: the "
        "full frame) of at least 16 px a side",
    )


def _compare_source(state, ws, name):
    """One output of a comparison, resolved and opened: a still decoded
    (413/422 as `open_bounded` refuses), a video's shape read."""
    name = strip_output_prefix(name)
    if is_asset_reference(name):
        path = asset_file(state, name, ws)
    else:
        path = resolve_output_file(state, name, ws.outputs)
    kind = MEDIA_KINDS.get(os.path.splitext(path)[1].lower())
    if kind == "image":
        return {"name": name, "kind": kind, "image": open_bounded(path, name)}
    if kind != "video":
        raise HTTPException(
            status_code=400, detail=f"{name} is not an image or a video"
        )
    try:
        shape = video_shape(path)
    except (av.FFmpegError, ValueError) as e:
        raise HTTPException(
            status_code=422, detail=f"{name} could not be decoded as a video: {e}"
        )
    if shape["width"] * shape["height"] > MAX_DECODE_PIXELS:
        raise HTTPException(
            status_code=413,
            detail=f"{name} is {shape['width']}x{shape['height']}, more than the "
            f"{MAX_DECODE_PIXELS:,} pixels a frame is decoded from",
        )
    return {"name": name, "kind": kind, "path": path, "shape": shape}


@router.post("/api/gallery/compare")
@NO_CHANGE("builds a download or a view; writes nothing a page lists")
def gallery_compare(
    request: Request, body: CompareRequest, ws: Workspace = Depends(selected_workspace)
):
    """Two to eight outputs side by side at the same moments, and how far
    each is from a baseline (#871): one grid, a row per output and a
    column per moment, plus PSNR, SSIM and mean absolute difference per
    non-baseline output at source resolution. Moments resolve to one
    frame index against the baseline (or the first video) and every
    output is read at that frame; one past an output's end is a blank
    cell. A single `crop` is the region shown and measured; one box per
    name is shown only, and the metrics stay on the full frame. Outputs
    of different sizes get no metrics, and say why. Stills join a video
    comparison as the same image in every column; a set of stills only
    takes up to 16 and tiles `ceil(sqrt(n))` across, each `rows` entry
    giving its tile's `position` (#2080). `max_total_bytes`
    shrinks the whole grid, and `downscaled_to` says to what.
    `texture_bands` (#1152) adds each output's band energy per moment,
    the baseline's included, and its ratio to the baseline's."""
    try:
        baseline_row, crop_mode = media_compare.check_request(
            body.names, body.at, body.crop, body.baseline, body.texture_bands
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    state = request.app.state
    sources = [_compare_source(state, ws, name) for name in body.names]
    limit = max(1, int(body.max_dimension))
    try:
        answer = media_compare.compare(
            sources,
            body.at,
            body.crop,
            baseline_row,
            crop_mode,
            limit,
            texture_bands=body.texture_bands,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except media_compare.UnreadableMedia as e:
        raise HTTPException(status_code=422, detail=str(e))

    grid = answer.pop("grid")
    downscaled_to = None
    if body.max_total_bytes is not None:
        # Each cell kept at least FRAME_MIN_DIMENSION on its longest side
        # however far the budget shrinks the grid: cells, not rows (#2080)
        cells = media_compare.cells_across(answer)
        longest = max(grid.size)
        (grid,), downscaled_to = fit_tiles_within_budget(
            [grid], longest, body.max_total_bytes, floor=FRAME_MIN_DIMENSION * cells
        )
        if downscaled_to is not None and max(grid.size) >= longest:
            # Already at the floor: shrinking further would not leave a
            # cell legible, so the grid goes over budget and says so
            downscaled_to = None
            answer["notes"].append(
                "over `max_total_bytes`: the grid is already as small as it "
                "can be and stay legible"
            )
    return {
        "image": {
            "data": base64.b64encode(png_bytes(grid)).decode("ascii"),
            "mime_type": "image/png",
            "width": grid.width,
            "height": grid.height,
        },
        "downscaled_to": downscaled_to,
        **answer,
    }


@router.get("/api/gallery/{name:path}/image")
@query_token_ok
def gallery_image(
    request: Request,
    name: str,
    max_dimension: int = 768,
    crop: Optional[str] = None,
    max_bytes: Optional[int] = None,
    format: Literal["auto", "png", "jpeg"] = "auto",
    ws: Workspace = Depends(selected_workspace),
):
    """An image output or asset sized for an inline answer: `crop`
    (`x,y,width,height` in the image's own pixels, clamped to it) first,
    then fitted to `max_dimension` on its longest side, then - with
    `max_bytes`, a budget on the base64 size - halved until it fits. The
    format follows the source (JPEG stays JPEG, anything else is PNG)
    unless `format` names one. Headers say what came back:
    X-DW-Original-Size, X-DW-Returned-Size, and when they apply
    X-DW-Crop and X-DW-Downscaled-To (the budget shrank it)."""
    state = request.app.state
    name = strip_output_prefix(name)
    if is_asset_reference(name):
        path = asset_file(state, name, ws)
    else:
        path = resolve_output_file(state, name, ws.outputs)
    if MEDIA_KINDS.get(os.path.splitext(path)[1].lower()) != "image":
        raise HTTPException(status_code=404, detail=f"{name} is not an image")
    image = open_bounded(path, name)
    original = image.size
    headers = {"X-DW-Original-Size": f"{original[0]},{original[1]}"}
    if crop:
        try:
            box = resolve_crop_box([c.strip() for c in crop.split(",")], *original)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        image = image.crop(box)
        headers["X-DW-Crop"] = _crop_header(box)
    fmt = (
        format.upper()
        if format != "auto"
        else (
            "JPEG"
            if image.format == "JPEG" or path.lower().endswith((".jpg", ".jpeg"))
            else "PNG"
        )
    )
    limit = max(1, int(max_dimension))
    fitted_size = fit_longest(image, limit).size
    data, sized = encode_within_budget(
        image, limit, fmt, max_bytes, floor=FRAME_MIN_DIMENSION
    )
    if sized.size != fitted_size:
        headers["X-DW-Downscaled-To"] = str(max(sized.size))
    headers["X-DW-Returned-Size"] = f"{sized.width},{sized.height}"
    return Response(
        content=data,
        media_type="image/jpeg" if fmt == "JPEG" else "image/png",
        headers=headers,
    )


def _crop_header(box):
    left, upper, right, lower = box
    return f"{left},{upper},{right - left},{lower - upper}"


@router.get("/api/gallery/{name:path}/thumbnail")
@query_token_ok
def gallery_thumbnail(
    name: str, request: Request, ws: Workspace = Depends(selected_workspace)
):
    """A small JPEG rendition of an image output, or of a video's first
    frame, for the grid - the full file is only fetched for the
    detail/lightbox view, so a grid of clips never opens one stream per
    tile. Generated on demand rather than cached to disk, so it never grows
    the output directory the gallery itself scans. An 'asset:' name gets
    the same rendition of an asset, for the editors' asset pickers."""
    if is_asset_reference(name):
        path = asset_file(request.app.state, name, ws)
    else:
        path = resolve_output_file(request.app.state, name, ws.outputs)
    kind = MEDIA_KINDS.get(os.path.splitext(path)[1].lower())
    if kind not in ("image", "video"):
        raise HTTPException(
            status_code=404,
            detail="Thumbnails are only generated for images and videos",
        )
    # The file's mtime and size are the validator: the grid re-requests
    # every visible thumbnail on each visit, and a 304 skips the
    # decode/resize/encode; a rerun that overwrites the file changes it
    stat = os.stat(path)
    etag = f'"{stat.st_mtime_ns:x}-{stat.st_size:x}"'
    cache_headers = {"ETag": etag, "Cache-Control": "private, no-cache"}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=cache_headers)
    try:
        if kind == "video":
            buffer = _thumbnail_jpeg(first_frame(path))
        else:
            buffer = _image_thumbnail(path, name)
    except Image.DecompressionBombError as e:
        # Pillow's own refusal, on open, of a header past twice its limit
        raise HTTPException(status_code=413, detail=str(e))
    except (OSError, ValueError, av.FFmpegError) as e:
        # what PIL or PyAV raise for an unreadable or corrupt file
        raise HTTPException(
            status_code=500, detail=f"Could not generate thumbnail: {e}"
        )
    return Response(
        content=buffer.getvalue(), media_type="image/jpeg", headers=cache_headers
    )


def _image_thumbnail(path, name):
    with Image.open(path) as image:
        if image.width * image.height > MAX_DECODE_PIXELS:
            raise HTTPException(
                status_code=413,
                detail=f"{name} is {image.width}x{image.height}, more "
                f"than the {MAX_DECODE_PIXELS:,} pixels a thumbnail "
                "is decoded from",
            )
        # shrink first (JPEGs decode at reduced size via draft), then
        # convert - converting a full-resolution image only to discard
        # most of it is the expensive order
        image.draft("RGB", (GALLERY_THUMBNAIL_MAX_DIM, GALLERY_THUMBNAIL_MAX_DIM))
        return _thumbnail_jpeg(image)


def _thumbnail_jpeg(image):
    image.thumbnail((GALLERY_THUMBNAIL_MAX_DIM, GALLERY_THUMBNAIL_MAX_DIM))
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=80)
    return buffer


@router.get("/api/gallery/{name:path}/download")
@query_token_ok
def download_output(
    request: Request, name: str, ws: Workspace = Depends(selected_workspace)
):
    """Serve one output file as a forced download rather than an inline view."""
    path = resolve_output_file(request.app.state, name, ws.outputs)
    return FileResponse(path, filename=os.path.basename(name))
