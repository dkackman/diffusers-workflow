"""`GET /api/gallery/{name:path}/spectrogram`: one output's or asset's
soundtrack drawn as a picture.

The drawing, its bound and its refusals are `dw.media_spectrogram`'s; this
resolves the name as `/audio` does and puts what the picture shows in headers.
"""

import os
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response

from ...assets import is_asset_reference
from ...media import NoSoundtrack
from ...media_spectrogram import soundtrack_spectrogram
from ...workspace import Workspace
from ..changes import ChangeRoute
from ..deps import selected_workspace
from ..outputs import (
    MEDIA_KINDS,
    asset_file,
    resolve_output_file,
    strip_output_prefix,
)

router = APIRouter(route_class=ChangeRoute)


@router.get("/api/gallery/{name:path}/spectrogram", response_class=Response)
def gallery_spectrogram(
    request: Request,
    name: str,
    start: Optional[float] = None,
    duration: Optional[float] = None,
    ws: Workspace = Depends(selected_workspace),
):
    """The soundtrack of an output or asset drawn as a spectrogram, as PNG:
    seconds of the original track across, frequency up on a log scale, level
    as colour on a range that is the same for every picture. `start` and
    `duration` (seconds) zoom in; `duration` left out runs to the end, and a
    span over 300 seconds is refused.

    The span shown is in `X-DW-Excerpt-Start` and `X-DW-Excerpt-Duration`, on
    a whole track too, beside the track's `X-DW-Duration` (omitted when the
    file states no length). `X-DW-Frequency-Hz` and `X-DW-Level-Db` carry the
    two axes' low and high ends, comma-separated, `X-DW-Channels` how many
    channels were combined, and `X-DW-Silent` whether the span holds no
    signal."""
    name = strip_output_prefix(name)
    if is_asset_reference(name):
        path = asset_file(request.app.state, name, ws)
    else:
        path = resolve_output_file(request.app.state, name, ws.outputs)
    if MEDIA_KINDS.get(os.path.splitext(path)[1].lower()) not in ("audio", "video"):
        raise HTTPException(status_code=404, detail=f"{name} carries no soundtrack")
    try:
        data, info = soundtrack_spectrogram(path, start=start, duration=duration)
    except NoSoundtrack:
        raise HTTPException(status_code=404, detail=f"{name} carries no soundtrack")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    headers = {
        "X-DW-Excerpt-Start": str(info["start"]),
        "X-DW-Excerpt-Duration": str(round(info["duration_seconds"], 6)),
        "X-DW-Frequency-Hz": f"{info['low_hz']:g},{info['high_hz']:g}",
        "X-DW-Level-Db": f"{info['db_floor']:g},{info['db_ceiling']:g}",
        "X-DW-Channels": str(info["channels"]),
        "X-DW-Silent": "true" if info["silent"] else "false",
    }
    if info["of_seconds"] is not None:
        headers["X-DW-Duration"] = str(round(info["of_seconds"], 6))
    return Response(content=data, media_type="image/png", headers=headers)
