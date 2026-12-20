"""Two to eight outputs side by side at the same moments, with how far each
is from a baseline - the read-only `compare_outputs` (#871). One grid (a
row per output, a column per moment) and, per non-baseline output, PSNR,
SSIM and mean absolute difference against the baseline at source
resolution.

A set of stills only (#2080) takes up to 16 names and is laid out as a
near-square grid instead: `ceil(sqrt(n))` columns in input order, each
tile labelled with its row/column position and its name. Any video in the
set keeps the 8-name cap and the row-per-output layout.

Metrics always compare the same pixels: one shared crop is the region they
cover, and anything else - no crop, or one crop per output, which only
changes what each row *shows* - leaves them on the full frame. Outputs
whose frames differ in size get no number, and say why: a resize to force
one would itself be a difference. A moment past an output's end is a
blank cell, and says so.

The server process runs this per request, like `media_frames`: the
baseline's frames are held at source size for the whole call, every other
output's only while its own row is measured and fitted to tiles.
"""

import math
import os

import numpy
from PIL import Image, ImageDraw, ImageFont

from . import media, references
from . import texture_bands as bands
from .media_frames import compose_grid, evenly_spaced_indices, moment_index, parse_crop

MAX_COMPARE_NAMES = 8
MAX_COMPARE_STILLS = 16
MAX_COMPARE_MOMENTS = 8
DEFAULT_MOMENT_COUNT = 4

FULL_FRAME = "full frame"
PER_OUTPUT_CROPS = "full frame (per-output crops are display only)"


class UnreadableMedia(Exception):
    """A file that resolved but whose frames could not be decoded - the
    route answers 422, the file's problem rather than the caller's."""


def psnr(a, b):
    """Peak signal-to-noise ratio of two uint8 arrays in dB, `math.inf`
    when they are identical."""
    difference = a.astype(numpy.float64) - b.astype(numpy.float64)
    mse = float(numpy.mean(difference * difference))
    if mse == 0.0:
        return math.inf
    return 10.0 * math.log10(255.0 * 255.0 / mse)


def ssim(a, b):
    """Structural similarity of two uint8 RGB arrays, on their luma, with
    the usual 11x11 Gaussian window (sigma 1.5) - 1.0 when identical."""
    import cv2

    x = _luma(a)
    y = _luma(b)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    def blur(image):
        return cv2.GaussianBlur(image, (11, 11), 1.5)

    mu_x = blur(x)
    mu_y = blur(y)
    var_x = blur(x * x) - mu_x * mu_x
    var_y = blur(y * y) - mu_y * mu_y
    covariance = blur(x * y) - mu_x * mu_y
    numerator = (2 * mu_x * mu_y + c1) * (2 * covariance + c2)
    denominator = (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2)
    return float(numpy.mean(numerator / denominator))


def mean_abs_diff(a, b):
    """Mean absolute difference of two uint8 arrays, on the 0-255 scale."""
    return float(numpy.mean(numpy.abs(a.astype(numpy.int16) - b.astype(numpy.int16))))


def _luma(rgb):
    # ITU-R 601, the weights Pillow's "L" conversion uses
    rgb = rgb.astype(numpy.float64)
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def check_request(names, at, crop, baseline, texture_bands=False):
    """Refuse a request by its shape before anything is resolved or
    decoded: name and moment counts, the baseline, the crop's form.
    Returns (the baseline's row, crop mode: None, "shared" or "each").

    With `texture_bands` one name is enough (one chain's moments against
    each other), the crop must be one shared box, and that box must hold
    the fine band (#1152)."""
    fewest = 1 if texture_bands else 2
    if not isinstance(names, list) or not fewest <= len(names) <= MAX_COMPARE_STILLS:
        count = len(names) if isinstance(names, list) else 0
        if count == 1:
            raise ValueError(
                "`names` holds 1 output; compare takes 2 to "
                f"{MAX_COMPARE_NAMES} (or 1 with `texture_bands`)"
            )
        raise ValueError(
            f"`names` holds {count} outputs; compare takes {fewest} to "
            f"{MAX_COMPARE_STILLS} when every one is a still image, "
            f"{fewest} to {MAX_COMPARE_NAMES} when any is a video"
        )
    if at is not None and not 1 <= len(at) <= MAX_COMPARE_MOMENTS:
        raise ValueError(
            f"`at` names {len(at)} moments; compare takes 1 to {MAX_COMPARE_MOMENTS}"
        )
    if baseline is None:
        row = 0
    elif baseline in names:
        row = names.index(baseline)
    else:
        raise ValueError(f"baseline {baseline!r} is not one of `names`")
    if crop is None:
        return row, None
    if crop and all(isinstance(box, (list, tuple)) for box in crop):
        if texture_bands:
            raise ValueError(
                "texture bands need one shared box: give `crop` as one "
                "[x, y, width, height] for every output, not one per name"
            )
        if len(crop) != len(names):
            raise ValueError(
                f"`crop` gives {len(crop)} boxes for {len(names)} names - give "
                "one [x, y, width, height] for every output, or one box for all"
            )
        return row, "each"
    if texture_bands:
        _, _, width, height = parse_crop(crop)
        if min(width, height) < bands.MIN_SIDE:
            raise ValueError(
                f"crop {width}x{height} is too small for the 2-8 px band: "
                f"texture bands need at least {bands.MIN_SIDE} px a side"
            )
    return row, "shared"


def check_kinds(sources):
    """Refuse a set holding a video past MAX_COMPARE_NAMES, once the sources
    are resolved and their kinds known: a video set is a row per output,
    and only a set of stills tiles past 8 (#2080)."""
    videos = [source["name"] for source in sources if source["kind"] == "video"]
    if videos and len(sources) > MAX_COMPARE_NAMES:
        raise ValueError(
            f"`names` holds {len(sources)} outputs and {videos[0]} is a video; "
            f"compare takes at most {MAX_COMPARE_NAMES} when any output is a "
            "video, since each one is a row with a column per moment (up to "
            f"{MAX_COMPARE_STILLS} only when every output is a still image)"
        )


def still_layout(count):
    """(columns, rows) of the near-square grid `count` stills tile into:
    `ceil(sqrt(count))` columns, filled in input order."""
    columns = math.ceil(math.sqrt(count))
    return columns, math.ceil(count / columns)


def cells_across(answer):
    """The most cells the grid lays along either side - what the budget's
    floor multiplies: a still's tile position, else a row per output and
    a column per moment."""
    positions = [row["position"] for row in answer["rows"] if "position" in row]
    if positions:
        return max(
            max(position["row"] for position in positions),
            max(position["column"] for position in positions),
        )
    return max(len(answer["rows"]), len(answer["columns"]))


def crop_box(crop, width, height, name):
    """`[x, y, w, h]` as Pillow's (left, upper, right, lower), refused unless
    it lies wholly inside this output's `width` x `height` frame - a box
    clamped differently per output would measure different regions."""
    x, y, w, h = parse_crop(crop)
    if x + w > width or y + h > height:
        raise ValueError(
            f"crop {[x, y, w, h]} is out of bounds for {name}, which is "
            f"{width}x{height}"
        )
    return (x, y, x + w, y + h)


def resolve_moments(at, reference, shortest):
    """The frame index each moment names, as [(moment, frame)]. Seconds
    convert at the reference video's fps (the baseline's, or the first
    video's), and a negative moment is refused rather than counted back
    from an end; every output is then read at that same frame number.
    Without `at`, 4 evenly spaced frames of the shortest video."""
    if at is None:
        return [
            (f"frame:{index}", index)
            for index in evenly_spaced_indices(shortest, DEFAULT_MOMENT_COUNT)
        ]
    resolved = []
    for moment in at:
        resolved.append((moment, moment_index(moment, reference, from_end=False)))
    return resolved


def _place_boxes(sources, crop, crop_mode):
    """Each source's size and display/measure box: the shared crop on every
    one, one box per name, or none."""
    boxes = (
        [crop] * len(sources)
        if crop_mode == "shared"
        else list(crop)
        if crop_mode == "each"
        else [None] * len(sources)
    )
    for source, box in zip(sources, boxes):
        source["width"], source["height"] = _size(source)
        source["box"] = (
            None
            if box is None
            else crop_box(box, source["width"], source["height"], source["name"])
        )


def compare(
    sources, at, crop, baseline_row, crop_mode, max_dimension, texture_bands=False
):
    """The grid and metrics for `sources`, one dict per output in the
    caller's order: {name, kind, and for a still `image` (decoded, PIL),
    for a video `path` and `shape` (`video_shape`)}. Returns the answer's
    body without the encoded grid, plus the grid itself under "grid".

    `texture_bands` adds, per output per moment, the band energy of the
    measured region (`texture_bands.texture_bands`) - the baseline's too -
    and, off the baseline, each band's ratio to the baseline's: a
    `texture` list (one entry per output) and the same numbers on each
    metrics cell, under a `texture_bands` header naming the px ranges."""
    check_kinds(sources)
    _place_boxes(sources, crop, crop_mode)

    videos = [source for source in sources if source["kind"] == "video"]
    notes = []
    if videos:
        reference = (
            sources[baseline_row]
            if sources[baseline_row]["kind"] == "video"
            else videos[0]
        )
        shortest = min(video["shape"]["frame_count"] for video in videos)
        columns = resolve_moments(at, reference["shape"], shortest)
        if all(
            frame >= video["shape"]["frame_count"]
            for _, frame in columns
            for video in videos
        ):
            raise ValueError(
                f"every moment is past the end of every video (the shortest has "
                f"{shortest} frames)"
            )
    else:
        columns = [("still", 0)]
        if at is not None:
            notes.append("`at` ignored: every output is a still image")
    frames = [frame for _, frame in columns]

    metrics_region = (
        PER_OUTPUT_CROPS
        if crop_mode == "each"
        else f"crop {_rectangle(sources[0]['box'])}"
        if crop_mode == "shared"
        else FULL_FRAME
    )
    measure_box = sources[0]["box"] if crop_mode == "shared" else None

    baseline = sources[baseline_row]
    base_frames = _frames(baseline, frames)
    base_arrays = [
        None if frame is None else _measured(frame, measure_box)
        for frame in base_frames
    ]

    base_texture = (
        [None if array is None else bands.texture_bands(array) for array in base_arrays]
        if texture_bands
        else None
    )

    rows = []
    metrics = []
    texture = []
    for row, source in enumerate(sources):
        source_frames = base_frames if row == baseline_row else _frames(source, frames)
        entry = None
        if row != baseline_row:
            entry = _metrics_for(
                row, source, source_frames, baseline, base_arrays, measure_box
            )
            metrics.append(entry)
        if texture_bands:
            texture.append(
                _texture_for(
                    row,
                    source,
                    source_frames,
                    baseline,
                    base_texture,
                    measure_box,
                    row == baseline_row,
                    entry,
                )
            )
        rows.append(
            [
                None if frame is None else _cell(frame, source["box"], max_dimension)
                for frame in source_frames
            ]
        )
        del source_frames

    fps_values = {round(video["shape"]["fps"] or 0.0, 3) for video in videos}
    if videos:
        grid = _grid(rows, sources, baseline_row, frames, True)
    else:
        grid = _still_grid([row[0] for row in rows], sources, baseline_row)
    answer = {
        "grid": grid,
        "baseline": baseline["name"],
        "region": metrics_region,
        "fps_differs": len(fps_values) > 1,
        "columns": [
            {"moment": moment, "frame": frame if videos else None}
            for moment, frame in columns
        ],
        "rows": [_row_summary(source) for source in sources],
        "metrics": metrics,
        "notes": notes,
    }
    if not videos:
        columns_across, _ = still_layout(len(sources))
        for index, summary in enumerate(answer["rows"]):
            row, column = divmod(index, columns_across)
            summary["position"] = {"row": row + 1, "column": column + 1}
    if texture_bands:
        answer["texture_bands"] = {
            band: f"{shortest}-{longest} px"
            for band, (shortest, longest) in bands.BANDS.items()
        }
        answer["texture"] = texture
    return answer


def _size(source):
    if source["kind"] == "video":
        return source["shape"]["width"], source["shape"]["height"]
    return source["image"].size


def _frames(source, frames):
    """The source's frames at these indexes as RGB PIL images, None for a
    moment past its end. A still is the same image at every moment."""
    if source["kind"] == "image":
        image = source["image"].convert("RGB")
        return [image for _ in frames]
    total = source["shape"]["frame_count"]
    inside = [frame for frame in frames if frame < total]
    try:
        found = media.read_frames(source["path"], inside) if inside else {}
    except Exception as e:
        # PyAV's own errors, or read_frames' ValueError for a frame it
        # could not reach: either way the file, not the request
        raise UnreadableMedia(f"{source['name']} could not be decoded: {e}")
    return [found[frame].convert("RGB") if frame < total else None for frame in frames]


def _measured(image, box):
    return numpy.asarray(image.crop(box) if box else image)


def _metrics_for(row, source, source_frames, baseline, base_arrays, measure_box):
    entry = {"name": source["name"], "row": row, "reason": None, "cells": []}
    same_size = (source["width"], source["height"]) == (
        baseline["width"],
        baseline["height"],
    )
    if not same_size:
        entry["reason"] = (
            f"size differs from baseline: {source['width']}x{source['height']} "
            f"vs {baseline['width']}x{baseline['height']}"
        )
    for frame, base in zip(source_frames, base_arrays):
        cell = {"psnr_db": None, "ssim": None, "mean_abs_diff": None, "reason": None}
        if frame is None:
            cell["reason"] = f"past end ({source['shape']['frame_count']} frames)"
        elif base is None:
            cell["reason"] = (
                f"baseline past end ({baseline['shape']['frame_count']} frames)"
            )
        elif not same_size:
            cell["reason"] = entry["reason"]
        else:
            ours = _measured(frame, measure_box)
            value = psnr(ours, base)
            cell.update(
                psnr_db="identical" if math.isinf(value) else round(value, 2),
                ssim=round(ssim(ours, base), 4),
                mean_abs_diff=round(mean_abs_diff(ours, base), 3),
            )
        entry["cells"].append(cell)
    measured = [cell for cell in entry["cells"] if cell["ssim"] is not None]
    for key in ("psnr_db", "ssim", "mean_abs_diff"):
        entry[key] = _summary([cell[key] for cell in measured])
    if not measured and entry["reason"] is None:
        entry["reason"] = "no moment holds a frame of both this output and the baseline"
    return entry


def _texture_for(
    row, source, source_frames, baseline, base_texture, measure_box, is_baseline, entry
):
    """One output's band energy per moment, and off the baseline its ratio
    to the baseline's at the same moment; copied onto `entry`'s metrics
    cells too, so a cell holds every number for its moment."""
    texture = {
        "name": source["name"],
        "row": row,
        "baseline": is_baseline,
        "cells": [],
    }
    for index, frame in enumerate(source_frames):
        cell = {"texture": None, "reason": None}
        if not is_baseline:
            cell["texture_ratio"] = None
        if frame is None:
            cell["reason"] = f"past end ({source['shape']['frame_count']} frames)"
        else:
            measured = (
                base_texture[index]
                if is_baseline
                else bands.texture_bands(_measured(frame, measure_box))
            )
            cell["texture"] = measured
            if not is_baseline:
                base = base_texture[index]
                if base is None:
                    cell["reason"] = (
                        f"baseline past end ({baseline['shape']['frame_count']} "
                        "frames): no ratio"
                    )
                else:
                    cell["texture_ratio"] = bands.ratio(measured, base)
        texture["cells"].append(cell)
        if entry is not None:
            entry["cells"][index]["texture"] = cell["texture"]
            entry["cells"][index]["texture_ratio"] = cell["texture_ratio"]
    return texture


def _summary(values):
    """mean, min and max of one metric over the measured columns, None when
    none was measured. PSNR's "identical" columns are left out of the
    arithmetic (they are infinite) and counted; all identical is
    "identical" throughout."""
    if not values:
        return None
    finite = [value for value in values if value != "identical"]
    identical = len(values) - len(finite)
    if not finite:
        return {"mean": "identical", "min": "identical", "max": "identical"}
    summary = {
        "mean": round(sum(finite) / len(finite), 4),
        "min": min(finite),
        "max": "identical" if identical else max(finite),
    }
    if identical:
        summary["identical_columns"] = identical
    return summary


def _rectangle(box):
    return [box[0], box[1], box[2] - box[0], box[3] - box[1]]


def _row_summary(source):
    summary = {
        "name": source["name"],
        "kind": source["kind"],
        "width": source["width"],
        "height": source["height"],
        "crop": _rectangle(source["box"]) if source["box"] else None,
    }
    if source["kind"] == "video":
        summary["frame_count"] = source["shape"]["frame_count"]
        summary["fps"] = source["shape"]["fps"]
    return summary


def _cell(frame, box, max_dimension):
    """One grid cell: the frame cut to its row's box at source pixels, then
    fitted to `max_dimension` on its longest side - never enlarged."""
    image = frame.crop(box) if box else frame
    limit = max(1, int(max_dimension))
    longest = max(image.size)
    if longest > limit:
        scale = limit / longest
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            Image.LANCZOS,
        )
    return image.convert("RGB")


def short_name(name):
    """A row's label: an asset reference as given, an output as its run id
    and file (the workflow folder is the same across a comparison)."""
    if references.is_ref(references.ASSET, name):
        return name
    parts = name.replace(os.sep, "/").split("/")
    return "/".join(parts[-2:])


def _grid(rows, sources, baseline_row, frames, stamped):
    """Rows of cells, every cell letterboxed to the largest cell's size so
    rows of different aspect still line up in columns; each row under a
    band naming its output, each cell stamped with its frame number."""
    cells = [cell for row in rows for cell in row if cell is not None]
    width = max(cell.width for cell in cells)
    height = max(cell.height for cell in cells)
    font_size = max(10, min(width // 16, 20))
    font = _font(font_size)
    band = font_size + 8
    tiles = []
    for row, source in zip(rows, sources):
        for cell, frame in zip(row, frames):
            tile = Image.new("RGB", (width, height), (32, 32, 32))
            if cell is not None:
                tile.paste(
                    cell, ((width - cell.width) // 2, (height - cell.height) // 2)
                )
                if stamped:
                    _stamp(tile, f"frame {frame}", font)
            else:
                _stamp(tile, f"frame {frame}: past end", font)
            tiles.append(tile)
    body = compose_grid(tiles, len(frames))
    grid = Image.new("RGB", (body.width, body.height + band * len(rows)), (0, 0, 0))
    draw = ImageDraw.Draw(grid)
    for index, source in enumerate(sources):
        top = index * (height + band)
        label = f"{index + 1}. {short_name(source['name'])}"
        if index == baseline_row:
            label += "  (baseline)"
        draw.text((4, top + 4), label, font=font, fill="white")
        grid.paste(
            body.crop((0, index * height, body.width, (index + 1) * height)),
            (0, top + band),
        )
    return grid


def _still_grid(cells, sources, baseline_row):
    """Stills as a near-square grid (#2080): each tile its image letterboxed
    to the largest one's size, under a band naming its position (rNcM), its
    place in the input and its name, filled across then down."""
    width = max(cell.width for cell in cells)
    height = max(cell.height for cell in cells)
    font_size = max(10, min(width // 16, 20))
    font = _font(font_size)
    line = font_size + 4
    band = 2 * line + 4
    columns, _ = still_layout(len(cells))
    tiles = []
    for index, (cell, source) in enumerate(zip(cells, sources)):
        row, column = divmod(index, columns)
        tile = Image.new("RGB", (width, height + band), (0, 0, 0))
        tile.paste((32, 32, 32), (0, band, width, height + band))
        tile.paste(
            cell, ((width - cell.width) // 2, band + (height - cell.height) // 2)
        )
        head = f"r{row + 1}c{column + 1}  #{index + 1}"
        if index == baseline_row:
            head += "  (baseline)"
        draw = ImageDraw.Draw(tile)
        draw.text((4, 2), head, font=font, fill="white")
        name = _fitted_text(short_name(source["name"]), font, width - 8)
        draw.text((4, 2 + line), name, font=font, fill="white")
        tiles.append(tile)
    return compose_grid(tiles, columns)


def _fitted_text(text, font, width):
    """`text` cut from the left until it fits `width` px: a file's name is
    at its end, so that is the part kept."""
    if font.getlength(text) <= width:
        return text
    while len(text) > 1 and font.getlength("..." + text) > width:
        text = text[1:]
    return "..." + text


def _stamp(tile, text, font):
    ImageDraw.Draw(tile).text(
        (4, 4), text, font=font, fill="white", stroke_width=2, stroke_fill="black"
    )


def _font(size):
    try:
        return ImageFont.truetype("Arial", size)
    except (IOError, OSError):
        return ImageFont.load_default(size=size)
