"""#2013 stage P (#2029): the tiled native-resolution Klein edit probe.

Cuts a large still into overlapping 1024x1024 tiles for `recenter_crop`,
joins the edited tiles back with feathered weights, and scores the result
against a baseline. Run with `venv/bin/python scripts/probes/tiled_edit/
tiled_edit.py <command>`; the README in this folder gives the whole probe.

The tile rule and the feather are the engine's own (#1043): `tile_plan` /
`_axis_starts` from `dw.pipeline_processors.h3_rules` and `feather_weights`
from `dw.pipeline_processors.h3_tiles`, called at pixel scale (scale 1).
Nothing here is part of dw's surface.

Commands:
    plan <image>                          tile list (JSON) for the arm workflows
    grey <image> [-o OUT]                 greyscale copy (the colourise input)
    join <tiles_dir> <plan.json> <W> <H>  feathered join of the edited tiles
    score <joined> <baseline> --plan P    per-tile L*/hue, seam MAD, detail
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from dw.pipeline_processors.h3_rules import tile_plan
from dw.pipeline_processors.h3_tiles import feather_weights

TILE = 1024
OVERLAP = 192
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


# ----------------------------------------------------------------- plan


def tile_boxes(width, height, tile=TILE, overlap=OVERLAP):
    """The (x, y, side, side) square tiles covering width x height, row-major.
    A canvas whose short side is under `tile` gets tiles of the short side."""
    side = min(tile, width, height)
    return tile_plan(width, height, side, side, overlap)


def plan_entries(width, height, tile=TILE, overlap=OVERLAP):
    """One `recenter_crop` entry per tile: `{name, cx, cy, crop}`, where the
    window of `crop` x the short side centred on (cx, cy) is the tile exactly."""
    boxes = tile_boxes(width, height, tile, overlap)
    columns = sorted({x for x, _, _, _ in boxes})
    rows = sorted({y for _, y, _, _ in boxes})
    short = min(width, height)
    entries = []
    for x, y, side, _ in boxes:
        entries.append(
            {
                "name": f"r{rows.index(y)}c{columns.index(x)}",
                "cx": (x + side / 2) / width,
                "cy": (y + side / 2) / height,
                "crop": side / short,
            }
        )
    return entries


def entry_box(entry, width, height):
    """The (x, y, side, side) pixel box `recenter_crop` cuts for `entry` from a
    width x height image - the same arithmetic as `dw.tasks.image_utils`."""
    side = int(round(entry["crop"] * min(width, height)))
    left = int(round(entry["cx"] * width - side / 2))
    top = int(round(entry["cy"] * height - side / 2))
    return left, top, side, side


# ----------------------------------------------------------------- join


def find_tile(tiles_dir, name):
    """The image in `tiles_dir` for tile `name`: a file named `<name>.*`, or
    one whose name carries the for_each member `@<name>` (as
    `download_output` names `edit@r0c1-...png`)."""
    candidates = sorted(
        path
        for path in Path(tiles_dir).iterdir()
        if path.suffix.lower() in IMAGE_SUFFIXES
        and (path.stem == name or f"@{name}-" in path.name or f"@{name}." in path.name)
    )
    if len(candidates) != 1:
        raise SystemExit(
            f"tile {name}: expected one image in {tiles_dir}, found "
            f"{[p.name for p in candidates] or 'none'}"
        )
    return candidates[0]


def load_tile(path, side):
    """The tile as float32 RGB, `side` square; a tile the edit returned at
    another size is resized back (and said so on stderr)."""
    image = Image.open(path).convert("RGB")
    if image.size != (side, side):
        print(
            f"note: {path.name} is {image.size[0]}x{image.size[1]}, resized to "
            f"{side}x{side}",
            file=sys.stderr,
        )
        image = image.resize((side, side), Image.LANCZOS)
    return np.asarray(image, dtype=np.float32)


def join(tiles, boxes, width, height):
    """The width x height canvas from `tiles` (one HxWx3 array per box): each
    weighted by its linear 4-sided feather, summed, divided by the weights'
    sum - `h3_tiles.blend` at pixel scale."""
    total = np.zeros((height, width, 3), dtype=np.float64)
    weight_sum = np.zeros((height, width), dtype=np.float64)
    for box, pixels in zip(boxes, tiles):
        weights = feather_weights(boxes, box, scale=1).numpy().astype(np.float64)
        x, y, w, h = box
        total[y : y + h, x : x + w] += pixels * weights[:, :, None]
        weight_sum[y : y + h, x : x + w] += weights
    if (weight_sum <= 0).any():
        raise SystemExit("the tiles leave part of the canvas uncovered")
    return total / weight_sum[:, :, None]


def to_image(canvas):
    return Image.fromarray(np.clip(np.rint(canvas), 0, 255).astype(np.uint8))


# ----------------------------------------------------------------- score


def srgb_to_lab(rgb):
    """CIE L*a*b* (D65) of an HxWx3 sRGB array in 0-255."""
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    xyz = c @ matrix.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    lightness = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([lightness, a, b], axis=-1)


def mean_lightness_hue(lab):
    """Mean L*, and the circular mean hue in degrees: the angle of the mean
    (a*, b*) vector, so each pixel counts by its chroma and a grey pixel,
    whose hue is noise, counts for nothing. Also the mean chroma, which says
    how far that hue can be trusted."""
    a, b = lab[..., 1].mean(), lab[..., 2].mean()
    return (
        float(lab[..., 0].mean()),
        float(math.degrees(math.atan2(b, a)) % 360),
        float(np.hypot(lab[..., 1], lab[..., 2]).mean()),
    )


def hue_delta(hue, reference):
    """`hue - reference` wrapped to (-180, 180]."""
    delta = (hue - reference + 180) % 360 - 180
    return 180.0 if delta == -180 else delta


def laplacian_variance(rgb):
    """High-frequency energy: the variance of the 4-neighbour Laplacian of the
    image's luma (0-255)."""
    luma = rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    laplacian = (
        luma[:-2, 1:-1]
        + luma[2:, 1:-1]
        + luma[1:-1, :-2]
        + luma[1:-1, 2:]
        - 4 * luma[1:-1, 1:-1]
    )
    return float(laplacian.var())


def interior(boxes, box):
    """The part of `box` (x0, y0, x1, y1) no other tile overlaps: where its
    feather is 1."""
    weights = feather_weights(boxes, box, scale=1).numpy()
    rows = np.flatnonzero(weights.max(axis=1) >= 1.0)
    columns = np.flatnonzero(weights.max(axis=0) >= 1.0)
    x, y, _, _ = box
    return x + columns[0], y + rows[0], x + columns[-1] + 1, y + rows[-1] + 1


def seams(boxes, names):
    """Adjacent tile pairs (right and down neighbours) with their shared
    overlap (x0, y0, x1, y1) on the canvas."""
    pairs = []
    for i, (xi, yi, wi, hi) in enumerate(boxes):
        for j, (xj, yj, wj, hj) in enumerate(boxes):
            right = yj == yi and xj > xi and xj < xi + wi
            down = xj == xi and yj > yi and yj < yi + hi
            if not (right or down):
                continue
            # only the nearest neighbour on each side
            if right and any(yk == yi and xi < xk < xj for xk, yk, _, _ in boxes):
                continue
            if down and any(xk == xi and yi < yk < yj for xk, yk, _, _ in boxes):
                continue
            overlap = (
                max(xi, xj),
                max(yi, yj),
                min(xi + wi, xj + wj),
                min(yi + hi, yj + hj),
            )
            pairs.append((names[i], names[j], i, j, overlap))
    return pairs


def fit(image, size, label, notes):
    """`image` at `size`, stretched (LANCZOS) if it is not, noting it."""
    if image.size != size:
        notes.append(
            f"{label} {image.size[0]}x{image.size[1]} stretched to {size[0]}x{size[1]}"
        )
        image = image.resize(size, Image.LANCZOS)
    return np.asarray(image.convert("RGB"), dtype=np.float64)


def score(joined, baseline, entries, tiles_dir=None, detail_ref=None):
    """The probe's record for one joined arm against a baseline (A-stretched):
    per tile, interior mean L*/hue deltas and Laplacian detail of the joined
    arm, the baseline and `detail_ref` (D); per seam, the mean absolute
    difference (0-255 RGB) of the two tiles' edits over their overlap, before
    blending, when `tiles_dir` is given."""
    size = joined.size
    width, height = size
    notes = []
    joined_rgb = fit(joined, size, "joined", notes)
    baseline_rgb = fit(baseline, size, "baseline", notes)
    detail_rgb = fit(detail_ref, size, "detail_ref", notes) if detail_ref else None
    joined_lab, baseline_lab = srgb_to_lab(joined_rgb), srgb_to_lab(baseline_rgb)
    boxes = [entry_box(entry, width, height) for entry in entries]
    names = [entry["name"] for entry in entries]

    tiles = []
    for name, box in zip(names, boxes):
        x0, y0, x1, y1 = interior(boxes, box)
        region = (slice(y0, y1), slice(x0, x1))
        lightness, hue, chroma = mean_lightness_hue(joined_lab[region])
        base_lightness, base_hue, base_chroma = mean_lightness_hue(baseline_lab[region])
        row = {
            "name": name,
            "interior": [int(x0), int(y0), int(x1), int(y1)],
            "L": round(lightness, 2),
            "baseline_L": round(base_lightness, 2),
            "dL": round(lightness - base_lightness, 2),
            "hue": round(hue, 1),
            "baseline_hue": round(base_hue, 1),
            "dhue": round(hue_delta(hue, base_hue), 1),
            "chroma": round(chroma, 2),
            "baseline_chroma": round(base_chroma, 2),
            "detail": round(laplacian_variance(joined_rgb[region]), 2),
            "baseline_detail": round(laplacian_variance(baseline_rgb[region]), 2),
        }
        if detail_rgb is not None:
            row["detail_ref_detail"] = round(laplacian_variance(detail_rgb[region]), 2)
        tiles.append(row)

    record = {
        "size": [width, height],
        "notes": notes,
        "tiles": tiles,
        "max_abs_dL": max(abs(t["dL"]) for t in tiles),
        "max_abs_dhue": max(abs(t["dhue"]) for t in tiles),
        "detail": round(laplacian_variance(joined_rgb), 2),
        "baseline_detail": round(laplacian_variance(baseline_rgb), 2),
    }
    if detail_rgb is not None:
        record["detail_ref_detail"] = round(laplacian_variance(detail_rgb), 2)

    if tiles_dir:
        edits = [
            load_tile(find_tile(tiles_dir, name), box[2])
            for name, box in zip(names, boxes)
        ]
        record["seams"] = []
        for first, second, i, j, (x0, y0, x1, y1) in seams(boxes, names):
            a = edits[i][
                y0 - boxes[i][1] : y1 - boxes[i][1], x0 - boxes[i][0] : x1 - boxes[i][0]
            ]
            b = edits[j][
                y0 - boxes[j][1] : y1 - boxes[j][1], x0 - boxes[j][0] : x1 - boxes[j][0]
            ]
            record["seams"].append(
                {
                    "tiles": [first, second],
                    "overlap": [int(x0), int(y0), int(x1), int(y1)],
                    "mad": round(float(np.abs(a - b).mean()), 2),
                }
            )
        record["max_seam_mad"] = max((s["mad"] for s in record["seams"]), default=0.0)
    return record


# ----------------------------------------------------------------- CLI


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    plan_cmd = commands.add_parser("plan", help="print the tile list as JSON")
    plan_cmd.add_argument("image")
    plan_cmd.add_argument("--tile", type=int, default=TILE)
    plan_cmd.add_argument("--overlap", type=int, default=OVERLAP)

    grey_cmd = commands.add_parser("grey", help="write a greyscale copy")
    grey_cmd.add_argument("image")
    grey_cmd.add_argument("-o", "--output")

    join_cmd = commands.add_parser("join", help="feather-join edited tiles")
    join_cmd.add_argument("tiles_dir")
    join_cmd.add_argument("plan")
    join_cmd.add_argument("width", type=int)
    join_cmd.add_argument("height", type=int)
    join_cmd.add_argument("-o", "--output", default="joined.png")

    score_cmd = commands.add_parser("score", help="score a joined arm")
    score_cmd.add_argument("joined")
    score_cmd.add_argument("baseline", help="arm A's output (stretched to size)")
    score_cmd.add_argument("--plan", required=True)
    score_cmd.add_argument("--tiles", help="the arm's edited tiles, for seam MAD")
    score_cmd.add_argument("--detail-ref", help="arm D's output, for detail")

    args = parser.parse_args(argv)
    if args.command == "plan":
        with Image.open(args.image) as image:
            width, height = image.size
        print(
            json.dumps(plan_entries(width, height, args.tile, args.overlap), indent=2)
        )
    elif args.command == "grey":
        source = Path(args.image)
        output = args.output or str(source.with_name(f"{source.stem}-grey.png"))
        with Image.open(source) as image:
            image.convert("L").convert("RGB").save(output)
        print(output)
    elif args.command == "join":
        entries = json.loads(Path(args.plan).read_text())
        boxes = [entry_box(entry, args.width, args.height) for entry in entries]
        tiles = [
            load_tile(find_tile(args.tiles_dir, entry["name"]), box[2])
            for entry, box in zip(entries, boxes)
        ]
        to_image(join(tiles, boxes, args.width, args.height)).save(args.output)
        print(args.output)
    elif args.command == "score":
        entries = json.loads(Path(args.plan).read_text())
        detail_ref = Image.open(args.detail_ref) if args.detail_ref else None
        record = score(
            Image.open(args.joined),
            Image.open(args.baseline),
            entries,
            tiles_dir=args.tiles,
            detail_ref=detail_ref,
        )
        print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
