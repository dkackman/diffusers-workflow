"""Score the tile seams a spandrel upscale leaves (#2245, stage #2258).

    python upscale_seams.py stills --portrait P --text T --web W --out DIR
    python upscale_seams.py score --name N --still S --out DIR MODEL=FILE [MODEL=FILE ...]

Numpy and Pillow only: it reads PNGs and never loads a model. README.md holds
what the numbers mean.
"""

import argparse
import json
import pathlib

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = (1536, 1024)
TILE, OVERLAP = 512, 32

# Where each still is cut from its source, in source pixels. The web photo's
# offsets are not multiples of 8, so no seam falls on a JPEG block edge.
CUTS = {"portrait": (256, 400), "text": (600, 0), "web": (203, 251)}

# An ordinary line is at least this many input pixels from every seam.
MARGIN = 8
# A seam's neighbourhood, for the local ratio: input pixels to either side.
NEAR = 48
# Floor on a p99 when seams are ranked, so a picture whose ordinary lines are
# all but flat doesn't rank on a division by nothing.
RANK_FLOOR = 0.1

CROP = 640  # output pixels
MEASURES = ("signed", "absolute")


# --- tile geometry -------------------------------------------------------


def tile_spans(length, tile=TILE, overlap=OVERLAP):
    """[start, end) of each tile along one axis, by the rule in
    `_tiled_inference` (dw/tasks/upscale.py): the last tile is pushed back to
    the picture's edge, so spans are not evenly spaced."""
    last = max(0, length - tile)
    starts = sorted({min(p, last) for p in range(0, length, tile - overlap)})
    return [(s, min(s + tile, length)) for s in starts]


def seam_lines(length, tile=TILE, overlap=OVERLAP):
    """Where a tile starts or ends inside the picture. Line p lies between
    pixels p-1 and p."""
    edges = {edge for span in tile_spans(length, tile, overlap) for edge in span}
    return sorted(edges - {0, length})


def segments(width, height, tile=TILE, overlap=OVERLAP):
    """Every seam cut where the other axis's seams cross it:
    (axis, line, from, to) in input pixels. Axis "x" is a vertical line."""
    xs = seam_lines(width, tile, overlap)
    ys = seam_lines(height, tile, overlap)
    out = []
    for axis, lines, crossings, length in (("x", xs, ys, height), ("y", ys, xs, width)):
        cuts = [0, *crossings, length]
        out += [(axis, p, a, b) for p in lines for a, b in zip(cuts, cuts[1:])]
    return out


# --- scoring -------------------------------------------------------------


def luma(image):
    """Rec. 601 brightness, 0-255, unrounded."""
    return np.asarray(image.convert("RGB"), dtype=np.float32) @ np.array(
        [0.299, 0.587, 0.114], dtype=np.float32
    )


def score(bright, size, tile=TILE, overlap=OVERLAP):
    """One row per seam segment of an upscaled picture. `bright` is its luma,
    `size` the input still's (width, height)."""
    width, height = size
    scale = bright.shape[1] // width
    if bright.shape != (height * scale, width * scale):
        raise ValueError(f"output {bright.shape[::-1]} is no whole multiple of {size}")

    # jumps[axis][i] is the jump across line i+1 (input px), for every line
    # that falls on an input pixel's edge. Seams only fall there, and an
    # upscaler's own pixel grid makes those lines unlike the ones between.
    jumps, ordinary = {}, {}
    for axis, picture, length in (("x", bright.T, width), ("y", bright, height)):
        at = np.arange(1, length) * scale
        jumps[axis] = picture[at].astype(np.float64) - picture[at - 1]
        seams = np.array(seam_lines(length, tile, overlap), dtype=int)
        distance = np.abs(np.arange(1, length)[:, None] - seams[None]).min(
            axis=1, initial=length
        )
        ordinary[axis] = distance >= MARGIN

    baselines, rows = {}, []
    for axis, line, start, end in segments(width, height, tile, overlap):
        key = (axis, start, end)
        if key not in baselines:
            across = jumps[axis][:, start * scale : end * scale]
            baselines[key] = (across.mean(axis=1), np.abs(across).mean(axis=1))
        signed_all, absolute_all = baselines[key]
        row = {"axis": axis, "line": line, "from": start, "to": end}
        near = ordinary[axis].copy()
        near[: max(0, line - 1 - NEAR)] = False
        near[line + NEAR :] = False
        for name, values in (("signed", signed_all), ("absolute", absolute_all)):
            value = values[line - 1]
            others = np.abs(values[ordinary[axis]])
            p99 = np.percentile(others, 99)
            median = np.median(np.abs(values[near]))
            row[name] = {
                "step": round(float(value), 3),
                "p99": round(float(p99), 3),
                "percentile": round(float((others < abs(value)).mean() * 100), 1),
                "near_median": round(float(median), 3),
                # float dust must not lift a tie over the line
                "measured": bool(abs(value) > p99 + 1e-4),
            }
        rows.append(row)
    return rows


def where(row):
    other = "y" if row["axis"] == "x" else "x"
    return f"{row['axis']}={row['line']}, {other} {row['from']}-{row['to']}"


def mark_content(rows, control):
    """Mark each measure whose line already stands out in the still itself:
    an edge in the picture that happens to lie on the seam. `control` is the
    score of the still resized, with no tiles and no model."""
    for row, own in zip(rows, control, strict=True):
        for name in MEASURES:
            row[name]["still_step"] = own[name]["step"]
            row[name]["content"] = own[name]["measured"]


def strongest(rows, measures=MEASURES):
    """The segment furthest above its ordinary lines, content aside."""

    def strength(row):
        return max(
            -1.0
            if row[m].get("content")
            else abs(row[m]["step"]) / max(row[m]["p99"], RANK_FLOOR)
            for m in measures
        )

    return max(rows, key=strength)


def summary(name, model, rows):
    """One markdown table row; README.md has the header."""
    cells = [name, model]
    for measure in MEASURES:
        hits = [r[measure] for r in rows if r[measure]["measured"]]
        content = sum(h["content"] for h in hits)
        top = strongest(rows, [measure])
        cell = top[measure]
        cells += [
            f"{len(hits) - content}" + (f" (+{content} content)" if content else ""),
            f"{cell['step']:.2f} at {where(top)}",
            f"{cell['p99']:.2f}",
            f"{cell['percentile']:.1f}",
            f"{cell['still_step']:.2f}",
        ]
    return "| " + " | ".join(cells) + " |"


# --- stills and sheets ---------------------------------------------------


def gradient(size=SIZE):
    """A sky-like ramp, light at the horizon, leaning a little sideways so its
    8-bit bands don't run along the seams."""
    width, height = size
    y, x = np.mgrid[0:height, 0:width]
    t = ((y / height + 0.2 * x / width) / 1.2)[..., None]
    top, bottom = np.array([70.0, 120.0, 190.0]), np.array([205.0, 220.0, 240.0])
    return Image.fromarray(np.rint(top + (bottom - top) * t).astype(np.uint8))


def cut(image, corner, size=SIZE):
    box = (*corner, corner[0] + size[0], corner[1] + size[1])
    if box[2] > image.width or box[3] > image.height:
        raise ValueError(f"cut {box} runs outside a {image.size} source")
    return image.convert("RGB").crop(box)


def crop_box(center, size):
    """A CROP square around `center`, kept inside a picture of `size`."""
    corner = [min(max(0, c - CROP // 2), s - CROP) for c, s in zip(center, size)]
    return (*corner, corner[0] + CROP, corner[1] + CROP)


def places(scored, size, scale):
    """What a sheet shows: each model's strongest segment (once, if they
    agree) and the first tile crossing. {box: label}, output pixels."""
    full = (size[0] * scale, size[1] * scale)
    out = {}
    for model, rows in scored.items():
        top = strongest(rows)
        middle = (top["from"] + top["to"]) / 2
        center = (top["line"], middle) if top["axis"] == "x" else (middle, top["line"])
        box = crop_box([round(c * scale) for c in center], full)
        label = f"strongest for {model}: {where(top)}"
        out[box] = f"{out[box]}; {label}" if box in out else label
    start = [seam_lines(length)[0] + OVERLAP // 2 for length in size]
    out.setdefault(crop_box([c * scale for c in start], full), "tile crossing")
    return out


def sheet(name, outputs, scored, size, scale):
    """Both models at 100%, one row per place, seams ticked in the margins."""
    gap, head = 28, 30
    shown = places(scored, size, scale)
    cell_w, cell_h = CROP + 2 * gap, CROP + 2 * gap + head
    canvas = Image.new("RGB", (cell_w * len(outputs), cell_h * len(shown)), "white")
    draw, font = ImageDraw.Draw(canvas), ImageFont.load_default(15)
    for r, (box, label) in enumerate(shown.items()):
        for c, (model, image) in enumerate(outputs.items()):
            left, top = c * cell_w + gap, r * cell_h + head + gap
            text = f"{name} / {model}  output px {box}\n{label}"
            draw.multiline_text((left, r * cell_h + 4), text, "black", font=font)
            canvas.paste(image.crop(box), (left, top))
            right, bottom = left + CROP, top + CROP
            for line in seam_lines(size[0]):
                x = left + line * scale - box[0]
                if left <= x <= right:
                    draw.line((x, top - 12, x, top - 2), "red")
                    draw.line((x, bottom + 1, x, bottom + 11), "red")
            for line in seam_lines(size[1]):
                y = top + line * scale - box[1]
                if top <= y <= bottom:
                    draw.line((left - 12, y, left - 2, y), "red")
                    draw.line((right + 1, y, right + 11, y), "red")
    return canvas, shown


# --- commands ------------------------------------------------------------


def run_stills(args):
    args.out.mkdir(parents=True, exist_ok=True)
    gradient().save(args.out / "gradient.png")
    for name, corner in CUTS.items():
        with Image.open(getattr(args, name)) as source:
            cut(source, corner).save(args.out / f"{name}.png")


def run_score(args):
    args.out.mkdir(parents=True, exist_ok=True)
    with Image.open(args.still) as still:
        size = still.size
        still = still.convert("RGB")
    outputs = {}
    for pair in args.outputs:
        model, path = pair.split("=", 1)
        outputs[model] = Image.open(path).convert("RGB")
    scored = {model: score(luma(image), size) for model, image in outputs.items()}
    scale = next(iter(outputs.values())).width // size[0]
    big = still.resize((size[0] * scale, size[1] * scale), Image.Resampling.BICUBIC)
    control = score(luma(big), size)
    for rows in scored.values():
        mark_content(rows, control)
    canvas, shown = sheet(args.name, outputs, scored, size, scale)
    canvas.save(args.out / f"{args.name}-sheet.png")
    result = {
        "still": args.name,
        "crops": [{"box": box, "shows": label} for box, label in shown.items()],
        "models": scored,
    }
    (args.out / f"{args.name}.json").write_text(json.dumps(result))
    for model, rows in scored.items():
        print(summary(args.name, model, rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(required=True)
    stills = commands.add_parser("stills")
    for name in CUTS:
        stills.add_argument(f"--{name}", type=pathlib.Path, required=True)
    stills.set_defaults(run=run_stills)
    scorer = commands.add_parser("score")
    scorer.add_argument("--name", required=True)
    scorer.add_argument("--still", type=pathlib.Path, required=True)
    scorer.add_argument("outputs", nargs="+", metavar="MODEL=FILE")
    scorer.set_defaults(run=run_score)
    for command in (stills, scorer):
        command.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
