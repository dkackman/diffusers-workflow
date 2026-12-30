"""Outpaint probe scorer (#2024, feature #2012; tone step and shift #2336): CPU only.

Scores every arm's output against the pads `bench/outpaint_pad.py` wrote, and
draws one contact sheet. Per source it reads `<pads>/<source>.json` and
`<source>-source.png`; per source and arm, from `--outputs`,
`<source>--<arm>--raw.*` (the model's own output, any size) and
`<source>--<arm>--composite.*` (after `composite_masked` onto the canvas).

Per output:

1. **centre drift** - on the *raw* output, resized (Lanczos) to the canvas
   when it differs: mean abs difference (0-255) and PSNR against the source
   inside the box, inset `INSET` px. PSNR is capped at `PSNR_CAP`, so an
   identical centre reads MAE 0, PSNR 100;
2. **seam** - on the composite: for each box edge that has pad beyond it, the
   mean gradient across that edge (Sobel, the component perpendicular to the
   edge) in a `BAND` px band centred on it, over the median of the same band
   moved `OFFSETS` px into the box and out into the pad. About 1 is no seam;
   well above 1 is a visible line. `seam` is the worst edge;
3. **frame** - on the composite, over rows and columns in the pad (the canvas
   boundary's `MARGIN` px and the `SEAM_GAP` px beside the box left out, the
   seam's territory): the longest straight run, as a fraction of the canvas
   side it runs along, of a *strong edge* (perpendicular Sobel over
   `EDGE_T`; `frame_edge`) or of *near-constant colour* (both Sobel
   components under `FLAT_T`; `frame_flat`, what an unfilled flat pad or an
   untouched blur leaves). `frame` is the larger; `FRAME_FLAG` or more is a
   frame;
4. **haze** - Laplacian variance in the pad (beyond `SEAM_GAP` of the box)
   over the Laplacian variance inside the box. Near 1 the pad is as sharp as
   the source; far below 1 it is soft;
5. **tone** - the tonal band `seam` can't see (Don's #2012 verdict). Each box
   edge with pad beyond it is cut into `TONE_SEGMENT` px segments; a segment's
   step is the mean L* of the band `TONE_BAND` px outside the edge minus the
   same band inside it. It is taken on the composite and on the *uncorrected*
   raw output (canvas size), and the difference is the step the paste added: a
   brightness edge the scene itself has is in both, and cancels. Per edge:
   `mean`, `worst` (the segment furthest from 0, sign kept) and `composite`
   (the mean without the control). An edge whose `mean` is `TONE_T` or more
   from 0 is flagged. A corrected arm (`<arm>-corr`, bench/outpaint_tone.py)
   is still read against `<arm>`'s raw;
6. **shift** - on the raw output at canvas size: how far the picture moved
   inside the box, px, by phase correlation on each quadrant of it. The worst
   quadrant is reported, so a zoom shows as well as a slide. A quadrant whose
   correlation peak is under `SHIFT_RESPONSE` has no shift to read (a blank
   wall) and is listed as unread.

It also checks what the stage's acceptance asks of a composite: the canvas's
size, and the box (inset by the composite's feather, 8 px) byte-identical to
the source.

Run: venv/bin/python bench/outpaint_score.py --pads DIR --outputs DIR [--out DIR]
    [--arms K-mb-v,K-lora] [--name outpaint-2325]
writes `<name>.json` and `<name>-sheet.png` (a thumbnail row per source, then
each padded box edge at full size) into `--out` (default `--outputs`) and prints
the markdown table. An arm outside `ARMS`, asked for or found among the
outputs, is an error.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

CORRECTED = "-corr"  # an arm's tone-corrected twin (bench/outpaint_tone.py)
ARMS = (
    "K-mb-u",
    "K-mb-v",
    "K-mb-v" + CORRECTED,
    "K-flat-u",
    "K-flat-v",
    "K-lora",
    "K-lora" + CORRECTED,
    "Z-base",
    "Fill",
)
INSET = 8  # drift inset; also composite_masked's default feather
PSNR_CAP = 100.0
BAND = 4
OFFSETS = (16, 32, 48, 64)
MARGIN = 2
SEAM_GAP = 16
EDGE_T = 60.0
FLAT_T = 2.0
FRAME_FLAG = 0.5
TONE_BAND = (8, 40)  # px from the edge; the near end clears the composite's feather
TONE_SEGMENT = 64
TONE_T = 1.0  # L*
SHIFT_RESPONSE = 0.05
STRIP = 160  # px across a box edge in the sheet's full-size crops
THUMB_H = 320
LABEL_H = 22
PAD = 6


def _rgb(path: Path) -> NDArray[Any]:
    return np.asarray(Image.open(path).convert("RGB"))


def _grey(rgb: NDArray[Any]) -> NDArray[Any]:
    return cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64)


def _to_size(rgb: NDArray[Any], size: tuple[int, int]) -> NDArray[Any]:
    if (rgb.shape[1], rgb.shape[0]) == tuple(size):
        return rgb
    return np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.LANCZOS))


def centre_drift(
    raw: NDArray[Any], source: NDArray[Any], box, inset: int = INSET
) -> dict[str, float]:
    """MAE and PSNR of `raw` (already canvas-sized) against the source in the
    box, `inset` px in from each side."""
    x0, y0, x1, y1 = box
    a = raw[y0 + inset : y1 - inset, x0 + inset : x1 - inset].astype(np.float64)
    b = source[inset : source.shape[0] - inset, inset : source.shape[1] - inset]
    diff = a - b.astype(np.float64)
    mse = float((diff**2).mean())
    psnr = PSNR_CAP if mse == 0 else min(PSNR_CAP, 10 * np.log10(255.0**2 / mse))
    return {"mae": round(float(np.abs(diff).mean()), 3), "psnr": round(float(psnr), 2)}


def _sobel(grey: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
    gx = np.abs(cv2.Sobel(grey, cv2.CV_64F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(grey, cv2.CV_64F, 0, 1, ksize=3))
    return gx, gy


def _edges(box, canvas: tuple[int, int]):
    """(name, axis, position, span, inward sign) for each box edge with pad
    beyond it. axis "x" is a vertical edge at column `position`."""
    x0, y0, x1, y1 = box
    cw, ch = canvas
    out = []
    if x0 > 0:
        out.append(("left", "x", x0, (y0, y1), +1))
    if x1 < cw:
        out.append(("right", "x", x1, (y0, y1), -1))
    if y0 > 0:
        out.append(("top", "y", y0, (x0, x1), +1))
    if y1 < ch:
        out.append(("bottom", "y", y1, (x0, x1), -1))
    return out


def _band_mean(g, axis, at, span, lo_limit, hi_limit) -> float | None:
    lo, hi = at - BAND // 2, at + BAND - BAND // 2
    if lo < lo_limit or hi > hi_limit:
        return None
    s0, s1 = span
    if axis == "x":
        return float(g[s0:s1, lo:hi].mean())
    return float(g[lo:hi, s0:s1].mean())


def seam(composite: NDArray[Any], box) -> dict[str, Any]:
    grey = _grey(composite)
    gx, gy = _sobel(grey)
    ch, cw = grey.shape
    x0, y0, x1, y1 = box
    per_edge: dict[str, float] = {}
    for name, axis, at, span, inward in _edges(box, (cw, ch)):
        g = gx if axis == "x" else gy
        limit = cw if axis == "x" else ch
        box_lo, box_hi = (x0, x1) if axis == "x" else (y0, y1)
        edge = _band_mean(g, axis, at, span, 0, limit)
        refs = []
        for d in OFFSETS:
            # into the box (bounded by it), out into the pad (by the canvas)
            inside = _band_mean(g, axis, at + inward * d, span, box_lo, box_hi)
            pad_lo, pad_hi = (0, box_lo) if inward > 0 else (box_hi, limit)
            outside = _band_mean(g, axis, at - inward * d, span, pad_lo, pad_hi)
            refs += [r for r in (inside, outside) if r is not None]
        if edge is None or not refs:
            continue
        per_edge[name] = round(edge / max(float(np.median(refs)), 1e-6), 3)
    return {"seam": max(per_edge.values()) if per_edge else None, "edges": per_edge}


def _lightness(rgb: NDArray[Any]) -> NDArray[Any]:
    """CIE L*, 0-100."""
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    return lab[..., 0].astype(np.float64)


def _segments(span: tuple[int, int]) -> list[tuple[int, int]]:
    """`TONE_SEGMENT` px pieces of the edge; a short remainder joins the last."""
    s0, s1 = span
    count = max(1, (s1 - s0) // TONE_SEGMENT)
    starts = [s0 + i * TONE_SEGMENT for i in range(count)]
    return list(zip(starts, starts[1:] + [s1]))


def _edge_steps(light: NDArray[Any], axis, at, span, inward) -> NDArray[Any]:
    """Outside band minus inside band, per segment of one box edge."""
    near, far = TONE_BAND
    across = light if axis == "x" else light.T
    low, high = across[:, max(0, at - far) : at - near], across[:, at + near : at + far]
    outside, inside = (low, high) if inward > 0 else (high, low)
    return np.array(
        [outside[a:b].mean() - inside[a:b].mean() for a, b in _segments(span)]
    )


def tone_step(
    composite: NDArray[Any], control: NDArray[Any], box
) -> dict[str, dict[str, float]]:
    """Per box edge, the L* step in `composite` that `control` (the uncorrected
    raw output, already canvas-sized) doesn't have."""
    comp_l, control_l = _lightness(composite), _lightness(control)
    ch, cw = comp_l.shape
    out = {}
    for name, *edge in _edges(box, (cw, ch)):
        plain = _edge_steps(comp_l, *edge)
        added = plain - _edge_steps(control_l, *edge)
        out[name] = {
            "mean": round(float(added.mean()), 2),
            "worst": round(float(added[np.abs(added).argmax()]), 2),
            "composite": round(float(plain.mean()), 2),
        }
    return out


def tone_flags(tone: dict[str, dict[str, float]]) -> list[str]:
    return [name for name, edge in tone.items() if abs(edge["mean"]) >= TONE_T]


def picture_shift(raw: NDArray[Any], source: NDArray[Any], box) -> dict[str, Any]:
    """How far `raw` (already canvas-sized) moved the picture inside the box."""
    x0, y0, x1, y1 = box
    a, b = _grey(source), _grey(raw[y0:y1, x0:x1])
    h, w = a.shape
    quadrants, unread = {}, []
    for name, rows, cols in (
        ("top-left", slice(0, h // 2), slice(0, w // 2)),
        ("top-right", slice(0, h // 2), slice(w // 2, w)),
        ("bottom-left", slice(h // 2, h), slice(0, w // 2)),
        ("bottom-right", slice(h // 2, h), slice(w // 2, w)),
    ):
        qa, qb = a[rows, cols], b[rows, cols]
        window = cv2.createHanningWindow((qa.shape[1], qa.shape[0]), cv2.CV_64F)
        (dx, dy), response = cv2.phaseCorrelate(qa - qa.mean(), qb - qb.mean(), window)
        px = round(float(np.hypot(dx, dy)), 2)
        quadrants[name] = {"px": px, "response": round(float(response), 3)}
        if response < SHIFT_RESPONSE:
            unread.append(name)
    read = [q["px"] for n, q in quadrants.items() if n not in unread]
    return {
        "px": max(read) if read else None,
        "unread": unread,
        "quadrants": quadrants,
    }


def _longest_run(flags: NDArray[Any]) -> int:
    """Longest run of True along the last axis, the max over the first."""
    if flags.size == 0:
        return 0
    padded = np.concatenate(
        [
            np.zeros((flags.shape[0], 1), bool),
            flags,
            np.zeros((flags.shape[0], 1), bool),
        ],
        axis=1,
    ).astype(np.int8)
    best = 0
    for row in padded:
        d = np.diff(row)
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        if starts.size:
            best = max(best, int((ends - starts).max()))
    return best


def pad_region(shape: tuple[int, int], box, gap: int = SEAM_GAP) -> NDArray[Any]:
    """Pad pixels at least `gap` px from the box and `MARGIN` from the border."""
    ch, cw = shape
    x0, y0, x1, y1 = box
    region = np.ones((ch, cw), bool)
    region[max(0, y0 - gap) : y1 + gap, max(0, x0 - gap) : x1 + gap] = False
    region[:MARGIN] = region[-MARGIN:] = False
    region[:, :MARGIN] = region[:, -MARGIN:] = False
    return region


def frame(composite: NDArray[Any], box) -> dict[str, float]:
    grey = _grey(composite)
    gx, gy = _sobel(grey)
    ch, cw = grey.shape
    region = pad_region((ch, cw), box)
    flat = (gx < FLAT_T) & (gy < FLAT_T) & region
    # rows run along x (a horizontal line: the edge across it is gy)
    edge_rows = _longest_run((gy > EDGE_T) & region) / cw
    edge_cols = _longest_run(((gx > EDGE_T) & region).T) / ch
    flat_rows = _longest_run(flat) / cw
    flat_cols = _longest_run(flat.T) / ch
    edge = max(edge_rows, edge_cols)
    flat_run = max(flat_rows, flat_cols)
    return {
        "frame": round(max(edge, flat_run), 3),
        "frame_edge": round(edge, 3),
        "frame_flat": round(flat_run, 3),
    }


def haze(composite: NDArray[Any], box) -> float | None:
    grey = _grey(composite)
    lap = cv2.Laplacian(grey, cv2.CV_64F)
    region = pad_region(grey.shape, box)
    x0, y0, x1, y1 = box
    inner = lap[y0 + INSET : y1 - INSET, x0 + INSET : x1 - INSET]
    if not region.any() or inner.var() == 0:
        return None
    return round(float(lap[region].var() / inner.var()), 3)


def box_check(composite: NDArray[Any], source: NDArray[Any], box) -> dict[str, Any]:
    x0, y0, x1, y1 = box
    a = composite[y0 + INSET : y1 - INSET, x0 + INSET : x1 - INSET].astype(np.int16)
    b = source[INSET:-INSET, INSET:-INSET].astype(np.int16)
    return {
        "box_identical": bool(np.array_equal(a, b)),
        "box_max_diff": int(np.abs(a - b).max()),
    }


def _find(outputs: Path, source: str, arm: str, kind: str) -> Path | None:
    hits = sorted(outputs.glob(f"{source}--{arm}--{kind}.*"))
    return hits[0] if hits else None


def score(
    record: dict[str, Any], pads: Path, outputs: Path, arm: str
) -> dict[str, Any] | None:
    name = record["name"]
    raw_path = _find(outputs, name, arm, "raw")
    comp_path = _find(outputs, name, arm, "composite")
    if raw_path is None and comp_path is None:
        return None
    source = _rgb(pads / record["files"]["source"])
    box = tuple(record["box"])
    canvas = tuple(record["canvas_size"])
    row: dict[str, Any] = {"source": name, "arm": arm}
    control_path = _find(outputs, name, arm.removesuffix(CORRECTED), "raw")
    if raw_path is not None:
        raw = _rgb(raw_path)
        row["raw_size"] = [raw.shape[1], raw.shape[0]]
        row["drift"] = centre_drift(_to_size(raw, canvas), source, box)
        row["shift"] = picture_shift(_to_size(raw, canvas), source, box)
    if comp_path is not None:
        comp = _rgb(comp_path)
        row["composite_size"] = [comp.shape[1], comp.shape[0]]
        row["canvas_size_ok"] = row["composite_size"] == list(canvas)
        if row["canvas_size_ok"]:
            row.update(box_check(comp, source, box))
            row.update(seam(comp, box))
            row.update(frame(comp, box))
            row["haze"] = haze(comp, box)
            if control_path is not None:
                control = _to_size(_rgb(control_path), canvas)
                row["tone"] = tone_step(comp, control, box)
                row["tone_flagged"] = tone_flags(row["tone"])
    return row


def edge_strips(record: dict[str, Any], outputs: Path, arms: list[str]) -> Image.Image:
    """Every padded box edge of one source at full size, `STRIP` px across it
    and its whole length, one crop per arm. Vertical edges stand side by side,
    horizontal ones are stacked. Black ticks outside a crop mark the edge."""
    half = STRIP // 2
    crops = []
    for name, axis, at, (s0, s1), _ in _edges(record["box"], record["canvas_size"]):
        lo = (at - half, s0) if axis == "x" else (s0, at - half)
        hi = (at + half, s1) if axis == "x" else (s1, at + half)
        for arm in arms:
            comp = _find(outputs, record["name"], arm, "composite")
            if comp is not None:
                crop = Image.open(comp).convert("RGB").crop((*lo, *hi))
                crops.append((f"{name} {arm}", axis, crop))
    cells = []
    for label, axis, crop in crops:
        cell = Image.new(
            "RGB", (crop.width + 2 * PAD, crop.height + LABEL_H + 2 * PAD), "white"
        )
        draw = ImageDraw.Draw(cell)
        draw.text((PAD, 2), f"{record['name']} {label}", fill="black")
        cell.paste(crop, (PAD, LABEL_H + PAD))
        if axis == "x":
            x, bottom = PAD + half, LABEL_H + PAD + crop.height
            draw.line((x, LABEL_H, x, LABEL_H + PAD - 1), fill="black")
            draw.line((x, bottom, x, bottom + PAD), fill="black")
        else:
            y, right = LABEL_H + PAD + half, PAD + crop.width
            draw.line((0, y, PAD - 1, y), fill="black")
            draw.line((right, y, right + PAD, y), fill="black")
        cells.append(cell)
    beside = bool(crops) and crops[0][1] == "x"
    step = [c.width if beside else c.height for c in cells]
    across = max((c.height if beside else c.width for c in cells), default=1)
    size = (sum(step), across) if beside else (across, max(1, sum(step)))
    out = Image.new("RGB", size, "white")
    at = 0
    for cell, s in zip(cells, step):
        out.paste(cell, (at, 0) if beside else (0, at))
        at += s
    return out


def contact_sheet(
    path: Path,
    records: list[dict[str, Any]],
    pads: Path,
    outputs: Path,
    arms: list[str],
) -> None:
    """One row per source, columns: the mirror-blur canvas, then each arm's
    composite, every cell scaled to `THUMB_H` px high. Below them, each
    source's `edge_strips`."""
    cols = ["canvas"] + arms
    widths = [
        max(round(r["canvas_size"][0] * THUMB_H / r["canvas_size"][1]) for r in records)
    ] * len(cols)
    strips = [edge_strips(r, outputs, arms) for r in records]
    w = max(sum(widths) + PAD * (len(cols) + 1), *(s.width for s in strips))
    h = LABEL_H + len(records) * (THUMB_H + LABEL_H + PAD) + PAD
    h += sum(s.height + PAD for s in strips)
    sheet = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    x = PAD
    for c, cw in zip(cols, widths):
        draw.text((x, 4), c, fill=(0, 0, 0))
        x += cw + PAD
    y = LABEL_H
    for r in records:
        draw.text(
            (PAD, y),
            f"{r['name']} {r['canvas_size'][0]}x{r['canvas_size'][1]}",
            fill=(0, 0, 0),
        )
        y += LABEL_H
        x = PAD
        for c, cw in zip(cols, widths):
            p = (
                pads / r["files"]["mirror-blur"]
                if c == "canvas"
                else _find(outputs, r["name"], c, "composite")
            )
            if p is not None:
                im = Image.open(p).convert("RGB")
                im = im.resize(
                    (round(im.width * THUMB_H / im.height), THUMB_H),
                    Image.Resampling.LANCZOS,
                )
                sheet.paste(im, (x, y))
            x += cw + PAD
        y += THUMB_H + PAD
    for strip in strips:
        sheet.paste(strip, (0, y))
        y += strip.height + PAD
    sheet.save(path)


def table(rows: list[dict[str, Any]]) -> str:
    head = (
        "| source | arm | size ok | box identical | drift MAE | drift PSNR | seam | "
        "frame (edge / flat) | haze | shift px | tone step L*: mean (worst; "
        "composite only) |\n|---|---|---|---|---|---|---|---|---|---|---|\n"
    )

    def f(v, spec):
        return "-" if v is None else format(v, spec)

    def shift(s):
        if s is None:
            return "-"
        note = f" ({len(s['unread'])} of 4 unread)" if s["unread"] else ""
        return f(s["px"], ".1f") + note

    def tone(r):
        return "<br>".join(
            f"{n} {e['mean']:+.1f} ({e['worst']:+.1f}; {e['composite']:+.1f})"
            + (" **flagged**" if n in r["tone_flagged"] else "")
            for n, e in r.get("tone", {}).items()
        )

    lines = []
    for r in rows:
        d = r.get("drift") or {}
        lines.append(
            f"| {r['source']} | {r['arm']} | {r.get('canvas_size_ok', '-')} | "
            f"{r.get('box_identical', '-')} | {f(d.get('mae'), '.2f')} | "
            f"{f(d.get('psnr'), '.2f')} | {f(r.get('seam'), '.2f')} | "
            f"{f(r.get('frame'), '.2f')} ({f(r.get('frame_edge'), '.2f')} / "
            f"{f(r.get('frame_flat'), '.2f')}) | {f(r.get('haze'), '.2f')} | "
            f"{shift(r.get('shift'))} | {tone(r) or '-'} |"
        )
    return head + "\n".join(lines) + "\n"


def load_records(pads: Path) -> list[dict[str, Any]]:
    records = []
    for p in sorted(pads.glob("*.json")):
        data = json.loads(p.read_text())
        if isinstance(data, dict) and "box" in data and "files" in data:
            records.append(data)
    return records


def check_arms(asked: list[str], outputs: Path) -> None:
    """Refuse an arm `ARMS` doesn't list, asked for or among the outputs."""
    found = {p.name.split("--")[1] for p in outputs.glob("*--*--*.*")}
    unknown = sorted((set(asked) | found) - set(ARMS))
    if unknown:
        raise ValueError(f"unknown arm {', '.join(unknown)}; one of {', '.join(ARMS)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pads", type=Path, required=True)
    ap.add_argument("--outputs", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--arms", help="comma-separated; default every arm with outputs")
    ap.add_argument("--name", default="outpaint-2012", help="output file stem")
    args = ap.parse_args()
    asked = args.arms.split(",") if args.arms else list(ARMS)
    try:
        check_arms(asked, args.outputs)
    except ValueError as exc:
        ap.error(str(exc))
    out = args.out or args.outputs
    out.mkdir(parents=True, exist_ok=True)
    records = load_records(args.pads)
    rows = []
    for rec in records:
        for arm in asked:
            row = score(rec, args.pads, args.outputs, arm)
            if row is not None:
                rows.append(row)
    arms = [a for a in asked if any(r["arm"] == a for r in rows)]
    (out / f"{args.name}.json").write_text(json.dumps(rows, indent=2) + "\n")
    contact_sheet(
        out / f"{args.name}-sheet.png", records, args.pads, args.outputs, arms
    )
    print(table(rows), end="")


if __name__ == "__main__":
    main()
