"""Side-by-side canvas probe (#1870 stage 1, #1875): compose the canvas and its
box mask, crop the drawn output back out, and measure G1 (the strip pinned).

The canvas is 1024x896. The source clip is scaled to 448x256 and placed at
x=288 in rows 0-255 (black bars either side); rows 256-319 are a guard band and
rows 320-895 the 1024x576 output region. The mask is black (kept) over rows
0-255, strip and bars alike, and white (drawn) over rows 256-895. Every edge
sits on H3's 32 px patch-cell grid, so with `mask_grow: 0` no kept cell is
redrawn (dw/pipeline_processors/h3_mask_cells.py).

    sbs_canvas.py compose SOURCE --out-dir DIR [--frames N]
        DIR/canvas.mp4 (silent, 24 fps), DIR/canvas-mask.png, DIR/compose.json
    sbs_canvas.py crop RENDER SOURCE --out-dir DIR
        DIR/<stem>-crop.mp4 (rows 320-895 with SOURCE's audio) and
        DIR/<stem>-canvas.mp4 (the full canvas with SOURCE's audio)
    sbs_canvas.py g1 CANVAS RENDER [--json OUT]
        PSNR of the inner strip (rows 0-223, x 288-735) per frame, its mean and
        minimum, and the strip's edge row (rows 224-255) reported separately

Stdlib, numpy and imageio-ffmpeg's ffmpeg only; every ffmpeg call is an
argument list, never a shell string.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GRID = 32
FPS = 24
CANVAS_W, CANVAS_H = 1024, 896
G1_MEAN_DB = 33.0
G1_FRAME_DB = 30.0
CRF = "12"


@dataclass(frozen=True)
class Box:
    """A rectangle: x, y its top-left corner, w, h its size, in pixels."""

    x: int
    y: int
    w: int
    h: int

    @property
    def x1(self):
        return self.x + self.w

    @property
    def y1(self):
        return self.y + self.h

    def on_grid(self, grid=GRID):
        return all(v % grid == 0 for v in (self.x, self.y, self.w, self.h))

    def slices(self):
        return slice(self.y, self.y1), slice(self.x, self.x1)


# The layout (plan v2, Design: the probe)
CANVAS = Box(0, 0, CANVAS_W, CANVAS_H)
STRIP_BAND = Box(0, 0, CANVAS_W, 256)  # kept: the strip and its side bars
STRIP = Box(288, 0, 448, 256)  # the source, scaled
GUARD = Box(0, 256, CANVAS_W, 64)  # drawn, cropped away
OUTPUT = Box(0, 320, CANVAS_W, 576)  # drawn: the 16:9 output
INNER_STRIP = Box(288, 0, 448, 224)  # G1's region: the strip less its last cell row
EDGE_ROW = Box(288, 224, 448, 32)  # the strip's cell row against the guard band


def layout_problems():
    """What is wrong with the layout, as sentences; empty when it holds."""
    problems = []
    named = {
        "canvas": CANVAS,
        "strip band": STRIP_BAND,
        "strip": STRIP,
        "guard band": GUARD,
        "output": OUTPUT,
        "inner strip": INNER_STRIP,
        "edge row": EDGE_ROW,
    }
    for name, box in named.items():
        if not box.on_grid():
            problems.append(f"the {name} {box} is off the {GRID} px grid")
        if box.x < 0 or box.y < 0 or box.x1 > CANVAS_W or box.y1 > CANVAS_H:
            problems.append(f"the {name} {box} runs off the canvas")
    if STRIP_BAND.y1 != GUARD.y or GUARD.y1 != OUTPUT.y or OUTPUT.y1 != CANVAS_H:
        problems.append("the strip band, guard band and output do not tile the canvas")
    if not (STRIP.y >= STRIP_BAND.y and STRIP.y1 <= STRIP_BAND.y1):
        problems.append("the strip is not inside the strip band")
    if INNER_STRIP.y1 != EDGE_ROW.y or EDGE_ROW.y1 != STRIP.y1:
        problems.append("the inner strip and edge row do not tile the strip")
    if OUTPUT.w * 9 != OUTPUT.h * 16:
        problems.append("the output region is not 16:9")
    return problems


def mask():
    """The canvas mask, (H, W) uint8: 0 keeps (the strip band), 255 draws."""
    out = np.full((CANVAS_H, CANVAS_W), 255, np.uint8)
    out[STRIP_BAND.slices()] = 0
    return out


def cell_rows(mask_array, grid=GRID):
    """Per 32 px cell row, whether any pixel in it is drawn (>= 128) - how the
    engine max-pools a mask onto its patch-row grid, without the grow."""
    h, w = mask_array.shape
    cells = (mask_array >= 128).reshape(h // grid, grid, w // grid, grid)
    return cells.any(axis=(1, 3))


def psnr(a, b):
    """PSNR in dB of two uint8 arrays of one shape; inf when identical."""
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    return 10.0 * np.log10(255.0 * 255.0 / mse)


def region_psnr(reference, render, box):
    """Per-frame PSNR of `box` between two (T, H, W, 3) clips."""
    rows, cols = box.slices()
    count = min(len(reference), len(render))
    return [psnr(reference[i][rows, cols], render[i][rows, cols]) for i in range(count)]


def g1(reference, render):
    """G1 on two canvas clips: the inner strip's per-frame PSNR, its mean and
    minimum and the verdict, and the edge row's alongside (not gated)."""
    inner = region_psnr(reference, render, INNER_STRIP)
    edge = region_psnr(reference, render, EDGE_ROW)
    mean = float(np.mean(inner))
    low = float(np.min(inner))
    return {
        "frames": len(inner),
        "inner_mean_db": round(mean, 3),
        "inner_min_db": round(low, 3),
        "inner_min_frame": int(np.argmin(inner)),
        "edge_mean_db": round(float(np.mean(edge)), 3),
        "edge_min_db": round(float(np.min(edge)), 3),
        "pass": bool(mean >= G1_MEAN_DB and low >= G1_FRAME_DB),
        "inner_db": [round(v, 3) for v in inner],
    }


def ffmpeg():
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def compose_args(source, out, frames=None):
    """ffmpeg arguments placing SOURCE as the strip on a black canvas, silent."""
    scale = (
        f"fps={FPS},scale={STRIP.w}:{STRIP.h}:flags=lanczos,setsar=1,"
        f"pad={CANVAS_W}:{CANVAS_H}:{STRIP.x}:{STRIP.y}:black"
    )
    args = [
        ffmpeg(),
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-vf",
        scale,
        "-an",
    ]
    if frames:
        args += ["-frames:v", str(frames)]
    return args + ["-c:v", "libx264", "-crf", CRF, "-pix_fmt", "yuv420p", str(out)]


def crop_args(render, source, out, box=OUTPUT):
    """ffmpeg arguments cutting `box` out of RENDER with SOURCE's audio; with
    `box` None the whole canvas is kept."""
    args = [ffmpeg(), "-y", "-loglevel", "error", "-i", str(render), "-i", str(source)]
    args += ["-map", "0:v:0", "-map", "1:a:0?"]
    if box is not None:
        args += ["-vf", f"crop={box.w}:{box.h}:{box.x}:{box.y}"]
    return args + [
        "-c:v", "libx264", "-crf", CRF, "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", str(out),
    ]  # fmt: skip


def run(args):
    subprocess.run(args, check=True)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_clip(path):
    import imageio.v2 as imageio

    reader = imageio.get_reader(str(path), format="FFMPEG")
    try:
        return np.stack([np.asarray(f)[..., :3] for f in reader])
    finally:
        reader.close()


def compose(source, out_dir, frames=None):
    problems = layout_problems()
    if problems:
        raise ValueError("; ".join(problems))
    import imageio.v2 as imageio

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    canvas, mask_png = out_dir / "canvas.mp4", out_dir / "canvas-mask.png"
    run(compose_args(source, canvas, frames))
    imageio.imwrite(mask_png, mask())
    record = {
        "source": str(source),
        "source_sha256": sha256(source),
        "canvas": str(canvas),
        "canvas_sha256": sha256(canvas),
        "canvas_frames": len(read_clip(canvas)),
        "mask": str(mask_png),
        "mask_sha256": sha256(mask_png),
        "layout": {
            name: [box.x, box.y, box.w, box.h]
            for name, box in (
                ("strip", STRIP),
                ("guard", GUARD),
                ("output", OUTPUT),
                ("inner_strip", INNER_STRIP),
                ("edge_row", EDGE_ROW),
            )
        },
    }
    (out_dir / "compose.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def crop(render, source, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(render).stem
    cropped, full = out_dir / f"{stem}-crop.mp4", out_dir / f"{stem}-canvas.mp4"
    run(crop_args(render, source, cropped))
    run(crop_args(render, source, full, box=None))
    return {"crop": str(cropped), "canvas": str(full)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("compose")
    p.add_argument("source")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--frames", type=int)
    p = sub.add_parser("crop")
    p.add_argument("render")
    p.add_argument("source")
    p.add_argument("--out-dir", required=True)
    p = sub.add_parser("g1")
    p.add_argument("canvas")
    p.add_argument("render")
    p.add_argument("--json")
    args = parser.parse_args(argv)

    if args.command == "compose":
        print(json.dumps(compose(args.source, args.out_dir, args.frames), indent=2))
    elif args.command == "crop":
        print(json.dumps(crop(args.render, args.source, args.out_dir), indent=2))
    else:
        result = g1(read_clip(args.canvas), read_clip(args.render))
        if args.json:
            Path(args.json).write_text(json.dumps(result, indent=2) + "\n")
        print(
            f"G1 inner strip: mean {result['inner_mean_db']:.2f} dB, min "
            f"{result['inner_min_db']:.2f} dB (frame {result['inner_min_frame']}) "
            f"over {result['frames']} frames; edge row mean {result['edge_mean_db']:.2f} "
            f"dB, min {result['edge_min_db']:.2f} dB; "
            f"{'PASS' if result['pass'] else 'FAIL'} (mean >= {G1_MEAN_DB}, every "
            f"frame >= {G1_FRAME_DB})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
