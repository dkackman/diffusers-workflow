"""Composite probe (#2248, stage #2259): an actor lifted off a locked-camera clip
by its matte video and laid over a new place, outside dw.

The mattes, the generated clips and the Ref2VA swap are ordinary dw jobs in the
`probe-2248` workspace; this script reads only their files, on numpy, PIL and
ffmpeg. The blend is `matting_probe.composite`: the foreground's own colour over
the background, by the matte, with no light or colour match, so what a
composite shows is the matte's edge and nothing else.

Subcommands, each printing `RECORD {json}` lines for
`bench/records/composite-video.md`:

    python bench/composite_probe.py levels --matte NAME=MATTE.mp4 ... [--margin 24]
    python bench/composite_probe.py composite --foreground FG.mp4 --matte MATTE.mp4 \
        --background STILL_OR_CLIP --out OUT.mp4 [--shrink PX --feather PX]
    python bench/composite_probe.py sheet --clip NAME=CLIP ... --frames 0,46,92 \
        --out SHEET.png [--crop x,y,w,h] [--scale 1]

`levels` measures how far a decoded matte sits from 0 and 255 where it should
be fully background and fully actor. With no hand-drawn truth, "should be" is
read off the matte itself: a pixel more than `--margin` px from every pixel at
or over half (background), or from every pixel under half (actor), so the soft
edge is outside both.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matting_probe import (  # noqa: E402
    CLIP_SUFFIXES,
    composite,
    decode,
    encode_grey,
    record,
)

HALF = 128


def _within(mask, margin):
    """Where any pixel of `mask` lies in the (2*margin+1) square around a pixel."""
    padded = np.pad(mask.astype(np.int32), ((margin + 1, margin), (margin + 1, margin)))
    total = padded.cumsum(0).cumsum(1)
    k = 2 * margin + 1
    return total[k:, k:] - total[:-k, k:] - total[k:, :-k] + total[:-k, :-k] > 0


def sure_regions(alpha, margin):
    """(background, actor) masks of one matte frame, each `margin` px clear of
    the other side of the half level."""
    actor = alpha >= HALF
    return ~_within(actor, margin), ~_within(~actor, margin)


def refine(alpha, shrink=0, feather=0.0):
    """Pull the matte in by `shrink` px (a grey erosion), then soften it by a
    gaussian of radius `feather` px. 0 and 0 is the raw matte."""
    if not shrink and not feather:
        return alpha
    image = Image.fromarray(np.ascontiguousarray(alpha))
    if shrink:
        image = image.filter(ImageFilter.MinFilter(2 * shrink + 1))
    if feather:
        image = image.filter(ImageFilter.GaussianBlur(feather))
    return np.asarray(image)


def fit_cover(rgb, width, height):
    """Scale to cover `width`x`height`, cropping the overhang about the centre."""
    if rgb.shape[:2] == (height, width):
        return rgb
    return np.asarray(
        ImageOps.fit(Image.fromarray(rgb), (width, height), Image.LANCZOS)
    )


def load_background(ffmpeg, path, count, width, height):
    """One background frame per foreground frame: a still repeated, a clip's own
    first `count` frames."""
    if Path(path).suffix.lower() not in CLIP_SUFFIXES:
        still = np.asarray(Image.open(path).convert("RGB"))
        return [fit_cover(still, width, height)] * count
    frames, _fps = decode(ffmpeg, path)
    if len(frames) < count:
        raise SystemExit(f"{path} has {len(frames)} frames, {count} are needed")
    return [fit_cover(f, width, height) for f in frames[:count]]


def encode_with_sound(ffmpeg, frames, fps, sound_from, out):
    """RGB frames -> h264, with `sound_from`'s audio stream copied untouched."""
    height, width = frames[0].shape[:2]
    command = [ffmpeg, "-v", "error", "-y"]
    command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}"]
    command += ["-r", str(fps), "-i", "-", "-i", str(sound_from)]
    command += ["-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]
    command += ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"]
    command += ["-color_primaries", "bt709", "-color_trc", "bt709"]
    command += ["-colorspace", "bt709", "-color_range", "tv"]
    command += ["-c:v", "libx264", "-crf", "12", str(out)]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE)
    for frame in frames:
        proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed writing {out}")


def _pairs(values):
    return [value.split("=", 1) for value in values]


def _spread(values, target):
    """How far a region's levels sit from the level they should be."""
    off = np.abs(values.astype(np.int16) - target)
    return {
        "pixels": int(off.size),
        "mean_off": round(float(off.mean()), 3),
        "p99_off": int(np.percentile(off, 99)),
        "max_off": int(off.max()),
        "exact_share": round(float((off == 0).mean()), 4),
    }


def cmd_levels(args):
    for name, path in _pairs(args.matte):
        frames, fps = decode(args.ffmpeg, path)
        background, actor = [], []
        for frame in frames:
            alpha = frame[..., 0]
            outside, inside = sure_regions(alpha, args.margin)
            background.append(alpha[outside])
            actor.append(alpha[inside])
        row = {"matte": name, "frames": len(frames), "fps": fps, "margin": args.margin}
        for region, parts, target in (
            ("background", background, 0),
            ("actor", actor, 255),
        ):
            values = np.concatenate(parts)
            row[region] = _spread(values, target) if values.size else None
        record(**row)
    return 0


def cmd_composite(args):
    rgb, fps = decode(args.ffmpeg, args.foreground)
    matte, matte_fps = decode(args.ffmpeg, args.matte)
    if matte.shape != rgb.shape or matte_fps != fps:
        raise SystemExit(
            f"matte {matte.shape} at {matte_fps} fps does not match the "
            f"foreground's {rgb.shape} at {fps} fps"
        )
    count, height, width = rgb.shape[:3]
    places = load_background(args.ffmpeg, args.background, count, width, height)
    start = time.perf_counter()
    alphas = [refine(m[..., 0], args.shrink, args.feather) for m in matte]
    refined = time.perf_counter()
    frames = [composite(f, a, b) for f, a, b in zip(rgb, alphas, places)]
    blended = time.perf_counter()
    encode_with_sound(args.ffmpeg, frames, fps, args.foreground, args.out)
    if args.matte_out:
        encode_grey(args.ffmpeg, alphas, fps, args.matte_out)
    record(
        composite=Path(args.out).name,
        foreground=Path(args.foreground).name,
        background=Path(args.background).name,
        shrink=args.shrink,
        feather=args.feather,
        size=[width, height],
        fps=fps,
        frames=count,
        refine_ms_per_frame=round((refined - start) * 1000 / count, 2),
        blend_ms_per_frame=round((blended - refined) * 1000 / count, 2),
    )
    return 0


def cmd_sheet(args):
    """One row per clip, one column per frame, each cut to `--crop`."""
    indexes = [int(v) for v in args.frames.split(",")]
    rows = []
    for name, path in _pairs(args.clip):
        frames, _fps = decode(args.ffmpeg, path)
        rows.append((name, [Image.fromarray(frames[i]) for i in indexes]))
    if args.crop:
        x, y, w, h = (int(v) for v in args.crop.split(","))
        rows = [(n, [t.crop((x, y, x + w, y + h)) for t in ts]) for n, ts in rows]
    rows = [(n, [ImageOps.scale(t, args.scale) for t in ts]) for n, ts in rows]
    label = 16
    w, h = rows[0][1][0].size
    sheet = Image.new("RGB", (w * len(indexes), (h + label) * len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (name, tiles) in enumerate(rows):
        draw.text(
            (2, r * (h + label) + 2), f"{name} frames {args.frames}", fill="black"
        )
        for c, tile in enumerate(tiles):
            sheet.paste(tile, (c * w, r * (h + label) + label))
    sheet.save(args.out)
    record(sheet=Path(args.out).name, clips=[n for n, _ in rows], frames=indexes)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ffmpeg", default="ffmpeg")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("levels")
    p.add_argument("--matte", action="append", required=True, help="NAME=MATTE.mp4")
    p.add_argument("--margin", type=int, default=24)
    p.set_defaults(func=cmd_levels)
    p = sub.add_parser("composite")
    p.add_argument("--foreground", required=True)
    p.add_argument("--matte", required=True)
    p.add_argument("--background", required=True)
    p.add_argument("--shrink", type=int, default=0)
    p.add_argument("--feather", type=float, default=0.0)
    p.add_argument("--matte-out", help="also write the matte as it was used")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_composite)
    p = sub.add_parser("sheet")
    p.add_argument("--clip", action="append", required=True, help="NAME=CLIP")
    p.add_argument("--frames", required=True, help="0-based, comma separated")
    p.add_argument("--crop", help="x,y,w,h in source pixels")
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_sheet)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
