"""Matting probe (#2011 stage A, #2026): BEN3 against dw's RMBG-2.0, `segment`
and `ltx2/alpha-matte`, outside dw.

BEN3 runs as its published ONNX graph (`ben3.onnx`, PramaLLC/BEN3 at a pinned
revision) through onnxruntime-gpu; the `ben3` package is never installed or
imported. The graph takes `images` [B,3,1024,1024] RGB in [0,1] and returns
`masks` [B,3,h,w] (already sigmoided) and `scores` [B,3]; the probe keeps the
mask with the highest score (`pick_mask`). The dw arms are ordinary jobs in the
`bench-matting` workspace; this script only reads their files.

Subcommands, each printing `RECORD {json}` lines for `bench/records/matting.md`:

    # bench venv (onnxruntime-gpu, numpy, pillow), as harnest-agent on lem
    python -I matting_probe.py ben3 --model ben3.onnx --revision REV --device-id 1
        --out DIR [--ffmpeg PATH] IMAGE_OR_CLIP...
    python -I matting_probe.py coverage MASK...
    python -I matting_probe.py matte --ffmpeg PATH --fps 24 --out OUT.mp4 FRAME_PNG...
    python -I matting_probe.py sheet --source IMG --arm NAME=MASK ... \
        --crop NAME=x,y,w,h ... --out SHEET.png
    # dw's venv (cv2, imageio): matte flicker over the source clip's static mask
    python -I matting_probe.py flicker --source CLIP --arm NAME=MATTE.mp4 ...

A graph that fails to load, or whose I/O doesn't match the card, prints one
`RECORD {"arm": "ben3", "error": ...}` and exits 2: the record's BEN3 cells
read "not run: <error>". There is no fallback.
"""

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SIZE = 1024
CLIP_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv"}
CHECKER = 16
MID_GREY = 128


def record(**kv):
    print("RECORD " + json.dumps(kv), flush=True)


# ------------------------------------------------------------------ alpha measures


def alpha_of(image):
    """The 0-255 alpha plane of a matte file: RGBA's A, else its luma."""
    if image.mode in ("RGBA", "LA"):
        return np.asarray(image.getchannel("A"))
    return np.asarray(image.convert("L"))


def coverage(alpha):
    """The fields dw's `get_gallery_metadata` reports for an alpha plane
    (dw/server/routes/media.py `_alpha_coverage`), plus the mean."""
    a = np.asarray(alpha)
    n = a.size or 1
    return {
        "min": int(a.min()),
        "max": int(a.max()),
        "mean": round(float(a.mean()) / 255, 4),
        "transparent_fraction": round(float((a == 0).sum()) / n, 4),
        "partial_fraction": round(float(((a > 0) & (a < 255)).sum()) / n, 4),
        "opaque_fraction": round(float((a == 255).sum()) / n, 4),
    }


# ------------------------------------------------------------------ BEN3 via ORT


class VramMonitor(threading.Thread):
    """Peak `memory.used` (MiB) on one card, polled from nvidia-smi."""

    def __init__(self, device_id, interval=0.05):
        super().__init__(daemon=True)
        self.device_id = device_id
        self.interval = interval
        self.peak = 0
        self.baseline = self.read()
        self._halt = threading.Event()

    def read(self):
        out = subprocess.run(
            [
                "nvidia-smi",
                f"--id={self.device_id}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return int(out.stdout.strip().splitlines()[0])

    def run(self):
        while not self._halt.is_set():
            self.peak = max(self.peak, self.read())
            time.sleep(self.interval)

    def stop(self):
        self._halt.set()
        self.join()
        self.peak = max(self.peak, self.read())


def pick_mask(masks, scores):
    """masks [B,K,h,w], scores [B,K] -> [B,h,w]: per image, the mask whose
    ranking score is highest."""
    best = np.argmax(scores, axis=1)
    return masks[np.arange(masks.shape[0]), best], best


def load_session(model, device_id):
    import onnxruntime as ort

    session = ort.InferenceSession(
        str(model),
        providers=[
            ("CUDAExecutionProvider", {"device_id": device_id}),
            "CPUExecutionProvider",
        ],
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"CUDA provider did not load: {session.get_providers()}")
    inputs = {i.name: i.shape for i in session.get_inputs()}
    outputs = {o.name: o.shape for o in session.get_outputs()}
    if list(inputs) != ["images"] or inputs["images"][1:] != [3, SIZE, SIZE]:
        raise RuntimeError(f"inputs do not match the card: {inputs}")
    if set(outputs) != {"masks", "scores"}:
        raise RuntimeError(f"outputs do not match the card: {outputs}")
    return session, ort.__version__


def ben3_matte(session, rgb):
    """One RGB uint8 frame -> its 0-255 alpha at the frame's size, and the pick."""
    h, w = rgb.shape[:2]
    x = np.asarray(
        Image.fromarray(rgb).resize((SIZE, SIZE), Image.BILINEAR), np.float32
    )
    x = (x / 255.0).transpose(2, 0, 1)[None]
    masks, scores = session.run(["masks", "scores"], {"images": x})
    mask, best = pick_mask(masks, scores)
    m = np.clip(mask[0], 0.0, 1.0)  # the graph's masks are sigmoided already
    alpha = Image.fromarray((m * 255).round().astype(np.uint8)).resize(
        (w, h), Image.BILINEAR
    )
    return np.asarray(alpha), int(best[0]), [round(float(s), 4) for s in scores[0]]


def decode(ffmpeg, path):
    """A clip's RGB frames and fps via an ffmpeg rawvideo pipe."""
    probe = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True, text=True
    ).stderr
    line = next(ln for ln in probe.splitlines() if "Video:" in ln)
    w, h = (int(v) for v in re.search(r" (\d{2,5})x(\d{2,5})[ ,]", line).groups())
    fps = float(next(tok for tok in line.split(",") if " fps" in tok).split()[0])
    raw = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3), fps


def encode_grey(ffmpeg, frames, fps, out):
    """Grey 0-255 alpha frames -> an h264 grey mp4 (white = foreground), the
    shape `ltx2/alpha-matte` writes."""
    h, w = frames[0].shape
    proc = subprocess.Popen(
        [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "12",
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f, np.uint8).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed writing {out}")


def cmd_ben3(args):
    try:
        session, ort_version = load_session(args.model, args.device_id)
    except Exception as exc:  # noqa: BLE001 - the record states it verbatim
        record(arm="ben3", error=f"{type(exc).__name__}: {exc}", revision=args.revision)
        return 2
    record(
        arm="ben3",
        revision=args.revision,
        onnxruntime=ort_version,
        device=f"cuda:{args.device_id}",
        providers=session.get_providers(),
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    warm = np.zeros((SIZE, SIZE, 3), np.uint8)
    ben3_matte(session, warm)  # warm-up: graph build and cuDNN autotune, untimed
    for name in args.inputs:
        path = Path(name)
        monitor = VramMonitor(args.device_id)
        monitor.start()
        if path.suffix.lower() in CLIP_SUFFIXES:
            frames, fps = decode(args.ffmpeg, path)
            start = time.perf_counter()
            alphas = [ben3_matte(session, f)[0] for f in frames]
            seconds = time.perf_counter() - start
            monitor.stop()
            matte = out / f"ben3-{path.stem}-matte.mp4"
            encode_grey(args.ffmpeg, alphas, fps, matte)
            record(
                arm="ben3",
                input=path.name,
                frames=len(frames),
                fps=fps,
                seconds=round(seconds, 3),
                seconds_per_frame=round(seconds / len(frames), 4),
                peak_vram_mb=monitor.peak,
                baseline_vram_mb=monitor.baseline,
                coverage=coverage(np.stack(alphas)),
                matte=str(matte),
            )
            continue
        image = Image.open(path).convert("RGB")
        start = time.perf_counter()
        alpha, best, scores = ben3_matte(session, np.asarray(image))
        seconds = time.perf_counter() - start
        monitor.stop()
        rgba = image.copy()
        rgba.putalpha(Image.fromarray(alpha))
        target = out / f"ben3-{path.stem}.png"
        rgba.save(target)
        record(
            arm="ben3",
            input=path.name,
            size=list(image.size),
            seconds=round(seconds, 3),
            peak_vram_mb=monitor.peak,
            baseline_vram_mb=monitor.baseline,
            picked_mask=best,
            scores=scores,
            coverage=coverage(alpha),
            output=str(target),
        )
    return 0


# ------------------------------------------------------------------ files only


def cmd_coverage(args):
    for name in args.masks:
        record(file=name, coverage=coverage(alpha_of(Image.open(name))))
    return 0


def cmd_matte(args):
    alphas = [alpha_of(Image.open(f)) for f in sorted(args.frames)]
    encode_grey(args.ffmpeg, alphas, args.fps, args.out)
    record(matte=args.out, frames=len(alphas), coverage=coverage(np.stack(alphas)))
    return 0


def _pairs(values):
    pairs = []
    for value in values:
        name, _, rest = value.partition("=")
        pairs.append((name, rest))
    return pairs


def checkerboard(w, h, size=CHECKER):
    yy, xx = np.mgrid[0:h, 0:w]
    tile = ((yy // size + xx // size) % 2).astype(np.uint8)
    plane = np.where(tile, 204, 153).astype(np.uint8)
    return np.repeat(plane[..., None], 3, axis=2)


def composite(rgb, alpha, background):
    a = alpha[..., None].astype(np.float32) / 255.0
    return (
        (rgb.astype(np.float32) * a + background.astype(np.float32) * (1 - a))
        .round()
        .astype(np.uint8)
    )


def cmd_sheet(args):
    """1:1 crops: one row per crop and background (checkerboard, mid-grey), one
    column per arm. Each arm's alpha is laid over the *source* RGB, so the
    columns differ only by their matte."""
    source = Image.open(args.source).convert("RGB")
    rgb = np.asarray(source)
    arms = []
    for name, path in _pairs(args.arm):
        alpha = Image.open(path)
        plane = alpha_of(alpha)
        if plane.shape != rgb.shape[:2]:
            plane = np.asarray(
                Image.fromarray(plane).resize(source.size, Image.BILINEAR)
            )
        arms.append((name, plane))
    crops = []
    for name, box in _pairs(args.crop):
        x, y, w, h = (int(v) for v in box.split(","))
        crops.append((name, x, y, w, h))
    pad, label = 8, 18
    col_w = max(c[3] for c in crops)
    rows = [(c, bg) for c in crops for bg in ("checker", "grey")]
    height = label + sum(c[4] + label + pad for c, _ in rows)
    width = len(arms) * (col_w + pad) + pad
    sheet = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for i, (name, _) in enumerate(arms):
        draw.text((pad + i * (col_w + pad), 2), name, fill=(0, 0, 0))
    y0 = label
    for (cname, x, y, w, h), bg in rows:
        background = (
            checkerboard(w, h)
            if bg == "checker"
            else np.full((h, w, 3), MID_GREY, np.uint8)
        )
        for i, (_, plane) in enumerate(arms):
            cell = composite(
                rgb[y : y + h, x : x + w], plane[y : y + h, x : x + w], background
            )
            sheet.paste(Image.fromarray(cell), (pad + i * (col_w + pad), y0 + label))
        draw.text((pad, y0 + 2), f"{cname} ({x},{y} {w}x{h}) on {bg}", fill=(0, 0, 0))
        y0 += h + label + pad
    sheet.save(args.out)
    record(
        sheet=args.out,
        source=Path(args.source).name,
        arms=[a for a, _ in arms],
        crops=[c[0] for c in crops],
    )
    return 0


def cmd_flicker(args):
    """Mean |matte_t - matte_{t-1}| (0-255) over the source clip's static
    pixels, per arm (bench/temporal_flicker.py `flicker`). Clips are cut to the
    shortest; a matte at another size is resized to the source's.

    With `--reference NAME`, that arm is the yardstick: every other arm also
    gets `flicker_ratio` (its flicker over the reference's, on each mask) and
    `mad_vs_reference`, the mean |matte - reference| (0-255) over every pixel
    of every frame - how far its matte sits from the reference's."""
    import cv2

    sys.path.insert(0, str(Path(args.flicker_module).resolve().parent))
    import temporal_flicker as tf

    source, fps = tf.read_clip(args.source)
    arms = [(name, tf.read_clip(path)[0]) for name, path in _pairs(args.arm)]
    names = [name for name, _ in arms]
    if args.reference is not None and args.reference not in names:
        raise SystemExit(f"--reference {args.reference!r} is not one of {names}")
    n = min([len(source)] + [len(f) for _, f in arms])
    h, w = source.shape[1:3]
    static, _moving = tf.motion_masks(source[:n])
    record(
        source=Path(args.source).name,
        frames=n,
        fps=fps,
        static_share=round(float(static.mean()), 4),
        reference=args.reference,
    )
    scored = {}
    for name, frames in arms:
        frames = frames[:n]
        if frames.shape[1:3] != (h, w):
            frames = np.stack(
                [cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) for f in frames]
            )
        scored[name] = (
            frames,
            tf.flicker(frames, static),
            tf.flicker(frames, np.ones_like(static)),
        )
    ref = scored.get(args.reference)
    ref_luma = np.stack(tf._luma(ref[0])) if ref is not None else None
    for name, (frames, fl, fl_all) in scored.items():
        row = dict(
            arm=name, frames=n, flicker=round(fl, 4), flicker_all=round(fl_all, 4)
        )
        if ref is not None and name != args.reference:
            row["flicker_ratio"] = round(fl / ref[1], 3) if ref[1] else None
            row["flicker_all_ratio"] = round(fl_all / ref[2], 3) if ref[2] else None
            luma = np.stack(tf._luma(frames))
            row["mad_vs_reference"] = round(float(np.abs(luma - ref_luma).mean()), 4)
        record(**row)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ben3")
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--device-id", type=int, default=1)
    p.add_argument("--out", required=True)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("inputs", nargs="+")
    p.set_defaults(func=cmd_ben3)
    p = sub.add_parser("coverage")
    p.add_argument("masks", nargs="+")
    p.set_defaults(func=cmd_coverage)
    p = sub.add_parser("matte")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--fps", type=float, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("frames", nargs="+")
    p.set_defaults(func=cmd_matte)
    p = sub.add_parser("sheet")
    p.add_argument("--source", required=True)
    p.add_argument("--arm", action="append", required=True, help="NAME=MATTE_FILE")
    p.add_argument("--crop", action="append", required=True, help="NAME=x,y,w,h")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_sheet)
    p = sub.add_parser("flicker")
    p.add_argument("--source", required=True)
    p.add_argument("--arm", action="append", required=True, help="NAME=MATTE.mp4")
    p.add_argument(
        "--flicker-module", default=str(Path(__file__).with_name("temporal_flicker.py"))
    )
    p.add_argument("--reference", help="arm NAME the others are compared against")
    p.set_defaults(func=cmd_flicker)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
