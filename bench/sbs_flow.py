"""Side-by-side canvas probe (#1870 stage 1, #1875), G2: does the drawn region
move when, and as much as, the source strip does?

Per frame pair, the mean DIS optical-flow magnitude (bench/temporal_flicker.py's
`PRESET_FAST` DIS, solved at half scale) of two clips cut from the canvases:
the source strip of the input canvas, and the render's drawn output region
scaled down to the strip's size, so both magnitudes are in strip pixels. G2
passes when the two series correlate (Pearson r >= 0.6) and the main movement -
the run of frames above half the way from the series' median to its peak that
holds the peak - starts and stops within 0.25 s of the source's.

    sbs_flow.py g2 CANVAS RENDER [--json OUT]
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sbs_canvas  # noqa: E402
from temporal_flicker import _dis, flow_half, grey  # noqa: E402

FPS = 24
G2_R = 0.6
G2_SPAN_S = 0.25
SMOOTH = 5  # frames in the moving average the span is read from


def flow_magnitudes(frames):
    """Mean DIS flow magnitude per neighbour pair of (T, H, W, 3) uint8 frames."""
    dis = _dis()
    greys = [grey(f) for f in frames]
    out = []
    for a, b in zip(greys, greys[1:]):
        flow = flow_half(a, b, dis)
        out.append(float(np.mean(np.hypot(flow[..., 0], flow[..., 1]))))
    return np.asarray(out)


def pearson(a, b):
    """Pearson r of two equal-length series; 0.0 when either is constant."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if len(a) != len(b):
        raise ValueError(f"series lengths differ: {len(a)} and {len(b)}")
    a, b = a - a.mean(), b - b.mean()
    denominator = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return 0.0 if denominator == 0.0 else float((a * b).sum() / denominator)


def smooth(series, window=SMOOTH):
    series = np.asarray(series, np.float64)
    if window <= 1 or len(series) < window:
        return series
    kernel = np.ones(window) / window
    padded = np.pad(series, window // 2, mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: len(series)]


def movement_span(series, window=SMOOTH):
    """(start, stop) indices of the main movement: the contiguous run of the
    smoothed series at or above half the way from its median to its peak that
    holds the peak. `stop` is inclusive. None for a flat series."""
    s = smooth(series, window)
    peak = int(np.argmax(s))
    base = float(np.median(s))
    if s[peak] <= base:
        return None
    level = base + 0.5 * (s[peak] - base)
    start = peak
    while start > 0 and s[start - 1] >= level:
        start -= 1
    stop = peak
    while stop < len(s) - 1 and s[stop + 1] >= level:
        stop += 1
    return start, stop


def g2(source_series, drawn_series, fps=FPS):
    """G2 from two flow-magnitude series of one length."""
    count = min(len(source_series), len(drawn_series))
    source, drawn = source_series[:count], drawn_series[:count]
    r = pearson(source, drawn)
    src_span, drawn_span = movement_span(source), movement_span(drawn)
    result = {
        "pairs": count,
        "pearson_r": round(r, 4),
        "source_span_s": None,
        "drawn_span_s": None,
        "start_delta_s": None,
        "stop_delta_s": None,
    }
    span_ok = False
    if src_span and drawn_span:
        # pair i is frames i -> i+1; time it at the later frame
        result["source_span_s"] = [round((i + 1) / fps, 3) for i in src_span]
        result["drawn_span_s"] = [round((i + 1) / fps, 3) for i in drawn_span]
        start_delta = (drawn_span[0] - src_span[0]) / fps
        stop_delta = (drawn_span[1] - src_span[1]) / fps
        result["start_delta_s"] = round(start_delta, 3)
        result["stop_delta_s"] = round(stop_delta, 3)
        span_ok = abs(start_delta) <= G2_SPAN_S and abs(stop_delta) <= G2_SPAN_S
    result["pass"] = bool(r >= G2_R and span_ok)
    return result


def cut(frames, box, size=None):
    """`box` cut out of every frame, resized to `size` (w, h) with INTER_AREA."""
    rows, cols = box.slices()
    out = [f[rows, cols] for f in frames]
    if size is not None:
        out = [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in out]
    return np.stack(out)


def measure(canvas, render):
    """G2 on two canvas clips: the input canvas's strip against the render's
    output region at strip size."""
    count = min(len(canvas), len(render))
    strip = sbs_canvas.STRIP
    source = cut(canvas[:count], strip)
    drawn = cut(render[:count], sbs_canvas.OUTPUT, (strip.w, strip.h))
    source_series, drawn_series = flow_magnitudes(source), flow_magnitudes(drawn)
    result = g2(source_series, drawn_series)
    result["source_flow"] = [round(float(v), 4) for v in source_series]
    result["drawn_flow"] = [round(float(v), 4) for v in drawn_series]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("g2")
    p.add_argument("canvas")
    p.add_argument("render")
    p.add_argument("--json")
    args = parser.parse_args(argv)

    result = measure(
        sbs_canvas.read_clip(args.canvas), sbs_canvas.read_clip(args.render)
    )
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"G2: Pearson r {result['pearson_r']:.3f} over {result['pairs']} pairs; main "
        f"movement source {result['source_span_s']} s, drawn {result['drawn_span_s']} s "
        f"(start {result['start_delta_s']} s, stop {result['stop_delta_s']} s); "
        f"{'PASS' if result['pass'] else 'FAIL'} (r >= {G2_R}, start and stop within "
        f"+/-{G2_SPAN_S} s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
