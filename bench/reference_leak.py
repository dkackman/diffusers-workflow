"""Reference-leak probe over H3 Ref2VA takes (#1942 stage A, #1944): can a cheap
CPU measure tell a take that cuts to, flashes or morphs into one of its own
reference pictures from a clean take?

The measure (#1942 plan v1, *Design*):

- Every frame is a `WORK_W` x `WORK_H` grey thumbnail (`read_media`'s decode,
  at a larger size so a small box keeps some pixels).
- Each image reference is fitted into the frame several ways, the **fits**
  (`FITS`): scaled to cover the whole frame (centre crop and upper crop, the
  shape #1911's leak took), and scaled to sit inside the full frame, a centred
  0.7 box and an upper-centred 0.5 box. Each fit is a grey template and the
  frame rectangle it covers.
- A frame's score for a reference is the best normalized (zero-mean)
  correlation of the template with that rectangle over the fits: one curve
  per reference, from -1 to 1.
- Three **readings** of a curve, each the largest over the take's references:
  - (a) `tail`: the max over the last `TAIL_S` seconds minus the median of the
    first `OPEN_S` seconds (Smite79's idea; the concept only, its code is
    GPL-3.0 and is not used);
  - (b) `whole`: the max of the `SHORT`-frame rolling mean minus the
    whole-take median;
  - (c) `opening`: the median of the first `OPEN_S` seconds minus the median
    of the rest.
- **Synthetic positives**, built in memory and never written: the take's
  first image reference composited in at full frame (cover-fit, zoomed by
  `SYNTH_ZOOM` and shifted by `SYNTH_SHIFT`, so it never lands exactly on a
  fit's template) as a hard cut (`CUT_S`), a flash (`FLASH_FRAMES`) and a
  crossfade morph (`MORPH_S`), each at the opening, mid-shot and the tail.

    python bench/reference_leak.py scan WORKSPACE_ROOT [--workspace NAME ...]
        [--out reference-leak-scan.json] [--jobs N]
    python bench/reference_leak.py file VIDEO --reference IMAGE [...]
    python bench/reference_leak.py report SCAN.json --labels LABELS.json
        [--record RECORD.json]

`scan` walks each named workspace's `outputs/` read-only and writes only
`--out` (never inside the workspace root). A take is a video a run's manifest
lists under a step whose pipeline loads `MiniMaxAI/MiniMax-H3` and carries
`MiniMaxH3ImageReference` entries. The step is found in the run's realized
`workflow.json`, after its `for_each` groups are expanded (`dw.for_each`), with
the manifest's arguments over its variables. Each reference's file is
resolved: `asset:` in the workspace's then the shared `common` library,
`output:` with `dw.runs.resolve_output_reference`, and `from_previous_result`
as the named step's file in the same run's manifest.

`report` prints the record's tables. The labels file names the takes checked
by eye: `{"takes": [{"job", "workspace", "gallery_name", "label": "leak" |
"clean", "why"}]}`.
"""

import argparse
import concurrent.futures
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

WORK_W, WORK_H = 96, 54
OPEN_S = 2.0
TAIL_S = 2.0
SHORT = 3  # frames: reading (b)'s window, a flash's length

# (name, mode, box width share, box height share, vertical anchor). For a
# cover fit the anchor is where the crop sits in the overflow (0 top, 0.5
# centre); for a contain fit it is the box centre as a share of the height
FITS = (
    ("cover", "cover", 1.0, 1.0, 0.5),
    ("cover-upper", "cover", 1.0, 1.0, 0.2),
    ("full", "contain", 1.0, 1.0, 0.5),
    ("centre-0.7", "contain", 0.7, 0.7, 0.5),
    ("upper-0.5", "contain", 0.5, 0.5, 0.35),
)

READINGS = ("tail", "whole", "opening")
SHAPES = ("cut", "flash", "morph")
PLACES = ("opening", "mid", "tail")
CUT_S = 0.5
FLASH_FRAMES = 3
MORPH_S = 3.0
SYNTH_ZOOM = 1.08
SYNTH_SHIFT = (0.03, -0.02)  # x, y as shares of the frame

H3_MODEL = "MiniMaxAI/MiniMax-H3"
H3_IMAGE_REFERENCE = "diffusers.modular_pipelines.minimax_h3.MiniMaxH3ImageReference"
VIDEO_SUFFIXES = (".mp4", ".mov", ".webm", ".mkv")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


# ------------------------------------------------------------------ the measure


def _resize(image, width, height):
    import cv2

    return cv2.resize(
        np.asarray(image, dtype=np.float32),
        (width, height),
        interpolation=cv2.INTER_AREA,
    )


def fit(reference, mode, box_w, box_h, anchor, width=WORK_W, height=WORK_H):
    """(template, y0, x0): the grey reference fitted into a width x height
    frame one way, and the top-left corner of the rectangle it covers."""
    rh, rw = reference.shape
    if mode == "cover":
        scale = max(width / rw, height / rh)
        sw, sh = max(width, round(rw * scale)), max(height, round(rh * scale))
        scaled = _resize(reference, sw, sh)
        x = (sw - width) // 2
        y = int(round(anchor * (sh - height)))
        return scaled[y : y + height, x : x + width], 0, 0
    bw, bh = max(2, round(box_w * width)), max(2, round(box_h * height))
    scale = min(bw / rw, bh / rh)
    sw, sh = max(2, round(rw * scale)), max(2, round(rh * scale))
    x0 = (width - sw) // 2
    y0 = int(min(max(round(anchor * height - sh / 2), 0), height - sh))
    return _resize(reference, sw, sh), y0, x0


def fits_for(reference, width=WORK_W, height=WORK_H):
    """[(fit name, template, y0, x0)] for every entry of FITS."""
    return [
        (name, *fit(reference, mode, bw, bh, anchor, width, height))
        for name, mode, bw, bh, anchor in FITS
    ]


def _unit(rows):
    """Rows made zero-mean and unit-norm; a flat row stays all zero."""
    rows = rows - rows.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(rows, axis=-1, keepdims=True)
    return np.divide(rows, norm, out=np.zeros_like(rows), where=norm > 1e-6)


def score_curve(frames, fitted):
    """(curve, best fit index per frame): each frame's best normalized
    correlation with the reference over its fits."""
    frames = np.asarray(frames, dtype=np.float32)
    n = len(frames)
    scores = np.empty((len(fitted), n), dtype=np.float32)
    for i, (_, template, y0, x0) in enumerate(fitted):
        h, w = template.shape
        region = frames[:, y0 : y0 + h, x0 : x0 + w].reshape(n, -1)
        scores[i] = _unit(region) @ _unit(template.reshape(-1))
    return scores.max(axis=0), scores.argmax(axis=0)


def _window(fps, seconds, n):
    return int(min(max(1, round(seconds * (fps or 24.0))), n))


def readings(curve, fps):
    """{reading: {value, frame, time, peak}} for one reference's curve."""
    curve = np.asarray(curve, dtype=np.float64)
    n = len(curve)
    rate = fps or 24.0
    opening = _window(fps, OPEN_S, n)
    tail = _window(fps, TAIL_S, n)
    out = {}

    i = n - tail + int(np.argmax(curve[n - tail :]))
    out["tail"] = (curve[i] - np.median(curve[:opening]), i, curve[i])

    short = min(SHORT, n)
    rolled = np.convolve(curve, np.ones(short) / short, mode="valid")
    j = int(np.argmax(rolled))
    out["whole"] = (rolled[j] - np.median(curve), j + short // 2, rolled[j])

    head = float(np.median(curve[:opening]))
    rest = float(np.median(curve[opening:])) if opening < n else head
    out["opening"] = (head - rest, int(np.argmax(curve[:opening])), head)

    return {
        name: {
            "value": round(float(value), 4),
            "frame": int(frame),
            "time": round(frame / rate, 3),
            "peak": round(float(peak), 4),
        }
        for name, (value, frame, peak) in out.items()
    }


def score_take(frames, fitted_refs, fps):
    """Per reference curves and readings, and per reading the largest over the
    references (with which reference it came from)."""
    per_ref = []
    for fitted in fitted_refs:
        curve, best = score_curve(frames, fitted)
        per_ref.append({"curve": curve, "best": best, "readings": readings(curve, fps)})
    combined = {}
    for name in READINGS:
        k = max(
            range(len(per_ref)), key=lambda r: per_ref[r]["readings"][name]["value"]
        )
        found = dict(per_ref[k]["readings"][name])
        found["reference"] = k
        found["fit"] = fitted_refs[k][int(per_ref[k]["best"][found["frame"]])][0]
        combined[name] = found
    return per_ref, combined


# -------------------------------------------------------- synthetic positives


def event_alpha(shape, place, n, fps):
    """(alpha per frame, first frame, last frame) for one synthetic leak."""
    rate = fps or 24.0
    alpha = np.zeros(n, dtype=np.float32)
    if shape == "morph":
        length = int(min(n, max(2, round(MORPH_S * rate))))
        start = {"opening": 0, "mid": (n - length) // 2, "tail": n - length}[place]
        ramp = {
            "opening": np.linspace(1.0, 0.0, length),
            "mid": 1.0 - np.abs(np.linspace(-1.0, 1.0, length)),
            "tail": np.linspace(0.0, 1.0, length),
        }[place]
        alpha[start : start + length] = ramp
    else:
        length = FLASH_FRAMES if shape == "flash" else round(CUT_S * rate)
        length = int(min(n, max(1, length)))
        start = {"opening": 0, "mid": (n - length) // 2, "tail": n - length}[place]
        alpha[start : start + length] = 1.0
    return alpha, start, start + length - 1


def paste_of(reference, width=WORK_W, height=WORK_H):
    """The reference as a leak would show it: cover-fit to the whole frame,
    zoomed by SYNTH_ZOOM and shifted by SYNTH_SHIFT."""
    rh, rw = reference.shape
    scale = max(width / rw, height / rh) * SYNTH_ZOOM
    sw, sh = round(rw * scale), round(rh * scale)
    scaled = _resize(reference, sw, sh)
    x = int(min(max((sw - width) // 2 + round(SYNTH_SHIFT[0] * width), 0), sw - width))
    y = int(
        min(max((sh - height) // 2 + round(SYNTH_SHIFT[1] * height), 0), sh - height)
    )
    return scaled[y : y + height, x : x + width]


def composite(frames, paste, alpha):
    frames = np.asarray(frames, dtype=np.float32)
    a = alpha[:, None, None]
    return frames * (1.0 - a) + paste[None] * a


def synthetic(frames, references, fitted_refs, fps, which=0):
    """{shape/place: combined readings and the event's frames} with
    `references[which]` composited in, for every shape and place."""
    paste = paste_of(references[which], frames.shape[2], frames.shape[1])
    out = {}
    for shape in SHAPES:
        for place in PLACES:
            alpha, first, last = event_alpha(shape, place, len(frames), fps)
            _, combined = score_take(composite(frames, paste, alpha), fitted_refs, fps)
            for found in combined.values():
                found["hit"] = first - SHORT <= found["frame"] <= last + SHORT
            out[f"{shape}/{place}"] = {
                "first": first,
                "last": last,
                "readings": combined,
            }
    return out


# ---------------------------------------------------------------- files


def load_frames(path):
    """(frames (N, WORK_H, WORK_W) float32 grey, fps)."""
    from dw.media_readers import read_thumbnails_and_track

    thumbs, _, fps, *_ = read_thumbnails_and_track(str(path), WORK_W, WORK_H)
    if not thumbs:
        raise ValueError("no video frames")
    return np.stack(thumbs).astype(np.float32), fps


def load_reference(path):
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32)


def measure(video, reference_paths, with_synthetic=True):
    """Every number the record takes for one take and its references."""
    started = time.process_time()
    frames, fps = load_frames(video)
    references = [load_reference(p) for p in reference_paths]
    fitted_refs = [fits_for(r, frames.shape[2], frames.shape[1]) for r in references]
    per_ref, combined = score_take(frames, fitted_refs, fps)
    cpu = time.process_time() - started
    out = {
        "frames": len(frames),
        "fps": fps,
        "cpu_s": round(cpu, 3),
        "readings": combined,
        "per_reference": [
            {
                "readings": r["readings"],
                "curve": [round(float(v), 3) for v in r["curve"]],
            }
            for r in per_ref
        ],
    }
    if with_synthetic:
        started = time.process_time()
        out["synthetic"] = synthetic(frames, references, fitted_refs, fps)
        out["synthetic_cpu_s"] = round(time.process_time() - started, 3)
    return out


# ------------------------------------------------------------ the workspace walk


def _load_json(path):
    try:
        with open(path) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _resolve(value, variables, depth=0):
    """`value` with every 'variable:' string substituted, recursively."""
    if depth > 20:
        return value
    if isinstance(value, str) and value.startswith("variable:"):
        name = value[len("variable:") :]
        if name not in variables:
            return value
        return _resolve(variables[name], variables, depth + 1)
    if isinstance(value, dict):
        return {k: _resolve(v, variables, depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v, variables, depth + 1) for v in value]
    return value


def image_references(value):
    """Every MiniMaxH3ImageReference entry inside a (resolved) value."""
    found = []
    if isinstance(value, dict):
        if value.get("reference_type") == H3_IMAGE_REFERENCE:
            found.append(value)
        else:
            for v in value.values():
                found.extend(image_references(v))
    elif isinstance(value, list):
        for v in value:
            found.extend(image_references(v))
    return found


def h3_reference_steps(workflow, arguments):
    """{expanded step name: [image reference entries]} for the realized
    workflow's H3 pipeline steps that carry image references."""
    from dw.for_each import expand_for_each

    variables = dict((workflow or {}).get("variables") or {})
    variables.update(arguments or {})
    prepared = copy.deepcopy(workflow or {})
    for step in prepared.get("steps") or []:
        if isinstance(step, dict) and "for_each" in step:
            step["for_each"] = _resolve(step["for_each"], variables)
    expanded = expand_for_each(prepared)
    out = {}
    for step in expanded.get("steps") or []:
        pipeline = step.get("pipeline") if isinstance(step, dict) else None
        if not isinstance(pipeline, dict):
            continue
        model = _resolve(
            (pipeline.get("from_pretrained_arguments") or {}).get("model_name"),
            variables,
        )
        if model != H3_MODEL:
            continue
        refs = image_references(_resolve(pipeline.get("arguments") or {}, variables))
        if refs:
            out[step.get("name")] = refs
    return out


def resolve_reference(entry, run_dir, outputs, asset_roots, step_files):
    """(path or None, how) for one reference entry."""
    source = entry.get("from_previous_result")
    if isinstance(source, str):
        for name in step_files.get(source, []):
            if name.lower().endswith(IMAGE_SUFFIXES):
                for candidate in (run_dir / name, outputs / name):
                    if candidate.is_file():
                        return str(candidate), f"previous_result:{source}"
        return None, f"previous_result:{source} (no image file)"
    ref = entry.get("from_file")
    if not isinstance(ref, str):
        return None, "no from_file"
    if ref.startswith("asset:"):
        name = ref[len("asset:") :]
        for root in asset_roots:
            candidate = (root / name).resolve()
            if root.resolve() in candidate.parents and candidate.is_file():
                return str(candidate), ref
        return None, f"{ref} (not found)"
    if ref.startswith("output:"):
        from dw.runs import resolve_output_reference

        try:
            return resolve_output_reference(ref, root=str(outputs)), ref
        except Exception as error:
            return None, f"{ref} ({type(error).__name__})"
    return None, f"{ref} (not an asset: or output: reference)"


def workspace_dir(root, name):
    return root if name == "default" else root / name


def run_takes(run_dir, outputs, asset_roots, workspace):
    """Every take one run directory holds, with its references resolved."""
    manifest = _load_json(run_dir / "manifest.json") or {}
    workflow = _load_json(run_dir / "workflow.json")
    if not workflow or not manifest:
        return []
    try:
        steps = h3_reference_steps(workflow, manifest.get("arguments"))
    except Exception as error:
        print(f"warning: {run_dir}: {type(error).__name__}: {error}", file=sys.stderr)
        return []
    if not steps:
        return []
    step_files = {
        entry.get("step"): entry.get("files") or []
        for entry in manifest.get("steps") or []
    }
    takes = []
    for entry in manifest.get("steps") or []:
        refs = steps.get(entry.get("step"))
        if not refs:
            continue
        resolved = [
            resolve_reference(r, run_dir, outputs, asset_roots, step_files)
            for r in refs
        ]
        for name in entry.get("files") or []:
            if not name.lower().endswith(VIDEO_SUFFIXES):
                continue
            path = run_dir / name
            if not path.is_file():
                path = outputs / name
            if not path.is_file():
                continue
            takes.append(
                {
                    "workspace": workspace,
                    "gallery_name": str(path.relative_to(outputs)),
                    "path": str(path),
                    "run": manifest.get("run_id") or run_dir.name,
                    "workflow": (manifest.get("workflow") or {}).get("identity")
                    or (manifest.get("workflow") or {}).get("id"),
                    "step": entry.get("step"),
                    "references": [how for _, how in resolved],
                    "reference_paths": [p for p, _ in resolved if p],
                    "unresolved": [how for p, how in resolved if not p],
                }
            )
    return takes


def walk(root, names):
    takes = []
    for name in names:
        home = workspace_dir(root, name)
        outputs = home / "outputs"
        if not outputs.is_dir():
            print(f"warning: no outputs for workspace {name}", file=sys.stderr)
            continue
        asset_roots = [home / "assets", root / "common" / "assets"]
        for dirpath, dirnames, filenames in os.walk(outputs):
            dirnames.sort()
            if "manifest.json" in filenames:
                takes.extend(run_takes(Path(dirpath), outputs, asset_roots, name))
    return takes


def _measure_take(take):
    if not take["reference_paths"]:
        return {"error": "no reference resolved"}
    try:
        return measure(take["path"], take["reference_paths"])
    except Exception as error:  # a broken file is a row, not a crash
        return {"error": f"{type(error).__name__}: {error}"}


def scan(root, names, out, jobs):
    takes = walk(root, names)
    print(f"{len(takes)} Ref2VA takes", file=sys.stderr)
    with concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as pool:
        for done, (take, result) in enumerate(
            zip(takes, pool.map(_measure_take, takes, chunksize=1)), 1
        ):
            take.update(result)
            if done % 25 == 0:
                print(f"  {done}/{len(takes)}", file=sys.stderr)
    with open(out, "w") as handle:
        json.dump(
            {
                "root": str(root),
                "workspaces": names,
                "settings": settings(),
                "takes": takes,
            },
            handle,
        )
    print(f"wrote {out}", file=sys.stderr)


def settings():
    return {
        "work_size": [WORK_W, WORK_H],
        "open_s": OPEN_S,
        "tail_s": TAIL_S,
        "short_frames": SHORT,
        "fits": [list(f) for f in FITS],
        "cut_s": CUT_S,
        "flash_frames": FLASH_FRAMES,
        "morph_s": MORPH_S,
        "synth_zoom": SYNTH_ZOOM,
        "synth_shift": list(SYNTH_SHIFT),
    }


# ---------------------------------------------------------------------- report


def separation(positives, negatives):
    """(threshold, margin) splitting every positive above every negative, or
    (None, margin) when the lowest positive is not above the highest
    negative; margin = lowest positive - highest negative."""
    if not positives or not negatives:
        return None, None
    low, high = min(positives), max(negatives)
    margin = round(low - high, 4)
    if margin <= 0:
        return None, margin
    return round((low + high) / 2, 4), margin


def _key(take):
    return (take["workspace"], take["gallery_name"])


def labelled(data, labels):
    """[(label entry, take)] for every label the scan has a measured take for."""
    by_key = {_key(t): t for t in data["takes"]}
    out = []
    for label in labels["takes"]:
        take = by_key.get((label["workspace"], label["gallery_name"]))
        if take is None or "readings" not in take:
            print(f"warning: no measured take for {label}", file=sys.stderr)
            continue
        out.append((label, take))
    return out


def summary(data, labels):
    """The record's numbers: per reading and shape/place, the separation of
    the synthetic positives (on the clean labelled takes) and the real leaks
    from the clean labelled takes; and where the unlabelled corpus falls."""
    pairs = labelled(data, labels)
    clean = [t for lab, t in pairs if lab["label"] == "clean"]
    leaks = [t for lab, t in pairs if lab["label"] == "leak"]
    out = {"cells": {}, "real": {}, "corpus": {}}
    for reading in READINGS:
        negatives = [t["readings"][reading]["value"] for t in clean]
        for shape in SHAPES:
            for place in PLACES:
                found = [
                    t["synthetic"][f"{shape}/{place}"]["readings"][reading]
                    for t in clean
                    if "synthetic" in t
                ]
                values = [f["value"] for f in found]
                threshold, margin = separation(values, negatives)
                out["cells"][f"{reading}/{shape}/{place}"] = {
                    "positives": len(values),
                    "lowest_positive": min(values) if values else None,
                    "highest_negative": max(negatives) if negatives else None,
                    "threshold": threshold,
                    "margin": margin,
                    "hits": sum(f["hit"] for f in found),
                }
        real = [t["readings"][reading]["value"] for t in leaks]
        threshold, margin = separation(real, negatives)
        out["real"][reading] = {"threshold": threshold, "margin": margin}
        rest = [
            t["readings"][reading]["value"]
            for t in data["takes"]
            if "readings" in t and _key(t) not in {_key(p) for _, p in pairs}
        ]
        if rest:
            out["corpus"][reading] = {
                "takes": len(rest),
                "p50": round(float(np.percentile(rest, 50)), 4),
                "p90": round(float(np.percentile(rest, 90)), 4),
                "p99": round(float(np.percentile(rest, 99)), 4),
                "max": round(float(max(rest)), 4),
            }
    return out


def _fmt(value):
    return "-" if value is None else f"{value:.3f}"


def report(data, labels):
    """The record's tables as markdown lines."""
    pairs = labelled(data, labels)
    numbers = summary(data, labels)
    lines = ["### Labelled takes", ""]
    lines.append(
        "| Job | Label | Workspace | Take | Refs | Frames "
        + "".join(f"| {r}: value @ s (peak, fit) " for r in READINGS)
        + "| CPU s |"
    )
    lines.append("|---|---|---|---|---|---" + "|---" * len(READINGS) + "|---|")
    for label, take in pairs:
        cells = "".join(
            f"| {take['readings'][r]['value']:.3f} @ {take['readings'][r]['time']:.2f} "
            f"({take['readings'][r]['peak']:.2f}, ref {take['readings'][r]['reference'] + 1}"
            f" {take['readings'][r]['fit']}) "
            for r in READINGS
        )
        lines.append(
            f"| `{label['job']}` | {label['label']} | {take['workspace']} "
            f"| `{Path(take['gallery_name']).name}` | {len(take['reference_paths'])} "
            f"| {take['frames']} {cells}| {take['cpu_s']:.2f} |"
        )
    lines += ["", "### Synthetic positives against the clean labelled takes", ""]
    lines.append(
        "| Reading | Shape | Place | Positives | Lowest positive | Highest clean "
        "| Threshold | Margin | Peak in the event |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for key, cell in numbers["cells"].items():
        reading, shape, place = key.split("/")
        verdict = (
            _fmt(cell["threshold"])
            if cell["threshold"] is not None
            else "doesn't separate"
        )
        lines.append(
            f"| {reading} | {shape} | {place} | {cell['positives']} "
            f"| {_fmt(cell['lowest_positive'])} | {_fmt(cell['highest_negative'])} "
            f"| {verdict} | {_fmt(cell['margin'])} | {cell['hits']}/{cell['positives']} |"
        )
    lines += ["", "### The real leak against the clean labelled takes", ""]
    lines.append("| Reading | Threshold | Margin |")
    lines.append("|---|---|---|")
    for reading, cell in numbers["real"].items():
        verdict = (
            _fmt(cell["threshold"])
            if cell["threshold"] is not None
            else "doesn't separate"
        )
        lines.append(f"| {reading} | {verdict} | {_fmt(cell['margin'])} |")
    lines += ["", "### The unlabelled corpus", ""]
    lines.append("| Reading | Takes | p50 | p90 | p99 | Max |")
    lines.append("|---|---|---|---|---|---|")
    for reading, cell in numbers["corpus"].items():
        lines.append(
            f"| {reading} | {cell['takes']} | {cell['p50']:.3f} | {cell['p90']:.3f} "
            f"| {cell['p99']:.3f} | {cell['max']:.3f} |"
        )
    for reading in READINGS:
        lines += ["", f"### Highest {reading} readings in the scan", ""]
        lines.append("| Workspace | Take | Value | Time s | Peak | Ref | Fit |")
        lines.append("|---|---|---|---|---|---|---|")
        ranked = sorted(
            (t for t in data["takes"] if "readings" in t),
            key=lambda t: -t["readings"][reading]["value"],
        )
        for t in ranked[:8]:
            f = t["readings"][reading]
            lines.append(
                f"| {t['workspace']} | `{t['gallery_name']}` | {f['value']:.3f} "
                f"| {f['time']:.2f} | {f['peak']:.2f} | {f['reference'] + 1} | {f['fit']} |"
            )
    cpu = [t["cpu_s"] for t in data["takes"] if "cpu_s" in t]
    if cpu:
        lines += [
            "",
            f"CPU per take (decode + score, no synthetic): median {np.median(cpu):.2f} s, "
            f"max {max(cpu):.2f} s over {len(cpu)} takes.",
        ]
    return lines


def _relative(value, root):
    """`value` with every path under `root` written relative to it, so a
    committed record names no machine's home directory."""
    if isinstance(value, dict):
        return {k: _relative(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [_relative(v, root) for v in value]
    if isinstance(value, str) and root and value.startswith(root + "/"):
        return value[len(root) + 1 :]
    return value


def record(data, labels):
    """The record's JSON: the settings, the labelled takes in full, the
    summary, and the corpus without its curves; paths relative to the
    scanned root."""
    keys = {(lab["workspace"], lab["gallery_name"]) for lab in labels["takes"]}
    corpus = []
    for take in data["takes"]:
        if _key(take) in keys:
            continue
        slim = {
            k: v for k, v in take.items() if k not in ("per_reference", "synthetic")
        }
        corpus.append(slim)
    root = str(data.get("root") or "")
    return _relative(
        {
            "paths": "relative to the scanned workspace root",
            "settings": data.get("settings") or settings(),
            "labels": labels["takes"],
            "labelled": [take for _, take in labelled(data, labels)],
            "summary": summary(data, labels),
            "corpus": corpus,
        },
        root,
    )


# ------------------------------------------------------------------------ main


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("scan")
    s.add_argument("root", type=Path)
    s.add_argument("--workspace", action="append")
    s.add_argument("--out", default="/tmp/reference-leak-scan.json")
    s.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    f = sub.add_parser("file")
    f.add_argument("video")
    f.add_argument("--reference", action="append", required=True)
    f.add_argument("--no-synthetic", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("json")
    r.add_argument("--labels", required=True)
    r.add_argument("--record")
    args = parser.parse_args(argv)

    if args.command == "scan":
        root = args.root.resolve()
        out = Path(args.out).resolve()
        if root in out.parents:
            parser.error("--out must not be inside the workspace root")
        scan(root, args.workspace or ["default"], out, args.jobs)
    elif args.command == "file":
        result = measure(args.video, args.reference, not args.no_synthetic)
        for ref in result["per_reference"]:
            ref.pop("curve")
        print(json.dumps(result, indent=1))
    else:
        with open(args.json) as handle:
            data = json.load(handle)
        with open(args.labels) as handle:
            labels = json.load(handle)
        print("\n".join(report(data, labels)))
        if args.record:
            with open(args.record, "w") as handle:
                json.dump(record(data, labels), handle, indent=1)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    main()
