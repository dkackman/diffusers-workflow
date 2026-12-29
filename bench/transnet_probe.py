"""TransNetV2 probe (#2278 stage 1, #2285): does a trained shot-boundary network
find the dissolves and wipes #2240 labelled, without flagging clean clips?

The network is a third-party ONNX file, run on the CPU by onnxruntime in a
bench-only venv. dw doesn't use it. The file is refused unless its SHA-256 is
`WEIGHTS_SHA256`, and none of the author's code is used.

    python -I bench/transnet_probe.py scan LABELS.json --root WORKSPACE_ROOT
        --weights transnetv2.onnx [--out transnet-probe.json] [--jobs N]
        [--control-only]
    python bench/transnet_probe.py report transnet-probe.json
        --labels LABELS.json --baseline hidden-transitions.json

`scan` runs the control first: 20 joins made in memory from clean clips
(`control_plan`). If the control fails, no labelled clip is scored. Otherwise it
measures every clip of LABELS.json (`bench/records/hidden-transitions-labels.json`),
read-only, and writes only `--out`. `report` prints the record's tables from
JSON alone; the gate and its counting are `hidden_transitions.gate`'s, and
`--baseline` is #2240's measurements, recounted on the same clips.
"""

import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hidden_transitions import KINDS, TOLERANCE, found, gate, ranges, read_frames  # noqa: E402

WEIGHTS_REPO = "elya5/transnetv2"
WEIGHTS_REVISION = "e1cfcb717af91e41ffb84b5fd851505682c576ee"
WEIGHTS_SHA256 = "c4d54a682bace32f25136ef83ca2c9d403e8f8193775efeb995172a0d95a8e0c"

# The graph's outputs, both already through a sigmoid. `534` is `cls_layer1`,
# the centre frame of a transition; `535` is `cls_layer2`, every frame of one.
OUTPUTS = {"centre": "534", "every": "535"}

SIZE = (48, 27)
WINDOW, STEP, EDGE = 100, 50, 25  # keep the middle STEP frames of each WINDOW
THRESHOLD = 0.5

CONTROL_PAIRS = 20
CONTROL_FRAMES = 110
CONTROL_DISSOLVE = 15
CONTROL_SHORTEST = 90  # frames a clip needs to be picked for a join
CONTROL_NEEDS = {"cut": 9, "dissolve": 8}

RUN_FOLDER = re.compile(r"\d{8}-\d{6}-[0-9a-f]+")


# ------------------------------------------------------------------ the network


def load_weights(path):
    """The file's bytes, once their SHA-256 is the pinned one."""
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != WEIGHTS_SHA256:
        raise ValueError(f"{path}: SHA-256 {digest}, expected {WEIGHTS_SHA256}")
    return data


def load_network(path):
    """window -> (centre, every): 100 frames in, 100 scores out of each output.
    One thread, on the CPU."""
    data = load_weights(path)
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(
        data, options, providers=["CPUExecutionProvider"]
    )

    def network(window):
        scores = session.run(list(OUTPUTS.values()), {"input": window[None]})
        return tuple(s.reshape(-1) for s in scores)

    return network


def thumbnails(frames_rgb):
    """The frames as (n, 27, 48, 3) uint8. Pillow's bicubic widens its filter
    when shrinking, as the ffmpeg scaling upstream uses does."""
    from PIL import Image

    return np.stack(
        [
            np.asarray(Image.fromarray(f).resize(SIZE, Image.Resampling.BICUBIC))
            for f in frames_rgb
        ]
    )


def windows(thumbs):
    """The clip's (100, 27, 48, 3) float32 windows, 0-255. The first frame is
    repeated before the clip and the last after it, so the middle 50 frames of
    all windows, end to end, start with the clip's own frames."""
    count = len(thumbs)
    after = EDGE + (-count % STEP)
    index = np.pad(np.arange(count), (EDGE, after), mode="edge")
    starts = range(0, len(index) - WINDOW + 1, STEP)
    return [thumbs[index[s : s + WINDOW]].astype(np.float32) for s in starts]


def scores(network, thumbs):
    """{"centre", "every"}: one score per frame of the clip, from each output."""
    if not len(thumbs):
        raise ValueError("no frames")
    kept = [
        [side[EDGE : EDGE + STEP] for side in network(window)]
        for window in windows(thumbs)
    ]
    return {
        name: np.concatenate(parts)[: len(thumbs)]
        for name, parts in zip(OUTPUTS, zip(*kept))
    }


def runs(values):
    """Each run of frames above THRESHOLD, reported at its highest frame."""
    above = np.concatenate([[False], np.asarray(values) > THRESHOLD, [False]])
    edges = np.flatnonzero(above[1:] != above[:-1])
    out = []
    for first, end in zip(edges[::2], edges[1::2]):
        peak = first + int(np.argmax(values[first:end]))
        out.append(
            {
                "frame": int(peak),
                "score": round(float(values[peak]), 3),
                "first": int(first),
                "last": int(end - 1),
            }
        )
    return out


def reduce_scores(by_output, spans=()):
    """What is kept of a clip's scores: per output, its runs, its highest score
    and the highest one within TOLERANCE of a labelled range."""
    out = {}
    for name, values in by_output.items():
        near = [
            float(values[max(low - TOLERANCE, 0) : high + TOLERANCE + 1].max())
            for low, high in spans
        ]
        out[name] = {
            "runs": runs(values),
            "highest": round(float(values.max()), 3),
            "at": int(np.argmax(values)),
            "in_range": round(max(near), 3) if near else None,
        }
    return out


# ------------------------------------------------------------------ the control


def workflow_folder(path):
    """The folder a clip's workflow writes its runs to: all before the run's."""
    parts = Path(path).parts
    for index, part in enumerate(parts):
        if RUN_FOLDER.fullmatch(part):
            return "/".join(parts[:index])
    return "/".join(parts[:-1])


def control_plan(clips):
    """The 20 joins. Each workflow folder, in name order, gives its first clean
    clip of CONTROL_SHORTEST frames or more; the first 20 are joined to the next
    20, so no clip is used twice. Even joins are cuts and odd ones dissolves,
    and where the join starts moves by 4 frames from one of a kind to the next."""
    chosen = {}
    for clip in sorted(clips, key=lambda c: c["id"]):
        if clip["label"] == "clean" and clip["frames"] >= CONTROL_SHORTEST:
            chosen.setdefault(workflow_folder(clip["path"]), clip)
    picked = [chosen[folder] for folder in sorted(chosen)]
    if len(picked) < 2 * CONTROL_PAIRS:
        raise ValueError(f"{len(picked)} workflow folders, need {2 * CONTROL_PAIRS}")
    return [
        {
            "id": f"J{i + 1:02d}",
            "kind": ("cut", "dissolve")[i % 2],
            "a": picked[i]["id"],
            "b": picked[i + CONTROL_PAIRS]["id"],
            "paths": [picked[i]["path"], picked[i + CONTROL_PAIRS]["path"]],
            "at": 30 + 4 * (i // 2),
        }
        for i in range(CONTROL_PAIRS)
    ]


def join(kind, a, b, at):
    """(thumbnails, [first, last]) of a's opening frames joined to b's at frame
    `at`. Joined after the resize: the clips' frame sizes differ."""
    mixed = CONTROL_DISSOLVE if kind == "dissolve" else 0
    out = []
    for i in range(CONTROL_FRAMES):
        weight = np.clip((i - at + 1) / (mixed + 1), 0, 1) if mixed else i >= at
        left = a[min(i, at + mixed)].astype(np.float32)
        right = b[max(i - at, 0)].astype(np.float32)
        out.append(np.rint(left * (1 - weight) + right * weight).astype(np.uint8))
    return np.stack(out), [at, at + mixed - 1] if mixed else [at - 1, at]


def hits(item, output="centre"):
    """True when one of a join's runs peaks within TOLERANCE of the join."""
    low, high = item["range"]
    return any(
        low - TOLERANCE <= run["frame"] <= high + TOLERANCE
        for run in item["measured"][output]["runs"]
    )


def control_counts(control):
    """{kind: (found, joins)} on the gated output."""
    return {
        kind: (
            sum(hits(c) for c in control if c["kind"] == kind),
            sum(c["kind"] == kind for c in control),
        )
        for kind in CONTROL_NEEDS
    }


def control_passes(control):
    counts = control_counts(control)
    return all(counts[kind][0] >= need for kind, need in CONTROL_NEEDS.items())


# --------------------------------------------------------------------- the scan

_network = None


def _start(weights):
    global _network
    import cv2

    cv2.setNumThreads(1)
    _network = load_network(weights)


def _measure_join(item, root):
    a, b = (
        thumbnails(read_frames(Path(root) / p)[:CONTROL_SHORTEST])
        for p in item["paths"]
    )
    thumbs, item["range"] = join(item["kind"], a, b, item["at"])
    item["measured"] = reduce_scores(scores(_network, thumbs), [item["range"]])
    return item


def _measure_clip(clip, root):
    try:
        begin = time.process_time()
        thumbs = thumbnails(read_frames(Path(root) / clip["path"]))
        read = time.process_time()
        by_output = scores(_network, thumbs)
        done = time.process_time()
        measured = reduce_scores(by_output, ranges(clip))
        measured["frames"] = len(thumbs)
        measured["cpu_read"] = round(read - begin, 2)
        measured["cpu_network"] = round(done - read, 2)
    except Exception as e:
        measured = {"error": f"{type(e).__name__}: {e}"}
    return {**clip, "measured": measured}


def scan(labels_path, root, weights, out, jobs, control_only=False):
    clips = json.loads(Path(labels_path).read_text())
    load_weights(weights)
    result = {
        "weights": f"{WEIGHTS_REPO}@{WEIGHTS_REVISION}",
        "sha256": WEIGHTS_SHA256,
        "threshold": THRESHOLD,
    }
    with concurrent.futures.ProcessPoolExecutor(
        jobs, initializer=_start, initargs=(str(weights),)
    ) as pool:
        plan = control_plan(clips)
        result["control"] = list(pool.map(_measure_join, plan, [root] * len(plan)))
        trusted = control_passes(result["control"])
        print(f"control {control_counts(result['control'])}: passes={trusted}")
        if trusted and not control_only:
            result["clips"] = list(
                pool.map(_measure_clip, clips, [root] * len(clips), chunksize=1)
            )
            for clip in result["clips"]:
                if "error" in clip["measured"]:
                    print(f"{clip['id']}: {clip['measured']['error']}", file=sys.stderr)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(f"{len(result.get('clips', []))} clips -> {out}")


# ------------------------------------------------------------------- the report


def as_kinds(clip, output):
    """The clip in the shape `hidden_transitions.gate` counts. The network names
    no kind, so all three see the same runs."""
    found_runs = clip["measured"][output]["runs"]
    events = [{**run, "fires": True} for run in found_runs]
    measured = {"dissolve": events, "wipe": events}
    measured["hard jump"] = [run["frame"] for run in found_runs]
    return {**clip, "measured": measured}


def outcome(clip):
    """What the gated output did on one clip, in the table's words."""
    fired = bool(clip["measured"]["centre"]["runs"])
    if clip["label"] in KINDS:
        return "found" if found(as_kinds(clip, "centre"), clip["label"]) else "missed"
    if clip["label"] == "clean":
        return "false alarm" if fired else "quiet"
    return "not scored, fired" if fired else "not scored"


def _runs_text(measured):
    return (
        ", ".join(
            f"{r['frame']} ({r['score']:.2f}, {r['first']}-{r['last']})"
            for r in measured["runs"]
        )
        or "-"
    )


def _counts(g):
    return (
        f"{len(g['found'])} of {g['examples']} | {len(g['false'])} of {g['clean']}"
        f" ({len(g['false']) / max(g['clean'], 1):.1%}) | {len(g['false_rex_fight'])}"
    )


def report_control(control):
    print("**Control**\n")
    print("| joins | found | needed |\n|---|---|---|")
    for kind, (count, total) in control_counts(control).items():
        print(f"| {kind} | {count} of {total} | {CONTROL_NEEDS[kind]} |")
    print("\n| join | kind | from | range | gated output | second output | result |")
    print("|---|---|---|---|---|---|---|")
    for c in control:
        low, high = c["range"]
        print(
            f"| {c['id']} | {c['kind']} | {c['a']} + {c['b']} | {low}-{high}"
            f" | {_runs_text(c['measured']['centre'])}"
            f" | {_runs_text(c['measured']['every'])}"
            f" | {'found' if hits(c) else 'missed'} |"
        )
    print()


def report_gate(clips, baseline):
    """The gated counts beside #2240's, then the second output's."""
    ids = {c["id"] for c in clips}
    before = [c for c in baseline if c["id"] in ids and "error" not in c["measured"]]
    print("**Gate**\n")
    print("| kind | measure | found | clean clips flagged | rex-fight | verdict |")
    print("|---|---|---|---|---|---|")
    centre = [as_kinds(c, "centre") for c in clips]
    for kind in KINDS:
        for name, chosen in (("TransNetV2", centre), ("#2240", before)):
            g = gate(chosen, kind)
            print(f"| {kind} | {name} | {_counts(g)} | {g['verdict']} |")
    for kind in KINDS:
        g = gate(centre, kind)
        print(f"\n{kind} missed: {', '.join(g['missed']) or 'none'}")
    print(f"\nFalse alarms: {', '.join(g['false']) or 'none'}\n")
    print("**Second output, not gated**\n")
    print("| kind | found | clean clips flagged | rex-fight |\n|---|---|---|---|")
    every = [as_kinds(c, "every") for c in clips]
    for kind in KINDS:
        print(f"| {kind} | {_counts(gate(every, kind))} |")
    print(f"\nFalse alarms: {', '.join(gate(every, 'wipe')['false']) or 'none'}\n")


def report_cpu(clips):
    read = np.array([c["measured"]["cpu_read"] for c in clips])
    network = np.array([c["measured"]["cpu_network"] for c in clips])
    frames = sum(c["measured"]["frames"] for c in clips)
    print("**CPU seconds per clip**\n")
    print("| part | median | highest | total | per 100 frames |\n|---|---|---|---|---|")
    for name, part in (
        ("decode and resize", read),
        ("network", network),
        ("both", read + network),
    ):
        print(
            f"| {name} | {np.median(part):.2f} | {part.max():.2f} | {part.sum():.0f}"
            f" | {100 * part.sum() / frames:.2f} |"
        )
    print()


def report_clips(clips):
    print("**Every clip**\n")
    print(
        "| id | label | rex-fight | range | gated output | highest | highest in range"
        " | second output | result | CPU s |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for clip in clips:
        m = clip["measured"]
        span = ", ".join(f"{low}-{high}" for low, high in ranges(clip)) or "-"
        start = (
            f"| {clip['id']} | {clip['label']} | {'yes' if clip['rex_fight'] else '-'}"
        )
        if "error" in m:
            print(f"{start} | {span} | - | - | - | - | not read: {m['error']} | - |")
            continue
        centre = m["centre"]
        inside = "-" if centre["in_range"] is None else f"{centre['in_range']:.2f}"
        print(
            f"{start} | {span} | {_runs_text(centre)}"
            f" | {centre['highest']:.2f} at {centre['at']} | {inside}"
            f" | {_runs_text(m['every'])} | {outcome(clip)}"
            f" | {m['cpu_read'] + m['cpu_network']:.2f} |"
        )


def report(path, labels_path, baseline_path):
    result = json.loads(Path(path).read_text())
    report_control(result["control"])
    if not control_passes(result["control"]):
        print("Conversion not trusted: no verdict on the network.")
        return
    clips = result.get("clips", [])
    labelled = {c["id"] for c in json.loads(Path(labels_path).read_text())}
    absent = sorted(labelled - {c["id"] for c in clips})
    unread = [c["id"] for c in clips if "error" in c["measured"]]
    print(f"{len(clips)} of {len(labelled)} labelled clips scanned.")
    print(f"Not scanned: {', '.join(absent) or 'none'}")
    print(f"Not read, left out of every count: {', '.join(unread) or 'none'}")
    read = [c for c in clips if "error" not in c["measured"]]
    odd = [c["id"] for c in read if c["measured"]["frames"] != c["frames"]]
    print(f"Frame count differs from the label's: {', '.join(odd) or 'none'}\n")
    if read:
        report_gate(read, json.loads(Path(baseline_path).read_text()))
        report_cpu(read)
    report_clips(clips)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    scan_args = commands.add_parser("scan")
    scan_args.add_argument("labels")
    scan_args.add_argument("--root", required=True)
    scan_args.add_argument("--weights", required=True)
    scan_args.add_argument("--out", default="/tmp/transnet-probe.json")
    scan_args.add_argument("--jobs", type=int, default=8)
    scan_args.add_argument("--control-only", action="store_true")
    report_args = commands.add_parser("report")
    report_args.add_argument("results")
    report_args.add_argument("--labels", required=True)
    report_args.add_argument("--baseline", required=True)
    args = parser.parse_args()
    if args.command == "scan":
        scan(
            args.labels, args.root, args.weights, args.out, args.jobs, args.control_only
        )
    else:
        report(args.results, args.labels, args.baseline)


if __name__ == "__main__":
    main()
