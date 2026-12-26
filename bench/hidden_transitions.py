"""Hidden-transition probe (#2234 stage 1, #2240): does a clip that should be
one continuous shot join its two stills with a cut, a dissolve or a wipe, and
which of the three can be measured reliably enough to tell a caller about?

Three measures, one per kind. Each answers "the clip fires, at this frame":

- **Hard jump** - `dw.tasks.scene_cuts.content_cuts` then `lasting_cuts`,
  unchanged. The reported frame is the cut's own index.
- **Dissolve** - for a window (a, b) of the clip, how well the frames between
  are a *blend* of a and b, against how well they are either picture moved a
  little (`dissolve_score`), and how much fine detail they lose, as two
  pictures averaged over each other do and a moving one doesn't (`detail_dip`).
- **Wipe or split** - for the same windows, how well each cell of a frame
  between matches a *or* b, with one straight boundary between the two sides
  that travels from one side to the other (`wipe_score`).

Both windowed measures work on 64x36 RGB thumbnails in 4x4-pixel cells. A
cell's cost against another frame is its smallest mean absolute difference
over shifts of up to 3 pixels (`cell_costs`), so ordinary movement costs little.
A window counts only when enough of its cells changed from a to b, by more than
the clip's own movement over a few frames or a change of light explains.

    python bench/hidden_transitions.py scan LABELS.json --root WORKSPACE_ROOT
        [--out hidden-transitions.json] [--jobs N]
    python bench/hidden_transitions.py file VIDEO [VIDEO ...]
    python bench/hidden_transitions.py report hidden-transitions.json

LABELS.json is a list of clips labelled by eye before any measure ran
(`bench/records/hidden-transitions-labels.json`): `id`, `path` under the
workspace root, `label`, `range` (first and last frame, or a list of those) and
the `keyframe`, `rex_fight` and `top_up` flags. `scan` opens the clips read-only
and writes only `--out`. `report` applies the gate and prints the record's
tables from the JSON alone.
"""

import argparse
import concurrent.futures
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

THUMB = (64, 36)
CELL = 4
SHIFT_X, SHIFT_Y = 3, 2  # pixels of a thumbnail a cell may move and still match
WINDOWS = (8, 12, 16, 24, 32, 40, 52)  # b - a, in frames
CENTRE_STEP = 2
MIDDLES = 7  # frames looked at between a and b

# A cell changed from a to b: its cost is over CHANGE_FLOOR (0-255) and over
# CHANGE_MOTION times the clip's median cell cost across MOTION_LAG frames
CHANGE_FLOOR = 10.0
CHANGE_MOTION = 1.5
MOTION_LAG = 4
DISSOLVE_SHARE = 0.15  # the share of cells a window needs changed, by kind
WIPE_SHARE = 0.3

EXPLAINED = 0.4  # a cell is one side's when that side costs < this x the other
MIXED = (0.12, 0.88)  # a frame is mixed when the b share of it is inside this
WIPE_MIXED = 2  # frames of a window that must be mixed, so a cut is no wipe
DISSOLVE_MIXED = 3
BACKWARD = 0.08  # how far the b share may fall between two middle frames

# Set on synthetic joins and unlabelled clips, before the labelled ones ran
WIPE_FIRES = 0.6
DISSOLVE_FIRES = 0.3
DISSOLVE_DIP = 0.1  # the detail a dissolve's mixed frames lose (`detail_dip`)
WIDE_SHARE, WIDE_DIP = 0.4, 0.05  # less is enough when this much changed

# The gate (plan v2, stage 1)
KINDS = ("hard jump", "dissolve", "wipe")
MIN_EXAMPLES = 5
MIN_FOUND = 0.8
TOLERANCE = 3
MAX_CLEAN = 0.03


# ----------------------------------------------------------------- the measures


def thumbnails(frames_rgb):
    """The frames as (n, 36, 64, 3) float32 thumbnails, 0-255."""
    import cv2

    return np.stack(
        [cv2.resize(f, THUMB, interpolation=cv2.INTER_AREA) for f in frames_rgb]
    ).astype(np.float32)


def cell_costs(thumbs, pairs):
    """For each (x, y) of `pairs`, what each cell of frame x costs to find in
    frame y: (len(pairs), 9, 16), the smallest mean absolute difference over
    the allowed shifts."""
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    _, height, width, _ = thumbs.shape
    padded = np.pad(
        thumbs, ((0, 0), (SHIFT_Y, SHIFT_Y), (SHIFT_X, SHIFT_X), (0, 0)), mode="edge"
    )
    out = np.full((len(pairs), height // CELL, width // CELL), np.inf, dtype=np.float32)
    for start in range(0, len(pairs), 256):
        chunk = pairs[start : start + 256]
        x = thumbs[chunk[:, 0]]
        y = padded[chunk[:, 1]]
        best = out[start : start + 256]
        for dy in range(2 * SHIFT_Y + 1):
            for dx in range(2 * SHIFT_X + 1):
                diff = np.abs(x - y[:, dy : dy + height, dx : dx + width]).mean(axis=3)
                cells = diff.reshape(len(chunk), height // CELL, CELL, -1, CELL)
                np.minimum(best, cells.mean(axis=(2, 4)), out=best)
    return out


def relit(frames, like):
    """`frames` with each frame's mean and contrast per colour channel set to
    those of the frame of `like` beside it, so a light change is no change."""
    axes = (1, 2)
    spread = like.std(axis=axes, keepdims=True) / np.maximum(
        frames.std(axis=axes, keepdims=True), 1.0
    )
    centred = frames - frames.mean(axis=axes, keepdims=True)
    return np.clip(centred * spread + like.mean(axis=axes, keepdims=True), 0, 255)


def changes(thumbs, ends):
    """How much each cell changed over each window (a, b): the cheaper of the
    two directions, with a relit to b's light."""
    a, b = (thumbs[list(side)] for side in zip(*ends))
    both = np.concatenate([relit(a, b), b])
    count = len(ends)
    there = [(i, i + count) for i in range(count)]
    back = [(j, i) for i, j in there]
    return np.minimum(cell_costs(both, there), cell_costs(both, back))


def ordinary_motion(thumbs):
    """The clip's own movement: the median cell cost across MOTION_LAG frames."""
    last = len(thumbs) - MOTION_LAG
    if last < 1:
        return 0.0
    pairs = [(i, i + MOTION_LAG) for i in range(0, last, 2)]
    return float(np.median(cell_costs(thumbs, pairs)))


def _split_lines(rows, columns):
    """Every straight boundary across the cell grid, one stack of boolean masks
    (the side it has already covered) per direction of travel, eight of them."""
    y, x = np.mgrid[0:rows, 0:columns]
    stacks = []
    for angle in np.arange(8) * np.pi / 4:
        along = x * np.cos(angle) + y * np.sin(angle)
        edges = np.arange(along.min() + 0.5, along.max(), 1.0)
        stacks.append(np.stack([along < edge for edge in edges]))
    return stacks


def _advances(shares):
    """True when the b share grows across the window without falling back."""
    return bool(np.all(np.diff(shares) >= -BACKWARD) and shares[-1] - shares[0] >= 0.5)


def wipe_score(from_a, from_b, changed, lines=None):
    """(score, b share per middle frame) of one window. `from_a` and `from_b`
    are the middle frames' cell costs against a and b, `changed` the cells that
    differ between a and b. The score is the share of a mixed frame's cells
    that are clearly one side's and on the right side of one straight line,
    which keeps its direction across the window."""
    if lines is None:
        lines = _split_lines(*changed.shape)
    count = float(changed.sum())
    is_a = changed & (from_a < EXPLAINED * from_b)
    is_b = changed & (from_b < EXPLAINED * from_a)
    side_a, side_b = is_a.sum(axis=(1, 2)), is_b.sum(axis=(1, 2))
    shares = side_b / np.maximum(side_a + side_b, 1)
    mixed = (shares > MIXED[0]) & (shares < MIXED[1])
    if mixed.sum() < WIPE_MIXED or not _advances(shares):
        return 0.0, shares
    best = 0.0
    for stack in lines:
        agree = np.einsum("mrc,lrc->ml", is_b[mixed], stack, dtype=np.float32)
        agree += np.einsum("mrc,lrc->ml", is_a[mixed], ~stack, dtype=np.float32)
        best = max(best, float((agree.max(axis=1) / count).mean()))
    return best, shares


def dissolve_score(middles, a, b, from_a, from_b, changed):
    """(score, blend weight of b per middle frame) of one window. For each
    mixed frame: how much smaller the best blend of a and b leaves its error
    than the nearer of the two pictures does, that one allowed to move
    (`from_a`, `from_b`) and the blend not."""
    mask = np.repeat(np.repeat(changed, CELL, axis=0), CELL, axis=1)
    step = (b - a)[mask]
    power = float((step * step).sum())
    if not power:
        return 0.0, np.zeros(len(middles))
    weights, scores = [], []
    for middle, cost_a, cost_b in zip(middles, from_a, from_b):
        moved = (middle - a)[mask]
        weight = float((moved * step).sum()) / power
        blend_error = float(np.abs(moved - np.clip(weight, 0, 1) * step).mean())
        nearer = float(np.minimum(cost_a, cost_b)[changed].mean())
        weights.append(weight)
        scores.append(1 - blend_error / max(nearer, 1e-6))
    weights = np.array(weights)
    mixed = (weights > 0.2) & (weights < 0.8)
    if mixed.sum() < DISSOLVE_MIXED or not _advances(weights):
        return 0.0, weights
    return max(0.0, float(np.array(scores)[mixed].mean())), weights


def detail(thumbs):
    """Each thumbnail's fine detail: its distance from its own 3x3 blur."""
    import cv2

    return np.stack([np.abs(t - cv2.blur(t, (3, 3))).mean(axis=2) for t in thumbs])


def detail_dip(details, a, b, middles, weights, changed):
    """How much detail the mixed frames lose in the changed cells against a and
    b, 0-1. Two pictures averaged over each other lose about 0.3 of it halfway;
    a picture that only moves keeps it."""
    mask = np.repeat(np.repeat(changed, CELL, axis=0), CELL, axis=1)
    at_a, at_b = float(details[a][mask].mean()), float(details[b][mask].mean())
    dips = [
        1 - float(details[m][mask].mean()) / max(w * at_b + (1 - w) * at_a, 1e-6)
        for m, w in zip(middles, weights)
        if 0.2 < w < 0.8
    ]
    return float(np.mean(dips)) if dips else 0.0


def windows(frame_count):
    """[(a, b, [middle frames])] of every window looked at."""
    out = []
    for length in WINDOWS:
        for a in range(0, frame_count - length, CENTRE_STEP):
            inside = np.linspace(a, a + length, MIDDLES + 2)[1:-1]
            out.append((a, a + length, sorted({int(round(i)) for i in inside})))
    return out


def _event(score, shares, middles, a, b, limits, changed):
    mixed = [m for m, s in zip(middles, shares) if limits[0] < s < limits[1]]
    peak = middles[int(np.argmin(np.abs(np.asarray(shares) - 0.5)))]
    return {
        "score": round(score, 3),
        "frame": int(peak),
        "first": int(mixed[0]),
        "last": int(mixed[-1]),
        "window": [int(a), int(b)],
        "changed": round(float(changed.mean()), 2),
    }


def _strongest(events):
    """Up to five events, the ones that fire first and then by falling score,
    each overlapping no stronger one."""
    kept = []
    for event in sorted(events, key=lambda e: (not e["fires"], -e["score"])):
        if all(event["first"] > k["last"] or event["last"] < k["first"] for k in kept):
            kept.append(event)
    return kept[:5]


def transitions(thumbs):
    """{"dissolve": [event], "wipe": [event]}, the ones that fire first."""
    found = {"dissolve": [], "wipe": []}
    candidates = windows(len(thumbs))
    if not candidates:
        return found
    floor = max(CHANGE_FLOOR, CHANGE_MOTION * ordinary_motion(thumbs))
    ends = [(a, b) for a, b, _ in candidates]
    across = changes(thumbs, ends)
    lines = _split_lines(*across.shape[1:])
    details = detail(thumbs)
    for (a, b, middles), cost in zip(candidates, across):
        changed = cost > floor
        if changed.mean() < DISSOLVE_SHARE:
            continue
        from_a = cell_costs(thumbs, [(m, a) for m in middles])
        from_b = cell_costs(thumbs, [(m, b) for m in middles])
        score, shares = wipe_score(from_a, from_b, changed, lines)
        if score:
            event = _event(score, shares, middles, a, b, MIXED, changed)
            event["fires"] = bool(score >= WIPE_FIRES and changed.mean() >= WIPE_SHARE)
            found["wipe"].append(event)
        score, shares = dissolve_score(
            thumbs[middles], thumbs[a], thumbs[b], from_a, from_b, changed
        )
        if score:
            event = _event(score, shares, middles, a, b, (0.2, 0.8), changed)
            dip = detail_dip(details, a, b, middles, shares, changed)
            wide = changed.mean() >= WIDE_SHARE and dip >= WIDE_DIP
            event["dip"] = round(dip, 3)
            event["fires"] = bool(
                score >= DISSOLVE_FIRES and (dip >= DISSOLVE_DIP or wide)
            )
            found["dissolve"].append(event)
    return {kind: _strongest(events) for kind, events in found.items()}


def hard_jumps(frames_rgb):
    """The frames `content_cuts` then `lasting_cuts` answer for a clip."""
    from dw.tasks.scene_cuts import content_cuts, lasting_cuts

    cuts = [index for index, _ in content_cuts(frames_rgb)]
    return [
        int(c) for c in lasting_cuts(cuts, len(frames_rgb), lambda i: frames_rgb[i])
    ]


def read_frames(path):
    import av

    with av.open(str(path)) as container:
        return [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]


def measure_frames(frames_rgb):
    thumbs = thumbnails(frames_rgb)
    result = transitions(thumbs)
    result["hard jump"] = hard_jumps(frames_rgb)
    result["frames"] = len(frames_rgb)
    result["ends_differ"] = round(float(np.abs(thumbs[0] - thumbs[-1]).mean() / 255), 3)
    return result


def _measure_path(path):
    import cv2

    cv2.setNumThreads(1)
    try:
        return measure_frames(read_frames(path))
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


# --------------------------------------------------------------------- the gate


def reported(measured, kind):
    """The frames a kind's detector reports for one measured clip."""
    if kind == "hard jump":
        return measured["hard jump"]
    return [e["frame"] for e in measured[kind] if e["fires"]]


def ranges(clip):
    """The clip's labelled ranges as [[first, last]], whichever way written."""
    value = clip.get("range") or []
    return [value] if value and not isinstance(value[0], list) else value


def found(clip, kind):
    """True when a reported frame is within TOLERANCE of a labelled range."""
    return any(
        low - TOLERANCE <= frame <= high + TOLERANCE
        for frame in reported(clip["measured"], kind)
        for low, high in ranges(clip)
    )


def gate(clips, kind):
    """One kind's counts over labelled, measured clips, and its verdict."""
    examples = [c for c in clips if c["label"] == kind]
    clean = [c for c in clips if c["label"] == "clean"]
    hits = [c["id"] for c in examples if found(c, kind)]
    false = [c for c in clean if reported(c["measured"], kind)]
    rex = [c["id"] for c in false if c.get("rex_fight")]
    if len(examples) < MIN_EXAMPLES:
        verdict = "too few"
    elif (
        len(hits) >= MIN_FOUND * len(examples)
        and len(false) <= MAX_CLEAN * len(clean)
        and not rex
    ):
        verdict = "passes"
    else:
        verdict = "fails"
    return {
        "kind": kind,
        "examples": len(examples),
        "found": hits,
        "missed": [c["id"] for c in examples if c["id"] not in hits],
        "clean": len(clean),
        "false": [c["id"] for c in false],
        "false_rex_fight": rex,
        "verdict": verdict,
    }


# ------------------------------------------------------------------ the commands


def scan(labels_path, root, out, jobs):
    clips = json.loads(Path(labels_path).read_text())
    paths = [str(Path(root) / c["path"]) for c in clips]
    with concurrent.futures.ProcessPoolExecutor(jobs) as pool:
        for clip, measured in zip(clips, pool.map(_measure_path, paths)):
            clip["measured"] = measured
            if "error" in measured:
                print(f"{clip['id']}: {measured['error']}", file=sys.stderr)
    Path(out).write_text(json.dumps(clips, indent=1) + "\n")
    print(f"{len(clips)} clips -> {out}")


def _strength(measured, kind):
    if kind == "hard jump":
        return ", ".join(map(str, measured[kind])) or "-"
    if not measured[kind]:
        return "-"
    top = measured[kind][0]
    text = f"{top['score']:.2f} at {top['frame']}"
    return f"**{text}**" if top["fires"] else text


def report(path):
    clips = [c for c in json.loads(Path(path).read_text())]
    failed = [c["id"] for c in clips if "error" in c["measured"]]
    if failed:
        print(f"Not measured: {', '.join(failed)}\n")
    clips = [c for c in clips if "error" not in c["measured"]]
    for title, chosen in (
        ("With top-ups", clips),
        ("Without top-ups", [c for c in clips if not c.get("top_up")]),
    ):
        print(f"**{title}**\n")
        print(
            "| kind | examples | found | clean clips fired on | rex-fight | verdict |"
        )
        print("|---|---|---|---|---|---|")
        for kind in KINDS:
            g = gate(chosen, kind)
            print(
                f"| {kind} | {g['examples']} | {len(g['found'])}"
                f" | {len(g['false'])} of {g['clean']}"
                f" ({len(g['false']) / max(g['clean'], 1):.1%})"
                f" | {len(g['false_rex_fight'])} | {g['verdict']} |"
            )
        print()
    print("| id | label | range | hard jump | dissolve | wipe | ends differ |")
    print("|---|---|---|---|---|---|---|")
    for clip in clips:
        m = clip["measured"]
        fired = any(reported(m, kind) for kind in KINDS)
        if not (clip["keyframe"] or fired or clip["label"] not in ("clean", "dropped")):
            continue
        span = ", ".join(f"{low}-{high}" for low, high in ranges(clip)) or "-"
        cells = " | ".join(_strength(m, kind) for kind in KINDS)
        print(
            f"| {clip['id']} | {clip['label']} | {span} | {cells}"
            f" | {m['ends_differ']:.3f} |"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    scan_args = commands.add_parser("scan")
    scan_args.add_argument("labels")
    scan_args.add_argument("--root", required=True)
    scan_args.add_argument("--out", default="/tmp/hidden-transitions.json")
    scan_args.add_argument("--jobs", type=int, default=8)
    file_args = commands.add_parser("file")
    file_args.add_argument("videos", nargs="+")
    report_args = commands.add_parser("report")
    report_args.add_argument("results")
    args = parser.parse_args()
    if args.command == "scan":
        scan(args.labels, args.root, args.out, args.jobs)
    elif args.command == "file":
        for video in args.videos:
            print(json.dumps({"path": video, **_measure_path(video)}))
    else:
        report(args.results)


if __name__ == "__main__":
    main()
