"""Eye-distance probe over start stills (#2187 stage 1, #2196): does the eye
distance in a start still predict a broken face in the clip made from it?

    python bench/eye_distance.py measure STILLS.json --root DIR [--out FILE]
    python bench/eye_distance.py report MEASURED.json

`measure` runs YuNet (dw's own detector, on the CPU) over each still and writes
the input back with a `measured` block per face and render size. It opens the
stills under `--root` read-only, refuses one whose sha256 doesn't start with
the listed `sha`, and queues nothing. `report` prints the record's tables and
the gate's result per model from that JSON alone.

Input: `{"stills": [{"id", "still", "sha", "faces": {name: {"at": [x, y],
"drawn"}}, "renders": [{"model", "w", "h", "takes": [{"clips", "jobs",
"face", "grade", "production", "kept", "steps", "weights"}]}]}]}`.

- **Which face:** `at` is the face's centre as a fraction of the still, set by
  eye before the detector ran. The face measured is the one whose box holds
  that point. If none does, the face is reported as not found: never another.
- **Scale:** the pipelines stretch a start still to the render size, so a
  distance is `hypot(dx*W/w, dy*H/h)` and a face width is `width*W/w`.
- **Turned:** a turned head shortens the eye distance but not the face. A face
  is marked when its nose sits more than `TURNED` eye distances off the middle
  of the eyes, along the eye line.
- **Gate:** counted in stills, not takes, and files with one `sha` are one
  still. A still broke if any take of it did.
  Fewer than `MIN_BROKEN` broken stills, or `MIN_PRODUCTIONS` productions among
  them, is `too few`, with no number. Otherwise a limit T (flag when below T)
  passes if it flags at least 2/3 of the broken stills and at most 10% of the
  kept ones. A still's value is its smallest broken face, else its smallest.
"""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CONFIDENCE = 0.6
TURNED = 0.25
MIN_BROKEN = 5
MIN_PRODUCTIONS = 2
FLAGGED_BROKEN = (2, 3)  # at least this share of the broken stills
FLAGGED_KEPT = (1, 10)  # at most this share of the kept stills
SCALES = (1.0, 0.5, 0.25)  # YuNet misses faces that fill a large picture
MEASURES = ("eye_distance", "face_width")


def yunet(rgb):
    """Every face YuNet finds in an RGB array, as full rows."""
    import cv2

    from dw.tasks.face_track import (
        DEFAULT_DETECTOR_FILE,
        DEFAULT_DETECTOR_REPO,
        face_detector_model,
    )

    model = face_detector_model(
        DEFAULT_DETECTOR_REPO, DEFAULT_DETECTOR_FILE, CONFIDENCE, "cpu"
    )
    model.setInputSize((rgb.shape[1], rgb.shape[0]))
    _, faces = model.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return [] if faces is None else list(faces)


def pick_face(rows, point):
    """The row whose box holds `point` (pixels), nearest centre first, or None."""
    x, y = point
    holding = [
        row
        for row in rows
        if row[0] <= x <= row[0] + row[2] and row[1] <= y <= row[1] + row[3]
    ]
    return min(
        holding,
        key=lambda row: math.hypot(row[0] + row[2] / 2 - x, row[1] + row[3] / 2 - y),
        default=None,
    )


def find_face(rgb, at, detect):
    """The YuNet row, in the still's own pixels, for the face at `at`, or None."""
    import cv2

    height, width = rgb.shape[:2]
    for scale in SCALES:
        size = (round(width * scale), round(height * scale))
        view = (
            rgb if scale == 1.0 else cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        )
        row = pick_face(detect(view), (at[0] * size[0], at[1] * size[1]))
        if row is not None:
            row = [float(value) for value in row]
            return [value / scale for value in row[:14]] + [row[14]]
    return None


def measure_face(row, still_size, render_size):
    """One face's numbers once the still is stretched to `render_size`."""
    sx = render_size[0] / still_size[0]
    sy = render_size[1] / still_size[1]
    (rx, ry), (lx, ly), (nx, ny) = ((row[i] * sx, row[i + 1] * sy) for i in (4, 6, 8))
    eyes = math.hypot(lx - rx, ly - ry)
    # the nose's offset from the middle of the eyes, along the eye line
    along = (nx - (rx + lx) / 2) * (lx - rx) + (ny - (ry + ly) / 2) * (ly - ry)
    offset = abs(along) / eyes**2 if eyes else math.inf
    return {
        "eye_distance": round(eyes, 1),
        "face_width": round(row[2] * sx, 1),
        "score": round(row[14], 3),
        "turned": offset > TURNED,
    }


def measure(data, root, detect=yunet):
    """`data` with a `measured` block (None: not found) per render and face."""
    import cv2

    from dw.security import validate_path

    for still in data["stills"]:
        path = Path(validate_path(str(Path(root) / still["still"]), str(root)))
        content = path.read_bytes()
        if not hashlib.sha256(content).hexdigest().startswith(still["sha"]):
            raise ValueError(f"{still['id']}: {still['still']} is not the listed file")
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        size = (rgb.shape[1], rgb.shape[0])
        still["size"] = list(size)
        rows = {
            name: find_face(rgb, face["at"], detect)
            for name, face in still["faces"].items()
        }
        for render in still["renders"]:
            render["measured"] = {
                name: row and measure_face(row, size, (render["w"], render["h"]))
                for name, row in rows.items()
            }
    return data


def still_points(data, model, keep=lambda take, face: True):
    """One point per still of `model`, over the takes `keep` lets through:
    whether it broke, was kept, its productions, and its value per measure."""
    points = []
    copies = {}  # one picture saved under several names is one still
    for still in data["stills"]:
        copies.setdefault(still["sha"], []).append(still)
    for same in copies.values():
        graded = [
            (render, take)
            for still in same
            for render in still["renders"]
            if render["model"] == model
            for take in render["takes"]
            if keep(take, still["faces"][take["face"]])
        ]
        if not graded:
            continue
        broken = [(r, t) for r, t in graded if t["grade"] == "broke"]
        found = [
            r["measured"][t["face"]]
            for r, t in broken or graded
            if r["measured"][t["face"]]
        ]
        points.append(
            {
                "id": "/".join(still["id"] for still in same),
                "grades": Counter(take["grade"] for _, take in graded),
                "broke": bool(broken),
                "kept": any(take["kept"] for _, take in graded),
                "productions": {take["production"] for _, take in broken},
                **{m: min((f[m] for f in found), default=None) for m in MEASURES},
            }
        )
    return points


def passing_limits(broken, kept):
    """(above, up to) of the limits that pass the gate, or None."""
    if not kept:
        return None  # nothing to show a false alarm against
    num, den = FLAGGED_BROKEN
    need = -(-len(broken) * num // den)
    allowed = len(kept) * FLAGGED_KEPT[0] // FLAGGED_KEPT[1]
    low, high = sorted(broken)[need - 1], sorted(kept)[allowed]
    return (low, high) if low < high else None


def gate(points):
    """{"result", "broken", "productions", "limits"} for one model's stills."""
    broken = [p for p in points if p["broke"]]
    productions = set().union(*(p["productions"] for p in broken))
    answer = {
        "result": "too few",
        "stills": len(points),
        "broken": len(broken),
        "productions": len(productions),
        "limits": {},
    }
    if len(broken) < MIN_BROKEN or len(productions) < MIN_PRODUCTIONS:
        return answer
    for measure_name in MEASURES:
        values = [p[measure_name] for p in broken]
        kept = [p[measure_name] for p in points if p["kept"] and not p["broke"]]
        if None in values or None in kept:
            raise ValueError(f"a gated still has no {measure_name}: face not found")
        limits = passing_limits(values, kept)
        if limits:
            answer["limits"][measure_name] = limits
    answer["result"] = "limit found" if answer["limits"] else "no limit"
    return answer


SUBSETS = {
    "all": lambda take, face: True,
    "without turbo + int4": lambda take, face: (
        not ("turbo" in take["weights"] and "int4" in take["weights"])
    ),
    "without drawn faces": lambda take, face: not face["drawn"],
}


def report(data):
    """The record's tables, as Markdown lines."""
    lines = [
        "| Still | Face | Model | Render | Eye px | Face px | Score | Turned | Held | Soft | Broke | Kept |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for still in data["stills"]:
        for render in still["renders"]:
            for name in still["faces"]:
                takes = [t for t in render["takes"] if t["face"] == name]
                if not takes:
                    continue
                face = render["measured"][name]
                numbers = (
                    [face["eye_distance"], face["face_width"], face["score"]]
                    + ["yes" if face["turned"] else ""]
                    if face
                    else ["not found", "", "", ""]
                )
                grades = Counter(t["grade"] for t in takes)
                kept = "yes" if any(t["kept"] for t in takes) else ""
                cells = [still["id"], name, render["model"]]
                cells += [f"{render['w']}x{render['h']}", *numbers]
                cells += [grades[g] or "" for g in ("held", "soft", "broke")]
                lines.append("| " + " | ".join(map(str, [*cells, kept])) + " |")
    lines += [
        "",
        "| Model | Clips counted | Stills | Broken stills | Productions | Result | Limits |",
        "|---|---|---|---|---|---|---|",
    ]
    models = sorted({r["model"] for s in data["stills"] for r in s["renders"]})
    for model in models:
        for name, keep in SUBSETS.items():
            g = gate(still_points(data, model, keep))
            limits = "; ".join(
                f"{m} over {low}, up to {high}"
                for m, (low, high) in g["limits"].items()
            )
            cells = [model, name, g["stills"], g["broken"], g["productions"]]
            lines.append(
                "| " + " | ".join(map(str, [*cells, g["result"], limits])) + " |"
            )
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("measure")
    run.add_argument("stills", type=Path)
    run.add_argument("--root", type=Path, required=True)
    run.add_argument("--out", type=Path, default=Path("/tmp/eye-distance.json"))
    show = commands.add_parser("report")
    show.add_argument("measured", type=Path)
    args = parser.parse_args()
    if args.command == "report":
        print("\n".join(report(json.loads(args.measured.read_text()))))
        return
    data = measure(json.loads(args.stills.read_text()), args.root)
    args.out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
