"""LTX-2.5 start-image compression probe (#2186 stage 1, #2197): does a clip move
more, or start moving sooner, when its start still is compressed harder?

Two arms render the same shot, seed and prompt, and differ only in `image_crf`.
The boxes and thresholds below were fixed before the first clip was rendered.
Flow is `temporal_flicker.py`'s DIS flow, solved at half scale on the whole frame
and read inside a box afterwards, in clip pixels per frame pair:

- **motion**: mean flow magnitude over the whole frame and every pair;
- **background motion**: the same inside the shot's background box;
- **camera drift**: the length of each pair's median flow vector, averaged. A
  camera that moves shifts every pixel one way, so the median shows it; a
  subject that moves in a still frame leaves it near 0;
- **still start**: seconds until the flow in the subject box, averaged over
  `STILL_WINDOW` pairs, reaches `STILL_SHARE` of the pair's reference level: the
  median, after the first second, of the baseline arm's series. Both arms are
  held to the baseline's level. A clip that never gets there is given its
  length and `reached: false`;
- **face** (p2, p3): `analyze_face_drift` against the start still;
- **detail**: frame 0 against the start still, PSNR and SSIM.

    image_crf.py score CLIPS STILLS --out scores.json [--no-face]
        CLIPS holds <pair>-<crf>.mp4 (p1-s1-18.mp4), STILLS holds <shot>.png
    image_crf.py pairs CLIPS --out-dir DIR --key key.json
        DIR/<pair>.mp4: silent, the two arms side by side, sides drawn at random.
        `key.json` says which arm is on which side; keep it out of DIR
    image_crf.py report scores.json
        the record's tables and the numeric gate
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from encode_cadence import psnr, ssim  # noqa: E402
from sbs_canvas import Box  # noqa: E402
from sbs_flow import smooth  # noqa: E402
from temporal_flicker import (  # noqa: E402
    _dis,
    flow_half,
    grey,
    read_clip,
    write_clip,
)

BASELINE, TESTED = 18, 33
ARMS = (BASELINE, TESTED)
SEEDS = {"s1": 2186, "s2": 2187}

# Per shot, in pixels of the 960x544 start still. The subject box covers the
# subject and, for the truck, the road it drives into.
SHOTS = {
    "p1": {"subject": Box(110, 240, 850, 165), "background": Box(0, 0, 900, 200)},
    "p2": {"subject": Box(210, 24, 270, 520), "background": Box(488, 158, 464, 256)},
    "p3": {"subject": Box(485, 0, 355, 400), "background": Box(100, 0, 330, 360)},
    "p4": {"subject": Box(95, 50, 483, 230), "background": Box(190, 315, 710, 155)},
}
FACE_SHOTS = ("p2", "p3")
PAIRS = tuple(f"{shot}-{seed}" for shot in SHOTS for seed in SEEDS)

STILL_WINDOW = 5  # frame pairs in the moving average
STILL_SHARE = 0.25
REFERENCE_AFTER_S = 1.0

GATE_WINS = 7
GATE_RATIO = 1.25
FACE_MARGIN = {"similarity_median": 0.016, "similarity_min": 0.030}
STILL_GATE_S = 0.4
DIVIDER = 16  # black pixels between the two sides


def flow_series(frames, boxes):
    """Per neighbour pair of (T, H, W, 3) uint8 frames: the mean flow magnitude
    over the whole frame and in each named box, and the length of the median
    flow vector (`drift`)."""
    dis = _dis()
    out = {name: [] for name in ("frame", "drift", *boxes)}
    before = grey(frames[0])
    for frame in frames[1:]:
        after = grey(frame)
        flow = flow_half(before, after, dis)
        magnitude = np.hypot(flow[..., 0], flow[..., 1])
        out["frame"].append(float(magnitude.mean()))
        out["drift"].append(
            float(np.hypot(np.median(flow[..., 0]), np.median(flow[..., 1])))
        )
        for name, box in boxes.items():
            out[name].append(float(magnitude[box.slices()].mean()))
        before = after
    return {name: np.asarray(series) for name, series in out.items()}


def reference_level(series, fps):
    """The median of a subject-flow series after its first second."""
    return float(np.median(series[round(REFERENCE_AFTER_S * fps) :]))


def still_start(series, level, fps):
    """(seconds, reached): how long the smoothed subject flow stays under
    `STILL_SHARE` of `level`. 0.0 is a clip that moves from its first pair."""
    moving = np.flatnonzero(smooth(series, STILL_WINDOW) >= STILL_SHARE * level)
    if len(moving) == 0:
        return len(series) / fps, False
    return float(moving[0]) / fps, True


def face_scores(clip, still):
    from dw.tasks.face_drift import analyze_face_drift

    result = analyze_face_drift(str(clip), str(still), samples_per_shot=16)
    (row,) = result["measurements"]
    return {
        key: row[key]
        for key in (
            "frames_sampled",
            "faces_found",
            "similarity_median",
            "similarity_min",
        )
    }


def score_pair(clips, still, boxes, fps):
    """The flow and detail measures of one pair: `clips` maps arm to frames."""
    series = {arm: flow_series(frames, boxes) for arm, frames in clips.items()}
    level = reference_level(series[BASELINE]["subject"], fps)
    result = {"reference_level": level, "arms": {}}
    for arm, flows in series.items():
        seconds, reached = still_start(flows["subject"], level, fps)
        result["arms"][str(arm)] = {
            "motion": float(flows["frame"].mean()),
            "background": float(flows["background"].mean()),
            "subject": float(flows["subject"].mean()),
            "drift": float(flows["drift"].mean()),
            "still_start_s": seconds,
            "still_start_reached": reached,
            "frame0_psnr": psnr(still, clips[arm][0]),
            "frame0_ssim": ssim(still, clips[arm][0]),
        }
    return result


def ratio(pair, measure):
    arms = pair["arms"]
    return arms[str(TESTED)][measure] / arms[str(BASELINE)][measure]


def gate(pairs):
    """The numeric half of the plan's table, from {pair: score_pair result}."""
    ratios = [ratio(p, "motion") for p in pairs.values()]
    drops = []
    for name, pair in pairs.items():
        base, tested = (pair["arms"][str(arm)].get("face") for arm in ARMS)
        if not base or not tested:
            continue
        for key, margin in FACE_MARGIN.items():
            # no face found scores None: a loss on the tested arm, no
            # comparison when the baseline has none either
            if base[key] is None:
                continue
            if tested[key] is None or base[key] - tested[key] > margin:
                drops.append(f"{name} {key}")
    still = [p["arms"][str(BASELINE)]["still_start_s"] for p in pairs.values()]
    wins = sum(r > 1 for r in ratios)
    return {
        "wins": wins,
        "pairs": len(ratios),
        "median_ratio": float(np.median(ratios)),
        "face_drops": drops,
        "pass": bool(
            wins >= GATE_WINS and np.median(ratios) >= GATE_RATIO and not drops
        ),
        "baseline_still_start_s": float(np.median(still)),
        "still_start_tip": bool(np.median(still) >= STILL_GATE_S),
    }


def side_by_side(left, right):
    if left.shape != right.shape:
        raise ValueError(f"clip shapes differ: {left.shape} and {right.shape}")
    count, height = left.shape[:2]
    bar = np.zeros((count, height, DIVIDER, 3), np.uint8)
    return np.concatenate([left, bar, right], axis=2)


def draw_sides(pairs, rng):
    """{pair: [left arm, right arm]}, each pair's order drawn on its own."""
    return {pair: rng.sample(ARMS, 2) for pair in pairs}


def clip_path(folder, pair, arm):
    return Path(folder) / f"{pair}-{arm}.mp4"


def present(folder):
    pairs = [p for p in PAIRS if all(clip_path(folder, p, a).exists() for a in ARMS)]
    if not pairs:
        raise SystemExit(f"no complete pair in {folder}")
    return pairs


def cmd_score(args):
    import imageio.v2 as imageio

    scores = {}
    for name in present(args.clips):
        shot = name.split("-")[0]
        still_path = Path(args.stills) / f"{shot}.png"
        still = np.asarray(imageio.imread(still_path))[..., :3]
        read = {arm: read_clip(clip_path(args.clips, name, arm)) for arm in ARMS}
        clips = {arm: frames for arm, (frames, _) in read.items()}
        fps = read[BASELINE][1]
        result = score_pair(clips, still, SHOTS[shot], fps)
        if shot in FACE_SHOTS and not args.no_face:
            for arm in ARMS:
                result["arms"][str(arm)]["face"] = face_scores(
                    clip_path(args.clips, name, arm), still_path
                )
        scores[name] = result
        print(f"scored {name}")
    record = {"pairs": scores, "gate": gate(scores)}
    Path(args.out).write_text(json.dumps(record, indent=2) + "\n")
    return 0


def cmd_pairs(args):
    out_dir, key = Path(args.out_dir), Path(args.key)
    if key.exists():
        raise SystemExit(f"{key} exists: the sides are drawn once")
    if key.resolve().parent == out_dir.resolve():
        raise SystemExit("keep the key out of the folder with the videos")
    out_dir.mkdir(parents=True, exist_ok=True)
    sides = draw_sides(present(args.clips), random.SystemRandom())
    key.write_text(json.dumps(sides, indent=2) + "\n")
    for name, arms in sides.items():
        (left, fps), (right, _) = (
            read_clip(clip_path(args.clips, name, a)) for a in arms
        )
        write_clip(str(out_dir / f"{name}.mp4"), side_by_side(left, right), fps)
    return 0


def table(record):
    lines = [
        "| Pair | CRF | Motion | Background | Drift | Still start (s) "
        "| Face median / min | Frame 0 PSNR / SSIM |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, pair in record["pairs"].items():
        for arm, row in pair["arms"].items():
            face = row.get("face")
            shown = "-"
            if face:
                shown = " / ".join(
                    "none" if face[k] is None else f"{face[k]:.3f}" for k in FACE_MARGIN
                )
            still = f"{row['still_start_s']:.2f}"
            if not row["still_start_reached"]:
                still += " (never)"
            lines.append(
                f"| {name} | {arm} | {row['motion']:.3f} | {row['background']:.3f} "
                f"| {row['drift']:.3f} | {still} | {shown} "
                f"| {row['frame0_psnr']:.2f} / {row['frame0_ssim']:.4f} |"
            )
    lines += [
        "",
        f"| Pair | Motion {TESTED}/{BASELINE} | Background {TESTED}/{BASELINE} |",
        "|---|---|---|",
    ]
    for name, pair in record["pairs"].items():
        lines.append(
            f"| {name} | {ratio(pair, 'motion'):.3f} "
            f"| {ratio(pair, 'background'):.3f} |"
        )
    return "\n".join(lines)


def cmd_report(args):
    record = json.loads(Path(args.scores).read_text())
    print(table(record))
    print()
    print(json.dumps(record["gate"], indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("score")
    p.add_argument("clips")
    p.add_argument("stills")
    p.add_argument("--out", required=True)
    p.add_argument("--no-face", action="store_true")
    p.set_defaults(run=cmd_score)
    p = sub.add_parser("pairs")
    p.add_argument("clips")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--key", required=True)
    p.set_defaults(run=cmd_pairs)
    p = sub.add_parser("report")
    p.add_argument("scores")
    p.set_defaults(run=cmd_report)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
