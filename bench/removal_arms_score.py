"""Score object-removal arms against their source (#2277 stage 2, #2284): how much
did each arm change what it was not asked to change, and does it flicker?

    python bench/removal_arms_score.py --source SRC --mask MASK \\
        --arm NAME=CLIP [--arm NAME=CLIP ...] --out-dir DIR [--grow 24]

SRC is the source clip, MASK a white-on-black clip of the removed target at any
size, and each CLIP one arm's output. Everything is measured at the source's
size: an arm of another size is resized to it (area down, cubic up) and named in
the output. The mask is only a ruler: no arm is pasted or repaired with it.

- **outside PSNR**: RGB, source against arm, over every pixel outside the mask
  after widening it by `--grow` px. The clip's number pools the squared error of
  every frame; `worst_frame` is the lowest single frame.
- **static flicker**: `temporal_flicker.flicker` - mean abs frame-to-frame luma
  change (0-255) over the pixels outside the widened mask that stand still in the
  *source*. `static_share` says how much of the frame that is.
- **flow flicker**: the same change after the source's own optical flow has
  carried the previous frame onto the current one, over the outside pixels whose
  flow is consistent both ways. It covers a moving camera, where few pixels stand
  still.
- **filled change**: the same change, no flow, inside the un-widened mask: the
  pixels the arm had to invent. The source's own number there is the target
  moving, so compare arms with each other and not with the source.

- **brightness steps**: the outside pixels' mean luma, frame to frame, minus the
  source's own change over the same pixels. `brightness_step` is the largest (with
  its frame) and `brightness_steps` lists every frame past `STEP` levels. The means
  above average a one-frame jump of the whole picture away; this one names it.

Read each flicker number against the source's row: that is the clip's own grain
and codec noise. Writes `scores.json` and `side-by-side.mp4` (source and the arms,
labelled, two to a row, no audio) in DIR.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import temporal_flicker as tf  # noqa: E402
from klein_edit_drift import outside  # noqa: E402

GROW = 24
STEP = 1.0


def fit(frames, width, height):
    """The frames at width x height; the same array when they already are."""
    h, w = frames.shape[1:3]
    if (w, h) == (width, height):
        return frames
    how = cv2.INTER_AREA if w > width else cv2.INTER_CUBIC
    return np.stack([cv2.resize(f, (width, height), interpolation=how) for f in frames])


def psnr(mse):
    return float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def outside_psnr(source, arm, keep):
    """(pooled, worst single frame) RGB PSNR over `keep`, (T, H, W) bool."""
    total, count, worst = 0.0, 0, float("inf")
    for s, a, k in zip(source, arm, keep):
        if not k.any():
            continue
        error = (s.astype(np.float32) - a.astype(np.float32))[k] ** 2
        total += float(error.sum(dtype=np.float64))
        count += error.size
        worst = min(worst, psnr(float(error.mean(dtype=np.float64))))
    if not count:
        raise ValueError("the widened mask covers every frame: nothing to measure")
    return psnr(total / count), worst


def source_flow(source):
    """Per pair (t-1, t): the source's flow from t to t-1, and where it holds."""
    dis = tf._dis()
    greys = [tf.grey(f) for f in source]
    flows, holds = [], []
    for t in range(1, len(greys)):
        back = tf.flow_full(greys[t], greys[t - 1], dis)
        forth = tf.flow_full(greys[t - 1], greys[t], dis)
        flows.append(back)
        holds.append(tf.consistent(back, forth, tf.OCCLUSION_TOLERANCE))
    return flows, np.array(holds)


def flow_flicker(frames, flows, masks):
    """Mean |Y_t - warped Y_{t-1}| (0-255) over `masks`, pooled over every pair."""
    luma = tf._luma(frames)
    total, count = 0.0, 0
    for t in range(1, len(luma)):
        carried = tf.warp(luma[t - 1], flows[t - 1])
        total += float(np.abs(luma[t] - carried)[masks[t - 1]].sum())
        count += int(masks[t - 1].sum())
    return total / count if count else None


def brightness_steps(source, arm, masks):
    """Per pair: the arm's change in mean luma over `masks` minus the source's."""
    difference = [a - s for a, s in zip(tf._luma(arm), tf._luma(source))]
    return np.array(
        [
            float((difference[t + 1] - difference[t])[m].mean()) if m.any() else 0.0
            for t, m in enumerate(masks)
        ]
    )


def score(source, target, arms, grow=GROW):
    """`target` is the (T, H, W) bool mask; `arms` maps a name to its frames."""
    height, width = source.shape[1:3]
    keep = np.stack([outside(m, grow) for m in target])
    pair_keep = keep[1:] & keep[:-1]
    static = tf.motion_masks(source)[0] & pair_keep
    flows, holds = source_flow(source)
    holds &= pair_keep
    filled = target[1:] & target[:-1]
    result = {
        "frames": len(source),
        "size": [width, height],
        "grow_px": grow,
        "outside_share": round(float(keep.mean()), 4),
        "static_share": round(float(static.mean()), 4),
        "flow_share": round(float(holds.mean()), 4),
        "arms": {},
    }
    for name, frames in {"source": source, **arms}.items():
        if len(frames) != len(source):
            raise ValueError(f"{name}: {len(frames)} frames, source {len(source)}")
        native = [int(frames.shape[2]), int(frames.shape[1])]
        fitted = fit(frames, width, height)
        row = {
            "native_size": native,
            "static_flicker": tf._round(tf.flicker(fitted, static), 3),
            "flow_flicker": tf._round(flow_flicker(fitted, flows, holds), 3),
            "filled_change": tf._round(tf.flicker(fitted, filled), 3),
        }
        if name != "source":
            pooled, worst = outside_psnr(source, fitted, keep)
            row["outside_psnr"] = round(pooled, 2)
            row["worst_frame"] = round(worst, 2)
            steps = brightness_steps(source, fitted, pair_keep)
            at = int(np.abs(steps).argmax())
            row["brightness_step"] = [at + 1, round(float(steps[at]), 2)]
            row["brightness_steps"] = [
                int(t) + 1 for t in np.flatnonzero(np.abs(steps) > STEP)
            ]
        result["arms"][name] = row
    return result


def side_by_side(clips, width, height):
    """One labelled tile per clip, two to a row, over every frame."""
    tiles = []
    for name, frames in clips.items():
        tile = fit(frames, width, height).copy()
        for f in tile:
            for colour, thick in (((0, 0, 0), 4), ((255, 255, 255), 1)):
                cv2.putText(
                    f, name, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, thick
                )
        tiles.append(tile)
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i : i + 2], axis=2) for i in range(0, len(tiles), 2)]
    return np.concatenate(rows, axis=1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--arm", action="append", required=True, metavar="NAME=CLIP")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--grow", type=int, default=GROW)
    args = parser.parse_args(argv)
    source, fps = tf.read_clip(args.source)
    height, width = source.shape[1:3]
    target = fit(tf.read_clip(args.mask)[0], width, height)[..., 0] > 127
    if len(target) != len(source):
        parser.error(f"mask has {len(target)} frames, source {len(source)}")
    arms = {}
    for item in args.arm:
        name, sep, path = item.partition("=")
        if not sep or not name or name == "source" or name in arms:
            parser.error(f"--arm {item!r}: want a new NAME=CLIP")
        arms[name] = tf.read_clip(path)[0]
    result = score(source, target, arms, args.grow)
    os.makedirs(args.out_dir, exist_ok=True)
    text = json.dumps(result, indent=2)
    Path(args.out_dir, "scores.json").write_text(text + "\n")
    tf.write_clip(
        os.path.join(args.out_dir, "side-by-side.mp4"),
        side_by_side({"source": source, **arms}, width, height),
        fps,
    )
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
