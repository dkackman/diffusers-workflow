"""Person-mask paste probe (#1320, stage #2262): does pasting back only the
person from a face redraw leave the area round the face clean?

The takes, the redraws and the masks are ordinary dw jobs in the
`probe-1320-s1` workspace; this script reads only their files, on the CPU. From
one redraw it makes four pastes, each a full-frame clip with the take's sound:

    A  the shipped paste: the round patch, fading over its outer 0.3
    B  the round patch alone, fading over its whole radius (1.0)
    C  the round patch of A times a person mask from `segment`
    D  the round patch of A times a person mask from `matte_video`

A and B are `dw.tasks.face_track.paste_face_track` itself. C and D cut its mask
down to the person, per frame: join (union) the person in the original crop and
in the redrawn crop, average over three frames but never across a cut or a
tracking reset, grow, soften, multiply by the round fade, then blend with the
colour match weighted by that same mask. The mask is the engine's own
(`dw/tasks/person_mask.py`), as `paste_face_track` makes it. A frame where neither crop shows a
person keeps the source, and is counted.

    python bench/person_mask_paste.py paste --take NAME --source TAKE.mp4 \
        --redrawn CROPS.mp4 --track TRACK.json \
        --mask C=ORIGINAL.mp4,REDRAWN.mp4 --mask D=ORIGINAL.mp4,REDRAWN.mp4 \
        --grow 8 --soften 6 --out DIR

`--grow` and `--soften` are in the crop's own pixels (512 to a side), so they
scale with the face as the crop does. Each arm prints one `RECORD {json}` line
for `docs/proposals/complete/h3-face-repair-ref-complete.md`;
`composite_probe.py sheet` tiles the results.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from composite_probe import HALF, encode_with_sound  # noqa: E402
from matting_probe import decode, encode_grey, record  # noqa: E402

from dw.tasks.face_track import paste_crop, paste_face_track  # noqa: E402
from dw.tasks.person_mask import (  # noqa: E402, F401
    average_three,
    is_empty,
    person_masks,
    track_starts,
)

SHIPPED_FADE = 0.3
WIDE_FADE = 1.0


def overlap(original, redrawn):
    """Intersection over union of the two person outlines at the half level;
    None where neither frame shows a person."""
    a, b = original >= HALF, redrawn >= HALF
    union = int((a | b).sum())
    return int((a & b).sum()) / union if union else None


def paste_masked(source, crop, square, strength, person, fade):
    """`paste_crop` with its round mask cut down to `person`, a crop-sized
    0-255 mask. Where the mask is 0 the source pixel comes through as it was."""
    return paste_crop(
        source, Image.fromarray(crop), square, strength, fade, True, person
    )


def check_lengths(source, redrawn, track, masks=()):
    """Refuse files that are not one frame for one: a mask or a crop from
    another run would paste the wrong moment without a word."""
    if len(source) != len(track["frames"]):
        raise ValueError(
            f"the take has {len(source)} frames, its track {len(track['frames'])}"
        )
    needed = int(track["crop_frames"])
    for name, frames in (("redrawn crops", redrawn), *masks):
        if len(frames) != needed:
            raise ValueError(
                f"{name}: {len(frames)} frames, the track's crops number {needed}"
            )
        if frames[0].shape[:2] != redrawn[0].shape[:2]:
            raise ValueError(
                f"{name}: {frames[0].shape[:2]} does not match the redrawn "
                f"crops' {redrawn[0].shape[:2]}"
            )


def paste_person(source, redrawn, track, original_mask, redrawn_mask, grow, soften):
    """Arm C or D: (frames, the masks used, what the record needs)."""
    check_lengths(
        source,
        redrawn,
        track,
        (("original mask", original_mask), ("redrawn mask", redrawn_mask)),
    )
    before, count = int(track["pad_before"]), len(source)
    window = slice(before, before + count)
    original, new = original_mask[window], redrawn_mask[window]
    masks = person_masks(original, new, track_starts(track), grow, soften)
    out, shares, kept_empty = [], [], 0
    for index, entry in enumerate(track["frames"]):
        strength = min(float(entry.get("strength") or 0.0), 1.0)
        if strength <= 0 or not entry.get("crop"):
            out.append(source[index])
            continue
        shares.append(overlap(original[index], new[index]))
        if not masks[index].any():
            kept_empty += 1
            out.append(source[index])
            continue
        out.append(
            paste_masked(
                source[index],
                redrawn[before + index],
                entry["crop"],
                strength,
                masks[index],
                SHIPPED_FADE,
            )
        )
    known = [share for share in shares if share is not None]
    facts = {
        "source_frames": count,
        "pasted": len(shares) - kept_empty,
        "empty_mask_frames": kept_empty,
        "empty_original": sum(is_empty(mask) for mask in original),
        "empty_redrawn": sum(is_empty(mask) for mask in new),
        "outline_overlap_mean": round(float(np.mean(known)), 4) if known else None,
        "outline_overlap_min": round(float(np.min(known)), 4) if known else None,
    }
    return out, masks, facts


def paste_round(source, redrawn, track, fade):
    """Arm A or B: the shipped paste at a fade."""
    check_lengths(source, redrawn, track)
    clip = [Image.fromarray(frame) for frame in source]
    crops = [Image.fromarray(frame) for frame in redrawn]
    pasted = paste_face_track(clip, crops, track, feather=fade)
    return [np.asarray(frame) for frame in pasted.frames]


def cmd_paste(args):
    source, fps = decode(args.ffmpeg, args.source)
    redrawn, _fps = decode(args.ffmpeg, args.redrawn)
    track = json.loads(Path(args.track).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def finish(arm, frames, started, **facts):
        seconds = round(time.perf_counter() - started, 2)
        target = out / f"{args.take}-{arm}.mp4"
        encode_with_sound(args.ffmpeg, frames, fps, args.source, target)
        record(take=args.take, arm=arm, clip=target.name, paste_s=seconds, **facts)

    for arm, fade in (("A", SHIPPED_FADE), ("B", WIDE_FADE)):
        started = time.perf_counter()
        frames = paste_round(source, redrawn, track, fade)
        finish(arm, frames, started, fade=fade)
    for value in args.mask:
        arm, paths = value.split("=", 1)
        original, new = (
            decode(args.ffmpeg, path)[0][..., 0] for path in paths.split(",")
        )
        started = time.perf_counter()
        frames, masks, facts = paste_person(
            source, redrawn, track, original, new, args.grow, args.soften
        )
        finish(
            arm,
            frames,
            started,
            fade=SHIPPED_FADE,
            grow=args.grow,
            soften=args.soften,
            **facts,
        )
        encode_grey(args.ffmpeg, masks, fps, out / f"{args.take}-{arm}-mask.mp4")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ffmpeg", default="ffmpeg")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("paste")
    p.add_argument("--take", required=True, help="names the output files")
    p.add_argument("--source", required=True)
    p.add_argument("--redrawn", required=True, help="the redrawn crops")
    p.add_argument("--track", required=True, help="crop_face_track's track .json")
    p.add_argument(
        "--mask", action="append", default=[], help="ARM=ORIGINAL.mp4,REDRAWN.mp4"
    )
    p.add_argument("--grow", type=int, required=True)
    p.add_argument("--soften", type=float, required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_paste)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
