"""Outpaint tone correction (#2336, feature #2325 plan v1): CPU only.

An edit model brings the whole picture back slightly off in tone, so pasting
the source back over its box leaves a tonal band at the box's edge. The box is
where both versions of the picture exist, so the offset can be measured there
and taken out of the pad as well:

1. the raw output at canvas size; inside the box, source minus raw;
2. pixels whose difference is more than `MOVED` from the box's median in any
   channel are left out: content that moved, not tone;
3. the rest is blurred to a smooth field (sigma `SIGMA_SIDE` of the canvas's
   shorter side), weighted by what was kept. Where a blur finds little to
   average (deep in the pad, inside a left-out patch), one `WIDER` times as wide
   takes over, and past that the mean, so the field covers the canvas;
4. the field is added to the whole output, and dw's own `composite_masked`
   (feather `FEATHER`) pastes the source back.

It needs the picture to have stayed put: `outpaint_score.py`'s shift says
whether it did. The method is `seam_correct`'s in phil-haderer/pxc (at
070eb56a, MIT/Apache-2.0): measure where the result should match, smooth, add
everywhere. This is a separate implementation; no code is copied.

Run: venv/bin/python bench/outpaint_tone.py --pads DIR --outputs DIR --arm K-mb-v
writes `<source>--<arm>-corr--raw.png` and `--composite.png` beside each
`<source>--<arm>--raw.*` in `--outputs`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from outpaint_score import (  # noqa: E402
    ARMS,
    CORRECTED,
    _find,
    _rgb,
    _to_size,
    load_records,
)

from dw.tasks.composite_masked import composite_masked  # noqa: E402

MOVED = 24.0  # 0-255
SIGMA_SIDE = 0.04
SIGMA_MIN = 4.0
WIDER = 4
THIN = 0.02  # the weight under which the wider blur takes over
FEATHER = 8


def tone_field(raw: NDArray[Any], source: NDArray[Any], box) -> NDArray[Any]:
    """The smooth per-channel offset (float, 0-255) that takes `raw`, already
    canvas-sized, to the source's tone, over the whole canvas."""
    x0, y0, x1, y1 = box
    diff = source.astype(np.float32) - raw[y0:y1, x0:x1].astype(np.float32)
    kept = np.abs(diff - np.median(diff, axis=(0, 1))).max(axis=2) <= MOVED
    if not kept.any():
        raise ValueError("no pixel in the box matches the source: nothing to measure")
    weight = np.zeros(raw.shape[:2], np.float32)
    weight[y0:y1, x0:x1] = kept
    offset = np.zeros(raw.shape, np.float32)
    offset[y0:y1, x0:x1] = diff * kept[..., None]

    sigma = max(SIGMA_MIN, SIGMA_SIDE * min(raw.shape[:2]))
    field = np.broadcast_to(diff[kept].mean(axis=0), raw.shape)
    for s in (sigma * WIDER, sigma):
        total = cv2.GaussianBlur(offset, (0, 0), s, borderType=cv2.BORDER_CONSTANT)
        seen = cv2.GaussianBlur(weight, (0, 0), s, borderType=cv2.BORDER_CONSTANT)
        field = (total + THIN * field) / (seen + THIN)[..., None]
    return field


def correct(raw: NDArray[Any], source: NDArray[Any], box) -> NDArray[Any]:
    corrected = raw.astype(np.float32) + tone_field(raw, source, box)
    return np.rint(corrected).clip(0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pads", type=Path, required=True)
    ap.add_argument("--outputs", type=Path, required=True)
    ap.add_argument("--arm", required=True)
    args = ap.parse_args()
    if args.arm + CORRECTED not in ARMS:
        ap.error(f"arm {args.arm!r} has no corrected twin in outpaint_score.ARMS")
    for record in load_records(args.pads):
        raw_path = _find(args.outputs, record["name"], args.arm, "raw")
        if raw_path is None:
            print(f"{record['name']}: no {args.arm} raw output, skipped")
            continue
        raw = _to_size(_rgb(raw_path), tuple(record["canvas_size"]))
        source = _rgb(args.pads / record["files"]["source"])
        corrected = Image.fromarray(correct(raw, source, record["box"]))
        # the canvas's box is the source, so any pad kind gives the same paste
        canvas = Image.open(args.pads / record["files"]["mirror-blur"])
        mask = Image.open(args.pads / record["files"]["mask"])
        stem = f"{record['name']}--{args.arm}{CORRECTED}"
        corrected.save(args.outputs / f"{stem}--raw.png")
        composite_masked(canvas, corrected, mask, feather=FEATHER).save(
            args.outputs / f"{stem}--composite.png"
        )
        print(f"{stem}: written")


if __name__ == "__main__":
    main()
