"""Outpaint tone correction (#2336, feature #2325 plan v1): CPU only.

An edit model brings the whole picture back slightly off in tone, so pasting
the source back over its box leaves a tonal band at the box's edge. The box is
where both versions of the picture exist, so the offset can be measured there
and taken out of the pad as well:

1. the raw output at canvas size; inside the box, source minus raw;
2. pixels whose difference is more than `TONE_MOVED` from the box's median in any
   channel are left out: content that moved, not tone;
3. the rest is blurred to a smooth field (sigma `TONE_SIGMA_SIDE` of the canvas's
   shorter side), weighted by what was kept. Where a blur finds little to
   average (deep in the pad, inside a left-out patch), one `TONE_WIDER` times as wide
   takes over, and past that the mean, so the field covers the canvas;
4. the field is added to the whole output, and dw's own `composite_masked`
   (feather `FEATHER`) pastes the source back.

It needs the picture to have stayed put: `outpaint_score.py`'s shift says
whether it did. The method is `seam_correct`'s in phil-haderer/pxc (at
070eb56a, MIT/Apache-2.0): measure where the result should match, smooth, add
everywhere. This is a separate implementation; no code is copied. It is dw's own
`tone_field` (`composite_masked`'s `match_tone`, #2347), with its constants.

Run: venv/bin/python bench/outpaint_tone.py --pads DIR --outputs DIR --arm K-mb-v
writes `<source>--<arm>-corr--raw.png` and `--composite.png` beside each
`<source>--<arm>--raw.*` in `--outputs`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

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

from dw.tasks import composite_masked as dw_composite  # noqa: E402
from dw.tasks.composite_masked import composite_masked  # noqa: E402

FEATHER = 8


def tone_field(raw: NDArray[Any], source: NDArray[Any], box) -> NDArray[Any]:
    """The smooth per-channel offset (float, 0-255) that takes `raw`, already
    canvas-sized, to the source's tone, over the whole canvas."""
    x0, y0, x1, y1 = box
    canvas = np.zeros_like(raw)
    canvas[y0:y1, x0:x1] = source
    known = np.zeros(raw.shape[:2], bool)
    known[y0:y1, x0:x1] = True
    field = dw_composite.tone_field(raw, canvas, known)
    if field is None:
        raise ValueError("no pixel in the box matches the source: nothing to measure")
    return field


def correct(raw: NDArray[Any], source: NDArray[Any], box) -> NDArray[Any]:
    return dw_composite.add_field(raw, tone_field(raw, source, box))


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
