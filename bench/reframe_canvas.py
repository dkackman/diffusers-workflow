"""Arm C's outpaint inputs (#2097, feature #2087 plan v2): CPU only.

From the plate and box record a reframe workflow's `fit` step wrote, builds what
`bench/workflows/outpaint-klein-verbatim.json` takes for frame 0:

- `<name>-canvas.png`: the box's picture mirror-tiled over the canvas and
  blurred, the picture itself sharp in the box - `outpaint_pad.py`'s
  mirror-blur pad, at the plate's own size and box instead of the source's;
- `<name>-mask.png`: white on the bars, black on the box.

Each bar must be no wider than the box (one mirror tile covers it).

Run: venv/bin/python bench/reframe_canvas.py --plate PLATE.mp4 --fit FIT.json
--name portrait --out DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.outpaint_pad import _paste, blur_radius, mirror_tile  # noqa: E402
from bench.reframe_score import box_edges, read_video  # noqa: E402


def canvas_and_mask(
    frame: NDArray[Any], box: tuple[int, int, int, int]
) -> tuple[Image.Image, Image.Image]:
    """The mirror-blur canvas and the bar mask of one letterboxed frame."""
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = box
    picture = frame[y0:y1, x0:x1]
    tiled = Image.fromarray(mirror_tile(picture, width, height, box))
    blurred = tiled.filter(ImageFilter.GaussianBlur(blur_radius(width, height)))
    mask = np.full((height, width), 255, dtype=np.uint8)
    mask[y0:y1, x0:x1] = 0
    canvas = _paste(np.asarray(blurred), picture, box)
    return Image.fromarray(canvas), Image.fromarray(mask)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plate", type=Path, required=True)
    ap.add_argument("--fit", type=Path, required=True, help="fit step's .json")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    box = box_edges(json.loads(args.fit.read_text())["content_box"])
    canvas, mask = canvas_and_mask(read_video(args.plate)[0], box)
    args.out.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out / f"{args.name}-canvas.png")
    mask.save(args.out / f"{args.name}-mask.png")
    print(json.dumps({"canvas_size": list(canvas.size), "box": list(box)}))


if __name__ == "__main__":
    main()
