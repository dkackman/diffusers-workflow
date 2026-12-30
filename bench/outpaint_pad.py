"""Outpaint probe pads (#2024, feature #2012; the grey pad #2336): CPU only.

For a source still and a target aspect it writes the inputs every arm of the
probe runs on:

- `<name>-mirror-blur.png`: the source mirror-tiled 3x3 (`np.pad`
  `symmetric`), cut to the canvas, Gaussian-blurred, with the original pasted
  back sharp at the box. The blur radius is `BLUR_RADIUS` (42 px) at 1 MP,
  scaled linearly with the canvas's side (by sqrt(canvas pixels / 1 MP)), so
  the softness is the same fraction of the frame at any size;
- `<name>-flat.png`: the source's mean colour, original pasted at the box;
- `<name>-grey.png`: solid `GREY` (#808080), original pasted at the box, the pad
  the Klein outpaint LoRA was trained to replace;
- `<name>-mask.png`: white on the pad, black on the original - the polarity
  `add_border_and_mask` returns and `composite_masked` reads;
- `<name>-source.png`: the source as RGB, the reference the scorer measures
  drift against;
- `<name>.json`: the record - source and canvas sizes, the box
  `[x0, y0, x1, y1]`, the anchor, the blur radius and the mean colour.

The canvas is the smallest one of the target aspect that holds the source
whole, each side rounded up to Klein's 16-pixel grid; the source sits at an
exact box, every pixel of it byte-identical to the source. The box is centred
(floor) unless `--anchor` names the canvas edge the source is held against:
`--anchor bottom` puts all of the vertical pad above it. Only the named axis
moves, so the pad is on a single side when the source's other side is already on
the grid.

Run: venv/bin/python bench/outpaint_pad.py --src-dir DIR --out DIR
reads each `SOURCES` file from `--src-dir` (fetching its pinned URL there if
it is missing) and writes the files above into `--out`. Or pad one file:
venv/bin/python bench/outpaint_pad.py --source FILE --aspect 16:9 --name N --out DIR
[--anchor bottom]
"""

from __future__ import annotations

import argparse
import json
import math
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageFilter

GRID = 16
BLUR_RADIUS = 42.0
GREY = 128
ONE_MP = 1_000_000
ANCHORS = ("centre", "left", "right", "top", "bottom")

# The probe's four sources: licence-clear stills the repo's templates already
# reference. Two landscape (padded on the sides to 16:9), two square (padded
# top and bottom to 9:16); the astronaut and the dog carry textured ground
# (regolith, sand) where mirroring shows a pattern, the cat's body and tail run
# into the right edge, the mug's window frame into the top and right.
SOURCES: dict[str, dict[str, str]] = {
    "astronaut": {
        "file": "astronaut.jpg",
        "url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/astronaut.jpg",
        "aspect": "16:9",
        "caption": "a toy astronaut on a grey lunar surface strewn with rocks, a black sky above",
    },
    "cat": {
        "file": "cat.png",
        "url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/cat.png",
        "aspect": "16:9",
        "caption": "a black and white cat resting on a bamboo rail in front of a plain green wall",
    },
    "dog": {
        "file": "3.png",
        "url": "https://raw.githubusercontent.com/black-forest-labs/flux-3-image-klein/bbfe317dd81c825c30d76090a67d3d0db51da3cc/examples/inputs/3.png",
        "aspect": "9:16",
        "caption": "a golden retriever sitting on a sandy beach by the sea under a grey cloudy sky",
    },
    "mug": {
        "file": "2.png",
        "url": "https://raw.githubusercontent.com/black-forest-labs/flux-3-image-klein/bbfe317dd81c825c30d76090a67d3d0db51da3cc/examples/inputs/2.png",
        "aspect": "9:16",
        "caption": "a white mug of coffee on a sunlit wooden sill beside a window with a curtain",
    },
}


def parse_aspect(text: str) -> tuple[int, int]:
    w, h = (int(p) for p in text.split(":"))
    if w <= 0 or h <= 0:
        raise ValueError(f"aspect {text!r} must be two positive whole numbers")
    return w, h


def _snap_up(n: float) -> int:
    return int(math.ceil(n / GRID)) * GRID


def canvas_geometry(
    width: int, height: int, aspect: tuple[int, int], anchor: str = "centre"
) -> tuple[int, int, tuple[int, int, int, int]]:
    """The canvas (width, height) and the source's box (x0, y0, x1, y1).

    The canvas is the smallest of the target aspect that holds the source,
    each side rounded up to the 16-pixel grid; the box is centred (floor), or
    held against the canvas edge `anchor` names."""
    if anchor not in ANCHORS:
        raise ValueError(f"anchor {anchor!r} must be one of {', '.join(ANCHORS)}")
    aw, ah = aspect
    if width * ah < height * aw:  # narrower than the target: pad the sides
        cw, ch = height * aw / ah, float(height)
    else:  # wider (or equal): pad top and bottom
        cw, ch = float(width), width * ah / aw
    cw_i, ch_i = _snap_up(max(cw, width)), _snap_up(max(ch, height))
    x0, y0 = (cw_i - width) // 2, (ch_i - height) // 2
    if anchor in ("left", "right"):
        x0 = 0 if anchor == "left" else cw_i - width
    elif anchor in ("top", "bottom"):
        y0 = 0 if anchor == "top" else ch_i - height
    return cw_i, ch_i, (x0, y0, x0 + width, y0 + height)


def blur_radius(canvas_w: int, canvas_h: int) -> float:
    return BLUR_RADIUS * math.sqrt(canvas_w * canvas_h / ONE_MP)


def mirror_tile(
    src: NDArray[Any], canvas_w: int, canvas_h: int, box: tuple[int, int, int, int]
) -> NDArray[Any]:
    """The source mirror-tiled 3x3 (`symmetric`) and cut to the canvas so the
    source's own tile lands on the box."""
    h, w = src.shape[:2]
    x0, y0 = box[0], box[1]
    if x0 > w or y0 > h or canvas_w - box[2] > w or canvas_h - box[3] > h:
        raise ValueError("the pad is wider than the source: a 3x3 tile cannot cover it")
    tiled = np.pad(src, ((h, h), (w, w), (0, 0)), mode="symmetric")
    top, left = h - y0, w - x0
    return tiled[top : top + canvas_h, left : left + canvas_w]


def mean_colour(src: NDArray[Any]) -> tuple[int, int, int]:
    m = src.reshape(-1, 3).mean(axis=0)
    return tuple(int(round(float(c))) for c in m)  # type: ignore[return-value]


def _paste(canvas: NDArray[Any], src: NDArray[Any], box) -> NDArray[Any]:
    out = canvas.copy()
    x0, y0, x1, y1 = box
    out[y0:y1, x0:x1] = src
    return out


def make_pads(
    source: Image.Image, aspect: tuple[int, int], anchor: str = "centre"
) -> dict[str, Any]:
    """The mirror-blur, flat and grey canvases, the border mask and the record."""
    src_img = source.convert("RGB")
    src = np.asarray(src_img)
    h, w = src.shape[:2]
    cw, ch, box = canvas_geometry(w, h, aspect, anchor)
    radius = blur_radius(cw, ch)

    tiled = Image.fromarray(mirror_tile(src, cw, ch, box))
    blurred = np.asarray(tiled.filter(ImageFilter.GaussianBlur(radius)))
    mirror_blur = _paste(blurred, src, box)

    colour = mean_colour(src)
    flat = _paste(np.full((ch, cw, 3), colour, dtype=np.uint8), src, box)
    grey = _paste(np.full((ch, cw, 3), GREY, dtype=np.uint8), src, box)

    mask = np.full((ch, cw), 255, dtype=np.uint8)
    x0, y0, x1, y1 = box
    mask[y0:y1, x0:x1] = 0

    record = {
        "source_size": [w, h],
        "aspect": f"{aspect[0]}:{aspect[1]}",
        "canvas_size": [cw, ch],
        "box": list(box),
        "anchor": anchor,
        "blur_radius": round(radius, 2),
        "mean_colour": list(colour),
    }
    return {
        "source": src_img,
        "mirror-blur": Image.fromarray(mirror_blur),
        "flat": Image.fromarray(flat),
        "grey": Image.fromarray(grey),
        "mask": Image.fromarray(mask, "L"),
        "record": record,
    }


def write_pads(
    source_path: Path,
    aspect: tuple[int, int],
    name: str,
    out: Path,
    extra=None,
    anchor: str = "centre",
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    pads = make_pads(Image.open(source_path), aspect, anchor)
    files = {}
    for kind in ("source", "mirror-blur", "flat", "grey", "mask"):
        files[kind] = f"{name}-{kind}.png"
        pads[kind].save(out / files[kind])
    record = {"name": name, "source_file": source_path.name, **pads["record"]}
    record["files"] = files
    if extra:
        record.update(extra)
    (out / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def _fetch(url: str, path: Path) -> None:
    if not url.startswith("https://"):
        raise ValueError(f"refusing a non-https source URL: {url}")
    with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 - https only
        path.write_bytes(r.read())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--src-dir", type=Path, help="pad every SOURCES entry from here")
    ap.add_argument("--source", type=Path, help="pad one file")
    ap.add_argument("--aspect", default="16:9")
    ap.add_argument("--name")
    ap.add_argument(
        "--anchor", choices=ANCHORS, default="centre", help="with --source only"
    )
    args = ap.parse_args()
    if args.source:
        name = args.name or args.source.stem
        rec = write_pads(
            args.source,
            parse_aspect(args.aspect),
            name,
            args.out,
            anchor=args.anchor,
        )
        print(json.dumps(rec))
        return
    if not args.src_dir:
        ap.error("pass --src-dir or --source")
    if args.anchor != "centre":
        ap.error("--anchor applies to --source only")
    args.src_dir.mkdir(parents=True, exist_ok=True)
    for name, spec in SOURCES.items():
        path = args.src_dir / spec["file"]
        if not path.is_file():
            _fetch(spec["url"], path)
        rec = write_pads(
            path,
            parse_aspect(spec["aspect"]),
            name,
            args.out,
            {"url": spec["url"], "caption": spec["caption"]},
        )
        print(
            f"{name}: {rec['source_size']} -> {rec['canvas_size']} box {rec['box']} "
            f"blur {rec['blur_radius']} mean {rec['mean_colour']}"
        )


if __name__ == "__main__":
    main()
