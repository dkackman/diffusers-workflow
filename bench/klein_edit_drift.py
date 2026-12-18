"""Klein edit drift probe (#1994, feature #1992 plan v1): CPU only.

Measures how much of the frame `workflows/templates/flux3/image-edit.json`
changes outside the region an edit is meant to touch, and dry-runs Ideogram's
`diff_snapback` on each output to see whether it would remove that drift
while keeping the edit.

Per edit, reading `bench/records/klein-edit-drift/<edit>-source.*` and
`<edit>-output.jpg`:

- the source is resized to the output's size first (Lanczos, as
  `diff_snapback` does); whether a resize happened is recorded;
- a hand mask of the region the edit is meant to touch (`HAND_MASKS`, drawn by
  eye on the source and output and fixed here so the table reproduces) is
  saved as `<edit>-mask.png`; everything outside it, grown 16 px, is "should
  be unchanged";
- outside that: mean abs difference (0-255), PSNR, and the LAB mean shift
  (dL, da, db; OpenCV float LAB: L 0-100);
- `diff_snapback` with Ideogram's defaults (15 / 8 / 60 / shade match): the
  fraction of the frame its derived mask marks as changed, against the hand
  mask's, and the same outside-mask numbers after snapback
  (`<edit>-snapback.png`);
- a 1:1 crop sheet `<edit>-crops.png`: one row per crop (two untouched
  textured regions, then the edit region), columns source / output /
  |output-source|x8 / snapback / |snapback-source|x8.

Run: venv/bin/python bench/klein_edit_drift.py [--dir DIR]
It prints the markdown table and writes `klein-edit-drift.json`; rerunning on
the recorded files reproduces both.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

DEFAULT_DIR = Path(__file__).parent / "records" / "klein-edit-drift"
GROW_PX = 16
CROP = 192
DIFF_GAIN = 8

# edit -> source file, hand mask rectangles (x0, y0, x1, y1) in output pixels,
# and the two untouched textured crop origins (x, y), CROP x CROP each.
EDITS: dict[str, dict[str, Any]] = {
    "dog": {
        "source": "dog-source.png",
        "what": "red bandana around the dog's neck",
        "mask": [(300, 420, 570, 690)],
        "crops": {"sand": (720, 700), "sky": (600, 40)},
    },
    "sign": {
        "source": "sign-source.jpg",
        "what": "FRESH -> WARM on the sign",
        "mask": [(250, 145, 550, 295)],
        "crops": {"brick": (16, 520), "ivy": (824, 260)},
    },
}


# --- copied from ideogram-oss/ideogram4.6 @ 8d4685d, src/ideogram4/snapback.py ---
# Copyright the authors of ideogram-oss/ideogram4.6 (the upstream file names no
# holder; this header is added here, as Apache-2.0 section 4 asks).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Source: https://github.com/ideogram-oss/ideogram4.6/blob/8d4685d/src/ideogram4/snapback.py
# (licence: LICENSE.md in that repository). Copied unmodified apart from
# indentation (2 -> 4 spaces, for ruff) and this header.

CHANGE_THRESHOLD = 15.0
BLUR = 8.0
FEATHER = 60.0


def diff_snapback(
    output: Image.Image,
    reference: Image.Image,
    mask: Image.Image | None = None,
    *,
    change_thr: float = CHANGE_THRESHOLD,
    blur: float = BLUR,
    feather: float = FEATHER,
    shade_match: bool = True,
    change_reference: Image.Image | None = None,
) -> Image.Image:
    """Restore the pixels of output that the edit did not change from reference."""
    out = np.asarray(output.convert("RGB"), np.float32)
    ref_img = reference.convert("RGB")
    if ref_img.size != output.size:
        ref_img = ref_img.resize(output.size, Image.Resampling.LANCZOS)
    ref = np.asarray(ref_img, np.float32)

    cref_img = (change_reference or reference).convert("RGB")
    if cref_img.size != output.size:
        cref_img = cref_img.resize(output.size, Image.Resampling.LANCZOS)
    cref = np.asarray(cref_img, np.float32)

    d: NDArray[Any] = np.abs(out - cref).mean(-1)
    if blur > 0:
        d = cv2.GaussianBlur(d, (0, 0), blur)
    core: NDArray[Any] = d >= change_thr
    if mask is not None:
        m = mask.convert("L")
        if m.size != output.size:
            m = m.resize(output.size, Image.Resampling.NEAREST)
        core = core | (np.asarray(m) > 127)
    core = core.astype(np.uint8)

    if feather > 0:
        dist = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
        a = np.clip(1.0 - dist / feather, 0.0, 1.0)
        a = a * a * (3 - 2 * a)
    else:
        a = core.astype(np.float32)

    if shade_match and core.any():
        ksz = 2 * max(int(round(feather)), 1) + 1
        ring = cv2.dilate(
            core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        ).astype(bool) & ~core.astype(bool)
        if ring.sum() > 50:
            lo_lab = _to_lab(out.astype(np.uint8))
            lr_lab = _to_lab(ref.astype(np.uint8))
            for c in range(3):
                lo_lab[..., c] += float(
                    lr_lab[..., c][ring].mean() - lo_lab[..., c][ring].mean()
                )
            out = np.asarray(_from_lab(lo_lab), np.float32)

    a = a[..., None]
    res = ref * (1 - a) + out * a
    return Image.fromarray(res.clip(0, 255).astype(np.uint8))


def _to_lab(rgb_uint8: NDArray[Any]) -> NDArray[Any]:
    return np.asarray(
        cv2.cvtColor(rgb_uint8.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    )


def _from_lab(lab: NDArray[Any]) -> NDArray[Any]:
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return np.asarray((rgb.clip(0, 1) * 255).round().astype(np.uint8))


# --- end of the copied code ---


def derived_core(output: NDArray[Any], source: NDArray[Any]) -> NDArray[Any]:
    """The changed core `diff_snapback` derives with its defaults (its steps 1-2)."""
    d = np.abs(output - source).mean(-1)
    d = cv2.GaussianBlur(d, (0, 0), BLUR)
    return d >= CHANGE_THRESHOLD


def hand_mask(
    size: tuple[int, int], rects: list[tuple[int, int, int, int]]
) -> Image.Image:
    m = Image.new("L", size, 0)
    draw = ImageDraw.Draw(m)
    for r in rects:
        draw.rectangle(r, fill=255)
    return m


def outside(mask: NDArray[Any], grow: int) -> NDArray[Any]:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    return ~cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def drift(a: NDArray[Any], b: NDArray[Any], keep: NDArray[Any]) -> dict[str, float]:
    """Mean abs difference, PSNR and LAB mean shift (b - a) over `keep`."""
    diff = (b - a)[keep]
    mae = float(np.abs(diff).mean())
    mse = float((diff**2).mean())
    psnr = float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)
    la = _to_lab(a.astype(np.uint8))[keep]
    lb = _to_lab(b.astype(np.uint8))[keep]
    shift = lb.mean(0) - la.mean(0)
    return {
        "mae": round(mae, 2),
        "psnr": round(float(psnr), 2),
        "dL": round(float(shift[0]), 2),
        "da": round(float(shift[1]), 2),
        "db": round(float(shift[2]), 2),
    }


def crop_sheet(
    path: Path,
    panels: list[NDArray[Any]],
    boxes: list[tuple[int, int, int, int]],
) -> None:
    """Rows = boxes, columns = panels (the |diff| ones already scaled)."""
    pad = 4
    w = max(b[2] - b[0] for b in boxes)
    h_rows = [b[3] - b[1] for b in boxes]
    sheet = Image.new(
        "RGB",
        (len(panels) * (w + pad) + pad, sum(h_rows) + pad * (len(boxes) + 1)),
        (255, 255, 255),
    )
    y = pad
    for (x0, y0, x1, y1), hr in zip(boxes, h_rows):
        for i, p in enumerate(panels):
            tile = Image.fromarray(p[y0:y1, x0:x1].clip(0, 255).astype(np.uint8))
            sheet.paste(tile, (pad + i * (w + pad), y))
        y += hr + pad
    sheet.save(path)


def measure(d: Path, name: str, spec: dict[str, Any]) -> dict[str, Any]:
    out_img = Image.open(d / f"{name}-output.jpg").convert("RGB")
    src_img = Image.open(d / spec["source"]).convert("RGB")
    resized = src_img.size != out_img.size
    if resized:
        src_img = src_img.resize(out_img.size, Image.Resampling.LANCZOS)
    out = np.asarray(out_img, np.float32)
    src = np.asarray(src_img, np.float32)

    mask_img = hand_mask(out_img.size, spec["mask"])
    mask_img.save(d / f"{name}-mask.png")
    mask = np.asarray(mask_img) > 127
    keep = outside(mask, GROW_PX)

    snap_img = diff_snapback(out_img, src_img)
    snap_img.save(d / f"{name}-snapback.png")
    snap = np.asarray(snap_img, np.float32)
    core = derived_core(out, src)

    boxes = [(x, y, x + CROP, y + CROP) for x, y in spec["crops"].values()]
    boxes.append(tuple(spec["mask"][0]))
    crop_sheet(
        d / f"{name}-crops.png",
        [
            src,
            out,
            np.abs(out - src) * DIFF_GAIN,
            snap,
            np.abs(snap - src) * DIFF_GAIN,
        ],
        boxes,
    )
    for x0, y0, x1, y1 in boxes[:-1]:
        assert keep[y0:y1, x0:x1].all(), (
            f"{name}: crop {x0},{y0} overlaps the grown mask"
        )

    return {
        "edit": name,
        "what": spec["what"],
        "source": spec["source"],
        "source_size": list(Image.open(d / spec["source"]).size),
        "output_size": list(out_img.size),
        "resized": resized,
        "hand_mask_fraction": round(float(mask.mean()), 4),
        "outside_fraction": round(float(keep.mean()), 4),
        "derived_mask_fraction": round(float(core.mean()), 4),
        "derived_outside_hand_fraction": round(float((core & keep).mean()), 4),
        "before": drift(src, out, keep),
        "after_snapback": drift(src, snap, keep),
        "crops": list(spec["crops"]),
    }


def table(rows: list[dict[str, Any]]) -> str:
    head = (
        "| edit | hand mask | derived mask | derived outside hand | "
        "| MAE | PSNR dB | dL | da | db |\n"
        "|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for r in rows:
        for label, m in (
            ("before", r["before"]),
            ("after snapback", r["after_snapback"]),
        ):
            lines.append(
                f"| {r['edit']} | {r['hand_mask_fraction']:.1%} | "
                f"{r['derived_mask_fraction']:.1%} | {r['derived_outside_hand_fraction']:.1%} | "
                f"{label} | {m['mae']:.2f} | {m['psnr']:.2f} | {m['dL']:+.2f} | "
                f"{m['da']:+.2f} | {m['db']:+.2f} |"
            )
    return head + "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    args = ap.parse_args()
    rows = [measure(args.dir, n, s) for n, s in EDITS.items()]
    (args.dir / "klein-edit-drift.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(table(rows), end="")


if __name__ == "__main__":
    main()
