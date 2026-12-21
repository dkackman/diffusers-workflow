"""Masked-reframe scorer (#2097, feature #2087 plan v2): CPU only.

Scores one reframe run from the files its job wrote: the plate and the box
record of the `fit` step, and the `edit` step's own video, before
`paste_into_box` puts the source pixels back.

1. **kept-region drift** - per frame, the mean abs difference (0-255) between
   the raw edit and the plate inside `content_box`, inset by the paste's
   feather. `drift` is the mean over frames, `drift_max` the worst frame.
   Measured before the paste: after it the region is the source by
   construction and reads about 0 whatever the model did;
2. **fill flicker** - the mean abs difference between consecutive frames of
   the raw edit, in the bars (`flicker_fill`) and in the kept region
   (`flicker_kept`). `flicker_ratio` is the first over the second: above 1
   the invented picture changes more from frame to frame than the shot does;
3. **grey left behind** - the share of bar pixels whose three channels are all
   within `GREY_TOL` of the plate's grey (`GREY`), over all frames
   (`grey_left`) and in the worst frame (`grey_left_max`);
4. **seam** - with `--final`, `outpaint_score.seam` on the pasted video's
   first, middle and last frame, the worst of the three. About 1 is no seam.

Run: venv/bin/python bench/reframe_score.py --plate PLATE.mp4 --fit FIT.json
--raw EDIT.mp4 [--final PASTE.mp4]; prints one JSON row.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.outpaint_score import seam  # noqa: E402

FEATHER = 16  # the reframe workflows' paste_into_box feather
GREY = 128  # fit_to_model's fill "grey"
GREY_TOL = 6


def read_video(path: Path) -> NDArray[Any]:
    """Every frame as uint8 RGB, shape (frames, height, width, 3)."""
    import av

    with av.open(str(path)) as container:
        return np.stack(
            [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
        )


def box_edges(content_box: dict[str, int]) -> tuple[int, int, int, int]:
    """`fit_to_model`'s x/y/w/h box as (x0, y0, x1, y1)."""
    x, y = content_box["x"], content_box["y"]
    return x, y, x + content_box["w"], y + content_box["h"]


def region_masks(
    shape: tuple[int, int], box: tuple[int, int, int, int], feather: int = FEATHER
) -> tuple[NDArray[Any], NDArray[Any]]:
    """(kept, bars) boolean masks: the box less the feather band, and
    everything outside the box. The band itself is in neither."""
    x0, y0, x1, y1 = box
    kept = np.zeros(shape, dtype=bool)
    kept[y0 + feather : y1 - feather, x0 + feather : x1 - feather] = True
    bars = np.ones(shape, dtype=bool)
    bars[y0:y1, x0:x1] = False
    if not kept.any() or not bars.any():
        raise ValueError(f"box {box} leaves no kept region or no bars in {shape}")
    return kept, bars


def _abs_diff(a: NDArray[Any], b: NDArray[Any]) -> NDArray[Any]:
    return np.abs(a.astype(np.int16) - b.astype(np.int16))


def kept_drift(
    raw: NDArray[Any], plate: NDArray[Any], kept: NDArray[Any]
) -> list[float]:
    if raw.shape != plate.shape:
        raise ValueError(f"raw edit {raw.shape} and plate {plate.shape} differ")
    return [
        float(_abs_diff(r, p)[kept].mean()) for r, p in zip(raw, plate, strict=True)
    ]


def flicker(video: NDArray[Any], region: NDArray[Any]) -> float:
    """Mean abs difference between consecutive frames inside `region`."""
    if len(video) < 2:
        raise ValueError("flicker needs at least two frames")
    return float(
        np.mean(
            [
                _abs_diff(a, b)[region].mean()
                for a, b in zip(video[:-1], video[1:], strict=True)
            ]
        )
    )


def grey_left(video: NDArray[Any], bars: NDArray[Any]) -> list[float]:
    """Per frame, the share of bar pixels still at the plate's grey."""
    return [
        float((_abs_diff(f[bars], np.uint8(GREY)) <= GREY_TOL).all(axis=-1).mean())
        for f in video
    ]


def score(
    raw: NDArray[Any],
    plate: NDArray[Any],
    box: tuple[int, int, int, int],
    final: NDArray[Any] | None = None,
    feather: int = FEATHER,
) -> dict[str, float]:
    kept, bars = region_masks(raw.shape[1:3], box, feather)
    drift = kept_drift(raw, plate, kept)
    grey = grey_left(raw, bars)
    fill, still = flicker(raw, bars), flicker(raw, kept)
    row = {
        "drift": float(np.mean(drift)),
        "drift_max": max(drift),
        "flicker_fill": fill,
        "flicker_kept": still,
        "flicker_ratio": fill / still if still else float("inf") if fill else 0.0,
        "grey_left": float(np.mean(grey)),
        "grey_left_max": max(grey),
    }
    if final is not None:
        picks = (0, len(final) // 2, len(final) - 1)
        row["seam"] = max(seam(final[i], box)["seam"] for i in picks)
    return {k: round(v, 4) for k, v in row.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plate", type=Path, required=True)
    ap.add_argument("--fit", type=Path, required=True, help="fit step's .json")
    ap.add_argument("--raw", type=Path, required=True, help="edit step's .mp4")
    ap.add_argument("--final", type=Path, help="paste step's .mp4, for the seam")
    ap.add_argument("--feather", type=int, default=FEATHER)
    args = ap.parse_args()
    box = box_edges(json.loads(args.fit.read_text())["content_box"])
    final = read_video(args.final) if args.final else None
    row = score(read_video(args.raw), read_video(args.plate), box, final, args.feather)
    print(json.dumps(row))


if __name__ == "__main__":
    main()
