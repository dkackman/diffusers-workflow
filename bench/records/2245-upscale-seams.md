# Upscale seams: does `upscale-spandrel` leave a step where tiles meet?

Stage 1 of #2245 (#2258). Status: **measured 2026-12-26. Both models leave a small step in brightness at tile edges. Don looked at the crop sheets and sees no line.** He ruled "no line, keep UltraSharp" ([ruling](https://github.com/dkackman/diffusers-workflow/issues/2245#issuecomment-8112885919)), so the blending and the default model stay as they were. #2267 corrected the docstring and stated UltraSharp's licence in the template description. The recommendation below was written before the ruling.

`templates/upscale-spandrel` upscales in tiles that overlap by 32 input pixels and averages the overlap flat (`_tiled_inference`, `dw/tasks/upscale.py`). The question: is there a step in the output where a tile starts or ends, and is it there for both models?

## Result

- **Gradient:** a clear step on both models, at 34 of 45 seam segments for 4x-UltraSharp and 27 of 45 for NomosWebPhoto. Every one is under 1 brightness level out of 255.
- **Web photo:** a step on both models, mostly along y=480 and y=512. In the long segments it is 1.7 to 2.7 levels for 4x-UltraSharp and 4.0 to 4.1 for NomosWebPhoto. In the segments from x=1024 to 1472, NomosWebPhoto's is about twice as large.
- **Portrait:** about 2 levels at x=992 on both models. Only 2 of 45 segments are measured on each, and about 1 is expected by chance.
- **Text:** no good evidence of a seam. The one hit not marked as content (4x-UltraSharp, x=992, y 512-992) comes from the edge of a letter: the first 32 input pixels of the segment average 58 levels and the rest about 0.
- The steps are mostly **signed** (one side is lighter), so it is mainly a change of tone. Outside the gradient, detail that doesn't meet (the absolute step) is hardly ever above ordinary lines.

## Method

- **Stills:** four 1536x1024 PNGs cut at native pixels, no resizing.
- **Runs:** the unmodified template, `tile_size` 512, `tile_overlap` 32, each still with each model.
- **Scorer:** `scripts/probes/upscale_seams/`. Its README defines every number below and gives the commands.
- Tiles start or end inside the picture at x = 480, 512, 960, 992, 1024, 1472 and y = 480, 512, 992 (input pixels). Split where they cross, that is 45 segments.
- A step is **measured** when it is above the 99th percentile (p99) of ordinary lines in the same picture. About 1 segment in 45 passes that by chance.
- **Added to the plan:** the still itself, resized 4x with bicubic, is scored on the same lines. A line that already stands out there is an edge in the picture, marked "content" and counted apart. This control had no measured segment on the gradient, portrait or web photo, and one on the text still (the edge of a letter N).
- Brightness only. A step in colour at equal brightness would not show.

## Stills

All in workspace `probe-2245`.

| Still | Asset | Source |
|---|---|---|
| Gradient | `asset:uploads/seam-gradient.png` | drawn by the script |
| Portrait | `asset:uploads/seam-portrait.png` | `asset:cast/mara-face.png` (2048x2048), cut at (256, 400) |
| Text | `asset:uploads/seam-text.png` | `asset:places/bn-studio.png` (2688x1536), cut at (600, 0) |
| Web photo | `asset:uploads/seam-web.png` | the JPEG below (2048x1536), cut at (203, 251) |

**Web photo source and licence:** [File:Albelda de Iregua (Ayuntamiento).JPG](https://commons.wikimedia.org/wiki/File:Albelda_de_Iregua_(Ayuntamiento).JPG) by Wikimedia Commons user Zarateman, own work, 2013-12-21, [CC0 1.0](http://creativecommons.org/publicdomain/zero/1.0/deed.en). 355,407 bytes, sha1 `5d462b5db93f2b1f09226710e800511bb6a90ab1`. It is visibly compressed: 0.90 bits per pixel, with blocks and ringing visible at 3x.

## Runs

Eight jobs on lem (one RTX 3090), 2026-12-26 local time (run ids are UTC), by claude-opus-5-6 (anthropic). All eight succeeded, with no warnings, and every output is 6144x4096. About 95 s in total.

| Still | Model | Job | Run | Seconds |
|---|---|---|---|---|
| Gradient | 4x-UltraSharp | `4e0b75040aaf` | `20261227-034922-c0802c1c` | 8.7 |
| Gradient | NomosWebPhoto | `d8f774801ee4` | `20261227-034907-bea1a6a4` | 14.1, including the model download |
| Portrait | 4x-UltraSharp | `0d1e40a863b0` | `20261227-034930-ebb4d703` | 10.2 |
| Portrait | NomosWebPhoto | `9b6a9cc41c1e` | `20261227-035004-09e2e653` | 11.9 |
| Text | 4x-UltraSharp | `b4b8d3373caf` | `20261227-034940-6b568dbd` | 11.8 |
| Text | NomosWebPhoto | `c721017f1eac` | `20261227-035016-9c105da7` | 13.7 |
| Web | 4x-UltraSharp | `cc3a23f020cb` | `20261227-034952-4de8acf4` | 11.5 |
| Web | NomosWebPhoto | `ae98102b98a3` | `20261227-035029-5cc22a40` | 12.7 |

Each output is `templates/upscale-spandrel/<run>/final/UpscaleImage-upscale.0-0.0.png`. Models: `Kim2091/UltraSharp` / `4x-UltraSharp.pth` and `Phips/4xNomosWebPhoto_RealPLKSR` / `4xNomosWebPhoto_RealPLKSR.safetensors`.

## Numbers

Steps and p99 are output brightness levels, 0-255. Positions are input pixels. "Strongest" is the segment with the largest step relative to its p99, leaving content out; it is not always the largest step. "Still's own" is the control's step on the same segment.

**Signed step** (change of tone):

| Still | Model | Measured, of 45 | Strongest | p99 | Percentile | Still's own |
|---|---|---|---|---|---|---|
| Gradient | 4x-UltraSharp | 34 | 0.46 at x=1024, y 512-992 | 0.05 | 100.0 | 0.01 |
| Gradient | NomosWebPhoto | 27 | 0.64 at x=512, y 0-480 | 0.05 | 100.0 | 0.01 |
| Portrait | 4x-UltraSharp | 2 | -1.97 at x=992, y 512-992 | 1.12 | 99.9 | -0.13 |
| Portrait | NomosWebPhoto | 2 | -2.17 at x=992, y 512-992 | 1.97 | 99.2 | -0.13 |
| Text | 4x-UltraSharp | 1 (+1 content) | 4.04 at x=992, y 512-992 | 2.39 | 99.6 | 2.18 |
| Text | NomosWebPhoto | 0 (+1 content) | 2.64 at x=992, y 512-992 | 3.60 | 98.4 | 2.18 |
| Web | 4x-UltraSharp | 6 | -12.75 at y=480, x 960-992 | 7.40 | 99.9 | -4.98 |
| Web | NomosWebPhoto | 5 | -4.09 at y=512, x 1024-1472 | 2.87 | 99.9 | -0.17 |

**Absolute step** (also detail that doesn't meet):

| Still | Model | Measured, of 45 | Strongest | p99 | Percentile | Still's own |
|---|---|---|---|---|---|---|
| Gradient | 4x-UltraSharp | 25 | 0.36 at x=512, y 0-480 | 0.17 | 99.9 | 0.01 |
| Gradient | NomosWebPhoto | 28 | 0.76 at y=480, x 1024-1472 | 0.53 | 100.0 | 0.08 |
| Portrait | 4x-UltraSharp | 0 | 10.52 at x=960, y 0-480 | 12.22 | 96.7 | 3.16 |
| Portrait | NomosWebPhoto | 0 | 11.64 at x=960, y 0-480 | 15.38 | 96.7 | 3.16 |
| Text | 4x-UltraSharp | 1 (+1 content) | 7.36 at x=992, y 512-992 | 5.79 | 99.5 | 2.79 |
| Text | NomosWebPhoto | 0 (+1 content) | 5.06 at x=992, y 512-992 | 5.72 | 98.1 | 2.79 |
| Web | 4x-UltraSharp | 1 | 20.32 at y=512, x 960-992 | 19.48 | 99.2 | 8.21 |
| Web | NomosWebPhoto | 0 | 24.47 at y=512, x 960-992 | 24.62 | 98.9 | 8.21 |

Every measured signed segment on the portrait and web photo, as step / p99:

| Still | Segment | 4x-UltraSharp | NomosWebPhoto |
|---|---|---|---|
| Portrait | x=960, y 0-480 | not measured | -1.82 / 1.80 |
| Portrait | x=992, y 512-992 | -1.97 / 1.12 | -2.17 / 1.97 |
| Portrait | y=480, x 0-480 | -0.74 / 0.69 | not measured |
| Web | y=480, x 960-992 | -12.75 / 7.40 | -16.26 / 13.56 |
| Web | y=480, x 1024-1472 | -2.07 / 1.57 | -4.04 / 2.87 |
| Web | y=512, x 0-480 | -2.67 / 1.58 | -3.99 / 3.72 |
| Web | y=512, x 512-960 | -1.71 / 1.65 | not measured |
| Web | y=512, x 960-992 | -10.97 / 7.40 | -17.98 / 13.56 |
| Web | y=512, x 1024-1472 | -1.87 / 1.57 | -4.09 / 2.87 |

The x 960-992 segments are only 32 input pixels long and the photo has edges there, so their steps are large but so is their p99.

## Crop sheets

In workspace `probe-2245`. 100% crops, 640x640 output pixels, 4x-UltraSharp left and NomosWebPhoto right. Red ticks outside each crop mark the tile edges.

| Sheet | Strongest-seam crop (output px) | Tile-crossing crop |
|---|---|---|
| `asset:uploads/seam-sheet-gradient.png` | (3776, 2688) for 4x-UltraSharp, (1728, 640) for NomosWebPhoto | (1664, 1664) |
| `asset:uploads/seam-sheet-portrait.png` | (3648, 2688) for both | (1664, 1664) |
| `asset:uploads/seam-sheet-text.png` | (3648, 2688) for both | (1664, 1664) |
| `asset:uploads/seam-sheet-web.png` | (3584, 1600) for 4x-UltraSharp, (4672, 1728) for NomosWebPhoto | (1664, 1664) |

On the text sheet's crossing crop, both models put a small ledge under the crossbar of the A. It is about 5 input pixels from x=512, not on a tile edge. The cause was not looked into.

## Recommendation

The plan named three outcomes. The numbers give the second.

1. **No step: does not apply.** Plan v2 would have been only the docstring and the licence note.
2. **A step: this one.** Both models have it, on the gradient and the web photo. Plan v2 should add the ramped blend, next to the docstring and licence note. A ramp spreads the change of tone over the overlap (32 input pixels, 128 output pixels) instead of putting it on one line; it does not remove the difference in tone between tiles.
3. **A signed step only NomosWebPhoto shows: does not apply**, because 4x-UltraSharp has it too. But NomosWebPhoto's web photo steps are about twice as large in two segments. If NomosWebPhoto becomes the default, plan v2 should check that the ramp is enough for it before weighing larger tiles or shared statistics.

If Don sees no line on the sheets, he may still prefer outcome 1: the steps are small, and this record does not say they are visible.
