# Tiled native-resolution Klein edit probe (#2013, stage P #2029)

Does a Klein edit run as 1024x1024 tiles at the source's native size beat
today's 1 MP edit (arm A) and that edit upscaled by spandrel (arm D)? And does
giving each tile the whole image as a second reference (arm C) fix what blind
tiles (arm B) get wrong? Nothing here is part of dw: the workflows are not in
the catalog, and `tiled_edit.py` reuses the engine's tile rule (`tile_plan` /
`_axis_starts`, `h3_rules.py`) and feather (`feather_weights`, `h3_tiles.py`)
at pixel scale.

| file | what it is |
|---|---|
| `tiled_edit.py` | `plan`, `grey`, `join`, `score` (run with `venv/bin/python` from the repo root) |
| `caption.json` | the one caption: resize_area to 1 MP + BFL's upsampler, once per input |
| `arm-a.json` | A: today's `flux3/image-edit` path, whole image at 1 MP, fixed caption |
| `arm-b.json` | B: blind tiles - `for_each` over `tiles`, `recenter_crop`, Klein edit of the tile alone |
| `arm-c.json` | C: B with `image: [tile, whole image at 1 MP]`; `context_note` before the caption names image 1 as the one to edit, image 2 as context |
| `crops.json` | task-only: the named regions cut from every arm's output (see Crops) |
| `arm-d.json` | D (task-only): A's output -> spandrel `upscale` (2x, `RealESRGAN_x2.pth`, as #1047) -> `resize_rescale` to native W x H |

Every edit is seed 22, 16 steps, no per-tile upsample: all arms and tiles of
one input take the same `caption`.

## Inputs

| input | instruction |
|---|---|
| (i) `asset:cast/mara-body.png` (1536x2720) | `remove noise and sharpen fine detail, change nothing else` |
| (ii) its greyscale copy, uploaded with `upload_asset` | `colourise this photo naturally, change nothing else` |

Make (ii) from a local copy of (i) (`download_output`/the asset file):

    venv/bin/python scripts/probes/tiled_edit/tiled_edit.py grey mara-body.png
    # -> mara-body-grey.png; upload it, e.g. as asset uploads/probe-2013/mara-body-grey.png

## Tile list

    venv/bin/python scripts/probes/tiled_edit/tiled_edit.py plan mara-body.png > plan.json

prints `[{name, cx, cy, crop}, ...]`: 1024x1024 tiles, every overlap at least
192 px, spread evenly. For 1536x2720 that is 2 columns x 4 rows, `r0c0`..`r3c1`
(x 0/512, y 0/544/1120/1696); it is already the `tiles` default of arm-b and
arm-c, so mara-body and its grey copy (same size) need no `tiles` argument.
Another image passes the printed list as `tiles` (at most 32 entries).

## Runs (per input)

Save the five workflows into workspace `probe-2013` (`save_workflow`), then:

1. `caption` with `image`, `instruction` -> its `final/` text is the caption
   (`get_output_text`). Pass it verbatim as `caption` to A, B and C.
2. `arm-a` with `image`, `caption`.
3. `arm-d` with `image: output:<arm A's final png>`, `width: 1536`, `height: 2720`.
4. `arm-b` with `image`, `caption`.
5. `arm-c` with `image`, `caption`. Two 1 MP references sit near the 3090's
   24 GB: an OOM is a result to record, not a reason to retry smaller.

Record each job's id, output paths, wall time and peak VRAM.

## Join and score

Fetch the `final/` outputs with `download_output`: A's edit, D's `native`,
and each tiled arm's `edit@<name>` files into a folder per arm (`join` finds a
tile by `<name>.png` or by `@<name>-`/`@<name>.` in its file name).

    T=scripts/probes/tiled_edit/tiled_edit.py
    venv/bin/python $T join b-tiles/ plan.json 1536 2720 -o b-joined.png
    venv/bin/python $T join c-tiles/ plan.json 1536 2720 -o c-joined.png
    venv/bin/python $T score b-joined.png a.png --plan plan.json --tiles b-tiles/ --detail-ref d.png
    venv/bin/python $T score c-joined.png a.png --plan plan.json --tiles c-tiles/ --detail-ref d.png

`join` blends with linear 4-sided feather weights and a weighted sum
(`h3_tiles.blend` at scale 1). `score` stretches the baseline (A, 1 MP) to the
joined size - that is "A-stretched" - and prints JSON:

- `tiles[]`: per tile, over its interior (the part no other tile overlaps):
  mean L* and `dL` against A-stretched; hue (the angle of the mean a*b*
  vector, so grey pixels don't count) and `dhue`, wrapped to +-180 deg, with
  the mean chroma that says how far the hue can be trusted; `detail` (variance
  of the luma Laplacian) of the arm, `baseline_detail` of A-stretched and
  `detail_ref_detail` of D.
- `seams[]`: per pair of adjacent tiles, `mad` - the mean absolute difference
  (0-255 RGB) between the two tiles' edits over their shared overlap, before
  blending. High means the tiles disagree there (colour drift or shifted
  content that the join will ghost).
- `max_abs_dL`, `max_abs_dhue`, `max_seam_mad`, and whole-image `detail`,
  `baseline_detail`, `detail_ref_detail`.

Upload `b-joined.png` and `c-joined.png` with `upload_asset` (a file over
the 4 MB inline cap goes through REST `/api/uploads` with the server's token)
so they can be viewed over MCP.

## Crops

`crops.json` (task-only, `ProbeTiledEditCrops`) cuts the same named regions
out of every arm on the server, one `recenter_crop` per entry of `crops`,
each resized to `size` (384) square; `keep_output` each one into the
workspace's assets. An entry is `{name, image: {"location": "output:..."},
cx, cy, crop}`. For a region centred at native pixel (X, Y), W x H native:

- A and D (whole image): `cx = X/W`, `cy = Y/H`, `crop = 384/min(W, H)`
  (0.25 for 1536 wide); A's 1 MP window comes out stretched, as A-stretched.
- B and C (1024 tiles at (x0, y0) from `plan`): `cx = (X-x0)/1024`,
  `cy = (Y-y0)/1024`, `crop = 0.375`, from every tile holding the region. A
  seam crossing is cut from each tile meeting there: each side before
  blending, which is what the seam MAD measures.

The default is mara-body's 18 crops: face (768, 410) from A, D and tile
r0c0; the four-tile crossing (768, 1344) from A, D and r1c0/r1c1/r2c0/r2c1;
flat wall (200, 1300) from A, D and r1c0. Another run passes its own list as
`crops` with its run paths.

The gate the record is read against (plan Q3): no seam visible in the crops;
every tile within |dL| <= 3 and |dhue| <= 5 deg of A-stretched on colourise;
detail above D's. Whether tiles are worth building is Don's ruling.
