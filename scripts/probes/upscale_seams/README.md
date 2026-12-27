# Upscale seams

`templates/upscale-spandrel` upscales a picture in tiles that overlap by 32
input pixels and averages the overlap flat (`_tiled_inference`,
`dw/tasks/upscale.py`). This probe measures whether that leaves a step in
brightness where a tile starts or ends (#2245, stage #2258). It changes nothing
in dw; the runs and the numbers are in `bench/records/2245-upscale-seams.md`.

Whether a step can be *seen* is not something it answers. It says which steps
stand out from the rest of the picture, and cuts the crops to look at.

## Running it

```bash
venv/bin/python scripts/probes/upscale_seams/upscale_seams.py stills \
    --portrait mara-face.png --text bn-studio.png --web photo.jpg --out stills
```

This makes the four 1536x1024 stills: `gradient` is drawn, the others are cut
at native pixels at the offsets in `CUTS`. Upload them, run the unmodified
template once per still and model with `tile_size` 512 and `tile_overlap` 32,
fetch the outputs, then per still:

```bash
venv/bin/python scripts/probes/upscale_seams/upscale_seams.py score \
    --name web --still stills/web.png --out score \
    4x-UltraSharp=web-ultrasharp.png NomosWebPhoto=web-nomos.png
```

It prints one table row per model and writes `web.json` (every segment) and
`web-sheet.png`.

The rows go under this header (the first five number columns are the signed
step, the last five the absolute step):

```
| Still | Model | Signed: measured | strongest | p99 | percentile | still's own | Absolute: measured | strongest | p99 | percentile | still's own |
|---|---|---|---|---|---|---|---|---|---|---|---|
```

## What the numbers mean

Line `p` lies between input pixels `p-1` and `p`; positions are input pixels,
steps are output brightness levels (Rec. 601, 0-255). At 1536x1024, 512/32,
tiles start or end inside the picture at x = 480, 512, 960, 992, 1024, 1472 and
y = 480, 512, 992. Each line is split where the others cross it: 45 segments.

| Number | Meaning |
|---|---|
| signed step | the average jump across the line: a change of tone |
| absolute step | the average size of the jump: also detail that doesn't meet |
| p99 | the 99th percentile of the same number on **ordinary lines**: same direction and same extent, at least 8 input pixels from every seam |
| percentile | the share of ordinary lines with a smaller step |
| measured | the step is above p99 |
| still's own step | the same line on the still resized 4x (bicubic), with no tiles and no model |
| content | the still's own line is above *its* p99, so an edge in the picture lies on the seam. Counted apart, and not ranked as strongest |

- Ordinary lines are taken on input-pixel edges only, since seams fall only
  there and an upscaler's 4x grid makes the lines between them different.
- About 1 ordinary line in 100 is above p99 by definition, so one hit
  in 45 segments is what a picture with no seams gives.
- The strongest segment is the one with the largest step / p99 (p99 floored at
  0.1), not the largest step: a 32-pixel segment on a busy edge has a large
  step and a large p99.

A sheet holds 100% crops with both models side by side: the strongest segment
for each model, then the first tile crossing. The red ticks outside each crop
mark the tile edges.

`tests/test_probe_upscale_seams.py` checks the tile edges against the real
`_tiled_inference`, and the scorer on planted steps.
