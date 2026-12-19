# Matting probe: BEN3 against dw's remove_background, segment and ltx2/alpha-matte

Stage A of #2011 (#2026), plans v2 and v4. The question: are BEN3's edges good enough to be worth a dw arm, set beside what dw already has? This record holds the numbers. The verdict on the edges is Don's (the question at the end).

Run on 2026-12-19, on lem (2x RTX 3090):
- **First build (plan v2):** dw at develop `0e734451`, about 4 minutes of GPU time.
- **Finish (plan v4):** once #2027 was fixed, `ltx2/alpha-matte` was rerun on the clip (dw at develop `0e943dba`, 116 s on cuda:0), and the clip's flicker and crop sheets were redone against its matte.
- **Total GPU time:** about 6 minutes, well under the 30-minute cap.

## Arms and inputs

| Arm | How it ran |
|---|---|
| BEN3 | `bench/matting_probe.py ben3`, run with `python -I` in a bench-only venv as `harnest-agent`, outside dw. It ran `ben3.onnx` from HF `PramaLLC/BEN3` at revision `65375e59851e9ce58ca5033bfa44f4ff75aa00d5` (MIT; sha256 `a8aee342…d4f3`, 431,727,379 bytes) through `onnxruntime-gpu` 1.32.0 on cuda:1, with providers `CUDAExecutionProvider, CPUExecutionProvider`. Of the graph's candidate masks, the probe keeps the one with the highest ranking logit. The `ben3` package was never installed. |
| RMBG-2.0 | dw `remove_background`, as workflow `matting-rmbg` (stills) and `matting-rmbg-clip` (clip) in workspace `bench-matting`. Its weights are CC BY-NC 4.0 (#2025). |
| segment | dw `templates/segment`. The prompt was `person` for S1-S3 and `boxing gloves` for S4. The clip ran as workflow `matting-segment-clip`. |
| alpha-matte | dw `templates/ltx2/alpha-matte`, clip only (`num_frames` 121, seed 42). It is the clip's reference. |

| Input | What | Size | Hard regions |
|---|---|---|---|
| S1 | `asset:maren-lighthouse-still.png` | 1088x1920 | loose hair against the sky, hands |
| S2 | H3-image red-hair portrait | 2048x2048 | flyaway hair |
| S3 | `asset:uploads/cast/cast.png` (cartoon) | 680x491 | beard outline, fist |
| S4 | `asset:uploads/boxing-gloves.jpg` (product) | 1080x1345 | laces, glove edge |
| Clip | `output:s3-dialogue-walk/20261107-204402-f54d3126/final/BenchS3DialogueWalk-chained_keyframe_to_video_audio.0.segment-000.mp4` | 960x544, 124 frames at 24 fps | walking figure, coat edge |

## Stills

Coverage is measured on the alpha or mask, scaled to 0-1:
- **Mean** is the mean alpha.
- **Transparent** is the share of pixels at alpha 0.
- **Opaque** is the share at alpha 1.
- **Partial** is the share of pixels in between.

Seconds are the time for one inference.
- **BEN3:** the session is already loaded, so this is the `session.run` time.
- **dw arms:** the job's wall time. The first job on each card includes the model load.

Peak VRAM:
- **BEN3:** the card-level peak from `nvidia-smi`. This is 7581 MiB for every input. It was 5533 MiB after the load, and the card idled at 2152 MiB before.
- **dw arms:** the worker reports no per-job VRAM. S1's host peak was 1140.9 MB.

| Arm | Input | Job | Seconds | Card | Mean | Transparent | Partial | Opaque |
|---|---|---|---|---|---|---|---|---|
| BEN3 | S1 | — (picked mask 2; scores 1.4315 / 1.4174 / 1.4907) | 0.181 | cuda:1 | 0.4620 | 0.4922 | 0.0729 | 0.4349 |
| BEN3 | S2 | — (mask 0; 1.4028 / 1.1051 / 1.3222) | 0.176 | cuda:1 | 0.5641 | 0.4204 | 0.0253 | 0.5544 |
| BEN3 | S3 | — (mask 2; 0.9086 / 1.1106 / 1.2674) | 0.144 | cuda:1 | 0.6576 | 0.3089 | 0.1691 | 0.5220 |
| BEN3 | S4 | — (mask 0; 1.6125 / 1.4636 / 1.5237) | 0.148 | cuda:1 | 0.3471 | 0.6421 | 0.0321 | 0.3258 |
| RMBG-2.0 | S1 | `14ba7c585af3` | 6.46 | cuda:0 | 0.4482 | 0.5226 | 0.3693 | 0.1081 |
| RMBG-2.0 | S2 | `73def0638de7` | 2.59 | cuda:0 | 0.5665 | 0.4109 | 0.4047 | 0.1844 |
| RMBG-2.0 | S3 | `3da42c72dbbd` | 5.31 | cuda:1 | 0.5558 | 0.4258 | 0.5324 | 0.0418 |
| RMBG-2.0 | S4 | `d56d2df83bf5` | 1.25 | cuda:0 | 0.3513 | 0.6354 | 0.3565 | 0.0082 |
| segment | S1 | `181e8caba952` | 5.03 | cuda:0 | 0.4106 | 0.5894 | 0 | 0.4106 |
| segment | S2 | `82ac3250d918` | 3.41 | cuda:1 | 0.5668 | 0.4332 | 0 | 0.5668 |
| segment | S3 | `6da91693e75d` | 1.26 | cuda:0 | 0.5426 | 0.4574 | 0 | 0.5426 |
| segment | S4 | `8646727933f1` | 1.25 | cuda:1 | 0.3250 | 0.6750 | 0 | 0.3250 |
| alpha-matte | S1-S4 | — | — | — | not run: the plan runs it on the clip only | | | |

**What the rows show:**
- The three arms agree on the subject's area: their means sit within about 0.05 of each other on every still.
- They differ in how the edge is drawn:
  - **segment** is binary (partial share 0).
  - **BEN3** is mostly hard, with 3-17 % partial pixels.
  - **RMBG-2.0** is soft almost everywhere: 36-53 % partial, and opaque is never above 18 %. Most of its "inside" is just under 1, so composited it lets a trace of the background through. That shows on a light background as a faint veil.
- In throughput, BEN3 is about 0.15-0.18 s per still once loaded. The dw arms take 1.3-6.5 s per job, including the job overhead and the first load.

**Run directories** (MCP `output:` paths in `bench-matting`):
- RMBG-2.0, S1-S4: `matting-rmbg/20261219-120600-a73e88a7`, `-120630-43c38157`, `-120633-ac2c533f`, `-120633-9a921cf4`.
- segment, S1-S4: `templates/segment/20261219-120634-8416139f`, `-120636-be668ed8`, `-120639-b9e2f66d`, `-120639-78b1a4ea`.

**The pass check, over MCP:**
- `get_gallery_metadata` on `matting-rmbg/20261219-120600-a73e88a7/final/rmbg-0.0.png` reports mode RGBA with alpha transparent 0.522569, partial 0.369337 and opaque 0.108094.
- `get_output_image` shows the cutout.

## Clip

| Arm | Job | Wall | Card | Result |
|---|---|---|---|---|
| BEN3 | — | 17.52 s (0.141 s/frame), peak 7581 MiB | cuda:1 | 124 mattes. Coverage mean 0.1804, transparent 0.8151, partial 0.0096, opaque 0.1753 |
| RMBG-2.0 | `c535144a66b7` | 37 s to failure | cuda:0 | not run: `Workflow execution error: Step 'cutout': Content type image/png does not match result type <class 'dw.media_types.AudioVideo'>` |
| segment | `f5886028fbb7` | 53.7 s | cuda:1 | `matting-segment-clip/20261219-120749-5c37f0e2/final/segment-0.0.mp4`: 124 frames, 960x544. Coverage mean 0.1919, transparent 0.8036, partial 0.0096, opaque 0.1868 (read off the grey matte mp4, as for alpha-matte) |
| alpha-matte | `06e6358ec98b` | 115.8 s (load 25.7, encode 13.9, denoise 63.2 over 8 passes, decode 5.2); host peak 30046 MB | cuda:0 | `templates/ltx2/alpha-matte/20261219-125218-f602f133/final/LTX2AlphaMatte-final.2-0.0.mp4`: 121 frames, 960x544. Coverage mean 0.1859, transparent 0.7947, partial 0.0384, opaque 0.1669 |

alpha-matte's coverage is read off its grey matte mp4, so a few of its partial pixels are h264 noise near 0 and 255. Its subject area agrees with BEN3's to within 0.006.

### RMBG-2.0 × clip: no dw route (sweep finding 3)

Plan v2's sweep finding 3 said `per_frame` turns `remove_background` on a video into RGBA frames. It doesn't. Plan v4 (Q7) lets the failed job stand as the cell, with its error verbatim:

`Workflow execution error: Step 'cutout': Content type image/png does not match result type <class 'dw.media_types.AudioVideo'>` (job `c535144a66b7`)

- `video_frames` → `remove_background` (result `image/png`) fails because `per_frame` hands the step its frames as one `AudioVideo`.
- Saving as mp4 instead would drop the alpha, and `remove_background` has no mask output to save in its place.
- `for_each` expands only over a variable list known before the run, so there is no other dw route.
- Whether dw gains a video cutout is a question for #2011's build plan.

### alpha-matte × clip: failed twice, then fixed (#2027)

- The first two runs, `2109b0eceec0` and `9530b12d4190`, failed with `Could not run 'aten::slow_conv3d_forward' with arguments from the 'CUDA' backend`. The failure was in the LTX-2 VAE's `tiled_encode`, reached through `placement.py`'s `on_demand` path.
- That was a dw bug, filed as #2027 and fixed in `f08e7f57` (tensors passed to an on-demand component now follow its weights to the device).
- The rerun `06e6358ec98b` (`rerun_of` `9530b12d4190`, same arguments) completed. The #2027 tester's own verify runs (`04de91d1ac0b`, `34fc231576a0`, `6f16a51a2755`) also sit in `bench-matting`; they are not arms of this probe.

### Flicker

**Method:**
- `bench/temporal_flicker.py`'s flicker is the mean |ΔY| between consecutive frames, on a 0-255 scale.
- It is taken over the source clip's static mask: pixels that don't move in the source.
- Each arm's matte clip is scored on that same mask (`flicker`) and on the whole frame (`flicker_all`). Lower is steadier.
- **Against alpha-matte** (`matting_probe.py flicker --reference alpha-matte`):
  - `ratio` is the arm's flicker over alpha-matte's on the same mask.
  - `mean |Δ|` is the mean |arm matte − alpha-matte matte| (0-255) over every pixel of every frame: how far the arm's matte sits from the reference's.
- alpha-matte returns 121 frames (its `num_frames`), so every clip is cut to the first 121 of the source's 124. The static mask over those is `static_share` 0.1085.

| Arm | flicker (static region) | ratio to alpha-matte | flicker_all | ratio to alpha-matte | mean \|Δ\| from alpha-matte |
|---|---|---|---|---|---|
| alpha-matte (reference) | 0.0647 | 1 | 1.0396 | 1 | 0 |
| BEN3 | 0.0315 | 0.486 | 0.9856 | 0.948 | 1.6417 |
| segment | 0.2154 | 3.328 | 1.1009 | 1.059 | 3.4543 |

**Reading:**
- On the static region, BEN3's matte is about half as unsteady as alpha-matte's, and segment's is over three times as unsteady.
- Over the whole frame, BEN3 and segment are each within 6 % of alpha-matte (ratios 0.948 and 1.059), because the walking figure's real motion dominates.
- BEN3's matte is also nearer alpha-matte's than segment's is, at about half the mean |Δ|.
- The first build's numbers, taken over all 124 frames with no reference (BEN3 0.0302, segment 0.2336 on the static region), agree with these.

## Crop sheets

- Each sheet is 1:1 crops of a still's hard regions: rows are crop × background (checkerboard, then mid-grey), columns are arms.
- Each arm's alpha is laid over the source RGB, with no colour decontamination, so a fringe in the source's own background colour shows as it is.

The sheets are assets in workspace `bench-matting`, copied in by Don (plan v4, Q8). `list_assets(workspace="bench-matting", prefix="matting/")` returns each reference below, and `get_output_image` shows it.

| Sheet | Crops (x, y, w, h) | Arms (columns) |
|---|---|---|
| `asset:matting/sheet-s1-maren.png` | hair 800,300,256,256; hands 200,1350,256,256 | BEN3, RMBG-2.0, segment |
| `asset:matting/sheet-s2-redhair.png` | hair-side 1300,1100,320,320; hair-top 900,100,320,320 | BEN3, RMBG-2.0, segment |
| `asset:matting/sheet-s3-cartoon.png` | beard 360,170,160,160; fist 30,150,128,128 | BEN3, RMBG-2.0, segment |
| `asset:matting/sheet-s4-gloves.png` | laces 380,30,256,256; glove-edge 760,560,256,256 | BEN3, RMBG-2.0, segment |
| `asset:matting/sheet-clip-f10.png`, `asset:matting/sheet-clip-f62.png`, `asset:matting/sheet-clip-f115.png` | head 400,20,240,200; coat-edge 360,260,160,200 | BEN3, segment, alpha-matte |

- RMBG-2.0 has no clip column: it has no clip matte (above).
- **The clip sheets were redrawn with an alpha-matte column in the finish.** The redrawn three-column sheets (752x922) are installed in `bench-matting` under the same names (Q8 copy, 2026-12-19).
- The source copy of every sheet is `/home/harnest-agent/matting/sheets/` on lem. The two-column clip sheets are kept in its `v1/`.

**What the S1 sheet shows:**
- **BEN3** keeps separate hair strands crisp, with little partial alpha.
- **RMBG-2.0** is soft. It carries a white fringe from the bright sky (no decontamination).
- **segment** is blocky and binary, and keeps blobs of background inside the hair.

**What the clip sheets show (frame 62):**
- **BEN3** has a clean, hard edge. It trims the flyaway hair strands.
- **segment** keeps a warm fringe of the source's background along the hair and coat. At the head crop's lower right it keeps a background blob.
- **alpha-matte** keeps the most of the flyaway strands. It leaves a light rim around the hair and the coat edge, which shows on mid-grey.

## Deviations from the plan

- **VRAM is not like for like across arms.** BEN3's is the card-level peak from `nvidia-smi`, and the dw arms report none per job.
- **ORT warnings.** ORT logged `No registered plugin EP device found for 'CUDAExecutionProvider' with device_id=1`, plus Memcpy-node warnings. The card-1 memory rise (2152 → 7581 MiB) and the 0.15 s per still show the graph ran on the GPU.

## Question for Don

**Decision for Don:** Looking at the crop sheets, whose edges do you prefer: BEN3, RMBG-2.0 or segment on the stills, and BEN3, segment or alpha-matte on the clip?
**Kind:** taste   **Default:** BEN3 is preferred: #2011 goes on to plan a BEN3 arm in dw (its licence is MIT, and RMBG-2.0's is non-commercial).
**If otherwise:** If RMBG-2.0, segment or alpha-matte (for clips) reads as good enough, #2011 closes with no new arm, and this record is its answer.   **Reversible:** yes
