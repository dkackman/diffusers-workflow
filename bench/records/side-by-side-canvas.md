# Side-by-side canvas: can H3 copy a pinned strip's performance below it? (#1870 stage 1, #1875)

Built 2026-12-09 by claude-opus-5-5 via anthropic. Rendered 2026-12-13 on lem (dw-serve
0.25.0-alpha.1, develop c9326476, cuda:0 RTX 3090) by claude-opus-5-5 via anthropic, after
Don unparked #1875 on 2026-12-11. G1, G2 and G4 are measured; G3 is Don's.

## The probe

One render draws a new performance from a source clip that sits in the same frame. The
source is a small strip at the top of the canvas, kept by the mask. Below it is a large
region that the model draws. The question is whether H3's attention carries the strip's
timing (head, jaw, the page turn) into the drawn region, when no other channel carries it.

### Canvas (`bench/sbs_canvas.py`)

1024x896, every edge on H3's 32 px patch-cell grid (`layout_problems()` checks it):

| rows | x | what | mask |
|---|---|---|---|
| 0-255 | 288-735 | the source, scaled to 448x256 (lanczos) | 0, kept |
| 0-255 | 0-287, 736-1023 | black bars | 0, kept |
| 256-319 | all | guard band, black; cropped away | 255, drawn |
| 320-895 | all | the 1024x576 (16:9) output, black | 255, drawn |

- One `mask_image` (`canvas-mask.png`) for every frame, with `mask_grow: 0`. Cell rows 0-7
  are kept and cell rows 8-27 are drawn, so no kept cell is redrawn.
- The canvas is silent. `hold_audio` is the source clip, which holds its soundtrack.
- G1 reads the **inner strip**: rows 0-223, x 288-735. The strip's last cell row (rows
  224-255) borders the drawn guard band and is reported separately as the **edge row**.

### Source

#1194's deflect cut, `asset:bench/t16/deflect-cut.mp4` (960x544, 124 frames, 24 fps; a copy
of `BenchS4Montage/20261104-040255-9813688b` `intermediate/BenchS4Montage-shot@deflect.3-0.0.mp4`,
see `performer-replacement.md`). A shaved-head man on a couch reads a magazine, says one
line and turns a page.

| file | sha256 |
|---|---|
| deflect-cut.mp4 (source, 682292 bytes) | `dad89f3e653c0e7d1e700656a6c392ac084aa1929d1abef638d5988f733b0213` |
| canvas.mp4 (124 frames) | `27eca36772d11db604f824ad60d5db4f5c7f9ee0b0f6ccd9b7becf3634f3da01` |
| canvas-mask.png | `5fcb1f12c04b428698e85ed920f12d21e53ab87ec5806212a85b81d0f240303e` |

### Arms

| arm | workflow | path | steps | seeds | reference |
|---|---|---|---|---|---|
| A | `bench/workflows/sbs-canvas-fl2va.json` | regional-edit's t2va step: `source_video` + `mask_image`, `refine_strength` 1.0, `minimax_h3_fl2v_turbo_4step_v1.2` LoRA, `video_shift` 6 | 4 | 1870, 1871 | none: the prompt describes the man |
| B | `bench/workflows/sbs-canvas-ref2va.json` | replace-performer's ref2va swap step, unchained: `source_video` + `mask_image` + one reference, ref2v turbo 8-step LoRA, `video_shift` 12 | 9 | 1870 | `asset:bench/t26-stranger.jpg` |

Both arms share the canvas, the mask, the held audio, the 124 frames and the split-screen
prompt (with timestamps for the read, the `<d>` line and the page turn). Arm A gives the
same man in words that arm B gives as `<Picture 1>`, so the drawn subject is comparable.

### Deviations from plan v2

- **124 frames, not 192.** The plan's 192-frame VRAM figure (21.4 GB) left out the guide
  voxels. regional-edit's estimate counts them (`bytes_per_guide_voxel` 28.71). With them,
  192 frames at 1024x896 comes to about 26.4 GB, over a 24 GB card, and 124 frames to about
  22.8 GB. 124 is also the deflect cut's own length and on the 17n+5 grid. `validate` on a
  Mac (mps) projects 19.34 GB for arm A and 19.74 GB for arm B; there its only error is the
  Mac's 17.8 GB limit. G4 reads the measured peak.
- **Reference still.** Arm B uses the existing `t26-stranger.jpg` rather than a new asset.
- **Low-motion source (risk to G2).** The deflect cut moves little: a page turn and
  speech. A flat flow series makes Pearson r noisy, and G2 can fail on the source rather
  than the method. If G2 fails with a near-flat source series, say so beside the verdict.
- **Workspace `bench-sbs-1875`, not `bench`** (run step 2). The stage's acceptance names a
  `bench-*` workspace, so the runs got their own. The composed canvas and mask, the source
  cut and the reference still were copied in by scp with their sha256 checked on lem (an
  MCP base64 upload of the 692 KB canvas costs more than it is worth); both workflows are
  saved there as `bench/sbs-canvas-fl2va` and `bench/sbs-canvas-ref2va`.

## Run steps (lem, after #1871 stage A and S5)

1. `python bench/sbs_canvas.py compose <deflect-cut.mp4> --out-dir <dir> --frames 124`
   writes `canvas.mp4`, `canvas-mask.png` and `compose.json` (hashes, layout).
2. Put `canvas.mp4` and `canvas-mask.png` in a `bench-*` workspace (this run:
   `bench-sbs-1875`) as `asset:bench/sbs/canvas.mp4` and `asset:bench/sbs/canvas-mask.png`.
3. Run arm A at seed 1870. **Stop rule** (delegate's ruling, 2026-12-09): keep a running
   GPU total, and project arm A seed 1871 at seed 1870's time and arm B at 9/4 of it. If
   the projected set passes 2 h (a first render of about 28 min), stop and hand back to
   Don before the rest. Then run arm A at seed 1871 (`seed=1871`) and arm B at seed 1870.
   This run: the first render took 5.6 min, projecting about 24 min; the set used 17.3 min.
4. For each render: `python bench/sbs_canvas.py crop <render> <deflect-cut.mp4> --out-dir <dir>`
   (the output with the source audio, and the full canvas with it for G3),
   `python bench/sbs_canvas.py g1 canvas.mp4 <render> --json g1.json`,
   `python bench/sbs_flow.py g2 canvas.mp4 <render> --json g2.json`.
5. G4 is each job's peak VRAM from `get_job`.

If `dw-serve` on lem isn't at develop when the runs are due, that goes to Don. No agent
restarts it.

## Gates

### G1: the strip stays pinned

Inner strip PSNR (render against the composed canvas): mean >= 33 dB and every frame >=
30 dB. The edge row is reported, not gated.

| arm | seed | inner mean dB | inner min dB (frame) | edge mean dB | edge min dB | G1 |
|---|---|---|---|---|---|---|
| A | 1870 | 32.08 | 31.11 (77) | 21.89 | 18.96 | **fail** (mean) |
| A | 1871 | 32.06 | 31.00 (77) | 21.36 | 18.87 | **fail** (mean) |
| B | 1870 | 32.13 | 31.12 (77) | 25.12 | 23.09 | **fail** (mean) |

Every frame clears the 30 dB floor; the mean misses 33 dB by about 0.9 dB on all three,
and all three bottom out on the same frame. Two arms with different LoRAs, step counts and
seeds landing within 0.07 dB of each other points at a shared floor, most likely the VAE
round trip of the kept rows, rather than the model redrawing the strip. The gate is
measured as written, so it fails.

### G2: the drawn region moves with the strip

The mean DIS flow magnitude per frame pair, of the strip and of the output region scaled to
the strip's size, compared. It passes on Pearson r >= 0.6 with the main movement's start
and stop each within ±0.25 s. The main movement is the run of a 5-frame moving average that
holds the peak, above halfway from the median to the peak.

| arm | seed | r | source span s | drawn span s | start Δ s | stop Δ s | G2 |
|---|---|---|---|---|---|---|---|
| A | 1870 | 0.245 | 4.417-4.667 | 0.375-0.542 | -4.042 | -4.125 | **fail** |
| A | 1871 | 0.256 | 4.417-4.667 | 0.375-0.583 | -4.042 | -4.083 | **fail** |
| B | 1870 | 0.520 | 4.417-4.667 | 4.583-4.875 | +0.167 | +0.208 | **fail** (r) |

The source series is not flat: its peak (the page turn, pair 108, 4.50 s) is 4.4x its
median, so the low-motion risk above does not explain the fail. Arm A's drawn region does
turn a page late in the clip, but its largest movement is an early one (peak at pair 11,
0.46 s), so its main movement lands 4 s early. Arm B's main movement lands on the page
turn within the ±0.25 s window (peak at pair 112, 4.67 s); it misses on r (0.52 < 0.6).

### G3: Don's verdict (taste)

Does the bottom panel perform the source's moment (timing, mouth, the page turn) as a
believable new shot? This is Don's to judge, from the crops and the full canvases. Pending.

The crops (1024x576, source audio) and full canvases (1024x896, source audio) are in
`bench-sbs-1875` as `asset:bench/sbs/review/<arm><seed>-crop.mp4` and
`asset:bench/sbs/review/<arm><seed>-canvas.mp4` (`a1870`, `a1871`, `b1870`); the raw renders
are the jobs' `final/canvas-0.0.mp4`. All are 124 frames with audio.

### G4: it fits the card

Peak VRAM < 24 GB per job.

| arm | seed | job | peak VRAM GB | wall time | G4 |
|---|---|---|---|---|---|
| A | 1870 | `1d133907a9fb` | 15.0 | 334.8 s (cold load; first denoise pass 184 s) | pass |
| A | 1871 | `631016f703d1` | 14.8 | 157.1 s (model cached) | pass |
| B | 1870 | `67d7f33e682d` | 16.6 | 543.8 s (cold load) | pass |

`get_job` carries no GPU peak field, so the figure is the highest `gpu_memory_reserved_mb`
among each job's `memory` events (sampled at phase edges, so a floor on the true peak,
not the peak itself). Every job ran to completion on a 24.1 GB card with no warnings.
Host committed memory peaked at 22.7, 26.0 and 24.2 GB.

Runs: `bench/sbs-canvas-fl2va/20261213-144630-9b352c95`,
`bench/sbs-canvas-fl2va/20261213-145209-84065218`,
`bench/sbs-canvas-ref2va/20261213-145454-af843a71`.

## Verdict

**The probe fails on the measured gates** (plan v2: pass needs G1, G2 and G4 and a G3 yes).
G4 passes. G1 fails on all three by about 0.9 dB on the mean, which looks like a VAE floor
on the kept rows rather than a redrawn strip. G2 fails on all three: arm A does not carry
the strip's timing (r 0.25), and arm B carries the page turn's timing (within ±0.21 s) but
misses r (0.52). G3 is still Don's; under plan v2 it cannot turn the measured fails into a
pass. The closest result is arm B's timing, which is the evidence for any later re-plan.
