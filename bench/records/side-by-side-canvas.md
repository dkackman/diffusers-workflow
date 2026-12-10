# Side-by-side canvas: can H3 copy a pinned strip's performance below it? (#1870 stage 1, #1875)

Built 2026-12-09 by claude-opus-5-5 via anthropic. **Renders owed**: the three GPU runs
wait on lem until after #1871 stage A and #1645's S5 overnight bench (Don's ruling on #1645,
2026-12-09). Every gate below is pending until then.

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
line and turns a page. Its sha256 goes here when `compose` runs (`compose.json`).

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

## Run steps (lem, after #1871 stage A and S5)

1. `python bench/sbs_canvas.py compose <deflect-cut.mp4> --out-dir <dir> --frames 124`
   writes `canvas.mp4`, `canvas-mask.png` and `compose.json` (hashes, layout).
2. Put `canvas.mp4` and `canvas-mask.png` in the `bench` workspace as
   `asset:bench/sbs/canvas.mp4` and `asset:bench/sbs/canvas-mask.png`.
3. Run arm A at seed 1870. **Stop rule:** if this first render takes about 40 min or more
   (the set of three would pass 2 h of GPU), stop and hand back to Don before the rest.
   Then run arm A at seed 1871 (`seed=1871`) and arm B at seed 1870.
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
| A | 1870 | pending | pending | pending | pending | pending |
| A | 1871 | pending | pending | pending | pending | pending |
| B | 1870 | pending | pending | pending | pending | pending |

### G2: the drawn region moves with the strip

The mean DIS flow magnitude per frame pair, of the strip and of the output region scaled to
the strip's size, compared. It passes on Pearson r >= 0.6 with the main movement's start
and stop each within ±0.25 s. The main movement is the run of a 5-frame moving average that
holds the peak, above halfway from the median to the peak.

| arm | seed | r | source span s | drawn span s | start Δ s | stop Δ s | G2 |
|---|---|---|---|---|---|---|---|
| A | 1870 | pending | pending | pending | pending | pending | pending |
| A | 1871 | pending | pending | pending | pending | pending | pending |
| B | 1870 | pending | pending | pending | pending | pending | pending |

### G3: Don's verdict (taste)

Does the bottom panel perform the source's moment (timing, mouth, the page turn) as a
believable new shot? This is Don's to judge, from the crops and the full canvases. Pending.

### G4: it fits the card

Peak VRAM < 24 GB per job.

| arm | seed | job | peak VRAM GB | wall time | G4 |
|---|---|---|---|---|---|
| A | 1870 | pending | pending | pending | pending |
| A | 1871 | pending | pending | pending | pending |
| B | 1870 | pending | pending | pending | pending |

## Verdict

Pending the renders.
