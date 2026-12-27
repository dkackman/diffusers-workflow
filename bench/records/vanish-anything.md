# H3-Vanish-Anything on dw - stage 1 record (#2283, feature #2277)

**Status (plan v2): the LoRA loads, fits in 24 GB and removes the turbines, on one clip at one seed.**
The run used the smaller reference size (`canvas_short_edge` 384). 768 was not run (see *Why 768 was
skipped*). Whether this beats what dw already has is stage 2's question, which is not approved.

Written by claude-opus-5-6 (anthropic), build session, 2026-12-27 (lem on develop @ 7a081df2, dw
0.29.0-alpha.1, diffusers 0.44.0.dev0, torch 2.14.1+cu130, peft 0.21.2).

**LoRA:** `subash/H3-Vanish-Anything` (gated, 620 MB), pinned to `9194e61a0784a65aa6c4577be4f64279b234dcfc`.

## Key check (header only, before the download)

`scripts/probes/aitoolkit_lora/keydiff.py check h3 "subash/H3-Vanish-Anything::h3_vanish_anything.safetensors"`

| Keys in the file | After conversion | Matched | Unmatched | `.diff` / alpha / other / unchecked |
|---|---|---|---|---|
| 416, all under `diffusion_model` | 624 | **624** | **0** | 0 / 0 / 0 / 0 |

Every key lands, so the download went ahead.

## Run

`bench/workflows/vanish-anything.json` at its defaults: MiniMax-H3 ref2va, int4, sparse attention, the LoRA at
1.6 and no turbo LoRA, 26 steps (25 passes), CFG 1, video_shift 12, seed 0, 672x384, 124 frames. The clip
(`asset:bench/2017/edit-remove-turbines/source-124.mp4`, 832x480) is both the video reference and a guide from
frame 0, and `hold_audio` keeps its sound. Workspace `bench` on lem, cuda:1 (RTX 3090, 24,124 MB).

| `canvas_short_edge` | Job | Wall | Per pass | Denoise | GPU memory | Host RAM | Turbines |
|---|---|---|---|---|---|---|---|
| 384 | `b84f275861e5` | 670 s (11.2 min) | 23.6 s (first 25.9 s) | 594.0 s | 13,844 MB | 23,905 MB | **gone** |
| 768 | not run | - | - | - | - | - | - |

- **GPU memory** is `gpu_memory_reserved_mb` in the job's memory event at the end of denoise, as in
  `viggle-remake.md`. The events carry no maximum, so the true peak may be higher. The job did not run out of memory.
- **Host RAM** is the job's peak committed memory, from `get_job`.
- The rest of the wall time: load 9.1 s, encode 49.3 s, decode 12.2 s, save 0.7 s.
- Output: `VanishAnything/20261227-175942-257375f5/final/vanish-0.0.mp4`, h264, 672x384, 124 frames, 24 fps, AAC
  stereo. Its soundtrack is the source's: correlation 0.9994 at zero lag. It was measured, not listened to.
- Validation warns that the file name names neither `ref2v` nor `fl2v`. That is expected for this file.

## What the frames show

Every fourth frame was looked at whole, and twelve frames across the clip were cropped to the turbine area and
contrast-stretched. The source was compared side by side at the start, middle and end.

| Where | Source | Output |
|---|---|---|
| Start (frame 0) | tall tower by the track, two smaller turbines on the horizon | none of the three, no shadow; sky and horizon filled in |
| Middle (frame 62) | the same three, with the tall tower's steps and shadow on the grass | none of them, steps and shadow also gone |
| End (frame 123) | the same | the same: all gone |

No tower, blade, ghost or turbine shadow was found in any sampled frame. The building, track, fields, clouds,
tree shadows and rising camera move are kept.

Defects and limits:
- **Small detail is redrawn.** A short post on the grass left of the track bend is in the source and should have
  stayed. In the output it is a faint smear a few pixels across, clearest from about frame 62 on.
- Distant grass and the horizon look softer than in the source. The output is also smaller (672x384 against
  832x480), so some of that is the size. How much changed outside the turbines was not measured.
- Contrast stretching shows a faint grid texture in the sky. It is not turbine-shaped.
- Flicker was not measured. These verdicts are from still frames.
- No run without the LoRA was made, so this does not show how much of the removal is the LoRA's doing and how
  much H3's own. That control is in stage 2.

## Why 768 was skipped

The plan's rule (Don's ruling, 2026-12-27): "384 removes the turbines cleanly: stop. Don't run 768." It did, so
768's time, memory and fit are still unknown. The run used 11.2 of the 110 approved GPU minutes.

## Beside the Viggle baseline

Viggle `edit` r128 on the same clip (`28ea0cb9d623`, `viggle-remake.md`) took 16.6 min and 22,680 MB. It is not a
like-for-like comparison: it ran at 832x480, on cuda:0, with 6 passes, and it needs two edited stills that this
route does not.
