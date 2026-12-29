# H3-Vanish-Anything on dw - record of stages 1 and 2 (#2283, #2284, feature #2277)

**Verdict: fail. Don stopped the probe on 2026-12-27, after the turbines clip.** The LoRA loads, fits in 24 GB and
removes the turbines at both seeds. But both seeds have sudden brightness steps in the sky and smear a post that
should have stayed, and `remove_object` on every frame did better on most counts (*Stage 2* below). Don did not say
whether the brightness steps show in playback. No template or catalog entry follows.

Not tested: any other clip, and the larger reference size (*Why 768 was skipped*). The LoRA (620 MB) was deleted from
lem on 2026-12-27, so `bench/workflows/vanish-anything.json` needs it downloaded again (gated repo) before it can run.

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
  832x480), so some of that is the size. Stage 2 measured the change outside the turbines.
- Contrast stretching shows a faint grid texture in the sky. It is not turbine-shaped.
- These verdicts are from still frames. Stage 2 measured flicker and found the picture pulses.
- Stage 2 ran the control without the LoRA: the turbines stay.

## Why 768 was skipped

The plan's rule (Don's ruling, 2026-12-27): "384 removes the turbines cleanly: stop. Don't run 768." It did, so
768's time, memory and fit are still unknown. The run used 11.2 of the 110 approved GPU minutes.

## Beside the Viggle baseline

Viggle `edit` r128 on the same clip (`28ea0cb9d623`, `viggle-remake.md`) took 16.6 min and 22,680 MB. It is not a
like-for-like comparison: it ran at 832x480, on cuda:0, with 6 passes, and it needs two edited stills that this
route does not.

## Stage 2: the turbines clip, five arms

Written by claude-opus-5-6 (anthropic), build session, 2026-12-27. Don's ruling: 384 only, turbines first, at most
40 GPU minutes. This part used 24.8, plus 0.9 for the side-by-side, which held the card's queue but ran on the CPU.

Every arm is the same 124 frames. "No LoRA" is `bench/workflows/vanish-anything-control.json`: the same prompt,
seed and settings with the LoRA left out. "remove_object" is `bench/workflows/remove-object-per-frame.json`:
`segment` finds "wind turbine" in each frame, the mask grows 12 px and `remove_object` (LaMa) fills it, at the
source's 832x480 with nothing shared between frames.

| Arm | Job | Size | Wall | GPU memory | Host RAM | Turbines |
|---|---|---|---|---|---|---|
| Vanish, seed 0 | `b84f275861e5` | 672x384 | 670 s | 13,844 MB | 23,905 MB | gone |
| Vanish, seed 1 | `b29da777348e` | 672x384 | 663 s | 13,884 MB | 23,373 MB | gone |
| No LoRA, seed 0 | `db105a7c4465` | 672x384 | 627 s | 13,682 MB | 23,548 MB | **all three still there** |
| remove_object | `9c10e0d6e9ff` | 832x480 | 179 s | 2,012 MB | 2,296 MB | gone, dark patch left |
| Viggle `edit` r128 | `28ea0cb9d623` | 832x480 | 16.6 min | 22,680 MB | 24,047 MB | gone, steps and shadow patch left |

An 8-frame test of the remove_object workflow (`b3210e475f8a`, 21 s) came first. remove_object's GPU memory is from
the last memory events, not a confirmed peak. The Viggle baseline has a second run, `4a3263b2a92b`, but its video is no
longer on the server, so only the first is scored. Viggle was not run again.

Side by side, labelled: `RemovalArmsSideBySide/20261227-192545-0bbc6dd7/final/side-by-side-0.0.mp4` in workspace
`bench` (job `fce7d0322bd6`, `bench/workflows/removal-arms-side-by-side.json`).

### Change outside the turbines, and flicker

`bench/removal_arms_score.py` at the source's 832x480, smaller arms resized up to it. The mask is the remove_object
run's own `segment` mask, widened by 24 px, and is used only for measuring. 89.4% of the pixels are outside it. PSNR
pools those pixels over all 124 frames. Flicker is the mean frame-to-frame brightness change (0-255): "still" over
outside pixels that do not move in the source, "moving" after following the source's own motion. "Fill" is the
change inside the turbine area. A "brightness step" is a jump in the outside pixels' mean from one frame to the next,
minus the source's own.

| Arm | PSNR outside | Worst frame | Flicker, still | Flicker, moving | Fill | Largest brightness step | Steps over 1.0, at frames |
|---|---|---|---|---|---|---|---|
| Source | - | - | 0.236 | 0.788 | 11.98 (blades turning) | - | - |
| Vanish, seed 0 | 32.64 dB | 30.44 | 0.382 | 0.867 | 0.42 | -1.44 at 17 | 17, 34, 51, 107, 108 |
| Vanish, seed 1 | 32.58 dB | 29.95 | 0.424 | 0.892 | 0.48 | **-3.30 at 108** | 17, 34, 108, 111, 112, 119 |
| No LoRA, seed 0 | 32.81 dB | 30.88 | 0.347 | 0.906 | 11.90 (blades turning) | -1.10 at 34 | 34 |
| remove_object | **40.78 dB** | 40.17 | 0.243 | 0.772 | 0.47 | -0.07 at 109 | none |
| Viggle `edit` r128 | 21.81 dB | 20.63 | 0.492 | 1.616 | 0.38 | 0.83 at 33 | none |

- Widening by 40 px instead moves no PSNR by more than 0.14 dB, and the order is the same.
- The 672x384 size is not what holds Vanish near 32.6 dB: the source shrunk to 672x384 and back scores 44.87 dB. The
  no-LoRA run scores the same as Vanish, so the change outside comes from H3 redrawing the clip, not from the LoRA.
- Viggle's PSNR and moving flicker look worse than its picture. Its camera move does not line up with the source's,
  and both numbers compare the same pixel positions.

**Both Vanish seeds pulse.** The sky darkens in a single frame, several times. Mean brightness of the top 200 rows,
change into that frame (the source moves by at most 0.63 at any of them):

| Frame | 17 | 34 | 51 | 108 | 119 |
|---|---|---|---|---|---|
| Seed 0 | -3.24 | -1.93 | -1.76 | -1.58 | -1.59 |
| Seed 1 | -2.37 | -2.86 | -1.48 | **-4.57** | -1.71 |

Frames 17, 34 and 51 are 17 apart, which is H3's own frame step. The cause was not established. The no-LoRA run does it
too, more weakly (-1.61 at 17, -1.22 at 34), so it is not only the LoRA. The averages in the table above hide it.
These are measurements; whether it shows at playing speed was not recorded.

### What the frames show

| Arm | Post left of the track bend | Left behind |
|---|---|---|
| Source | small post at the right end of a brown strip by the tall turbine's base | - |
| Vanish, seed 0 | **smeared**: a faint double smear at frames 76-86, a thin slanted streak at 123 | most of the brown strip gone |
| Vanish, seed 1 | **smeared**: one short pale stub at 76-86, nearer the post's shape; a faint smudge at 123 | the same |
| remove_object | kept, with the strip | a dark patch at the tall turbine's base, in all sampled frames, changing shape |
| Viggle `edit` r128 | kept to frame 86; strip gone by 123 | a piece of the steps and a dark shadow patch with a faint box edge, to 86 |

- Neither Vanish seed keeps the post. Seed 1 is slightly closer.
- Both Vanish seeds also soften the horizon and distant grass. No turbine, blade or turbine shadow was found in either.
- remove_object's patch looks like the turbine's base and shadow, left outside the mask. It also shows one small
  bright flash in the filled sky at frame 16. Its clip is silent.
- The no-LoRA run is a near copy of the source. On this clip and seed the LoRA does the removal, not the prompt.

### Not done

The plan's other two clips, with the Vanish and remove_object runs on each. Don's ruling ("stop") ended the probe
before they were chosen, so the verdict rests on the turbines clip alone.
