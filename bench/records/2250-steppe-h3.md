# Steppe-H3-Video against today's H3 upscale and refine (#2266, feature #2250)

**Status: measured and judged.** All three arms ran on both takes; none was dropped. Made
and measured 2026-12-27 by `claude-opus-5-6` via `anthropic` in build sessions.

**Verdict (Don, 2026-12-27, on #2250): yes, B (Steppe, no refine) looks as good as A
(today's upscale and refine).** It covers both takes together, with no separate notes. Two
takes are enough to plan an engine option, not to change a default.

**Later verdict (Don, 2026-12-27, on #2296): not built, because a native take wins.** The
verdict above still stands, but Don would deliver a native 1344x768 take, enlarged to
1920x1088, over Steppe's clip. See *Against a native take*.

No engine code changed. The measurements below don't name a winner on quality.

- **Hardware:** lem, one RTX 3090 (24 GB), torch 2.14.1+cu130.
- **Script:** `bench/h3_steppe_probe.py` makes arms B and D and measures flicker. Arm A is
  a server job from `refvsr-a-unseeded`, saved in the workspace: a copy of
  `bench/workflows/refvsr-a.json` without its seed (see *Arms*).
- **Steppe code:** `github.com/tensorforger/ComfyUI-Steppe` at
  `cc222d13a104fa80c2729422766076dccc12e586`, read before it was run. It runs as
  `harnest-agent` in its own process, under `python -I` with `HF_HUB_OFFLINE=1`.
- **Steppe weights:** `TensorForger/Steppe-H3-Video` at
  `0a66a15bbbf78fccf71760bfbf877f4a55c7405b`, file
  `steppe_h3_video_259M_4step.safetensors`, 519,826,696 bytes, sha256
  `1cf8f2460b16106a50d7d87d0640bc1f5e0c6a74612ce6e9a2f11dada689d31c`. Loaded from the
  local file; the script refuses any other hash or commit.
- **Workspace:** `probe-2250` holds the takes, the arm clips and the workflows.

## Arms

All three make 1920x1088 from the same 960x544 file, with no change to the frame count.

| arm | upscale | refine |
|---|---|---|
| A (today) | `upscale_h3_latents` | `refine_tiles`, strength 0.2, 5 steps |
| B | Steppe, 4 steps, default HFF, seed 42 | none |
| D (soft floor) | `upscale_h3_latents` | none |

B and D start from one saved latent per take. A re-encodes the same file in its own job,
because a server job cannot be handed a latent.

**Arm A's refine is unseeded, so it can't be reproduced exactly.** With a seed,
`refine_tiles` failed on this server (job `2cca6108b8dd`, bug #2295): it drew the canvas
noise on the CPU with a `cuda` generator. The copy sets `no_generator: true` and keeps every
other setting. The noise is still one draw for the whole canvas, shared by the tiles. The
fix for #2295 reached `develop` during this work; T2 stayed unseeded so both takes match.

A's four tiles are 1344x768 and meet in two bands: x 576 to 1344 and y 320 to 768. Steppe
ran untiled on both takes.

## Takes

Both are 960x544, 124 frames, 24 fps, seed 42, 5 steps, int4 with the 768p turbo LoRA.

| take | shows | job | time |
|---|---|---|---:|
| T1 | one small face: a full-figure woman in a houndstooth coat, brick wall and cobbles | `7b086cb54ed9` | 83 s |
| T2 | fast motion: a dancer in a checked shirt, tiled wall and herringbone floor | `67850d2e8caf` | 78 s |

T1's soundtrack is near silent and T2's is quiet. No arm changes the sound.

## Steppe outside the GPU

The Steppe step was run once on lem's CPU, with the pinned code and weights and a small
random latent. It loaded from the local file in dw's venv with nothing installed, and
returned finite latents at twice the height and width (6x10 to 12x20, 7 latent frames).
This shows that it runs. It says nothing about picture, speed or memory.

## First run, stopped before Steppe

On 2026-12-27 the first run encoded T1 (34.4 s, 13.15 GB peak allocated, after an 8.7 s VAE
load) and then exited 1. The Steppe process, as `harnest-agent`, could not read the latents
file: safetensors writes its files `0600` whatever the umask, and reports one it may not
read as missing. The fault was in this probe's script and says nothing about Steppe. The
script now opens up each latents file it saves, and passes a small one both ways between
the two accounts before it uses the card. T1's encode is kept.

## Clips

Each is 1920x1088, 124 frames, 24 fps, the same count as its source. They are assets in
`probe-2250` under `steppe-2266/`.

| clip | made by | sha256 |
|---|---|---|
| `T1-A-refine-0.0.mp4` | job `2a7fab934e90` | `9666a2cbb8d5fde82eef545503cacbb79ca7bf92e5dcb1bdfae4fedc45c8b1a4` |
| `T1-B-steppe-0.0.mp4` | script | `b337b000eb9e71eb9928d7fa1bd93557bf4ce08569317313424f3d8b269c50f2` |
| `T1-D-upscale-0.0.mp4` | script | `f74f346c9ff14eaaf35096eb83320fa1a03c6cd73becdaad6857261ca9771fa7` |
| `T2-A-refine-0.0.mp4` | job `f2d3fc88f112` | `6794a261f85e3c7156d229cecbf22a04c6f2b0d59d8bb104327a712fcd636260` |
| `T2-B-steppe-0.0.mp4` | script | `7639fa0fd4b68e5f32c26641e8fc1d61f394ddf3adb29f004201f1a7cb309e05` |
| `T2-D-upscale-0.0.mp4` | script | `b274097f495dc1d9cdfad96a2f01ef269bd9ec2688be12399d129f4f92481211` |

Sources: T1 `32dcf30658db44dc6d83ecadd874ee3d832e5079238359f057907e5bdde2b20d`, T2
`1be2d5f65e2c8759600e4c5a67f683f51ac552f4c81883f591b86147326b8512`. The script's own
results are the asset `steppe-2266/probe.json`.

## Stills and crops

T1 is shown at frame 88 and T2 at frame 18, from jobs `0035199a6248` and `ebc8244d0b33`. The
full frames are `T1-{source,A,B,D}-f088.png` and `T2-{source,A,B,D}-f018.png`.

Each crop sheet is one row: source, A, B, D, all at the same position. The arms are 512x512
at 100%; the source panel is the same region of the 960x544 frame enlarged 2x.

- Face: `T1-crop-face-f088-source-A-B-D.png`, `T2-crop-face-f018-source-A-B-D.png`.
- Where A's tiles meet, centred on the corners of the overlap bands:
  `T1-crop-seam-<x>x<y>-f088-source-A-B-D.png` and `T2-crop-seam-<x>x<y>-f018-source-A-B-D.png`,
  for 576x320, 1344x320, 576x768 and 1344x768.

## Colour check

Each clip made by the script is compared with its source. It passes when each channel's mean
is within 8 of 255 and its spread within 15%. Both limits are this probe's own. All four
passed on their first decode. Arm A's clips were not put through this check.

| clip | mean shift R, G, B | spread ratio R, G, B |
|---|---|---|
| T1-B | -0.5, -1.0, -2.0 | 0.98, 0.97, 0.933 |
| T1-D | -1.26, -2.21, -4.17 | 1.002, 0.975, 0.933 |
| T2-B | -0.03, 0.19, -0.61 | 0.98, 0.988, 0.987 |
| T2-D | 1.59, 1.76, 0.09 | 1.006, 1.015, 1.018 |

## Time and peak VRAM

Peaks are GiB. **B and D's peaks and A's are measured differently, so compare them only
roughly.** B and D's are torch's own, allocated / reserved, in the process that ran the step.

| step | model load | step time | load peak | step peak |
|---|---:|---:|---:|---:|
| T1 encode, shared by B and D | 8.66 s | 34.4 s | 9.71 / 9.73 | 13.15 / 14.65 |
| T2 encode, shared by B and D | 4.2 s | 34.58 s | 9.72 / 9.74 | 13.16 / 14.66 |
| T1-B Steppe | 1.47 s | 9.04 s | not split out | 6.15 / 7.74 |
| T1-B decode | 5.66 s | 271.38 s | 9.71 / 9.73 | 20.63 / 20.67 |
| T2-B Steppe | 1.47 s | 9.3 s | not split out | 6.15 / 7.74 |
| T2-B decode | 4.49 s | 273.25 s | 9.72 / 9.74 | 20.63 / 20.65 |
| T1-D upscale | 1.68 s | 2.44 s | 0.67 / 0.68 | 2.68 / 3.64 |
| T1-D decode | 4.24 s | 270.9 s | 9.72 / 9.74 | 20.63 / 20.65 |
| T2-D upscale | 1.37 s | 2.39 s | 0.67 / 0.68 | 2.68 / 3.64 |
| T2-D decode | 4.34 s | 270.4 s | 9.72 / 9.74 | 20.63 / 20.65 |

The whole Steppe process, start to exit, took 11.93 s on T1 and 12.23 s on T2.

Arm A's server job reports time per step but no GPU peak per step. Its peaks are the whole
card's use, sampled with `nvidia-smi` every 500 ms during the T2 job only. They include the
CUDA context and 0.62 GiB in use while the worker idles, and a spike shorter than 500 ms
could be missed. T1-A's peaks were not measured.

| arm A step | T1 time | T2 time | T2 card peak |
|---|---:|---:|---:|
| encode, with its VAE load | 38.9 s | 38.9 s | 14.95 |
| upscale, with its load | 4.2 s | 4.2 s | 3.35 |
| refine: load | 4.6 s | 4.7 s | 0.62 (weights not yet on the card) |
| refine: text encode | 13.8 s | 12.9 s | 17.46, with the denoise |
| refine: denoise, 4 tiles x 4 passes | 307.1 s | 306.5 s | 17.46, with the text encode |
| refine: its own decode | 68.1 s | 67.9 s | 17.46 |
| decode, with its VAE load | 279.5 s | 279.8 s | 21.55 |
| mux | 2.3 s | 2.6 s | 0.62 |
| **whole job** | **725.3 s** | **724.4 s** | **21.55** |

The final decode takes about 4.5 minutes in every arm and sets every arm's peak. What
differs is the step between encode and decode: about 400 s for A's upscale and refine,
9 s for Steppe, and 2.4 s for the upscale alone (B and D without model loads).

## Face drift

`templates/face-drift-check`, 31 samples per clip (every fourth frame), threshold 0.363. All
clips of a take share one reference, frame 123 of its 960x544 source
(`steppe-2266/T1-reference-f123.png`, `T2-reference-f123.png`). That frame is never one of
the samples, but it comes from the source, which favours the source's row.

| take | clip | job | faces found, of 31 | median | lowest |
|---|---|---|---:|---:|---:|
| T1 | source (baseline) | `97eafa2b2f3d` | 31 | 0.602 | 0.192 |
| T1 | A | `5e00cf132383` | 25 | 0.449 | 0.184 |
| T1 | B | `ae33c85a3ba2` | 28 | 0.500 | 0.129 |
| T1 | D | `36ccc1d46487` | 30 | 0.512 | 0.156 |
| T2 | source (baseline) | `31079894c88b` | 29 | 0.553 | 0.110 |
| T2 | A | `0cc5833eca4e` | 29 | 0.510 | 0.120 |
| T2 | B | `940496b7b54a` | 25 | 0.582 | 0.198 |
| T2 | D | `d1c1eedef9c5` | 30 | 0.488 | 0.094 |

The check raised no finding on any clip: every median is above the threshold. Samples where
no face was found are left out of the median, not counted as a match, so read it beside the
number found. The lowest score is under the threshold for the sources too, so a low minimum
here is not by itself something an arm did.

## Still-region flicker

Mean luma change between frames, 0 to 255, from `bench/temporal_flicker.py`'s measure. All
clips of a take use one mask, taken from the source scaled to 1920x1088.

| take | share of the frame in the mask | source, scaled | A | B | D |
|---|---:|---:|---:|---:|---:|
| T1 | 0.9684 | 0.978 | 0.543 | 0.591 | 0.522 |
| T2 | 0.8148 | 0.467 | 0.380 | 0.409 | 0.323 |

A lower number is a steadier picture, but a softer one also scores lower.

## Against a native take (#2298, feature #2296)

The arms above were never compared with a take rendered at 1344x768 from the start. #2298
did that on 2026-12-28 (UTC): the same two workflows with only the width and height changed,
then a plain stretch to 1920x1088 (`fit_to_model`, `mode: "stretch"`) with the take's own
sound put back. Steppe was not run again; its side is arm B's clips.

| | T1 | T2 |
|---|---:|---:|
| native 1344x768 take, whole job | 135.3 s (`43f30697bc44`) | 125.5 s (`d76467bcef17`) |
| stretch and sound, whole job | 12.0 s (`b6cac73d8072`) | 15.0 s (`479a97bffa92`) |
| **native route** | **147 s** | **141 s** |
| **Steppe route**: 960x544 take, Steppe, decode | **about 371 s** | **about 367 s** |

The Steppe route is summed from the tables above, model loads included, and was never run as
one job. It leaves out the encode, since one job could pass the take's latents straight on.

Don judged both pairs together, with no separate notes: native wins, and it is more than
twice as fast. Steppe's trust question (shipping its code, downloading its weights) and the
question of a new command lapsed unanswered. Today's upscale and refine stay as they are.

- **Clips and stills:** in `probe-2250`, runs `Native1344StretchT1`, `Native1344StretchT2`
  and `Stills2298` (job `321e2fb9a76a`: a full frame and a 100% face crop for each clip).
- **Limits:** a different canvas gives a different picture from the same seed, so the pairs
  compare detail and faces, not matching frames. Both takes show one person, so this says
  nothing about two-character shots.

## GPU time

About 49.4 min used of the 100 min cap:

| work | min |
|---|---:|
| takes, both runs of the script (arms B and D) | 23.3 |
| arm A, the seeded job that failed | 0.9 |
| arm A, T1 and T2 | 24.2 |
| stills, two jobs | 0.3 |
| face drift, eight jobs | 0.7 |

Flicker ran on the CPU.
