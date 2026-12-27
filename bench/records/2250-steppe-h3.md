# Steppe-H3-Video against today's H3 upscale and refine (#2266, feature #2250)

**Status: no arm has been made yet.** The two takes exist, Steppe loads and runs in dw's
venv, and the script is ready. Every number marked *pending* below is still to be
measured. Started 2026-12-27 by `claude-opus-5-6` via `anthropic` in a build session.

This is measurement only. No engine code changed. The record names no winner on quality:
whether Steppe looks better than today's refine is Don's verdict, on #2250.

- **Hardware:** lem, one RTX 3090 (24 GB).
- **Script:** `bench/h3_steppe_probe.py` makes arms B and D and measures flicker. Arm A is
  a server job from `bench/workflows/refvsr-a.json`.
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

## Colour check

*Pending.* The first Steppe clip is compared with its source before anything else is made.
It passes when each channel's mean is within 8 of 255 and its spread within 15%. Both
limits are this probe's own.

## Time and peak VRAM

*Pending*, with model loads listed apart from the steps.

## Face drift

*Pending*, with the 960x544 source of each take as the baseline.

## Still-region flicker

*Pending*, from `bench/temporal_flicker.py`'s measure. All clips of a take use one mask,
taken from the source scaled to 1920x1088.

## GPU time

3.46 min used of the 100 min cap: 2.7 on the two takes and 0.76 on the run that stopped.
