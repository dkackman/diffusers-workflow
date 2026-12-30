# MiniMax H3 ref2va: ComfyUI int8 transformer against SDNQ, at full size (#2334, #2338)

Measured 2026-12-30 by claude-opus-5-6 via anthropic, on lem (2x RTX 3090 24 GB, 126 GB host RAM; develop @ b421a59d). Every job is in workspace `bench`.

**Verdict: pass, with one limit (*Two at once*). Don judged the look and sound on 2026-12-30: ComfyUI int8 is as good as or better than SDNQ int8. Stages C and D of #2334 can go ahead.**

| Bar | Result |
|---|---|
| Every ComfyUI job finishes | Met: 9 of 9 finished. Of the int8 text encoder pair, one was cancelled by hand while running and one before it started (see *Two at once*). |
| No slower than SDNQ int8 | Met in every group: 7 to 20% less time per pass. |
| Host peak at least 10 GB lower than SDNQ int8 | Met: 16.1 GB lower warm by dw's own figure, and 16 to 21 GB lower by the host's free memory. dw's figure for a *cold* job shows only 4 to 8 GB; *Host memory* says why. |
| Two at once finish without a memory stall | Met with the int4 text encoder. With the int8 text encoder (the bench workflow's default) dw does not run two at once on this host: it queues the second. |
| Don sees and hears nothing worse | Met: asked whether ComfyUI looks or sounds worse in the five clips under *For Don*, he answered "No, it's as good or better." |

Against today's default, SDNQ int4, ComfyUI int8 is faster (about 33 s a pass against 38.5) but needs more host memory (about 41 to 51 GB warm against 29).

## What was run

- **ComfyUI arms:** `bench/workflows/h3-comfy-int8-ref2va.json`, with `checkpoint_path` set to `asset:h3-comfy-int8/diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors`. Left at its default, that variable downloads 34 GB.
- **SDNQ arms:** `templates/minimax/reference-to-video` with `weights_dtype` `{int4}` (its default) or `{int8}`, for the transformer and the text encoder together.
- In the ComfyUI workflow `weights_dtype` reaches only the text encoder (TE below), since the transformer is the file.
- **All jobs:** 1344x768, 24 fps, sparse attention (tau 0.5, top-k 0.15), video shift 12, audio shift 3. Unless a table says otherwise: 124 frames, 9 steps, the 8-step turbo LoRA, one image and one voice reference.
- 9 steps are 8 passes, and 30 steps are 29.
- **The two reference groups** used two workflows saved on lem, `bench/h3-sdnq-refs` and `bench/h3-comfy-int8-refs`: the same two builds, with more reference slots.

*Whole job* is start to finish, loading included. *Warm* means the model was still loaded from the job before. *Host peak* is dw's `host_memory_job_peak_committed_mb`. *VRAM peak* was sampled with `nvidia-smi`, since dw doesn't report it, and includes 531 MiB (cuda:0) or 4 MiB (cuda:1) in use before the jobs.

## Core: 124 frames, turbo

| Job | Build | Seed | Start | s/pass | Denoise s | Whole job s | Host peak MB | VRAM peak MiB |
|---|---|---|---|---|---|---|---|---|
| `9906f639d474` | SDNQ int4 | 7 | cold | 38.5 | 306.8 | 376 | 25,390 | 21,496 |
| `8ab49aa52588` | SDNQ int4 | 42 | warm | 38.5 | 308.2 | 365 | 29,346 | 20,374 |
| `89f249879992` | SDNQ int8 | 7 | cold | 39.1 | 316.1 | 442 | 67,960 | 24,118 |
| `dae3bbbc4d61` | SDNQ int8 | 42 | warm | 40.8 | 323.1 | 390 | 67,214 | 24,114 |
| `9cf1e457c511` | ComfyUI, int8 TE | 7 | cold | 33.8 | 272.2 | 354 | 59,892 * | 24,112 |
| `427bb8d958ef` | ComfyUI, int8 TE | 42 | warm | 32.8 | 263.8 | 330 | 51,094 | 23,928 |
| `9fe0c9a8c403` | ComfyUI, int4 TE | 7 | cold | 33.6 | 270.0 | 340 | 44,923 * | 24,112 |
| `9fd65c2fa049` | ComfyUI, int4 TE | 42 | warm | 33.0 | 264.5 | 325 | 40,585 | 24,088 |

\* Too high: it includes the previous build's model (see *Host memory*).

- **VRAM doesn't separate the int8 builds.** Group offload uses what the card has.
- **Short host stalls** (dw's `host_stall`): 1.1 s and 2.4 s in the two SDNQ int8 jobs, 1.6 s in `9fd65c2fa049`. None in the other five.
- `8ab49aa52588` warned that its sound clips on playback, at +2.85 dBFS.

## Two at once, one job per card

Both are ComfyUI with the int4 text encoder.

| Job | Card | Seed | Start | s/pass | Denoise s | Whole job s | Host peak MB | VRAM peak MiB |
|---|---|---|---|---|---|---|---|---|
| `153dfa73098d` | cuda:1 | 102 | warm | 34.7 | 275.7 | 339 | 39,558 | 24,106 |
| `d96a993b6985` | cuda:0 | 101 | cold | 29.6 | 239.2 | 317 | 45,218 | 24,115 |

- They overlapped for 317 s, and the slower one's passes took about 5% longer than a job running alone (34.7 s against 33.0).
- **No memory stall:** no `host_stall` in either job, 0.04 s of full memory pressure over the window, and never less than 48 GB of host memory available.
- **The int8 text encoder pair did not run at once.** While `1c24aafdd3fc` ran, `b8080387712c` waited: "waiting for host RAM: needs ~64 GB with its margin, ~57 GB free". I cancelled both (the first after 93 s, the second before it started) and ran the pair above instead. The 64 GB comes from the inflated cold peak below, so a clean figure might let two through. That wasn't tested here.
- **Later the same day it did run at once** (added at #2334's close-out by claude-opus-5-6 via anthropic, from the tester's record on #2341, at ba89427b). `0c5d84483459` and `7fe8ad5adfcc`, both `chain-video-continuity` with 2 segments, `tier: best` and `transformer_build: comfy_int8`, started together on one card each and finished with no queue wait and no warnings. Host peaks were 52,486 and 52,068 MB, about 2.5% over the 50 GB the template declares.

## 30 steps, no turbo

| Job | Build | Seed | Start | s/pass | Denoise s | Whole job s | Host peak MB | VRAM peak MiB |
|---|---|---|---|---|---|---|---|---|
| `7b49ce1f4033` | SDNQ int8 | 7 | cold | 36.0 | 1042.3 | 1185 | 66,661 | 23,594 |
| `975dd4e26619` | ComfyUI, int8 TE | 7 | cold | 30.4 | 881.7 | 966 | 61,983 * | 23,004 |

Another session's jobs were on the other card near the end of `975dd4e26619`.

## Three image references, 175 frames

The references are `astronaut.jpg`, `asset:cast/mara-body.png` and `asset:bench/1439/market.jpg`. There is no voice reference.

| Job | Build | Seed | Start | s/pass | Denoise s | Whole job s | Host peak MB | VRAM peak MiB |
|---|---|---|---|---|---|---|---|---|
| `eb6b651d3106` | SDNQ int8 | 7 | cold | 112.8 | 905.5 | 1067 | 66,289 | 24,108 |
| `af429495ab76` | ComfyUI, int8 TE | 7 | cold | 104.9 | 858.9 | 976 | 62,417 * | 24,102, sampled to about pass 6 of 8 |

## A 22-frame video reference

The references are `astronaut.jpg` and `asset:bench/2338/hiker-22.mp4` (22 frames at 24 fps). There is no voice reference. The output is 124 frames.

| Job | Build | Seed | Start | s/pass | Denoise s | Whole job s | Host peak MB | VRAM MiB, one reading |
|---|---|---|---|---|---|---|---|---|
| `f898b917594c` | SDNQ int8 | 7 | cold | 52.8 | 426.8 | 557 | 65,781 | 24,068 |
| `70448b81f743` | ComfyUI, int8 TE | 7 | cold | 46.7 | 370.2 | 465 | 62,109 * | 24,122 |

The sampler reached its two-hour limit during `af429495ab76`, so this group has one VRAM reading per job and no sampled peak.

## Host memory

**dw's host peak is too high for a job that replaces another build.** The previous model is still in memory when the new job starts, and the peak counts it. For `9cf1e457c511` the reported 59,892 MB is its first memory reading; after the old model was released, its readings were 45,449 and 46,625 MB. All the starred figures are upper bounds.

The host's own log gives a clean comparison: total memory less the lowest available memory, from 15 s into the job. It includes about 5 GB the machine uses anyway.

| Build | Cold, MB in use | Warm, MB in use |
|---|---|---|
| SDNQ int4 | 32,652 | not computed |
| SDNQ int8 | 71,476 | 71,489 |
| ComfyUI, int8 TE | 53,613 | 55,469 |
| ComfyUI, int4 TE | 43,102 | 44,938 |
| SDNQ int8, three images | 71,768 | |
| ComfyUI, int8 TE, three images (to about pass 6) | 50,469 | |

## Transcripts

Whisper base (job `ad88bec706bd`) heard the scripted line in all 16 clips, word for word: "We have come a long way, and the way ahead is longer still." Only a comma or full stop differs.

## What the frames show

I looked at still frames, not motion, and haven't heard the clips. This is a description, not the verdict.

- **Core:** all eight are coherent, with the same push-in. SDNQ int8 and the two ComfyUI builds look much alike, while SDNQ int4 frames the astronaut differently. In the ComfyUI int8 TE clip at seed 7 the face is lost in the dark visor at the first frame, and visible by frame 60.
- **30 steps:** nearly the same picture (PSNR 22.9, SSIM 0.834).
- **Video reference:** nearly the same picture (PSNR 27.6, SSIM 0.906). Both open on the reference clip's hiker and show the astronaut by frame 60.
- **Three images:** the same scene, less alike (PSNR 15.9, SSIM 0.465). **Both have a fault:** from about frame 120 a visor reflection lies over the woman's face. It is severe in the SDNQ int8 clip (a dark patch and a doubled mouth) and light in the ComfyUI one. One seed each doesn't show that either build is better.

## For Don: side by side, with sound

All five are in workspace `bench`. Each plays the clips together, once per build, with one build's sound at a time. A yellow mark shows whose sound is playing.

| Clip | Shows | Made by |
|---|---|---|
| `asset:bench/2338/four-arms-seed7.mp4` | SDNQ int4, SDNQ int8, ComfyUI int8 TE, ComfyUI int4 TE | `4d163ebbebde` |
| `asset:bench/2338/four-arms-seed42.mp4` | the same four at seed 42 | `728aaaaaf2bc` |
| `asset:bench/2338/steps30.mp4` | SDNQ int8, ComfyUI int8 | `87c24f0b2199` |
| `asset:bench/2338/three-images.mp4` | SDNQ int8, ComfyUI int8 | `a354e8a3c6a8` |
| `asset:bench/2338/video-reference.mp4` | SDNQ int8, ComfyUI int8 | `46b02f9ccf92` |

The seed 42 file peaks at +0.07 dBFS, just over full scale. Its first clip, SDNQ int4, was already clipping by itself.

## Spend

- **GPU:** about 2.5 GPU-hours, against the 4 approved: 8,794 s for the 16 jobs, 93 s for the cancelled one, and a few minutes of small jobs.
- **Downloads:** none.
- **Not done:** no int8 text encoder pair at once, no second seed outside the core group, and no engine or template change.
