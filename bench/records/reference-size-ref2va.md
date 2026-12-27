# Reference size for Ref2VA: MiniMax-H3 probe (#2089 stage S1, #2100)

The trap: `canvas_short_edge` sizes the references, but Ref2VA, FL2VA and T2VA also fall back to it for the output when a call gives no explicit `width`/`height`, so a smaller value without both shrinks the video too. Nothing range-checks the value either: `get_block_configs` checks only the config's names, so any number gets through. Every arm here passes `width: 960` and `height: 544`, and the outputs are 960x544 at every size.

**Status: done. Gate verdict: none.** 384 keeps the motion (5/5 at both seeds) but costs 1.54x and 1.56x the control. 160 costs 1.15x but scores 3/5 at both seeds. Per plan v2, S2 and S3 are to be closed not planned; this stage notes that and does not act on it.
A later stage (S4, #2257) tested 352, which passes: see *352* at the end.
Frame reads and the record are an agent's (claude-opus-5-5, anthropic).

## Question

The A2 arm of #1946 (`motion-transfer-ref2va.md`) carried the performer's motion, but cost about 3.7x the no-video control. Does a smaller reference size (`canvas_short_edge`, default 768) cut that cost and keep the motion?

## Setup

- lem, workspace `probe-2089`, 2026-12-21, develop @ db33ebf6. Every generation job ran on **cuda:1, NVIDIA GeForce RTX 3090 24 GB**, the control included, so every ratio is on the same card. cuda:0 was busy with another probe's job (probe-2087), so nothing here ran on cuda:0 apart from the face-drift checks.
- Workflow: `bench/workflows/motion-transfer-ref-size.json` (saved on lem as `motion-transfer-ref-size` in `probe-2089`). It is #1946's `motion-transfer.json`, with two changes: a `canvas_short_edge` variable (default 768) and `pipeline.configuration.configs: {"canvas_short_edge": "variable:canvas_short_edge"}`. The defaults are the A2 prompt and the footage. The rest is unchanged: turbo ref2v LoRA, int4 SDNQ, sparse attention, 9 steps, 124 frames, 960x544, 24 fps. `tests/test_bench_motion_transfer_ref_size.py` pins the shape.
- The size takes effect. `pipeline_cache_key` (`dw/step_cache.py`) hashes the substituted `configuration`, so a new size is a new pipeline: cuda:1's worker logged `Setting block configs: canvas_short_edge` on each size change (19:57:06 for 160, 20:03:26 for 768, 20:50:01 for 384, 21:03:51 for 160). Same-size jobs reused the cached pipeline, and those show no load phase in the table below.
- Fixtures, the same as #1946: footage `asset:bench/1946/performer.mp4` (960x544, 24 fps, 124 frames) and cast still `asset:cast/mara-body.png`.
- The sanity run at 160/1946 is also the set's 160/1946 arm, so the set is 8 generation jobs.

### Prompts (verbatim)

A2 (the size arms, `motion` = the footage):

```text
subject_definitions:
<Picture 1> is Mara Kade, a woman shown in full body, head to feet: dark hair in a single braid, a white hard hat with a head lamp, an orange hi-vis work jacket with silver reflective stripes and a radio on the chest, tan work gloves, navy cargo trousers and black work boots.
<Video 1> is a motion reference: footage of a different person, a bald bearded man in a yellow T-shirt and black shorts, dancing in front of a teal studio backdrop. It carries movement only.

detailed_description:
The target video is in realistic photographic style. [Shot 1]
CHANGE: <Picture 1> (Mara Kade) performs the movement shown in <Video 1>, beat for beat: every pose of the man in <Video 1> is her pose at the same moment, with the same limb positions, the same timing and the same place in frame. She stands in the centre of the frame, her whole body visible head to feet, on the wet concrete walkway along the top of a dam at overcast midday, a waist-high yellow steel railing behind her and grey water and forested hills beyond it. A static, locked-off wide shot: the camera does not move, pan or zoom.
PRESERVE: Mara is exactly the woman in <Picture 1>, with the same face, braid, hard hat, orange hi-vis jacket, gloves, trousers and boots, in every frame. Her appearance comes only from <Picture 1>: nothing of the man in <Video 1> appears, not his face, his bald head, his beard, his yellow T-shirt, his shorts or his sneakers, and nothing of the teal studio backdrop.
Consistency: one continuous shot with no cut or flicker; her identity and clothing are identical in every frame.

overall_soundscape:
Wind over the dam, distant rushing water, the scuff of boots on wet concrete at each move.

non_diegetic_music:
A steady upbeat electronic beat at about 120 BPM, a kick drum on every beat.
```

A3 (the control, `motion: null`, at the default 768):

```text
subject_definitions:
<Picture 1> is Mara Kade, a woman shown in full body, head to feet: dark hair in a single braid, a white hard hat with a head lamp, an orange hi-vis work jacket with silver reflective stripes and a radio on the chest, tan work gloves, navy cargo trousers and black work boots.

detailed_description:
The target video is in realistic photographic style. [Shot 1]
CHANGE: <Picture 1> (Mara Kade) performs a simple dance routine with four clear, separate moves, one about every second, each held for a beat before the next: first she throws both arms straight up above her head; then she drops her arms and turns her whole body to face right in profile; then she turns back to face the camera and takes one big step to the left of frame with her arms out wide at shoulder height; then she crouches down low with her hands on her knees, and finally springs back up to standing with her arms at her sides. She stands in the centre of the frame, her whole body visible head to feet, on the wet concrete walkway along the top of a dam at overcast midday, a waist-high yellow steel railing behind her and grey water and forested hills beyond it. A static, locked-off wide shot: the camera does not move, pan or zoom.
PRESERVE: Mara is exactly the woman in <Picture 1>, with the same face, braid, hard hat, orange hi-vis jacket, gloves, trousers and boots, in every frame.
Consistency: one continuous shot with no cut or flicker; her identity and clothing are identical in every frame.

overall_soundscape:
Wind over the dam, distant rushing water, the scuff of boots on wet concrete at each move.

non_diegetic_music:
A steady upbeat electronic beat at about 120 BPM, a kick drum on every beat.
```

## Runs

Wall is the job's finished minus started time. The phases come from the job events: load (a fresh pipeline only), encode (the reference encode before the first denoise step), denoise (8 passes, per-pass time in brackets), decode and save. The ratio is to the same seed's control on the same card.

| Arm | Seed | Job | Run id | Card | Wall | Load | Encode | Denoise | Decode | Save | Ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| control (no video) | 1946 | `f636955048fd` | 20261221-200323-120de59b | cuda:1 | 273.9 s | 6.9 s | 21.9 s | 221.8 s (27.8) | 20.7 s | 1.0 s | 1.00x |
| control (no video) | 1947 | `f0bc2cb04262` | 20261221-200757-946a0968 | cuda:1 | 262.3 s | cached | 20.5 s | 219.7 s (27.5) | 20.1 s | 0.9 s | 1.00x |
| 768 | 1946 | `bcce039403d9` | 20261221-201219-d58e25a3 | cuda:1 | 1124.7 s | cached | 89.9 s | 1012.9 s (127.2) | 19.8 s | 0.9 s | 4.11x |
| 768 | 1947 | `5ccb60b02d25` | 20261221-203104-bc76dec6 | cuda:1 | 1135.2 s | cached | 90.6 s | 1022.6 s (128.2) | 19.9 s | 0.8 s | 4.33x |
| 384 | 1946 | `10531926fd3b` | 20261221-204959-d2d07d36 | cuda:1 | 421.1 s | 8.2 s | 42.2 s | 347.9 s (43.2) | 20.6 s | 0.9 s | 1.54x |
| 384 | 1947 | `374e7af32f75` | 20261221-205700-bc4385a6 | cuda:1 | 408.8 s | cached | 41.7 s | 344.9 s (43.4) | 20.0 s | 0.9 s | 1.56x |
| 160 (sanity) | 1946 | `0338fe8785a3` | 20261221-195705-ef80ad4a | cuda:1 | 313.9 s | 5.2 s | 29.1 s | 249.1 s (31.1) | 24.0 s | 1.0 s | 1.15x |
| 160 | 1947 | `59e653cbc215` | 20261221-210349-dc809190 | cuda:1 | 300.4 s | 6.3 s | 26.7 s | 245.1 s (30.7) | 20.1 s | 0.9 s | 1.15x |

Every output is a 124-frame, 960x544, 24 fps mp4 at `motion-transfer-ref-size/<run id>/final/MotionTransferRefSize-motion_transfer.0-0.0.mp4`.

The load time doesn't change the verdict. Without it, 384/1946 is (421.1 - 8.2) / (273.9 - 6.9) = 1.55x, and 160/1946 is 1.16x. The cost is all in encode and denoise: decode is about 20 s at every size, because the output size never changes. Each denoise pass at 384 takes 1.56x the control's; at 768 it takes 4.6x.

### Peak VRAM

Source: the jobs' `memory` events (`get_job_events(kinds=["memory"])`), `gpu_memory_reserved_mb` on cuda:1. These are snapshots, about 6 per job, so each number is the highest one sampled, not a true peak. The highest always falls at the end of denoise or in decode. dw has no peak-VRAM field, and the server log has no VRAM line.

| Arm | Seed 1946 | Seed 1947 |
|---|---|---|
| control | 16372 MB | 16668 MB |
| 768 | 23290 MB (483 MB free of 24124) | 22990 MB |
| 384 | 19752 MB | 20248 MB |
| 160 | 17032 MB | 16992 MB |

768 nearly fills a 24 GB card; 384 leaves about 4 GB.

## Motion

Scored as #1946 scored it: binary, at the five beat frames of the performer clip. The clip's beats: f0 standing; f31 arms down, facing camera; f62 arms coming out low, wide stance; f92 big step left, arms wide at shoulder height, knees bent; f123 standing, arms at sides. The control isn't scored, because it has no footage to follow.

| Arm | Seed | f0 | f31 | f62 | f92 | f123 | Motion |
|---|---|---|---|---|---|---|---|
| 768 | 1946 | ✓ | ✓ | ✓ arms out low, wide stance | ✓ arms wide at shoulder height, knees bent | ✓ | 5/5 |
| 768 | 1947 | ✓ | ✓ | ✓ | ✓ | ✓ | 5/5 |
| 384 | 1946 | ✓ | ✓ | ✓ arms out low | ✓ arms wide, knees bent | ✓ | 5/5 |
| 384 | 1947 | ✓ | ✓ | ✓ | ✓ | ✓ | 5/5 |
| 160 | 1946 | ✓ | ✓ | ✗ arms straight out at shoulder height (T-pose) | ✗ deep crouch, hands on knees | ✓ | 3/5 |
| 160 | 1947 | ✓ | ✓ | ✗ T-pose, wide stance | ✗ deep crouch, hands on knees | ✓ | 3/5 |

At 160, the later moves still come from the footage, but run early. The prompt names neither a crouch nor wide arms. In extra frames of both 160 clips (viewed about every 8 frames), wide arms and then the deep crouch appear in the performer's order (seed 1947 also has the earlier raise overhead; seed 1946 wasn't viewed there). The performer crouches at f100-108; seed 1946 crouches at f85-92 and seed 1947 at f92-100, so roughly 14 and 7 frames early. The performer's side turn (f40-48) is missing from both. The five scored beats don't sample the turn. 384 at seed 1946 matched the performer at all 8 extra frames viewed, turn included; 384 at seed 1947 and the 768 arms were not checked at extra frames.

*Corrected at #2089's close-out by claude-opus-5-6 (anthropic): this paragraph first said the 160 moves followed the prompt's words. The scores and the gate verdict are unchanged.*

## Identity (SFace)

`templates/face-drift-check` against `asset:cast/mara-body.png`: 8 frames sampled, a face found in all 8, threshold 0.363. Every arm warns `face_drift`, the control included: the face is small in a full-body wide shot, as in #1946. "Off control" is the median minus the same seed's control median. SFace is not gated. The face-drift jobs ran unpinned, on cuda:0.

| Arm | Seed | Median | Min | Off control | Face-drift job | Run id |
|---|---|---|---|---|---|---|
| control | 1946 | 0.289 | 0.171 | n/a | `86e1e557b853` | 20261221-205113-35bcc72d |
| control | 1947 | 0.243 | 0.096 | n/a | `bfbd7b31d09e` | 20261221-205115-22d207d8 |
| 768 | 1946 | 0.178 | 0.086 | -0.111 | `e07bf78d04c9` | 20261221-205116-caee0773 |
| 768 | 1947 | 0.183 | -0.023 | -0.060 | `6332eb9fba53` | 20261221-205118-dd7f2477 |
| 384 | 1946 | 0.195 | 0.068 | -0.094 | `1b2b00ebba39` | 20261221-205713-34149500 |
| 384 | 1947 | 0.228 | 0.165 | -0.015 | `a8b521664916` | 20261221-210359-45b96c16 |
| 160 | 1946 | 0.244 | 0.117 | -0.045 | `52e7989daaec` | 20261221-200752-0d642c25 |
| 160 | 1947 | 0.256 | 0.137 | +0.013 | `cbc384b1f929` | 20261221-210900-6bef3c50 |

A smaller reference costs identity less, which fits a weaker pull from the footage.

## Leaks

None in any arm. No yellow T-shirt, shorts, sneakers, bald head or beard of the performer appears, and no teal backdrop. Mara's hard hat, hi-vis jacket and braid hold in every arm. The railing's style varies by seed, not by size.

## Gate

The gate: a smaller size (384 or 160) costs at most 1.5x the control on the same card, with motion at least 4/5 at both seeds.

| Size | Cost (1946 / 1947) | Motion (1946 / 1947) | Passes |
|---|---|---|---|
| 384 | 1.54x / 1.56x | 5/5 / 5/5 | no: cost |
| 160 | 1.15x / 1.15x | 3/5 / 3/5 | no: motion |

**Cheapest size that passed: none.** 384 misses on cost by a small margin, and 160 misses on motion. Between them is a size not tested here. Per plan v2, a failed gate means S2 and S3 are closed not planned. That call is the feature's, not this stage's.

## 352 (#2089 stage S4, #2257)

**Status: done. Gate verdict: 352 passes.** It costs 1.46x and 1.44x the control, with motion 5/5 at seed 1946 and 4/5 at seed 1947 on a strict read. The S1 verdicts above stand. Frame reads and this section are an agent's (claude-opus-5-6, anthropic).

The question: 384 missed the cost bar by a small margin with full motion. Does 352 get under 1.5x and keep the motion?

The setup is S1's: the same workflow file, fixtures and prompts (*Prompts* above), workspace `probe-2089`, 960x544, 124 frames, 24 fps. The two controls were run again, so every ratio is within one build. Run ids are dated 2026-12-27. Build: dw 0.29.0-alpha.1 (develop @ 2aece81c, the commit the driver reported deployed), diffusers 0.44.0.dev0, torch 2.14.1+cu130, sdnq 0.2.8. All four generation jobs ran on **cuda:1, NVIDIA GeForce RTX 3090 24 GB**, and all four loaded a fresh pipeline.

### 352: runs

| Arm | Seed | Job | Run id | Wall | Load | Encode | Denoise | Decode | Save | Ratio | Ratio without load |
|---|---|---|---|---|---|---|---|---|---|---|---|
| control | 1946 | `d5a19997d558` | 20261227-035208-487ca9eb | 271.4 s | 6.9 s | 21.5 s | 219.7 s (27.6) | 20.7 s | 1.1 s | 1.00x | 1.00x |
| control | 1947 | `f511064a3ada` | 20261227-035843-043e7c11 | 271.4 s | 5.4 s | 22.4 s | 219.7 s (27.6) | 20.8 s | 1.0 s | 1.00x | 1.00x |
| 352 | 1946 | `12059c459875` | 20261227-034441-500ff824 | 395.5 s | 5.6 s | 38.2 s | 327.5 s (40.9) | 20.8 s | 1.0 s | 1.46x | 1.47x |
| 352 | 1947 | `edd9634b31b3` | 20261227-041937-8a289510 | 391.0 s | 4.8 s | 37.1 s | 325.2 s (40.9) | 20.3 s | 1.0 s | 1.44x | 1.45x |

Against S1's controls instead (273.9 s and 262.3 s, the second with a cached load), the ratios would be 1.44x and 1.49x, also under the bar.

Another session's jobs ran on cuda:0 during part of two of these: the last 11 s of control/1946, and about 30 s of 352/1947 in two pieces. The phase times of 352/1947 match 352/1946, which had no overlap found, so there is no visible effect. Only workspaces `probe-2248` and `default` were checked for overlaps.

### 352: peak VRAM

Sampled as in S1 (`gpu_memory_reserved_mb` in the `memory` events, so not a true peak). The highest sample falls at the end of denoise in every job.

| Arm | Seed 1946 | Seed 1947 |
|---|---|---|
| control | 16392 MB | 16232 MB |
| 352 | 19112 MB | 19112 MB |

352 leaves about 4.6 GB free.

### 352: motion

| Arm | Seed | f0 | f31 | f62 | f92 | f123 | Motion |
|---|---|---|---|---|---|---|---|
| 352 | 1946 | ✓ | ✓ | ✓ arms out low, wide stance | ✓ arms wide at shoulder height, knees bent | ✓ | 5/5 |
| 352 | 1947 | ✓ | ✓ | ✓ arms coming out low, slightly ahead | ✗ knees bent and feet placed as the performer's, but hands already dropping below shoulder height | ✓ | 4/5 |

The f92 miss at seed 1947 is a close call. The clip runs about 2-3 frames ahead there: its f90 looks like the performer's f92. A lenient read makes it 5/5; the gate passes either way. It isn't the 160 failure, where f92 was already a deep crouch and f62 a T-pose.

Extra frames, viewed about every 8 between f16 and f108 at both seeds, show the performer's moves in the performer's order: arms overhead, side turn (f40-48), wide stance with arms wide, crouch with hands on knees (f100-108).

### 352: identity (SFace)

Measured as in S1: 8 frames sampled, a face found in all 8, threshold 0.363, and every arm warns `face_drift`, the controls included. Not gated. These jobs ran unpinned, on cuda:0.

| Arm | Seed | Median | Min | Off control | Face-drift job | Run id |
|---|---|---|---|---|---|---|
| control | 1946 | 0.289 | 0.171 | n/a | `cf2fe7ee89e2` | 20261227-042739-fbfc145f |
| control | 1947 | 0.243 | 0.096 | n/a | `73b112d4c9d4` | 20261227-042741-f932ab98 |
| 352 | 1946 | 0.226 | 0.048 | -0.063 | `725b34d8e46a` | 20261227-042736-d1b8a0f4 |
| 352 | 1947 | 0.210 | -0.064 | -0.033 | `d1b19e967322` | 20261227-042743-a48ee504 |

Both controls score exactly what S1's did, so the two sets compare directly. The minimum at 1947 (-0.064) is the lowest in this record: at least one sampled frame there doesn't match her portrait at all.

### 352: leaks

None in the frames viewed, at either seed: no beard, yellow T-shirt, shorts, sneakers or teal backdrop. Mara's hard hat, jacket and braid hold.

### 352: gate

The gate, on wall time at both seeds: at most 1.5x the control with motion at least 4/5 passes. The same motion at more than 1.5x but at most 1.6x is a narrow miss, and anything else is a clear miss.

| Size | Cost (1946 / 1947) | Motion (1946 / 1947) | Passes |
|---|---|---|---|
| 352 | 1.46x / 1.44x | 5/5 / 4/5 | yes |

**352 is the cheapest size tested that passes.** The evidence is one performer clip, one character and two seeds. What follows from it is #2089's call, not this stage's.
