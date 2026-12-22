# ReFrame H3 LoRA load check (#2087, stage S2 #2096)

Measured 2026-12-21 by claude-opus-5-5 via anthropic. The jobs ran on lem: cuda:0 RTX 3090 24 GB, develop @ 207c660f, workspace `probe-2087`. The bench workflow is `bench/workflows/reframe-2087-load.json`.

**Verdict: the LoRA loads, both arms succeed, and S3 runs turbo-stacked.**
- The key-diff matched 600 / 600 keys. No key was dropped or left unmatched.
- Both jobs loaded the ReFrame LoRA and produced a real 124-frame video. Their only warning was the expected `adapter_unrecognized`.
- The record picks turbo-stacked, so Don's condition (a new S3 GPU estimate for any other configuration) does not apply. S3 stays inside its approved 1.5 h.

## LoRA

- Hub repo: `VoidEclipseAI/MiniMax-H3-ReFrame-VideoInpainting-LoRA`.
- File: `ReFrameVideo-H3-LoRA-v1.safetensors`. Don's ruling on #2087 covered the download. It went into the HF cache on the first job's load. The revision was not pinned in the workflow.
- Key format: kohya/musubi `lora_unet_blocks_N_{attn_qkv_proj,attn_out_proj,mlp_fc1,mlp_fc2}`, blocks 0-49. The header has no ai-toolkit metadata.

## Key-diff

Command:

    venv/bin/python -I scripts/probes/aitoolkit_lora/keydiff.py check h3 "VoidEclipseAI/MiniMax-H3-ReFrame-VideoInpainting-LoRA::ReFrameVideo-H3-LoRA-v1.safetensors"

It ran against `MiniMaxAI/MiniMax-H3/transformer/config.json`.

| input | converted | matched | unmatched | diff | alpha | other | unchecked | not loaded | raised |
|---|---|---|---|---|---|---|---|---|---|
| 600 | 600 | **600** | 0 | 0 | 0 | 0 | 0 | none | none |

**Key match: complete, 600 / 600.**

## Jobs

Both arms used the same settings:
- H3 `ref2va` (`transformer_ref`), int4 (sdnq), sparse attention, block-level group offload;
- seed 2087, shift 12 (video) and 3 (audio);
- 544x960, 124 frames, black letterbox fill, `refine_strength` 1.0, `hold_audio` on the source;
- source `asset:qa-cast/ep3-shot1-incident.mp4`.

| | Job 1: alone / plain | Job 2: turbo-stacked |
|---|---|---|
| job | `490dd0d9c034` | `c07b1862bb11` |
| run | `20261221-195147-4b7bf503` | `20261221-200327-dbdfa5d0` |
| loras | `reframe` (turbo entry skipped, `turbo_model_name` null) | `turbo` (`lightx2v/Minimax-h3-Turbo` :: `minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors`) + `reframe` |
| steps | 30 (29 passes) | 9 (8 passes) |
| status | succeeded | succeeded |
| warnings | `adapter_unrecognized` only | `adapter_unrecognized` only |
| wall time | **648.6 s (10.8 min)** | **263.5 s (4.4 min)** |
| edit: load | 0.0 s (cached from `a1f55512a12f`) | 7.4 s (turbo adapter added, not cached) |
| edit: encode | 62.9 s | 63.4 s |
| edit: denoise | 558.8 s (first pass 21.2 s, then 19.2 s per pass) | 165.7 s (first pass 20.8 s, then 20.7 s per pass) |
| edit: decode | 19.9 s | 20.1 s |
| peak GPU reserved (memory events) | 16610 MB (~16.2 GiB) at 625.5 s | 17864 MB (~17.4 GiB) at 240.1 s |
| host peak committed | 27084 MB | 25835 MB |
| final output | `Reframe2087Load/20261221-195147-4b7bf503/final/Reframe2087Load-paste.3-0.0.mp4` | `Reframe2087Load/20261221-200327-dbdfa5d0/final/Reframe2087Load-paste.3-0.0.mp4` |

Each job's note names its arm.

Notes on the measurements:
- The peak VRAM is the largest `gpu_memory_reserved_mb` in the job's memory events. The events report no max-allocated figure. The card has 24124 MB.
- Both runs reused the `fit` step from `20261221-194727-ab9f5f08`. Job 2 also reused `window` from job 1.
- Both final videos were checked as 4-frame contact sheets: 124 frames at 24 fps, a real picture, and the bars above and below are filled with scene. Looking at the frames only rules out noise. It is not a quality verdict, which belongs to S3.

Warning text (both jobs, `steps[2].pipeline.loras[1].weight_name`): "'ReFrameVideo-H3-LoRA-v1.safetensors' names neither 'ref2v' nor 'fl2v', so it cannot be checked against this step's 'ref2va' workflow…". This is expected: the file name names no partition. Both jobs loaded and applied the adapter.

## Failed attempts (same workspace)

1. **`761c4f35d46e`** failed after 16 s with "mask_video is not a video … got Image". `fit_to_model`'s `.mask` is one PNG, so the edit takes `mask_image`. This was a workflow error, not a LoRA load failure.
2. **`a1f55512a12f`** (run `20261221-194817-e645c52a`, ~116 s) ran out of CUDA memory: "Tried to allocate 6.71 GiB … this process has 17.91 GiB memory in use".
   - It failed during denoise, inside peft's LoRA forward (`lora_B(lora_A(x))`) on the ff projection. So the LoRA had loaded and was being applied.
   - The cause was using the whole 124-frame plate as the `<Video 1>` reference, which doubles the token sequence.
   - Fixed with a 22-frame window as the reference, as `plugins/dw/skills/minimax-h3/references/cuts.md` advises.

`validate_workflow` caught neither problem.

## S3 configuration

**turbo-stacked.** S3 runs:
- `turbo_model_name: lightx2v/Minimax-h3-Turbo`, `num_inference_steps: 9`, shift 12/3, int4, `refine_strength` 1.0;
- `mask_image` from `fit.mask`;
- a 22-frame `trim_video` window of the fitted plate as `<Video 1>` (`audio: null`), never the whole plate.

Timing for S3:
- One 124-frame 544x960 arm takes ~4.4 min of wall time with the pipeline warm. A cold load adds the first job's pipeline load.
- That fits S3's approved 1.5 h.
- The plain 30-step arm takes ~10.8 min warm, about 2.5x as long. It is not chosen, so no new estimate is owed.

## Stop rules

- Key match complete: yes (600 / 600).
- Both jobs loaded the LoRA: yes.
- Configuration other than turbo-stacked: no.

**No stop is triggered. The feature continues to S3.**

## Deviations from plan v2

1. **`mask_image` in place of `mask_video`.** `fit.mask` is a single PNG, not a video.
2. **The `<Video 1>` reference is a 22-frame window** (`window_start` 51, `window_frames` 22, a `trim_video` step) **instead of the whole plate.** The whole plate ran out of memory on 24 GB (`a1f55512a12f`).
3. **Black fill.** S2 checks loading only and does not depend on S1's grey fill.
4. **int4 on both arms.**
5. **The original LoRA load time is unmeasured.** Job 1 ran with the pipeline and LoRA cached from `a1f55512a12f`, which loaded them inside its ~116 s.

# S3: arms A, B and C (#2097)

Measured 2026-12-21 by claude-opus-5-6 via anthropic. The H3 jobs ran on lem's cuda:0 (RTX 3090 24 GB) and the Klein outpaints on cuda:1, in workspace `probe-2087`, under request `reframe-2087-s3`. The workflows are `bench/workflows/reframe-2087-{a,b,c}.json` and the scorer is `bench/reframe_score.py`.

**Verdict (Don, 2026-12-21): gate not passed.** Every arm shows visible seams at the joins. The whole-plate load check at 384 (`0b201fa37ef1`) was the best of the set, but it has seams too. What follows from it is under "Ruling" at the end.

**Agent's reading, before the verdict: neither B nor C clears the gate cleanly on both clips at both seeds.**
- A (no ReFrame LoRA) fails on all four: a hard cut at every box edge.
- B and C both remove the inset. The bars become the same scene, with no bars left, no added people and no fill flicker.
- What is left is at the seams. In portrait, B and C both break the shoulder line and step the desk edge at both seeds. In wide, the telephone that crosses the left seam is stretched in B 2088 and C 2088, and torn in C 2087. B wide 2087 is the cleanest of the 12.
- C is no better than B on this clip and costs 1.7-2.4x its wall time.

## Load check: the whole plate at 384

Don's ruling of 2026-12-21 on #2097 asked for one turbo-stacked run with the whole 124-frame plate as `<Video 1>` at `configs.canvas_short_edge` 384, compared with S2's window run. Both are 544x960, seed 2087, black fill.

| | S2 window run `c07b1862bb11` | whole plate at 384 `0b201fa37ef1` |
|---|---|---|
| run | `20261221-200327-dbdfa5d0` | `20261221-214438-27b42f60` |
| wall time | 263.5 s | 297.2 s (load 5.2, encode 66.7, denoise 195.0, decode 20.0) |
| peak GPU reserved | 17864 MB | 19412 MB of 24124 |
| host peak committed | 25835 MB | 25469 MB |
| drift, mean / worst frame | 5.66 / 6.30 | **4.96 / 5.20** |
| seam (scorer: worst of frames 0, 62, 123) | **1.483** | 1.598 |
| flicker ratio | 0.784 | 0.511 |

It fits in memory and its drift is lower, but its seam is higher. The ruling needs the drift **and** the seam to be no worse, so its condition 4 applies: **B and C use the 22-frame window as S2 set it.** No other size was tried.

**The seam result is close, and other readings favour 384.** They were taken after the scorer's number was known, so they did not decide anything:
- Seam over all 124 frames: mean 1.378 (window) against 1.459 (384), worst frame 1.907 against 1.598.
- By edge, mean seam: top 1.364 against 0.804, bottom 0.993 against 1.459.
- Raw edit against the plate at the seam lines: 28.4 top / 17.9 bottom (window), 19.7 / 10.4 (384).
- By eye, the window run has a broken shoulder line, a smear and a displaced desk corner. The 384 run's lines carry through, with a small soft step at the desk's right edge.

The window run's defects are the ones B and C show in portrait below. So this set cannot say whether those come from the LoRA or from the window.

## Prompts

The portrait prompts are the workflows' defaults. The 1344x544 runs used these:

- **A:** The same shot in a wide frame: the brick wall carries on to the left and right of the man; the desk runs on past the telephone on the left, and the floor and wall fill the right.
- **B:** Extend <Video 1> into a wide frame. The picture of <Video 1> stays exactly as it is in the middle of the frame; the grey bars to the left and right of it are replaced by the continuation of the same scene: on the left, more of the brick wall and the rest of the desk; on the right, more of the brick wall and the room's floor under the same light, in the same style, colour and lighting, with the same camera motion. No grey bars, borders or frames remain.
- **C:** B's prompt, then: <Picture 1> is the first frame of the finished shot: the picture that replaces the bars is the one it shows, and it holds through the whole shot.

C's `first_frame` was `asset:uploads/probe-2087/portrait-first.png` or `asset:uploads/probe-2087/wide-first.png`.

## Klein outpaints for C

`bench/workflows/outpaint-klein-verbatim.json` (#2012) on frame 0 of the plate, with the canvas and mask from `bench/reframe_canvas.py`. Six runs, not the planned two:

| canvas | seed | job | instruction | result |
|---|---|---|---|---|
| wide | 2012 | `d87204014c47` | default | good, used |
| portrait | 2012 | `11a24e5123a9` | default | blur left in the bars |
| portrait | 2013 | `734a3cb71cbc` | default | blur left in the bars |
| portrait | 2014 | `157a8f46f20f` | default | blur left in the bars |
| portrait | 2015 | `2a8e6c80dee0` | default | bars turned black |
| portrait | 2012 | `f58150f844b9` | extended | good, used; Klein gave the man a dark cap |

The extended instruction names what the bars hold: "Seamlessly outpaint the blurred edges into a continuation of the scene; no border, frame, margin or split screen. Replace the blurred area above with the man's head and face and the brick wall behind him, and the blurred area below with the front of the desk and a wooden floor. The middle of the picture stays as it is."

The source clip cuts the man off at the chin, so a portrait fill has to invent his head. That is not counted as an invented person.

## Measurements

All 12 succeeded. Drift and flicker are mean absolute differences on a 0-255 scale, measured on the raw edit before the paste. A flicker ratio above 1 means the fill changes more between frames than the kept picture does. A seam near 1 is no seam.

| arm | clip | seed | job | drift / worst | flicker ratio | grey left (worst frame) | seam |
|---|---|---|---|---|---|---|---|
| A | portrait | 2087 | `a804499e7b88` | 4.04 / 4.45 | 1.82 | 0.0055 (0.0070) | 8.55 |
| A | portrait | 2088 | `87322504c909` | 4.13 / 4.46 | 0.75 | 0.0002 (0.0003) | 7.36 |
| A | wide | 2087 | `7aa4a9296af1` | 2.73 / 3.04 | 2.80 | 0.0000 (0.0001) | 6.09 |
| A | wide | 2088 | `ce7512f47fc7` | 2.72 / 3.05 | 4.42 | 0.0004 (0.0013) | 5.96 |
| B | portrait | 2087 | `b50eabd98a3c` | 5.33 / 6.03 | 0.94 | 0.0000 (0.0001) | 1.49 |
| B | portrait | 2088 | `0a58d24fd351` | 5.89 / 6.46 | 0.96 | 0.0001 (0.0002) | 1.56 |
| B | wide | 2087 | `4d7293dbe9cd` | 2.89 / 3.29 | 0.29 | 0.0000 | 1.22 |
| B | wide | 2088 | `480e73c07311` | 2.92 / 3.47 | 0.58 | 0.0000 | 1.65 |
| C | portrait | 2087 | `09a8dc8df9ff` | 5.50 / 6.15 | 0.62 | 0.0001 (0.0001) | 1.21 |
| C | portrait | 2088 | `2699cb13fbf3` | 5.79 / 6.13 | 0.60 | 0.0000 (0.0001) | 1.31 |
| C | wide | 2087 | `e5fe7431f035` | 3.24 / 3.79 | 0.67 | 0.0000 | **3.87** |
| C | wide | 2088 | `118f1ae0a0f7` | 3.20 / 3.57 | 0.22 | 0.0000 | 1.93 |

A's bars are black, so its grey share only shows how much of its fill happens to be mid-grey.

**What the numbers miss.** The seam number reads gradient energy, so it can miss a tone step; Don saw such a band on #2012's preferred arm. The flicker number does not catch a fill that slides slowly, which is C wide 2087's fault. `assess_output` returned no findings on any of the 12 finals, but its rules cover levels, sync and held frames, not what is in the picture. The pass/fail below therefore comes from looking at frames 0, 62 and 123 of every final, plus seam crops for some.

## Gate, by the agent's look

1: the fill continues the scene, no inset or frame. 2: no invented people. 3: small kept-region drift. 4: no fill flicker.

| arm | clip | seed | 1 | 2 | 3 | 4 | what is wrong |
|---|---|---|---|---|---|---|---|
| A | portrait | 2087 | **fail** | pass | pass | **fail** | bright orange brick against the dark brick, dark line at the top seam, a second desk under the desk, the fill moves |
| A | portrait | 2088 | **fail** | pass | pass | pass | the same hard cut and second desk |
| A | wide | 2087 | **fail** | pass | pass | **fail** | yellow brick turns into blue-green block wall |
| A | wide | 2088 | **fail** | pass | pass | **fail** | brick pillars turn into a corridor with a door |
| B | portrait | 2087 | defects | pass | pass | pass | broken shoulder line at the top seam, ragged desk edge at the bottom right |
| B | portrait | 2088 | defects | pass | pass | pass | the same two |
| B | wide | 2087 | pass | pass | pass | pass | minor: the phone widens slightly, an extra pair of cords appears |
| B | wide | 2088 | **fail** | pass | pass | pass | the telephone stretches during the shot and gains a third cradle prong |
| C | portrait | 2087 | defects | pass | pass | pass | both shoulders broken, chin and collar smeared, a brightness step in the brick, a blurred step at the desk's right end |
| C | portrait | 2088 | defects | pass | pass | pass | the same |
| C | wide | 2087 | **fail** | pass | pass | pass | the left fill slides; by the last frame the phone is torn and doubled at the seam |
| C | wide | 2088 | defects | pass | pass | pass | the phone is stretched with three prongs from frame 0, small steps at both seams |

"Defects" means the bars do continue the scene, but the join shows. Don ruled that it does not pass. Point 3 had no number set: the worst frame of B or C is 6.5 of 255, and the pasted final carries the source's own pixels there.

## Side-by-sides

Source, A, B and C, 124 frames, with the source's audio, in workspace `probe-2087`:
- `asset:uploads/uploads/probe-2087/sbs-portrait-2087.mp4`
- `asset:uploads/uploads/probe-2087/sbs-portrait-2088.mp4`
- `asset:uploads/uploads/probe-2087/sbs-wide-2087.mp4`
- `asset:uploads/uploads/probe-2087/sbs-wide-2088.mp4`

## Cost

| arm | clip | wall s (2087 / 2088) | denoise s | peak GPU reserved MB | host peak committed MB |
|---|---|---|---|---|---|
| A | portrait | 127.7 / 117.6 | 39.9 / 38.9 | 10318 / 10634 | 24820 / 25288 |
| A | wide | 152.8 / 148.4 | 56.7 / 54.4 | 14738 / 14820 | 26270 / 26648 |
| B | portrait | 276.2 / 259.2 | 165.4 / 165.2 | 18544 / 18410 | 26137 / 26919 |
| B | wide | 334.0 / 325.3 | 215.8 / 213.6 | 20742 / 21074 | 28176 / 28438 |
| C | portrait | 475.8 / 469.2 | 368.1 / 362.8 | 22358 / 22580 | 27559 / 28249 |
| C | wide | 807.1 / 683.2 | 677.1 / 552.7 | 23012 / 22976 | 27798 / 29282 |

- **C ran well over its estimate.** Validation quoted 4.1 min portrait and 5.7 min wide, the same as for B. It took 7.8-7.9 and 11.4-13.5 min, with as little as 496 MB of the card free. The extra `<Picture 1>` is the only configured difference; the cause was not isolated.
- **Total: about 76 min of the approved 90**: load check 5.0, Klein 1.4, A 9.1, B 19.9, C 40.6.

## Deviations from plan v2

1. **The edit takes `mask_image`, not `mask_video`,** as in S2.
2. **`<Video 1>` is the 22-frame window,** for the reason under "Load check".
3. **Six Klein runs instead of two,** and an extended instruction for the portrait one.

## Ruling (Don, 2026-12-21, on #2087)

**Gate not passed**, for the visible seams at the joins in every arm.

- No reframe template, LoRA catalog entry or skill text. The rest of the approved GPU time is not spent.
- `fit_to_model`'s `fill: grey`, the bench workflows, the scorer and this record stay.
- Video object removal is not filed, since the plan tied it to a pass.
- **Revisit on new information**, such as a newer ReFrame LoRA or a better way to blend the join. Start from the whole plate at `canvas_short_edge` 384, not the 22-frame window, and leave out arm C.
