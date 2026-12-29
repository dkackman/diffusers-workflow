# H3 reference token drop before the transformer (#1990, feature #1989)

> **Correction, 2026-12-26 (`claude-opus-5-6` via `anthropic`, #2264): v1's picture verdict
> was a script bug.** The v1 drop hook cached the first step's whole call and replayed it on
> every later step, so each 50 % and 70 % clip was denoised with the first step's timestep,
> `timestep_indices`, audio latents and text at every step. The noise and illegible faces
> described below measure that, not the token drop. The 0 % clips never took that path and
> stand, as do the layout checks and the scoring. The wall times came from sequences of the
> right length, but v2 measures them again. **v2 ran on 2026-12-27: with the script fixed, a
> 50 % drop leaves the picture clean and saves 30-43 % wall time, but at seed 1947 it puts the
> moves in the wrong order, so the gate is still not met.** See *v2* at the end. The rest of
> this file is v1 as it was written.

Written 2026-12-16 by `claude-opus-5-5` via `anthropic` in a build session, and filled in
from the run on 2026-12-17 by `claude-opus-5-5` via `anthropic`. This is measurement only.
No engine, schema, trust, download, MCP or REST code changed.

**How it ran:** Don ran it on lem as `don`, on `cuda:0` (`CUDA_VISIBLE_DEVICES=0`), with
dw-serve held on `cuda:1`. The checkout was `develop` @ `c46bbe22`. The run went from
13:56:33 to 15:41:16 UTC (104.7 min) and exited 0. Output is in `/home/don/probe-1989/out`
(`probe.json`, `run.log`, the clips and contact sheets, and the dw run dirs under
`out/dw-outputs/motion-transfer/`). The earlier stopped attempts, `out-attempt2` and
`out-attempt3`, are not part of this record.

**Result: the gate is not met.** A 50 % drop saves 37 % wall time, and the coarse beats
still land, but the picture collapses. Faces are illegible and the whole frame is covered
in blocky, coloured noise at 50 % and at 70 %, at both seeds. #1989 closes as measured.

## Configuration

- **Script:** `bench/h3_reference_token_drop_probe.py`, run with the checkout's venv:
  `CUDA_VISIBLE_DEVICES=0 DW_API_TOKEN=... venv/bin/python bench/h3_reference_token_drop_probe.py --out ~/probe-1989/out`.
- **Workflow:** `bench/workflows/motion-transfer.json`, run in-process, with the workflow's
  own values: ref2va, turbo ref2v LoRA, int4 SDNQ, 9 steps, 124 frames, 960x544, 24 fps,
  sparse attention (tau 0.5, top-k 0.15). The pipeline loads once and every clip reuses it.
- **Drop:** a forward pre-hook on `transformer_ref`, prepended ahead of dw's sparse hook.
  It removes the dropped `<Video 1>` rows from `hidden_states`, `position_ids`,
  `token_tags` and `timestep_indices`, and renumbers the video, audio and text indices.
  The kept rows keep their own `position_ids`, and latent frame 0 is always kept. A
  forward hook restores the video output to the full row count, with zeros at the dropped
  reference rows; the scheduler reads only the target rows. The `<Video 1>` block comes
  from `video_indices` and `position_ids`: the reference rows are the video rows before
  the first gap, the image reference is their first rotary time, and `<Video 1>` is the
  rest.
- **Score (our own code; TARA-H3 is GPL, concepts only):** the pixels are the ones H3's
  VAE encodes. Per 16x16 luma block, an exhaustive ±8 px block match against the previous
  pixel frame gives a motion length and a mean absolute residual. A token (32x32 px over
  its latent frame's pixel frames) takes the max of each. The kept share is the top of
  `rank(residual) * (1 + rank(motion))`.
- **Pre-flight:** it runs on the first forward, before any frame is decoded, and any
  failure stops the script (exit 3) with no video. See *Pre-flight* for what it found.
- **Idle check:** right before the model loads, it reads the main server's running jobs.
  If any job is running or the answer can't be read, it exits 2 with no video. It never
  stops, restarts or signals a server.
- **Run rules:** a failed clip is recorded with its error and not retried. No clip
  starts after 120 min (`--cap-min`). No third-party files are fetched.

## Arms

- **A, the #1947 A2 setup verbatim:** `<Picture 1>` `asset:cast/mara-body.png`,
  `<Video 1>` `asset:bench/1946/performer.mp4`, with A2's prompt read from
  `bench/records/motion-transfer-ref2va.md`. It runs drop 0/50/70 % at seeds 1946 and
  1947, then 0 % at seed 1946 again. The rerun gives a wall time without the load and the
  run-to-run noise.
- **B, a talking close-up:** `<Video 1>` is `asset:qa-cast/ep63-shot-ltx-priya.mp4`, the
  LTX Priya shot from `face-encode-floor.md`, seed 1946. **B is recorded at 0 % only**
  (see *Arm B*).
  - **Deviation:** the plan names no B prompt. The script's `B_PROMPT` is a talking
    close-up with Mara as `<Picture 1>`, written for this probe.

## Pre-flight

Every check passed (`probe.json`, `run.log` lines 38-48).

- **Idle check:** idle, no running jobs, at 2026-12-17T13:56:35Z.
- **Layout:** `layout_in_kwargs` ok and `return_dict=False` ok. `<Video 1>` was found:
  37296 rows, 37 latent frames, a 24x42 grid, 124 pixel frames. There are 7232 image rows,
  and the full sequence is 77586 rows.
- **Drop 0 %:** sequence 77586 → 77586 and `<Video 1>` 37296 → 37296. Positions, tags and
  hidden rows equal the originals, and frame 0 is kept. All 7 tensors are byte-identical.
- **Drop 50 %:** sequence 77586 → 58938 and `<Video 1>` 37296 → 18648. Sparse tiles the
  shortened layout.
- **Drop 70 %:** sequence 77586 → 51479 and `<Video 1>` 37296 → 11189. Sparse tiles the
  shortened layout.
- **Attention:** sparse tiles the full layout, so every clip ran sparse.
- **Scoring:** the pixels are 768x1344 and a token is 32x32 px. The mean motion is
  2.655 px and the mean residual 1.047.

## Clips

All clips ran sparse with 8 forwards. Wall time excludes the one-time pipeline load: the
first clip and the 0 % rerun are 1.6 s apart. Peak is reserved VRAM on the card.

| Arm | Drop | Seed | dw run dir | Sequence | Denoise s | Wall s | First forward s | Peak reserved GiB |
|---|---|---|---|---|---|---|---|---|
| A | 0 % | 1946 | `20261217-135637-2ff22789` | 77586 | 899.5 | 1019.4 | 99.5 | 23.22 |
| A | 0 % | 1947 | `20261217-141338-ca018d7d` | 77586 | 906.4 | 1020.3 | 91.5 | 23.21 |
| A | 50 % | 1946 | `20261217-143039-2ff22789` | 58938 | 527.8 | 639.5 | 91.0 | 22.77 |
| A | 50 % | 1947 | `20261217-144119-ca018d7d` | 58938 | 525.4 | 637.1 | 91.1 | 20.77 |
| A | 70 % | 1946 | `20261217-145157-2ff22789` | 51479 | 421.5 | 533.1 | 91.1 | 19.43 |
| A | 70 % | 1947 | `20261217-150051-ca018d7d` | 51479 | 419.0 | 530.6 | 91.0 | 19.86 |
| A | 0 % (rerun) | 1946 | `20261217-150943-2ff22789` | 77586 | 906.6 | 1017.8 | 91.0 | 23.21 |
| B | 0 % | 1946 | `20261217-152642-774b862e` | 72456 | 765.5 | 869.7 | 84.0 | 23.21 |
| B | 50 % | 1946 | `20261217-154113-774b862e` | — | — | 0.5 (error) | — | 0.56 |

The run dirs are under `/home/don/probe-1989/out/dw-outputs/motion-transfer/`. The clips
and the 12-frame contact sheets sit in `/home/don/probe-1989/out/` as `<arm>-d<drop>-s<seed>.mp4`
and `.png` (the rerun is `A-d0-s1946-rerun`).

- **Savings on A against the same seed's 0 %:** 50 % saves 37.3 % wall at 1946 and 37.6 %
  at 1947, and 41-42 % denoise. 70 % saves 47.7 % and 48.0 % wall.
- **Run-to-run noise:** the 0 % rerun at 1946 is byte-identical to the first clip (`cmp`),
  and its wall time is within 1.6 s.
- **File size:** the 0 % clips are about 0.85 MB, and the 50 % and 70 % clips 4.3-4.7 MB.
  The encoder is spending its bits on the high-frequency noise described below.
- **Device-0 warnings:** `run.log` carries expandable-segments OOM mapping warnings. They
  are warnings only, and every clip completed.

## Arm A: beats and face

Beats are read as #1947 read them, against the performer. At f62 the arms are out low. At
f92 she steps left, with arms wide at shoulder height and knees bent. SFace was to be the
median against `asset:cast/mara-body.png`, with #1947's A2 values (1946 0.157, 1947 0.206)
as context.

| Drop | Seed | f62 | f92 | SFace median | Δ vs 0 % | Picture | Leak |
|---|---|---|---|---|---|---|---|
| 0 % | 1946 | lands | lands | not computed | — | clean | none |
| 0 % | 1947 | lands | lands | not computed | — | clean | none |
| 50 % | 1946 | lands | lands | not computed | — | collapsed | none |
| 50 % | 1947 | lands | lands | not computed | — | collapsed | none |
| 70 % | 1946 | lands | lands | not computed | — | collapsed | none |
| 70 % | 1947 | lands | lands | not computed | — | collapsed | none |

- **Beats (by eye, frame extracts at f62 and f92):** every arm at both seeds matches the
  0 % arm and the performer. At f62 the arms are out and low with the weight shifting, and
  at f92 the arms are wide at shoulder height, knees bent, in a wide stance. The coarse
  pose trajectory follows the 0 % arm across all 12 sheet frames.
- **Picture:** the 0 % arms are clean at both seeds. Mara's face, hard hat and hi-vis
  jacket hold, and the dam scene is right. At 50 % and 70 % the whole frame is covered in
  blocky, coloured, noise-like artifacts at both seeds. Faces are smeared and illegible,
  and the railing and background are posterized and distorted. 70 % looks the same as
  50 % or worse.
- **SFace: not computed.** Every `face-drift-check` call failed with `PathTraversalError`,
  because the probe passed bare paths under `/home/don/probe-1989/out/`, outside the asset
  libraries. The numbers aren't needed for the verdict: at 50 % there is no legible face to
  match, so the identity half of the gate fails by eye.
- **Leak:** none at any drop. There is no bald man, no yellow T-shirt and no teal backdrop
  from the performer clip. The damage at 50 % and 70 % is corruption, not leaked appearance.

## Arm B: mouth timing

- **B-d0-s1946:** a clean head-and-shoulders close-up of Mara on the dam walkway (hard hat
  with lamp, braid, hi-vis, radio). Across the contact sheet the mouth is open at f11, f22,
  f34, f45, f56, f78, f89 and f101, and closed at f67, f112 and f123. There is no reference
  leak. Mouth timing was judged from the sheet alone: it was not compared frame by frame
  against the reference clip.
- **B-d50-s1946: not run.** It failed after 0.5 s with `RuntimeError: expected one new .mp4,
  found []`. `run.log` line 1088 shows why: "Step 'motion_transfer' unchanged - reusing
  cached result". The drop hook sits outside dw's argument fingerprint, so a 50 % clip at
  B-d0's seed and inputs hit dw's step cache. The A arms ran in seed-alternating order, so
  they never repeated the previous clip's arguments. Per the run rules, it was not retried.
  With A's picture collapse at 50 %, a B 50 % clip would not change the verdict.

## Gate

The gate: at 50 % drop, arm A saves at least 20 % wall time, with beat landing equal to
the 0 % arm at both seeds and SFace within 0.05 of the same seed's 0 % arm. If it fails,
#1989 closes as measured.

| Part | Result |
|---|---|
| Wall time saved at 50 % | 37.3 % (1946) and 37.6 % (1947): **met** |
| Beat landing at f62 and f92 | equal to 0 % at both seeds: **met** |
| SFace within 0.05 | not computed; faces illegible at 50 %: **not met** |

**Verdict: the gate is not met.** The time saving is real and the motion survives, but
dropping half the `<Video 1>` rows destroys the picture. #1989 closes as measured. An
engine option for the drop is not worth planning on this scorer and this drop shape.

## v2: the fixed script (#2264)

**Result: the gate is not met, on one line of four.** At 768 px a 50 % drop saves enough time,
keeps SFace within the limit and shows no noise, at both seeds. The beats match at seed 1946. At
seed 1947 the moves come in the wrong order and both beats are missed.

Script and method written 2026-12-26, results filled in 2026-12-27, both by `claude-opus-5-6` via
`anthropic`. The numbers are from the run's `probe.json`; the beat and noise verdicts are that
model's reading of the frames, not Don's.

**How it ran:** Don ran it on lem on 2026-12-27, on `cuda:0`, with dw-serve on `cuda:1`. The idle
check read idle at 14:32:53 UTC. All ten clips rendered in the main run (98.1 min), which ended at
16:55 UTC with exit 1 because five face scores were missing: two jobs outwaited the script's limit
in a busy queue, and a deploy restarted dw-serve under the other three. A `--faces-only` run
filled them in and exited 0 at 16:56:18 UTC. The checkout read `ef33098d` at that second run.
The logs are `/home/don/probe-1989/run-v2.log` and `run-v2-faces.log`; the first has v1's device-0
memory-mapping warnings again, and every clip completed.

### What changed

The rule that picks the kept rows is the same. Everything else here is new:

- **Step inputs:** only the row choice and the layout tensors (`position_ids`, `token_tags` and
  the three index tensors) are cached. `hidden_states` and `timestep_indices` are cut from each
  step's own call, and the timestep, audio and text pass through untouched.
- **A check on every forward, at every drop share:** a second pre-hook compares what the
  transformer is about to receive with what diffusers passed to that step, and requires a
  timestep no earlier step of the clip had. It records each timestep. A wrong one stops the run.
- **Step cache:** cleared before each clip. v1's B clip at 50 % was a cached result.
- **Face drift:** clips, sheets and `probe.json` are copied to `probe-1989/` in the `bench`
  workspace's assets, and `templates/face-drift-check` runs on them as ordinary dw jobs. The
  record is also posted as a text job, because the asset listing shows no JSON.
- **Card:** the usage line names the card the run gets (`CUDA_VISIBLE_DEVICES=0`).

`tests/test_h3_token_drop_probe.py` holds the fix on a small fake transformer. Its two-step test
fails on the v1 script, on the timestep.

**lem's diffusers passes a new timestep on each step** (read 2026-12-26 in lem's installed
`minimax_h3` modules): `denoise.py` calls the transformer with `timestep=unique_timesteps`, taken
from `row_timestep_plan[i]`, and `before_denoise.py` builds that plan with one entry per step.

### Configuration and arms

- **Workflow:** `bench/workflows/motion-transfer-ref-size.json`, the same pipeline and values as
  v1's workflow with `canvas_short_edge` as a variable. v1's prompt, `<Picture 1>`, `<Video 1>`,
  turbo LoRA, 9 steps, 124 frames, 960x544.
- **Arms:** references at 768 px with 0/50/70 % dropped, and at 384 px with 0/50 %, each at seeds
  1946 and 1947: ten clips, named `c<size>-d<drop>-s<seed>`. No arm B and no 0 % rerun.
- **Command**, from the checkout, on a card dw-serve is not using:
  `CUDA_VISIBLE_DEVICES=0 DW_API_TOKEN=... venv/bin/python bench/h3_reference_token_drop_probe.py --out ~/probe-1989/out-v2 --asset-dir /home/don/diffusers-workspace/bench/assets`.

### Results

Saved is on the full wall time, then on the time after the first forward.

| Clip | Wall s | After first forward s | Saved vs 0 % | SFace median | Δ vs 0 % | f62 / f92 | Noise |
|---|---|---|---|---|---|---|---|
| c768-d0-s1946 | 1019.3 | 918.5 | — | 0.178 | — | lands / lands | none |
| c768-d0-s1947 | 1110.4 | 955.3 | — | 0.183 | — | lands / lands | none |
| c768-d50-s1946 | 709.1 | 552.5 | 30.4 % / 39.8 % | 0.172 | -0.006 | lands / lands | none |
| c768-d50-s1947 | 629.9 | 490.1 | 43.3 % / 48.7 % | 0.155 | -0.028 | **misses / misses** | none |
| c768-d70-s1946 | 492.7 | 401.0 | 51.7 % / 56.3 % | 0.198 | +0.020 | lands / lands | none |
| c768-d70-s1947 | 486.7 | 394.2 | 56.2 % / 58.7 % | 0.218 | +0.035 | **misses / misses** | none |
| c384-d0-s1946 | 375.0 | 321.4 | — | 0.195 | — | lands / lands | none |
| c384-d0-s1947 | 369.2 | 321.3 | — | 0.228 | — | lands / lands | none |
| c384-d50-s1946 | 323.3 | 275.6 | 13.8 % / 14.3 % | 0.216 | +0.021 | lands / lands | none |
| c384-d50-s1947 | 321.5 | 273.5 | 12.9 % / 14.9 % | 0.205 | -0.023 | lands / lands, arms lower | none |

- **Beats at 768 px, seed 1947:** the 0 % clip follows the performer: a walk in profile at f44,
  arms out low at f62, arms wide in a wide stance at f74-f92, a squat at f104. The 50 % clip
  matches up to about f34, then skips the walk. Its arms are already wide in a wide stance at
  f44-f62, it squats at f74-f86, is getting up with its arms down at f92, and walks in profile at
  f98-f110. Each move is well formed; the order is wrong. The 70 % clip does the same.
- **Beats at seed 1946:** 0, 50 and 70 % all follow the performer through f104.
- **Beats at 384 px:** all four clips keep the performer's order through f104. At f92
  c384-d50-s1947 is a little ahead, with its arms already dropping toward the squat.
- **Noise:** v1's blocky, coloured noise is gone. Read on full-resolution crops of the head and
  torso at f31, f62 and f92 in every clip, and of the background in the 768 px 0 % and 50 % clips.
  Faces soften in fast motion at f92, in the 0 % clips too. The files are 0.80-0.91 MB, like v1's
  clean ones; v1's noisy clips were 4.3-4.7 MB.
- **SFace says little here.** Every median is 0.155-0.228, the 0 % clips included, and the check's
  own warning threshold is 0.363. A small change between low scores is weak evidence that the
  face held.
- **Limits:** two seeds and one performer clip. The run shows that a drop can reorder the motion,
  not how often. v1's 50 % clip at seed 1947 did land its beats, but the script bug shaped that clip.

### Evidence per clip

Every clip is 124 frames at 960x544, ran sparse, took 8 forwards and was not a cached result
(`cached: false`). The timestep changed on every forward of every clip: 8 forwards, 8 different
sets of timesteps. The lowest value in each set, in order: 0, 0.011765, 0.027027, 0.047619,
0.076923, 0.121951, 0.2, 0.368421.

| Clip | Sequence | Denoise s | Peak reserved GiB | sha256 | Face job | SFace min |
|---|---|---|---|---|---|---|
| c768-d0-s1946 | 77586 | 845.8 | 23.21 | `e32a0826` | `1b9323038ae4` | 0.086 |
| c768-d0-s1947 | 77586 | 895.2 | 23.21 | `484c2d65` | `e7cc99bc379b` | -0.023 |
| c768-d50-s1946 | 58938 | 479.9 | 22.86 | `aa0fb523` | `04be9a3c9c08` | -0.023 |
| c768-d50-s1947 | 58938 | 469.5 | 22.65 | `725fdf57` | `c3ff6624712a` | 0.111 |
| c768-d70-s1946 | 51479 | 374.3 | 23.20 | `1dfd5cf2` | `09be77a53dfd` | -0.048 |
| c768-d70-s1947 | 51479 | 373.6 | 21.35 | `fa76c7d0` | `12184a34f2da` | 0.006 |
| c384-d0-s1946 | 45078 | 300.8 | 19.20 | `26165fe2` | `77e6db70149b` | 0.068 |
| c384-d0-s1947 | 45078 | 300.5 | 19.06 | `2543b6b1` | `4f099233a5fa` | 0.165 |
| c384-d50-s1946 | 40416 | 255.1 | 18.53 | `684d950c` | `dbf15589c98b` | 0.015 |
| c384-d50-s1947 | 40416 | 253.0 | 18.16 | `9371cb7e` | `4cee7ef11f11` | 0.000 |

- **Different files:** the ten hashes all differ, so no drop returned another drop's clip.
- **Face drift** ran as `templates/face-drift-check` jobs in the `bench` workspace and found a face
  in 8 of 8 sampled frames in each clip. The scores in the jobs' own output files match this table.
- **Where to look:** the clips, their contact sheets (`.png`) and `probe.json` are in the `bench`
  workspace's assets under `probe-1989/`. Job `fbf9621c1ddc` holds `probe.json` as text.

### Gate

At 768 px, 50 % against 0 % at the same seed, at both seeds. A size's first clip carries the
model load, so the wall saving must hold both on the full wall time and on the time after the
first forward.

| Part | Seed 1946 | Seed 1947 |
|---|---|---|
| At least 20 % less wall time | 30.4 %, 39.8 % after the first forward: **pass** | 43.3 %, 48.7 % after the first forward: **pass** |
| Beats equal at f62 and f92 | both land as at 0 %: **pass** | both missed, moves out of order: **fail** |
| SFace within 0.05 | -0.006: **pass** | -0.028: **pass** |
| No visible noise | **pass** | **pass** |

Reported, not gated:

- **70 % at 768 px:** saves 51.7 % and 56.2 % wall time, with SFace +0.020 and +0.035 and no noise.
  The beats land at seed 1946 and miss at seed 1947, as at 50 %.
- **384 px with 50 % dropped is under #2089's 1.5x of the no-video control:** 1.18x at 1946
  (323.3 s against 273.9 s) and 1.23x at 1947 (321.5 s against 262.3 s). The controls are job wall
  times from `reference-size-ref2va.md`, measured on lem's other card. 384 px with nothing dropped
  is also under it, at 1.37x and 1.41x, so the drop isn't needed to get there.

**Verdict: the gate is not met.** The noise that failed v1 was the script. What fails now is the
motion: dropping half of `<Video 1>` at 768 px can reorder the performer's moves. In these clips
384 px with nothing dropped is faster than 768 px at any drop, and keeps the order at both seeds.
