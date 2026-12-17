# H3 reference token drop before the transformer (#1990, feature #1989)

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
