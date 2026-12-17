# H3 reference token drop before the transformer (#1990, feature #1989)

Written 2026-12-16 by `claude-opus-5-5` via `anthropic` in a build session. This is
measurement only. No engine, schema, trust, download, MCP or REST code changed.

**How it ran:** pending run. Expected: lem `cuda:1` (`CUDA_VISIBLE_DEVICES=1`), from a dw
checkout at `develop`, with output in `~/probe-1989/out`.

**Result:** pending run. See *Gate*.

## Configuration

- **Script:** `bench/h3_reference_token_drop_probe.py`, run with the checkout's venv:
  `CUDA_VISIBLE_DEVICES=1 DW_API_TOKEN=... venv/bin/python bench/h3_reference_token_drop_probe.py --out ~/probe-1989/out`.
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
  failure stops the script (exit 3) with no video. It records:
  - the layout found: `<Video 1>` rows, latent frames, grid, and image rows;
  - the sequence and `<Video 1>` row counts before and after each drop share;
  - that the kept positions, tags and hidden rows equal the originals;
  - that latent frame 0 is fully kept;
  - that a 0 % drop leaves every tensor byte-identical;
  - whether sparse attention tiles the full and the shortened layouts. If sparse refuses a
    shortened layout, every clip runs dense, never a mix.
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
  LTX Priya shot from `face-encode-floor.md`, at 0/50 %, seed 1946. It is skipped, and this
  record says so, if the asset doesn't resolve on the server. It is never generated.
  - **Deviation:** the plan names no B prompt. The script's `B_PROMPT` is a talking
    close-up with Mara as `<Picture 1>`, written for this probe.

## Pre-flight

Pending run.

## Clips

Pending run. Columns: arm, drop, seed, job/run id, denoise s, wall s, first forward s,
peak reserved GiB, attention mode, clip, contact sheet.

| Arm | Drop | Seed | Run | Denoise s | Wall s | Peak GiB | Attention |
|---|---|---|---|---|---|---|---|
| A | 0 % | 1946 | pending | | | | |
| A | 0 % | 1947 | pending | | | | |
| A | 50 % | 1946 | pending | | | | |
| A | 50 % | 1947 | pending | | | | |
| A | 70 % | 1946 | pending | | | | |
| A | 70 % | 1947 | pending | | | | |
| A | 0 % (rerun) | 1946 | pending | | | | |
| B | 0 % | 1946 | pending | | | | |
| B | 50 % | 1946 | pending | | | | |

## Arm A: beats and face

Beats are read as #1947 read them, against the performer. At f62 the arms are out low. At
f92 she steps left, with arms wide at shoulder height and knees bent. SFace is the median
against `asset:cast/mara-body.png`, with #1947's A2 values (1946 0.157, 1947 0.206) as context.

| Drop | Seed | f62 | f92 | SFace median | Δ vs 0 % | Leak |
|---|---|---|---|---|---|---|
| 0 % | 1946 | pending | | | | |
| 0 % | 1947 | pending | | | | |
| 50 % | 1946 | pending | | | | |
| 50 % | 1947 | pending | | | | |
| 70 % | 1946 | pending | | | | |
| 70 % | 1947 | pending | | | | |

## Arm B: mouth timing

Pending run. Mouth timing at 50 % against 0 % is read by eye, and so are any reference leaks.

## Gate

The gate: at 50 % drop, arm A saves at least 20 % wall time, with beat landing equal to
the 0 % arm at both seeds and SFace within 0.05 of the same seed's 0 % arm. If it fails,
#1989 closes as measured.

Verdict: pending run.
