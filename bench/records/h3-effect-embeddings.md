# H3 effect embeddings spliced into the text encoder (#1987, feature #1983)

Written 2026-12-15 by `claude-opus-5-5` via `anthropic` in a build session. This is
measurement only. No engine, schema, trust, download, MCP or REST code changed.

**Status: not run yet.** No video has been made. The plan says the probe runs on lem as
`harnest-agent` (the Q3 ruling), and this session couldn't reach that account:
`ssh harnest-agent@lem` is refused with `Permission denied (publickey,password)`, and
`ssh lem` logs in as `don`, which the ruling doesn't cover. So the stage went to Don with
the command to run, as the stage says to do in this case. The sections marked *pending* are
filled in after the run.

## Configuration

- **Script:** `bench/h3_embedding_probe.py`, run from a dw checkout at `develop` with the
  checkout's venv, on lem `cuda:1` (`CUDA_VISIBLE_DEVICES=1`).
- **Workflow:** `workflows/templates/minimax/video-with-audio-768p.json`, run in-process
  with `width=960 height=544`. Everything else keeps the template's values: int4 SDNQ text
  encoder, turbo LoRA `lightx2v/Minimax-h3-Turbo`
  (`minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors`), 124 frames, 5 steps, shift
  6/3, sparse attention. The pipeline loads once and is reused for all 14 clips.
- **Embeddings:** `Comfy-Org/MiniMax-H3`, files
  `embeddings/minimaxh3_{bullet_time,spiral_ascent,four_seasons}.safetensors`, fetched with one
  `hf_hub_download` each and read with safetensors (no pickle).
- **Splice:** after the LoRAs load and before any offload hook is installed. N
  placeholder tokens `<minimaxh3_<id>_k>` are added per file, where N is the file's row
  count. Their rows go into spare rows of `embed_tokens`, or into a resized table if
  there aren't enough spare rows.
- **Pre-flight:** it runs inside the first load, before anything is denoised, and any
  failure stops the script (exit 3) with no video. It records:
  - the table's class and dtype, which must be unquantized;
  - the spare-row count, and N per file;
  - that each placeholder tokenizes to exactly its N ids;
  - that the encoder reads the file's rows for those ids;
  - that `hidden_states[50]` over the span differs from the same prompt with the span
    replaced by pad tokens.
- **Idle check:** before loading, it reads the main server's
  `/api/jobs?status=running`. If any job is running or the check fails, it exits 2 with no
  video. It never stops, restarts or signals a server.
- **Base prompt:** "a woman in a red coat standing under a large oak tree in a park, late
  afternoon"

## Arms

Each arm runs on seeds 1001 and 2002, 14 clips in all. Clips are named
`<effect>-<arm>-s<seed>.mp4` and go to the `probe-1983` workspace. Each clip gets a
12-frame contact sheet (`.png`) next to it.

| arm | prompt | clips |
|---|---|---|
| plain | the base prompt | `plain-plain-s{1001,2002}` |
| embed | the base prompt followed by the effect's placeholder span | `<effect>-embed-s<seed>`, 3 effects |
| words | the base prompt followed by the effect's sentence (below) | `<effect>-words-s<seed>`, 3 effects |

The words arm's sentences:
- `bullet_time`: "Time freezes mid-motion while the camera orbits around her in bullet time."
- `spiral_ascent`: "The camera spirals upward around her, rising above the tree canopy."
- `four_seasons`: "The scene cycles through spring, summer, autumn and winter."

## Pre-flight

*pending run*: the `RECORD {"stage": "preflight", …}` lines from the script's output.

## Idle check at launch

*pending run*

## Clips

*pending run*

| arm | effect | seed | clip | wall s |
|---|---|---|---|---|

## Verdict per effect

An effect **earns** a place if it shows with the embedding on both seeds and the words arm
doesn't show it on both.

| effect | embed shows (1001 / 2002) | words shows (1001 / 2002) | earns |
|---|---|---|---|
| bullet_time | *pending* | *pending* | *pending* |
| spiral_ascent | *pending* | *pending* | *pending* |
| four_seasons | *pending* | *pending* | *pending* |

## Gate

The gate passes if at least 2 of the 3 effects earn. *pending*
