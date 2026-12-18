# H3 effect embeddings spliced into the text encoder (#1987, feature #1983)

Written 2026-12-15 by `claude-opus-5-5` via `anthropic` in a build session. Results and
verdicts filled in 2026-12-16, in a later build session by the same model and provider.
This is measurement only. No engine, schema, trust, download, MCP or REST code changed.

**How it ran:** the plan's Q3 ruling named `harnest-agent`, but that account couldn't reach
lem. Don ran the probe himself on lem as `don`, from `/home/don/diffusers-workflow` at
`develop` `c6a5de72`, on `cuda:1`, with output in `/home/don/probe-1983/out`. The run took
2026-12-16 03:24-03:42 UTC and exited 0.

**Result: the gate fails, 0 of 3.** See *Gate*.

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

All checks passed (`ok: true`). These are the `RECORD {"stage": "preflight", …}` lines from
`run.log`, shortened: the `ids`/`expected` lists of `placeholder_tokenizes` were equal, and
are given here as ranges.

- `embedding_file`: `bullet_time` `[94, 5120]`, `spiral_ascent` `[131, 5120]`,
  `four_seasons` `[142, 5120]`, all bf16. Each file holds one tensor, `qwen3vl_32b`. So N
  is 94, 131 and 142.
- `embed_tokens_unquantized`: `torch.nn.modules.sparse.Embedding`, `torch.bfloat16`,
  shape `[151936, 5120]`, no quant attributes. **The table is unquantized.**
- `embedding_width`: 5120 for all three, and the encoder's hidden size is 5120.
- `spare_rows`: 151936 table rows against a tokenizer length of 151676, so 260 spare rows
  against the 367 needed. `resized`: the table now has 152043 rows.
- `placeholder_tokenizes`: **each placeholder string tokenizes to exactly its N ids**:
  `bullet_time` 151676-151769 (94), `spiral_ascent` 151770-151900 (131), `four_seasons`
  151901-152042 (142).
- `span_in_prompt`: in each embed prompt, the span starts at token 19, right after the base
  prompt (113, 150 and 161 prompt tokens).
- `encoder_reads_file_rows`: max abs delta 0.0 for all three.
- `hidden_states_50_span_differs`: relative delta over the span against the same prompt
  with the span filled with the pad id is 13.59 (`bullet_time`), 9.58 (`spiral_ascent`) and
  10.72 (`four_seasons`). Prefix max abs delta: 0.0.

## Idle check at launch

`RECORD {"stage": "idle_check", "idle": true, "running": [], "total": 0, "at": "2026-12-16T03:24:24+0000"}`

The main server had no running job at launch. Nothing was stopped, restarted or
signalled.

## Clips

Run 2026-12-16, 03:24-03:42 UTC, exit 0. All 14 clips were made and none failed. Each clip
is in workspace `probe-1983` as `asset:uploads/<clip>`. Every clip is 124 frames at 24 fps.
The 12-frame contact sheets stay with the run's output on lem
(`/home/don/probe-1983/out/<clip>.png`) and weren't uploaded: `get_output_frames` reads an
uploaded asset's frames directly (checked on `asset:uploads/bullet_time-embed-s1001.mp4`).
The first clip's time includes warm-up.

| arm | effect | seed | clip | wall s |
|---|---|---|---|---|
| plain | - | 1001 | `plain-plain-s1001.mp4` | 124.6 |
| plain | - | 2002 | `plain-plain-s2002.mp4` | 72.9 |
| embed | bullet_time | 1001 | `bullet_time-embed-s1001.mp4` | 75.5 |
| embed | bullet_time | 2002 | `bullet_time-embed-s2002.mp4` | 71.8 |
| words | bullet_time | 1001 | `bullet_time-words-s1001.mp4` | 74.5 |
| words | bullet_time | 2002 | `bullet_time-words-s2002.mp4` | 71.9 |
| embed | spiral_ascent | 1001 | `spiral_ascent-embed-s1001.mp4` | 74.7 |
| embed | spiral_ascent | 2002 | `spiral_ascent-embed-s2002.mp4` | 73.8 |
| words | spiral_ascent | 1001 | `spiral_ascent-words-s1001.mp4` | 72.3 |
| words | spiral_ascent | 2002 | `spiral_ascent-words-s2002.mp4` | 71.2 |
| embed | four_seasons | 1001 | `four_seasons-embed-s1001.mp4` | 76.0 |
| embed | four_seasons | 2002 | `four_seasons-embed-s2002.mp4` | 72.7 |
| words | four_seasons | 1001 | `four_seasons-words-s1001.mp4` | 73.5 |
| words | four_seasons | 2002 | `four_seasons-words-s2002.mp4` | 71.4 |

The 14 clips took about 18 minutes, against the plan's estimate of ~60.

## Verdict per effect

An effect **earns** a place if it shows with the embedding on both seeds and the words arm
doesn't show it on both.

These verdicts are the lead's own frame read: 8-frame contact sheets of every clip, read
over MCP. The tester's read decides whether each effect is settled, and Don's `taste`
read overrides both.

For reference, the plain arm (`plain-plain-s1001`, `-s2002`) is a near-static wide shot on
both seeds: the woman stands at the trunk, in green late-afternoon light.

| effect | embed shows (1001 / 2002) | words shows (1001 / 2002) | earns |
|---|---|---|---|
| bullet_time | yes / yes, as an orbit; no frozen action | yes / yes, as an orbit; no frozen action | **no** |
| spiral_ascent | no / no, as a camera spiral; the woman levitates instead | yes / yes, as a rise; no visible spiral | **no** |
| four_seasons | no / no | yes / yes | **no** |

- **bullet_time:**
  - **Embed, both seeds:** the camera orbits the tree at a constant wide distance while the
    woman stands still. The background and the sun's position sweep round. Nothing is in
    motion to freeze, so the "time freezes" half doesn't show; only the orbit does.
  - **Words, both seeds:** an orbit too. It is an arc combined with a push-in to a medium
    shot, and the woman moves: she walks on s1001 and lifts her arms on s2002.
  - **Verdict:** the orbit shows in both arms on both seeds, and neither arm shows frozen
    action. **Doesn't earn.**
- **spiral_ascent:**
  - **Embed, both seeds:** the embedding does something distinctive that words didn't. The
    woman lifts off with her arms spread and rises past the canopy into open sky, and the
    camera tilts up after her. She stays square to the camera throughout, so no spiral or
    rotation is visible in the sampled frames. Neither seed shows the camera spiralling
    upward around her.
  - **Words, both seeds:** the camera rises from the woman into the canopy (s1001), and up
    and over the treetops into the sunset sky (s2002). That is a crane-up past the canopy,
    with no clear spiral either.
  - **Verdict:** the plan treats `spiral_ascent` as a camera move (orbit + crane-up), and on
    that reading the words arm gets the ascent on both seeds and the embedding doesn't. So
    it **doesn't earn**.
  - **Note:** "the subject levitates" is a separate effect that words weren't asked for. It
    could be a reopen trigger if anyone wants that effect.
- **four_seasons:**
  - **Embed, both seeds:** the scene starts in snowy winter, with bare branches and snow on
    the ground, and stays winter for all 124 frames. There is no cycle.
  - **Words, both seeds:** a clear cycle. s1001 runs early spring → summer leaf → autumn
    orange → snow, and s2002 runs bare → green → autumn red → snow.
  - **Verdict:** words do better than the embedding on both seeds. **Doesn't earn.**

## Gate

**The gate fails: 0 of 3 effects earn, and at least 2 were needed.**

The outcome holds even if spiral_ascent is read as earning (the levitation), because that
makes 1 of 3. Under the plan this gate failure points to `wontfix`, closed `not planned`,
with this record cited. The splice itself is sound (pre-flight above), so a failure here is
about what the embeddings produce on H3 T2VA at 544p turbo, not a wiring fault.
