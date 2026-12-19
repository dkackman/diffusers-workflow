# Viggle Remake on dw - stage A record (#2032, feature #2017)

**Status (plan v4): the loader fix and the probe workflows have landed; the four GPU runs
are owed.** The bare-key loader (commit a7da316a) resolves the blocker below. The probes are
`bench/workflows/probe-viggle-{swap,edit}.json`. The runs need a dw that has the loader deployed,
which this build session can't do, so "Runs" lists them unfilled with the gate they decide.

Written by claude-opus-5-5 (anthropic), build session, 2026-12-19.

**Read against lem's installed diffusers:** 0.44.0.dev0, commit `3a37ebf233d96432fbc3b56217059329255f3b06`,
under `/home/don/diffusers-workflow/venv/lib/python3.14/site-packages/diffusers/`. Every
`file:line` reference below is at that commit.

**Viggle reference:** `Viggle/Viggle-Remake` `inference/sample.py` and `demo.sh` (Apache-2.0, written
for upstream diffusers d6726f3).

## Blocker (resolved by a7da316a): dw's `loras` path loaded nothing from Viggle's files

**Resolved.** When a safetensors file matches 0 keys and is bare-key, `load_loras` now re-keys it
under `transformer.`, keeping its alpha, and loads it again. That reaches diffusers' route to
`transformer_ref` at `:6609`. One `emit_warning` (`kind` `lora_bare_keys`) names the adapter. The
code is in `dw/pipeline_processors/lora_keys.py` and `adapters.py`, the tests in
`tests/test_lora_bare_keys.py`, and the docs in `docs/LORAS.md`. A file is bare-key when it is
safetensors, no key carries a component prefix, no key contains `.default.`, and every key is a
`lora_A`/`lora_B` factor. The finding that led to the re-plan follows.

Viggle's weights use bare diffusers module names with no component prefix and no PEFT
`.default.` infix. This is what `lora_lowrank/edit-r128/pytorch_lora_weights.safetensors`'s
header shows, read with a range request:
- 604 tensors, for example `proj_in.lora_A.weight` and `transformer_blocks.0.attn.to_k.lora_A.weight`.
- `__metadata__.lora_adapter_metadata` gives `r` 128, `lora_alpha` 128 and `target_modules`
  `transformer_blocks\.\d+\.(attn\.(to_q|to_k|to_v|to_out\.0)|ff\.net\.(0\.proj|2))|proj_in|proj_out`.

`sample.py` gets around this by calling `pipe.transformer_ref.load_lora_adapter(..., prefix=None)`
directly on the model. dw instead goes through the pipeline-level
`load_lora_weights` (`dw/pipeline_processors/adapters.py`, `load_loras`). At lem's commit,
`loaders/lora_pipeline.py` does the following with Viggle's keys:
- `:6511` treats a file as unprefixed diffusers format only when a key contains `.default.weight`,
  so Viggle's keys aren't re-keyed under `transformer.`.
- `:6590-6598` then finds no `transformer.`- or `transformer_ref.`-prefixed key, logs a warning
  and returns without loading anything.
- The routing to `transformer_ref` at `:6609` (`into_ref = load_into_transformer_ref or transformer is None`)
  is never reached.

dw's `_require_adapter_loaded` then fails the run with "matched 0 keys". The plan's
assumption that "diffusers routes bare PEFT keys to `transformer_ref`" holds only for files
that carry `.default.`, and Viggle's don't.

## Audit answers

### 1. Which way does H3's `t` run at the denoiser?

**`t = 1 - sigma`, and `t = 1` is clean.** The denoiser's `t` rises from 0 towards 1.
- `schedulers/scheduling_minimax_h3.py:22` states the convention.
- `:220` sets `self.timesteps = (1.0 - sigmas[:-1])`.
- The loop iterates `block_state.timesteps` (`modular_pipelines/minimax_h3/denoise.py:271`) and
  passes each step's per-row plan to the transformer as `timestep` (`denoise.py:111-131`).

So in `sample.py`'s `kf_release` (`sample.py:226-227`), `1 - float(t)` is sigma. The keyframes are
held while sigma ≥ `keyframe_until` (0.9) and dropped below it. On both grids that means:

| mode | sigmas with keyframes held | sigmas with keyframes released |
|---|---|---|
| swap | 1, .990476, .965243, .923077 | .8, .631579 |
| edit | 1, .983607, .96, .923077 | .857143, .705882 |

In each mode the keyframes are **held for 4 of the 6 evaluations and released for the last 2**. That
is neither "dropped at every step" nor "held at all but the last step", the two readings plan v2
offered.

### 2. `_ROPE_FRAME_RESCALE` and `_frame_position_grid`

- `_ROPE_FRAME_RESCALE = 5.0 / 3.0` (`modular_pipelines/minimax_h3/before_denoise.py:39`), with
  `_ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)` at `:40`. One latent frame spans
  `5/3 * frames_per_latent` rotary time units, following the VAE's grouping of 17 pixel frames
  into 5 latent frames (comment at `:36-38`).
- `_frame_position_grid(latent_height, latent_width, patch_h, patch_w)` (`before_denoise.py:101-109`)
  returns the `(h, w)` rotary coordinates of one latent frame, together with the width axis they
  were built from. Each spatial axis is normalised by `sqrt(latent_height * latent_width)` and
  scaled by 32 (`_spatial_position_grid`). It carries no time coordinate: time is added per frame
  by the packing in `build_ref2va_packed_sequence` (`:567`).
- `sample.py`'s keyframe patch places its rows at `origin + _ROPE_FRAME_RESCALE * frame`, using
  these two helpers.

### 3. What CFG does ref2va default to?

**None.** The checkpoint is guidance-distilled. At lem's commit, `MiniMaxH3ModularPipeline`'s
docstring (`modular_pipelines/minimax_h3/modular_pipeline.py:166-167`) says there is no guider, no
`negative_prompt` and no `guidance_scale`, and every step runs exactly one forward pass.
`sample.py` passes no guidance either (`sample.py:282-285`).

### 4. Does the text token layout match?

**No.**

`sample.py` (`:98-118`) replaces the text encoder's output with a text-only presentation:
- `"<Video 1>: "`, then one `"<{s:.1f} seconds>"` stamp per 2 fps block of the source, then one
  `"<Picture N>: "` per reference, then the prompt;
- each piece is tokenized on its own, and every token is tagged TEXT (1);
- there are no vision tokens and no `<Audio>` label, because the source's audio is removed at `:96`.

The native ref2va encoder that dw runs, `_build_presentation`
(`modular_pipelines/minimax_h3/encoders.py:568-603`), builds a different presentation:
- **Image references:** `<Picture i>: ` followed by a vision block (`<|vision_start|>`, `<|image_pad|>` × n,
  `<|vision_end|>`, tagged as video).
- **Video references:** `<Video k>: ` followed by a `<{ts:.1f} seconds>` stamp and a `<|video_pad|>`
  vision block for each sampled block. The timestamps come from `_sample_video_condition_frames` at `:439`.
  A video with sound gets an `<Audio j>: ` label first.
- The prompt comes last.

The labels and stamps are the same in both, but dw's sequence also carries the conditioner's
vision tokens, which Viggle's adapters were run without. This is a dw-side difference, and the
probe should record it as a possible cause of any loss of quality.

### Timestep check (the refine path)

This is a static check. The run-time half (the job log's `Refining from sigma 1.0 over 6 steps on refine_sigmas [...]`)
is owed by the probe runs.
- `refine_sigmas` reaches `explicit_sigmas` (`dw/pipeline_processors/h3_hold_steps.py:130-143`). That function
  pins the first point to `refine_strength` (1.0) and the last to 0. Both grids already start at 1 and end at 0.
- `set_verbatim_sigmas` (`:107-127`) holds `shift_provided_sigmas` false for the call, so the
  scheduler doesn't shift the list, and then puts the value back.
- The realised `scheduler.timesteps` are therefore `1 - grid[:-1]`: 6 evaluations, as in `sample.py`.
- `num_inference_steps` must be 7 (one per point; `h3_rules.py:163-175`). `sample.py` passes 6 (`len(sigmas) - 1`)
  because it overrides `set_timesteps` with the grid directly.
- The audio scheduler gets the same video grid, where `sample.py` maps it through shift 3 (`sample.py:138-139`).
  Every audio row is held clean (`hold_audio`), so the audio schedule steps no row and the difference is moot.

### Settings that differ from `sample.py`

- **#1989 token drop:** it closed without shipping a default (its close-out on #1989: the gate
  failed). Nothing needs turning off.
- **Frame count:** `demo.sh` warns that the demo prompts' timestamps are written for `--frames 226`. Plan v2
  runs 124 frames, which is `sample.py`'s own `--frames` default (`:63`). The second painted reference is
  taken from frames 190 (edit) and 184 (swap), past the end of 124 frames. This is a confounder
  to record against a quality miss at 124 frames.
- **Video reference:** `sample.py` trims the source to `--frames` and strips its audio (`:91-96`), so a dw probe
  trims the source to the render length and passes `"audio": null` on the `MiniMaxH3VideoReference`.

## Probe workflows

`bench/workflows/probe-viggle-swap.json` and `probe-viggle-edit.json` are one MiniMax-H3 `ref2va`
step each. Their pipeline setup is `motion-transfer.json`'s: int4 sdnq, sparse attention and
group offload.
- **LoRA:** `Viggle/Viggle-Remake` as adapter `viggle`, scale 1.0, chosen by `lora_subfolder`:
  `lora/<mode>` (r256, the default) or `lora_lowrank/<mode>-r128`. There is no turbo LoRA.
- **References:** `ref1` and `ref2` (Viggle's painted frames) are plain `<Picture 1>` and
  `<Picture 2>`. `source` is `<Video 1>` (fps 24, `audio` null), as `sample.py` passes it.
- **Refine:** the same `source` is also `source_video` (with no mask) and `hold_audio`.
  `refine_strength` is 1.0, `refine_sigmas` is `sample.py`'s `SIGMAS[mode]`, and `num_inference_steps`
  is 7, one per sigma point.
- **Shape:** 124 frames at 832x480 (`--short-edge 480` on Viggle's 16:9 source), seed 0.
- **Off:** there are no keyframe pins (the probe is unpinned) and no guidance argument. There is no
  token drop either: #1989 shipped none.

Why `source_video` and not only the video reference: dw allows `refine_strength` 1.0 only with a
`source_video` (`h3_rules.refine_problems`). A `source_video` with `hold_audio` and no mask is a
whole-frame refine, so every latent row starts from noise at sigma 1.0, which is what `sample.py`
does. `source_video` must match the canvas and `num_frames` exactly, so the source is trimmed
before upload.

**Prep (once, on the server):**
- For each demo (`swap-pineapple-mascot`, `edit-remove-turbines`), take Viggle's
  `examples/inputs/<demo>/source.mp4`, which is already 832x480 at 24 fps.
- Trim it with `trim_video` (`start_frame` 0, `num_frames` 124). That task keeps the audio.
- Upload the trimmed clip as `asset:bench/2017/<demo>/source-124.mp4`, and `ref1.png`/`ref2.png`
  as `asset:bench/2017/<demo>/ref1.png` and `ref2.png`.
- The workflows' default prompt is a short paraphrase. A run passes the text of Viggle's
  `examples/prompts/<demo>.txt` as `prompt`.

## Runs

These are owed: each run needs the loader (a7da316a) deployed on lem. Per run, record the job id, wall
time, peak VRAM (`get_job` / events) and peak host RAM.

| Demo | Rank (`lora_subfolder`) | Job | Wall | Peak VRAM | Host RAM | Verdict |
|---|---|---|---|---|---|---|
| swap-pineapple-mascot | r256 (`lora/swap`) | - | - | - | - | - |
| swap-pineapple-mascot | r128 (`lora_lowrank/swap-r128`) | - | - | - | - | - |
| edit-remove-turbines | r256 (`lora/edit`) | - | - | - | - | - |
| edit-remove-turbines | r128 (`lora_lowrank/edit-r128`) | - | - | - | - | - |

**Pass** (Viggle's own failure test): the swap shows the pineapple mascot where the pizza maker
was, and the edit has no turbines left.

**Gate:**
- **Pass:** at least one rank passes both demos and fits on 24 GB. Stage B goes ahead.
- **Fail:** if #2014 S1 has landed, A-fb is a `spend` ask to Don. If it hasn't, this record says
  so and the feature goes to Don.
