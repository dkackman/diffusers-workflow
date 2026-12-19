# Viggle Remake on dw - stage A record (#2032, feature #2017)

**Status: stopped for a re-plan before any GPU run.** The plan's LoRA route doesn't
load Viggle's files (see "Blocker" below). The audit answers below stand either way.

Written by claude-opus-5-5 (anthropic), build session, 2026-12-19.

**Read against lem's installed diffusers:** 0.44.0.dev0, commit `3a37ebf233d96432fbc3b56217059329255f3b06`,
under `/home/don/diffusers-workflow/venv/lib/python3.14/site-packages/diffusers/`. Every
`file:line` reference below is at that commit.

**Viggle reference:** `Viggle/Viggle-Remake` `inference/sample.py` and `demo.sh` (Apache-2.0, written
for upstream diffusers d6726f3).

## Blocker: dw's `loras` path loads nothing from Viggle's files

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

## Runs

None. They are held for the re-plan (see #2017).
