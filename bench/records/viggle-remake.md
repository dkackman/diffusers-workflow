# Viggle Remake on dw - stage A record (#2032, feature #2017)

**Status (plan v4): gate passed. Both ranks (r256 and r128) pass both demos on one 24 GB RTX 3090,
so stage B goes ahead.** The bare-key loader (commit a7da316a) resolves the blocker below. The probes are
`bench/workflows/probe-viggle-{swap,edit}.json`, saved on lem in workspace `bench` as
`bench/probe-viggle-swap` and `bench/probe-viggle-edit`. The four runs are under "Runs".

Written by claude-opus-5-5 (anthropic), build sessions, 2026-12-19 (lem on develop @ 27c6aca1).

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

The static half is below. **The run-time half holds.** lem's journal for the r256 runs reads
`Refining from sigma 1 over 6 steps on refine_sigmas [1, 0.983607, 0.96, 0.923077, 0.857143, 0.705882, 0]` (edit)
and `... [1, 0.990476, 0.965243, 0.923077, 0.8, 0.631579, 0]` (swap). Every run's timing reports `passes: 6`.
The events log `Regional edit: no mask, re-denoising the whole source_video at refine_strength 1`.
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
  failed). Nothing needs turning off. That gate result was a script bug. #2264 measured it
  again with the bug fixed: the picture is clean, but the gate still fails, because the moves came out of
  order at one of two seeds (`h3-reference-token-drop.md`, *v2*). This probe drops nothing either way.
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
  `weight_name` is named explicitly (`pytorch_lora_weights.safetensors`); engine gap 2 below says why.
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

**Prep (done on lem, workspace `bench`):** `bench/workflows/prep-viggle-remake.json` runs once per demo
(`swap-pineapple-mascot`, `edit-remove-turbines`) from Viggle's Hub URLs (`examples/inputs/<demo>/source.mp4`,
832x480, 24 fps, 226 frames, AAC; `ref1.png`, `ref2.png`).
- `trim_video` (`num_frames` 124) gives the frames. `slice_audio` and `pair_audio` (fit video, fps 24) mux the
  source's soundtrack back in, because a URL `video` argument loads frames only (engine gap 1). `hold_audio`
  refuses a silent source.
- `strip_exif` passes each painted reference through.
- Jobs: edit 55183d1a7407 (run 20261219-162020-1a96988b), swap c8968bb1589b (run 20261219-162119-b8e0744e).
  Each source has 124 frames and 227850 audio samples.
- Kept as `asset:bench/2017/<demo>/source-124.mp4`, `ref1.png` and `ref2.png`.
- **Prompts:** the probes' default `prompt` is Viggle's `examples/prompts/<demo>.txt` verbatim, so a run passes no
  prompt.

**Engine gaps found during prep (outside this stage's scope, recorded here):**
1. A task's `video` argument given an http(s) URL is prefetched as frames only (`dw/argument_media.py`
   `_fetch_remote_video`). Only a local path is wrapped in a `VideoFileReference` (`dw/arguments.py`), so
   `trim_video` of a URL comes out silent. The workaround is the `slice_audio` + `pair_audio` route above.
2. `loras` with a `subfolder` and no `weight_name` goes through diffusers' weight-name guess. The guess lists the
   whole repo and ignores the subfolder: `lora/swap` resolved to `lora/swap/lora/edit/pytorch_lora_weights.safetensors`
   and 404'd (job 86daff7cc459). The probes name the file.
3. `validate_workflow` prices a LoRA download as its one file once `weight_name` is named (2.49 GB r256, 1.24 GB
   r128). Without `weight_name`, it priced the whole repo at 156.1 GB.
4. Validation warns `adapter_unrecognized`: the file name names neither `ref2v` nor `fl2v`. Viggle's adapters are
   ref-trained (`sample.py` loads them into `transformer_ref`), and every run's `lora_bare_keys` warning confirms
   they landed on `transformer_ref`. The warning is expected for these files.

## Runs

Setup: lem, one RTX 3090 (24 GB) per job, develop @ 27c6aca1, workspace `bench`, probe defaults (unpinned,
seed 0, 124 frames, 832x480, 7 steps). Wall is `finished_at - started_at`. Peak VRAM is the CUDA allocator's
`gpu_memory_reserved_mb` at the end of denoise; the events carry no max_reserved. Host RAM is
`host_memory_job_peak_committed_mb`; the worker's RSS also holds about 21 GB of file-backed mapped weights.
Each run's events carry `lora_bare_keys` (604 keys into `transformer_ref`).

| Demo | Rank (`lora_subfolder`) | Job | Wall | Peak VRAM | Host RAM | Verdict |
|---|---|---|---|---|---|---|
| swap-pineapple-mascot | r256 (`lora/swap`) | 2030f0a48d0b (cuda:1) | 21.6 min (denoise 1111 s) | 22820 MB | 24077 MB | **pass** |
| swap-pineapple-mascot | r128 (`lora_lowrank/swap-r128`) | 542211958f12 (cuda:1) | 21.2 min (denoise 1095 s) | 22820 MB | 24186 MB | **pass** |
| edit-remove-turbines | r256 (`lora/edit`) | 8930d041130f (cuda:0) | 16.8 min (denoise 824 s) | 22600 MB | 23918 MB | **pass** |
| edit-remove-turbines | r128 (`lora_lowrank/edit-r128`) | 28ea0cb9d623 (cuda:0) | 16.6 min (denoise 816 s) | 22680 MB | 24047 MB | **pass** |

Outputs: `bench/probe-viggle-<mode>/<run>/final/viggle-<mode>-0.0.mp4`. The runs are 20261219-162459-1bf80710
(swap r256), 20261219-164657-5a18168d (swap r128), 20261219-162504-fc48abe8 (edit r256) and
20261219-164658-6051b014 (edit r128).

**Verdicts** (contact sheets at frames 0, 25, 49, 74, 98, 123):
- **Swap:** in every sampled frame, the pineapple mascot (yellow textured body, leaf crown, cartoon face, green
  shoes) stands where the pizza maker was. It spins the dough through the source's motion, on the source's
  background (park, path, pizza stand). r128 is close to r256.
- **Edit:** the source shows several wind turbines along the horizon. Both ranks remove every one of them, with
  sky and horizon filled in. The house, the dirt road, the field and the camera move are kept. The two ranks are
  close.
- These are visual verdicts from frames and were not listened to. The soundtrack is the held source audio
  (`hold_audio`).

**Pass** (Viggle's own failure test): the swap shows the pineapple mascot where the pizza maker
was, and the edit has no turbines left.

**Gate:**
- **Pass:** at least one rank passes both demos and fits on 24 GB. Stage B goes ahead.
- **Fail:** if #2014 S1 has landed, A-fb is a `spend` ask to Don. If it hasn't, this record says
  so and the feature goes to Don.

**Outcome: pass.** Both ranks pass both demos at 22.6-22.8 GB reserved on a 24 GB card. Stage B goes ahead.
r128 costs no visible quality on either demo and halves the download (1.24 GB against 2.49 GB). The 124-frame
confounder (`<Picture 2>`'s timestamp falls past the render) didn't cause a miss.

# Stage C (#2034): pinned demos and the head-to-head

Written by the lead (claude-opus-5-5 / anthropic) on 2026-12-19. Every job ran on lem in workspace `bench`.
Workflows are in `bench/workflows/`, and the server copies carry the same names under `bench/`.
Wall time is the job's `finished_at - started_at`.
Peak VRAM is the `gpu_memory_reserved_mb` from the memory event after denoise. Host is `host_memory_committed_mb` at peak.

The `compare_outputs` SSIM/PSNR figures change with `max_dimension`, and **every one here was taken at
`max_dimension` 96** against the source. A rerun at another size won't reproduce them.

## Settings

The two keyframes are pinned at frames 12 and 96, with `keyframe_until` 0.9 and seed 0. Swap and edit runs use
`probe-viggle-swap-pinned` and `probe-viggle-edit-pinned` respectively.
- Klein multi-reference, seed 0, painted the frames. Job `95426f4b814f` painted frame 12 and job `3ab885bdf7d2`
  painted frame 96, kept as `asset:bench/2017/deflect/ref1.png` and `ref2.png`. The workflow is `paint-deflect-keyframe`.
- The demo frames come from the demos' own reference pictures, as in stage A.
- **Pin 2 sits at 96, not at 184/190 as in the demos' `sample.py` timestamps.** The render is 124 frames, so a
  later pin would fall past the end. Stage A found this same confounder.

Stage B departs from `sample.py` in two places, and both apply to every run here:
1. **The `>` rule.** A keyframe stays pinned while the timestep is strictly greater than
   `keyframe_until`, so `t == keyframe_until` already counts as released.
2. **Per-keyframe noise generators** are seeded `keyframe_encode_seed + i` for keyframe `i`. `sample.py`
   draws all keyframes' noise from one generator, so a same-seed comparison against it isn't bit-exact.

## Pinned demo runs

| Run | Job | Card | Wall | Peak VRAM | Host | Encode / denoise (per pass) / decode | SSIM f0 | SSIM 4-frame | PSNR 4-frame |
|---|---|---|---|---|---|---|---|---|---|
| swap r256 | `710b68af797b` | cuda:0 | 17.2 min | 22744 MB | 23619 MB | 139.6 s / 864 s (143 s) / 20.4 s | 0.709 | 0.632 | 13.58 |
| swap r128 | `14f41cab966f` | cuda:0 | 16.7 min | 22724 MB | 23696 MB | 140.3 / 836.2 (140.4) / 16.8 | 0.713 | 0.641 | 14.30 |
| edit r256 | `17a4dbe2e044` | cuda:1 | 21.5 min | 22724 MB | 23238 MB | 136.8 / 1120.4 (~186) / 19.5 | 0.749 | 0.727 | 21.46 |
| edit r128 | `4eab2420bb34` | cuda:1 | 21.2 min | 22584 MB | 23445 MB | 139.7 / 1108.2 (184.1) / 16.7 | 0.739 | 0.725 | 21.41 |

The 4-frame columns use frames 0, 41, 82 and 123.
- **cuda:1 runs about 25% slower per pass than cuda:0** (~184 s against ~142 s). The swap/edit wall-time gap is the
  card, not the task.
- Stage A's unpinned runs took 21.6/21.2 min (swap) and 16.8/16.6 min (edit). Pinning costs nothing measurable once
  you allow for the card.
- **Face drift and lip sync don't apply here.** Neither demo has a face or a speaker to score.

What the frames show:
- **Swap:** the mascot follows the source performer's motion. At frame 96 the shot is framed tighter than the
  source, possibly because the pin pulls framing from ref2.
- **Edit:** the turbines are gone in both ranks and the camera move is kept.
- r128 still costs no visible quality, as in stage A.

## Head-to-head on the deflect fixture

The fixture is `bench/records/performer-replacement.md`: the deflect cut (124 frames), with the replacement
identity `asset:bench/t26-stranger.jpg`. The fixture's own run scored a masked SFace of 0.747.
- **Arm 1, `bench/h2h-viggle-deflect`:** Viggle swap at r256, pinned 12/96 with the painted frames, `keyframe_until`
  0.9, and the source soundtrack held (`hold_audio`).
- **Arm 2, `templates/minimax/replace-performer`,** at its defaults.
- **Seeds:** 0, and 1194, the fixture's own seed.
- **Prompt:** arm 1 uses a hand-written prompt in **H3's six-section format**, stored as the
  `prompt` variable of `bench/workflows/h2h-viggle-deflect.json`. Arm 2 writes its own.

The scores come from job `5b1af60e98da` (`bench/h2h-measure`, 42 s).
- Face drift is `analyze_face_drift` against the portrait: threshold 0.363, 16 frames, SFace.
- Lip sync is `measure_lip_sync` against the original cut's soundtrack.
- The source cut itself scores lip sync 0.556 (lag -0.042 s), which is the ceiling to read the arms against.

| Arm | Seed | Job | Card | Size | Wall | Peak VRAM | Host | Face median (min) | Lip sync | SSIM f0 | SSIM 4-frame | PSNR 4-frame |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replace-performer | 0 | `ab780ffe41a5` | cuda:0 | 960x544 | 4.0 min | 13416 MB | 23163 MB | 0.709 (0.594) | 0.408 | 0.624 | 0.627 | 14.01 |
| replace-performer | 1194 | `5f324cf5b05e` | cuda:1 | 960x544 | 4.4 min | 13416 MB | 22723 MB | 0.759 (0.700) | 0.379 | 0.638 | 0.634 | 14.53 |
| Viggle swap | 0 | `7264aaf52e52` | cuda:0 | 832x480 | 17.3 min | 22884 MB | 23762 MB | 0.580 (0.530) | 0.433 | 0.617 | 0.617 | 16.04 |
| Viggle swap | 1194 | `234d36e2f91b` | cuda:1 | 832x480 | 21.2 min | 22864 MB | 23401 MB | 0.597 (0.539) | 0.519 | 0.625 | 0.617 | 15.95 |

**Structure and motion.** Each arm is compared with its own size of source: the 960x544 cut for replace-performer,
the 832x480 fit for Viggle. A 4-frame structural SSIM against the source is the proxy for pose.
- Both arms keep the source's pose and blocking. The SSIM spread (0.617-0.634) is within what the face and
  costume change alone account for.
- Viggle's higher PSNR mostly reflects its smaller frame and a background closer to the source.

**Reading the scores:**
- **Identity:** replace-performer holds the stranger's identity better on both seeds (0.709/0.759 against
  0.580/0.597 median).
  - Its seed 1194 run reproduces the fixture's 0.747 within noise.
  - Viggle clears the 0.363 drift threshold on every sampled frame but sits well below.
- **Lip sync:** Viggle is level or better (0.433/0.519 against 0.408/0.379). Its seed 1194 run comes near the
  source's 0.556.
  - Two seeds per arm can't separate a real gap from seed noise.
  - Both arms speak to the same held soundtrack.
- **Cost:** Viggle takes 4-5x the wall time and 22.9 GB against 13.4 GB of VRAM. It also doesn't fit the cut's
  native 960x544 on a 24 GB card (see *Deviations*).

## Deviations from plan v6

- **The two arms ran at different sizes.** Viggle at 960x544 OOM'd at denoise step 1 (`ce3fb6e7ab65`, ~6.4 min),
  and its seed-1194 twin `00cf5b96e6f9` was cancelled (~0.2 min).
  - Arm 1 then ran on the cut stretched to 832x480 by `fit_to_model` (job `bf0adeecb1e8`, kept as
    `asset:bench/2017/deflect/source-832x480.mp4`), with `hold_audio` reading the original cut.
  - Arm 2 stayed at the fixture's 960x544.
- **Wall time isn't matched literally.** The plan asked for matched wall time, but replace-performer's whole
  pipeline takes ~4 min against Viggle's ~17-21. Both arms ran their default step counts at two seeds each.
  Giving replace-performer 4x the time would mean several seeds and a pick, which the plan doesn't define as a
  matched arm.
- **Pose is measured as structural SSIM/PSNR at four frames,** not keypoints. dw has no video pose task;
  `openpose` is an image processor only.
- **One demo run OOM'd.** Pinned swap r256 `230973278497` OOM'd at denoise step 1 on cuda:0 (~5.5 min) and was
  rerun as `710b68af797b`. The rerun fit at 22.7 GB, so this is fragmentation on a card the previous job had used,
  not a size limit. The other runs fit, but with under 1 GB free.
- **GPU spend went over: about 135 min against the ~70 planned and ~110 approved.** It breaks down as:
  - pinned demos ~76 min;
  - Viggle head-to-head ~38 min;
  - replace-performer ~8 min;
  - the two OOMs and the cancel ~12 min;
  - the paints, the fit and the scoring ~2 min.
  
  The overrun is the demos' 17-21 min passes (stage A's numbers, which the plan's 70 under-counted) plus the
  OOM retries.

## Recommendation

**No templates for the swap path.** Don't add `minimax/remake-swap`, don't take #1415's slot and don't point
`replace-performer-cuts` at Viggle. The reasons, from this fixture:
- it loses identity by 0.11-0.18 SFace;
- it costs 4-5x the time and 1.7x the VRAM;
- it can't run the fixture's native size on 24 GB.

Its lip-sync edge is two seeds wide.

**`minimax/remake-edit` is the open question.** The edit demo works pinned at both ranks, and dw has no other path
for an edit like "remove the turbines, keep the camera move". If it's wanted, ship it at r128 (half the download,
no visible loss), with a note that it fills a 24 GB card.

Whether either arm *looks* better is Don's `taste` call. The four head-to-head files are listed in
`bench/workflows/h2h-measure.json`.
