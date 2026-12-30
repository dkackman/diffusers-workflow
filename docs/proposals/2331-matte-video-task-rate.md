# A declared task rate for `matte_video` (#2331)

Status: declined for `matte_video` (ruled 2026-12-29). `matte_video` gets no
rate, and `cost=` is still refused on a device-consuming command. The sweep of
commands that consume no device was built (#2331).

Reopen if either happens:

- a report from real work (not a QA probe) where a missing
  `interpolate_frames` or `matte_video` price led to a wrong quote or a
  blocked run;
- `interpolate_frames` timings at two or more clip lengths, two or more frame
  sizes, and 2x, 4x and 8x, showing that one formula fits. This replaces "a
  second fixed-model command with a measured, frame-proportional time", per
  the ruling on #2333 (`declined/interpolate-frames-task-rate.md`).

## The gap

A task-only workflow with no cost block and no run history is priced only when
every command declares a rate. `matte_video` declares none, so a `matte_video`
-> `composite_video` -> `apply_lut` workflow answers `minutes: null`.

## Why this is a decision

This is not a missed declaration like #2222 and #2327. The approved #1619 plan
excluded commands that run a model ("a per-second rate would mislead"), and the
registry refuses `cost=` on a `consumes_device=True` command
(`dw/tasks/registry.py` `_checked_cost`, pinned by
`tests/test_task_rates.py`). Pricing `matte_video` reverses that.

## What is measured

| Source | Card | 124 frames at 960x544 |
| --- | --- | --- |
| `bench/records/matting.md`, session already loaded | RTX 3090 | 17.52 s (0.141 s/frame) |
| job `f246e80c7094`, `matte` step, weights cached | RTX 3090 | 19.2 s including a 0.8 s load |

That is about 3.7 s per input second at 24 fps. BEN3 is one fixed ONNX model
with no `model_name` and no step count, so its time follows the frame count
closely. Nothing has measured it on a CPU, where it runs on `mps` and `cpu`
servers and is expected to be far slower.

## Proposal

- `matte_video` declares `{"fixed_seconds": 5, "per_input_second": 8}`, about
  twice the slowest rate measured.
- A command that consumes a device may declare a rate only if it says the rate
  holds on CUDA alone. Away from CUDA the workflow stays unpriced and
  `unpriced_reason` names the command, as today.
- The other model commands stay unpriced. Each would need its own case: model
  choice, steps and load time change their cost.
- `docs/TASKS.md` (*Adding a task*, *matte_video*) and the `docs/ARCHITECTURE.md`
  *Adding a task* row say the new rule.

## The sweep the issue asks for

Commands with no rate that consume no device, so #1619 already lets them declare
one once measured: `analyze_audio`, `analyze_beats`, `analyze_held_frames`,
`analyze_phrases`, `analyze_seams`, `analyze_shots`, `analyze_sync_drift`,
`batch_decode_post_process`, `chain_repair_cut`, `chain_repair_splice`,
`compose_text`, `compress_audio`, `crossfade_audio`, `detect_cuts`,
`extract_sections`, `find_loop_bed`, `format_chat_message`, `frame_grid`,
`gather_images`, `gather_inputs`, `gather_videos`, `get_dict_value`,
`ingredients_grid`, `join_into_song`, `join_windows`, `loop_frames`,
`measure_sync`, `paste_face_track`, `paste_into_box`, `plan_cuts`, `qr_code`,
`replace_cuts`, `restore_to_source`, `select`, `split_takes`,
`stabilize_video`, `stills_to_video`, `video_frames`, `window_video`.

Some of these may load a model on the CPU despite consuming no device, so each
needs a read as well as a timing before it declares a rate. This part needs no
ruling and goes with whichever answer comes back.

Commands that consume a device and stay unpriced: `analyze_face_drift`,
`attribute_voices`, `check_narration`, `check_script`, `crop_face_track`,
`decode_h3_latents`, `diffusion_upscale`, `encode_h3_latents`,
`generate_sound_effects`, `generate_speech`, `image_to_text`,
`interpolate_frames`, `judge`, `matte_video`, `measure_lip_sync`,
`narration_lines`, `remove_object`, `restore_faces`, `retime_narration`,
`segment`, `separate_stems`, `text_generation`, `track_people`,
`transcribe_audio`, `upscale`, `upscale_h3_latents`.
