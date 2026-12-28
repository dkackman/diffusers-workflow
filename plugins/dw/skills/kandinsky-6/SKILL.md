---
name: kandinsky-6
description: Kandinsky 6 video with sound, or a faithful 2x upscale. Use when a dw MCP server is connected and the user wants Kandinsky 6.0 video - a five-second clip with its own soundtrack from text, or from a picture that becomes the first frame - or a faithful 2x upscale of the user's own clip ("upscale this clip 2x"). Picks the template, states the distilled schedule and the size and frame rules the pipeline does not enforce for you, quotes cost, and points at Kandinsky Lab's own prompt format.
---

# Kandinsky 6.0 on a dw server

Kandinsky 6.0 (Kandinsky Lab, MIT) generates video and a 44.1 kHz soundtrack
together, lip-sync included. Every checkpoint is trained on five-second clips:
121 frames at 24 fps, natively 480x864 landscape. The catalog ships the 3B
Lite-distill checkpoint, which fits a 24 GB card.

## Before anything

This skill is written for dw `0.29.0-alpha.1`; `get_server_info`'s `plugin` says whether that is current.

1. `get_server_info`: the device. On `mps` stop and say so: the video VAE's
   decode keeps memory per tile on Apple Silicon and the worker is killed
   (measured 2026-10-06, torch 2.14.1). On `cpu`, stop.
2. `get_diffusers_state`, then `list_classes` for `Kandinsky6TI2VAPipeline`.
   The pipeline is in diffusers `main` only (merged 2026-10-06), and the
   version string `0.41.0.dev0` does not tell builds apart - check for the
   class. If it is missing, the server needs `update_diffusers` and then a
   server restart. That is the user's call; ask before doing it.
3. `list_workflows(shape="shot")`, and take names, `summary` and `cost`
   from the listing over the names quoted below. `get_workflow` on the one
   chosen, for its variables.

## Which shape is the request

- **A clip from text**: `templates/kandinsky6/text-to-video`.
- **From a picture**: `templates/kandinsky6/image-to-video`. The still is the
  first frame, and the prompt says what happens next in it. The pipeline
  resizes and center-crops the still to `width` x `height`, so for a portrait
  still set `width` 480 and `height` 864, or its sides are cut off.
- **Sharper**: `templates/kandinsky6/generate-and-upscale` generates the
  clip, then the super-resolution pipeline re-renders it at twice the size
  (1728x960) in tiles and pairs the soundtrack back on. It adds detail rather
  than resizing. CUDA only (its attention must be compiled), and about 9
  minutes on a 24 GB card. Its tiles are held to 512x512 and the scale to 2,
  because the default tiles need about 26 GB. Do not raise either on 24 GB.
- **The user's own clip, sharper**: `templates/kandinsky6/upscale-clip`
  takes `source_video` (an `asset:` or `output:` reference) and returns it
  at exactly 2x, with the source's frame rate and soundtrack kept; a silent
  source fails at the last step. It is a faithful upscale with no prompt,
  and the route for any "upscale this clip 2x".
  `templates/ltx2/upscale-clip` is the generative re-render: more invented
  detail and about 3x faster, but it may age or redraw a face. Up to 121
  frames: a longer clip is cut to its first 121, so say so before running
  one. `width`/`height` (default 864x480, at most 864 a side) are the size
  it renders before the 2x: a larger source is fit down and resized back,
  2x in pixels but not in detail. CUDA only, about 6.5 minutes.
- **Longer than five seconds, or a different checkpoint**: not in the
  catalog. The 29B Pro transformer is 60 GB in bf16. For a longer piece, cut
  several five-second clips together (`list_tasks`, the concat and dissolve
  tasks) rather than raising `num_frames` - every checkpoint is trained at 121.

If none fits, compose from `list_tasks` before authoring a new workflow;
read the `workflows` guide's authoring section first.

## Hard rules

- The distilled checkpoint runs 10 steps at `guidance_scale` 1.0, and both
  are part of the checkpoint: its PiFlow scheduler refuses custom sigmas,
  and it cannot be swapped for another scheduler. Guidance above 1.0 adds a
  second pass for nothing. 50 steps at 5.0 belongs to the non-distilled Lite
  and Pro checkpoints, which no template ships.
- The pipeline's own defaults are 512x768 at guidance 5.0, and neither is
  this model's. A workflow you write must set `height`, `width`,
  `num_inference_steps` and `guidance_scale` explicitly.
- `width` and `height` are multiples of 16, or the pipeline refuses them.
- `num_frames` is `4k + 1`. The pipeline floors an off-grid count to a
  shorter clip rather than refusing it, so the templates refuse it. The
  transformer's rotary table caps a clip at 509 frames, but only 121 is
  trained.
- `frame_rate` sets the soundtrack's length, not the picture's. Keep it 24,
  and keep the result's `fps` on the same variable.
- The soundtrack is mono at 44.1 kHz, duplicated to stereo in the mp4.
  `sample_audio` false gives a silent clip and skips the audio decode.
- To replace a shot's own sound with generated effects, run `templates/video-to-sound-effects`
  on the clip (MMAudio runs 7-25 dB hot: level it with `loop_audio`'s `rms_dbfs` before mixing), then `pair_audio`.

## Prompts

The format is Kandinsky Lab's, from the system prompts of their own prompt
beautifier (read 2026-10-06):
https://github.com/kandinskylab/kandinsky-6/blob/main/comfyui/kandinsky6/beautifier_prompts/t2av_system.txt
and `i2av_system.txt` beside it for a picture. Read the one that fits
before writing a prompt. In short:
- One paragraph of 180-300 words. Give the shot, then exactly one camera
  sentence ("The camera is static." when none is asked for), then
  appearance, then the five seconds of action in order, with light and
  style last.
- Then exactly one audio sentence inside `<AUDCAP>…<ENDAUDCAP>`, with
  speech inside `<S>…<E>` after the speaker and a speech verb.
- For a picture, the image is ground truth: describe what is in it, then
  what happens next.

The `kandinsky6/` stored prompts (`list_prompts`) follow that format. Let the
user's language stand; the model takes it. The pipeline can also expand a
short prompt with its own text encoder (`expand_prompts` true, a shorter
version of the same instructions). No template uses it yet.

A shot size, camera move or look in film words (a dolly-in, low-key light,
16mm): the `cinematography` skill's Kandinsky table writes the one camera
sentence.

## Run and judge

1. `validate_workflow` first - free, and catches bad arguments.
2. Quote `plan.estimate` and name any `downloads_required` (the checkpoint
   is 26.7 GB, the upscaler 17.5 GB). On an RTX 3090 the basic templates
   take about 3.5 minutes, warm or cold, because model offload moves the
   16.6 GB text encoder on and off the card every run. `generate-and-upscale`
   takes about 9 minutes. Get the go-ahead, then `run_workflow` with `acknowledged_cost`
   set to the plan's `{fingerprint, minutes, downloads}`.
3. `wait_for_job`, `timeout_seconds` = estimate plus margin
   (`timeout_applied_seconds` is the grant; `timeout_capped`: capped). Call again
   while `still_running`. If the call dies client-side ("timed out") first, call again: the client's limit is under the cap (`get_guide("mcp", section="Client time limits")`); a running job lists `finished_steps`.
4. A saving step carries a `subfolder`: the one shown to the user is
   `final`, the rest `intermediate`. `list_gallery(subfolder="final")` lists
   only deliverables, so keep both in anything you compose.
5. Judge it yourself:
   - `get_output_frames(count=12)` for the clip's shape, and `at` 0 against
     the still for an image-to-video run, which should match it.
   - `seams=true` at each join of clips you cut together.
   - `get_output_audio` for the soundtrack (text-only client: `get_gallery_metadata` with `envelope=true`
     for its level, `check-script` for speech). The model follows the audio
     sentence loosely: a sound asked for twice may come once.
   - Then `get_job` for the manifest and its warnings, and give the user the
     gallery `url`.
6. Joining or finishing clips: cut, mix, level and title in dw, not local ffmpeg
   (`get_guide("workflows", section="Finishing in dw")`).
7. Save a keeper (`get_job_workflow`, `save_workflow`) to rerun it by name.

## Sources

The Kandinsky-6.0 model cards (kandinskylab on Hugging Face), the
kandinsky-6 GitHub repository and its beautifier prompts, diffusers PR
#14949 and `diffusers.pipelines.kandinsky6`. Read 2026-10-06.
