---
name: ltx-2.5
description: LTX-2.5 video, and restoring or extending a clip. Use when a dw MCP server is connected and the user wants LTX-2.5 video - a short clip with its own soundtrack, a clip from one picture or between two, a sharper full-size render, a 2x upscale of its own or the user's clip, a subject held across a clip from a reference sheet, a blurry or compressed clip restored, a black-and-white clip colourised, an alpha matte pulled from a clip, or a clip extended or chained longer. Picks the template, states schedule and size rules, quotes cost, and carries the trained caption spec the prompt must follow.
---

# LTX-2.5 on a dw server

LTX-2.5 generates video and a soundtrack together, 24 fps, on a distilled
schedule that is not a knob (except refine-in-place's `strength`, 0 preserve
.. 4 reinterpret). Every template here fits a 24 GB card.

## Before anything

This skill is written for dw `0.30.0-alpha.1`; `get_server_info`'s `plugin` says whether that is current.

1. `get_server_info`: the device and workspace. On `mps` they run
   slower than CUDA `cost` says (quote a listing's `observed_minutes`
   where it has one), and LTX can render a near-silent segment there, so
   check the soundtrack; on `cpu` say so, stop.
2. `list_workflows(shape="shot")`: every template in the family carries
   that shape. Take names, `summary`, `traits` and `cost` from the
   listing over names quoted below.
3. `get_workflow` on the one chosen, for its variables and defaults.
4. Before anything near the card's ceiling - a full-size refine, 401 frames, a
   2x upscale - `get_memory` on an idle server; a leftover `live: true` figure
   is an earlier run's, and `clear_memory` (idle only) drops it and the step
   cache.

## Which shape is the request

- **A clip from text**: `templates/ltx2/text-to-video` (960x544, 121 frames, 5s).
- **From a picture**: `templates/ltx2/image-to-video` (first frame; 401 frames
  is ~17s in one pass at 768x768 on a 24 GB card, so extend or chain only past that);
  `templates/ltx2/keyframes` (first and last frames pinned; the clip can jump,
  dissolve or wipe between the two stills instead of moving. Keep the stills
  close, which is no guarantee, then check the clip:
  `script-to-video/references/joins.md`, *LTX bridge*, step 3);
  `templates/ltx2/enhance-prompt` (a one-line idea plus a picture; the model's
  enhancer writes the caption).
- **Sharper at full size**: `templates/ltx2/two-stage` - eight sigmas at
  768x448, a 2x latent upsample, then renoise and three stage-two sigmas at
  1536x896 carrying audio latents through. The upsample alone is soft;
  the refine adds the detail. On the user's clip: `refine-clip`.
- `templates/ltx2/diffusion-decode` compares decoders. Do not offer it: without
  a `shi-labs/natten` build its fallback OOMs on 24GB at any size.
- **A generative 2x render**: `templates/ltx2/generative-upscale` draws its own
  low-res pass, then an IC-LoRA re-renders it twice the size,
  inventing detail. `base_width`/`base_height` are the first render's size,
  `width`/`height` the doubled target (multiples of 64). The user's clip 2x: `templates/kandinsky6/upscale-clip`,
  faithful; `templates/ltx2/upscale-clip` re-renders it and may redraw a face (`references/repair.md`).
- **Keeping a subject across a clip**: `templates/ltx2/reference-sheet`. The
  family's only identity route; the user must author the reference sheet
  - one composite image, a clean panel per character, prop and location, no
  text, bigger panels for what matters. What isn't on the sheet won't
  appear. `reference_frames` must stay at or above 121.
- **A matte of the user's clip**: `templates/ltx2/alpha-matte` - a soft
  grey per-frame alpha, white = foreground, at the source's size and frame
  rate (`frame_rate` overrides the rate, never the frame count), for the
  user's editor. To composite in dw use `templates/composite-video`, which
  makes its own matte: this one stops at `num_frames`, and a matte short of
  the clip's frames is refused. No prompt: the model picks the foreground and
  a prompt doesn't steer it. `num_frames` caps at 145 (RGB leaks past it).
  A hard cut leaks source texture into the frames after it: matte one shot
  at a time.
- **Repairing the user's footage** (deblur, decompression, colorize, a
  2x upscale or refine of their clip, a small smeared face, a long clip
  window by window): read `references/repair.md` first.
- **A bridge between two finished clips** (a new clip from a frame of one to a
  frame of the other): `script-to-video/references/joins.md`, *LTX bridge*.
- **Longer than one clip** (one 401-frame pass reaches about 17 s at 768):
  read the `long-form` skill first for the scene's shape (cuts or a
  chain). LTX parity is measured (`bench/records/ltx.md`): `last_frame`
  is the default; cap a take at about 15-20 s, then cut to a fresh still;
  extend-clip is a knob at about 2.1x wall, for a subject that stays in
  frame; `look_hold` is on by default (it smooths the seams and does
  not hold an LTX orbit back, unlike H3). LTX's
  own: `templates/ltx2/extend-clip` continues an opening conditioned on all
  of it, not one frame; `clip` extends an existing clip (`width`/`height`
  matched, shorter than `num_frames`; clip_frames unused) instead of
  generating; `templates/ltx2/chained-segments` re-runs per segment on the
  previous last frame and stitches. Both are dw's own recipes (Lightricks
  added a chunked one 2026-09-29).

If none fits, compose from `list_tasks` before authoring a new workflow;
read the `workflows` guide's authoring section first. Other
LoRAs: `list_loras` first.

Starting from a result rather than a template: `references/intents.md`.

## Hard rules

- `num_frames` is `8k + 1` (121, 241, 481); `width` and `height` are multiples of 32,
  generated at 24 fps. RoPE time is `frame / fps` and the model is
  trained around 24, 25, 30 and 60, so for a higher-fps request generate at 24
  (or condition at 60 at most - `MAX_CONDITIONING_FPS`, never 120) and let
  playback set the rate. 48 and 96 fps are the DFR pipelines', unused here.
- The distilled transformer runs its eight trained sigmas (`DISTILLED_SIGMA_VALUES`)
  with `guidance_scale` 1.0, STG and modality guidance off. No
  `num_inference_steps`. Those knobs are the dev transformer's; no 24 GB
  template ships them.
- Stage two of the two-stage flow: renoise at 0.909375 (the first
  `STAGE_2_DISTILLED_SIGMA_VALUES` entry), three sigmas at full size.
- A hand-authored ladder: three sigmas, no trailing 0 (the scheduler appends
  it), `noise_scale = sigmas[0]`.
- An image condition is re-compressed at CRF 18 to match training and needs a
  PIL image; a multi-frame video condition is not.
- Audio is generated in the first pass and nothing refines it, so carry the
  audio latents (two-stage) or pair the track back (`pair_audio`, as the
  `-clip` upscales do) on a frames-only step.
- To swap a shot's sound, `templates/video-to-sound-effects`; to keep its voice and add a room, `templates/room-bed`.

## Prompts

A caption, not a tag list: one paragraph of roughly 150 to 220 words in the
present progressive, opening on the action, stating for every shot a shot
type, a camera motion (say static when none) and a viewpoint, soundscape
interleaved with the action rather than appended, in plain
observable words. For an image-conditioned clip the image gives the look and
the caption the motion: open by matching the image faithfully, never
contradict it, one continuous take, no cuts. The `ltx2/` stored prompts
(`list_prompts`) follow it. The duration predictor times the clip as written:
put beats in the prompt ("she pauses") or set a duration. On-screen text and
chaotic physics are unreliable. Camera or look in film words: the
`cinematography` skill.

**Animals** (something to try, not a rule: one piece, dinosaurs, no controlled
comparison): facing the camera or upright, they drifted toward human body
shapes, and limbs hidden in the first frame came back wrong when they appeared.
For image-to-video or keyframes, start from a still in side profile with every
limb visible, and say in the caption that the animal holds that view ("It stays
in full side profile facing right the whole time").

**Voice**: the caption steers a speaker's pitch and apparent age and gender, not
their delivery. Measured 2026-11-01 on mps (one image, seed and line, four voice
descriptions, 121 frames): median F0 291 Hz for "squeaky little girl", 221 for
"elderly woman", 136 for "deep booming old man" - an octave apart - but "a
breathy whisper" came back fully voiced at 160 Hz, and "fast" and "slow" spoke
over the same span: the clip length paces the line, not the words. Delivery
adjectives alone ("buzzy", "cheerful") land as a generic voice. Write voices as
pitch, age and gender; don't promise a whisper or a tempo (an accent is
unmeasured: listen before claiming one); describe
a voice you have not heard as asked for, not as delivered. When the voice must
be exact or held across clips, speak the line with `templates/voice-clone`
(Audio8-TTS, runs on mps) - that loses LTX's lip sync over the picture - or
condition MiniMax H3 on the clip as its voice reference (`minimax-h3` skill).

**Several shots**: one chronological paragraph, no shot list or sluglines. At
each cut name the transition in prose ("a hard cut to"), re-establish scale,
angle and lighting, reuse the same identifiers for recurring subjects, and
say what the audio does. 2 to 4 shots; stay single-take for image-to-video,
lip-synced dialogue or an unbroken camera move. Skip the enhancer.

Before writing a caption, read `references/caption-spec.md`: the training
caption spec, verbatim from the pipeline, which the caption must follow.

## Run and judge

1. `validate_workflow` first - free, and catches bad arguments.
2. Quote `plan.estimate` from the validate answer (wall clock, loading
   included) and name any `downloads_required` - an IC-LoRA template pulls a
   gated weight the box may not have. A template whose catalog entry has
   no `cost` prices from the shape - a 121-frame clip at 960x544 is under two
   minutes cold on a 24 GB card, a minute loading; extend and chain
   multiply by their passes.
   Get the go-ahead, then `run_workflow` with `acknowledged_cost` set to the
   plan's `{fingerprint, minutes, downloads}`.
3. `wait_for_job`, `timeout_seconds` = estimate plus margin;
   `timeout_applied_seconds` is what you got (`timeout_capped`: the cap cut
   it). Call again while `still_running`. If the call dies client-side ("timed out") first, call again: the client's limit is under the cap (`get_guide("mcp", section="Client time limits")`); a running job lists `finished_steps`.
4. Writing costs on a long chain: `"result": {"save": false}` on every step
   not worth keeping, as `two-stage` does for `base` and `upscale`; a miss
   is silent. A saving step carries a `subfolder` - the one shown to the user
   `final`, the rest `intermediate` - so `list_gallery(subfolder="final")`
   lists only deliverables. Keep both in anything you compose.
5. Judge it yourself: `get_output_frames(count=12)` for a clip's shape,
   `seams=true` for a chained clip's joins, `at` near the end for a scene cut
   where the prompt contradicted the image or softness where the refine pass
   was skipped, and `get_output_audio` for a near-silent soundtrack (text-only client:
   `get_gallery_metadata` with `envelope=true`; speech via `check-script`).
   "No music" in the caption is no guarantee: listen for it (or ask the user to);
   `templates/video-to-sound-effects` replaces the track. Then
   `get_job` for the manifest and its warnings, `get_gallery_metadata` for
   duration, size and audio presence, and give the user the gallery `url`
   (`list_gallery`, or the manifest's file name).
6. Joining or finishing clips: cut, mix, level and title in dw, not local ffmpeg
   (`get_guide("workflows", section="Finishing in dw")`).
7. Save a keeper (`get_job_workflow`, `save_workflow`) to rerun it by name.

## Sources

Lightricks/LTX-2.5-Diffusers model card, the `ltx-pipelines` docs and CHANGELOG
(github.com/Lightricks/LTX-2), docs.ltx.io prompting guide, the diffusers LTX-2
pipelines and `utils.py`. Read 2026-10-02.
