# MiniMax workflows

Joint video-and-audio generation with [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)
and music generation with [MiniMax-Music3](https://huggingface.co/MiniMaxAI/MiniMax-Music3),
fitted onto a single 24GB consumer GPU. Every example here runs on an RTX 3090;
the memory configuration they share is explained in
[docs/RECIPES_24GB.md](../../../docs/RECIPES_24GB.md).

The prompt format is MiniMax's own. Two guides on the model card define it -
`docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md` for text- and frame-conditioned
generation and `docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md` for reference-conditioned -
and MiniMax publishes them as an agent skill, `skills/h3-prompt-writing`, in the
[MiniMax-H3 GitHub repository](https://github.com/MiniMax-AI/MiniMax-H3). The
[built-in enhancer](enhance-prompt.json) writes the same format from those guides;
for hand-written prompts, read them rather than reverse-engineering the examples.
Audited against those sources on 2026-09-07.
Music3 has the same kind of authority: the caption format is MiniMax's
`skills/music-caption-rewriter` in the
[MiniMax-Music3 GitHub repository](https://github.com/MiniMax-AI/MiniMax-Music3)
(a genre router, 18 family indexes and 1,000 example captions) and the tag
vocabulary is on its model card; audited 2026-09-08.

**Licence.** MiniMax-H3, and Pika H3 Flex (the `../pika-h3/` templates, an adapter
under the same licence), are licensed under the MiniMax H3 Community License
([LICENSE](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE), dated
August 2, 2026), which grants use only outside the European Union, the United Kingdom,
the Republic of Korea and the United States (its §V.4 covers Outputs too); commercial use
above US$20M yearly revenue needs MiniMax's prior written authorization (§IV.1); read it
before use. MiniMax-Music3's licence has no territory clause. See
[docs/ATTRIBUTIONS.md](../../../docs/ATTRIBUTIONS.md).

An agent driving this family from Claude Code has the `minimax-h3` and
`minimax-music3` skills of the [dw plugin](../../../plugins/dw/README.md), which
choose among these templates and point at the guides.

Read them in this order and each introduces one new idea on top of the last.

## The basics

| Example | What it introduces |
| ------- | ------------------ |
| [music.json](music.json) | The minimal modular pipeline: a `components_manager` owns device placement, and the output is audio, not video |
| [music-long.json](music-long.json) | A piece longer than one Music 3 track (practical to about 300 s): a `sections` list of `{name, caption, lyrics, seconds, audio_duration}`, each generated on the one loaded model, cut to its `seconds` at a quiet point in its last `section_end_snap_seconds` (8), and crossfaded into the next (`crossfade_ms` 1500). Sections are generated independently, so key, tempo and mix can change at a seam: repeat the style tags in every caption and listen at the joins. A section's lyric sets how long it runs; validation warns (`text_may_overrun`) past about 0.73 words a second of its `seconds` |
| [video-with-audio.json](video-with-audio.json) | The baseline text-to-video-audio run: per-component SDNQ quantization, mixed offload, the turbo LoRA, and muxing video + audio into one file |
| [video-with-audio-768p.json](video-with-audio-768p.json) | The same run at 1344x768 on the 768p turbo LoRA's own schedule: what a checkpoint swap costs in arguments (shift, alpha, canvas) |

A note on `audio_duration`: Music3 reads it as a ceiling rather than a target.
The language model stops when the song ends, so the track is usually shorter
than the ceiling, and a ceiling set to the length the song *should* be leaves
no room for the outro before the hard stop. Ask for more time than the song
needs and trim the tail afterwards -
[templates/audio-trim-fade.json](../audio-trim-fade.json) slices a generated track
to length and fades the cut into an ending. Runtime follows the length actually
generated, not the ceiling, so the margin is free. The output is 44.1 kHz stereo,
the vocoder's native rate; the model card's 32 kHz is what MiniMax's reference
server resamples to.

A note on length: H3 accepts any `num_frames` of the form `17n + 5` between 124
and 345 - at its fixed 24 fps, that is 5.17 to 14.4 seconds **in a single clip**.
The examples default to 124 frames because that is the fast iteration loop;
passing `num_frames=345` on the command line is all it takes to run the model to
its full native length, and it fits in the same 24GB configuration. Write the
prompt for the length you are generating - its `[Shot N] At 00:0S.000` anchors
should span the full duration, since a prompt scripted for five seconds
conditions a five-second story regardless of the frame count. Reach for chains
and cuts when you need to go past 14 seconds.

A note on the canvas: H3 draws on a 768-pixel short edge, dimensions are
multiples of 32, and aspect ratios run from 1:4 to 4:1. Almost every example
renders at 960x544, the speed choice, and it is not an independent one: a
checkpoint comes with the canvas it was trained at, the sigma shift it was
distilled against and the alpha it is meant to run at, and changing one means
changing all of them. That is why `video_shift`, `audio_shift` and `lora_alpha`
are variables on every template here - a checkpoint swap is arguments rather
than a new file. So is `attention_backend`, `null` by default and wired to the
H3 step's transformer only (never a Z-Image or Music3 step beside it):
`attention_backend=sage_hub` is the measured 23-33% per-step win on a CUDA box
with the `kernels` package and `DIFFUSERS_TRUST_REMOTE_KERNELS=true`; leave it
null on mps, where it fails at run time ([ACCELERATION.md](../../../docs/ACCELERATION.md)).
So is `cache`, `null` (off) by default on the same H3 step: pass
`{"type": "first_block", "threshold": 0.08}`, or MagCache with the
[H3 ratios](../../../docs/ACCELERATION.md#minimax-h3-ratios), only at ~20 or more base
steps, never with the turbo LoRAs. Four combinations are known good:

| Checkpoint | Canvas | Shift (video/audio) | Alpha | Steps | Where |
| --- | --- | --- | --- | --- | --- |
| `minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16` | 960x544 or 1344x768 | **6** / 3 | the file's own 8 | 5 | every text- and frame-conditioned template (the default since 2026-10-10) |
| `minimax_h3_fl2v_turbo_8step_v1.0_bf16` | 960x544 | 12 / 3 | the file's own 8 | 9 | the slower 544p alternative |
| `minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16` | 1344x768 | **6** / 3 | the file's own 8 | 9 | the slower 768p alternative |
| `minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16` | 960x544 | 12 / 3 | the file's own 8 | 9 | every `ref2va` template |

The 4-step file is trained at 1344x768; at 960x544 it runs on its own shift of 6
and held up on the one prompt it was measured on - about half the denoising time
of the 544p 8-step file. lightx2v's 544p 4-step v0.1 file renders noise, and there
is no tested 4-step Ref2VA file, so the reference templates stay on 8 steps.

The shift differs between the two 768p LoRAs; do not generalise from one to the
other. The alpha is the one number that does not move: peft scales an adapter
by `scale * alpha / rank`, and all three files record the alpha they were
trained at - `alpha: 8` at rank 128 - in their `__metadata__`, which diffusers
honors, so `lora_alpha` stays unset. Upstream's `--lora-alpha 128` belongs to
the v1.0 and v1.1 4-step 768p files, which record 128 themselves (v1.2 went
back to 8); the 768p template once stated
128 for the 8-step file and ran it at sixteen times its trained strength
(the ComfyUI twin reads `training_scale: 0.0625`). Set `lora_alpha` only for a
file whose own figure is wrong, and read its header first. Steps are one more than the
file's model passes (5 for 4-step, 9 for 8-step) because the scheduler counts
sigma grid points and the terminal zero is one of them. That rule is lightx2v's
and the base model's: Pika H3 Flex (`../pika-h3/`) runs a fixed 6-pass step
list and takes no `num_inference_steps` and no shift.

Never put an FL2VA LoRA on a reference template: a `ref2va` step holds
`transformer_ref` alone, so diffusers routes whatever it is handed straight
there and nothing complains - the output simply degrades. The six templates
conditioned on references alone (`reference-to-video`, `composable-references`,
`voice-timbre-reference`, `generated-subject-reference`, `chain-matched-to-audio`,
`chain-video-continuity`) carried no LoRA and ran 20 steps until a Ref2VA turbo
LoRA existed to put on them.

The 5-second floor is diffusers' constraint; the model card and
the hosted API accept 4. Output audio is 32 kHz stereo.

## Conditioning on frames

| Example | What it introduces |
| ------- | ------------------ |
| [image-to-video.json](image-to-video.json) | A supplied image pins the first frame (the `fl2va` workflow given only an `image`). Set `hold_audio` to a voice or song and the clip is generated to it: lip sync locked to the track, frame 0 kept as the image; the track is fitted to `num_frames`/24 s, so cut one line from a longer take first (`templates/audio-trim-fade`) |
| [first-and-last-frame.json](first-and-last-frame.json) | Pinning both ends - `image` and `last_image` - so the model interpolates between two fixed states |
| [last-frame-only.json](last-frame-only.json) | Pinning the end alone - the model invents the approach to a picture you already have |

## Editing a take

| Example | What it introduces |
| ------- | ------------------ |
| [regional-edit.json](regional-edit.json) | Fixing one region of a good take: `source_video` is the take, a `mask_image` marks what to regenerate (white) and keep (black), `refine_strength` 0.9 replaces an object there, and `hold_audio` is the take itself, so the rest of the picture and the whole soundtrack stay the take's |
| [add-sound.json](add-sound.json) | A new soundtrack under a finished clip's own picture: `source_video` with no mask and no `hold_audio` is an audio pass, so every video row stays the clip's and only the audio is generated, on the base model's dialogue schedule (no turbo LoRA, 12 steps). For a silent clip whose speech, if any, was generated with that picture; it is not a re-voice, since a new line over an on-screen speaker has no mouth to match and plays as voice-over. `listen_scale` 0.5 is about 23% faster and the fastest that keeps lip sync; 0.25 loses it |
| [face-repair.json](face-repair.json) | Repairing a good take's small, soft face: `crop_face_track` cuts the face out on H3's `17n + 5` grid (24 fps, 124 to 345 padded frames, refused before H3 loads), a t2va refine at `refine_strength` 0.6 redraws it with `hold_audio` holding the take's own soundtrack so the mouth stays on the speech, and `paste_face_track` puts it back. `select` (default `largest`; `left`, `right`, `centre` or `confident`) picks which face to follow when several are visible. The gate is 0.2/0.3 of the frame width, for H3's smaller faces. The general choice: for a face so small that its features have collapsed, and that has to look like a given person, use `face-repair-ref.json` |
| [face-repair-ref.json](face-repair-ref.json) | Redrawing one person's small, far-off face from their cast picture: the same crop as `face-repair.json`, then a ref2va refine at `refine_strength` 0.8 with `cast_picture` as `<Picture 1>` and the take's own sound held, then `matte_video` on the crops and on the redrawn crops, so `paste_face_track` puts back only the person and the background round the head stays the take's own. `source_video`, `cast_picture` and `prompt` are required, and `prompt` has to name `<Picture 1>` (nothing checks it). Passed by eye on faces about 0.02 to 0.05 of the frame's width, one person in shot. About 4.4 minutes against 2.2 for a 7 to 8 s take. The matte can spill onto the background, and mouth sync has not been judged |
| [replace-performer-cuts.json](replace-performer-cuts.json) | Prepares a take for `replace-performer.json` without generating anything: `detect_cuts` lists the take's shots as `cuts` (`name`, `start_frame`, `num_frames`, `render_frames` on H3's `17n + 5` grid at 124 frames or more, and `detail`; a shot longer than `max_frames` is split), and `segment` with a text `prompt` (default `person`) masks every frame into one black-and-white video the take's size, white where a person is. Pass the mask video on, and of `cuts` only the ones to re-render, in the take's order: `replace-performer.json` puts each back over the take's own frames and returns the whole take, so a cut left out of the list (one with nobody to replace in it) stays as the take has it, is not rendered and costs nothing, and the picture stays under its own sound. Cuts out of order or overlapping are refused before the run. The take must be 24 fps. For a shot with several people set `track` to how many: `track_people` then writes `people-0.0-person-1.mp4`, `people-0.0-person-2.mp4`, ... (one mask per person, numbered by size per cut, largest first) and `people-0.0-contact_sheet.png` showing who is which number; pass the chosen person's mask as `mask_video`. `track` 0 (the default) tracks nobody and loads no model |
| [replace-performer.json](replace-performer.json) | Replacing one performer across a multi-cut take with a referenced identity: each cut is trimmed from `source_video` and `mask_video`, held to its `render_frames`, regenerated inside the mask by a ref2va regional edit at `refine_strength` 1.0 with the cut's own audio held, cut back to its `num_frames` and put back over the take's own frames at its `start_frame` (`replace_cuts`, a hard cut each side), so background, camera, performance and soundtrack stay the take's. The result is always the whole take at its full length: `cuts` lists only the cuts to re-render, and one left out stays as the take has it, unrendered and unpriced. The default `prompt` names the person in `<Picture 1>` and no appearance, pose or framing, so write your own for the performance: a cut left on the default may come back cut along the mask (headless, say), and `validate_workflow` and the run warn, naming each such cut. A cut may carry its own `seed` to re-roll just that cut; up to 32 cuts, in the take's order, none overlapping (refused before the run otherwise). Source and mask must be the same size and 24 fps, and a cut past the source's end or a mask of another size is refused before the run |

## Writing the prompt with a model

| Example | What it introduces |
| ------- | ------------------ |
| [enhance-prompt.json](enhance-prompt.json) | A `workflow` step runs the built-in enhancer, and the pipeline draws its prompt from `previous_result` |
| [enhance-prompt-with-image.json](enhance-prompt-with-image.json) | Showing the enhancer the same picture the pipeline gets, so prompt and keyframe agree |

## Conditioning on identity

| Example | What it introduces |
| ------- | ------------------ |
| [reference-to-video.json](reference-to-video.json) | The `references` list: an image fixes a subject's appearance, an audio clip fixes their voice |
| [voice-timbre-reference.json](voice-timbre-reference.json) | A `generate_speech` step speaks a throwaway line with a chosen Bark preset, and that clip goes in as H3's `<Audio 1>` to fix timbre, pitch and delivery while H3 still generates the dialogue; reuse the same preset across shots for a consistent voice |
| [composable-references.json](composable-references.json) | A video reference contributes framing, lighting and camera rather than appearance |
| [generated-subject-reference.json](generated-subject-reference.json) | Drawing the subject with Z-Image first and referencing it with `from_previous_result` |
| [storyboard.json](storyboard.json) | Several images in one request: a first frame plus storyboard anchors for later shots, so one generation cuts between three boards under an unbroken score |

Ref2VA takes at most 9 images, 3 videos, 3 audio clips and 12 files in total, and
audio can never be the only reference. Labels follow the order the request passes
them, numbered independently per category.

## Going long: chains

A `chain` block runs the pipeline once per segment and stitches the output. Chains
are the tool for a single unbroken take longer than 14 seconds - but every segment
conditions on the previous segment's output, so expect drift to accumulate: fine
detail sharpens into noise, identity wanders, and each carry compounds the last.
Three things push back on it: reference the original subject picture in every
segment, use `last_segment` continuity rather than a single carried frame, and use
the longest segments your memory allows - drift accumulates per seam, so half the
segments means half the compounding.

| Example | What it introduces |
| ------- | ------------------ |
| [chained-segments.json](chained-segments.json) | The simplest chain: fixed segment count, `guide` continuity by default (voice and motion carry across the seam) with `shot` presets (`static_long` for a static take past ~30 s: keystone at the last slot); `continuity: last_frame` gives trimmed seams and crossfaded audio |
| [chain-matched-to-audio.json](chain-matched-to-audio.json) | `match_audio`: a supplied track decides the length, and the final video is muxed against the original, seamless track |
| [chain-video-continuity.json](chain-video-continuity.json) | `last_segment` continuity: the previous segment's tail rides along as a video reference, carrying motion and voice across the seam |
| [chain-matched-and-aligned.json](chain-matched-and-aligned.json) | Everything together for a long soundtrack-driven take, with per-segment prompts and crash-safe `save_segments` |
| [narrated-take.json](narrated-take.json) | A long take of one speaker held to a narration retimed with `templates/narration-retime`: a `narration_lines` step writes one prompt and line per segment, the guide chain matches and holds the track, and a `stop_after` probe is continued with `resume_from`. The default `shot: dialogue` anchors each later segment to segment 1 (contrast, 0.7); `shot: dialogue_unanchored` is the way to run, or resume, the same take without the anchor |
| [repair-segment.json](repair-segment.json) | Re-rendering one segment of a finished chain (run with `keep_segments` on), any from the second to the last, between its neighbours, held to both by guides with their audio (the last segment to the one before it only), and splicing it into the take itself, so everything outside the span stays the take's |
| [h3-seam-pass.json](h3-seam-pass.json) | Smoothing the seam jumps of a finished chain or passage: the whole take re-denoised at low strength (`refine_strength` 0.3) in overlapping windows fused at every step, with its own soundtrack kept. About 36-40 GPU-min per minute of take and 16 GiB peak; it smooths seams and is not a burn fix |
| [turn-away-reset.json](turn-away-reset.json) | A hidden reset between two chains of a narrated walk, past about 30 s: from the chain's last `segment` (a video, by `output:`) she falls silent and turns away (`turn_direction`, default `left`), and a bridge turns her back onto `landing_still`, the picture the next chain opens from. The turn-away's first 2.8 s are muted with a 1 s fade-in, and each half is levelled to `reset_lufs` (-31) on its own, so the clip joins the session's head and opening (each a `narrated-take` run at -16 LUFS) in one `concat_videos` call with `match_levels` null. `landing_identity` scores the bridge's face against `reference`. Two 1344x768 int8 renders, about 25 min on a 3090; an orbit instead of a turn is re-rendered on the next `seed` (#1645 S6, `bench/records/narrated.md`) |

The four chain templates, `dialogue-short` and `music-video` take a `tier`
variable (default `standard`) that moves canvas, steps and weights together
through `presets`, measured on the long-form bench (`bench/records/tiers.md`);
any variable you pass still wins. `draft` drops the step count (4 on the FL2VA
chain, 5 on the Ref2VA templates) for about 30-45% less wall time and keeps the
standard take's staging at the same seed, so approve blocking and timing on it,
never texture. `standard` is the templates' own defaults (960x544, int4). `best`
is 1344x768 on int8 weights, the least crust measured, at about 1.3-1.7x
standard's wall time; it re-stages, so it is a render of its own, not a final
of the draft. It declares 69 GB of host RAM (`host_ram_gb`, 51 for the other
two), so a 64 GB host refuses it up front.

`transformer_build` (default `sdnq`) is on the Ref2VA ones of these, and on
`reference-to-video` and `composable-references`. `comfy_int8` loads ComfyUI's
ready-made int8 transformer instead (CUDA, diffusers 0.44 or newer, a 34 GB
download) and declares 50 GB of host RAM whatever the `tier`. The same seed
gives a different clip on each build (`bench/records/h3-comfy-int8.md`).

## Going long: cuts (digital shorts)

Chained generation fights drift; a scene cut erases it. Each shot in these
examples is generated fresh from the same portraits, so the last shot is exactly
as clean as the first and the piece can run as long as the script does - which is
how television gets away with it too. This is the pattern for digital shorts:
write shots, not takes. What a cut gives up is audio: H3 carries nothing between
generations except what is passed as a reference, so each shot generates its own
sound and a score would restart at every cut. When a track is laid under the cut,
write `non_diegetic_music: N/A` in every shot it runs under, and lay that one track
under the finished edit, as `music-video.json` does
with `pair_audio` and [assemble-and-score.json](../assemble-and-score.json) shows
on its own; a character who speaks in several shots keeps one voice by passing the
same clip as an audio reference in each shot, as
[voice-timbre-reference.json](voice-timbre-reference.json) does.

| Example | What it introduces |
| ------- | ------------------ |
| [dialogue-short.json](dialogue-short.json) | A five-shot sitcom scene: Z-Image draws the cast, one `for_each` step over a `shots` list generates a shot per entry - its prompt, its references, its length - on one loaded model, and `concat_videos` gathers the episode |
| [shots-batch.json](shots-batch.json) | A batch of independent shots on one loaded model, each its own prompt and length, with no shared subject and no concat: promote each clip with `keep_output` and cut them together with [assemble-and-score.json](../assemble-and-score.json) as a separate job |
| [music-video.json](music-video.json) | A music video cut to a generated song, one `shots` list driving both `for_each` groups: `slice_audio` deals each entry its frame-exact piece, the shot lip-syncs to it, and `pair_audio` lays the unbroken track over the finished edit, cut to the length of the edit by `fit: "video"` so the soundtrack follows the list rather than a constant. An entry is `name`, `prompt`, `start_frame`, `num_frames` (on H3's `17n + 5` grid, 124 to 345, never snapped), `lead_frames` and `cut_frames`: the shot renders `num_frames` from the song sliced `lead_frames` early, and a `trim` step (`trim_video`) keeps `cut_frames` after the lead, so the video is the sum of the `cut_frames`. `song` defaults to the song written; `asset:...` uses an existing one |
| [music-video-cuts.json](music-video-cuts.json) | Plans a music video's cuts without generating anything: `transcribe_audio` times the song's lines, `analyze_beats` finds its beats, and `plan_cuts` aligns the song's own `lyrics` to them and answers a `shots` list of `start_frame`, `num_frames`, `lead_frames`, `cut_frames`, lyric and kind (on H3's grid, with a `lead_s` run-up, default 0.5 s) and `render_frames` to quote the cost from. Write a prompt per shot, drop `lyric` and `kind`, and render the list with `music-video.json` |

**music-video-cuts without Whisper.** When Whisper can't time the words (a non-English verse, a hallucinated transcript, wordless vocals or a vocalise), replace the `transcribe` step with an `analyze_phrases` step on the vocal stem, which times sung phrases from voiced energy alone. `plan` keeps `"transcript": "previous_result:transcribe"`; pass `lyrics` with one line per sung phrase (left null, each shot has `lyric: null`):

```json
{
    "name": "transcribe",
    "task": {
        "command": "analyze_phrases",
        "arguments": {
            "audio": "previous_result:stems.vocals"
        }
    },
    "result": {
        "content_type": "application/json",
        "subfolder": "intermediate"
    }
}
```

Lyric lines map onto phrases one to one when the counts match. When they differ, `plan_cuts` warns with both counts and spreads the lines evenly across the phrases: raise `analyze_phrases`' `min_gap_seconds` when there are more phrases than lines, lower it when fewer. A legato or reverberant verse can fuse its lines into one phrase that no `min_gap_seconds` splits; there `floor_db` is the knob (less negative, e.g. `-30`), but check the phrases by ear before trusting a one-to-one pairing: a raised floor can make the counts match on wrong boundaries. With matched counts, `plan_cuts` also warns when a paired phrase is under 1/4 or over 4x the median length. The template's default chain is unchanged (Whisper first).

## Field notes from a 24-shot musical

A 24-shot Ref2VA short with a Music3 song surfaced six prompting habits, each
caught only by a human watching the render (2026-09-25/26 field report,
issue #484):

- **Crowd actions have to fit what the crowd holds.** "The crowd claps while
  holding candles" rendered three-handed people - a prop and an action that
  conflict are resolved by adding a limb, not by dropping the prop. State an
  action the held prop allows.
- **A direction needs a landmark in the frame.** "The town marches up to the
  house" put the house behind the camera and read as the crowd walking
  toward the viewer. A side tracking shot naming the landmark at the top of
  frame, in the direction of travel, is what held.
- **Two people in one frame can lip-sync the wrong one.** It appears to
  follow whichever vocal register opens the line first: a chorus opening on
  a high ensemble shout before a tenor solo lip-synced onto the female lead
  standing beside him. Three things that held together: spell the sung
  lyric itself in `<d>` tags; credit a shouted attack to the crowd rather
  than leaving it unattributed; frame the singer face-on at medium
  close-up.
- **Crowds skew young without an age note.** An Encanto-style "townspeople"
  prompt rendered mostly children. State the crowd's age range explicitly.
- **A three-reference shot can open on the reference itself.** About 1 in
  25 opened on ~1.5 seconds of the reference portraits' own cream backdrop
  before cutting to the generated scene. Stating in `subject_definitions`
  that "the portrait's backdrop, pose and framing are not reused" reduced
  but did not eliminate it - check a shot's first frames before trusting it;
  an `analyze_shots` probe step for automating that check is #487.
- **1344x768 is available to Ref2VA, not only to the FL2VA 768p template.**
  The Ref2VA turbo LoRA's own schedule (shift 12/3) is trained at 960x544,
  but 960x544 and 1344x768 are both legal canvases under H3's 768-pixel
  short edge / 768x1344 ceiling (above), and running Ref2VA at 1344x768
  turned smeared crowd faces crisp in the field report (175 frames, two
  image references, ~31 minutes on a 3090 - not a measured `cost` entry,
  one data point). It is a genuine trade-off, not a free upgrade: VAE decode
  memory scales with `width * height * num_frames` regardless of which
  transformer partition is denoising, so the same ceiling that OOM'd
  `video-with-audio-768p` at 1344x768x345 (above) applies to a Ref2VA shot
  at that canvas - frame count is where to give ground first, well before
  345. A reference costs VRAM too - about 1 GB each, folded into
  `reference-to-video.json`'s `vram_estimate` as `gb_per_reference` - so
  dropping one buys roughly as much headroom as cutting a band of frames
  (~34, two steps of the `17n+5` grid) at this canvas: at 1344x768 the
  `17n+5` ceiling on 24 GB runs 243 frames at one reference, 209 at two, 175
  at three, 141 at four. `validate_workflow` projects every shot of a
  `for_each` list this way and names the largest one over budget, at that
  shot's entry, so the refusal says which shot to cut.

Item 7 of the field report - Music3 ignoring a per-section singer
assignment - is a tool gap, not a prompting habit; see #485.
