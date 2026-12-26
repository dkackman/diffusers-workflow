# Long audio: narration, music, beds and the audio pass

Part of the `long-form` skill. The templates' own descriptions are the
detail (`get_workflow(name)`). This file says which one fits which request.

## Narration longer than one take

Audio8-TTS holds about 95 s of reference, text and speech together (see
`templates/voice-clone`), but the limit that bites is shorter: a take over
about 40 s of speech loops, skips or stops early (`bench/records/audio.md`).
A longer narration is cut into takes at sentence boundaries and joined.

- **`templates/narration-long`** works from plain text in one call. It runs
  `split_takes` (37 s takes at 3.0 words a second by default, about 111
  words: the voice speaks about 3.0 words a second), then speaks
  each take under one `reference_audio`, `reference_text` and `seed`, and
  joins them. `gap_seconds` (0.3) of silence follows each take, and
  `crossfade_ms` (30) overlaps each join. Abbreviations and initials are not
  sentence ends.
- **`templates/split-takes`, then `templates/narration-from-takes`**: use
  this pair to see or edit the takes before speaking them. `split-takes`
  returns `{takes, count, words}`. Pass the edited list as `takes`. The list
  is a variable because the engine expands `for_each` before a run starts.
- **Check the speech.** After `narration-long`, run
  `templates/check-narration` on the narration with the same text; re-speak
  the takes it lists.
- **Listen at the joins.** The same seed does not make takes sound alike. If
  the voice drifts between takes, lower `max_seconds`. A join is also where a
  level step shows, so read `get_gallery_metadata`'s levels before relying on
  the file.
- **Consent.** Clone only a voice the user has the right to use. The
  templates have no default reference: `reference_audio` and
  `reference_text` are required.
- **No voice from the user? Make one.** Audio8-TTS speaks in its own voice
  when it is given no reference. Speak a 5-10 s line with
  `templates/generate-speech` (`model_name` `Edge0/Audio8-TTS-Realistic-0.6b`),
  keep it as an asset, and pass it with its exact text as the reference. A
  synthetic voice needs no one's consent. The bench made its narrator
  reference this way (`bench/workflows/narrator-reference-s6.json`). Do not
  speak the takes without a reference: the bench measured voice drift only
  for takes cloned from one reference, and nothing else ties the takes'
  voices together.
- The 0.3 s gap is a first guess, not a measured pause. Tune it by ear.
  The S6 bench round measured no voice drift between takes and join level
  steps inside the in-take spread. At the 37 s default, a 594-word text came
  back as 7 takes, 201-203 s, every word spoken on both seeds.

## Music longer than one Music 3 track

Music 3 is practical to about 300 s. **`templates/minimax/music-long`**
generates the piece as `sections`, each `{name, caption, lyrics, seconds,
audio_duration}`. Each section is trimmed, faded and crossfaded into the next
(`crossfade_ms` 1500). The joined piece is peak-normalized to -3 dBFS.

- Set `audio_duration` to 1.5 x `seconds`. The ceiling is not a target, and
  the engine does no arithmetic, so write both.
- **The lyric sets a section's length, both ways.** Music 3 ends a section
  when its lyric is sung, and one that runs past `seconds` is cut there. On
  the S6 bench (85 s sections of slow folk at 72 BPM, two draws each,
  `bench/records/audio.md`), a 4-line lyric of 24-27 words came back
  27-70 s, ending early. 48 and 62 words (8 and 10 lines) were sung whole
  inside 85 s on both draws. 67 and 71 words (10 lines each) lost their last
  lines on one draw of two. **Size a section at about 0.7 words a second of
  `seconds`**: 55-62 words, about 8 lines, for 85 s. Split a longer lyric
  into two sections, or give it more `seconds`. Validation warns
  `text_may_overrun` past 0.73 words a second (62 in 85 s); a `[tag]` is not
  a word. The rate was measured at 85 s, and a short section spends more of
  its time on an intro and an outro, so stay under it there.
- A section that still ends early is kept at its own length, so the joins
  stay music to music, and the run warns `joined_short` with the piece's
  real length against the one asked.
- **A section that runs long is cut at its quietest point** in the last
  `section_end_snap_seconds` (8, about two bars at 72 BPM) before `seconds`:
  in a song, usually a phrase gap or a bar break. What it held past the cut,
  sung lines included, is still lost, and the run warns
  `slice_dropped_loud_tail` with the seconds dropped. A 10-line verse ran to
  about the 128 s ceiling and lost its last three lines at 85 s. Put the
  lines that must be heard first, and write fewer lines for a long section.
- **Continuity between sections is not guaranteed.** Key, tempo,
  instrumentation and mix can change at a seam. Repeat the same style tags in
  every caption, describe the same band in each, and listen at the joins. A
  crossfade hides a change of sound, not a change of tempo.
- **Joins are not on the beat.** Music 3 takes no audio to continue from,
  and no task trims a section at a beat (`analyze_beats` only reports
  them), so each section is cut at a quiet point near its `seconds`, not
  on a beat, or at its own end. End each section's lyrics
  on a phrase end and let the crossfade cover the rest.
- The S6 bench round: four 85 s sections joined to 311-319 s with no
  silent hole, the outro a real ending. Five of six joins drop 7-9 dB into the next
  section's own intro, and key and tempo moved between sections.
- The caption format belongs to the `minimax-music3` skill.

## A bed under cut scenes

- **`templates/assemble-and-score`** cuts the shots and lays one score under
  them. A `shots` entry is a clip reference (kept whole) or
  `{"video": "asset:shot_1.mp4", "start_frame": 12, "num_frames": 48,
  "name": "b"}`: `start_frame` defaults to 0, `num_frames` to the clip's end,
  and a span past the clip is refused naming the entry. Set `total_frames` to
  the sum of the frames each entry keeps; nothing derives it, and
  `timeline_export` `sources` does not follow the trims. It mixes each shot's own sound beneath the score. Even the shots by
  loudness with `match_levels: lufs`; deliver at -16 LUFS with the
  template's `target_lufs: -16`, which its `balanced` step's
  `normalize_audio` applies. Room tone under the whole cut is the
  template's bed: copy a `find_loop_bed` pick's `start_seconds`,
  `duration_seconds` and `gain` into `bed_start_seconds`, `bed_seconds` and
  `bed_gain` (0, off, by default) rather than hand-building a
  `slice_audio` -> `loop_audio` -> `mix_audio` chain. Listen to the pick: a
  window holding speech brings the hole back, its words looped under every
  gap. `series-episodes` has the full procedure. To
  grade the scored cut in the same job, see `run-and-repair.md`, *Finish
  the cut in one job*.
- **Sounds at a moment of the finished film** (a door slam, a voice line
  across a cut, a sting): `templates/layer-sounds`, one `layers` entry per
  sound with its `at_seconds` and `gain`, in the same job as the cut or on a
  saved film. See `run-and-repair.md`, *Cut, then layer sounds, in one job*.
- **Placing the score on a beat.** `score_start_frame` is where in the
  score the cut begins, counted in frames at the template's `fps` (its
  `slice_audio` step reads it that way). To land the score's swell on a
  beat, read the score's `get_gallery_metadata(envelope=true)` with a small
  `interval_seconds` (for example 0.25) and take the bin where `rms_dbfs`
  peaks: bin `i` starts at `t_peak = i × interval_seconds` seconds. With
  the beat at frame `B` of the cut, set `score_start_frame = round(t_peak ×
  fps) − B`. If that comes out negative, the swell can't land that late:
  pick another beat, or a score whose peak comes later. Then check that the
  score runs at least `score_start_frame + total_frames` frames, or its
  tail is padded with silence (`slice_past_end`). A broad swell spans
  several bins: take the one where it crests, and narrow `interval_seconds`
  around it if two bins tie.
- **Room tone.** `find_loop_bed` picks the window of a recording worth
  looping, measured as it will sound looped. `loop_audio` then lays it under
  dialogue gaps. When it returns no candidates, see the next section.

### A generated bed when no shot has room tone

When `find_loop_bed` on the cut returns `candidates: []` (studio shots whose
gaps between lines sit near digital silence, so there is nothing to loop),
or `assess_output` reports `shot_dead_air` or `shot_bed_drop` on such a cut,
generate the bed and hand it to `assemble-and-score`. No workflow JSON is
needed: both are templates.

1. **Generate the tone.** Run `templates/text-to-sound-effect` with a
   `prompt` along the lines of `"quiet studio room tone, ventilation hum"`
   (name the room the shots are in), `negative_prompt: "music, speech"`, and
   `duration` 10-12 s, an even number of seconds so the loop has no lap
   pulse. A longer take is heard as a loop less: prefer the longest even
   take the scene tolerates, up to the template's 20 s ceiling (past 12 s
   the model warns it is outside its training length; listen to the take).
   Its level doesn't matter: the effect runs 7-25 dB hot, and the next
   step levels it.
2. **Lay it under the cut.** Rerun `templates/assemble-and-score` with the
   same shots and score, plus:
   - `bed_audio: "output:<job>/<file>.wav"`, the generated take (or
     `asset:<name>` after `keep_output`). This replaces the cut-slice bed,
     so `bed_slice` is elided and `bed_start_seconds`/`bed_seconds` are
     not used;
   - **`bed_dbfs: -50`**, the bed's level in dBFS RMS;
   - **`bed_gain: 1.0`**. `bed_gain` stays the mix multiplier (0, off, by
     default); with `bed_dbfs` set it must be 1.0 so the bed sits at the
     level `bed_dbfs` names.
3. **Check it.** `assess_output` on the new cut should no longer report
   `shot_dead_air` in the gaps, and the tone should sit well under the
   lines (30+ dB).

**Why -50 and not `find_loop_bed`'s -60.** `bed_dbfs` is the bed's level in
the mix, *before* the template's `balanced` step normalizes it. That
normalize moves every track together, so the bed's level against the
dialogue holds, but the film's floor lands lower than `bed_dbfs` by the
normalize's gain: 6-8 dB on a typical dialogue cut (`normalize_audio` logs
it). `shot_dead_air` reads the film against an absolute -65 dBFS floor per
50 ms window, and a bed's quietest windows sit a few dB under its mean. At
-60 those windows land under the floor; at -50 they clear it. **If
`shot_dead_air` still fires** on a hot cut (a normalize past 10 dB), raise
`bed_dbfs` to about -45.

With `limit: true` or `target_lufs` set, the bed rises with the whole mix.

**One shot, no cut.** A single finished shot whose voice has no room under
it (a held voice, or an H3 soundscape rendered near-silent) doesn't need
`assemble-and-score`: run `templates/room-bed` on it. It generates the bed
from a soundscape `prompt`, loops it to the clip with `loop_audio`, levels it
to `bed_dbfs` (-40 by default: -50 for a quiet interior, -30 for weather or a
street), mixes it under the clip's own audio at unity and muxes it back, so
the voice is untouched and the video is re-encoded once.
That is by design: it is part of the mix those steps act on.

## Voice across chain seams

A guide chain carries the previous segment's audio into the next
(`carry_audio`, on by default), so a line or a held voice runs through the
seam. Use `shot: dialogue` for a speaking subject. `last_frame` continuity
drops the voice carry, which is why the bench ran no `last_frame` arms on
the dialogue walk (ruling R28). Check the lines with
`templates/check-script`.

## Put a track under a picture: `pair_audio`

`pair_audio` muxes a video and an audio track into one file. Use it to lay a
narration or a `music-long` piece under a cut, or to put a soundtrack back
after a frames-only step (an upscale or an interpolation). Pass
`fit: "video"` to cut or pad the track to the picture's length. Without it, a
length mismatch is only a warning. When the video carries recorded shots,
their sample fields are measured again against the new track
(`docs/TASKS.md`, *pair_audio*).

## New sound for a finished picture: the H3 audio pass

An H3 step given `source_video`, with no mask and no `hold_audio`, generates
only the soundtrack (the soundscape, the music and the `<d>` lines) while
attending to the real picture. No video row is re-denoised. The step returns
the source's own frames at the source's own frame rate, under the new track.

- Run it without the turbo LoRA, on the dialogue schedule:
  `num_inference_steps` 12, `video_shift` 12, `audio_shift` 3. The turbo LoRA
  is what makes H3 voices sound digital (#984).
- `listen_scale` (1, 0.5 or 0.25) encodes the source smaller to make each
  step cheaper. The audio length and the returned picture stay the source's.
- Validation refuses refine arguments with it, a chained step, and
  `latents`.
- Run it from `templates/minimax/add-sound` (Don's listen passed it at
  `listen_scale` 1, 2026-11-06), which sets all of the above. The guide's
  *Audio over a finished picture* section has the step's rules.

This is the lever for replacing or adding a take's sound without redrawing
its picture: a silent LTX or chained take, or a take whose voice came out
wrong.

## Retime a narration

A narrated long take is spoken first and pictured after, so fit the speech to
the chain's frame grid before rendering. Run `templates/narration-retime` with
the joined narration as `narration`, the script as `script` (a blank line marks
a section), and the take's own `num_frames` and `guide_frames`. It sets each
pause by its punctuation (`comma_seconds`, `sentence_seconds`,
`section_seconds`), brings a word junction onto each segment boundary so no
boundary cuts through a word, and checks the result against the script. The
report's `mid_word_boundaries` is advisory: a few are fine, since the narration
is held and a cut inside a word is heard unbroken (it only splits that word
between two segments' lines); if many appear, raise `boundary_slack_seconds`.

For a piece of several narrated passages, make and retime **one** narration for
the whole script and cut it into passages with `slice_audio`, rather than a
narration per passage: one track keeps one voice, room tone and level across
the cuts, and `concat_videos`' `match_levels: "lufs"` evens what is left
(`run-and-repair.md`, *A narrated take*).
