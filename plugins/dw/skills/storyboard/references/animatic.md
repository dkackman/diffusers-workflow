# The animatic recipe

Part of the `storyboard` skill; step 4 says when to read this. An animatic
is boards held for a time with a voice and a music bed under them. It tests
the cut's pace and order for the price of a few seconds of CPU.

## 1. The boards

Boards at one size, kept with `keep_output(name, asset_name="boards/<scene>-NN")`
with no extension: the engine appends the kept file's own, and Klein writes
JPEG, so each is an `asset:boards/<scene>-NN.jpg`. A name ending in another
extension is refused. Without a size, a mixed-size set is refused by the
task, naming both sizes. Give the template `width` and `height` (both, even)
and every board is resized to it, so boards may stay at keyframe size: H3's
2688x1536 boards make a 1344x768 animatic. A board whose aspect is more than
1% off the size is refused, naming both; it is never cropped or stretched.

## 2. A scratch voice

`templates/generate-speech` speaks one line as a wav. Run it per line, or
once for a whole read; it is a scratch voice for timing, not the final
performance. Keep the wav as an asset.

A read longer than about 40 s of speech is a narration in takes under one
cloned voice: `long-form`'s `references/audio.md`, *Narration longer than
one take*, which also says how to make a reference voice when the user has
none. For a voice in step with the boards, pass one take per board (each at
most about 111 words, 37 s) to `templates/narration-from-takes`, and plan
each board's duration as its words / 3.0 s plus `gap_seconds` (the voice's
measured rate), then retime by ear in step 5.

## 3. A music bed

`templates/minimax/music` makes a track from a prompt and lyrics, by
`dw:minimax-music3`'s rules. Empty lyrics are refused by `validate_workflow`
(`lyrics` has a `min_length`): an instrumental is a tag-only body (`[intro]`, `[instrumental]`, `[outro]`, one
per line), and a bed past about 90 s is `templates/minimax/music-long`
sections (`long-form`'s `references/audio.md`). Make it at least
as long as the animatic: `animatic` trims a longer track and pads a shorter
one with silence, either way with a warning. To lay voice and bed together,
mix them first with `mix_audio` into one asset.

To place a scratch voice line on its board rather than at 0, give `mix_audio`
an `offsets` list in seconds, one per track: the bed at 0 and each line at the
sum of the `durations` before its board (a line on the third board of
`[2.0, 1.5, 3.0]` starts at 3.5). Run each line through `fade_audio`
(`fade_in_ms: 30`, `fade_out_ms: 30`) first so its edges don't click. A line
that runs past the bed's end warns `mix_offset_past_end`: make the bed longer
or move the line earlier.

```
{"name": "scratch", "task": {"command": "mix_audio", "arguments": {
  "audios": ["asset:audio/s1-bed.wav", "previous_result:line_3_faded"],
  "gains": [0.6, 1.0],
  "offsets": [0, 3.5]}}}
```

## 4. The animatic

Run `templates/animatic`:

```
validate_workflow(name="templates/animatic", arguments={
  "boards": ["asset:boards/s1-01.jpg", "asset:boards/s1-02.jpg", ...],
  "durations": [2.0, 1.5, 3.0],
  "soundtrack": "asset:audio/s1-scratch.wav",
  "fps": 24,
  "width": 1344, "height": 768})
```

`durations` is a list with one duration per board, in seconds, as long as
`boards`; repeat the number to hold every board alike. Each board gets
`max(1, round(duration * fps))` frames, at most 600 seconds and 36000 frames
in total. The limit that bites first is memory: all the frames held at once
must fit in 4 GiB (frames x width x height x 3 bytes), at the animatic's
size: `width`/`height` when given, else the boards' own. At 1344x768 and 24
fps that is about 57 s; 2688x1536 boards at their own size hold about 14 s, so
give keyframe-size boards a `width` and `height`. `validate_workflow` refuses an animatic of asset
boards past it, naming the `fps` that fits. A board holds still, so a long
animatic lowers `fps`: 4 fps holds 5 minutes at 1344x768. The
output's audio is the soundtrack trimmed or padded to the
clip's length. The template holds each board for the duration you give it and
lays the soundtrack under the whole clip from 0: it does not move a line to
its board. To have each line land on its board, measure the lines first and
work out both the durations and the voice track from them, as in section 5.
Read the finished clip with `get_output_frames`.

## 5. Timing lines to boards

When the boards carry dialogue, let the lines set the holds. Each board is
held for as long as its lines take to say, and each line is placed where its
board starts.

1. **One take per line.** Run `templates/generate-speech` once per line with
   `model_name: "suno/bark-small"` and one Bark `voice_preset` per speaker
   (`v2/en_speaker_0` for one, `v2/en_speaker_6` for the other). Keep each
   wav as `lines/<scene>-lN.wav`.
2. **Measure each line.** `get_gallery_metadata("asset:lines/s1-l1.wav",
   include_workflow=false)` returns `media.duration_seconds`. Use the
   measured length, never a guess from the word count.
3. **Hold each board.** A board's hold is the sum of its lines plus pads: a
   lead before the first line (0.3 s), a gap between lines on the same board
   (0.4 s), and a tail after the last (0.5 s). Round each hold up to a whole
   number of frames. At 24 fps a quarter second is 6 frames, so a hold
   rounded up to 0.25 s always starts the next board on a frame.
4. **Place each line.** Board k starts at the sum of the holds before it. A
   line's offset is its board's start, plus the lead, plus each earlier line
   on that board and a gap after each.
5. **Build the voice track: one `mix_audio` with `offsets`.** Run each line
   through `fade_audio` (`fade_in_ms: 30`, `fade_out_ms: 30`) first. This is
   the click guard: a line starting mid-bed otherwise clicks at its edges.
   Mix the bed under the lines in the same `mix_audio`, at offset 0 and a
   low gain. Then `normalize_audio` the sum, because mixed tracks can peak
   past full scale. Make the bed at least as long as the animatic.
6. **Run `templates/animatic`** with those `durations` and the same `width`
   and `height` as the boards (section 1).

Worked example (lem, workspace `animatic-lines-2083`): 3 boards and 4 lines
in 2 voices. Board 1 has lines 1 (A) and 2 (B), board 2 has line 3 (A), and
board 3 has line 4 (B). The measured lengths were 2.77, 2.00, 4.03 and
3.63 s.

| Board | Lines | Sum with pads | Hold | Starts at |
|---|---|---|---|---|
| 1 | 1, 2 | 0.3 + 2.77 + 0.4 + 2.00 + 0.5 = 5.97 | 6.0 | 0.0 |
| 2 | 3 | 0.3 + 4.03 + 0.5 = 4.83 | 5.0 | 6.0 |
| 3 | 4 | 0.3 + 3.63 + 0.5 = 4.43 | 4.5 | 11.0 |

The line offsets are 0.3, 0.3 + 2.77 + 0.4 = 3.47, 6.0 + 0.3 = 6.3 and
11.0 + 0.3 = 11.3. The voice track:

```json
{
  "id": "S1ScratchVoice",
  "description": "Scene 1 scratch voice: four lines placed on three boards, over the bed.",
  "steps": [
    {"name": "line_1", "task": {"command": "fade_audio", "arguments": {
      "audio": "asset:lines/s1-l1.wav", "fade_in_ms": 30, "fade_out_ms": 30}}},
    {"name": "line_2", "task": {"command": "fade_audio", "arguments": {
      "audio": "asset:lines/s1-l2.wav", "fade_in_ms": 30, "fade_out_ms": 30}}},
    {"name": "line_3", "task": {"command": "fade_audio", "arguments": {
      "audio": "asset:lines/s1-l3.wav", "fade_in_ms": 30, "fade_out_ms": 30}}},
    {"name": "line_4", "task": {"command": "fade_audio", "arguments": {
      "audio": "asset:lines/s1-l4.wav", "fade_in_ms": 30, "fade_out_ms": 30}}},
    {"name": "mix", "task": {"command": "mix_audio", "arguments": {
      "audios": ["asset:audio/s1-bed.wav", "previous_result:line_1",
                 "previous_result:line_2", "previous_result:line_3",
                 "previous_result:line_4"],
      "gains": [0.15, 0.7, 1.0, 0.7, 1.0],
      "offsets": [0, 0.3, 3.47, 6.3, 11.3]}}},
    {"name": "level", "task": {"command": "normalize_audio", "arguments": {
      "audio": "previous_result:mix", "peak_dbfs": -3}},
     "result": {"content_type": "audio/wav", "subfolder": "final"}}
  ]
}
```

Keep its output as `audio/s1-scratch.wav`. Then make the animatic. This run's
boards were uploaded with `upload_asset`, which files them under `uploads/`;
boards kept from Klein are `asset:boards/s1-01.jpg` and so on (section 1).

```
validate_workflow(name="templates/animatic", arguments={
  "boards": ["asset:uploads/boards/s1-01.png", "asset:uploads/boards/s1-02.png",
             "asset:uploads/boards/s1-03.png"],
  "durations": [6.0, 5.0, 4.5],
  "soundtrack": "asset:audio/s1-scratch.wav",
  "fps": 24, "width": 1344, "height": 768})
```

Check the result against the arithmetic; don't assume it matched:

- **Board starts:** read them back from the shot records in `get_job`'s
  manifest. Each `shots` entry has a `start_frame`, so the start is
  `start_frame / fps`: here 0, 144 and 264 frames, which is 0, 6.0 and
  11.0 s.
- **Line starts:** read them from the envelope.
  `get_gallery_metadata(<the animatic>, envelope=true, interval_seconds=0.1)`
  returns the level in 0.1 s bins, and each line should rise within a bin
  of its offset. `get_output_audio` lets you listen to the same thing.

If a line lands late, the fix is its offset or its board's hold, never both
by guesswork: re-measure, redo the sums, and re-run the mix and the
animatic. Each re-run takes seconds.

## 6. Iterate

Change a duration or swap a board and re-run. When the timing reads right,
the durations become each shot's `duration` in the shot document
(`script-to-video`'s `references/shot-document.md`).
