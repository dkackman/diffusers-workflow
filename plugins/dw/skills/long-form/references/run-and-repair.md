# Running a long take, and repairing one segment

Part of the `long-form` skill. Sources: `bench/records/check.md`,
`bench/records/repair.md`, `bench/records/noise-floor.md` (*Chain check
thresholds*), `bench/records/words.md`, `bench/records/narrated.md`, and `docs/WORKFLOW_GUIDE.md`, *Checking each segment*
(`get_guide("workflows", section="Checking each segment")`).

## The per-segment check

Pass the check as arguments to `templates/minimax/chained-segments`:

```json
{ "check": true, "retries": 1 }
```

Each segment is measured before it is kept (segment 1 for `audio_dbfs` and
`words` only):

| Measure | Against | On failure |
| --- | --- | --- |
| `jump_ratio` (ceiling 4) | the seam's frame step | re-roll |
| `look_ratio` (ceiling 5.5) | the seam's colour step | re-roll |
| `cut_ratio` (ceiling 3.5) | a cut inside the segment, which the seam windows miss | re-roll |
| `audio_dbfs` (floor -70 dBFS) | the segment's own generated audio level, segment 1 included; held audio is skipped | re-roll |
| `texture_ratio` (ceiling 2) | segment 1's fine texture, doubled or halved | warn-only, no re-roll |
| `words` (`words_similarity_min`, default `null` = off; 0.8 when set) | the segment's line (`lines`, else its prompt's `<d>`), against its kept audio transcribed by Whisper on CPU; segment 1 included | re-roll |

- **Why `cut_ratio` exists.** The seam measures caught 1 of 3 broken renders,
  the one whose break sat at the seam. A cut 26 frames past the seam passed.
  Good segments read at most 2.98 on `cut_ratio`, and the harbour cut read
  4.16 (`check.md`).
- **Why texture is warn-only.** Texture drift is in the carry. A re-roll
  renders from the same carry and inherits it, so at `retries: 1` it only
  doubles the cost (ruling R38). A texture warning late in a static take is
  the 30 s cut rule talking: cut the scene into shots, or render it as
  `shot: static_long`.
- **No false positives.** Jump and look gave none on 22 good seams. The
  highest reads were about half the ceilings (`check.md`).
- **Turning on the check costs nothing extra.** With `retries: 0` the take
  reproduced the unchecked runs to the third decimal.
- **A cut asked for inside a segment.** Pass
  `"check": {"cut_ratio_max": null}`, or the segment fails `cut_ratio` and
  re-rolls.
- **When every attempt fails,** the chain keeps the attempt with the fewest
  failed measures and finishes. Its shot records `check_failed`, and the job
  carries a `chain_check_failed` warning.
- **A silent segment.** Dropout segments read -88 dBFS and the quietest real
  one -57, so the `audio_dbfs_min` floor of -70 sits between. A kept segment
  still under it carries a `chain_segment_silent` warning (segment, level,
  floor), with `check` on or off. Turn `check` on with `retries` to re-roll
  it, or set `"audio_dbfs_min": null` when the silence is intended. The
  re-roll draws fresh noise but is not guaranteed to bring sound back: on the
  S5 repro on mini-ai both seeds read about -89 dBFS and the re-roll cost
  about 3 minutes. A segment still silent after it is reported by
  `chain_segment_silent` and by its shot's `check_failed`.
- **The words check, for a dialogue chain.** It is off by default:
  `bench/records/words.md` found no clean separation of the takes Don kept
  from the ones he re-rendered. Turn it on with an object:

  ```json
  { "check": { "words_similarity_min": 0.8 }, "retries": 1,
    "lines": ["We the people of the United States,",
              "in order to form a more perfect union,"] }
  ```

  0.8 (`chain_check.WORDS_SIMILARITY_MIN`) passed every good take seen and
  catches only gross failures: a wrong, missing or garbled line. It does
  not catch one word dropped at a segment's head, which is what Don's bad
  takes shared (similarities 0.94-0.96, above two good takes at 0.90). A segment
  also fails, at any similarity, on `line_clipped_at_end`,
  `transcript_loop`, `tag_spoken` or `unscripted_speech`. When a keeper's
  `unscripted_speech` is off-mouth babble (listen first), mute it instead:
  `check-script` on that shot alone, then `templates/mute-region` on its
  clip with the finding's `at.regions` (`minimax-h3`'s
  `references/watching-a-run.md`, *Babble off-mouth*).
  - **The line.** `lines` holds one string per segment, exactly as many as
    there are segments; unlike `prompts`, the last is not repeated. Without
    `lines`, segment k's line is the `<d>` dialogue of its prompt. A segment
    with no line (no `<d>`, or `""`) records `words: null` and is never
    re-rolled for it.
  - **The seam.** The guide's carried words are already cut by the head
    trim. A partial word from the previous line at the head of the kept
    span is dropped before scoring (`seam_head_dropped`); an invented word
    counts.
  - **When it fails.** The `chain_check_failed` warning carries `heard`,
    `similarity` and `findings` for the kept attempt (the higher
    similarity, among words-only failures). With
    `every_attempt_failed: true`, every seed spoke the line wrong, so the
    cause may be in the carry, which a fresh seed inherits: repair that
    segment with `repair-segment` (below) rather than raise `retries`.
    That needs `keep_segments: true` and a segment from 2 to N; segment 1
    can't be repaired in place, so re-render the take or split the line
    differently across `prompts`.
  - **`line_clipped_at_head`** in the findings means the line opened inside
    the guide's head trim, so its first words were cut from the take. A
    fresh seed starts the line at the same place: move the line later in
    the prompt rather than re-rolling (#1300).
  - **`line_opening_missing`** on a passed segment means its audio opens
    past the line's first words (`missing` names them): it re-rolls while
    `retries` remain, and warns when every attempt has it (#1308).
  - **Cost.** One Whisper pass on CPU per attempt, about 1.3 s for an 8 s
    segment on lem once loaded (`words.md`), counted in `plan.estimate`.
    No VRAM is added beside H3.
- **Cost.** The quote is the worst case: N(1 + `retries`) segment renders
  for a checked chain that generates its audio (floor on, no `match_audio`,
  no step `hold_audio`; a guide chain carrying its audio counts), else
  1 + (N - 1)(1 + `retries`).

## Repair one segment in place

`templates/minimax/repair-segment` re-renders segment k between k-1 and
k+1, and splices it into the take. It repairs the last segment with the
head guide only (k-1's frames, nothing after), and refuses segment 1.

1. Run the chain with `keep_segments: true`. Without it there are no
   segment files to repair from.
2. Pass `chain_take` (an `output:` reference to the take), `segment` (k,
   from 2 to N), that segment's own prompt, and the chain's settings:
   the canvas, steps, LoRA and `weights_dtype`. For a static chain, also
   pass `latent_anchor`, an `output:` reference to segment 1's file, and
   `latent_anchor_strength` 0.25. For a contrast take (`narrated-take`'s
   `shot: dialogue`), pass `latent_anchor` (segment 1's file),
   `latent_anchor_mode: contrast` and `latent_anchor_strength` 0.7, or the
   repaired segment renders unanchored and its face sharpens against its
   neighbours.
3. Check that the two new seams are as good as the chain's own, with
   `assess_output(probe="analyze_seams")`.

**Measured** (`repair.md`): the S3 repair took 8.1 min on a 3090. Both new
seams tied or beat the chain's own seams, and nothing outside the span
moved. Peak VRAM was 18.92 GiB, under the template's 19.95 GiB estimate.

**A break that spilled into the next segment cannot be repaired.** Segment
k's broken tail became segment k+1's guide, so k+1 opens broken too. The
repair has to end on k+1's frames, so it re-enters the break. Repairing k
and k+1 together is not built. Re-run the take from segment k instead, or
cut at the seam. This is why the check, with `cut_ratio`, has to catch the
break at segment k.

A repaired take cannot be repaired again. Repair the original take, or
re-render it.

## A chain that died at segment k

Both chain templates write each finished segment beside the take as it
runs. A chain that fails at segment k leaves segments 1..k-1 on disk, and
the job's `chain_resume_hint` warning quotes the first file's `output:`
reference.

1. Rerun the same template with the same settings, and pass that
   reference as `resume_from`. Only segments k..N render, and the estimate
   prices only those.
2. A kept file whose frame count does not match the plan is refused,
   naming the segment. Changing `num_frames`, `guide_frames` or the length
   is a new take, not a resume.
3. Read the `chain_resumed` warning. On a guide chain the first resumed
   seam carries the decoded audio, so check that seam with
   `assess_output(probe="analyze_seams")`. The kept seams get a short
   declick fade, not `crossfade_ms`, because the blend material is gone.
4. A fan-out (three keyframes, three takes) resumes each take from its
   own files. A take with none left renders in full, and its
   `chain_resumed` warning says `kept: 0`.

Unmeasured: no bench record covers a resumed take yet.

## The repair ladder

1. Re-roll the segment (the check does this during the run).
2. Repair it in place (`repair-segment`). A words failure on every attempt
   (`every_attempt_failed`) skips straight here.
3. Make the seam a cut: the shot list's `join: cut`, rendered fresh
   (`script-to-video`, `references/joins.md` there).

## A narrated take: narration, probe, judge, continue

A speaking subject held to a narration is `templates/minimax/narrated-take`,
measured in `bench/records/narrated.md` (12 segments, about 86 s, tier `best`,
seed 1; about 18-19 min per segment on dialogue and walk_keyframed; standing took 282 min for 12 segments (about 23.5, with two re-rolls), on an RTX 3090).

1. **Narration.** `templates/narration-retime` makes the held track. Its
   `num_frames` and `guide_frames` must equal the take's (192 and 22), or
   the segment boundaries land in the wrong places. Listen to it with
   `get_output_audio` before spending GPU time on picture.
2. **Probe.** Validate the take with `stop_after` set to 4 segments or
   fewer (about 30 s), for `shot: dialogue` and `shot: standing` alike.
   `validate_workflow` gives this template no estimate (`basis: unknown`), so
   quote about 2.6 GPU-minutes per second of video. Both presets hold 30 s or less
   between resets, a cut or a turn-away, so length does not choose between
   them: a passage longer than about 30 s is passages joined as cuts, or a
   walk, never one longer take. `dialogue` (the default, the contrast
   anchor at 0.7; without the anchor it is `shot: dialogue_unanchored`,
   which is also how a take started before #1886 is resumed: `levers.md`,
   *Narrated take levers*) is the speaker in motion; `standing` is the speaker held in one place
   (each segment eases back to the opening frame). Its `face_drop` stayed
   low over a measured 85 s take (`bench/records/narrated.md`), but that is
   a measurement, not a take length to offer: a locked-off face still
   creeps in sharpness and showed a grid by 43 s (`levers.md`, *The
   stationary finding*; *Locked-off speaker*). `walk_keyframed` pans the backdrop on a lateral camera arc (she stands; no walk, by Don's eye), and needs one hand-built
   keyframe per segment, each with an open, mid-word mouth.
3. **Judge.** Read each shot's `face_drop`, which is recorded and never
   failed. It is the face's drift from segment 1: unanchored, `dialogue`
   read 0.003-0.057 to 30 s, then 0.146 at 36 s, where an eye first calls
   the face etched (with the contrast anchor it ended 86 s at 0.199 and
   0.187, *Anchor v2 arm 1*);
   `standing` measured within 0.015 over an 85 s bench take (seed 1; on seed 1362 within 0.027 over 65.6 s, `bench/records/drill.md`), yet its face crept all the same, so a low reading never stretches a take past about 30 s; `walk_keyframed` stayed at or under
   0.041 on two seeds. A rising `face_drop` is the face, so the tool is
   `get_output_frames(at=...)` late in the take; seams are
   `assess_output(probe="analyze_seams")`. Lip sync is judged by eye
   (`measure_lip_sync` is a coarse take-level indicator, not a segment check).
4. **Continue.** Run again with `resume_from` set to the `output:` reference
   of the probe's last kept segment and `stop_after` cleared to `null`. Only
   the segments after it render. The whole take still stays within 4
   segments (about 30 s): a longer passage is the next take after a cut.
5. **Repair.** One bad segment is re-rendered in place with
   `templates/minimax/repair-segment` (the take keeps its segments). On a
   `dialogue` take, pass the contrast anchor as *Repair one segment in
   place* says: `latent_anchor_mode: contrast`, strength 0.7. A face
   that drifted on its own is not repaired this way:
   `templates/minimax/face-repair` had no reference to aim at and was dropped.
   `templates/minimax/face-repair-ref` aims at a cast picture, but it was
   passed only on small, far faces and is untested on a drifted one.

### Longer than one take: passages joined as cuts

A piece longer than one clean take is passages joined as cuts, one narrated
take each, all held to one narration track. Run end to end once
(`bench/records/drill.md`, *Cold drill attempt 2*): 106.6 s from two `standing`
passages (41.0 s and 65.6 s, `face_drop` at most 0.027) and one cut, within 4 ms
of the narration, 0.75 s below -50 dBFS at the cut. It cost about 2.6 GPU-minutes
per second of video on one RTX 3090 (4.6 h); `validate_workflow` gives this
template no estimate, so quote that figure. Run the first passage and judge it
before queueing the rest. `templates/minimax/chained-segments` with a voice H3
invents per passage is **not** this recipe: nothing ties the passages' voices
together, and the cold drill that took that path left silence holes at 5 of
its 6 cuts (`bench/records/drill.md`, *Cold drill: the Gettysburg Address*).

1. **One narration for the whole script.** Both templates are in the
   catalog: `get_workflow("templates/narration-long")` and
   `get_workflow("templates/narration-retime")` (both list under
   `list_workflows(shape="audio")`). A user with no voice clip is not a
   blocker. Make the reference first: speak a 5-10 s line with
   `templates/generate-speech` (`model_name`
   `Edge0/Audio8-TTS-Realistic-0.6b`), `keep_output` it, and pass it as
   `reference_audio` with its exact words as `reference_text`. Speak the
   script once with `templates/narration-long` from that one reference, then
   retime it once with `templates/narration-retime`. One track gives one
   voice, one room tone and one level across every cut; a narration made per
   passage gives none of those.
2. **Passages.** Use `shot: standing` for a monologue to camera, and
   `shot: dialogue` (the contrast anchor) only for a passage of 30 s or
   less. Split the script at
   paragraph or section breaks so each passage fits its preset. At the
   retimed pace (about 126 words a minute, `bench/records/narrated.md`) that
   is about 60 words (about 30 s) for either preset. `shot: standing` holds
   `face_drop` to about 85 s, but a locked-off face creeps in sharpness more
   plainly than a walking one (x0.61-0.65 against x0.82 over a 43 s take) and Don saw
   grid-like distortion by the end (`bench/records/narrated.md`, *Locked-off
   speaker*): never promise one locked-off take past about 30 s. The drill's
   41.0 s and 65.6 s passages predate that finding. Cut
   the retimed track at those section-break pauses with `slice_audio`
   (`start_seconds`/`duration_seconds`, the cut in the middle of the pause;
   the retime report's `words` give the times), and `keep_output` each slice.
   A slice's segment boundaries restart at its cut, so its
   `mid_word_boundaries` are not the whole track's: they stay advisory.
3. **Takes.** Run one `templates/minimax/narrated-take` per passage: that
   passage's slice as `narration`, that passage's text as `script`, and **a
   different still or angle** for each. A cut to the same still reads as a
   reset, and so does one the same size: Klein's "one size closer" returned
   the same face width (363 px), and that cut read as an abrupt zoom
   (*Locked-off speaker*). Measure the new still's face width against the
   take's before running it. Make the second angle from the first still:
   `templates/image-edit`
   with the new framing as its instruction, or the same FLUX 3 Klein portrait
   prompt on the same seed with only the framing changed (closer, wider, or
   turned). On a CUDA host with about 70 GB of host RAM, the
   `minimax-h3-image` skill's `templates/minimax-h3-image/multi-reference`
   is a third route, the first still as `<Picture 1>` and the new framing
   in the prompt; it is not measured at a cut. Probe passage 1 first, as above.
   **Make each later passage's still from the take before it.** A take's
   face ripens as H3 runs, and the next take opens as smooth as its still,
   so a fresh still drops the face's detail at the cut: the #1311 keeper's
   face lost 77% of its sharpness there. Render passage A, then pull the
   sharpest face in A's last 2 s with a `get_frame` task (`video`,
   `frame_index`; compare the candidates with `get_output_frames`), run it
   through `templates/flux3/image-edit` with the new angle as `instruction`
   and the take's seed, and pass the result as passage B's `image`. Measured
   at the keeper's cut, this kept 86% of A's end sharpness and the closest
   identity across the cut. Sharpening a fresh still with `sharpen` kept
   39%, and sharpening B's opening at the join reads as a filter, so use
   neither (`bench/records/narrated.md`, *Cut probe at the #1311 keeper's
   41.0 s cut*). Only B's opening segment was measured from such a still:
   whether B's later segments etch from the sharper start is not. Judge
   B's last segment with `get_output_frames` before calling the passage
   done.
4. **Join.** Author a one-step `concat_videos` workflow: the takes as
   `output:` refs in order, `trim_frames: 0` (a hard cut), `match_levels:
   "lufs"` (off by default), `fps: 24`. Every take must be the same frame
   size. **After the join, judge the cut before calling the piece done:**
   `assess_output(probe="analyze_seams")` on it, `get_output_frames(seams=...)`
   at the passage cuts, and `get_output_audio` (`start`, `duration`) across
   each cut, listening for a hole of silence or a step in level. Then
   `export_timeline` (below) if an editor is wanted.

### A narrated walk: chains joined by a turn-away reset

A speaker who can walk gets a hidden cut instead: anchored chains of 30 s or
less, and between each pair a `templates/minimax/turn-away-reset` that turns
her away from the camera and back onto a new still. Measured once, as
`bench/records/narrated.md`, *Turn-away walk v11* (47.58 s, seed 1166): she
read the same across the reset (landing SFace 0.963, re-entry 0.883 and
0.844), no gibberish and no silent lips by Don's eye; he heard the background
sound change during the turn and saw the background reset slightly. Run it in
this order:

1. **Narration.** One `templates/narration-retime` track for the whole
   script, as in *Passages* above. Slice it with `slice_audio` at a pause
   near each 30 s mark: one slice per chain. The narration pauses for the
   reset (about 10.3 s each), so the piece runs that much longer than the
   track.
2. **Chain.** `templates/minimax/narrated-take`, `shot: dialogue` (the
   contrast anchor), on the first slice, `keep_segments: true`, no more than
   4 segments (`stop_after` 4 on a longer slice). Judge it as above.
3. **Its last segment.** The chain's last kept segment file, as an
   `output:` reference (the `get_job` listing names it).
4. **The landing still.** `templates/flux3/image-edit` of the speaker still:
   the same person, place, light and framing, a few steps further on, facing
   camera, mouth closed. Check it with `get_output_image` before any video:
   the measured edit kept identity (SFace 0.927) and face size (355 px
   against 362) but came back a little warmer (saturation 73.2 against
   64.8), and that read as a look step of 1.03 at the re-entry.
5. **The reset.** `templates/minimax/turn-away-reset`: `segment` the last
   segment, `landing_still` the still, `reference` the speaker still
   (about 25 min on a 3090). Read `landing_identity`, and look at the turn
   with `get_output_frames`: a turn can come back as an orbit around her;
   re-render it on the next `seed`.
6. **The next chain** opens from the landing still: `narrated-take` again,
   `image` the still, `narration` the next slice. Repeat 3-6 per 30 s.
7. **Join.** Level each chain to -16 LUFS (`normalize_audio`, then
   `pair_audio` back onto its frames); the reset is already at its
   `reset_lufs`, -31. One `concat_videos` call: `videos` [chain, reset,
   chain, ...], `trim_frames: 0`, `match_levels: null` (off: `"lufs"` would
   lift the reset's bed to speech level), `fps: 24`. Judge the joins with
   `get_output_frames(seams=...)` and listen across each reset with
   `get_output_audio`.

## Finish the cut in one job

Cut, score, grade and grain in one workflow: a `workflow` step composes
`templates/assemble-and-score` by its catalog name, and the grade runs on
what it returns. Name the template, don't copy its steps into yours: a copy
stops tracking the original, so a later fix to the template never reaches
it. The palette and grain values are one grade's entry from
`cinematography/references/grades.md` (here `teal-orange`).

A title or chapter card is `text_card` at the cut's width and height, then
`stills_to_video`. A title or lower third over the footage is `text_overlay`
on the clip or the finished cut, timed with `start_seconds`, `end_seconds` and
`fade_seconds`. Captions are one `text_overlay` on the finished cut, its
`captions` a list of `{text, start, end}` in seconds or a whole
`transcribe_audio` result with `timestamps`. Read the transcript first, and pass
a corrected list when the words matter.

```json
{
    "id": "finished-cut",
    "variables": {
        "shots": ["asset:shot_1.mp4", "asset:shot_2.mp4", "asset:shot_3.mp4"],
        "score": "asset:score.wav",
        "total_frames": 360,
        "score_start_frame": 0,
        "look": ["#06222b", "#16505a", "#6f8a86", "#d49a5e", "#ffdcae"]
    },
    "steps": [
        {
            "name": "cut",
            "workflow": {
                "path": "templates/assemble-and-score",
                "arguments": {
                    "shots": "variable:shots",
                    "score": "variable:score",
                    "total_frames": "variable:total_frames",
                    "score_start_frame": "variable:score_start_frame",
                    "match_levels": "lufs"
                }
            },
            "result": {"content_type": "video/mp4", "subfolder": "intermediate"}
        },
        {
            "name": "graded",
            "task": {
                "command": "apply_lut",
                "arguments": {"media": "previous_result:cut", "palette": "variable:look", "strength": 0.5}
            }
        },
        {
            "name": "grain",
            "task": {
                "command": "film_grain",
                "arguments": {"media": "previous_result:graded", "amount": 0.03, "size": 1.0, "chroma": 0.0}
            },
            "result": {"content_type": "video/mp4", "subfolder": "final"}
        }
    ]
}
```

- `cut` is the scored, ungraded cut, kept in `intermediate`: try a second
  grade on it (`output:` it into the `graded-clip` recipe in
  `cinematography/references/grades.md`) without cutting again.
- `total_frames` is the sum of the frames each `shots` entry keeps (an
  entry's `num_frames`, else its clip's length from `start_frame`).
  Retiming an entry re-runs only its trim and the joins, never a
  generation; give entries a `name` so a reorder keeps each trim cached.
  `score_start_frame`
  places the score under the cut: `audio.md`, *Placing the score on a
  beat*, says how to pick it.
- Any other `assemble-and-score` variable goes in `cut`'s `arguments`
  (`target_lufs`, `world_fade_out_ms`, `fps`); `validate_workflow` warns
  about a name the template doesn't declare. A room-tone bed is one too:
  a `find_loop_bed` pick's `bed_start_seconds`/`bed_seconds`/`bed_gain`, or,
  when no shot has room tone, a generated `bed_audio` with `bed_dbfs: -50`
  and `bed_gain: 1.0` (`audio.md`, *A generated bed when no shot has room
  tone*). Listen to a pick first: a window holding speech brings the hole
  back, its words looped under every gap. Don't hand-build the bed in the finish workflow.
- `apply_lut` and `film_grain` keep the cut's size, frame rate, frame
  count, mixed audio and shot map, so `grain`'s file exports with one clip
  per shot.
- `validate_workflow` it first: free, and it refuses a bad palette entry
  by name.
- Export is a second job, not a fourth step (below): `export_timeline`
  with `video` as an `output:` reference to `grain`'s file in `final`.

## Cut, then layer sounds, in one job

Sounds that belong to a moment of the film rather than to one shot - a door
slam on a cut, a voice line across two shots, a sting - go on after the join,
where their seconds are the film's. `templates/layer-sounds` places them, and
composed after `templates/assemble-and-score` it takes the cut from memory, so
the picture is encoded once for the finished film.

```json
{
    "id": "cut-then-layer",
    "variables": {
        "shots": ["asset:shot_1.mp4", "asset:shot_2.mp4", "asset:shot_3.mp4"],
        "score": "asset:score.wav",
        "fps": 24,
        "total_frames": 360,
        "layers": [
            {"name": "door", "audio": "asset:door_slam.wav", "at_seconds": 4.2},
            {"name": "line", "audio": "asset:line.wav", "at_seconds": 9.0, "gain": 0.8}
        ]
    },
    "steps": [
        {
            "name": "cut",
            "workflow": {
                "path": "templates/assemble-and-score",
                "arguments": {
                    "shots": "variable:shots",
                    "score": "variable:score",
                    "fps": "variable:fps",
                    "total_frames": "variable:total_frames"
                }
            },
            "result": {"content_type": "video/mp4", "subfolder": "intermediate"}
        },
        {
            "name": "layered",
            "workflow": {
                "path": "templates/layer-sounds",
                "arguments": {
                    "clip": "previous_result:cut",
                    "layers": "variable:layers"
                }
            },
            "result": {"content_type": "video/mp4", "subfolder": "final"}
        }
    ]
}
```

- `cut` is kept in `intermediate`, without the sounds. Running this job again
  to move one sound rebuilds the cut too, so try placements with
  `templates/layer-sounds` alone on that file.
- `at_seconds` counts from the film's first frame: a shot's start in the cut
  is the sum of the frames before it, over `fps`.
- An entry's `name` labels its steps, so a warning or a refusal says which
  sound it means.
- The film keeps its length and shot map. A sound that runs past the end is
  trimmed, with a `mix_offset_past_end` warning.
- An ending goes here, not on the cut: `end_fade_frames` with `fade_color`
  for the picture, `end_fade_ms` for the finished mix, sounds included.
- To add sounds to a film that is already saved, run `templates/layer-sounds`
  by itself with `clip` an `output:` reference; that is a second encode of the
  picture.

## Export the cut for an editor

The `export_timeline` task writes a joined video, with its recorded shots,
as an OpenTimelineIO `.otioz` bundle. DaVinci Resolve 18.5+ imports it with
one clip per shot. Rates are exact rationals: 23.976 is written as
24000/1001.

**Run it as a second job.** The bundle carries the video file itself, so
`video` and `sources` take a stored file (`output:`, `asset:` or a path).
`previous_result:` is refused at validation, even when that step saved its
result: it hands on the clip in memory. Assemble and grade in one job
(*Finish the cut in one job*, above), then run this step as its own workflow
with an `output:` reference to the file the first job saved.

```json
{ "task": { "command": "export_timeline",
            "arguments": { "video": "output:<identity>/latest/final/cut.mp4",
                           "name": "episode-1" } },
  "result": { "content_type": "application/x-otioz" } }
```

`sources` (one file per shot) points each clip at its own file instead of
the joined one. Checked in Resolve 21: the Mac App Store build is
sandboxed, so copy the bundle into `~/Movies/DaVinci Resolve/` before
File > Import > Timeline; from `~/Desktop` the import silently does nothing.

## Separate sounds for an editor

`export_timeline` writes one picture track and the finished mix. To rebalance
the score, the shots' own sound, the bed or a narration in DaVinci Resolve,
make one WAV per sound from a copy of `templates/assemble-and-score` and lay
them under the picture by hand. No model runs. Whether Resolve loads these
WAVs is **unconfirmed**: nobody has tried the import.

**1. Save a copy, used only to make the parts.** Read the template
(`get_workflow("templates/assemble-and-score")`), remove the top-level
`observed` block if the answer has one, set the `id` to
`assemble-and-score-parts`, make the changes in step 2 and save it under that
name (`save_workflow`). `observed` is this server's run history, not part of
the workflow, and a save that includes it is refused (`unknown property
"observed"`). The cut itself still runs from the original template, since a
copy stops tracking it.

**2. Add one `mix_audio` step per sound.** Set these defaults in the copy's
`variables` and append these steps to the end of its `steps`; change nothing
else. Each part takes the same inputs as the template's `mixed` step with
every other gain at 0, so it carries its sound at its mix level and every part
has the same length.

```json
{
    "variables": {
        "score_gain": 0.45,
        "world_gain": 1.8,
        "bed_gain": 0.5,
        "bed_start_seconds": 0.5,
        "bed_seconds": 1.5,
        "audio_bleed_gain_db": -0.5
    },
    "steps": [
        {
            "name": "part_score",
            "task": {
                "command": "mix_audio",
                "arguments": {
                    "audios": [
                        "previous_result:soundtrack_resampled",
                        "previous_result:world_faded",
                        "previous_result:bed"
                    ],
                    "gains": ["variable:score_gain", 0, 0],
                    "sample_rate": "variable:sample_rate"
                }
            },
            "result": {"content_type": "audio/wav", "subtype": "FLOAT", "subfolder": "final"}
        },
        {
            "name": "part_world",
            "task": {
                "command": "mix_audio",
                "arguments": {
                    "audios": [
                        "previous_result:soundtrack_resampled",
                        "previous_result:world_faded",
                        "previous_result:bed"
                    ],
                    "gains": [0, "variable:world_gain", 0],
                    "sample_rate": "variable:sample_rate"
                }
            },
            "result": {"content_type": "audio/wav", "subtype": "FLOAT", "subfolder": "final"}
        },
        {
            "name": "part_bed",
            "task": {
                "command": "mix_audio",
                "arguments": {
                    "audios": [
                        "previous_result:soundtrack_resampled",
                        "previous_result:world_faded",
                        "previous_result:bed"
                    ],
                    "gains": [0, 0, "variable:bed_gain"],
                    "sample_rate": "variable:sample_rate"
                }
            },
            "result": {"content_type": "audio/wav", "subtype": "FLOAT", "subfolder": "final"}
        }
    ]
}
```

- **Whole-number gains.** `1.0` can arrive over MCP as `1`. A saved copy then
  treats that variable as an integer and refuses 0.45. So give each default
  above the fractional value the cut used. Where the cut used a whole number
  (`score_gain` 1, `bed_gain` 0), leave the fractional default shown and pass
  the whole number when you run the copy.
- **Those defaults are not the template's**, so pass all six variables every
  time you run the copy. The template's own values are `score_gain` 1,
  `world_gain` 1.8, `bed_gain` 0, `bed_start_seconds` 0, `bed_seconds` 1 and
  `audio_bleed_gain_db` 0. Checked without them, the copy warns that
  `audio_bleed_gain_db` has no effect. That is harmless, and passing the cut's
  0 clears it.
- **A sound the cut doesn't have** still gets a file: with `bed_gain` 0,
  `part_bed` is silent and as long as the others. Leave it out of the edit.
- **Narration** is not in the template. It needs two variables, `narration`
  (an `asset:` or `output:` reference) and `narration_gain` (a fractional
  default, such as 0.9), and these two steps before `mixed`:

  ```json
  [
      {
          "name": "narration_fit",
          "task": {
              "command": "slice_audio",
              "arguments": {
                  "audio": "variable:narration",
                  "start_frame": 0,
                  "num_frames": "variable:total_frames",
                  "fps": "variable:fps"
              }
          }
      },
      {
          "name": "narration_resampled",
          "task": {
              "command": "resample_audio",
              "arguments": {
                  "audio": "previous_result:narration_fit",
                  "target_sample_rate": "variable:sample_rate"
              }
          }
      }
  ]
  ```

  Then add `previous_result:narration_resampled` as a fourth input to `mixed`
  (gain `variable:narration_gain`) and to every part (gain 0), and add a
  `part_narration` step whose only non-zero gain is `variable:narration_gain`.
  The narration starts on the film's first frame, and one shorter than the cut
  is padded with silence, with a warning. The original template's cut has no
  narration, so the film to use with these parts is the one the copy saves.

**3. Run the copy with the same arguments as the cut**, plus any of the six
above that the cut left at its default. `get_job` on the cut's job lists its
arguments. `total_frames` must be the cut's real length: a longer one makes the
parts longer than the film. The run saves the parts in `final`, beside its own
film.

**4. Read `gain_db`.** The template levels the finished mix after mixing, so
the parts don't have that gain. It is in the parts job's `normalize_audio`
event: `get_job_events(job_id, kinds=["log"])`. In Resolve it goes on the
master fader, not on each track. The parts added together, plus `gain_db`, are
the film's sound.

**5. Download the WAVs and lay them in Resolve.** `download_output` saves each
part, or open its gallery `url`. Import the picture (*Export the cut for an
editor*, above), mute its original soundtrack, and put each WAV on its own
audio track, starting at the film's first frame.

- **The parts are 32-bit float**, so a loud one can't clip. The job may warn
  that one peaks above full scale and leaves no headroom. That is expected:
  `gain_db` on the master fader brings the whole mix back under it. If an older
  server warns that a float part is already clipped, ignore it: that is true
  only of integer files such as `PCM_24`. If Resolve won't load them, set
  `"subtype": "PCM_24"` in each part's `result` and run again. That is safe
  only for a part that peaks below full scale: a louder one is clipped.
  `get_gallery_metadata` gives each float part's `peak_dbfs`; it must be
  under 0.
- **`limit: true` can't be reproduced with one fader**, because a limiter's
  gain moves. If the parts must add up to the film, run the cut with `limit`
  off.
- **Sounds added later with `templates/layer-sounds` aren't in the parts.** Lay
  their own files in the editor, at the same seconds.
- **A changed cut needs new parts.** Run the copy again with the new arguments.
