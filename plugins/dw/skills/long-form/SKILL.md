---
name: long-form
description: Pieces longer than one clip, as scenes, cuts or chains. Use when a dw MCP server is connected and the request is longer than one clip - a scene to block, a long take, a series, a music video, or music or narration longer than one generation. Splits it into scenes, picks per scene a single clip, cuts or a chain, sets the chain's shot preset and per-segment check, repairs one bad segment in place, joins long narration and music, and exports the cut for an editor.
---

# Long-form pieces on a dw server

This plans pieces longer than one clip, per piece, scene, seam and run.
The family skills (`minimax-h3`, `ltx-2.5`, `minimax-music3`) own their
templates' rules and prompt formats, and win. `script-to-video`, `storyboard`
and `series-episodes` own the shot list, boards and episode cut.

Each rule names its bench record (`bench/records/<name>.md` in the repo;
`get_guide` doesn't serve records). *community*
marks another user's report, not a dw measurement; *pending measurement*
has no verdict yet: quote no number.

## Before anything

This skill is written for dw `0.30.0-alpha.1`; `get_server_info`'s `plugin` says whether that is current.

1. `get_server_info`: the device. H3 is CUDA-first. On a 24 GB Mac,
   `templates/minimax/chained-segments` at its defaults is refused
   (18.3 GB against 17.8 GB). Lower the
   canvas to 768x448; it fits under guide continuity. `num_frames`
   cannot drop below 124 (`docs/ACCELERATION.md`, *MPS*).
2. `list_workflows(shape="sequence")` and `list_workflows(traits="chained")`:
   long-form templates and their `cost` rows.
3. Prompts: `list_prompts(tag=...)`, then `get_prompt`. A project's shot
   list lives at `<project>/shots` (`script-to-video`).

## 1. Per piece: scenes first

Split the piece into scenes: one place and one continuous moment each.
Give each scene a target length from the story; the model ceiling only
decides how it renders. Record per scene `length_seconds` and `continuity`
in the shot document's `<project>/scenes` (`script-to-video/references/shot-document.md`). Three or
more jobs: open a request from the shot list
(`script-to-video/references/request.md`). A check or export job links to
its own item (`check-NN`, `export`), not to what it reads.

## 2. Per scene: the rendering shape

| Shape | When | Templates |
| --- | --- | --- |
| One clip | at most 14.4 s (H3), about 17 s (LTX-2.5 at 768) | the family skills |
| Cuts | place, time or angle changes, or a beat allows a cut | `templates/minimax/dialogue-short`, `templates/minimax/music-video`, `templates/minimax/shots-batch`, then `templates/assemble-and-score` |
| Chain | one action, line or camera move must cross the ceiling unbroken | `templates/minimax/chained-segments`; LTX: `templates/ltx2/chained-segments`, `templates/ltx2/extend-clip` |
| Narrated take | a speaking subject in one place, held to a narration | `templates/narration-retime`, then `templates/minimax/narrated-take` |
| Narrated walk | a speaker walking, past 30 s | `narrated-take` chains, `templates/minimax/turn-away-reset` between |
| Bridge | a cut must land on a fixed frame | `templates/minimax/first-and-last-frame`, `templates/minimax/last-frame-only`; LTX: `templates/ltx2/keyframes`, by `script-to-video/references/joins.md`, *LTX bridge* |

Prefer cuts. A cut resets drift but drops the face to about a quarter of
its sharpness; make the next still from the last take's late frame
(`references/run-and-repair.md`, *Takes*). Chain only
what must be unbroken. A soundtrack-driven chain is
`templates/minimax/chain-matched-to-audio`; see `minimax-h3`.

## 3. Per chain: continuity and the shot preset

**Guide continuity is the default for every shot type**
(`bench/records/counters.md`, *Defaults by shot type*). Each segment's last
22 frames and their audio carry into the next as a guide.

Set `shot` on `templates/minimax/chained-segments` from the shot's
`cinematography` move:

- **`shot: static`** (locked-off camera, subject in front; `move: static`):
  guide, `anchor: segment_1`, `anchor_strength` 0.25. It beat the guide
  control (`bench/records/counters.md`, *Round 3*). Don ruled it the
  static default (`bench/records/for-don.md`).
- **`shot: static_long`** (a static take past about 30 s): guide,
  `keystone: segment_1`, `keystone_slot: last`. Held two
  minutes at about +17% wall. Don ruled slot `last` the static
  long-take default: not a loop (`bench/records/structural.md`, *Keystone
  slot*). `keystone_slot: first` (plain keystone, a mid-shot pop) and
  `keystone: none` stay knobs. Never use it on a moving shot.
- **`shot: moving`** (the default; any camera move): guide, no counters.
  Every counter lost seam look on the arc.
- **`shot: dialogue`** (a speaking subject in motion): guide, no counters.
  Every counter was inside the floor or lost. Voice carries through the
  guide (`carry_audio`).

- **A speaking subject in one place is a narrated take.** Make the
  narration with `templates/narration-retime`, listen, run
  `templates/minimax/narrated-take`. Default `shot: dialogue` anchors
  (`anchor_mode: contrast`, strength 0.7): the face stops sharpening;
  colour drains a little. Keep 30 s or less between
  resets, a cut or a turn-away (`bench/records/narrated.md`, *Anchor v2
  arm 1*), `shot: standing` too: never promise one locked-off take past
  30 s (a grid by 43 s, *Locked-off speaker*). Longer is passages joined
  as cuts, or a walk; run end to end once (`bench/records/drill.md`).
  Procedure: `references/run-and-repair.md`; off:
  `shot: dialogue_unanchored` (`levers.md`).
- **A narrated walk** is anchored chains of 30 s or less; between them
  `templates/minimax/turn-away-reset` lands on a Klein still a few steps
  on, and the next chain opens from it. Levels -16 / -31 LUFS,
  `match_levels` off (`bench/records/narrated.md`, *Turn-away walk v11*;
  `references/run-and-repair.md`, *A narrated walk*).

Rules that bite:

- **Never use `last_frame` with `look_hold` or `carry_pick` on an H3
  camera move.** The "wins" were a camera that moved less (`bench/records/counters.md`,
  *Eye notes (S2)*).
- **A static take past about 30 s is `shot: static_long`, not `static`.**
  With anchor 0.25 the backdrop crusts from about 42 s and it is a mask
  by about 104 s; without the anchor the burn
  starts at 24 s (`bench/records/counters.md`, *Round 3*). `static_long`
  is measured to 120 s; past that, cut into shots.
- **An H3 take of any other shot type drifts past about 35 s.** A 90 s
  `shot: dialogue` walk was clean to 35 s; from 45 s the face changed
  and by 60 s the picture was oversaturated and painterly. The check
  passed every seam: the drift is in the carry
  (`bench/records/drill.md`, ask 1). Before quoting a longer "single
  take", say it will not hold, and offer chains of 35 s or less joined
  by cuts (the *Cuts* row; `minimax-h3` has the cut rules). The narrated
  take's anchor does not lift it: offer a walk past about 30 s the
  turn-away reset, everything else the hard cut.
- **Cap an LTX-2.5 chain at about 15-20 s (3-4 segments).** At 36 s
  the subject was replaced. Cut and
  start the next shot from a fresh still of the subject. `last_frame`
  stays the LTX default (`bench/records/ltx.md`); `ltx-2.5` has the rest.

A move's class is the `class` column of
`cinematography/references/vocabulary.md`: `move: static` is `shot: static`
(or `static_long`), and every `moving` id, `push-in` and `handheld` included,
is `shot: moving`.

`references/levers.md` has every lever, the knobs that are not defaults and
the ideas measured and cut: read it before proposing a counter.

## 4. Per seam: the check, then the repair

Turn on the per-segment check for any chain you mean to keep: pass
`check: true, retries: 1` as arguments to `templates/minimax/chained-segments`
(`check` also takes the object below).

- `jump_ratio`, `look_ratio` and `cut_ratio` re-roll a failing segment at a
  new seed, from the same carry.
- `audio_dbfs` re-rolls a segment (segment 1 too) whose generated audio reads
  under `audio_dbfs_min`, -70 dBFS by default. Held audio is not measured.
  Set `"audio_dbfs_min": null` for a step that asks for silence. The
  re-roll may not bring sound back, so don't spend `retries` on it:
  `chain_segment_silent` reports the segment either way
  (`references/run-and-repair.md`).
- `face_drop` (narrated take) is recorded, never failed: read it per segment
  (`references/run-and-repair.md`).
- `texture_ratio` is warn-only: the drift is in the carry, so a re-roll
  inherits it (`bench/records/check.md`; ruling R38).
- A segment whose prompt asks for a cut inside it needs
  `"check": {"cut_ratio_max": null}`, or it re-rolls for nothing.
- `words` re-rolls a dialogue segment (segment 1 too) whose kept audio,
  transcribed, reads under `words_similarity_min` against its line, or
  clips, loops or invents words. It is off by default (`null`): the
  bench found no clean split of good takes from bad. Set
  `"check": {"words_similarity_min": 0.8}` (the ceiling 0.8 catches a
  wrong, missing or garbled line, `bench/records/words.md`). The line is
  the template's `lines` variable, one per segment, else the segment
  prompt's `<d>`. A warning with `every_attempt_failed: true` means the
  carry is the cause: repair with `repair-segment`, not more `retries`.

One bad segment (2 to N) in a kept take:
`templates/minimax/repair-segment` re-renders it between its neighbours
(`bench/records/repair.md`; needs `keep_segments: true`).
`references/run-and-repair.md` has both procedures, their costs, and the
break a repair cannot fix. Seam jumps on a take worth about 36
GPU-min per minute of it: `templates/minimax/h3-seam-pass`, not a burn fix.

## 5. Per piece: the soundtrack

- Cut scenes: one bed, `templates/assemble-and-score` (grade:
  `references/run-and-repair.md`, *Finish the cut in one job*), then
  `templates/layer-sounds`. Room tone: `find_loop_bed`, else a generated bed.
- Across chain seams, the voice carries in the guide.
- Music longer than one Music 3 track (300 s practical):
  `templates/minimax/music-long`. The lyric, not the ceiling, sets a
  track's length, so a score past about 90 s is `music-long` sections
  too (`bench/records/drill.md`).
- Narration longer than one TTS take (about 40 s):
  `templates/narration-long`, or `split_takes`, then
  `templates/narration-from-takes` to edit the takes first.
- A track under a picture: `pair_audio`.
- New sound for a silent picture: the H3 audio pass.

Recipes: `references/audio.md`.

## 6. Quality, speed and cost

Defaults favour quality. `references/quality-and-speed.md` has the measured
costs and the dials: `tier`, and `transformer_build` when `best` needs more
RAM than the host has. Quote `plan.estimate`, never these.

## Run and judge

1. `validate_workflow` with the arguments. Quote `plan.estimate`. A checked
   chain quotes its worst case: N(1 + `retries`) segment renders when it
   generates its audio (segment 1 is re-rolled on the audio floor), else
   1 + (N - 1)(1 + `retries`).
   A saved copy has no `cost` row (`basis: unknown`): validate the template
   with the same arguments and scale by the worst case over N. For passages
   joined as cuts, sum the `plan.estimate`s; the H3 chain estimate
   runs high; `narrated-take` has none.
   Get the go-ahead, then `run_workflow` with `acknowledged_cost`.
2. `wait_for_job`, then `get_job`. `subfolder`: `final` is the take or
   the cut, `intermediate` the scratch; kept segment files sit beside the
   take. Read the job's `warnings` for
   `chain_check_failed`, which names the segment, measures and kept attempt.
3. Judge seams with `assess_output(probe="analyze_seams")` and
   `get_output_frames(seams=true)`. Judge drift with `get_output_frames(at=...)`
   late in the take, and `compare_outputs(texture_bands=true)` on a patch
   the subject never enters, against segment 1. Listen:
   `get_output_audio`. Hand the user the gallery `url`.
   Run `analyze_held_frames` on every take (`minimax-h3`).
4. For an editor, `export_timeline` writes the cut as an OTIO `.otioz`, one clip per shot
   (Resolve 18.5+)
   (`references/run-and-repair.md`).

## Sources

`bench/records/` (each reference names its record);
`docs/WORKFLOW_GUIDE.md`, *Checking each segment*; `docs/TASKS.md`.
