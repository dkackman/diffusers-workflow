# A voice-over the score buries

Part of the `series-episodes` skill. A shot whose voice-over the score buries
is not fixed by `match_levels` or `world_gain` (which lifts the whole world
track, action sound included). Do one of these two things instead.

## Duck the score

Use `minimax-h3`'s ducking recipe: `gain_audio` regions on the score, one per
voice-over shot, applied before the score is passed in.

## Give dialogue its own gain

In a saved copy of `assemble-and-score`, add a `separate_stems` step on
`world_faded`. `previous_result:<step>.vocals` is the dialogue, and a
`mix_audio` of its `drums`, `bass` and `other` is the rest (room tone, foley,
action sound). Then have `mixed` layer
`[soundtrack_resampled, dialogue, rest, bed]`, one gain each (`bed` is the
template's room-tone loop, set by `bed_start_seconds`, `bed_seconds` and
`bed_gain` from a `find_loop_bed` pick (listen to it: a window holding
speech brings the hole back, its words looped under every gap), or `bed_audio`/`bed_dbfs` for a
generated bed - keep it as its own entry rather than separating it), and keep `balanced` after it: a dialogue gain above 1 on a stem peaking near full scale sums past
0 dBFS, which `balanced` pulls back to -3.

htdemucs keeps H3 speech intact this way (#1091). A shot with little foley
leaves a near-silent rest, and a quiet unpitched bed (room tone, ambience)
lands mostly in `vocals`, not the rest.

Separating an already-scored mix works too, but its rest is the score plus
the shots' foley, not a clean score: keep the original score file to re-mix
or replace it.

## Place an off-screen line in a shot

A line that starts partway into a shot (an off-screen voice, a radio, a
narration cue) is one more `mix_audio` track with an `offsets` entry, in
seconds from the shot's head: `"offsets": [0, 2.2]` lays it 2.2 s in, over
the shot's own audio at 0. Fade its edges with `fade_audio` first, and keep
it inside the shot: one that runs past the shot's end warns
`mix_offset_past_end`, and `pair_audio` would trim its tail (`docs/TASKS.md`
*mix_audio*).
