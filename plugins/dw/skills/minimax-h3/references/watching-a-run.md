# Watching an H3 run

Part of the `minimax-h3` skill: what a healthy run looks like while it is
running, and the dead-air and babble fixes after it finishes.

## Silence is no hang

- Judge progress by `denoise_step`. It is null at first, through the encode and into the first
  pass, which takes the most time (the measured figures are in the skill).
- A `wait_for_job` that dies client-side ("timed out") is the client's limit,
  which is under the server's cap (`get_guide("mcp", section="Client time
  limits")`): call again. A running job lists `finished_steps`.
- `progress.time_left` on `get_job` is what the whole job has left at its own
  pace, once a segment, list member or iteration has finished. Quote its
  `seconds` with any `not_counted` steps. Null means dw can't say yet, not a
  fault.
- The block cache makes later steps uneven, so two-minute gaps are healthy.
  A first step somewhat slower than the rest is healthy too. The 6 min
  Triton autotune a new shape used to pay is gone (#1910), so no template's
  quote adds a first-pass term for it (#1959).
- `phase_stall` in `get_job_events` describes the wait; it does not mean a
  fault.
- A cancelled H3 job runs on to its next step boundary before it stops. If
  none comes within 300 s (30 s in a load or task), its worker is killed and
  the next job reloads the models.

## Dialogue gaps need room tone

A `shot_dead_air` finding means a gap in a voiced shot is digital silence.
Run `find_loop_bed` on the `output:` cut, then rerun `assemble-and-score` with
the pick's `start_seconds`, `duration_seconds` and `gain` as
`bed_start_seconds`, `bed_seconds` and `bed_gain`.
A `shot_bed_drop` finding means a voiced shot's floor sits more than 20 dB
under a neighbour's bed (a storm, a crowd): run `find_loop_bed` with its
`max_bin_dbfs`/`max_mean_dbfs`/`target_bed_dbfs` raised to find the loud bed,
then rerun `assemble-and-score` with the pick's `start_seconds`,
`duration_seconds` and `gain` as `bed_start_seconds`, `bed_seconds` and
`bed_gain`, unless the cut is a deliberate scene change.
Listen to a pick first: a window holding speech brings the hole back, its
words looped under every gap.
When `find_loop_bed` returns no candidates (no shot has room tone), generate
a bed with `templates/text-to-sound-effect` and pass it as `assemble-and-score`'s
`bed_audio` with `bed_dbfs: -50` and `bed_gain: 1.0`: `long-form/references/audio.md`, *A generated bed when no shot has room tone*.

## Babble off-mouth: mute it

H3 sometimes voices a stretch where no one on screen is speaking: babble
under a turned head, a line run on past the closed mouth. When the picture is
a keeper, mute that stretch rather than reroll the take. `check-script` on
the shot's own take reports it as `unscripted_speech`, whose `at.regions` are
the stretches, split around every scripted word and padded 0.1 s, as
`{start_seconds, duration_seconds}`; listen (`get_output_audio`) and look
(`get_output_frames`) to confirm it is babble, not a wanted ad-lib, then run
the `mute-region` template on the `output:` take with `regions` set to them.
A finding from a joined cut is in the cut's seconds: subtract the shot's
offset, or check the shot itself. `gain_db` -120 mutes and
`ramp_ms` 30 keeps the edges from clicking. Digital silence under a moving
picture reads as a dropout (`shot_dead_air`), so give the hole a bed: run
`find_loop_bed` on the take and pass its pick's `start_seconds`,
`duration_seconds` and `gain` as `bed_start_seconds`, `bed_seconds` and
`bed_gain`. The bed runs under the whole shot, not just the muted stretch,
so the pick must be room, not speech: a window holding speech brings the hole
back. At `bed_gain` 0, the default, the
template mutes only. Reroll instead when the babble overlaps a line the shot
needs.

## Held frames

Run `assess_output(name, probe="analyze_held_frames")` on every take. H3 shows
single repeated frames on a 4-frame spacing, so a few holds are normal. 13 or
more `held_frames`, or a cluster, means the take visibly stutters there: look
at the cluster's time with `get_output_frames`, and if it shows, repair it:
`interpolate_frames` with `{"video": "output:<take>", "refill": "held"}`
replaces the held frames with interpolated ones, keeping the length, fps and
soundtrack. Its `log` event gives `held_before` and `held_after`; re-assess
the result. Reroll the take or re-plan the shot (for example, less fast
motion) instead when the holds sit against a cut, a shot join or the clip's
end, which refill leaves held, or when the motion itself is wrong, not just stuttering.
A long hold in slow motion can survive a refill and still count in
`held_after`, because the motion it lost is under ε per interpolated step;
when `held_after` is still 13 or more, reroll.

When choosing among several takes of one shot (seeds, or re-rolls), run this
probe on each first and leave out any take this rule would reroll (13 or more
`held_frames` after refill), and any take with a cut inside the shot. No
`assess_output` probe reports a lone take's `cut_ratio` (a chain's
per-segment check computes it), so look for the cut with `get_output_frames`
across the take: a sudden change of scene, framing or subject between
adjacent frames is a cut. The `detect_cuts` task on the take lists hard jumps
(each entry after the first whose `detail.reason` is `content`), but it misses
dissolves, so look as well. Choose among the rest by eye. These are repair
thresholds, not a ranking: they drop a broken take and don't order the good
ones.
