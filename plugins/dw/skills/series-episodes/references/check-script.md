# Checking an episode's lines

Part of the `series-episodes` skill: confirming every line rendered with
`templates/check-script` rather than judging it by ear.

1. `validate_workflow(name="templates/check-script",
   arguments={"input_audio": "output:<name>", "lines": [...]})` first. It is
   free, and it takes a video's muxed soundtrack directly. `lines` is the
   script in order, `{text, shot}` to name each line's shot. Check the words on
   the cut from before a score or ambience bed was mixed in, when there is one,
   and keep the scored file for level checks: over a bed that doesn't loop
   (rain, wind, music), `speech_not_transcribed` can fire on the pauses and the
   line times can be off. When only the scored file exists, that finding is a
   place to listen, not proof of a dropped line.
2. `run_workflow(..., acknowledged_cost=<that plan's {fingerprint, minutes,
   downloads}>, wait_seconds=60)`. This workflow's plan is
   `basis: "unknown"` with `minutes: null`, so quote seconds, not minutes.
3. Read the step's manifest entry `check` in the `get_job` (or
   `wait_for_job`) answer: per line `{line, shot, start, end, score,
   finding}`, with `start`/`end` null for a line nothing was matched to, and
   the counts (`lines_flagged`, `findings_by_rule`). `finding` names a line's
   first finding only, so call `get_output_text` for the full `findings`
   (`says`, the words heard, `unmatched`, `regions` for a mute) once a line
   needs a fix, or when `lines_truncated` is true (over 40 lines). The things
   to look for: a dropped or changed line, speech in a silent shot, a clipped
   last word.
4. `delete_output(job_id=...)` the scratch run afterward.
