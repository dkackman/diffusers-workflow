# Named audio tracks in DaVinci Resolve: a hand-made timeline

Stage 1 of #2291 (#2292). Status: **the parts and the bundle are made and measured, 2026-12-27. The Resolve import has not been tried. Don chose instructions only (2026-12-27): the recipe is in the `long-form` skill's `references/run-and-repair.md`, *Separate sounds for an editor* (#2297), and `export_timeline` gets no `audio_tracks` argument.**

The question: does DaVinci Resolve import an `.otioz` with one named audio track per part of a film's sound, and does the result line up and sound like the film? No engine change was made for this.

## Result

- One run gives the film and its four parts (shots' sound, score, bed, narration). Each part is 1,545,338 samples at 44.1 kHz, 35.0417 s: 841 frames at 24 fps, the film's length.
- The four parts summed, then lowered by the run's `gain_db` of -0.7, match the film's sound with no offset. What is left over is -41.8 dBFS rms, 19.6 dB under the film (-22.1 dBFS rms).
- That remainder is about what the film's AAC encoding leaves. The summed parts put through ffmpeg's AAC encoder at the film's 130 kb/s differ from themselves by -43.5 dBFS rms.
- The bundle reads back with one picture track of five clips and four audio tracks named Shots, Score, Bed and Narration, each one clip from frame 0 for 841 frames. The finished mix has no track.

## Files

On the Mac, in `/Users/Shared/dw-2291-resolve-check/`: the bundle `inner-space-parts.otioz` (58.8 MB), the loose `shots.wav`, `score.wav`, `bed.wav` and `narration.wav`, and `film.mp4` to compare against. The App Store build of Resolve reads only its own folder, `~/Movies/DaVinci Resolve/`, so copy the bundle there first.

## Method

- **Workflow:** `bench/workflows/assemble-and-score-parts.json`, a saved copy of `templates/assemble-and-score` with a narration input, a sync click and one `mix_audio` step per part. Each part step takes the same inputs with every other gain at 0. The film is mixed from those four parts.
- **Parts:** 32-bit float WAV, with the mix gain applied and the final `normalize_audio` gain left off. `limit` is false, because a limiter's gain moves and the parts would no longer sum to the film.
- **Click:** a short click on the first frame and at 35.0 s, the start of the last one, in every part. The film carries all four on top of each other, so it is louder there (peak 0.54 of full scale at the start).
- **Bundle:** `bench/parts_timeline.py`; its docstring has the command. Shots, as start:frames: caverns 0:175, grazers 175:158, hunter 333:192, flood 525:141, exodus 666:175.

## Run

On lem, by claude-opus-5-6 (anthropic), workspace `probe-2291`, on clips copied from the `inner-space` workspace. No model was run.

| | Job | Run | |
|---|---|---|---|
| Kept | `ec8b9b3698bd` | `assemble-and-score-parts/20261227-195231-3bcb112c` | bed cut from 24.5 s for 3 s of the shots' sound |
| Not kept | `25a371b3dd7d` | `assemble-and-score-parts/20261227-195155-a184d8af` | bed cut from 15 s for 5 s, which is almost silent (-63.5 dBFS rms), so its level was capped |

Mix gains of the kept run: shots 0.8, score 0.45, bed 1.0 (levelled to -34 dBFS), narration 1.0. `normalize_audio` reported `gain_db` -0.7, rounded to 0.1 dB, set by the peak. One warning: the narration is 31.30 s long and was padded by 3.74 s, as expected.

| | Peak dBFS | Rms dBFS |
|---|---|---|
| Shots | -3.4 | -36.5 |
| Score | -11.9 | -29.1 |
| Bed | -15.3 | -33.4 |
| Narration | -3.0 | -22.8 |
| Summed, at -0.7 dB | -3.0 | -22.0 |
| Film | -2.7 | -22.1 |

Levels include the clicks. The gain that fits the film best is -0.81 dB: the encoder alone takes 0.08 dB, and the rest is within the rounding of `gain_db`.

**The server's saved copy** of the workflow differs from the bench file in five defaults: `score_gain`, `bed_gain`, `narration_gain`, `bed_start_seconds` and `bed_seconds`. A default of `1.0` arrives over MCP as `1`, and a variable whose default is an integer then refuses a value like 0.45. The run set all five itself, so its output is the same as the bench file's would be.

## Not checked in Resolve

No import result is recorded here, and none is awaited. Still unknown: whether Resolve reads the bundle, keeps the track names, reads float WAV, and keeps the clicks aligned. The guide says that loading the float parts is unconfirmed, and gives 24-bit parts as the fallback.
