# Audio pass, long narration and long music (Task 21 Step 6, Task 22 Step 6)

2026-11-05. Bench server lem:8766 (worktree at `6a89744a` when measured), cuda:0.
Arms: `bench/arms/audio-pass.json`, `audio-long.json`, `audio-long-prep.json`;
records: `audio-pass.json`, `audio-long.json`, `audio-long-prep.json` (the long
arms' "wrote no video" error text is the driver's, expected for audio-only output).

How it was measured: outputs copied off lem and read on the Mac. ffmpeg for PSNR,
frame hashes, `ebur128` and `silencedetect`; the server's own `assess` route for the
shot probe; `check_script` (whisper-base) and a per-take whisper-small pass, run
locally on the waveforms; `analyze_beats` run locally on each music section; ECAPA
speaker embeddings (`speechbrain/spkrec-ecapa-voxceleb`) for voice drift. No GPU job
was submitted. Claude cannot judge sound by ear: the listening list is in `for-don.md`.

## Task 21: audio pass (#1192)

**Verdict: the mechanism works.** The output plays the source's own frames, and each
track is new audio (correlation with the source track is about 0), so this is not a
copy. Every scripted line is spoken word for word. The levels are sane, with no
clipping. `listen_scale` 0.5 and 0.25 cost less, but this run lost most of the saving
to a first-pass stall. They also put the line 0.7-0.9 s earlier than the line in the
source picture, so lip sync needs Don's eye before either becomes a default. Same seed
throughout, one draw per arm.

### Don's ear (2026-11-06)

- **ls1 (A): pass**, "very good lip sync". Shipped at ls1 as
  `templates/minimax/add-sound`.
- **ls0.5 (B1): ok**, lip sync acceptable. A speed setting (about 23% faster with a
  normal first pass), and the fastest scale that keeps lip sync.
- **ls0.25 (B2): fails lip sync.** Kept as a knob, for a clip with no on-screen speech.
- **S3 re-voice (C), same line and new line: sounds dubbed.** "The c plays do not
  have lip sync at all. The character does not appear to be speaking and the dialog
  seems like voice over." The picture is the source's own pixels, so a new or
  regenerated line has no mouth drawn for it. The pass sounds a silent clip whose
  speech, if any, was generated with that picture; it is not a re-voice for an
  on-screen speaker, only for an off-screen or voice-over line.

Note: the S4 "silent" shots are not silent. Each S4 source shot carries its own H3
track at about -23 LUFS with its line spoken. The pass replaced that track.

### Picture

| arm | PSNR vs source (Y / avg / min frame) | decoded frames |
|---|---|---|
| S4 cold_open ls1 / ls0.5 / ls0.25 / foley | 41.6 / 42.9 / 40.7 dB | all four bit-identical to each other |
| S4 deflect ls1 | 42.2 / 43.8 / 42.3 | |
| S4 react ls1 | 42.7 / 44.0 / 42.5 | |
| S4 button ls1 | 42.4 / 43.9 / 42.2 | |
| S3 span same-line / new-line | inf vs the trimmed span (byte-identical stream); 42.8 / 44.2 / 42.5 vs the S3 take | identical to each other |

About 43 dB is one x264 generation: the S3 trim alone measures the same (42.8 dB)
against the take it was cut from. A VAE round trip would be far lower. For a control,
a wrong-shot pair (cold_open output against the deflect source) measures 14.2 dB. The
picture does not depend on `listen_scale`.

### Track

Levels on each 5.17 s track: `ebur128` integrated loudness (I) and true peak; `assess`
dead air (the longest gap below the line's floor); silence share is the 50 ms windows
under -50 dBFS. Clipped samples: 0 everywhere.

| arm (job) | I LUFS | true peak dBFS | LRA | silent share | dead air (at) | line heard | line span s (source's) |
|---|---|---|---|---|---|---|---|
| cold_open ls1 (`0e13c36a659b`) | -22.8 | -8.0 | 4.4 | 0.50 | 1.2 s (0.0) | exact | 1.22-4.18 (1.14-4.18) |
| cold_open ls0.5 (`a1d731ddbf29`) | -24.1 | -8.1 | 6.3 | 0.44 | 0.9 s (2.0) | exact | 0.46-3.70 |
| cold_open ls0.25 (`c92a26d1c1d3`) | -21.5 | -7.9 | 4.8 | 0.32 | 0.3 s | exact | 0.26-3.20 |
| cold_open foley ls1 (`b51cc152524e`) | -21.5 | -11.1 | 15.2 | 0.59 | 2.9 s (0.0) | no line asked; Whisper heard "Thank you very much." | - |
| deflect ls1 (`adfb95588730`) | -23.9 | -12.1 | 3.6 | 0.34 | 1.05 s (1.0) | exact, then laughter | 0.32-3.42 (0.32-3.56) |
| react ls1 (`9f76f275eb8b`) | -23.8 | -11.9 | 3.1 | 0.19 | 0.8 s (0.0) | exact, then laughter | 0.82-3.34 (0.90-3.38) |
| button ls1 (`a37bd9bc70d1`) | -20.1 | -7.5 | 8.4 | 0.34 | 1.45 s (0.0) | exact, then laughter | 1.48-2.30 (0.56-2.32) |
| S3 seg1 same line (`864375a2cef2`) | -21.5 | -7.6 | 2.8 | 0.51 | none | exact | 1.96-4.46 (1.20-5.14) |
| S3 seg1 new line (`4b6ebb139735`) | -20.2 | -7.3 | 1.5 | 0.43 | none | exact | 1.20-4.12 |
| *sources:* S4 cold_open / deflect / react / button | -24.5 / -23.1 / -22.3 / -23.5 | -9.9 / -5.7 / -11.2 / -9.4 | | | 1.15 / 1.05 / 0.9 / 0.85 s | | |
| *source:* S3 seg1 span | -14.2 | -2.2 | 3.4 | 0.06 | none | | |

- The new S4 tracks sit within about 2 LU of the source tracks, and their dead air is
  the same kind the sources had. The S3 re-voices are 6-7 LU quieter than the S3 take,
  whose bed is loud in the low band (-19.8 vs -29.1 dBFS).
- On deflect and react the line starts within 0.1 s of where the source's line starts.
  Button starts 0.9 s later and is shorter. The S3 same-line re-voice starts 0.76 s
  late and ends 0.68 s early, against a mouth that moves for the source's 3.9 s line.
  Whether that reads as lip-sync drift is Don's call.
- `listen_scale` moves the line: ls1 starts 0.08 s after the source's line, ls0.5
  0.68 s before it, ls0.25 0.88 s before it. That is one seed, but a coarser view of
  the face plausibly loosens sync.
- The foley arm asked for no speech. Whisper heard "Thank you very much." (probably a
  hallucination over laughter), and the first 2.9 s are dead air, though the prompt
  asks for footsteps as he enters.

### listen_scale cost (cold_open, warm pipeline)

| | ls1 (mean of 6 warm ls1 runs) | ls0.5 | ls0.25 |
|---|---|---|---|
| job wall s | 188 | 193.5 | 160.5 |
| encode s | 44.5 | 26.8 | 15.9 |
| first denoise pass s | 13.4 | **61.5** (stall) | **45.3** (stall) |
| steady pass s | 10.2 | 8.7 | 8.7 |
| decode s | 20.1-22.2 | 10.2 | 4.7 |
| wall with a normal first pass (est.) | 188 | ~145 (-23%) | ~129 (-31%) |

Both reduced-scale runs hit the engine's "first denoise pass took 45-62 s" warm-up
warning: a new shape after the ls1 runs. The steady pass falls only 15%, so the
audio tokens and the text dominate a pass. The first ls1 run (`0e13c36a659b`, 312 s)
included a 115.8 s cold load.

**Recommendation:** promote add-sound to `templates/minimax/add-sound` at ls1 if Don's
ear passes it. Keep 0.5 and 0.25 as knobs, not defaults, until a lip-sync read says
the earlier line is harmless.

## Task 22: long narration (S6)

**Verdict: `max_seconds` 60 is not safe. Take 45 is clean, and 45 should be the
default.** *(Superseded 2026-11-06: the shipped default is 37 s at 3.0 words a second,
50e036fe, because the safe limit is about 111 words; it is word-complete on two seeds,
see [S6 rerun](#s6-rerun-fixed-templates-mini-ai). `gap_seconds` stays 0.3 by Don's
ear, see *Joins*.)* At 60, 5 of the 10 takes (two seeds) drop or loop words. At 45, none of the
6 takes does. The join level steps are within the in-take spread. The join pause at
`gap_seconds` 0.3 is at or under a normal sentence pause. At 0.05 the words run
together at two joins. ECAPA finds no voice drift between takes. The narration is
also shorter than designed: the voice speaks at about 3.0 words a second, not the 2.5
assumed. So the 594-word text runs 198 s at take 45, not 240 s. The t60 runs land
just under the 3-minute gate (178-180 s), because words were dropped.

### split_takes

594 words. `split_takes` agrees with the job's step count (5 takes at 60, 6 at 45). It
kept "Dr. Alder" whole, and no sentence was over a limit, so no comma cut was used.
The takes are packed greedily across paragraph breaks. At 60, take 1 ends on the
first sentence of paragraph 2 ("On the night the storm came in, the wind arrived
first."). So a join falls mid-paragraph, while a paragraph break inside a take gets
only a sentence pause.

| limit | words per take | take 1-n end on |
|---|---|---|
| 60 s (150 words) | 125, 137, 127, 143, 62 | "...wind arrived first." / "...nothing to be done." / "...for a long while." / "...away from the stones." / end |
| 45 s (112 words) | 103, 109, 86, 91, 106, 99 | "...stool to wait." / "...break white." / "...he saw the ship." / "...for a long while." / "...while it turned." / end |

### Words heard (per-take whisper-small; whisper-base check_script agrees)

| run (job) | file s | take: words heard / expected (take s) | what is missing |
|---|---|---|---|
| t60 s1166 (`3668ebd2e4de`) | 179.7 | 83/125 (30.8), 137/137, 127/127, 127/144, 62/62 | take 1 says "He trimmed the wick, wiped the salt from the glass" twice (24.2 s and 27.4 s), then stops, dropping the rest of paragraph 1 and paragraph 2's first sentence. Take 4 jumps from "while it turned" to "...every eight seconds the boat turned" (about 153 s): "the beam swept across the water, and every eight seconds it found the boat" is not said |
| t60 s1167 (`c9f1f6145c3c`) | 178.3 | 125/125, 135/137, 98/127 (30.2), 126/144, 62/62 | take 2 stumbles ("does not all wince. This not all wince stands", about 77-80 s) and cuts off at "because there..." (85.6 s, the join). Take 3 stops at "trough of a wa-" (115.7 s), dropping 2 sentences. Take 4 has the same "every eight seconds" skip (about 151 s) |
| t45 s1166 (`111a5623cba0`) | 198.0 | 103/103, 109/109, 86/86, 91/91, 107/107, 99/99 | nothing (numbers transcribed as digits, punctuation only) |
| gap 0.05 s1166 (`c221ffe761a9`) | 178.4 | same speech as t60 s1166, sample for sample | same as t60 s1166 |

The failures are a take that stops early, or a jump between repeated phrases ("every
eight seconds", three times in one sentence). Neither happens at 45, where the same
sentence is spoken whole. Complete takes run at 2.93-3.10 words a second, so a 60 s
take of 125-144 words is 41-48 s of speech, and a 45 s take is 29-37 s. The reference
is 4.55 s (-24.8 LUFS). The limit that bites is the take's speech length, well short
of the ~95 s context `voice-clone` cites.

### Joins

The join is found by its inserted digital silence. The digital gap is 0.241 s at
`gap_seconds` 0.3: the 30 ms crossfade is taken off twice. "Pause" is the whole quiet
run around the join, -45 dBFS at 20 ms. The level step compares 5 s of speech on each
side.

| run | join at s | pause s | level step dB |
|---|---|---|---|
| t60 s1166 | 30.8 / 76.3 / 117.2 / 159.7 | 0.24 / 0.40 / 0.44 / 0.48 | +1.5 / +1.4 / -1.0 / +2.6 |
| t60 s1167 | 40.6 / 85.6 / 115.8 / 158.1 | 0.50 / 0.24 / 0.26 / 0.46 | +0.4 / +0.2 / -1.2 / +1.2 |
| t45 s1166 | 33.3 / 70.0 / 99.3 / 129.6 / 164.9 | 0.46 / 0.46 / 0.52 / 0.44 / 0.50 | +1.0 / +1.2 / +1.5 / -2.6 / +1.2 |
| gap 0.05 s1166 | 30.8 / 76.1 / 116.7 / 158.9 | 0.08 / 0.17 / 0.20 / 0.23 (5 ms read) | as t60 s1166 |

- Floor: a sentence pause inside a take measures a median of 0.52-0.56 s (p90
  0.76-0.79 s). The same 5 s level step taken at in-take pauses measures a median of
  0.6-0.9 dB, p90 1.4-1.8 dB and max 1.7-3.0 dB. Every join step (max 2.6 dB) is
  inside that max. No loudness fix is needed: each file is -24.1 to -24.5 LUFS, true
  peak -4.4 to -5.6 dBFS, no clipping.
- A join at 0.3 is 0.24-0.52 s, at or under the median sentence pause. The 0.24 s
  joins are takes that end and start on speech. At 0.05, joins 1 and 2 have under a
  fifth of a second between sentences. **Recommendation: `gap_seconds` 0.45.** That
  puts the shortest join near 0.39 s and the typical one near the in-take median.
  Don's ear decides. *(Superseded 2026-11-06, Don's ear: keep 0.3.)*
- **Don's ear (2026-11-06).** At 0.3 the joins are fine ("a titch rushed on
  occasion") and the voice is fine, so `gap_seconds` stays **0.3**. At 0.05 he heard
  the voice get louder at the joins: the +1.5 / +2.6 dB take-to-take steps above,
  inside the in-take spread and masked by a 0.3 s pause, become audible once the
  pause is gone. So: do not go below about 0.3, and no level fix is needed at the
  default gap.
- The 0.05 arm is the t60 s1166 audio with each gap 0.25 s shorter (the takes match
  sample for sample). So it isolates the gap: same seed, same takes, same draws.

### Voice drift (ECAPA cosine)

| run | take vs reference | adjacent takes | halves within one take (floor) |
|---|---|---|---|
| t60 s1166 | 0.82-0.85 | 0.93-0.95 | 0.91-0.95 |
| t60 s1167 | 0.81-0.84 | 0.92-0.96 | 0.92-0.96 |
| t45 s1166 | 0.79-0.85 | 0.94-0.95 | 0.92-0.96 |

Takes match each other as closely as two halves of one take do. The lowest score is
the shortest final take each time. Take 2 of the two seeds scores 0.976 against each
other. There is no measured drift, so the ear has the last word.

## Task 22: long music (S6)

**Verdict: the gate is not met, and the cause is a template defect.** Each file is
335.5 s (331 s at xf3000), as the arithmetic says. But Music 3 wrote sections of only
26.8-70.1 s for 85 s asked (`audio_duration` 128 is a ceiling, and a 4-line lyric ends
early). `slice_audio` then pads each section to 85 s with digital silence, and the
server warned about it on every run. So the pieces hold 13-57 s silent holes between
sections, and 33-45 s of silence at the end. Music content is 245-246 s at seed 1166
and 179 s at seed 1167, under one track's 300 s. Only one join per seed-1166 piece is
a real music-to-music crossfade.

| run (job) | file s | music s | sections generated s (kept 85) | silent holes s (at) |
|---|---|---|---|---|
| s1166 xf1500 (`52303a4436d4`) | 335.5 | 246 | 52.1, 70.1, >=85, 39.8 | 31.5 (52.1), 13.5 (153.6), 45.2 tail (290.3) |
| s1167 xf1500 (`2fc471b36521`) | 335.5 | 179 | 63.2, 26.8, 38.0, 52.1 | 20.6 (63.1), 57.1 (110.3), 45.8 (205.0), 32.9 tail (302.6) |
| s1166 xf3000 (`3bfee8aad7c5`) | 331.0 | 244.5 | same draw as s1166 | 30.0 (52.1), 12.0 (152.1), 45.2 tail (285.8) |

- Joins: the one real crossfade is s1166 section 3 into 4. Section 3 is cut at 85 s,
  mid-music. The level step there is +0.6 dB at xf1500 (250.5 s) and 0.0 dB at xf3000
  (246 s). Every other join is a section's own ending, then silence, then a fresh
  start. The step across it (+11.7, -10.0 dB at s1166; -3.7, -0.2, -8.1 dB at s1167)
  compares a fade tail with an intro. It is not a seam figure.
- Tempo: `analyze_beats` finds a reliable pulse in only 5 of 12 sections (method
  `onset`). Those read 84.5 and 87.0 BPM (s1166 sections 2 and 3, the same in both
  crossfades) and 63.2 BPM (s1167 section 2), against the 72 BPM asked. The rest fall
  back to loudness peaks (69-105 BPM, unreliable). The beat tracker cannot settle
  tempo continuity on this soft folk. That goes to the ear.
- xf3000 against xf1500: the same seed gives the same sections, so the crossfade
  changes only the one real join (0.0 vs +0.6 dB) and shortens the file by 4.5 s.
  Nothing else can differ.
- Loudness: -18.1 / -18.6 / -18.1 LUFS (silence included). Sample peak -2.1 / -2.8 /
  -1.4 dBFS against `normalize_audio`'s -3 dBFS. That is mp3 encode overshoot, true
  peak up to -1.3 dBFS, with no clipping.

**Defect (template `workflows/templates/minimax/music-long.json`):** the `trim` step
slices each section to `item:seconds` with no regard to the generated length. Any
section Music 3 ends early is padded with digital silence, and the crossfade then
joins silence to the next intro. Fix options:
1. Trim each section to `min(generated, seconds)`, cutting its trailing silence before
   the fade.
2. Write lyrics long enough for 85 s: about 2-3x these 4-line sections. The skill
   should say that the lyric, not `audio_duration`, sets the length.
3. Both, plus a check that refuses (or warns as a finding) a joined piece whose music
   is under the requested total.

The bench result cannot gate S6 music until it is rerun with longer lyrics or the
trim fix.

## Outputs (lem `~/bench-workspace/outputs/`)

| arm | job | file |
|---|---|---|
| ap-s4-cold_open-ls1 | `0e13c36a659b` | `MiniMaxH3AddSound-ap/20261106-002201-e099b1ba/MiniMaxH3AddSound-ap-sound.0-0.0.mp4` |
| ap-s4-deflect-ls1 | `adfb95588730` | `MiniMaxH3AddSound-ap/20261106-002706-a8cc5bf9/MiniMaxH3AddSound-ap-sound.0-0.0.mp4` |
| ap-s4-react-ls1 | `9f76f275eb8b` | `MiniMaxH3AddSound-ap/20261106-003015-3fe5ff5d/MiniMaxH3AddSound-ap-sound.0-0.0.mp4` |
| ap-s4-button-ls1 | `a37bd9bc70d1` | `MiniMaxH3AddSound-ap/20261106-003323-9a93c662/MiniMaxH3AddSound-ap-sound.0-0.0.mp4` |
| ap-s4-cold_open-ls050 | `a1d731ddbf29` | `MiniMaxH3AddSound-ap/20261106-003630-0dd54320/MiniMaxH3AddSound-ap-sound.0-0.0.mp4` |
| ap-s4-cold_open-ls025 | `c92a26d1c1d3` | `MiniMaxH3AddSound-ap/20261106-003943-56ccfd42/MiniMaxH3AddSound-ap-sound.0-0.0.mp4` |
| ap-s4-cold_open-foley-ls1 | `b51cc152524e` | `MiniMaxH3AddSound-ap/20261106-004224-f12f561f/MiniMaxH3AddSound-ap-sound.0-0.0.mp4` |
| ap-s3-seg1-same-line-ls1 | `864375a2cef2` | `MiniMaxH3AddSoundSpan-ap/20261106-004532-3a4001fc/final/MiniMaxH3AddSoundSpan-ap-sound.1-0.0.mp4` |
| ap-s3-seg1-new-line-ls1 | `4b6ebb139735` | `MiniMaxH3AddSoundSpan-ap/20261106-004840-98cb5c66/final/MiniMaxH3AddSoundSpan-ap-sound.1-0.0.mp4` |
| s6-narrator-ref-s1166 | `5623e25a933a` | `BenchS6NarratorReference/20261105-233044-a0358f86/final/BenchS6NarratorReference-narrator.0-0.0.wav` (asset `bench/narrator.wav`) |
| s6-narr-long-240s-t60-s1166 | `3668ebd2e4de` | `BenchS6NarrationLong/20261105-233313-a7732021/final/BenchS6NarrationLong-narration.0-0.0.wav` |
| s6-narr-long-240s-t60-s1167 | `c9f1f6145c3c` | `BenchS6NarrationLong/20261105-233643-19bc78a7/final/BenchS6NarrationLong-narration.0-0.0.wav` |
| s6-narr-long-240s-t45-s1166 | `111a5623cba0` | `BenchS6NarrationLong/20261105-234005-77b3c12f/final/BenchS6NarrationLong-narration.0-0.0.wav` |
| s6-narr-long-240s-gap005-s1166 | `c221ffe761a9` | `BenchS6NarrationLong/20261105-234351-b0a08747/final/BenchS6NarrationLong-narration.0-0.0.wav` |
| s6-music-long-335s-s1166 | `52303a4436d4` | `BenchS6MusicLong/20261105-234715-35bcd6ab/final/BenchS6MusicLong-piece.0-0.0.mp3` |
| s6-music-long-335s-s1167 | `2fc471b36521` | `BenchS6MusicLong/20261105-235710-f02aa4dc/final/BenchS6MusicLong-piece.0-0.0.mp3` |
| s6-music-long-335s-xf3000-s1166 | `3bfee8aad7c5` | `BenchS6MusicLong/20261106-000347-934cbc99/final/BenchS6MusicLong-piece.0-0.0.mp3` |

Sources: S4 shots
`BenchS4Montage/20261104-040255-9813688b/intermediate/BenchS4Montage-shot@{cold_open.2,deflect.3,react.4,button.5}-0.0.mp4`;
S3 take
`BenchS3DialogueWalk/20261104-035218-d2733a3a/final/BenchS3DialogueWalk-chained_keyframe_to_video_audio.0-0.0.mp4`
(frames 0-123).

## S6 rerun (fixed templates, mini-ai)

2026-11-05. Bench server mini-ai:8766 (Apple M5 Pro, **MPS**, not lem's CUDA; the
server's worktree at `47a9e025`), after 237ee307 (music-long keeps a short section's
own length, `slice_audio` `past_end` "stop", `joined_short`) and 50e036fe
(narration-long defaults to 37 s takes at 3.0 words a second, paragraph-break
preference). Arms `bench/arms/audio-long-2.json`, record `audio-long-2.json` (the
"wrote no video" text is the driver's, as before). Same method as the first round,
run locally on the Mac on copies of the outputs. One draw per arm.

**Verdict: Task 22's gate passes on both halves.**

- **Narration, over 3 minutes and word-complete: passes.** Both seeds come back as
  7 takes, 202.9 s and 201.4 s. All 14 takes are word-complete under whisper-small
  and whisper-base, apart from spelling and homophones (pane/pain, harbour/harbor,
  toward/towards). Five of the six joins land on a paragraph break. The join level
  steps (-1.3 to +1.5 dB) sit inside the in-take spread. ECAPA finds no voice drift.
  So 37 s at 3.0 words a second holds on a second seed, where the first round had
  only one seed at 45.
- **Music, over 5 minutes and continuous: passes.** The pieces are 319.2 s and
  311.5 s at xf1500, and 314.7 s at xf3000. There is no silence of 0.5 s at -50 dBFS
  anywhere. Every join is music into music, and the outro is the song's own ending
  (the last lyric line, then a decay), not a cut.
- **Remaining defect (music):** a section that runs *longer* than `seconds` is cut
  at 85 s wherever that falls, and nothing warns unless the dropped remainder is
  under 5% of the slice. With 10-12 lines, three of the four sections in each draw
  ran past 85 s. The pass counts put the verses at about the 128 s ceiling. In
  s1166 the cut drops verse_1's last three lines. In s1167 the cut lands on
  verse_2's last line. Five of the six joins also drop 7-9 dB, as a section cut
  mid-song runs into the next section's quiet intro. That is inside the in-section
  maximum (6.3-12.7 dB), but well above its median (1.8-2.4 dB).

### Narration t37 (`max_seconds` 37, `words_per_second` 3.0)

`split_takes` gives 7 takes: 103, 109, 77, 88, 72, 83, 62 words. Take 1 ends
mid-paragraph ("...on the wooden stool to wait."). Paragraph 1 is 113 words, over
the 111-word limit, so its last sentence ("Then the light turned...") opens take 2,
and only a sentence pause leads into paragraph 2. The other five joins are paragraph
breaks: the preference worked wherever the limit allowed it.

| run (job) | file s | take s (words a second, by take length) | words heard / expected, small and base |
|---|---|---|---|
| t37 s1166 (`847ccb839875`) | 202.9 | 34.2, 36.7, 26.5, 29.8, 26.7, 29.1, 20.0 (2.70-3.10) | all 7 complete. small: pane/pain, lantern/"lanterns". base: pane/pain, its/it's, harbour/harbor |
| t37 s1167 (`4467e6380276`) | 201.4 | 34.2, 36.7, 26.6, 29.8, 26.4, 27.6, 20.3 (2.73-3.05) | all 7 complete. small: pane/pain, lantern/"lanterns", toward/towards. base: turned/turn, pane/pain, harbour/harbor (x2) |
| *first round:* t45 s1166 (`111a5623cba0`) | 198.0 | 6 takes | all complete |
| *first round:* t60 s1166 / s1167 | 179.7 / 178.3 | 5 takes | 2 of 5 takes lose words in each |

The longest take is 36.7 s of file (109 words), and it is complete on both seeds.
The voice still speaks at about 3.0 words a second on MPS.

**Joins** (found by the inserted digital silence, |sample| <= 2 LSB; pause is the
quiet run at -45 dBFS in 20 ms windows; the level step compares 5 s of speech on each
side):

| run | join at s | digital gap s | pause s | level step dB |
|---|---|---|---|---|
| t37 s1166 | 34.1 / 70.7 / 97.2 / 127.0 / 153.7 / 182.8 | 0.24-0.28 | 0.48 / 0.46 / 0.44 / 0.42 / 0.44 / 0.36 | +1.3 / -0.3 / -0.5 / +0.5 / -0.8 / +1.5 |
| t37 s1167 | 34.0 / 70.7 / 97.3 / 127.0 / 153.4 / 181.0 | 0.24-0.27 | 0.44 / 0.44 / 0.42 / 0.38 / 0.42 / 0.44 | +0.1 / +0.3 / +0.7 / -1.3 / +0.1 / +1.4 |

- Floor: in-take sentence pauses have a median of 0.60 s and 0.56 s (p90 0.78 and
  0.84 s). In-take 5 s level steps have a median of 0.7-0.8 dB, p90 1.6-1.8 dB and
  max 3.0-3.6 dB. Each file is -24.2 and -24.0 LUFS, true peak -4.5 and -4.9 dBFS,
  with no clipping.
- The bench still runs `gap_seconds` 0.3, so every join (0.36-0.48 s) is shorter
  than the median sentence pause, as in the first round. The 0.45 recommendation
  stands for Don's ear. *(Superseded 2026-11-06: Don kept 0.3; see the first round's
  *Joins*.)*

**Voice drift (ECAPA cosine):**

| run | take vs reference | adjacent takes | halves within one take (floor) |
|---|---|---|---|
| t37 s1166 | 0.81-0.86 | 0.91-0.96 | 0.91-0.95 |
| t37 s1167 | 0.81-0.86 | 0.90-0.96 | 0.90-0.95 |

The same take across the two seeds scores 0.97-0.98. The lowest adjacent pair is
the last join both times (0.91 and 0.90), against the shortest take. That is at the
within-take floor, so there is no measured drift.

### Music, 10-12 lyric lines a section (`bench/workflows/music-long-s6-full.json`)

| run (job) | file s | sections kept s | I LUFS / LRA | true peak dBFS |
|---|---|---|---|---|
| s1166 xf1500 (`ae2e1373cff6`) | 319.18 | 85, 85, 85, 68.69 (`joined_short`) | -18.2 / 11.9 | -2.0 |
| s1167 xf1500 (`f83cf3566727`) | 311.45 | 85, 85 (of 87.34; `slice_trimmed_tail` warned), 85, 60.95 (`joined_short`) | -17.3 / 10.4 | -2.0 |
| s1166 xf3000 (`ef47c7b6684d`) | 314.68 | as s1166 | -18.2 / 11.8 | -2.1 |

**Generated lengths:** the server keeps no intermediate file, so the lengths past
85 s are inferred. Each section's denoise passes are a multiple of 30 (30 steps
times about 4.2 s chunks), which fits all three known lengths (60.95, 68.69 and
87.34 s). On that model: verse_1 is 31 chunks in both draws (about 125-128 s, the
ceiling). chorus_1 is 25 chunks at s1166 (about 100-107 s). verse_2 is 26 chunks at
s1166 (about 104-112 s) and 31 at s1167 (about 125-128 s). chorus_2 ended early in
both draws (68.69 and 60.95 s). So the longer lyric overshoots in the verses
(8 verse lines plus a 2-line pre-chorus or bridge) and undershoots in the last
chorus.

**Silence:** silencedetect at -50 dBFS/0.5 s finds nothing in any piece. At
-40 dBFS/0.2 s it finds only the 0.28-0.33 s lead-in at 0 s, three 0.27-0.33 s dips
inside s1166's verse_1 (43-46 s, between phrases), one 0.27 s dip at 82.0 s, single
0.24 s dips at 196 s and 294 s, and each piece's last 1-2 s of decay. These are not
holes.

**Joins** (the level step compares the 5 s before the crossfade with the 5 s after
it; in-section floor = |5 s step| every 5 s inside sections):

| run | crossfade s | level step dB | in-section floor median / p90 / max |
|---|---|---|---|
| s1166 xf1500 | 83.5-85 / 167-168.5 / 250.5-252 | -8.8 / -8.9 / -9.4 | 2.4 / 6.9 / 12.7 |
| s1167 xf1500 | 83.5-85 / 167-168.5 / 250.5-252 | -0.8 / -7.8 / -7.4 | 1.8 / 4.3 / 6.3 |
| s1166 xf3000 | 82-85 / 164-167 / 246-249 | -10.2 / -4.7 / -7.2 | 2.4 / 6.9 / 12.7 |

The negative steps are a full band cut at 85 s running into the next section's own
sparse intro. Each section opens like a new song. The one flat join (s1167, 85 s)
is verse_1's instrumental tail into chorus_1's opening.

**What is sung at each cut** (whisper-small with word timestamps over the 20 s
before each crossfade; sung-lyric ASR is lossy, so read it as where the voice is,
not as a lyric check):

| run | section, cut at | last words heard before the cut | cut verdict |
|---|---|---|---|
| s1166 | verse_1, 85 | "Salt on the glass, I wipe it clear" ends at 80.8 | **lyric lost:** "The only work that matters here" and the 2-line pre-chorus are never sung |
| s1166 | chorus_1, 168.5 | "Every eight seconds, find them there" ends at 157.7 | complete; about 9 s of band after it, then cut mid-music |
| s1166 | verse_2, 252 | bridge sung by 240.2, then a repeat "Somewhere I'll save, somewhere I'll..." at 249.4 | **cut mid-phrase** (a repeated line, level -20 to -25 dB up to the cut) |
| s1167 | verse_1, 85 | pre-chorus "...comes to the door" ends at 77.5 | complete; band tail cut |
| s1167 | chorus_1, 168.5 | post-chorus repeat "...I'm turning for you" ends at 162.0 | complete. The dropped 2.34 s tail is band only, more than 6 s after the last word: **no phrase cut**, but the section's own ending is replaced by the 400 ms fade |
| s1167 | verse_2, 252 | "Somewhere a sail / a hand / a light..." at 241.8-249.8; "they understand" heard inside the crossfade (250.5-252) | **last line lands on the cut** |
| both | chorus_2, end | "One hundred stairs and twelve more still" ends at 315.6 / 308.8; level -33, then -54 dBFS within 1 s | **a real ending:** the lyric's last line, then a decay |

**Tempo** (`analyze_beats` per section, crossfades excluded; 72 BPM asked): only 4
of 8 xf1500 sections give an onset pulse. s1166 chorus_1 and verse_2 read 84.5 and
87.0 BPM (the same as the first round's s1166 sections 2 and 3). s1167 chorus_1 and
verse_2 read 92.3 and 77.9 BPM. The rest fall back to loudness peaks (83-140 BPM,
unreliable). Steering to 72 changes nothing. Music 3 does not hold 72, and the tempo
moves between sections by 3-14 BPM where it can be read.

**Key** (a whole-section chroma against Krumhansl profiles: crude, indicative only;
D minor asked). s1166 reads F major/D minor (the relative pair), Bb major/G minor,
D major, then D major/minor. s1167 reads F major, D major/B minor, C major (0.90),
then A major (0.80). The clearest key change at a seam is s1167's last join: the
10 s before it reads C major (0.95), and the 10 s after it reads A major (0.81).
That goes to the ear.

**xf3000 against xf1500:** the sections are sample-identical (the first 80 s differ
by 0.0), so only the joins differ. The file is 4.5 s shorter. The steps are -10.2 /
-4.7 / -7.2 dB against -8.8 / -8.9 / -9.4. A longer fade does not hide a band
dropping to an intro, and the intro still arrives.

**Wall time on MPS:** 40.2, 39.1 and 39.2 min per music job (four sections, encode
174-375 s and denoise 168-345 s per section, 0.4 s a pass). 4.1 and 3.8 min per
narration job.

**Fix options for the long-section cut** (not made here):
1. Give `audio_duration` less headroom than 1.5x (for example 1.1x), so a long
   lyric is squeezed rather than overrun. That is untested, and Music 3 may then
   end sections early again.
2. Have `slice_audio` (or music-long) warn when the dropped remainder of a
   `past_end` "stop" slice is loud. The current warning only covers remainders
   under 5% of the slice and 10 s, so a 40 s overrun is silent.
3. Size the lyric per section: here the 8- and 10-line choruses filled 61-107 s,
   while 8 verse lines plus 2 more ran to 104-128 s.

### Music with the 8 s end snap

2026-11-06. Arms `bench/arms/music-snap.json`, record `music-snap.json` (the "wrote
no video" text is the driver's). Same workflow and seeds as the no-snap takes
above, after d1d19120 (`slice_audio` `end_snap_seconds`, `slice_dropped_loud_tail`;
music-long `section_end_snap_seconds` 8). Jobs `2179e0c0c9df` (s1166) and
`d51816c55389` (s1167).

**Verdict: the cut is fixed, the level step is not.**

- **The cut is fixed.** All six cuts moved 0.6-7.0 s back to a quiet window. None
  lands mid-word: each falls after a line's last word or before the next onset.
- **The level step is not fixed.** Four of six joins still drop 7.3-9.7 dB, the same
  as the no-snap takes' 7.4-8.9 dB. The step is the next section's sparse intro, and
  a cut point cannot change that. The one join that improved (s1166 verse_2, -9.4 to
  -1.1 dB) did so because its cut moved 7 s back into a quiet passage.
- **The lyric is still lost.** The snap keeps nothing more. The overrun is lyric
  length, as before. s1166 verse_1 still loses "The only work that matters here" and
  the pre-chorus. s1167 verse_2 now drops "Somewhere a light they understand" whole,
  where the no-snap take cut it mid-line.
- **The warning is right on all six cuts.** Each dropped tail is music still playing,
  0.2-2.1 dB from the kept part's level.

The generation is the same draw as the no-snap takes: same pass counts per section,
and the first 70 s of each file are sample-identical to `ae2e1373cff6` and
`f83cf3566727`. So the no-snap file is the source up to 83.5 s of each section, and
the two can be compared cut for cut.

| run (job) | file s | sections kept s (moved back) | I LUFS / LRA | true peak dBFS |
|---|---|---|---|---|
| s1166 (`2179e0c0c9df`) | 308.76 (was 319.18) | 82.17 (2.83), 84.36 (0.64), 78.05 (6.95), 68.69 (`joined_short`) | -18.2 / 11.9 | -2.3 |
| s1167 (`d51816c55389`) | 297.71 (was 311.45) | 78.94 (6.06), 81.00 (4.00), 81.32 (3.68), 60.95 (`joined_short`) | -17.3 / 10.4 | -2.1 |

**Cuts.** The window level is the quietest 0.2 s RMS window, as the job log
reports it. The section mean is the kept RMS from the warning. Words are from
whisper-small with word timestamps, run on the no-snap file over the 20 s before the
cut (up to 8 s after it where the source reaches that far).

| run, section | cut s (source) | window dBFS / section mean / delta dB | what is around the cut | mid-word? |
|---|---|---|---|---|
| s1166 verse_1 | 82.17 | -51.1 / -18.6 / -32.5 | "...I wipe it clear" ends at 81.2; the next onset is 0.15 s after the cut | no, a gap between lines |
| s1166 chorus_1 | 84.36 | -43.8 / -18.1 / -25.7 | band only; "...find them there" ends at 74.9 | no, a gap in the band |
| s1166 verse_2 | 78.05 | -30.3 / -20.3 / -10.0 | the bridge is complete by 74.3. The band keeps going at about -30 dBFS, with guitar plucks at -21 every 0.7 s. The cut falls between plucks, 0.85 s before the bridge repeat ("Somewhere...") comes in | no, but it is not a gap either: the band is playing |
| s1167 verse_1 | 78.94 | -35.9 / -21.1 / -14.8 | the pre-chorus "...comes to the door" ends at 77.9 | no, after the line |
| s1167 chorus_1 | 81.00 | -37.9 / -15.0 / -22.9 | "...I'm turning for you" ends at 79.1; band after that | no, a gap in the band |
| s1167 verse_2 | 81.32 | -31.8 / -17.5 / -14.3 | "Somewhere a sail, somewhere a hand" is sung. The last line's "Somewhere" starts 0.1-0.2 s after the cut (onset at -9.5 dBFS) | no, between lines; the last line is dropped |

Whisper places s1166 verse_2's "Somewhere" across the cut (from 244.25 s in the
no-snap file). A 50 ms level profile puts the voice's onset at 245.9 s, after the cut
at 245.05 s, so whisper's start time is early. Whisper run on the new files' last
8 s before each cut hears no partial word. The one exception is s1166 chorus_1, where
it hallucinates on band-only audio.

**Joins** (the same method as the no-snap table above: 5 s before the crossfade
against 5 s after it. The same script reproduces that table's no-snap steps
exactly):

| run | crossfade s (file) | level step dB | no-snap step dB | in-section floor median / p90 / max |
|---|---|---|---|---|
| s1166 join 1 (verse_1 into chorus_1) | 80.67-82.17 | -9.7 | -8.8 | 2.0 / 5.5 / 9.1 |
| s1166 join 2 (chorus_1 into verse_2) | 163.53-165.03 | -7.4 | -8.9 | |
| s1166 join 3 (verse_2 into chorus_2) | 240.08-241.58 | **-1.1** | -9.4 | |
| s1167 join 1 | 77.44-78.94 | -1.5 | -0.8 | 1.3 / 4.6 / 7.3 |
| s1167 join 2 | 156.94-158.44 | -9.4 | -7.8 | |
| s1167 join 3 | 236.76-238.26 | -7.3 | -7.4 | |

(The floors are from this script, the same on the snap and no-snap files. The table
above used a different window, which gave 2.4/6.9/12.7 and 1.8/4.3/6.3.) Moving the
cut a few seconds earlier moves it from one point in a full band to another. Each
following section still opens like a new song, so the step stays. s1166 join 3 is
flat only because verse_2's band thins to -30 dBFS in its last 7 s.

**Silence:** silencedetect at -50 dBFS/0.5 s finds nothing in either file. At
-40 dBFS/0.2 s it finds only the lead-in, the same in-section dips as the no-snap
takes (s1166 at 43-46, 192-193 and 284 s; s1167 one 0.83 s dip at 21.3 s, which is
also in `f83cf3566727` and is not a join), and each file's last 1-2 s of decay. No
hole is at a join.

**Warnings (GET /api/jobs/<id>):** each job has three `slice_dropped_loud_tail`
(one per snapped section) and one `joined_short`.

| run, section | dropped s | dropped / kept RMS dBFS | right? |
|---|---|---|---|
| s1166 verse_1 | 45.99 | -17.8 / -18.6 | yes: a lyric line and the pre-chorus are lost |
| s1166 chorus_1 | 16.81 | -16.8 / -18.1 | yes: music is playing. Up to 85 s that is band only |
| s1166 verse_2 | 29.60 | -19.2 / -20.3 | yes: a bridge repeat is lost |
| s1167 verse_1 | 49.22 | -21.3 / -21.1 | yes: music is playing. The lyric is complete |
| s1167 chorus_1 | 6.34 | -17.1 / -15.0 | yes: band only, which includes the section's own ending |
| s1167 verse_2 | 46.84 | -15.9 / -17.5 | yes: "Somewhere a light they understand" is lost |

The server keeps no intermediate files, so whatever lies past 85 s of source cannot
be heard. "Right" means the claim that the tail is still playing. `joined_short`
names the three snapped sections apart from the one that ended early (chorus_2,
68.69 / 60.95 s), and the shortfall is 26.74 / 37.79 s against 335.5. One wording
nit: the warning says the slice "cut it mid-signal at 82.17 s" even when the snap
moved that cut to a -51 dBFS gap. The tail was mid-signal; the cut was not.

**What is left for the level step** (not made here): the step is in the generation,
not the cut. Only verse_1's caption asks for a sparse opening, yet Music 3 opens
every section like a new song. The levers are a caption that asks the next section
to open at full band (untested), a `match_levels` or a short gain ramp across each
join, or a shorter lyric, so each section ends on its own decay before 85 s. The record's fix option 3 (size the lyric per section) is the one
that also stops the lyric loss.

### Outputs (mini-ai `~/bench-workspace/outputs/`)

| arm | job | file |
|---|---|---|
| s6-music-full-335s-s1166 | `ae2e1373cff6` | `BenchS6MusicLongFull/20261106-024659-f8973042/final/BenchS6MusicLongFull-piece.0-0.0.mp3` |
| s6-music-full-335s-s1167 | `f83cf3566727` | `BenchS6MusicLongFull/20261106-032709-655afa0d/final/BenchS6MusicLongFull-piece.0-0.0.mp3` |
| s6-music-full-335s-xf3000-s1166 | `ef47c7b6684d` | `BenchS6MusicLongFull/20261106-040613-0ce22d5b/final/BenchS6MusicLongFull-piece.0-0.0.mp3` |
| s6-narr-long-t37-wps3-s1166 | `847ccb839875` | `BenchS6NarrationLong-t37/20261106-044527-c46db14f/final/BenchS6NarrationLong-t37-narration.0-0.0.wav` |
| s6-narr-long-t37-wps3-s1167 | `4467e6380276` | `BenchS6NarrationLong-t37/20261106-044934-a03a36cc/final/BenchS6NarrationLong-t37-narration.0-0.0.wav` |
| s6-music-snap8-335s-s1166 | `2179e0c0c9df` | `BenchS6MusicLongFull/20261106-081846-f8973042/final/BenchS6MusicLongFull-piece.0-0.0.mp3` |
| s6-music-snap8-335s-s1167 | `d51816c55389` | `BenchS6MusicLongFull/20261106-085848-655afa0d/final/BenchS6MusicLongFull-piece.0-0.0.mp3` |

## Reference A/B (#1384 stage A, #1386)

Whether the narrator's flat read comes from the synthetic reference voice or from
sampling. Workflow `bench/workflows/narration-reference-ab.json`, arms
`bench/arms/narration-reference-ab.json`, workspace `bench`, mini-ai (MPS). One take:
the Gettysburg Address's first 102 words ("Four score ... that we should do this."),
Audio8-TTS-Realistic-0.6b (revision `1e857568`) through the voice-clone call, seed
1166 in every arm.

**No verdict.** #1384 closed not planned on 2026-11-16 without an ear verdict, and
stage B (#1387) was not built. The measurements below stand as recorded.

### References

- **synthetic** `asset:bench/narrator.wav`: Audio8's own default voice saying "The
  tide comes in twice a day, and the lamp has to be ready for both."
  (`bench/workflows/narrator-reference-s6.json`, seed 1166), made on mini-ai, since
  `drill-1311-2`'s voice-ref is on lem. Job `8af43ac5cc4e`: 4.41 s, 44100 Hz mono,
  -22.8 LUFS, peak -7.4 dBFS.
- **human** `asset:bench/narrator-human.wav`: John Greenman's public-domain LibriVox
  reading of the Gettysburg Address, from
  <https://archive.org/download/gettysburg_johng_librivox/gettysburg_address_64kb.mp3>
  (item <https://archive.org/details/gettysburg_johng_librivox>). It was fetched over
  https by `slice_audio` (through `validate_url()`) and cut to 80.7-90.65 s (9.95 s,
  22050 Hz mono, -22.1 LUFS, peak -1.0 dBFS). Those bounds were placed from whisper
  word timings (job `99a2840ebbff`: the sentence spans 81.2-90.28 s, with the
  neighbours ending at 80.14 s and starting at 91.76 s). Transcript: "The brave men,
  living and dead, who struggled here have consecrated it, far above our poor power to
  add or detract." Job `5a4392f18673`, `bench/workflows/narrator-human-librivox.json`.
  This is the second cut; see *Why the human cut changed*.
- **sampling**: the synthetic reference with `generate_kwargs` `{"temperature": 1.0}`.
  The effective default is **0.7** (`generation_config.json` at `1e857568`: `do_sample`
  true, temperature 0.7, top_p 0.9, top_k 50; the vendored `generate()` falls back to
  the same values). The other two arms pass an empty `generate_kwargs`, which is the
  default sampling.

### Arms

Words/s is 102 words over the duration. ECAPA is the cosine similarity
(speechbrain `spkrec-ecapa-voxceleb`) between the take and its own reference.

| arm | job | duration | words/s | LUFS | ECAPA vs own reference |
|---|---|---|---|---|---|
| ref-ab-synthetic-s1166 | `89bf643d0511` | 36.04 s | 2.83 | -24.4 | 0.853 |
| ref-ab-human-s1166 | `4526d59b8bd9` | 38.96 s | 2.62 | -25.2 | 0.776 |
| ref-ab-sampling-t1.0-s1166 | `281e0c23f412` | 35.76 s | 2.85 | -24.2 | 0.854 |

2026-11-16, mini-ai @ `2d669aa7` (after #1396's `_rope` fix; arm 2 re-run @
`53f8172f`), MPS Apple M5 Pro. Each
job wrote one 44100 Hz mono wav in about 40-45 s. LUFS is ffmpeg `ebur128`
integrated, silence included. The files were copied off mini-ai and measured on the
Mac, and no extra GPU job was run.

- **The two references are different speakers:** their ECAPA cosine is 0.07. So arm 2
  is a different voice, not only a different delivery, and its lower similarity to
  its own reference (0.78 against 0.85) can't be read as flatness. A 22 kHz, 64 kbps
  LibriVox source is also a harder clone target than Audio8's own voice.
- **Arm 3 changes the draws but not the numbers.** Temperature 1.0 gives a different
  take (0.28 s shorter), with the same pace, level and similarity as arm 1.
- **Pace:** the human arm is 7% slower (2.62 against 2.83 words/s). That is the only
  measured move toward Don's "a titch rushed". Whether it is less flat is for the ear.

Listening order for Don: arm 1, then arm 2, then arm 3 (gallery names
`BenchNarrationReferenceAB/<run>/final/BenchNarrationReferenceAB-speak.0-0.0.wav`,
with runs `20261116-172242-efa1dba3`, `20261116-205133-8a54642f` and
`20261116-172430-26632449`, in workspace `bench` on mini-ai).

### Why the human cut changed

The first human cut, 91.3-100.1 s ("The world will little note, nor long remember what
we say here, but it can never forget what they did here.", job `f15afd0703d1`), made
Audio8 drop a clause of the passage: `templates/check-script` found line 4 of 5 short
(similarity 0.53) on both seed 1166 (job `4b776f23cf9e`, the first arm 2) and seed 1167
(job `f7d51a00f3ca`), the same clause both times. A reference that loses words on two
seeds would compare a broken take with two whole ones, so it was replaced rather than
accepted. The plan fixes only "5-10 s of a LibriVox reading", not which sentence. With
the second cut, arm 2 at seed 1166 passes `check-script` with all five lines at
similarity 1.0 and no findings (check job `9b120bc9d204`); the tester found arms 1 and 3
already clean. The old arm 2's numbers (37.57 s, 2.71 words/s, -26.6 LUFS, ECAPA 0.754
against cut 1) are superseded.

## Reference length: 3 s, 8 s or 18 s (#2147, #2191, #2192)

Does a longer Audio8 reference clone a voice better? The gate, the reference cuts and the
clip list were committed before any arm ran, in `audio8-reference-length.md`. Ranked
2026-12-24; lem, `Edge0/Audio8-TTS-Realistic-0.6b`, 90 clips: 5 references x 2 voices x 3 lines x
seeds 11, 22, 33.

**Verdict: no clear winner, so the 5-10 s advice stays.** No length passes the gate. This
covers these two voices only, both public-domain LibriVox readers of one text.

### Don's blind ranking

Seed 22, six groups (one voice and line each), three clips a group under shuffled names.
He gave one answer for the whole set: "c is most natural. and most like reference i think
(hard to tell)", then "they all followed the same pattern as far as i could hear". So c is
first for likeness and naturalness in every group. **His confidence is low.** He didn't
rank a against b, and named no least natural clip.

The key, from listening job `3b3c4cd3562d`:

| Group | Voice, line | a | b | c (his pick) |
|---|---|---|---|---|
| 1 | Greenman 1 | medium A | long | **short A** |
| 2 | Greenman 2 | medium A | long | **short A** |
| 3 | Greenman 3 | short A | long | **medium A** |
| 4 | LAW 1 | medium A | long | **short A** |
| 5 | LAW 2 | medium A | short A | **long** |
| 6 | LAW 3 | long | medium A | **short A** |

c was not one length: it was short A four times, medium A once and long once. The same
letter every time may therefore be a habit of position, or no difference he could hear,
as much as a liking for short references.

### Scores

Mean ECAPA similarity to a held-out clip of the same reader (min-max), 9 clips a cell.
The ceiling, the held-out clip against the same reader's real long cut, is 0.776 for
Greenman and 0.816 for LAW (job `acfe73bfdb76`).

| Arm | Greenman | words/s | Job | LAW | words/s | Job |
|---|---|---|---|---|---|---|
| short A | 0.563 (0.524-0.610) | 2.28 | `a69b5adbdbf0` | 0.662 (0.632-0.689) | 2.99 | `261cce296208` |
| medium A | 0.620 (0.578-0.650) | 2.43 | `011d9e86e4c8` | 0.720 (0.703-0.757) | 3.06 | `1d683eea2500` |
| long | 0.662 (0.647-0.675) | 2.30 | `a3e99174168b` | 0.721 (0.705-0.732) | 2.99 | `ab13b9e1a728` |
| short B | 0.528 (0.488-0.584) | 2.49 | `68e19d2a1f12` | 0.676 (0.630-0.725) | 2.94 | `885a0f3bc2b1` |
| medium B | 0.587 (0.534-0.636) | 2.23 | `691a89656119` | 0.707 (0.680-0.741) | 2.74 | `31fabe50e733` |

No clip of the 90 dropped or inserted a word. Against the other reader's held-out clip,
every arm's mean is between -0.094 and 0.037.

### The gate

| Condition | short A | medium A | long |
|---|---|---|---|
| First for likeness on 2 of 3 lines, both voices | yes (2, 2) | no (1, 0) | no (0, 1) |
| Not his least natural pick | none named | none named | none named |
| Loses no more words than medium A | yes (0) | yes (0) | yes (0) |
| Mean similarity not below medium A's | **no** (-0.058, -0.059) | - | yes (+0.042, +0.001) |

- **Ear and score disagree.** Short A is the pick he made most often and scores lowest of
  the three A arms for both voices.
- **"About 3 s is too short" is not recorded either.** That needed short A ranked last for
  both voices, and it was not. So this gives no reason to re-cut the show clips of about
  3 s.
- **Against the wording effect** (A against B at one length: Greenman 0.034 short and
  0.033 medium, LAW 0.015 and 0.014): the score's rise from short A to medium A is larger
  than wording for both voices. The rise from medium A to long is larger for Greenman only;
  for LAW, +0.001 is not a finding.

### Overlap and cost

- **Medium A and medium B share 0 s for both voices**, so the wording check holds at about
  8 s too. The plan's second voice, the Director, was turned away by its stop rule (about
  5.7 s of speech where it needed 11 s), so there is no Director overlap to report. LAW
  replaced that voice.
- **A long reference costs speech.** The reference shares the model's 2,048 positions
  (about 95 s) with the line, at about 21.5 a second: 18 s takes about 390 of them against
  about 170 for 8 s, which takes about 10 s off the longest line one call can speak.
