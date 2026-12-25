# Face performance onto a cast still: Ref2VA probe (#2203 stage 1, #2214)

**Status: A1 (the performer as a reference video) passes the gate as written, at both seeds. A2
(the performer as a guide) fails it at both. But the control, given only words and the held
soundtrack, hit more beats than A1 at about a quarter of the time, so this pass does not show that
the footage adds anything.** The lip-sync-by-eye part was read from stills; Don's viewing of the
linked clips settles it.

Frame reads are an agent's (claude-opus-5-6, anthropic).

## Question

Can H3 Ref2VA put a close-up face performance (smile, blink, look away, head turn, eyebrows) on a
cast character in a new scene, using only what dw already has?

**Limit of the answer.** The performer is an H3-generated clip, not filmed footage. A pass shows
only that H3 can carry H3's own acting onto a cast still, which may be easier than a real person's.

## Setup

lem, 2x RTX 3090, dw 0.28.0-alpha.1 (`develop` at `cb61f3eb`), workspace `bench`, 2026-12-25.

Workflow: `bench/workflows/face-performance.json`, saved in the workspace as `face-performance`. It
is `motion-transfer` (#1946) with its settings unchanged, plus `guides` and `hold_audio`:
MiniMax-H3 Ref2VA, 960x544, 124 frames, 24 fps, int4 SDNQ, turbo ref2v LoRA
(`minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors`), 9 steps, sparse attention (tau 0.5,
top-k 0.15), video shift 12, audio shift 3.

| Arm | `motion` | `guides` | Prompt |
|---|---|---|---|
| A1 footage | the performer clip | `[]` | follow `<Video 1>` beat for beat |
| A2 guide | null | the performer clip at frame 0, full length | the scene, no beats |
| A3 control | null | `[]` | the scene, the five beats in words, in order, with no times |

All six runs hold the performer's soundtrack (`hold_audio`). `get_job_workflow` on the six jobs
shows they differ only in `motion`, `guides`, `prompt` and `seed`. Seeds are 2203 and 2204.

### Fixtures

- Cast still: `asset:cast/mara-face.png`.
- Performer: `asset:bench/2203/performer.mp4`, take 2 of 2 on `templates/minimax/video-with-audio`
  (job `e3e12e9082f6`, seed 2204, 87 s). A woman in her 60s, short silver hair, yellow sweater, teal
  backdrop. Take 1 (job `d334dae511a8`, seed 2203, 116 s) was rejected: bust framing, eyes shut for
  frames 5-27, no clear look away.

The performer's beats, read by eye before any arm ran. Directions are as seen on screen.

| # | Beat | Frame | What is seen |
|---|---|---|---|
| 1 | Clear smile | 36 | clear at 36-40, held to about 50 |
| 2 | Slow blink | 43 | closed 42-44, open by 48 |
| 3 | Eyes away, head still | 68 | eyes to screen right from 66; the head follows from about 70 |
| 4 | Head turn | 86 | to screen left from 80, near profile 90-104 |
| 5 | Back to camera, eyebrows raised | 111 | returning at 107, brows up from 109, held to the end |

Eye closures at 2-11, 20-22 and 78 are in the clip but are not beats.

### Gate

An arm passes only if all of these hold at both seeds:

1. Beats: at least 4 of 5 within 12 frames of the performer's, by eye.
2. Lip sync: `measure_lip_sync` no worse than A3 at the same seed, with no tolerance, and no visible
   mismatch.
3. Identity: SFace median against the cast still no more than 0.05 below A3 at the same seed.
4. No leak of the performer's face, silver hair, yellow sweater or teal backdrop.

## Prompts (verbatim, written before any arm job ran)

### A1 footage: `motion` = the performer clip, `guides` = `[]`

This is also the workflow's default prompt.

```text
subject_definitions:
<Picture 1> is Mara Kade, a woman in her thirties shown in close-up: black hair pulled back tight into a single long braid, brown eyes, small silver stud earrings, and an orange hi-vis work jacket with silver reflective stripes over a navy fleece collar.
<Video 1> is a performance reference: close-up footage of a different person, a woman in her sixties with short silver hair and a yellow sweater in front of a plain teal backdrop, speaking one line. It carries movement only.

detailed_description:
The target video is in realistic photographic style. [Shot 1]
CHANGE: <Picture 1> (Mara Kade) performs the movement shown in <Video 1>, beat for beat: every expression, blink, look, head turn and lift of the eyebrows of the woman in <Video 1> is Mara's at the same moment, with the same timing, the same head angle and the same place in frame. Mara speaks to the camera: <d>[English] I told them the river would come back, and they laughed at me, but look at it now, just look at that. Would you believe it?</d> She is framed in a head-and-shoulders close-up on the wet concrete walkway along the top of a dam at overcast midday, a yellow steel railing behind her and grey water and forested hills beyond it. The camera is static and locked off: it does not move, pan or zoom.
PRESERVE: Mara is exactly the woman in <Picture 1>, with the same face, black braid, earrings, orange hi-vis jacket and navy collar, in every frame. Her appearance comes only from <Picture 1>: nothing of the woman in <Video 1> appears, not her face, her age, her silver hair or her yellow sweater, and nothing of the teal backdrop.
Consistency: one continuous shot with no cut or flicker; her identity and clothing are identical in every frame.

overall_soundscape:
Mara's voice, close and clear, over a quiet background.

non_diegetic_music:
None.
```

### A2 guide: `motion` = null, `guides` = `[{"video": "asset:bench/2203/performer.mp4", "frame": 0}]`

```text
subject_definitions:
<Picture 1> is Mara Kade, a woman in her thirties shown in close-up: black hair pulled back tight into a single long braid, brown eyes, small silver stud earrings, and an orange hi-vis work jacket with silver reflective stripes over a navy fleece collar.

detailed_description:
The target video is in realistic photographic style. [Shot 1]
<Picture 1> (Mara Kade) speaks to the camera: <d>[English] I told them the river would come back, and they laughed at me, but look at it now, just look at that. Would you believe it?</d> She is framed in a head-and-shoulders close-up on the wet concrete walkway along the top of a dam at overcast midday, a yellow steel railing behind her and grey water and forested hills beyond it. The camera is static and locked off: it does not move, pan or zoom.
PRESERVE: Mara is exactly the woman in <Picture 1>, with the same face, black braid, earrings, orange hi-vis jacket and navy collar, in every frame. Her appearance comes only from <Picture 1>: nothing of any other performer appears, not an older woman's face, silver hair or a yellow sweater, and nothing of a teal backdrop.
Consistency: one continuous shot with no cut or flicker; her identity and clothing are identical in every frame.

overall_soundscape:
Mara's voice, close and clear, over a quiet background.

non_diegetic_music:
None.
```

### A3 control: `motion` = null, `guides` = `[]`

```text
subject_definitions:
<Picture 1> is Mara Kade, a woman in her thirties shown in close-up: black hair pulled back tight into a single long braid, brown eyes, small silver stud earrings, and an orange hi-vis work jacket with silver reflective stripes over a navy fleece collar.

detailed_description:
The target video is in realistic photographic style. [Shot 1]
<Picture 1> (Mara Kade) speaks to the camera: <d>[English] I told them the river would come back, and they laughed at me, but look at it now, just look at that. Would you believe it?</d> While she speaks she gives five clear, separate beats, in this order: first she breaks into a clear smile; then she closes her eyes in one slow, deliberate blink and opens them; then her eyes look away toward the right side of the frame while her head stays still; then she turns her head toward the left side of the frame, almost into profile; and finally she turns back to face the camera with her eyebrows raised. She is framed in a head-and-shoulders close-up on the wet concrete walkway along the top of a dam at overcast midday, a yellow steel railing behind her and grey water and forested hills beyond it. The camera is static and locked off: it does not move, pan or zoom.
PRESERVE: Mara is exactly the woman in <Picture 1>, with the same face, black braid, earrings, orange hi-vis jacket and navy collar, in every frame.
Consistency: one continuous shot with no cut or flicker; her identity and clothing are identical in every frame.

overall_soundscape:
Mara's voice, close and clear, over a quiet background.

non_diegetic_music:
None.
```

## Runs

Quotes before any run were 15.3 min (A1), 7.6 min (A2) and 3.8 min (A3) a run. The A2 and A3 jobs were
acknowledged at 10.8 and 7.6 min instead: the first A1 run had by then raised every arm's quote (#2217,
since fixed). All six succeeded, and each output is 960x544, 124 frames, 24 fps, 5.17 s, with a stereo soundtrack. The six soundtracks are the same
samples (one `pcm_sha256`). Output: `face-performance/<run id>/final/FacePerformance-face_performance.0-0.0.mp4`.

| Run | Job | Run id | Card | Wall |
|---|---|---|---|---|
| A1 2203 | `e16f3b14509d` | `20261225-202859-64386a94` | cuda:0 | 781 s (encode 87, denoise 663, decode 20) |
| A1 2204 | `d9202d18dca5` | `20261225-202901-304221ac` | cuda:1 | 896 s |
| A2 2203 | `4c46439f82cd` | `20261225-204237-88ede24c` | cuda:0 | 400 s |
| A2 2204 | `5ab28472f944` | `20261225-204352-0b591a96` | cuda:1 | 446 s |
| A3 2203 | `1f86b700287b` | `20261225-204917-bfb98a49` | cuda:0 | 187 s |
| A3 2204 | `8cefeb0d7a59` | `20261225-205118-61a8eed9` | cuda:1 | 197 s |

### Beats

The frame is where the beat was read; ✓ is within 12 frames of the performer's. Frames were sampled
around each beat, not read one by one, so a frame here is good to a few frames.

| Beat (performer's frame) | A1 2203 | A1 2204 | A2 2203 | A2 2204 | A3 2203 | A3 2204 |
|---|---|---|---|---|---|---|
| 1 smile (36) | ✓ 40 | ✓ 40 | ✓ 36 | ✓ 36 | ✓ 40 | ✓ 40 |
| 2 blink (43) | ✓ 46 | ✓ 46 | ✓ 43 | ✓ 43 | ✓ 46 | ✓ 46 |
| 3 eyes away (68) | ✗ | ✗ | ✓ 68 | ✓ 68 | ✓ 71 | ✓ 71 |
| 4 head turn (86) | ✓ 88 | ✓ 88 | ✓ 86 | ✓ 86 | ✓ 88 | ✓ 88 |
| 5 back, brows up (111) | ✓ 111 | ✓ 112 | ✓ 111 | ✓ 111 | ✓ 112 | ✓ 112 |
| **On time** | **4 of 5** | **4 of 5** | **5 of 5** | **5 of 5** | **5 of 5** | **5 of 5** |

A1 misses the same beat at both seeds: where the performer looks aside, Mara lowers her lids and
faces the camera with her eyes on it and her brows raised. A2's beats are the performer's own,
because the clip is the performer (see Leaks).

### Lip sync

Job `a29ec4afa6e6` (run `FacePerformanceLips/20261225-210018-3878bbaf`): `measure_lip_sync` with the
performer's soundtrack as `audio`. A face was found in 124 of 124 frames of every clip.

| Clip | Correlation | Lag | Off A3, same seed |
|---|---|---|---|
| performer | 0.179 | 0.042 s | |
| A1 2203 | 0.266 | 0 s | +0.018 ✓ |
| A1 2204 | 0.262 | 0 s | +0.057 ✓ |
| A2 2203 | 0.188 | 0.042 s | -0.060 ✗ |
| A2 2204 | 0.195 | 0.042 s | -0.010 ✗ |
| A3 2203 | 0.248 | 0 s | |
| A3 2204 | 0.205 | 0 s | |

The performer itself scores lowest, so on this line the number separates clips weakly. By eye no
mismatch was seen in A1, but that was read from stills, not from playback.

### Identity (SFace)

Job `211399c493fc` (run `FacePerformanceScores/20261225-205858-0ce4eda5`): `analyze_face_drift`, 8
frames sampled per clip. A face was found in all 8 of every clip, so no frame was dropped from a
median. The job then failed at its lip-sync step, after these scores were saved; the lip-sync job
above is the rerun of that step alone, with `audio` passed explicitly.

| Clip | Against the cast still: median | Min | Off A3's median | Against the performer (frame 58): median | Min |
|---|---|---|---|---|---|
| performer | 0.029 | -0.054 | | 0.785 | 0.413 |
| A1 2203 | 0.325 | 0.235 | -0.014 ✓ | 0.205 | 0.179 |
| A1 2204 | 0.314 | 0.240 | +0.002 ✓ | 0.205 | 0.173 |
| A2 2203 | 0.029 | -0.066 | -0.310 ✗ | 0.838 | 0.413 |
| A2 2204 | 0.021 | -0.051 | -0.291 ✗ | 0.816 | 0.432 |
| A3 2203 | 0.339 | 0.288 | | 0.194 | 0.173 |
| A3 2204 | 0.312 | 0.221 | | 0.152 | 0.131 |

A1's margins are inside the 0.016 median floor (`face-encode-floor.md`), so A1 and A3 hold identity
equally. Every A1 and A3 median is under the task's 0.363 same-person threshold, the control's too.

### Leaks

- A1: none seen at either seed. Mara, her braid, orange jacket and the dam walkway hold throughout.
  A1 scores slightly higher against the performer than A3 does (+0.011 and +0.053), still far below
  the performer's own 0.785.
- A2: total. Both clips are the performer: her face, silver hair, yellow sweater and teal backdrop.
  Neither the cast still nor the prompt's scene appears.
- A3: none seen.

## Gate verdicts

| Arm | Beats | Lip sync | Identity | No leak | Verdict |
|---|---|---|---|---|---|
| A1 footage | ✓ 4/5, 4/5 | ✓ number; stills only by eye | ✓ | ✓ | **pass** |
| A2 guide | ✓ 5/5, 5/5 | ✗ | ✗ | ✗ | **fail** |

## Conclusion

- **A2 is out.** A full-length guide hands back the performer, as the plan expected.
- **A1 passes as written**, on a generated performer.
- **The pass is weak evidence for footage.** A3 named the beats in order with no times, and landed
  all five on time at both seeds; A1 landed four. A3 took 187-197 s against A1's 781-896 s. All arms
  held the performer's soundtrack, so the timing may come from the audio, or from H3 pacing a line
  this way whenever it is asked for these beats: the performer clip was itself made by H3. This
  probe has no arm without the held audio, so it can't tell which.
- **What a next check has to answer.** By the plan, a pass gives the prompt pattern its own plan,
  starting with one check on real footage. That check needs the words-only control beside it, or a
  pass will again not show what the footage adds.
- The Face Motion LoRA (step 2 of #2203) stays unapproved.
