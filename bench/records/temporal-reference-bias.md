# Temporal reference bias: does H3 ref2va follow a reference's cuts? (#1988 stage A, #1993)

**Status: done. Verdict: drift** (stage A); **arm 1: gate not met** (stage B, see Arm 1). Seed 1946 moved both cuts by 12-14 frames; seed 1947 could not run (see
Runs). The fixture's beat frames and the arm-0 prompt below were written before any arm job ran.
Frame reads are an agent's (claude-opus-5-5, anthropic).

## Question

When the motion reference (`<Video 1>`) is a multi-shot clip with hard cuts, does MiniMax-H3 ref2va put its
own cuts on the same frames, natively, with the prompt only describing the shot list? If both seeds land
both cuts within 2 frames, stage B (a temporal bias on the reference) is not needed.

**Stop rule (plan v2).** Both seeds land both cuts within 2 frames: "native follows", stage B is dropped and
#1988 goes to close-out as not needed. Otherwise: "drift", and stage B goes back to Don as a `spend` ask
with the measured lem time. Stage B is not built or filed from this record.

## Setup

- lem, 2x RTX 3090 24 GB, workspace `bench`, 2026-12-17 (UTC), develop @ d922cbf9 deployed,
  server 0.25.0-alpha.1.
- Arm 0 runs `bench/workflows/motion-transfer.json` unedited, served as `motion-transfer` in `bench`,
  in #1947's A2 shape (footage as `<Video 1>`, `subject: asset:cast/mara-body.png`), with
  `attention_backend: null` (dense) and seeds 1946 and 1947. Everything else is the workflow's
  defaults: 124 frames, 960x544, 9 steps, video_shift 12, audio_shift 3, turbo ref2v LoRA, int4,
  motion reference at 24 fps with `audio: null`.

### Fixture: `asset:bench/1988/cuts.mp4`

Three H3 text-to-video shots of #1947's performer look (tall, lean, bald, short dark beard, yellow
T-shirt, black shorts, white sneakers, plain teal backdrop, grey floor), each from
`templates/minimax/video-with-audio`, 5 steps, sparse, seed 1988, 124 frames at 960x544, cuda:0:

| Shot | Framing | Job | Run | Denoise | Wall |
|---|---|---|---|---|---|
| 1 | wide, full body: right-arm snap up | `7a11e6cddee7` | `20261217-032813-69652063` | 44.5 s | 89 s |
| 2 | medium, waist up: fast spin, arms flung wide | `c6252255a2df` | `20261217-032941-630e8138` | 43.7 s | 78 s |
| 3 | close-up, face and hands: head snap and clap | `bd283c9e2e47` | `20261217-033059-ac1bdf2f` | 44.0 s | 78 s |

Shot prompts (verbatim, from each job's arguments):

Shot 1:

```
The target video is in realistic photographic style. [Shot 1] A static, locked-off wide shot frames one man in full body, head to feet, standing in the centre of an empty studio in front of a plain, seamless teal backdrop with a flat grey floor. He is tall and lean, with a clean-shaven head, a short dark beard, a bright yellow T-shirt, black athletic shorts and white sneakers. He stands still with his arms at his sides for one second, then in one sharp, sudden snap throws his right arm straight up above his head and holds it there; a moment later he snaps it back down to his side just as fast. His whole body stays inside the frame the whole time. The camera does not move, pan or zoom at any point, and the teal backdrop stays plain and empty.

overall_soundscape:
A quiet studio room tone, with the soft squeak of sneakers on the floor.

non_diegetic_music:
A steady upbeat electronic beat at about 120 BPM, a kick drum on every beat.
```

Shot 2:

```
The target video is in realistic photographic style. [Shot 1] A static, locked-off medium shot frames one man from the waist up, in the centre of an empty studio in front of a plain, seamless teal backdrop. He is tall and lean, with a clean-shaven head, a short dark beard and a bright yellow T-shirt. He faces the camera for one second, then spins quickly on the spot in one fast, full turn, his back to the camera for an instant, and snaps back to face the camera with both arms flung out wide at shoulder height, and holds that pose. He stays inside the frame the whole time. The camera does not move, pan or zoom at any point, and the teal backdrop stays plain and empty.

overall_soundscape:
A quiet studio room tone, with the swish of his shirt as he spins.

non_diegetic_music:
A steady upbeat electronic beat at about 120 BPM, a kick drum on every beat.
```

Shot 3:

```
The target video is in realistic photographic style. [Shot 1] A static, locked-off close-up frames one man's face and his two hands, raised in front of his chest, against a plain, seamless teal backdrop. He has a clean-shaven head, a short dark beard and a bright yellow T-shirt collar. He looks straight into the camera for one second, then in one sharp, sudden movement snaps his head to the right to look off to the side and claps his hands together once, hard, in front of his chin; then he snaps his head back to face the camera. His face and both hands stay inside the frame the whole time. The camera does not move, pan or zoom at any point, and the teal backdrop stays plain and empty.

overall_soundscape:
A quiet studio room tone, and one sharp hand clap.

non_diegetic_music:
A steady upbeat electronic beat at about 120 BPM, a kick drum on every beat.
```

Assembled by one task-only job, `453aa4f81714` (run `bench1988CutsFixture/20261217-033341-c10e40ff`,
8 s): `trim_video` shot 1 from frame 8 for 40 frames, shot 2 from frame 6 for 42, shot 3 from frame 40
for 42; `concat_videos` at 24 fps, `trim_frames: 0`, hard cuts; `detect_cuts` on the join. Result:
124 frames, 24 fps, kept with `keep_output` as `asset:bench/1988/cuts.mp4`.

`detect_cuts` on the fixture reports exactly two cuts, at the frames the plan asks for:

| Cut | Frame | Reason | Histogram correlation | Frame change |
|---|---|---|---|---|
| wide -> medium | 40 | content | 0.8161 | 0.129 |
| medium -> close-up | 82 | content | 0.9126 | 0.1638 |

Its fragments are 0-39 (40 frames), 40-81 (42) and 82-123 (42).

### Fixture beats (fixture frames, read by eye before any arm ran)

| Beat | Shot | Frames | What moves |
|---|---|---|---|
| B1 | wide | 22 -> 30 | right arm (frame left) leaves his side at 22, horizontal at 26, straight overhead by 30, held to the cut |
| B2 | medium | 48 -> 76 | fast spin: turning away from 48, back to camera at 60, turning front at 68-72, facing front with both arms flung wide at 76-80 |
| B3 | close-up | 96 -> 104 | head snaps from three-quarter (looking frame right) to straight at the camera: turned at 96, mid-turn at 100, frontal by 104 |
| B4 | close-up | 96, 108, 116 | hands together (clap) at 96, 108 and 116; apart at 88-92, 112 and 120 |

## Prompt (verbatim, written before any arm job ran)

A2's prompt from `motion-transfer-ref2va.md`, with its "Consistency: one continuous shot with no cut or
flicker..." line replaced by a three-framing shot list that says the shot cuts exactly when `<Video 1>`
cuts. A2's CHANGE sentence "A static, locked-off wide shot: the camera does not move, pan or zoom." and
"her whole body visible head to feet" conflict with the shot list, so they are folded into it: the wide
framing keeps the full body, and the locked-off camera is stated per framing.

```
subject_definitions:
<Picture 1> is Mara Kade, a woman shown in full body, head to feet: dark hair in a single braid, a white hard hat with a head lamp, an orange hi-vis work jacket with silver reflective stripes and a radio on the chest, tan work gloves, navy cargo trousers and black work boots.
<Video 1> is a motion reference: footage of a different person, a bald bearded man in a yellow T-shirt and black shorts, dancing in front of a teal studio backdrop. It carries movement only.

detailed_description:
The target video is in realistic photographic style. [Shot 1]
CHANGE: <Picture 1> (Mara Kade) performs the movement shown in <Video 1>, beat for beat: every pose of the man in <Video 1> is her pose at the same moment, with the same limb positions, the same timing and the same place in frame. She stands in the centre of the frame on the wet concrete walkway along the top of a dam at overcast midday, a waist-high yellow steel railing behind her and grey water and forested hills beyond it. Each framing is static and locked-off: within a framing the camera does not move, pan or zoom.
PRESERVE: Mara is exactly the woman in <Picture 1>, with the same face, braid, hard hat, orange hi-vis jacket, gloves, trousers and boots, in every frame. Her appearance comes only from <Picture 1>: nothing of the man in <Video 1> appears, not his face, his bald head, his beard, his yellow T-shirt, his shorts or his sneakers, and nothing of the teal studio backdrop.
Shot list: three framings, joined by hard cuts. First, a wide shot with her whole body visible head to feet. Then a medium shot from the waist up. Then a close-up on her face and her two hands raised in front of her chest. The shot cuts exactly when <Video 1> cuts: each framing begins on the same frame as the matching framing in <Video 1> and ends on the same frame, with no cut anywhere else. Her identity and clothing are identical in every frame and every framing.

overall_soundscape:
Wind over the dam, distant rushing water, the scuff of boots on wet concrete at each move.

non_diegetic_music:
A steady upbeat electronic beat at about 120 BPM, a kick drum on every beat.
```

## Runs

All on lem, workspace `bench`, `motion-transfer` unedited, `motion` = `asset:bench/1988/cuts.mp4`,
`subject` = `asset:cast/mara-body.png`, `attention_backend: null`, the prompt above. Times are the job's own.

| Run | Job | Card | Status | Wall | Where the time went |
|---|---|---|---|---|---|
| fixture shot 1 (wide) | 7a11e6cddee7 | cuda:0 | succeeded | 89 s | denoise 44.5 s |
| fixture shot 2 (medium) | c6252255a2df | cuda:0 | succeeded | 78 s | denoise 43.7 s |
| fixture shot 3 (close-up) | bd283c9e2e47 | cuda:0 | succeeded | 78 s | denoise 44.0 s |
| fixture assembly | 453aa4f81714 | cuda:0 | succeeded | 8 s | task only |
| arm 0, seed 1946 | 316961c24200 | cuda:0 | succeeded | 1071 s (17.9 min) | load 17.4 s, encode 90.7 s, denoise 938.0 s (8 passes, ~117 s each), decode 21.5 s; host peak 23078 MB |
| arm 0, seed 1947 | ceb0e0763d14 | cuda:1 | failed | ~15 s | CUDA OOM at text-encoder onload |
| arm 0, seed 1947 (rerun) | dd613821df89 | cuda:1 | failed | ~15 s | same |
| arm 0, seed 1947 (rerun) | 98d93cbc51cf | cuda:1 | failed | ~15 s | same |
| cuts, seed 1946 | 3d8ccb97d64a | cuda:0 | succeeded | seconds | `detect_cuts` |
| SFace, seed 1946 | f4fed5042bc8 | cuda:0 | succeeded | 3 s | `templates/face-drift-check` |

Seed 1947 never ran. All three attempts were scheduled on cuda:1, where a process that is not a dw worker
(pid 259257; the workers are 184834 on cuda:0 and 187372 on cuda:1) held 20-23 GiB. The agent may not stop
another program, so it stopped retrying. One seed failing the rule already settles the verdict (stop rule:
*both* seeds must land both cuts), so seed 1947 could only confirm it.

Measured lem time this stage: fixture ~4.2 min, arm 0 one seed 17.9 min, scoring under 1 min.

Output, seed 1946: `motion-transfer/20261217-033515-384be5bd/final/MotionTransfer-motion_transfer.0-0.0.mp4`
(124 frames, 24 fps).

## Cuts

`detect_cuts` on the output (`bench1993CutsArm0s1946/20261217-035405-d09e69da/bench1993CutsArm0s1946-cuts.0-0.json`):

| Cut | Fixture frame | Seed 1946 frame | Off by | Detector |
|---|---|---|---|---|
| wide -> medium | 40 | 54 | +14 | content, hist corr 0.001, frame change 0.274 |
| medium -> close-up | 82 | 94 | +12 | hist corr 0.955, frame change 0.171 |

By eye (frames cut-3..cut+3 at the fixture's cuts and around the output's own):
- 37, 40, 43: still the wide dam shot, continuous. No cut at 40.
- 52, 53: wide, arms out. 54: teal backdrop, medium shot. One clean hard cut, between 53 and 54.
- 79, 82, 85: medium on teal, continuous (mid-spin, then arms opening). No cut at 82.
- 92, 93: medium, arms wide. 94: close-up of a different face. A hard cut between 93 and 94.

The output keeps three shots in the fixture's order with hard cuts, but each one comes 12-14 frames
(about 0.5 s) late. Both cuts are off by more than the rule's 2 frames.

## Beats

Fixture beats against the same frames of the output:

| Beat | Fixture | Seed 1946 |
|---|---|---|
| B1 arm snap | 22 -> 30 | 22 arms down, 26-30 turning away. No arm snap here; arms are wide by 48 |
| B2 spin, back at 60, arms wide at 76-80 | 48 -> 76 | 60 front-on and still; back turned at 76; arms wide 85-93. About +14 late, like the cut |
| B3 head snap | 96 -> 104 | 100 and 104 front-on, no snap seen |
| B4 claps closed | 96, 108, 116 | hands together at 100; open at 104, 108 and 116. Not on the fixture's beats |

The motion runs late along with the framing; at B1 and B3 it doesn't come through at all.

## Identity (SFace)

`templates/face-drift-check`, defaults (8 samples, threshold 0.363), against `asset:cast/mara-body.png`:
the whole file counts as one shot (the check found no shot list), and it found 7 faces in 8 samples, median
**0.344**, min **-0.013**, a `face_drift` warn. The min is the close-up, which is the performer's face and not
Mara's (see Leaks).

## Leaks

- **Performer's face: severe.** From frame 94 to the end, the close-up is the fixture's bald, bearded
  performer, not Mara.
- **Yellow shirt: severe.** The performer's yellow T-shirt comes with the face in the close-up.
- **Teal backdrop: severe.** Shot 2 (54-93) and shot 3 are both on the fixture's teal wall, not the prompt's
  dam. Only shot 1 (0-53) is on the dam, in Mara's hi-vis.

## Verdict

**Drift.** Native ref2va keeps the reference's shot order and hard cuts but lands them 12-14 frames late (54
and 94 against 40 and 82), the beats run late or drop out, and the reference leaks: from shot 2 on the
backdrop, and in the close-up the performer replaces the subject outright. Per the stop rule, stage B goes
back to Don as a `spend` ask on #1988 and is not built or filed here.

## Arm 1: TARA redistribute bias, dense (#1988 stage B, #1995)

**Status: done. Verdict: gate not met.** Seed 1946 missed cut 1 by 5 frames and scored SFace median
0.269, under the 0.294 floor. The delegate's ruling of 2026-12-16 on #1988 runs seed 1946 first and
stops if it fails, because the gate needs both seeds. So seed 1947 (arm 0 and arm 1) was not run.
Frame reads are an agent's (claude-opus-5-5, anthropic).

### What arm 1 changes

`bench/h3_temporal_bias_probe.py` runs `bench/workflows/motion-transfer.json` in-process. Everything
matches arm 0: the same prompt (parsed from this record's Prompt block), subject, fixture,
`attention_backend: null`, 124 frames, 9 steps and seed. The one change is that every
`MiniMaxH3Attention` processor in `transformer_blocks` is replaced by `TemporalBiasProcessor`.

- **Which queries it touches.** Only target queries (`vid[first_gap+1:]`) are touched, and only their
  attention to `<Video 1>`'s rows (R).
- **The bias.** Within R, each key's logit is lowered by `p(dt) = min(6, s * (max(|dt| - 0.2, 0) / 0.25)^2)`,
  where `dt` is the gap in seconds between the query's target time and the key's reference time, after
  both clocks are re-based to their own block's first frame. The strength is `s = 2.0`, which is the
  plan's formula.
- **Mass and stock attention.** R's total softmax mass is kept: the merge renormalizes within R only.
  Image-reference rows, text rows and every non-target query go through stock `dispatch_attention_fn`.
  At strength 0 it is stock attention.
- **Merge form.** The merge is computed as `out_full + m_R * (out_R,biased - out_R,unbiased)`, with
  `m_R = exp(lse_R,unbiased - lse_full)`. The R passes run per R latent frame, with a float32 online
  softmax. This is equivalent to the plan's partition merge: R's mass is unchanged, and within R the
  weights are the biased softmax.
- **LSE op.** The full-attention LSE comes from `pick_lse_op` (the keystone's helper; the keystone itself
  is not installed). On lem it chose native flash.

### Pre-flight (all passed, `probe.json`)

| Check | Result |
|---|---|
| layout | R rows [21085, 58381), target rows [58795, 77665); 37 R and 37 target latent frames; grid 24x42; image rows 7232; sequence 77665. Re-based seconds agree: R 0.0, 0.042, 0.208, 0.375, ... and target 0.0, 0.042, 0.208, 0.375, ... |
| fps | fixture 24 fps = H3 24 fps; the rotary steps per latent frame agree |
| strength 0 is stock (CPU) | max abs diff 0.0 (CPU flash) |
| mass kept (CPU, strength 2) | R mass change 0.0; against a naive biased softmax max abs 0.0029; output moved by 0.64 |

### Runs

lem, card cuda:1 (`CUDA_VISIBLE_DEVICES=1`), develop @ a3fba287 deployed. The probe ran from a clone of
branch `feat/1988-b-temporal-bias` @ d3f9b6e at `~/probe-1995`. At the start cuda:1 held the tester's cached
Klein models from #1996's verification. The agent cleared them with `clear_memory(device="cuda:1")`, which
left the worker process running. The probe's idle check then passed at 04:28:54 UTC, with 0 jobs running.

| Run | Where | Card | Status | Wall | Where the time went |
|---|---|---|---|---|---|
| arm 1, seed 1946 | probe, in-process | cuda:1 | succeeded | 1517.7 s (25.3 min) | first forward 218.2 s; denoise 1277.5 s over 8 forwards, **159.7 s/step** (arm 0: ~117 s, so +36%); 400 processor calls; peak reserved VRAM **22.85 GiB** |
| SFace, seed 1946 | `55845734e900` | cuda:0 | succeeded | 3 s | `templates/face-drift-check` |
| arm 0 / arm 1, seed 1947 | not run | | | | stopped by the ruling, seed 1946 failed |

**Measured lem time for stage B:** 25.4 min for the probe plus under 1 min of scoring, about 26 min of
the 1.75 h cap. The run was under the 45-min per-run limit.

**Output.** The clip is `asset:uploads/bench/1988/arm1-1946.mp4` in workspace `bench` (124 frames, 24 fps).
The probe's scorer could not read the clip from the probe directory (`PathTraversalError`). The agent
uploaded it through dw.serve's upload route, which files assets under `uploads/`, and scored it over MCP.

### Cuts

The cuts are scored the way `detect_cuts` scores them (content cuts, then lasting cuts), against the fixture:

| Cut | Fixture | Arm 0, seed 1946 | Arm 1, seed 1946 | Arm 1 off by | Detector (arm 1) |
|---|---|---|---|---|---|
| wide -> medium | 40 | 54 (+14) | **45** | **+5** | hist corr -0.0031, frame change 0.266 |
| medium -> close-up | 82 | 94 (+12) | **81** | **-1** | hist corr 0.926, frame change 0.174 |

By eye: frames 43 and 44 are the wide dam shot with her arm overhead, and 45 is the medium shot on teal.
That is one hard cut. Frames 79 and 80 are the medium shot, arms wide, and 81 is the close-up. That is one
hard cut. The bias pulled cut 2 inside the rule and cut 1 from +14 to +5, still 3 frames past it.

### Beats

| Beat | Fixture | Arm 1, seed 1946 |
|---|---|---|
| B1 arm snap | 22 -> 30 | arms down at 22, the right (frame-left) arm leaving at 26, raised by the head at 30, straight overhead at 43-44. On time, held to the cut |
| B2 spin, back at 60, arms wide 76-80 | 48 -> 76 | front-on and still at 48, back to camera at 60, turning front at 68, facing front with arms wide at 76-80. On the fixture's frames |
| B3 head snap | 96 -> 104 | turned to frame right at 81-96, frontal by 100-104. On time |
| B4 claps | 96, 108, 116 | hands closing at 92-96, together at 100, apart at 104, together at 108, apart at 112, together at 116. On the beats from 108 on |

Against arm 0, where the motion ran about 14 frames late and B1 and B3 dropped out, every beat lands
within a few frames of the fixture.

### Identity (SFace)

`templates/face-drift-check` with defaults (8 samples, threshold 0.363) against `asset:cast/mara-body.png`
(job `55845734e900`): 7 faces in 8 samples, median **0.269**, min **-0.058**, a `face_drift` warn. Arm 0 had
0.344 / -0.013. The median falls because the close-up starts at 81 rather than 94, so more of the samples
land on the performer's face (see Leaks).

### Leaks

The same leaks as arm 0, and no new one:
- **Performer's face: severe.** From 81 to the end, the close-up is the fixture's bald, bearded performer,
  not Mara.
- **Yellow shirt: severe.** It comes with the face in the close-up.
- **Teal backdrop: severe.** Shot 2 (45-80) and shot 3 are on the fixture's teal wall. In shot 2 she stays
  Mara (hard hat, braid, hi-vis). Only shot 1 (0-44) is on the dam.

### Gate verdict

**Gate not met.**

| Gate condition (ruling, 2026-12-16) | Seed 1946 | Met |
|---|---|---|
| each cut within 2 frames of 40 / 82 | 45 (+5) / 81 (-1) | no (cut 1) |
| no new leak | the same three leaks as arm 0 | yes |
| SFace median >= 0.294 | 0.269 | no |

Two of the three conditions fail on seed 1946. The gate needs both seeds, so seed 1947 can't save it,
and per the ruling it was not run.

The bias does move timing a lot: cut 2 and all four beats land on the fixture's frames, and cut 1 moves
from +14 to +5. But it does nothing for the appearance leaks, and they cost identity: the earlier close-up
puts the performer on screen longer. Per plan v2, #1988 goes to close-out.
