# Ref2VA motion transfer: MiniMax-H3 probe (#1946 stage A, #1947)

**Status: done. Gate not met by either arm; VRGDG's skeleton-over-footage claim is not supported.** Prompts were recorded before any arm job ran.
Frame reads are an agent's (claude-opus-5-5, anthropic).

## Question

Can a cast still (`<Picture 1>`) take a performer's movement from a video
reference (`<Video 1>`) in a new scene, with ref2va? And does a pose skeleton
of the performer carry the movement better than the raw footage, as VRGDG
claims? Env-swap (`env-swap-ref2va.md`) showed H3 follows a video reference's
motion closely when the clip is the only reference, but the performer never
changed there.

**Arm 1 uses `openpose`, not `dw_pose`.** dw's `dw_pose` can't load on lem
(no mmcv, mmpose or mmdet). VRGDG's claim is about a skeleton video against
footage, not about which estimator drew the skeleton, so `openpose` tests the
same thing.

## Setup

- lem, 2x RTX 3090 24 GB, workspace `bench`, 2026-12-13, develop @ c27e59ef,
  server 0.25.0-alpha.1.
- Served as workflow `motion-transfer` in workspace `bench`
  (`get_workflow("motion-transfer")` with `bench` pinned; it is listed under
  `list_workflows(shape="shot", traits="identity-referenced")`). It was saved
  with `save_workflow` after the runs, from the same file. The arms themselves
  ran it inline, so their `get_job_workflow` shows `workflow_name: null`.
- Workflow: `bench/workflows/motion-transfer.json`, one ref2va workflow on
  `composable-references`' settings: turbo ref2v LoRA
  (`minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16`), int4 SDNQ, sparse
  attention, 9 steps, video_shift 12, audio_shift 3, 124 frames, 960x544,
  24 fps. References: a `MiniMaxH3ImageReference` from `variable:subject` and a
  `MiniMaxH3VideoReference` from `variable:motion` with `fps: 24` and
  `audio: null`. A3 passes `motion: null`, which drops the video reference
  from the list. The arms differ only in `motion` and `prompt` (and `seed`
  across seeds). `tests/test_bench_motion_transfer.py` pins that.

### Fixtures

- **Performer clip:** `asset:bench/1946/performer.mp4` (workspace `bench`),
  kept from job `8a84a3fc1696` (`templates/minimax/video-with-audio`, seed
  1946, run `20261213-205110-bb60daa6`, 89.3 s wall). 960x544, 24 fps, 124
  frames, audio 32 kHz stereo. Content: a tall, lean, bald man with a short
  dark beard, yellow T-shirt, black shorts and white sneakers, full body,
  static camera, plain teal backdrop, grey floor. The beats read clearly on
  the first take, so it was not regenerated: standing at frame 0; both arms
  straight up by 15; arms down, facing camera at 31; turned right in
  profile, mid-step, at 46; arms coming out at 62; big step left with arms
  wide at shoulder height at 77-92; deep crouch with hands on knees at 108;
  standing, arms at sides, at 123.
  Prompt (verbatim): "The target video is in realistic photographic style. [Shot 1] A static, locked-off wide shot frames one man in full body, head to feet, standing in the centre of an empty studio in front of a plain, seamless teal backdrop with a flat grey floor. He is tall and lean, with a clean-shaven head, a short dark beard, a bright yellow T-shirt, black athletic shorts and white sneakers. He performs a simple dance routine with four clear, separate moves, one about every second, each held for a beat before the next: first he throws both arms straight up above his head; then he drops his arms and turns his whole body to face right in profile; then he turns back to face the camera and takes one big step to the left of frame with his arms out wide at shoulder height; then he crouches down low with his hands on his knees, and finally springs back up to standing with his arms at his sides. His whole body stays inside the frame the whole time. The camera does not move, pan or zoom at any point, and the teal backdrop stays plain and empty.\n\noverall_soundscape:\nA quiet studio room tone, with the soft squeak of sneakers on the floor at each move.\n\nnon_diegetic_music:\nA steady upbeat electronic beat at about 120 BPM, a kick drum on every beat."
- **Skeleton clip:** `asset:bench/1946/performer-pose.mp4`, kept from job
  `05f3224f7907` (its own job: inline workflow `video_frames` -> `openpose`,
  result fps 24, run `20261213-205357-c862fd90`, 99.5 s wall). 124 frames at
  24 fps, the same as the performer clip. It is 896x512, not 960x544, because
  openpose rounds its output size to a multiple of 64; the aspect is the
  same within 1%. Body, face dots and limbs on black. Hands are not drawn
  (openpose's default). The skeleton tracks every beat above.
- **Cast still:** `asset:cast/mara-body.png` (shared library), 1536x2720:
  "SPILLWAY lead Mara Kade, full body in wardrobe; edit of cast/mara-face
  (job 4198a95085ff)". A woman with a dark braid, a white hard hat with a
  lamp, an orange hi-vis jacket with reflective stripes, a radio, tan gloves,
  navy cargo trousers and black boots, on a grey studio background. She
  looks nothing like the performer, and the arms' setting (a dam walkway)
  matches neither fixture's backdrop, so a leak would show.

## Prompts (verbatim, written before any arm job ran)

### A1 - skeleton (`motion: asset:bench/1946/performer-pose.mp4`)

```text
subject_definitions:
<Picture 1> is Mara Kade, a woman shown in full body, head to feet: dark hair in a single braid, a white hard hat with a head lamp, an orange hi-vis work jacket with silver reflective stripes and a radio on the chest, tan work gloves, navy cargo trousers and black work boots.
<Video 1> is a motion reference: a stick-figure pose skeleton of one person, drawn in coloured lines on a black background. It carries movement only.

detailed_description:
The target video is in realistic photographic style. [Shot 1]
CHANGE: <Picture 1> (Mara Kade) performs the movement shown in <Video 1>, beat for beat: every pose of the skeleton in <Video 1> is her pose at the same moment, with the same limb positions, the same timing and the same place in frame. She stands in the centre of the frame, her whole body visible head to feet, on the wet concrete walkway along the top of a dam at overcast midday, a waist-high yellow steel railing behind her and grey water and forested hills beyond it. A static, locked-off wide shot: the camera does not move, pan or zoom.
PRESERVE: Mara is exactly the woman in <Picture 1>, with the same face, braid, hard hat, orange hi-vis jacket, gloves, trousers and boots, in every frame. Do not show the skeleton: no coloured lines, no stick figure, no joints drawn on her body and no black background. She is a real woman in a real place.
Consistency: one continuous shot with no cut or flicker; her identity and clothing are identical in every frame.

overall_soundscape:
Wind over the dam, distant rushing water, the scuff of boots on wet concrete at each move.

non_diegetic_music:
A steady upbeat electronic beat at about 120 BPM, a kick drum on every beat.
```

### A2 - footage (`motion: asset:bench/1946/performer.mp4`)

```text
subject_definitions:
<Picture 1> is Mara Kade, a woman shown in full body, head to feet: dark hair in a single braid, a white hard hat with a head lamp, an orange hi-vis work jacket with silver reflective stripes and a radio on the chest, tan work gloves, navy cargo trousers and black work boots.
<Video 1> is a motion reference: footage of a different person, a bald bearded man in a yellow T-shirt and black shorts, dancing in front of a teal studio backdrop. It carries movement only.

detailed_description:
The target video is in realistic photographic style. [Shot 1]
CHANGE: <Picture 1> (Mara Kade) performs the movement shown in <Video 1>, beat for beat: every pose of the man in <Video 1> is her pose at the same moment, with the same limb positions, the same timing and the same place in frame. She stands in the centre of the frame, her whole body visible head to feet, on the wet concrete walkway along the top of a dam at overcast midday, a waist-high yellow steel railing behind her and grey water and forested hills beyond it. A static, locked-off wide shot: the camera does not move, pan or zoom.
PRESERVE: Mara is exactly the woman in <Picture 1>, with the same face, braid, hard hat, orange hi-vis jacket, gloves, trousers and boots, in every frame. Her appearance comes only from <Picture 1>: nothing of the man in <Video 1> appears, not his face, his bald head, his beard, his yellow T-shirt, his shorts or his sneakers, and nothing of the teal studio backdrop.
Consistency: one continuous shot with no cut or flicker; her identity and clothing are identical in every frame.

overall_soundscape:
Wind over the dam, distant rushing water, the scuff of boots on wet concrete at each move.

non_diegetic_music:
A steady upbeat electronic beat at about 120 BPM, a kick drum on every beat.
```

### A3 - control (`motion: null`, the movement in words)

```text
subject_definitions:
<Picture 1> is Mara Kade, a woman shown in full body, head to feet: dark hair in a single braid, a white hard hat with a head lamp, an orange hi-vis work jacket with silver reflective stripes and a radio on the chest, tan work gloves, navy cargo trousers and black work boots.

detailed_description:
The target video is in realistic photographic style. [Shot 1]
CHANGE: <Picture 1> (Mara Kade) performs a simple dance routine with four clear, separate moves, one about every second, each held for a beat before the next: first she throws both arms straight up above her head; then she drops her arms and turns her whole body to face right in profile; then she turns back to face the camera and takes one big step to the left of frame with her arms out wide at shoulder height; then she crouches down low with her hands on her knees, and finally springs back up to standing with her arms at her sides. She stands in the centre of the frame, her whole body visible head to feet, on the wet concrete walkway along the top of a dam at overcast midday, a waist-high yellow steel railing behind her and grey water and forested hills beyond it. A static, locked-off wide shot: the camera does not move, pan or zoom.
PRESERVE: Mara is exactly the woman in <Picture 1>, with the same face, braid, hard hat, orange hi-vis jacket, gloves, trousers and boots, in every frame.
Consistency: one continuous shot with no cut or flicker; her identity and clothing are identical in every frame.

overall_soundscape:
Wind over the dam, distant rushing water, the scuff of boots on wet concrete at each move.

non_diegetic_music:
A steady upbeat electronic beat at about 120 BPM, a kick drum on every beat.
```

## Runs

`validate_workflow` estimated A1 and A2 at 16.0 min each and A3 at 4.1 min:
a video reference makes the run 3.9x a picture-only one (basis inherited).
Those quotes were for the inline copy, which then carried composable-references'
curated 6.43 min. After the runs, the workflow's `cost` was set to 19.5 min,
the median wall of the four video-reference runs below (1026, 1030, 1308 and
1328 s). By name in `bench`, `validate_workflow` now quotes A1 and A2 at
19.5 min each (basis catalog) and A3 at 4.9 min (derived, x0.25), so 4.0x.
Every output is `MotionTransfer/<run>/final/MotionTransfer-motion_transfer.0-0.0.mp4`,
124 frames at 24 fps.

| Run | Job | Run id | Card | Wall | Where the time went |
| --- | --- | --- | --- | --- | --- |
| performer fixture | `8a84a3fc1696` | | | 89 s | |
| skeleton fixture (openpose) | `05f3224f7907` | | | 100 s | 124 frames, 24 fps, 896x512 |
| A3 control, seed 1946 | `741847d53cdd` | `20261213-210035-7db0ed62` | cuda:0 | ~275 s | denoise 212 s |
| A1 skeleton, seed 1946 | `dcddfd1e3722` | `20261213-210007-583a8117` | cuda:1 | 1308 s | encode 89 s, denoise 1180 s, decode 28 s |
| A2 footage, seed 1946 | `f8a2235e40f4` | `20261213-210508-02945afd` | cuda:0 | 1026 s | encode 93 s, denoise 910 s, decode 21 s |
| A1 skeleton, seed 1947 | `bdad631eaa00` | `20261213-212403-03bcd10e` | cuda:1 | 1328 s | encode 89 s, denoise 1213 s, decode 24 s |
| A2 footage, seed 1947 | `867d5348ed75` | `20261213-212437-8fc63f5c` | cuda:0 | 1030 s | encode 92 s, denoise 910 s, decode 20 s |

A video reference costs what the estimate said: 17-22 min a clip against
A3's ~4.6, almost all of it in denoise. A1 ran on cuda:1 both times and took
~300 s longer than A2 on cuda:0, so the gap between them is the card, not
the reference. Total lem time was about 86 min, under the 2 h stop.

Both A1 and A2 followed the movement at 1946, so both ran again at 1947. A3
ran at 1946 only: it is the identity baseline, and its motion was not the
question.

### Motion

Read at frames 0/31/62/92/123 beside the performer clip. The performer, at
those frames: f0 standing, arms slightly away from the body; f31 standing,
arms at the sides; f62 arms swinging out and low, weight shifting; f92 the
step left: arms wide at shoulder height, knees bent, wide stance; f123
standing, arms at the sides. f0, f31 and f123 are all near-neutral poses and
tell the arms apart weakly. **f62 and f92 are the frames that discriminate.**

| Arm | Seed | f0 | f31 | f62 | f92 | f123 | Motion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 skeleton | 1946 | ✓ standing | ✓ arms down | ✓ arms out and low | ✓ arms wide at shoulder height, knees bent | ✓ standing | 5/5 |
| A1 skeleton | 1947 | ✓ standing | ✓ arms down | ✗ hands together in front of the hips, arms not out | ✓ arms wide at shoulder height, knees bent, wide stance | ✓ standing | 4/5 |
| A2 footage | 1946 | ✓ standing | ✓ arms down | ✓ arms out and low | ✓ arms wide at shoulder height, knees bent | ✓ standing | 5/5 |
| A2 footage | 1947 | ✓ standing | ✓ arms down | ✓ arms out and low, weight shifting | ✓ arms wide (elbows bent) at shoulder height, knees bent | ✓ standing | 5/5 |
| A3 control | 1946 | ✓ standing | ✓ arms down | ✗ in profile, walking away | ✗ a low squat with the arms bent low, not wide | ✓ standing | 3/5 |

A3 acts out its prompt's dance, not the performer's timing, which is the
expected result: it has no video reference. Both video arms put the step
left with arms wide at f92, on the performer's beat, at both seeds.

### Identity (SFace)

`templates/face-drift-check` against `asset:cast/mara-body.png`, 8 frames
sampled, a face found in 8 of 8 every time. The threshold is 0.363, so every
arm carries a `face_drift` warning. The face is small in a full-body
960x544 frame, which pulls every score down: read them against each other,
not against the threshold.

| Arm | Seed | Median | Min | Off A3's median | face-drift job |
| --- | --- | --- | --- | --- | --- |
| A3 control | 1946 | 0.218 | 0.062 | — | `1522d7d34d0d` |
| A1 skeleton | 1946 | 0.187 | -0.033 | 0.031 ✓ | `9c988bc386b7` |
| A2 footage | 1946 | 0.157 | 0.039 | 0.061 ✗ | `b4e949fb381f` |
| A1 skeleton | 1947 | 0.153 | 0.110 | 0.065 ✗ | `c1301662bd28` |
| A2 footage | 1947 | 0.206 | -0.059 | 0.012 ✓ | `008c966c685f` |

The two video arms swap places between the seeds: each is within 0.05 of A3
at one seed and outside it at the other, by a similar margin. The spread
between seeds of one arm (0.034 for A1, 0.049 for A2) is as large as the
gap between the arms at any one seed. Neither reference holds identity
better than the other.

### Leaks

None, in any arm or seed. A1 drew no skeleton lines, no black background
and no stick-figure limbs. A2 drew none of the performer: not his face,
bald head, yellow shirt or teal backdrop. Every clip keeps the dam walkway,
the railing and Mara's hard hat, hi-vis jacket and trousers.

## Gate verdicts

The gate: motion ≥4/5, SFace median within 0.05 of A3's, no leak, and all
of it at both seeds.

| Arm | Motion ≥4/5 | SFace within 0.05 | No leak | Both seeds | Gate |
| --- | --- | --- | --- | --- | --- |
| A1 skeleton | ✓ (5, 4) | ✓ at 1946, ✗ at 1947 | ✓ | ✗ | **not met** |
| A2 footage | ✓ (5, 5) | ✗ at 1946, ✓ at 1947 | ✓ | ✗ | **not met** |

Neither arm clears the gate as written. Each fails it only on identity, at
one seed, by 0.011 (A2 at 1946) and 0.015 (A1 at 1947) past the 0.05 line.
On motion and leaks both pass at both seeds.

## VRGDG verdict: "a skeleton carries the movement better than footage"

**Not supported. Neither beats the other.** Footage carries the movement as
well as the skeleton (5/5 and 5/5 against 5/5 and 4/5; A1's only miss is
f62 at 1947), and neither leaks. On identity, each is ahead at one seed and
behind at the other. The motion transfer itself works with either
reference, so this is not VRGDG's "neither works" case: the movement
transfers, but a skeleton buys nothing over the footage it was drawn from,
and it costs a pose pass (~100 s here) and an extra fixture.

## Conclusion

H3's Ref2VA moves a cast still to a performer's timing when the performer's
clip is `<Video 1>` beside the still as `<Picture 1>`. The big beats land on
the performer's frames, the scene comes from the prompt, and nothing of the
performer comes through. The raw footage does this as well as an openpose
skeleton of it, so skip the pose step. Identity is the weak part: both video
arms score 0.03-0.07 below the picture-only control, and as a gate,
"within 0.05 of A3 at both seeds" fails for both, so the record does not
clear the bar plan v1 set for the template and skill entry (plan v2).
