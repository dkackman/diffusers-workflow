# Ref2VA motion transfer: MiniMax-H3 probe (#1946 stage A, #1947)

**Status: in progress. Prompts were recorded before any arm job ran.**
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

(to follow)
