# Temporal reference bias: does H3 ref2va follow a reference's cuts? (#1988 stage A, #1993)

**Status: in progress. Fixture built and confirmed; arm 0 not yet run.** The fixture's beat frames and the
arm-0 prompt below were written before any arm job ran.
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

(pending)

## Cuts

(pending)

## Beats

(pending)

## Identity (SFace)

(pending)

## Leaks

(pending)

## Verdict

(pending)
