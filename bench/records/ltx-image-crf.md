# LTX-2.5: start image compressed at CRF 33 or 18 (#2186, #2197)

**Don: judge the eight videos before you read on.** This file holds the key and the scores.

Does LTX-2.5 move more when the start image is compressed at `image_crf` 33 instead of its default 18? Plan v2 is on #2186. The design below was committed before the first clip was rendered.

## Design

16 clips: 4 shots x 2 seeds (`s1` = 2186, `s2` = 2187) x 2 arms, each 960x544, 121 frames, 24 fps. The clips of a pair have the same still, prompt and seed, and differ only in `image_crf`, which both set. Workflow: `bench/workflows/image-crf-i2v.json`, which is `ltx2/image-to-video` with `image_crf` as a variable. Everything is in workspace `probe-2186` on lem.

The stills are from FLUX 3 Image Klein (`bench/workflows/image-crf-stills.json`, seed 2186, job `d491b99fd9dc`), made at exactly 960x544 because the compression runs before the resize. An earlier set (job `8ea251e241f6`) was dropped before any clip: "tripod" in the prompt drew one into p1 and p4.

| Shot | Still | Subject box (x, y, w, h) | Background box |
|---|---|---|---|
| p1 pickup driving | `asset:image-crf/p1.png` | 110, 240, 850, 165 (the truck and the road ahead) | 0, 0, 900, 200 (poplars) |
| p2 woman walking | `asset:image-crf/p2.png` | 210, 24, 270, 520 | 488, 158, 464, 256 (passers-by) |
| p3 man talking | `asset:image-crf/p3.png` | 485, 0, 355, 400 (head) | 100, 0, 330, 360 (curtain) |
| p4 waterfall | `asset:image-crf/p4.png` | 95, 50, 483, 230 (the fall) | 190, 315, 710, 155 (the rapids) |

The measures are defined in `bench/image_crf.py`, with the boxes and thresholds as constants. In short: motion is the mean optical flow over the whole frame; background motion is the same inside the background box; drift is the length of the median flow vector; the still start is the time until subject flow, averaged over 5 frame pairs, reaches 25% of the CRF 18 clip's median after its first second; faces (p2, p3) are `analyze_face_drift` against the still; detail is frame 0 against the still, and isn't gated.

### Gate

| Numbers | Don's eye | Outcome |
|---|---|---|
| 33 moves more in at least 7 of 8 pairs, median ratio at least 1.25, no face drop beyond 0.016 (median) or 0.030 (minimum) | prefers 33 in at least 6 of 8, and sees no face or detail loss on it | **Pass**: file a follow-up for an `image_crf` template variable (default 18) and a skill line |
| same | anything less | No change |
| anything less | any | No change |

Chance alone gives 7 of 8 or better about 4% of the time. Judged separately: if the CRF 18 clips stand still for a median of 0.4 s or more, a skill-tip follow-up (allow for it and trim) is filed whatever happens to 33. 18 stays the default.

### Limits

- Two seeds per shot can't support a claim about one kind of shot.
- Generated stills are cleaner than photos or video frames. A start image that is already compressed may respond differently.
- Flow also rises with flicker and warping, so more flow isn't better motion. That is why Don's eye is a separate gate.

### Prompts

**p1.** A static wide side view of a mud-splashed old green pickup truck already driving from left to right along a dirt road, its wheels turning and its body rocking over the ruts, a plume of pale dust rolling up behind the rear wheels and drifting back across the road. The truck keeps moving steadily to the right along the empty stretch of road ahead of it. Behind it, the row of tall poplars is swaying in a strong wind, the branches bending and the leaves flickering in the late afternoon sun, while the dry grass in the foreground ripples in waves. The engine grumbles and the suspension rattles as the wheels crunch over loose gravel, with the wind hissing through the leaves. The camera is locked off and completely still for the whole shot, with no pan, no zoom and no shake; only the truck, the dust, the trees and the grass are moving. The light is warm and natural, the picture sharp from the road to the trees, and the scene plays as one continuous take.

**p2.** A static medium-wide shot of a woman in her thirties in a mustard coat already walking towards the camera along a city pavement, mid-stride, her arms swinging and her coat swaying with each step, her hair lifting in the breeze. She keeps walking at an easy, steady pace, looking ahead with a calm expression, her face clearly visible in soft daylight. Behind her on the right, six passers-by are walking away along the pavement, their legs and arms moving at their own pace, and the leaves of the street trees are stirring overhead, dappled light shifting on the paving stones. Her footsteps tap on the stone over a low murmur of traffic and distant voices, with leaves rustling above. The camera is locked off and completely still for the whole shot, with no pan, no zoom and no shake; only the people, the leaves and the light are moving. The colours are natural, the skin texture is real, and the scene plays as one continuous take.

**p3.** A static close-up of a bearded man in his forties in a navy jumper already talking to someone just beside the camera, his mouth moving, his eyebrows lifting and his head nodding slightly as he makes his point. He says in a warm, low voice, "We left before sunrise, and by the time we reached the coast the whole road was under water." He keeps his eyes on the person he is speaking to and blinks naturally as he speaks. On the left behind him, a long sheer white curtain is billowing into the room from an open window, swelling and falling back in the breeze in slow folds. The fabric whispers against the frame and faint birdsong comes in from outside, under his voice. The camera is locked off and completely still for the whole shot, with no pan, no zoom and no shake; only the man and the curtain are moving. Soft window light falls across his face, the skin texture is natural, and the scene plays as one continuous take.

**p4.** A static wide shot of a waterfall already pouring over dark basalt ledges into a churning river, the white water falling in heavy, uneven sheets and breaking into foam where it lands. In the foreground the rapids are rushing over the boulders towards the viewer, surging, folding and throwing up spray, and pale mist is drifting up from the base of the falls and across the rock face on the right. The mossy green banks on both sides stay still while the water keeps moving without a pause. The falls roar steadily, with the closer rush and slap of the river over the stones on top. The camera is locked off and completely still for the whole shot, with no pan, no zoom and no shake; only the water, the spray and the mist are moving. The light is soft and overcast, the wet rock is dark and sharply detailed, and the scene plays as one continuous take.
