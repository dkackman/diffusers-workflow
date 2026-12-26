# LTX-2.5: start image compressed at CRF 33 or 18 (#2186, #2197)

**Result (2026-12-24): no change.** CRF 33 moves more (median 1.40x), but it failed the plan's face gate and Don saw no clear difference judging blind. 18 stays the default, with no template variable and no skill line.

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

## Clips and key

All 16 clip jobs succeeded on lem. Every clip is 960x544, 121 frames, 24 fps. The sides were drawn once by `bench/image_crf.py sides`, before any score was read. Each side-by-side was laid out on the server by `bench/workflows/image-crf-pairs.json` and is kept as `asset:image-crf/<pair>.mp4`. Its sides were checked against the clips: each half matches the clip the key names.

| Pair | CRF 18 job | CRF 33 job | Side-by-side job | Left | Right |
|---|---|---|---|---|---|
| p1-s1 | `6d50952a885d` | `f72246f16f31` | `61f30cecd823` | 18 | 33 |
| p1-s2 | `cdc268b5580d` | `5b18f6c40a5c` | `5081dde53896` | 18 | 33 |
| p2-s1 | `22e1a76b3911` | `60a499868813` | `df027db4201a` | 33 | 18 |
| p2-s2 | `3c53dff33926` | `7544bfe7c405` | `0f5be1c7657f` | 18 | 33 |
| p3-s1 | `4d493e9077f2` | `6e065cdae499` | `1ae742b93c3a` | 18 | 33 |
| p3-s2 | `a4c8371b6ccb` | `fa27c5fc73fc` | `accc02e5ba99` | 33 | 18 |
| p4-s1 | `3f11fc3a76a1` | `94885392c885` | `3abd9f90f951` | 18 | 33 |
| p4-s2 | `9eb639d0c680` | `c2729aa992d8` | `fb27545a0d6e` | 33 | 18 |

## Scores

Flow is in pixels per frame pair. The faces were scored on the decoded frames, the same way for both arms.

| Pair | CRF | Motion | Background | Drift | Still start (s) | Face median / min | Frame 0 PSNR / SSIM |
|---|---|---|---|---|---|---|---|
| p1-s1 | 18 | 0.904 | 0.952 | 0.881 | 0.00 | - | 19.03 / 0.4717 |
| p1-s1 | 33 | 2.675 | 2.884 | 2.828 | 0.00 | - | 20.04 / 0.5451 |
| p1-s2 | 18 | 3.588 | 3.833 | 3.776 | 0.50 | - | 19.16 / 0.4823 |
| p1-s2 | 33 | 4.523 | 4.815 | 4.787 | 0.00 | - | 20.04 / 0.5446 |
| p2-s1 | 18 | 0.816 | 0.393 | 0.341 | 0.00 | 0.568 / 0.491 | 32.40 / 0.9331 |
| p2-s1 | 33 | 1.118 | 0.465 | 0.280 | 0.00 | 0.472 / 0.326 | 31.40 / 0.9186 |
| p2-s2 | 18 | 1.111 | 0.648 | 0.534 | 0.00 | 0.562 / 0.468 | 32.49 / 0.9345 |
| p2-s2 | 33 | 1.410 | 0.624 | 0.432 | 0.00 | 0.510 / 0.380 | 31.47 / 0.9197 |
| p3-s1 | 18 | 1.511 | 1.902 | 0.326 | 0.00 | 0.728 / 0.664 | 32.85 / 0.9082 |
| p3-s1 | 33 | 2.615 | 5.664 | 0.342 | 0.00 | 0.788 / 0.665 | 32.58 / 0.9031 |
| p3-s2 | 18 | 2.646 | 5.344 | 0.421 | 0.04 | 0.705 / 0.628 | 32.90 / 0.9090 |
| p3-s2 | 33 | 3.774 | 8.644 | 0.738 | 0.00 | 0.765 / 0.671 | 32.60 / 0.9036 |
| p4-s1 | 18 | 0.237 | 0.185 | 0.050 | 0.00 | - | 24.20 / 0.6591 |
| p4-s1 | 33 | 0.374 | 0.292 | 0.078 | 0.00 | - | 24.47 / 0.6667 |
| p4-s2 | 18 | 0.370 | 0.242 | 0.076 | 0.00 | - | 24.23 / 0.6616 |
| p4-s2 | 33 | 0.372 | 0.286 | 0.081 | 0.00 | - | 24.46 / 0.6671 |

| Pair | Motion 33/18 | Background 33/18 |
|---|---|---|
| p1-s1 | 2.958 | 3.029 |
| p1-s2 | 1.261 | 1.256 |
| p2-s1 | 1.370 | 1.185 |
| p2-s2 | 1.269 | 0.963 |
| p3-s1 | 1.731 | 2.977 |
| p3-s2 | 1.426 | 1.617 |
| p4-s1 | 1.575 | 1.575 |
| p4-s2 | 1.006 | 1.179 |

### Numeric gate: not met

| Test | Needed | Got |
|---|---|---|
| 33 moves more | 7 of 8 pairs | 8 of 8 |
| Median motion ratio | 1.25 | 1.40 |
| No face drop beyond the margin | none | both p2 pairs, on median and minimum |
| CRF 18 still start, median | 0.4 s for the skill tip | 0.0 s |

33 does move more, and by enough. It fails on faces: in p2, the walking woman, the median similarity to the still falls by 0.096 and 0.052 (margin 0.016), and the minimum by 0.165 and 0.088 (margin 0.030). In p3, the talking man, it rises in both pairs. So the outcome is **no change**, whatever the blind verdict says, and there is no skill tip about a still start: all but one of the CRF 18 clips move within two frames, and p1-s2 takes 0.5 s.

Read with care:

- p1's prompt asks for a locked camera, but the clips follow the truck: drift is nearly all of the motion there. The p1 ratios measure how fast the camera moves, not the truck.
- p4-s2 counts as a win at a ratio of 1.006, which is a tie. Without it 33 still wins 7 of 7.
- The face measure doesn't separate a changed face from one that has turned or come closer. More walking could lower it by itself. The plan's gate counts the drop either way.

## Don's verdict

Given blind on 2026-12-24 (#2186), per shot and not split by seed. The arms were filled in from the key afterwards.

| Pairs | Which side is better | Face or detail loss |
|---|---|---|
| p1-s1, p1-s2 | "seem equivalent" | nothing noted |
| p2-s1, p2-s2 | no preference given | "all faces have degradation around eyes": both arms |
| p3-s1, p3-s2 | "both look good" | nothing noted |
| p4-s1, p4-s2 | "left perhaps more natural"; "all waterfalls look good and equivalent" | nothing noted |

**Eye gate: not met.** It needed 33 preferred in at least 6 of 8 pairs. Only the p4 pairs carry any preference, a weak one for the left side, and left is 18 in p4-s1 and 33 in p4-s2. So it favours neither arm.

## Outcome

Both gates fail, so nothing changes: no `image_crf` template variable, no skill line, 18 stays the default. The still-start tip isn't filed either: the CRF 18 median is 0.0 s against the 0.4 s it needed.

The extra motion is measured but wasn't visible as better to Don. The p2 face scores fall further from the still on 33, yet Don saw eye degradation on both sides, so the measure and the eye don't agree on a difference between the arms there.
