# Narrated take: drift counters and sync, measured (narrated-long-take plan)

Measured 2026-11-09. Can the lip-sync measure (`dw/tasks/lip_sync.py`) tell
a segment whose mouth moves with its own audio from one whose audio is wrong,
well enough to be a per-segment chain check? The plan's rule: if at least 90%
of good segments score above every bad one at the same segment, the measure
stays in the chain check as built; otherwise it leaves the chain check, the
task stays, and sync is judged by eye. This used no new GPU time.

## Sync calibration

### Method

- **Footage.** The 70 kept segments of lem workspace `constitution-walk-2`:
  MiniMax H3 dialogue, one speaker to camera, 1344x768, int8 base, 20 steps,
  24 fps, 187 or 209 frames each.
- **Measure.** `lip_sync._mouth_signal` (the mean absolute grey change inside
  the mouth box cut from YuNet's mouth corners) against `lip_sync._envelope`
  (the audio's RMS per frame's span of samples), Pearson r at every
  whole-frame lag within ±24 frames (±1 s), on CPU.
- **Good.** Each segment with its own audio.
- **Bad.** Each segment with (a) its own audio 0.5 s late (12 frames) and
  (b) another segment's audio (seven segments on in the list, padded or cut
  to length).
- Raw per-segment numbers: the controller's scratchpad `calib/calib.json`
  (`r0`, `near_max` for |lag| <= 3, `best_r`, `best_lag`, per case).

### Separation

A segment separates when its good score is above its bad score for that same
segment. The rule needs 90% (63 of 70).

| Score | Good above late | Good above other audio |
|---|---|---|
| Best r within ±0.4 s (as built) | 40/70 | 60/70 |
| Best r within ±3 frames of lag 0 | 61/70 | 64/70 |
| r at lag 0 | 56/70 | 62/70 |

Across segments, no threshold separates one segment on its own: the 10th
percentile of good (best r within ±3 frames) is 0.138, the 90th of late is
0.27. Medians: good 0.288, late 0.145, other audio 0.100.

### Where the best lag sits

The best lag within ±1 s is the clearer sign. Good segments cluster at 0 to
+2 frames (34/70 at 0..+2, 40/70 at -2..+4). With the audio 0.5 s late, the
best lag moves to +12 to +14 frames (39/70 there), and only 5/70 land within
-2..+4.

### Verdict

No score reaches the 90% rule against the late audio, and no threshold
separates a single segment, so lip sync is not a per-segment chain check
(ruling R9): `lip_sync_min` is gone from the chain's `check`, and the chain
records no sync value. `measure_lip_sync` stays as a coarse take-level
indicator: `correlation` is the best r within ±3 frames of lag 0 (the best
row above), and `lag_seconds` is the best lag within `max_lag_seconds`
(default 1 s), which read over a whole take shows a consistent offset. One
segment's correlation is not a verdict. Judge sync by eye.

## CP1: control vs candidate, seed 1, 12 segments (~86 s)

Bench `bench/workflows/narrated-take.json` on lem (develop 036cb279,
`DW_EXPERIMENTAL_REFINE_WINDOWS=1`), workspace `constitution-walk-3`, scene
`s3-dialogue-walk`, speaker still `asset:bench/constitution-speaker.jpg`,
held narration `asset:bench/constitution-narration-retimed.wav` (298.45 s,
43 planned segments), `stop_after: 12`, tier `best` (1344x768, int8, 20
steps, no LoRA), 192/170 frames per segment, guide 22.

### Control (guide carry, no counters) - job d5584b91816d

Run `BenchNarratedTake/20261109-225944-af94be0b`. Wall 233 min, 19.4 min
per segment. No re-rolls; `texture_ratio` (warn-only) flagged segments 9-12
(2.12, 2.25, 2.51, 2.39).

| Segment | starts (s) | face_drop |
| --- | --- | --- |
| 2 | 8.0 | 0.003 |
| 3 | 15.1 | 0.032 |
| 4 | 22.2 | 0.043 |
| 5 | 29.3 | 0.057 |
| 6 | 36.3 | 0.146 |
| 7 | 43.4 | 0.114 |
| 8 | 50.5 | 0.111 |
| 9 | 57.6 | 0.140 |
| 10 | 64.7 | 0.148 |
| 11 | 71.8 | 0.154 |
| 12 | 78.9 | 0.207 |

Frame saturation (HSV mean): 68.3 at 0 s, 70.7 at 15 s, 75.6 at 30 s,
77.8 at 45 s, 78.8 at 60 s, 81.4 at 75 s, 81.0 at 85 s. Brightness flat
(111.6-115.5).

Eye: no resets, no change of size in frame, speaking throughout; the
narration's cadence carries (the halting pauses of constitution-walk-2 are
gone). The face is etched by 30 s, glossy and caricatured by 60 s, crusted
by 85 s; the backdrop turns painterly with repeating trees from about 60 s.
Defect 1 (the smoothing/waxing drift) reproduces at the same lengths as
`bench/records/drill.md` ask 1; `face_drop` steps up at segment 6 (36 s),
the first point an eye calls it.

### Candidate (latent carry, latent keystone every 3, capstone 0.7) - job 576bad7a2138

Run `BenchNarratedTake/20261110-025240-db6a16a5`, same arguments as the
control plus `experimental_latent_carry: true`, `keystone: segment_1`,
`keystone_slot: latent`, `experimental_capstone: {enter_below_sigma: 0.7}`,
`anchor_every: 3`. Wall 224 min, 18.6 min per segment (4% under the
control). No re-rolls; `texture_ratio` flagged nothing.

| Segment | control face_drop | candidate face_drop |
| --- | --- | --- |
| 2 | 0.003 | 0.001 |
| 3 | 0.032 | 0.038 |
| 4 | 0.043 | 0.023 |
| 5 | 0.057 | 0.037 |
| 6 | 0.146 | 0.094 |
| 7 | 0.114 | 0.105 |
| 8 | 0.111 | 0.102 |
| 9 | 0.140 | 0.113 |
| 10 | 0.148 | 0.141 |
| 11 | 0.154 | 0.195 |
| 12 | 0.207 | 0.205 |

| Saturation at | 0 s | 15 s | 30 s | 45 s | 60 s | 75 s | 85 s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| control | 68.3 | 70.7 | 75.6 | 77.8 | 78.8 | 81.4 | 81.0 |
| candidate | 68.4 | 67.6 | 68.0 | 66.3 | 67.7 | 66.4 | 65.7 |

Seams (`analyze_seams`, no findings on either): candidate jump_ratio
0.63-1.53 (seams 10 and 11 at 1.53/1.51), lightness steps up to 6.1;
control 0.49-1.12, lightness steps up to 3.6. By eye the candidate's worst
seams hold framing and pose with a slight brightness lift, no pop.

Eye: the candidate removes the colour burn outright and holds the face
natural to about 60 s, where the control is already glossy. It does not
hold to 85 s: by segment 11 the face glazes as the control's did at 60 s,
and `face_drop` meets the control's at the end (0.205 against 0.207).
The backdrop drifts in both (the colonnade gives way to rows of trees).

### CP1 reading

The candidate moves the face drift from about 30-36 s to about 70 s and
removes the saturation burn, at no extra wall time; neither arm holds a
face to 85 s. Seed 1 only.

### Static long (keystone segment_1, slot last) - job 7f52bc5b09b6

Seed 1, 12 segments, 282 min wall. `face_drop` stays within ±0.015 of
segment 1 throughout; saturation 68 to 75 to 73; `cut_ratio` re-rolled
segments 2 and 3. Eye: face and backdrop hold to 85 s, but she stands:
every segment eases back to the opening frame, so there is no walk.

### Face repair on the candidate - jobs 44be41a64140, d56817f8fa5d

`templates/minimax/face-repair` on candidate segments 6 and 11 (about 7.4
min each). It softens the glaze but has no reference to aim at: the face
comes back blurrier and, on segment 11, older. Dropped as a fix.

### Don's CP1 verdict (2026-11-10)

The candidate's glaze is distracting by 40 s; the control degrades
markedly by 40 s; the static long take holds the face throughout. A
walk with the static take's face quality wins, at a higher budget. Arms
D (keystone `last` every 3 segments: pulls her back to the walk's start)
and A (candidate anchors every segment: its anchors barely moved
`face_drop`) were dropped before running. Next: the moving keystone
(`docs/proposals/complete/narrated-long-take-complete.md`, Amendment 1).

## Moving keystone: keyframes

### v1: Klein edit per keyframe (dropped)

Twelve `templates/flux3/image-edit` runs on the speaker still (seed 1110),
one per segment end, each asking for the background "d metres further down
the avenue" (d = 7 to 84). About 1 min each on cuda:0.

- Identity holds: SFace similarity to the still 0.907-0.931.
- Framing is consistent between keyframes but pulled back from the still:
  face width 274 px against the still's 361 (0.76x), so segment 1 would
  read as a dolly-out.
- The recession stalls: keyframes 1-3 move the colonnade back, 4-12 are
  near-identical. Distance asked for in words stops working past ~28 m.

### v2: one plate, widening crops, the matted speaker (approved)

1. **Plate.** `templates/flux3/image-edit` at 2048x1168 on the still
   shrunk to half size in a grey border, asked to outpaint and remove her
   (seeds 1110, 1111; jobs 39f1ab8bdc05, d9d5d922b1cf). Seed 1111 kept: a
   centred colonnade at the end of a tree-lined avenue.
2. **Crops.** Keyframe k (0-12) is a 1.75:1 crop of the plate whose width
   grows geometrically from 1155 px to the plate's 2048 (1.77x over the
   walk, ~4.9% per segment), the building's base held at 56% of the
   height and its centre easing from 72% of the width to the middle,
   resized to 1344x768 with a 3 px Gaussian blur for depth of field.
3. **Speaker.** `remove_background` (RMBG-2.0) on the still (job
   7ed5e7747fdb), pasted onto every crop at the same pixels.

Her face is the still's own pixels in every keyframe: size, position and
identity cannot drift. The backdrop recedes steadily from keyframe 1 to
12. Matte edges (hair, earrings, collar) hold at full size.

Tried first and dropped: `templates/flux3/multi-reference` composites of
the still onto crops 1, 6 and 12 (seed 1110; jobs 302d42a0f24c,
95514085cb39, f0a4fd947702). The backdrop followed the crops and identity
held (0.913, 0.926, 0.930), but face scale wandered at 0.95x, 0.77x and
0.90x: a zoom pump at every segment end.

The chain starts from keyframe 0 (her on the tightest crop), not the
still, whose closer, different building would swap partway through
segment 1. Assets: `asset:uploads/bench/keyframes-v2/kf00.jpg` to
`kf12.jpg`. Don approved the series 2026-11-10.

Watch at CP1: every keyframe holds the same expression and pose, so
each segment lands on the same face. If that reads as a tic, vary the
expression per keyframe.

## CP1: moving keystone, seed 1 - job 514b463a855f

`shot: walk_keyframed`, opening on keyframe 0, keyframes 1-12 as each
segment's last image, otherwise the control's arguments. 12 segments,
219 min wall, no re-rolls.

| Segment | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `face_drop` | 0.006 | 0.007 | 0.020 | 0.014 | 0.008 | 0.010 | 0.013 | 0.020 | 0.010 | 0.032 | 0.041 |

Against CP1's arms at segment 12: control 0.207, candidate 0.205.

| Saturation at | 0 s | 15 s | 30 s | 45 s | 60 s | 75 s | 85 s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| moving keystone | 75.5 | 74.8 | 78.9 | 78.7 | 79.2 | 78.5 | 80.3 |

(Keyframe 0's plate starts warmer than the still, 75.5 against 68.)

Seams: jump_ratio mean 0.60, max 0.83; look_ratio max 0.89; audio level
step max 2.1 dB - the cleanest seams of any CP1 arm.

Eye: the backdrop recedes as the keyframes do (colonnade large at 0 s,
behind her head by 60 s, an avenue of trees at 85 s), with no pull-back.
Face crops at 30/60/85 s match the static long take's at the same
times (both carry the same etched skin texture from about 30 s), and
show none of the candidate's glaze. Whether it reads as a walk is
Don's call on the take.

## CP1: moving keystone, seed 2 - job e7917ab0cab4

Same arm, seed 2. 210 min wall, no re-rolls.

| Segment | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `face_drop` | -0.002 | 0.023 | 0.006 | 0.012 | 0.023 | 0.018 | 0.003 | 0.003 | 0.014 | 0.014 | 0.032 |

| Saturation at | 1 s | 15 s | 30 s | 45 s | 60 s | 75 s | 85 s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| moving keystone s2 | 75.0 | 75.1 | 77.5 | 79.7 | 74.7 | 76.6 | 78.5 |

Seams: jump_ratio mean 0.37, max 0.60; look_ratio max 0.63.

Eye: face crops at 1/30/85 s match seed 1's. One sway inside segment 9
(about 58-61 s): she drifts right of centre and the colonnade comes out
from behind her, sharper, then she is back on her mark by 62 s as the
segment lands on its keyframe. Both seeds replicate the face hold.

### Don's verdict on the moving keystone (2026-11-11)

Faces good on both seeds, "maybe some slight burn". No walking, only sway. Seed 2 drops
lip sync on occasion; seed 1 is better. Don chose a slow lateral camera arc over a walk.

Mouth stillness (YuNet mouth box, grey diff per frame against audio RMS, half-second
bins, flagged when speech > 0.7x median and mouth < 0.45x median): seed 2 had 12 flagged
bins, 7 of them within 0.8 s of a segment end - the closed-mouth keyframes pull the
mouth shut as each segment lands.

## Keyframes v3: camera arc, mid-word mouths, graded plate

One plate, graded to the still's background (Reinhard LAB), cropped along a lateral arc
(left 105 -> 505 px over 12 segments), the matted speaker pasted with a 65 px drift.
Keyframes 1-12 cycle four Klein open-mouth edits of the still, aligned on the YuNet
landmarks. Arms: `bench/arms/narrated-arc.json`, `narrated-arc-latent.json`.

## Arc, seed 1 - jobs f2775de46a93 (arc), 7f9f6f106524 (arc + latent carry + capstone 0.7)

| | moving keystone s1 | arc | arc + latent |
|---|---|---|---|
| face_drop, segments 2-12 max | 0.041 | 0.068 | 0.049 |
| saturation 0/15/30/45/60/75/85 s | 76.0/75.3/79.4/79.2/79.7/79.0/80.8 | 73.8/74.8/78.2/80.9/79.3/77.5/77.2 | 73.8/74.7/76.0/78.4/77.8/78.5/76.5 |
| still-mouth bins | 7 | 3 | 2 |
| seam_jump max / mean | 0.83 / 0.60 | 1.09 / 0.65 | 1.22 / 0.88 |
| texture fine, last vs first segment | 0.148 | 0.002 | 0.009 |

Reading: the arc reads (building and trees cross behind her), no reset, lip sync better.
The face is **more** burned than the moving keystone from about 30 s: deeper, sharper
folds and warmer skin (`arc-faces.jpg`). The texture measure is whole-frame and missed
it. Cause: the Klein open-mouth edits aged the whole face (`kf-faces-v2-v3.jpg`), and
the chain follows its keyframes. Seam scores include the camera move.

## Keyframes v4: the original face, only the mouth blended in

The v3 series with each variant reduced to a feathered mouth ellipse (centre the YuNet
mouth midpoint, radii 0.95 x 0.62 mouth widths, blur 0.14) over the original matte,
colour-shifted to the original on a ring around the ellipse. Arm:
`bench/arms/narrated-arc4-latent.json`.

## Path assessment (2026-11-12)

At 86 s the chain holds narration and pose; burn is not fixed, and identity now rests on
a hand-built keyframe per segment that no agent can build through MCP. Nothing is
tested past 86 s. diffusers 0.43.0 ships Kandinsky S2V 1.0 (reference frame + speech
track, 5 s chunks with FramePack memory, MIT). Don approved: spike S2V on the same still
and narration, run v4 once on H3, then stop keyframe iteration either way.

## Kandinsky S2V 1.0 spike (2026-11-12) - Lite distilled, 86 s, seed 1

Standalone script on lem (`~/spikes/ks2v`, diffusers 0.43.0 beside the server's 0.42.1),
`kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers`, 16 steps, keyframes-v2 kf00 +
the retimed narration, auto CPU offload, cuda:0. 768x512, 25 fps, peak 17.0 GiB, about
2.6 min per 5 s chunk (86 s in about 50 min).

| at 0.5/15/30/45/60/75/85 s | moving keystone s1 | arc + latent s1 | S2V Lite distilled |
|---|---|---|---|
| SFace similarity to first frame | 1/.95/.90/.93/.92/.91/.91 | 1/.91/.90/.87/.91/.90/.90 | 1/.90/.80/.76/.87/.79/.71 |
| saturation | 75.4 -> 80.8 | 73.5 -> 76.5 | 70.9 -> 91.0 |
| face-crop Laplacian variance | 554-826 | 552-995 | 60-238 |
| still-mouth bins | 7 | 2 | 5 |

Reading: fails. Identity drifts to a different, darker face by 85 s, the earrings go,
saturation climbs by 20, and the face is soft throughout (`ks2v-vs-h3-faces.jpg`). The
narration is unbroken and there is no reset, but H3 with the moving keystone holds the
face far better. Lite base (50 steps, guidance 3.0) and Pro (21B, would need 4-bit on
24 GB) are untested.

## Arc v4 + latent carry, seed 1 - job 3147f5720689

| at 0.5/15/30/45/60/75/85 s | moving keystone s1 | arc v3 + latent | arc v4 + latent |
|---|---|---|---|
| saturation | 75.4/75.3/79.4/79.2/79.7/79.0/80.8 | 73.5/74.7/76.0/78.4/77.8/78.5/76.5 | 73.4/73.5/76.0/76.3/75.4/77.0/76.3 |
| SFace similarity to first frame | 1/.95/.90/.93/.92/.91/.91 | 1/.91/.90/.87/.91/.90/.90 | 1/.93/.71/.92/.91/.79/.85 |
| face-crop Laplacian variance | 603/610/700/595/826/554/696 | 614/552/773/955/789/969/995 | 621/558/708/756/944/986/1118 |

face_drop per segment 0.010-0.074 (max at segment 11); still-mouth bins 2, neither near
a segment end; seam_jump max 1.08, mean 0.79; texture fine 0.052.

Reading: the mouth-only keyframes removed the orange, aged cast of v3 and saturation is
the flattest of any arm; lip sync is the best of any arm. The face still sharpens
through the take (crop sharpness nearly doubles by 85 s, folds deepen from about 45 s;
`arc4-faces.jpg`). Moving keystone s1 (v2 keyframes, no latent carry) does not sharpen
this way. Which of latent carry, the graded and blurred plate, or the arc causes it is
not isolated. Per R20, keyframe iteration stops here.

## Arc v4 without latent carry, seed 1 - job ddbac3a46144

The isolating run for #1312: the arc v4 arm with `experimental_latent_carry` off
(`bench/arms/narrated-arc4.json`), everything else as job 3147f5720689. 246 min, two
re-rolls (segments 2 and 6).

Face crop, every sixth frame, per 10 s window (median Laplacian variance of the crop at
256 px / mean HSV saturation of the crop / median SFace similarity to the first frame).
The crop is sized differently from the table above, so compare within this table only.

| window | moving keystone s1 | arc v4 + latent | arc v4, no latent |
|---|---|---|---|
| 0-10 s | 452 / 99.8 / .92 | 477 / 101.3 / .92 | 472 / 101.8 / .92 |
| 10-20 s | 508 / 102.3 / .91 | 489 / 104.4 / .90 | 439 / 104.7 / .90 |
| 20-30 s | 536 / 104.1 / .90 | 533 / 103.7 / .88 | 410 / 107.6 / .88 |
| 30-40 s | 512 / 104.5 / .89 | 482 / 109.2 / .85 | 435 / 106.0 / .89 |
| 40-50 s | 492 / 103.8 / .90 | 604 / 105.0 / .88 | 468 / 104.4 / .89 |
| 50-60 s | 626 / 104.0 / .90 | 680 / 106.3 / .89 | 519 / 107.0 / .89 |
| 60-70 s | 566 / 102.7 / .90 | 808 / 106.7 / .90 | 462 / 106.0 / .89 |
| 70-80 s | 451 / 101.7 / .89 | 710 / 107.4 / .89 | 407 / 104.7 / .89 |
| 80-90 s | 469 / 103.1 / .87 | 856 / 104.7 / .87 | 390 / 102.8 / .89 |

Whole-frame saturation at 0.5/15/30/45/60/75/85 s: 73.3/73.7/77.3/76.6/76.6/75.7/75.0.
face_drop per segment 0.026-0.075 (max at segment 7). Still-mouth bins 3 (moving
keystone s1: 7; v4 + latent: 2). seam_jump max 0.89, mean 0.59 (v4 + latent: 1.08 /
0.79); texture fine 0.050. Lowest single-frame SFace similarity 0.51 (60-70 s window);
v4 + latent dips to 0.21, moving keystone s1 to 0.75.

Reading: latent carry is what over-sharpens the face. With it off, crop sharpness stays
between 390 and 519 for the whole take, where the same keyframes with latent carry climb
from 477 to 856. The plate, the arc and the v4 keyframes are cleared. The v4 mouth-only
keyframes keep their lip-sync gain without latent carry (3 still-mouth bins against 7
for the v2 keyframes). On these measures this is the cleanest 86 s arm, and it is the
shipped `walk_keyframed` configuration with v4-style keyframes. One seed; Don has not
viewed it at the time (`cp1-arc4-s1.mp4`, `arc4-nolatent-faces.jpg`).
Don watched it on 2026-11-23 (#1571 Q4, #1596): no walk, she stands; the face
holds because the pose is pinned. The arm is a standing speaker on a lateral
camera arc, and no record here has a motion metric.

## Masked handoff probe, seed 101-112 - job 64a392dcebe1 (refs #1322)

A test of the handoff ComfyUI-Continuity calls "masked": the previous segment's tail is
written into the new segment's own latent and held under a mask, where the guide chain
passes it as extra condition rows. No engine change - twelve unchained fl2va steps in one
workflow, each with `source_video` (the previous tail, 22 frames, padded to 192),
`mask_video` (22 black frames, then white), `mask_grow` 0, `refine_strength` 1.0, the
tail's first frame as `image`, and the narration slice as `hold_audio`. Plain `dialogue`
conditions otherwise: no keystone, no keyframes, no latent carry. The tail goes through a
VAE encode, not as raw latents. Compared with the `dialogue` control, seed 1
(`20261109-225944-af94be0b`); the two differ in seed as well as handoff.

Drift split into the step across each seam (1 s after minus 1 s before, summed over 11
seams) and the slope inside each segment:

| measure | control: total / seams / in-segment | masked: total / seams / in-segment |
|---|---|---|
| luma | +0.3 / -0.6 / +0.9 | +2.8 / +11.6 / -8.7 |
| saturation | +12.5 / +18.4 / -5.9 | +17.6 / +20.5 / -2.8 |
| face saturation | +21.3 / +33.8 / -12.5 | +24.1 / +39.4 / -15.3 |
| face sharpness | +648 / +624 / +24 | -109 / -145 / +36 |

Face crop per 10 s window (median sharpness / mean saturation / median SFace similarity
to the first frame), same script as the table above:

| window | control | masked |
|---|---|---|
| 0-10 s | 204 / 101.3 / .92 | 169 / 97.1 / .92 |
| 20-30 s | 280 / 109.2 / .89 | 207 / 105.9 / .84 |
| 40-50 s | 546 / 110.6 / .78 | 219 / 110.6 / .71 |
| 60-70 s | 830 / 117.2 / .79 | 203 / 119.6 / .71 |
| 80-90 s | 986 / 118.8 / .74 | 190 / 118.2 / .60 |

Reading. The masked handoff removes the over-sharpening: face-crop sharpness stays
between 156 and 262 for 86 s where the control climbs from 204 to 986, and the crops show
smooth skin at 85 s where the control is etched. It does not remove the colour drift:
saturation still steps up at every seam by the same amount, and brightness now steps up
too. Identity holds less well (similarity .60 at the end against .74), with nothing but
the tail to anchor it. Still-mouth bins 4, all in the first 10 s.

Seam defects of this construction. The mask rounds to whole latent cells, so 18 of the 22
tail frames were held and frames 18-21 were regenerated; the workflow's own join (trim
22) therefore shows a one-frame jump of 3-4x the median frame difference at every seam.
A local join at 18 brings the seam peak to 0.9-3.1x (control 0.9-1.8x), still a visible
bump at about half the seams, and the first seam is followed by ~0.4 s of reframing.
14 min per segment against 18-19 for the guide chain; 165 min for the take.

One seed, different from the control's; Don has not viewed it
(`masked-handoff-s1.mp4`, `masked-vs-control-faces.jpg`).

## Levelled latent carry, seed 1 - job b800065fb772 (refs #1322)

`experimental_latent_carry: "levelled"` (d2967163) on the plain `dialogue` take: each
carried tail's video latents are pulled back, per channel, to the mean and spread of
segment 1's tail before the next segment reads them. No keystone, no keyframes. Same
seed and conditions as the control (`20261109-225944-af94be0b`), so segment 1 is the
same render. 192 min for 12 segments, no re-rolls.

| measure | control: total / seams / in-segment | levelled: total / seams / in-segment |
|---|---|---|
| luma | +0.3 / -0.6 / +0.9 | +4.1 / -4.3 / +8.4 |
| saturation | +12.5 / +18.4 / -5.9 | -2.6 / +6.6 / -9.2 |
| face saturation | +21.3 / +33.8 / -12.5 | +9.2 / +13.7 / -4.5 |
| face sharpness | +648 / +624 / +24 | -170 / -252 / +83 |

| window | control | levelled |
|---|---|---|
| 0-10 s | 204 / 101.3 / .92 | 219 / 100.5 / .93 |
| 20-30 s | 280 / 109.2 / .89 | 239 / 105.2 / .89 |
| 40-50 s | 546 / 110.6 / .78 | 225 / 103.5 / .83 |
| 60-70 s | 830 / 117.2 / .79 | 174 / 107.7 / .81 |
| 80-90 s | 986 / 118.8 / .74 | 107 / 105.5 / .76 |

What the level pulled back grew through the take: the tail's channel means sat 0.061
from the level at segment 2 and 0.191 at segment 12, its spread 1.03x and 1.07x. Each
segment drifts further inside itself even though it starts from a levelled tail.

Reading. The burn is gone: whole-frame saturation ends where it began, face saturation
rises less than half as far, and the face is never etched. The cost is the other
direction: from about 60 s the picture softens (face sharpness 219 to 107) and by 85 s
it is slightly hazy and pale. Identity drifts as in the control (similarity .76 against
.74; face_drop reaches 0.195 at segment 12) - levelling does not hold the face, only the
tone. Still-mouth bins 1. Seam peak 0.7-1.7x the median frame difference, as smooth as
the control.

One seed; Don has not viewed it (`levelled-carry-s1.mp4`,
`levelled-vs-control-faces.jpg`). Untried: a partial pull (the spread left alone, or
half strength) against the late softening, and levelled with the keystone or v4
keyframes for identity.

### Don's verdict (2026-11-13)

On `levelled-carry-s1.mp4`: "she becomes progressively glossy". Rejected; the stills and
the face-sharpness measure read the gloss as softening and missed it. Don closed the
experiment here. The untried combinations above were not run.

## bf16 transformer, seed 1 - gate db33868da007, arm af390360c19b (#1319 stage 1, #1346)

`bench/workflows/narrated-take-bf16.json` is `narrated-take.json` with the transformer's
SDNQ int8 config removed. The transformer loads in bf16 under the same block group
offload; the text encoder and VAE stay int8 SDNQ. Every other argument matches the CP1
control `d5584b91816d` (shot `dialogue`, seed 1, `stop_after` 12, tier `best`, no
counters). Both jobs were submitted inline because the server can't reach `bench/` by
path, so `get_job_workflow` shows what ran.

### Gate (stop_after 1) - job db33868da007

- Wall time 951 s: load 94.6, encode 29, denoise 738.3 (19 passes, ~37 s each), decode 70.9.
- Host RAM: `get_job`'s `host_memory_job_peak_committed_mb` is 37,124 MB. Committed
  memory leaves out file-backed pages, so it misses the bf16 transformer, which is
  mmap'd from its checkpoint. The worker process's peak RSS on lem was 108,325 MB,
  reached at load. In-run RSS was ~98 GB, ~63 GB of it file-backed. `host_ram_gb` was
  set to 110 from the RSS figure.
- Peak reserved VRAM 22,142 MB.
- No admission refusal, no OOM, under 45 min, so the full arm ran.

### Cost

| | int8 control d5584b91816d | bf16 af390360c19b |
|---|---|---|
| wall, 12 segments | 233.0 min | 223.7 min |
| denoise per pass | 54.6 s | 54.5 s |
| host committed peak | 68,747 MB | 37,994 MB |

The bf16 arm loaded nothing (`load_cached`: the worker still held the gate's pipeline),
so its wall time carries no load; the control's load was 58 s. Its passes ran at the
control's pace, not the gate's ~37 s. Committed memory leaves out file-backed pages, and
the bf16 transformer is mmap'd from its checkpoint, so 37,994 MB does not mean bf16 used
less host RAM. The host figure for bf16 is the gate's process peak RSS, 108,325 MB.

### face_drop per segment (chain check; already relative to segment 1)

| segment | int8 | bf16 |
|---|---|---|
| 2 | 0.003 | 0.011 |
| 3 | 0.032 | 0.019 |
| 4 | 0.043 | 0.027 |
| 5 | 0.057 | 0.060 |
| 6 | 0.146 | 0.101 |
| 7 | 0.114 | 0.097 |
| 8 | 0.111 | 0.183 |
| 9 | 0.140 | 0.178 |
| 10 | 0.148 | 0.176 |
| 11 | 0.154 | 0.212 |
| 12 | 0.207 | 0.225 |

Mean over segments 7-12, where CP1's burn shows: int8 0.146, bf16 0.179. Both arms fail
`texture_ratio` on segments 9-12 at the same size (int8 2.12 / 2.25 / 2.51 / 2.39, bf16
2.17 / 2.32 / 2.49 / 2.30, from each job's warnings).

### Face crop at the CP1 windows (`bench/face_windows.py`)

Sharpness (median Laplacian variance of the face crop), saturation (mean HSV S of the
crop) and SFace similarity to the face at 0.5 s. This script's crop and scale differ
from the earlier sections' scratch measure (the control reads 90 here against 204
above at 0-10 s), so only the two columns in this table compare with each other.
Growth is read from each arm's own 0-10 s window, because different weights give a
different segment 1.

| window | int8: sharp / sat / sim | bf16: sharp / sat / sim |
|---|---|---|
| 0-10 s | 90 / 101.7 / .92 | 103 / 101.5 / .94 |
| 20-30 s | 167 / 109.6 / .90 | 120 / 115.2 / .90 |
| 40-50 s | 283 / 111.9 / .80 | 252 / 118.5 / .80 |
| 60-70 s | 573 / 118.4 / .80 | 700 / 127.4 / .76 |
| 80-90 s | 807 / 120.4 / .74 | 894 / 120.4 / .72 |
| growth 0-10 to 80-90 | 9.0x / +18.7 / -.18 | 8.7x / +18.9 / -.22 |

Face strip (0.5 / 40 / 60 / 85 s, int8 row above bf16): `asset:bench/1346-bf16-face-strip.jpg`
in workspace `constitution-walk-3`, written by `bench/face_windows.py` from the two takes
(`output:BenchNarratedTake/20261109-225944-af94be0b/final/BenchNarratedTake-take.1-0.0.mp4`,
`output:BenchNarratedTakeBf16/20261114-081739-b46f591b/final/BenchNarratedTakeBf16-take.1-0.0.mp4`).
Whether the bf16 row looks less burnt is Don's call (plan Q3).

### Verdict

**Precision is not a burn lever at int8 to bf16** (seed 1). The bf16 arm burns at
the control's rate: face_drop reaches 0.225 against 0.207 at segment 12 (mean over 7-12
0.179 against 0.146), sharpness grows 8.7x against 9.0x, saturation +18.9 against +18.7,
and identity falls .22 against .18. Only the sharpness growth is lower in bf16, by an
amount one seed can't separate from noise. The rest is level or worse. A lever would
have shown as a clear drop, as int4 to int8 did (`tiers.md`: crust 1.6x instead of 4.5x).
None showed, so this is not a marginal result and needs no second seed. The burn left
at int8 is not quantization error. A higher-precision tier would not remove it, and
#1319's TP trigger (a) is not met.

## Seam restore (ref2va tail redraw), seed 1 - early ccb20cd03ffa, arm da4a93845ba9 (refs #1325, #1351)

Before each seam k, the restore redraws segment k's frames 68-191 (124 frames, on H3's
17n+5 grid) as ref2va. Each redraw runs `refine_strength` 0.3 at shift *s* = 12, which is
ComfyUI *d* = 0.3 / (12 - 11*0.3) = 0.0345. It takes the still as reference, segment
k+1's prompt, the matching 124-frame narration as `hold_audio`, and seed 1000+k. Restore
frames 102-123 become segment k+1's 22-frame guide, and frame 102 becomes its image.
Segment k keeps its own unrestored tail in the output. The control is reused, not re-run:
`aed61997052a`, `bench/seam-restore-control`, 5912 s.

- **Control take:** `bench/seam-restore-control/20261114-181113-99c25c22/final/SeamRestoreControl-take.22-0.0.mp4`
- **Arm take:** `bench/seam-restore/20261115-200029-ff99d30b/final/SeamRestoreProbe-take.37-0.0.mp4`

Both are 1042 frames, 6 segments, with audio. lem was on diffusers `0.44.0.dev0` @
`43e30028` (`get_diffusers_state` before the early job: `{"status":"idle",
"version":"0.44.0.dev0","commit":"43e30028af5120d8b0868cb6975b9fad39cc4fab"}`). Each
arm job ran alone on lem, after `clear_memory` on both cards.

The construction matches the control. The restore workflow, diffed against the control
with `release_pipeline` stripped, differs only in three places:
- the `rtailsrc`/`raud`/`restore`/`rtail` steps, which replace the control's `tail` steps;
- `key k`'s and `seg k`'s guide source (`rtail k-1` instead of `tail k-1`);
- the description.

Variables, seeds, prompts, still, audio slices, size and schedule are identical.

Two failed jobs came first. Neither is part of the arm:
- **`dd3e9db5f675`** (plan v3): refused in `restore01`, 874 s in. Its 120-frame source was
  off the 17n+5 grid (#1372). Host peak 66.3 GB, and it never denoised a restore.
- **`782ceef4f82e`** (plan v5): seg01 finished, 192 frames in 903 s. restore01 completed
  all 19 passes (+1072 s to +2181 s). The job was then SIGKILLed by the OOM killer about
  41 s into `decode.video`. Host committed memory peaked at 124 151.9 MB, against 128 GB
  on lem, because seg01's fl2va and restore01's ref2va pipelines were resident together.
  Plan v6 added `release_pipeline: true` to every segment and restore step.

**Gate** (early job `ccb20cd03ffa`, run `20261115-190311-7fd38e7b`, take
`bench/seam-restore-early/20261115-190311-7fd38e7b/final/SeamRestoreProbeEarly-take.9-0.0.mp4`,
362 frames, 47.6 min, host peak 66 058.8 MB). The gate compares seg02 against the
control take's frames 192-361:

| measure | control | restore |
|---|---|---|
| seg02 face-sharpness rise (seam + in-segment) | +4.6 (-16.1 + 20.7) | -9.5 (-22.4 + 12.9) |
| seg02 face-saturation rise | -3.3 (-0.6 - 2.6) | +0.4 (+3.6 - 3.1) |
| seam-1 score (peak / median) | 1.37 | 1.40 (1.02x the control) |

The gate passed: the arm's rise is below the control's, and its seam score is under
1.5x the control's. The full job ran.

Early-job timing (`get_job(ccb20cd03ffa)` step timing). `load_cached` was false on every
step, as `release_pipeline` intends.

| step | load | encode | denoise | per pass | decode |
|---|---|---|---|---|---|
| seg01 | 57.9 s | 33.7 s | 680.4 s | 34.3 s | 60.2 s |
| restore01 | 57.0 s | 93.7 s | 746.2 s | 39.2 s | 39.5 s |
| seg02 | 56.7 s | 48.4 s | 892.2 s | 46.9 s | 59.5 s |

- **Loads** took 171.6 s in total, 57.0 s of it for the restore.
- **Restore denoise** took 746.2 s (one restore, restore01).

**Full job `da4a93845ba9`** (run `20261115-200029-ff99d30b`, cuda:1). 209.2 min wall
time against the control's 98.5 min. Host peak 67 473.1 MB, against the control's
71 057.0 MB.

Measurements: every frame was measured, using YuNet's largest face. The drift split
uses 1 s endpoint windows, the `bench/driver.py` `_split` rule.

| measure | control: total / seams / in-segment | restore: total / seams / in-segment |
|---|---|---|
| luma | -0.5 / -0.8 / +0.3 | -3.0 / -9.0 / +5.9 |
| saturation | +8.8 / +9.4 / -0.7 | +17.0 / +21.4 / -4.4 |
| face saturation | +8.3 / +11.8 / -3.5 | +15.1 / +29.8 / -14.7 |
| face sharpness | +105 / +32 / +73 | +251 / +137 / +114 |

Face-sharpness step at each seam, from seg k's last 1 s to seg k+1's first 1 s:
- control: -16.1, -1.3, +30.8, +22.8, -3.9
- restore: -22.4, -1.9, +63.7, +26.3, +71.0

Face windows: median sharpness / mean saturation / SFace similarity to the 0.5 s face,
sampled every 0.5 s. The take is 43 s, so the windows are 10 s back to back.

| window | control | restore |
|---|---|---|
| 0-10 s | 94 / 99.3 / .94 | 91 / 100.3 / .94 |
| 10-20 s | 100 / 101.1 / .92 | 90 / 106.5 / .92 |
| 20-30 s | 156 / 104.6 / .89 | 171 / 114.1 / .90 |
| 30-40 s | 211 / 107.2 / .83 | 259 / 114.6 / .83 |
| 40-43 s | 331 / 106.8 / .78 | 407 / 116.6 / .79 |

Seam jumps. The join jump is the frame difference from (seg k, 191) to (seg k+1, 22)
over the median frame difference (control 6.33, restore 6.07). The detail step is face
median sharpness and mean saturation over the 6 frames either side of the join.

| seam | control: jump / sharp / sat | restore: jump / sharp / sat |
|---|---|---|
| 1 | 1.18x / 192 -> 77 / 99.4 -> 97.8 | 1.21x / 189 -> 78 / 98.9 -> 101.6 |
| 2 | 1.19x / 70 -> 138 / 97.7 -> 104.3 | 1.22x / 66 -> 120 / 102.4 -> 113.0 |
| 3 | 1.46x / 96 -> 100 / 102.7 -> 106.3 | 1.45x / 92 -> 126 / 110.1 -> 118.9 |
| 4 | 1.55x / 108 -> 160 / 106.3 -> 109.2 | 1.22x / 142 -> 194 / 117.6 -> 121.9 |
| 5 | 1.59x / 206 -> 321 / 103.7 -> 105.8 | 0.84x / 399 -> 482 / 113.8 -> 118.0 |

The peak frame difference within -2..+3 frames of each join gives the same ratios. The
one exception is control seam 1, where it is 1.32x at frame 195.

How far the redraw moved: `rtail k` (restore frames 102-123) against seg k's frames
170-191.

| seam | mean abs diff | face sharpness change | SFace similarity |
|---|---|---|---|
| 1 | 2.8 | -20.2 | .950 |
| 2 | 2.8 | -2.0 | .949 |
| 3 | 2.8 | -0.5 | .974 |
| 4 | 2.9 | +10.5 | .963 |
| 5 | 3.2 | +23.0 | .949 |

Still-mouth bins: 0 control, 0 restore. The mouth box here is approximated from YuNet's
mouth-corner landmarks (1.5 x 1.0 corner widths). It is not `lip_sync`'s box, so these
counts don't compare with the other sections'.

Full-job timing (`get_job(da4a93845ba9)` step timing). `load_cached` was false on every step, as
`release_pipeline` intends.

| step | load | encode | denoise | per pass | decode |
|---|---|---|---|---|---|
| seg01 | 47.4 s | 19.5 s | 743.8 s | 39.3 s | 59.8 s |
| restore01 | 57.6 s | 95.8 s | 859.7 s | 45.2 s | 40.6 s |
| seg02 | 51.4 s | 38.1 s | 1038.7 s | 54.7 s | 58.0 s |
| restore02 | 57.1 s | 96.8 s | 867.4 s | 45.2 s | 41.6 s |
| seg03 | 51.2 s | 45.5 s | 1039.7 s | 54.7 s | 58.0 s |
| restore03 | 58.6 s | 99.9 s | 863.1 s | 45.2 s | 43.1 s |
| seg04 | 205.5 s | 34.5 s | 1035.4 s | 54.5 s | 63.3 s |
| restore04 | 56.1 s | 101.6 s | 865.0 s | 45.3 s | 42.2 s |
| seg05 | 213.8 s | 34.0 s | 1036.6 s | 54.6 s | 59.2 s |
| restore05 | 57.9 s | 102.1 s | 861.3 s | 45.2 s | 39.8 s |
| seg06 | 57.1 s | 40.5 s | 1037.4 s | 54.6 s | 65.9 s |

- **Loads** took 913.7 s in total, 287.3 s of it for the restores.
- **Restore denoise** took 4316.5 s, 72 min, which is a third of the job.
- **Segment passes** ran at 54.6 s against the control's 46.9 s and the early job's 46.9 s
  (seg02). Nothing in the step timing explains this.

The probe used about 5.1 h of lem time against the 4 h approved: early 47.6 min, full
209.2 min, and about 52 min on the failed jobs.

The only ruling this record states is the gate's. Whether the restore helps is Don's
viewing verdict, on the two take paths above. One seed.

## Cut probe at the #1311 keeper's 41.0 s cut (#1385 stage A, #1388)

The keeper is GettysburgJoin `be80b3c3` (job 86e43a45af77, workspace `drill-1311-2`, left
untouched). It joins passage A (job 48c68b1e1c72, run `45d023c8`, `speaker.jpg`) to passage B
(job 50b48953037f, run `5760a9e4`, `gettysburg/speaker-angle-b.jpg`) at 41.0 s. Everything
below ran in workspace `bench`, one H3 job at a time.

The measure is `bench/cut_windows.py` (new): `bench/face_windows.py`'s measure, which is
YuNet's largest face, the Laplacian variance of its gray crop, and SFace cosine, taken in
1 s windows sampled every 0.25 s. Each window is the median. "SFace across the cut" is
the cosine between the mean features of the 1 s on each side. A clip's numbers sit a
few percent off the source's because every arm is re-encoded.

### The keeper

`cut_windows.py pair A B` on the two source takes:

- **A climbs to its end.** It starts at about 360, sits at about 650-800 over 31-38 s,
  and reaches 1059 and **1141** in its last 2 s.
- **B opens at 276**, a step of **0.24x (-76%)** at the cut.
- **B holds at about 200-280 for its first 17 s.** It rises to about 600-900 after 45 s.
  Its only window at or above A's end level is one spike at 54-55 s (1228), so it never
  reaches that level for more than a second.
- **SFace across the cut is 0.913.**

This corrects `bench/records/drill.md`'s "Resets at the cut: none" (see the correction
under it there). `detail_ratio` 0.86 is a whole-frame measure. The face crop loses about
three quarters of its detail at the cut and does not regain it for the length of B's
first segment.

### The arms

Each arm is a 16 s clip: A's last 8 s (frames 792-983), then 8 s of B or its replacement.
The cut is at 8.0 s.

| Arm | What follows the cut | Job | File (workspace `bench`) |
|---|---|---|---|
| C | the keeper's own cut, trimmed (join frames 792-1175) | 359bca51bb43 | `BenchCutProbeCJ/20261116-160223-dcd1316b/final/arm-c-0.0.mp4` |
| J | B's first 8 s in four 2 s chunks, `sharpen` 1.1 / 0.75 / 0.45 / 0.2, rejoined | 359bca51bb43 | `BenchCutProbeCJ/20261116-160223-dcd1316b/final/arm-j-0.0.mp4` |
| S | B's segment 1 re-rendered from angle B sharpened to A's end level | 88dc63d36f81 (render), f522b8e3c84d (clip) | `BenchCutProbeSL/20261116-163339-fc4b4c3f/final/arm-s-0.0.mp4` |
| L | B's segment 1 re-rendered from A's frame 980 through flux3 image-edit | 094d3eee5576 (render), f522b8e3c84d (clip) | `BenchCutProbeSL/20261116-163339-fc4b4c3f/final/arm-l-0.0.mp4` |

The inputs:

- **C and J** come from `bench/workflows/cut-probe-cj.json`. J uses only `trim_video`,
  `sharpen` and `concat_videos`.
  - B's chunks rejoin as one continuous take (`continuous_joins`, `seam_fade_ms` 0), so
    B's audio passes through, and that head then joins A's tail with `trim_frames` 0.
  - The amounts were calibrated locally with Pillow's UnsharpMask (radius 2, the
    `sharpen` task's filter) on B's 1 s windows. The first is matched to A's last 1 s.
- **The S still** is `bench/workflows/cut-probe-stills.json` (job 6ae8e4f404d1, run
  `BenchCutProbeStills/20261116-160341-815995d8`). It is `arm-s-still-0.0.png`: angle B
  through `sharpen` 0.36, which measures **1119** against 634 unsharpened (-2% from 1141).
- **The L frame** is `arm-l-frame-0.0.png` from the same job. It is A's frame 980
  (40.83 s), the sharpest face in A's last 2 s, at 1558 (that span's median is 1091).
  - It went through `templates/flux3/image-edit` with 7a326418cd63's instruction and
    seed 1311 (job 314c4f2dee50,
    `templates/flux3/image-edit/20261116-160404-0035fcca/final/Flux3KleinImageEdit-edit.1-0.0.jpg`).
  - The edited still measures **2085**. The gate skips the render only below 799 (30%
    under 1141), so **the gate passed** and L was rendered.
- **The S and L renders** are `templates/minimax/narrated-take` with B's job's arguments
  (narration, script, scene, speaker, `shot` `standing`, seed 1311). Only `image`
  changed, and `stop_after` is 1. The renders are
  `templates/minimax/narrated-take/20261116-160645-788405be/final/MiniMaxH3NarratedTake-take.1-0.0.mp4`
  (S, 13.7 min) and `.../20261116-162036-dbdd2de4/final/...` (L, 12.3 min).
- **The S and L clips** come from `bench/workflows/cut-probe-sl.json`.

### Sharpness and identity at the cut

Measured with `cut_windows.py clip <arm> 8`:

| Arm | last 1 s before | first 1 s after | step | SFace across the cut |
|---|---|---|---|---|
| C | 1079 | 251 | 0.23x (-77%) | 0.902 |
| J | 1098 | 1091 | 0.99x (-1%) | 0.921 |
| S | 1111 | 437 | 0.39x (-61%) | 0.913 |
| L | 1104 | 949 | 0.86x (-14%) | 0.942 |

Per second after the cut (8-16 s of the clip):

| Arm | 8-9 | 9-10 | 10-11 | 11-12 | 12-13 | 13-14 | 14-15 | 15-16 |
|---|---|---|---|---|---|---|---|---|
| C | 251 | 215 | 196 | 253 | 194 | 252 | 212 | 192 |
| J | 1091 | 949 | 596 | 733 | 393 | 490 | 294 | 258 |
| S | 437 | 353 | 297 | 409 | 312 | 436 | 342 | 304 |
| L | 949 | 778 | 756 | 880 | 795 | 930 | 857 | 704 |

Before the cut, all four clips read 684, 608, 535, 637, 589, 720, then about 1000 and
about 1100: it is the same A tail.

### Does B's opening keep the added detail through 8 s?

- **S: partly, at a lower level.** The still was raised to 1119, but the render's first
  second is 466 (source segment) and its 8 s settle at about 300-450 (median about 350).
  That is about 1.4x B's 200-280 over the same seconds, but a third of the still's level.
  H3 drops most of the added sharpening in the first second and keeps the rest to 8 s.
- **L: yes, at about three quarters of A's end level.** The source segment reads 984
  first, then 726-963 to 8 s, without a downward trend until the last second (726). The
  edited still was 2085, so the render keeps about 40-45% of it. That is still 3-4x B's
  opening.
- **J holds by construction.** It is a filter, not a render. Its step-down (1091 down to
  258) is the four amounts tapering into B's own level.

### Limit

S and L re-render only B's first segment (`stop_after` 1, plan Q3). They show how B would
open from a new start image. They do not show B's later segments, which chain from that
opening and are not rendered here. A full-B re-render, and whether the opening's level
carries through B's own chain, is outside this probe. Each arm is one seed (1311).

This record gives no ruling on the arms. Which reads best at the cut is Don's viewing
verdict (plan Q2), on the four clips above.

## #1399 turbo version vs burn (#1403)

_Bench by the lead agent, model `claude-opus-5-5` via `anthropic`, 2026-11-17._

The question: do the newer lightx2v turbo files burn less on an 8-segment H3 chain than
the ones the templates ship? Each new file runs on the #1326 probe it replaces, at the
same seed (42), prompt, size (960x544), segment count (8) and check settings (check on,
retries 0). Only `lora_weight_name` moves. The two probe workflows are copied unchanged
into `bench/workflows/probe-1399-*.json`. The controls are #1326's own runs, reused and
re-measured.

| Arm | Probe | Turbo file | Steps (evals) | Shift video/audio | Partition | Job | Workspace |
|---|---|---|---|---|---|---|---|
| A0 | chained-segments (cs-0) | `minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16` | 5 (4) | 6/3 | fl2va | `5fa5a09b083f` | probe-1326 |
| A1 | chained-segments | `minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16` | 5 (4) | 6/3 | fl2va | `372b4229b0a1` | probe-1399 |
| B0 | chain-video-continuity (cvc-0) | `minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16` | 9 (8) | 12/3 | ref2va | `fecc614dc513` | probe-1326 |
| B1 | chain-video-continuity | `minimax_h3_ref2v_turbo_8step_v1.1_768p_bf16` | 9 (8) | 12/3 | ref2va | `8f7d30d7434e` | probe-1399 |
| C | B1 + #1151 anti-burn 0.5 | - | - | - | ref2va | did not run | - |

- **Shifts.** ModelTC's spec page lists no shift for v1.3 or v1.1, so each arm keeps its
  predecessor's: fl2va 6/3 and ref2va 12/3.
- **Partitions.** `validate_workflow` refuses the ref2v v1.1 file on the fl2va probe
  (cross-partition). That is as designed, so no ref2v file ran on fl2va.
- **Runs.** One H3 job at a time on lem. Each job's `note` names its arm.

### Build

`get_diffusers_state` at the bench:

    {"status": "idle", "version": "0.44.0.dev0",
     "commit": "1dabc292d8413638cf0666cca6d7a6c2c765befa", "revert": false}

The controls ran on 2026-11-14 on lem develop @ 0a60c514. Their job records do not hold
the diffusers commit. Every `get_diffusers_state` recorded in that week (the move-seeds
audit and the seam-restore record of 2026-11-15) reads `43e30028`, so the controls very
likely ran on `43e30028`, not `1dabc292`.

**The new arms and their controls therefore ran on different diffusers builds.** A
difference smaller than this tolerance is not attributed to the turbo file:
- creep: ±15%;
- per-seam lightness step: ±0.3;
- mean |L|: ±0.1.

That tolerance is also the noise floor of one seed per arm.

The measures are deterministic per file: measuring the same file again gives the same
numbers. The spread between runs comes from the seed and the build, not from the
measure.

### The face measure has no face to measure

The plan's burn measure is face-crop sharpness creep and SFace (YuNet + SFace,
`bench/face_windows.py`'s measure, per 1 s window in `bench/face_creep.py`).

The #1326 subject is a toy astronaut with a gold-mirrored visor, and it has no face.
YuNet finds a "face" in:
- A0: 2 of 140 samples;
- A1: 31 of 140;
- B0: 38 of 164;
- B1: 17 of 164.

Those hits are on the visor and suit and sit at a scale of 20 to 900. No arm has a
detection in both its first and its last 1 s window. **Face creep and SFace, first to
last, are unmeasurable on every arm.**

In their place, `bench/region_creep.py` (new) takes the same Laplacian variance of the gray
frame, per 1 s window (median of samples every 0.25 s), on two regions:
- a fixed centre box (x 35-65%, y 5-60%);
- the whole frame.

The box does not track the subject. A's astronaut sits left of centre, and B's framing is
tighter. The whole frame is the steadier of the two. Neither reads chroma noise. B0's
background ends in coloured speckle that a viewer reads as burn, while its gray Laplacian
falls.

### Measurements

| | A0 | A1 | B0 | B1 |
|---|---|---|---|---|
| Face creep / SFace first to last | no face | no face | no face | no face |
| Whole-frame sharpness, first 1 s to last full 1 s | 687 -> 1956 (x2.85) | 640 -> 1904 (x2.97) | 158 -> 105 (x0.67) | 111 -> 163 (x1.47) |
| Centre-box sharpness | 1418 -> 1701 (x1.20) | 1312 -> 2242 (x1.71) | 466 -> 129 (x0.28) | 354 -> 389 (x1.10) |
| `segment_looks.detail`, seg 1 first to seg 8 last | 5.584 -> 8.078 (x1.45) | 5.711 -> 8.391 (x1.47) | 4.549 -> 6.396 (x1.41) | 4.721 -> 6.209 (x1.32) |
| Lightness, start to end | 81.00 -> 81.01 | 80.24 -> 73.59 | 82.02 -> 68.64 | 71.32 -> 55.30 |
| Saturation, start to end | 13.68 -> 18.52 | 13.14 -> 15.78 | 17.17 -> 23.82 | 13.19 -> 17.86 |
| Per-seam lightness step, seams 1-7 | 0.63, 0.21, 0.19, -0.46, 0.10, -0.67, -1.38 | 0.54, 0.12, 0.54, -0.50, 0.47, -0.43, -0.39 | -2.15, -1.28, -2.05, 0.61, -0.76, -1.04, -0.93 | -4.54, -3.80, -12.72, 7.70, -2.83, -1.83, -1.14 |
| Mean seam \|L\| | 0.52 | 0.43 | 1.26 | **4.94** |
| `chain_check` fails | 0 | 0 | 7 (segs 2-8, jump_ratio) | 2 (segs 4-5, jump_ratio + look_ratio) |
| Wall time (denoise) | 14.6 min (496 s) | 15.2 min (493 s) | 62.6 min (3224 s) | 53.8 min (2580 s) |
| Transformer passes | 32 | 32 | 64 | 64 |

- **Audio.** `analyze_seams` warns on seam level steps above 3 dB:
  - A0: seams 3, 6 and 7;
  - A1: seams 1-3;
  - B0: seams 2, 4 and 6 (8.0, 7.1 and 14.1 dB);
  - B1: seams 3, 4, 6 and 7 (5.8, 7.4, 5.5 and 4.6 dB).
- **A1's audio level.** It sits about 20 dB above cs-0's.
- **B1's seam jumps.** B1's seam `jump_ratio` is lower than B0's at 5 of 7 seams (1.7 to
  2.4 against B0's 7.8 to 15.1).
- **B1's lightness.** It opens 11 points darker than B0 and loses 16 more by the end.
  Segment 4 drops to 52 (seam 3, -12.7), and segment 5 recovers 7.7.

### Reading

The bar is "burns less": creep at most 0.7x its own control, with SFace and seams no worse.

- **A1 (fl2v v1.3) does not burn less than A0.**
  - Its creep is no lower on either region (whole frame 1.04x A0's, centre box 1.43x),
    and its detail climb matches (x1.47 against x1.45).
  - Its seams are within tolerance (mean |L| 0.43 against 0.52).
  - It darkens by 6.6 where A0 holds lightness.
  - It does not meet the bar.
- **B1 (ref2v v1.1) fails the bar on seams, whatever its creep.**
  - Its mean seam |L| is 4.94 against B0's 1.26, nearly four times as large, and far
    outside tolerance. The bar asks seams no worse.
  - It does pass `chain_check` more often (2 fails against 7), and its seam frame jumps
    are smaller.
  - Its detail climbs less (x1.32 against x1.41).
  - Its whole-frame Laplacian rises (x1.47) where B0's falls (x0.67). That says more
    about B0's softening than about B1's burn.
- **No file met the bar, so no catalog entry is added.**

### Arm C did not run

The gate has two conditions:
1. B1's face-sharpness creep is at most 0.7x A0's;
2. B1's `chain_check` fails are no worse than B0's.

- **Condition 2 is met:** B1 has 2 fails, B0 has 7.
- **Condition 1 cannot be evaluated as written,** because no arm has a measurable face.
  - The stand-ins split. On the whole frame, B1's x1.47 is 0.52x A0's x2.85, which opens
    the gate. On the centre box, B1's x1.10 is 0.92x A0's x1.20, which shuts it.
  - A gate that cannot be read is not met, so C, about 55 min of lem, did not run.
  - `validate_workflow` was not tried for anti-burn on ref2va. Its catalog entry lists
    fl2va only.
- **C could not have met the bar either way.** It is B1 plus anti-burn, so it would also
  have to bring the seams from 4.94 back to B0's 1.26.

### Limits

- **One seed** per arm.
- **Different diffusers builds** for the new arms and the controls (see *Build*).
- **The burn measure is a stand-in.** It is the whole-frame and fixed-box gray Laplacian,
  not the face measure, and it misses chroma noise.
- **Any future turbo-version bench needs a different subject.** It needs a subject with a


## Kandinsky S2V Pro 4-bit probe (2026-11-16 to 11-18, #1339) - Pro distilled, 20 s gate, seed 1

**Result: fails the 20 s gate on all three thresholds, so the 86 s take was not run.**

### Path taken

This used the plan's fallback for the waveform case, outside the dw server. S2V's encoder
step takes `audio` as a 16 kHz mono waveform. dw's argument realization decodes only
image and video media (`dw/argument_media.py`), so an `asset:` wav reaches the pipeline as
a path. **Onboarding needs an `audio` media branch.** `bench/arms/ks2v-pro-4bit.json` (workflow `bench/workflows/ks2v-pro-4bit.json`) is
the dw shape, and it validates. The probe that ran is `bench/ks2v_pro_probe.py`, run from
`lem:~/spikes/ks2v` on **the spike venv's interpreter** (`~/spikes/ks2v/venv/bin/python`,
the 2026-11-12 standalone venv), not the dw server's venv.

- Inputs: `kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers`, 16 steps, 768x512,
  25 fps, seed 1, cuda:0, with these files from workspace `constitution-walk-3`:
  - the still: keyframes-v2 kf00, `asset:uploads/bench/keyframes-v2/kf00.jpg`;
  - the narration: `asset:bench/constitution-narration-retimed.wav`.
- diffusers 0.43.0, torch 2.14.1+cu130, in the spike venv (`RECORD` lines in the logs
  below). The dw server on lem reports its own diffusers separately (0.44.0.dev0 at
  e84bda1c on 2026-11-18). It didn't run this probe.
- Backend that loaded: **SDNQ int4**, on the first try both times. bnb nf4 was never needed.

### Attempt 1: 4-bit, encoders on model CPU offload (2026-11-16)

GPU OOM in `KandinskyS2VDistilledCoreDenoiseStep`, chunk 1: 21.02 GiB allocated by PyTorch
and 23.43 GiB in use on a 23.56 GiB card, while trying to allocate 862 MiB. The automatic
retry with group offload crashed in the probe script itself. It called
`enable_group_offload` on the Qwen2.5-Omni thinker, which has no such method (fixed in
a732352d). Log: `lem:~/spikes/ks2v/pro-gate-20s.log`.

**Pro distilled at 4-bit does not fit 24 GB without offloading the transformer.**

### Attempt 2: 4-bit, transformer group-offloaded (2026-11-18)

Only the transformer was group-offloaded (block level, with a stream). The encoders, CLIP
and the VAE stayed on model CPU offload. Log: `lem:~/spikes/ks2v/pro-gate-20s-go.log`.
Output: `lem:~/spikes/ks2v/pro-gate-20s-go-s1.mp4`, 500 frames at 25 fps (20.00 s) with a
20.00 s AAC narration track.

- **Peak VRAM: 17.1 GiB allocated, 17.6 GiB reserved.**
- **Host memory: about 48 GB RSS for the probe.** The pinned transformer and the 7B thinker
  pushed lem into swap. At 04:52 UTC the kernel OOM killer took the dw server's worker
  (pid 1304878, `dw-serve.service`), not the probe. sshd took minutes to answer while it
  thrashed.
- **Sampling took 143.9 min for 4 chunks, 36.0 min per chunk on average.** By chunk:
  - chunk 1: 89.3 min, with step 3 alone taking 75 min of swap thrash;
  - chunk 2: 20.9 min;
  - chunk 3: 17.1 min;
  - chunk 4: 12.5 min, at 46.7 s a step once the memory pressure cleared.

  Even the steady rate is about 5x Lite distilled's 2.6 min per chunk. At that rate an
  86 s take (18 chunks) would need about 3.7 h with lem's memory otherwise idle.

### Face table at the gate

Measured with `bench/ks2v_gate.py`, YuNet 2023mar and SFace 2021dec, all four takes in the
same script. SFace is the cosine to each take's own 0.5 s face. Saturation is the mean HSV S
of the YuNet face crop. The Laplacian is the variance of that crop in grey, at native scale.
Still-mouth bins are half-second bins over 0-20 s where the narration's RMS is above 0.7x
its median and the mouth box's frame diff is below 0.45x its median.

This script's tight crop reads saturation and Laplacian on a different scale from the
2026-11-12 table, so those two columns compare only within this table. SFace reproduces
the 2026-11-12 row to within 0.02. Re-run over 0.5/15/.../85 s, it gives keystone
1/.95/.90/.93/.92/.90/.90 and Lite 1/.90/.81/.76/.86/.80/.73.

| at 0.5/5/10/15/19.5 s | moving keystone s1 | arc + latent s1 | S2V Lite distilled | **S2V Pro distilled, 4-bit** |
|---|---|---|---|---|
| SFace similarity to first frame | 1/.87/.93/.95/.95 | 1/.91/.85/.91/.92 | 1/.85/.77/.90/.85 | **1/.76/.69/.73/.72** |
| SFace similarity to kf00 | .93/.86/.92/.95/.94 | .94/.92/.84/.88/.90 | .94/.81/.74/.87/.80 | **.91/.77/.68/.73/.69** |
| saturation | 105.3/104.8/107.1/100.1/109.7 | 102.6/109.1/115.2/109.5/107.4 | 93.9/88.8/105.2/100.9/107.1 | **92.0/93.2/98.4/97.4/97.4** |
| face-crop Laplacian variance | 312/208/210/308/305 | 327/285/206/257/375 | 159/66/33/49/51 | **114/96/61/71/94** |
| still-mouth bins (0-20 s) | 0 of 40 | 0 of 40 | 0 of 41 | 0 of 41 |

Sources:
- moving keystone s1: run `20261110-230854-abc647e9`;
- arc + latent s1: run `20261112-040003-f9eb4c89`;
- Lite distilled: `lem:~/spikes/ks2v/lite-distill-86s-s1.mp4`.

The two H3 runs are under `constitution-walk-3/outputs`; each uses its `take.1-0.0.mp4`.

The kf00 row comes from the same script run with `--ref` set to kf00 (2026-11-18). That
run reproduced every other row exactly. kf00 is the reference `face-drift-check` uses. The
first-frame row's reference, the Pro take's frame 12 (0.5 s), is also on the server as
`asset:bench/ks2v-pro/pro-gate-20s-ref-0.5s.png`.

Pro files on the server, workspace `constitution-walk-3`:
- the take: `asset:bench/ks2v-pro/pro-gate-20s-go-s1.mp4`;
- the contact sheet: `asset:bench/ks2v-pro/pro-gate-20s-faces.jpg`.

### Gate decision

| threshold | Pro at 20 s | |
|---|---|---|
| SFace ≥ 0.88 | 0.72 at 19.5 s, and never above 0.76 after 0.5 s (against kf00: 0.69, never above 0.77) | **fails** |
| saturation rise ≤ 5 | 92.0 → 97.4, +5.4 | **fails** |
| Laplacian within the H3 arms' range (206-375, both H3 arms over the same samples) | 61-114 | **fails** |

**The gate fails, so the run stopped at 20 s, as the plan says.** Under Don's 2026-11-17
ruling there is no third attempt and no further download. The Pro-distill weights stay in
lem's default HF cache (`~/.cache/huggingface`); deleting them is Don's call.

### Contact sheet

`lem:~/spikes/ks2v/pro-gate-20s-faces.jpg` has one row per take, at 0.5/5/10/15/19.5 s.

Reading: Pro starts close to the still. By 5 s the face is rounder and smoother, with
waxy skin and softer folds, and by 10 s it reads as a different woman. It does not come
back by 19.5 s. Both H3 rows hold the face and its folds. Lite drifts too, but less than
Pro over the same 20 s. The earrings, scarf and background hold in every row.

Pro at 4-bit is softer than Lite distilled at the start (114 against 159 at 0.5 s) and
loses identity faster. Whether 4-bit SDNQ caused this or Pro does it anyway isn't
isolated: an unquantized Pro (21B) needs about 42 GB for its transformer alone.

## LongCat-Video-Avatar 1.6 INT8 (2026-11-19, #1465)

It fits a 3090 only with block streaming, at 255 s per extra window. It fails the 30 s
gate on SFace to kf00 (0.80 at 15 s) and on 256 px sharpness (254 against 410 at
20-30 s). See `bench/records/longcat-avatar.md`.

## Keystone attention: step 1, the block-numbering check (#1391 stage B, #1394)

Status: **closed, gate failed.** Don ruled on 2026-11-18 that step 2 doesn't run and
the gate does. The gate failed, and on 2026-11-19, after viewing both takes, he stopped
the bench there: no full arms (see *Keystone attention: early gate* below).

The method is roycho87's brightened-keystone test (#1391 issuecomment-6922271175), after
NerdNotes test 19 (CC BY-SA 4.0, concepts only). See `docs/ATTRIBUTIONS.md`.

### Setup

- Build: diffusers `0.44.0.dev0` @ `e84bda1c` (`get_diffusers_state`), not the control's
  `43e30028` (Don's ruling, 2026-11-18).
  Workspace `bench`, one H3 job at a time.
- Shared segment 1 and the test keystones: `f835a2292345`
  (`bench/workflows/keystone-probe-seg01.json`, 1524 s, dense). Its files are under
  `KeystoneProbeSeg01/20261118-124246-9b6fdb6d/`: the segment is
  `segments/KeystoneProbeSeg01-seg01.1-0.0.mp4` and the keystones are
  `keystones/KeystoneProbeSeg01-{normal.2,bright.3,sharp.4}-0.0.png`. Mean luma: normal
  101.99, bright 132.44 (×1.299), sharp 101.99 (Laplacian variance 116 → 198).
- Every run renders segment 2 only, with dense attention, seed 2, and segment 1's
  22-frame tail as the guide. `keystone-probe-noarg.json` is `keystone-probe.json`
  without the argument. The argument runs differ only in `blocks`, at `balance` 20.
- Measure: `bench/keystone_luma.py`, mean BT.601 luma (0-255) of the new frames 22-191,
  plus their HSV saturation.

### Results

| Job | Keystone | `blocks` | Card | Wall | s/pass | frame 0 | new frames | vs normal | new sat |
|---|---|---|---|---|---|---|---|---|---|
| `53e01c397101` | normal | (no argument) | cuda:1 | 2045 s (cold) | 98.8 | 103.63 | **101.049** | - | 70.98 |
| `4444aa27a7dc` | bright | (no argument) | cuda:1 | 1977 s | 99.1 | 104.00 | 101.182 | **+0.13%** | 70.87 |
| `b686b8a0a40b` | bright | `0-29` | cuda:0 | 1930 s (cold) | 92.6 | 132.62 | 101.627 | **+0.57%** | 70.58 |
| `ad1e332586f1` | bright | `30-39` | cuda:0 | 1808 s | 90.4 | 109.48 | 109.526 | **+8.39%** | 72.13 |

`53e01c397101` re-runs `43045ca7c88a`, which lem's crash cancelled ("server restart").
Every take is `bench/keystone-probe{,-noarg}/<run>/segments/*-seg02.2-0.0.mp4`: runs
`20261119-003654-fca9788e`, `20261119-011109-be51bfbc`, `20261119-014436-ed1d2859` and
`20261119-021658-05c9b3fa`.

24-frame window means:

- normal, no argument: 101.56 102.72 100.41 100.82 100.06 101.55 101.03 100.62
- bright, no argument: 101.69 102.86 100.45 101.02 100.48 101.73 101.07 100.55
- bright, `0-29`: 104.62 102.30 101.12 103.16 100.99 99.91 101.90 101.92
- bright, `30-39`: 103.26 109.30 109.06 110.29 109.80 107.93 110.29 110.46

### Reading

- **The numbering matches.** `0-29` lands near no argument (+0.57% against +0.13%), and
  `30-39` lifts clearly (+8.39%). That is the shape roycho87 reported in test 19 (+4.4% /
  +4.1% / +13.8%). His test 21
  ([block_map.md](https://github.com/roycho87/NerdNotes/blob/main/20261119/block_map.md),
  CC BY-SA 4.0) corrects those figures: test 19 compared every block set with the normal
  keystone at balance 20 on all 50 blocks, with an extra LoRA on, and balance alone
  darkens a clip by up to 3%, so test 19 reads 3 to 4 points high. Test 21, with a
  same-block control and no extra LoRA, gives none +0.9% (was +4.4%), `0-29`, which
  test 21 splits by row: 0-9 +1.1%, 10-19 +0.9%, 20-29 +1.4% (test 19 had +4.1% for
  `0-29`), and `30-39` +13.2% (was +13.8%). The conclusion
  stands, and test 21 cites our #1394 numbers as confirming the same numbering.
  diffusers' indices 0-49 behave as ComfyUI's `diffusion_model.blocks[i]`, so the arms
  may go ahead on this numbering.
- **Our plain keystone carries less on its own.** With no argument, the bright keystone
  moves the new frames by +0.13% where roycho87's corrected figure is +0.9%: a gap of
  about 7x, not the 34x the test 19 figure implied. Hypothesis, untested: this chain's
  22-frame carried guide may dominate the single keyframe row more than his setup does
  (his holds 39 frames from clip 1, with 17 freed). The absolute lifts are smaller than
  his, but the ratio between the groups matches.
- **Caveat on the baseline.** Our rows are measured against a no-argument normal keystone,
  not against the normal keystone on the same blocks, so balance's own effect is inside
  our `0-29` and `30-39` figures. That doesn't change the numbering result.
- **Candidates for a re-run.** Test 21's per-property block sets (saturation
  `30-32,34-37,39,42,44`; sharpness `32-35,37,39-40,42,44`; strongest sharpening
  `30,32-37,39-47`) are the candidates if keystone attention is ever re-run for our
  saturation and sharpness drift.
- **The early blocks copy the keystone into frame 0 only.** With `0-29`, frame 0 reaches
  132.6, the bright keystone's own level, and the new frames barely move. With `30-39`,
  the lift spreads over the whole segment: windows 2-8 hold at about 108-110.
- **The LSE op's cost isn't separable from these runs.** The argument runs landed on
  cuda:0 and the no-argument runs on cuda:1. The argument runs were faster per pass
  (90-93 s against 99 s), so the difference between cards outweighs the op here. The
  arms' cost comparison has to pin both arms to one card or compare like-for-like
  cards.

## Keystone attention: early gate (#1391 stage B, #1394)

Don's ruling (2026-11-18): no step 2. The numbering check passed, so the arms use
roycho87's 13 blocks, `31-33,36-44,47`, at `balance` 20, the plan's fallback when no
group is picked. The gate ran as #1325's did: seg01-02 of both arms, one H3 job at a
time, with `free -g` and `get_health` checked before each. lem stayed up through both.

### Setup

- Build: diffusers `0.44.0.dev0` @ `e84bda1c` (`get_diffusers_state`), workspace `bench`.
- Control: `bench/workflows/keystone-attention-control-early.json`. Every segment's
  image is seg01's frame 0 (key01), the 22-frame tail is the guide, and attention is dense.
- Attention arm: `bench/workflows/keystone-attention-early.json` is the control plus
  `experimental_keystone_attention` (`blocks` `31-33,36-44,47`, `balance` 20) on seg02.
  Nothing else differs: seeds, prompts, audio slices, size and schedule are the same.
  The validate warning confirmed the argument: "runs balance 20 on blocks
  31-33,36-44,47".
- **The two seg01s match.** seg01 carries no argument in either arm. Across the two
  cards its frames 0-169 differ by a mean |diff| of 0.024 (0-255). Most frames are
  bit-identical, and the mean PSNR is 335 dB. So seg01 is a fair yardstick for the cards.

### Jobs

| Job | Arm | Card | Wall | Host peak |
|---|---|---|---|---|
| `2817a04202ae` | control | cuda:0 | 3232 s | 67 923 MB |
| `29923da18475` | attention | cuda:1 | ~3758 s | 67 906 MB |

Step timing (`get_job`). seg02 reused the pipeline seg01 had loaded.

| Arm | Step | Load | Encode | Denoise | Per pass | Decode |
|---|---|---|---|---|---|---|
| control | seg01 | 43.0 s | 38.1 s | 1347.1 s | 70.9 s | 57.8 s |
| control | seg02 | cached | 44.0 s | 1632.1 s | 85.9 s | 54.7 s |
| attention | seg01 | 46.3 s | 22.7 s | 1546.2 s | 81.5 s | 58.3 s |
| attention | seg02 | cached | 34.4 s | 1975.9 s | 103.8 s | 57.1 s |

**The LSE op's cost** is about +5% per pass. It is an estimate: the dispatcher put the
arms on different cards (`run_workflow` has no device pin), so the jobs couldn't share
one. Per pass, the identical seg01 ran 81.5 s on cuda:1 against 70.9 s on cuda:0, so
cuda:1 is 1.149x slower. seg02's raw ratio is 103.8 / 85.9 = 1.208, and correcting for
the card leaves 1.208 / 1.149 = 1.05.

Takes, in workspace `bench`:
- control: `keystone-attention-control-early/20261119-033059-82643275/final/KeystoneAttentionControlEarly-take.6-0.0.mp4`
- attention: `keystone-attention-early/20261119-042526-08aab8e0/final/KeystoneAttentionEarly-take.6-0.0.mp4`

The segments are under `segments/` in the same runs (`*-seg01.1-0.0.mp4`,
`*-seg02.5-0.0.mp4`).

### Measures

How they were measured:
- Every frame of each 362-frame take. YuNet 2023mar's largest face was found on all 362.
- Face sharpness is the Laplacian variance of the gray face crop. Saturation is the HSV
  mean. Luma is BT.601 gray.
- seg01 is frames 0-191 and seg02 is frames 192-361, matching `analyze_seams`'
  `between_frames`.
- The split uses 1 s (24-frame) endpoint means, the `bench/driver.py` `_split` rule.
- The seg02 rise is the seam step (seg02's first 1 s minus seg01's last 1 s) plus
  seg02's in-segment slope.

| Measure | Control: total / seams / in-segment | Attention: total / seams / in-segment |
|---|---|---|
| luma | +1.58 / +2.50 / -0.92 | +1.43 / +1.54 / -0.11 |
| saturation | +1.79 / +1.09 / +0.70 | +2.44 / +2.30 / +0.14 |
| face saturation | -2.23 / -0.51 / -1.71 | -2.75 / -1.01 / -1.74 |
| face sharpness | -63.6 / -5.2 / -58.4 | -54.2 / +18.1 / -72.4 |

**Gate:**

| Measure | Control | Attention |
|---|---|---|
| seg02 face-sharpness rise (seam + in-segment) | **-16.9** (-5.2 - 11.7) | **-7.7** (+18.1 - 25.8) |
| seg02 face-sharpness, first 1 s → last 1 s | 103.6 → 92.0 | 127.1 → 101.3 |
| seg02 face-saturation rise | -3.5 (-0.5 - 3.0) | -3.5 (-1.0 - 2.5) |
| seam-1 score (`analyze_seams` `jump_ratio`) | 1.09 | 1.19 (**1.09x** the control) |
| seam-1 `look_ratio` (contrast) | 2.50 | 2.91 |
| SFace to the 0.5 s face: seg02 first 1 s / last 1 s | .908 / .907 | .916 / .894 |

Face-sharpness medians per 1 s window, frames 0-359. seg01 is windows 0-7 (frames
0-191) and seg02 starts at window 8 (frame 192).

- control: 160 113 111 89 96 92 144 103 100 106 102 99 108 131 82
- attention: 160 113 111 89 96 92 143 102 108 98 103 99 108 120 98

### Verdict

**The gate fails on its letter.** The seam score passes (1.09x, under 1.5x). But the
attention arm's seg02 face-sharpness rise, -7.7, is higher than the control's, -16.9,
and the gate asks for no worse. Following Don's ruling, the full arms did not run.

How to read it:
- **Neither arm creeps sharper here.** Face sharpness falls through both seg02s. The
  "rise" is a smaller fall in the attention arm, not over-sharpening. The gate's
  direction comes from #1325, where the control rose +4.6, and doesn't separate
  "creeps sharper" from "keeps more of the keystone's detail".
- **The op clearly does something.** seg02's new frames differ from the control's by a
  mean |diff| of 17.8 (PSNR 17.7 dB): pose and framing change, not just grain. seg02
  opens at face sharpness 127, closer to the keystone's 156 (seg01's first 1 s), than
  the control's 104. That is the +18 seam step. It then decays faster (-25.8 against
  -11.7) and ends a little sharper, 101 against 92.
- **The luma seam step is smaller** (+1.5 against +2.5). Identity drifts a little more
  by seg02's end (SFace .894 against .907).
- **The frames don't show a clear win.** Face crops at 0.5, 8.5, 11.0 and 14.9 s
  (`get_output_frames`, crop `[372, 0, 600, 768]`) look alike in texture and identity,
  with neither crusted. They differ in pose and framing: at 11.0 s the attention arm's
  speaker is nearer the centre, closer to the keystone's framing.
- Ruling point 4 applies: the gate fails, but the op visibly acts. That is the case for
  going back to step 2 with a narrower set of groups, which is Don's call.
- A positive result here would still be a dense-attention result, while the shipped
  templates run sparse (Q5).

### Don's verdict (2026-11-19)

**Gate failed. Stop here.** Don watched both takes and saw no clear win. Neither step 2
with narrower groups nor the full arms runs, and no more lem time goes to this. Stage A's
`experimental_keystone_attention` stays experimental and behind the flag. The chain key
and the moving-shot arm stay cut (plan v4's non-goals): nothing here brings them back.

## Masked keystone: early gate (#1505 stage A, #1506)

Plan v1 of #1505, with Don's defaults: no new surface (Q1), a staged gate (Q2), the
saturation blocks only (Q3), and the #1394 control `2817a04202ae` as the baseline (Q4;
lem's build is still `e84bda1c`). Segment 2 of the keystone control is made an unchained
fl2va regional edit. The keystone is the source's first frame and is held by the mask,
instead of being only the `image` conditioning. Step 1 checks that the mask holds what
it should and that the keystone pulls. Step 2 runs the masked segment with the normal
keystone, without the attention argument (M) and with it (MA). One H3 job ran at a time.

### Setup

- **Build:** diffusers `0.44.0.dev0` @ `e84bda1c` (`e84bda1c0005da3f48cc4c899635438cb0aa13c1`).
  The build session checked it before the first job, but didn't quote the
  `get_diffusers_state` output at the time. Re-quoted on 2026-11-20 after the jobs:
  `"version": "0.44.0.dev0"`, `"commit": "e84bda1c0005da3f48cc4c899635438cb0aa13c1"`,
  `"status": "idle"`, no update requested or in flight. That is the build #1394's gate ran
  on (2026-11-18/19, above), and nothing on the record changed it in between.
- **Baseline: reused, not re-run.** `2817a04202ae` (#1394's gate control) was reused under
  Q4, because its build, `e84bda1c`, is the build these jobs ran on.
- Workflows: `bench/workflows/masked-keystone-probe.json` (step 1),
  `masked-keystone-control-early.json` (M) and `masked-keystone-attention-early.json`
  (MA). `tests/test_bench_masked_keystone.py` pins how they are built.
- seg02 is `keystone-probe-noarg.json`'s seg02 unchanged (dense attention, seed 2, the
  22-frame tail as the guide, `image` the keystone, `hold_audio` aud02), plus
  `source_video`, `mask_video`, `mask_grow` 0 and `refine_strength` 1.0.
- seg01 and both keystones come from the shared run `KeystoneProbeSeg01/20261118-124246-9b6fdb6d`.
- **Source:** the keystone as one frame, then seg01's frames 170-191 (the tail), then seg01's
  frame 191 held for 169 frames.
  - **Deviation:** the plan's source was the keystone plus the tail (23 frames). The first
    run (`da262a1f03dc`) failed: "source_video has 23 frames ... must match" num_frames.
    A masked source must be num_frames (192) long. The padding frames are all under the
    white mask, so they are all regenerated, the frames `fit_source_frames` would have repeated.
- **Mask:** 22 black frames (kept), then 170 white (regenerated). It pools to 6 latent
  cells, and the log reads "regenerating 51408 of 57456 patch cells (6048 kept)".
  - **Deviation:** #1322's `mask-22.mp4` asset isn't on lem, so the mask is built in the
    workflow. The keystone is flattened to one grey by `grade` (contrast 0), then pushed
    below (blacks -1, luma 112) or above (whites 1, luma 143) the 128 binarize threshold.
- **Join (M, MA):** seg01's first `head_frames` = 169 + `held` frames, then seg02 with
  `held` frames trimmed from its head, with an 80 ms crossfade. The held frames are
  dropped, so no frame appears twice.

### Jobs

All three ran on cuda:0, so the per-pass times compare directly.

| Job | Run | Arm | Wall | Encode | Denoise | Per pass | Decode | Host peak |
|---|---|---|---|---|---|---|---|---|
| `71ec47d79e63` | `20261120-111312-de6818d0` | step 1, bright keystone | 1835 s | 137.5 s | 1633.7 s | 86.0 s | 53.0 s | 68 976 MB |
| `158ff0b20f0c` | `20261120-114624-5252303f` | M | 1836 s | 129.1 s | 1639.5 s | 86.2 s | 53.0 s | 69 825 MB |
| `9eedaee96617` | `20261120-121710-331c39ff` | MA | 1878 s | 129.3 s | 1682.7 s | 88.5 s | 52.9 s | 69 773 MB |

- Each job ran 19 passes, with the pipeline load cached.
- The masked edit costs about what the unmasked seg02 did: 85.9 s per pass on cuda:0 in
  `2817a04202ae`.
- MA's attention op adds about +2.7% per pass (88.5 s against 86.2 s on the same card).
  #1394 estimated +5% across two cards.

Takes, in workspace `bench`:
- M: `masked-keystone-control-early/20261120-114624-5252303f/final/MaskedKeystoneControlEarly-take.11-0.0.mp4`
- MA: `masked-keystone-attention-early/20261120-121710-331c39ff/final/MaskedKeystoneAttentionEarly-take.11-0.0.mp4`
- step 1: `masked-keystone-probe/20261120-111312-de6818d0/segments/MaskedKeystoneProbe-seg02.9-0.0.mp4`

### Step 1: does the keystone pull? (bright keystone)

**It passes on its letter.**
- Frames 22+ of the probe have a mean luma of 102.16.
- The unmasked bright-keystone probe (`53e01c397101`) had 101.05 there, so the masked
  edit is +1.10% toward the keystone (luma 132.4), past the +0.5% bar.
- Frame 0 is the keystone: mean |diff| 3.75 after the encode.

**But read it as a weak pull, perhaps not a pull at all.**
- The kept frames' luma drifts down from 103 to 95.6 across frames 1-17.
- Over frames 18-22, where the regenerated region begins, it jumps back to 102.
- That is the seam lift #1322 measured at a masked hand-off (+11.6 luma there). It can
  account for the whole +1.1% without the keystone pulling at all.
- The 1 s window means over frames 0-191 are 100.8 103.2 100.4 101.5 100.5 104.0 102.5 103.1.

**Frames held: H = 18.** Probe frame j matches seg01 frame 169 + j as follows:

| Frames | Mean \|diff\| |
|---|---|
| j = 1-17 | 2.7-3.3 (encode noise) |
| j = 18 | 3.72 |
| j = 19 | 5.84 |
| j = 20 | 7.66 |
| j = 22 | 10.23 |

So the latent mask holds about 18 frames, not 22, and the join uses `held` 18 and
`head_frames` 187.

**Why `head_frames` is 187 and not 192 (seg01's frame count).** seg02's `source_video` is
the keystone at frame 0, then seg01's tail (seg01 frames 170-191) at frames 1-22, so seg02
frame *j* (1 ≤ *j* ≤ 22) is seg01 frame 169 + *j*. With 18 frames held, seg02's first kept
frame, frame 18, is seg01 frame 187, so the head is seg01 frames 0-186 (`head_frames` =
169 + 18 = 187). seg02 re-renders seg01 frames 187-191 (its frames 18-22), so the join
drops them from seg01 so they don't show twice. The take is 187 + (192 − 18) = 361
frames, which is what `get_gallery_metadata` reports for the MA take `9eedaee96617`
(shots: head 187, seg02 174).

### Step 2 measures (normal keystone)

How they were measured:
- The method is #1394's. Every frame was scanned, and YuNet 2023mar found a face on all 361 of each take.
- Face sharpness is the Laplacian variance of the gray face crop, saturation the HSV
  mean, and luma BT.601 gray.
- Each value is a 1 s (24-frame) endpoint mean.
- The new takes are 361 frames: head 0-186, then seg02 from frame 187 (`analyze_seams`'
  `between_frames`). They split at 187. The baseline's 362-frame take splits at 192, as
  #1394 did.
- The same script reproduces #1394's control row exactly.
- SFace is the cosine between the 0.5 s face (frame 12) and the mean feature of
  seg02's first and last 1 s. It is one per-frame feature at frame 12, not #1394's
  0.25 s-sampled reference. So all three arms are re-measured here, and the baseline's
  SFace reads .967 / .943 rather than the .908 / .907 recorded in #1394.

| Measure (total / seams / in-segment) | Baseline `2817a04202ae` | M | MA |
|---|---|---|---|
| luma | +1.58 / +2.50 / -0.92 | +4.46 / +1.33 / +3.13 | +3.92 / +1.42 / +2.49 |
| saturation | +1.79 / +1.09 / +0.70 | +3.05 / +3.01 / +0.04 | +3.77 / +3.49 / +0.28 |
| face saturation | -2.23 / -0.51 / -1.71 | -0.86 / +0.27 / -1.13 | -0.64 / -0.55 / -0.09 |
| face sharpness | -63.6 / -5.2 / -58.4 | -29.4 / +1.2 / -30.7 | -38.4 / +1.6 / -40.0 |

| Measure | Baseline | M | MA |
|---|---|---|---|
| seg02 luma rise (seam + in-segment) | +1.14 | +3.05 | +2.50 |
| seg02 saturation rise | +2.72 | +4.52 | +5.24 |
| face sharpness: seg01 last 1 s → seg02 last 1 s | 108.9 → 92.0 (**16.9**) | 96.2 → 116.2 (**19.9**) | 96.6 → 107.2 (**10.6**) |
| SFace to the 0.5 s face: seg02 first / last 1 s | .967 / .943 | .971 / .942 | .971 / .950 |
| seam-1 `jump_ratio` | 1.09 | 0.40 | 0.40 |
| seam-1 `look_ratio` (contrast) | 2.50 | 1.95 | 2.16 |

Face-sharpness medians per 1 s window. In the new takes seg02 starts in window 7 (frame 187):

- baseline: 160 113 111 89 96 92 144 103 100 106 102 99 108 131 82
- M: 140 105 104 78 89 83 130 88 96 81 92 82 110 93 123
- MA: 140 105 104 78 89 83 132 87 100 64 104 65 112 96 117

The head reads less sharp than the baseline's seg01 (140 against 160 in the first
second), so the two seg01s are not the same frames. The head is a `trim_video` of the
shared run's seg01, one more encode, and that seg01 is a different render from the one
inside `2817a04202ae`. The totals are each take's own end minus its own start, so this
doesn't change the verdict below.

Splitting the new takes at 192, as #1394 did, leaves the totals unchanged and doesn't
change any criterion. The seg02 luma rise reads +3.48 (M) and +2.95 (MA), the saturation
rise +3.86 and +4.55, and the sharpness distance 28.5 and 19.7.

**Face crops** (`get_output_frames`, crop `[372, 0, 600, 768]`, at 0.5, 8.5, 11.0 and
14.9 s, `max_dimension` 256):

![Face crops: rows baseline, M, MA; columns 0.5, 8.5, 11.0, 14.9 s](img/masked-keystone-early-face-crops.png)

Rows, top to bottom: baseline `2817a04202ae`, M, MA. Columns: 0.5, 8.5, 11.0 and 14.9 s.

- M and MA look almost the same. Identity holds, and no face is crusted or over-sharpened.
- After the seam, both arms' speaker drifts left of centre (8.5 s) and comes back
  toward centre by 14.9 s.
- By 14.9 s the skin reads warmer and more saturated than at 0.5 s in both, which matches the saturation rise.
- The baseline's 14.9 s face reads nearer its 0.5 s tone than either masked arm's does.

### Gate (MA against the baseline)

| Criterion | Bar | MA | Result |
|---|---|---|---|
| saturation rise ≥25% smaller than the baseline's, and ≤ M's | ≤ +1.34 and ≤ +3.05 | +3.77 | **fails** |
| \|face-sharpness distance\| from seg01's last 1 s ≤ the baseline's | ≤ 16.9 | 10.6 | passes |
| luma rise ≤ the baseline's | ≤ +1.58 | +3.92 | **fails** |
| SFace ≥ baseline − .02 | ≥ .923 (last 1 s) | .950 | passes |
| `jump_ratio` < 1.5x the baseline's | < 1.64 | 0.40 | passes |

**M fails the same bars.** Its saturation rise is +3.05 against a +1.34 bar, its luma rise
+4.46 against +1.58, and its sharpness distance 19.9 against 16.9. So "the masked keystone
helps, the attention doesn't" does not apply.

### Outcome

**The gate fails. Neither the masked keystone nor the attention on top of it helps.**
Per the plan, no full 12-segment run follows.

How to read it:
- **The masked edit makes the drift worse, not better.** Both arms' seg02s brighten and
  saturate *through* the segment: luma in-segment slope +1.7 (M), against -1.4 for the
  baseline's seg02. Their seam steps are larger in saturation (+3.0 and +3.5 against
  +1.1). That is the masked hand-off's lift that #1322 found and step 1 showed again.
  Holding the keystone frame in the source doesn't hold the look.
- **The seam itself is cleaner.** `jump_ratio` falls from 1.09 to 0.40, because the kept
  frames are seg01's own and the join drops them. That is a property of the mask, not of
  the keystone.
- **MA against M:**
  - MA's face sharpness ends nearer seg01's (10.6 against 19.9 away), and its identity
    holds a little better (SFace .950 against .942).
  - But its saturation rises more (+3.77 against +3.05), the opposite of what Q3's
    saturation blocks were chosen for.
  - The windows show MA's face sharpness swinging (64-112) where M's is steadier.
- As in #1394, this is a dense-attention result on one seed and one take, and the
  shipped templates run sparse.

## Anchor v2 arm 1: the narrated take (#1814 S2, #1824), 2026-11-30 to 2026-12-05

This is the take that tests what the `contrast` anchor is for. Each arm runs
on `s3-dialogue-walk` with the narration held: 12 segments, 86 s. The arms
are entries 11-18 of `bench/arms/anchor-v2-arm1.json`, at seeds 1166 and 2:
`contrast` 0.7, the `full` 0.25 anchor, and no anchor. Only the no-anchor
control repeats (Q5). The take opened on Don's eye ruling of 2026-11-29
(`counters.md` *Anchor v2 arm 1, S2*).

**How it ran:**
- On the lem bench server at `1ec02724`, `cuda:0,cuda:1`, one job at a time,
  195-223 min each.
- Four runs finished 2026-11-30. Full 0.25 at seed 2 was cut off by a reboot
  and run again with the last three on 2026-12-04/05.
- The driver's default `--timeout 7200` is shorter than one take, so the
  first record marked every run `error` (`still running after 7200s`). It
  was rebuilt from the server's job states and measured with `driver.py
  measure`. The rest of the runs used `--timeout 18000`.
- Every manifest has the requested seed and no reused steps, and all eight
  outputs are distinct.

| arm | seed | job | face creep | SFace first-last | `face_drop` seg 12 | seam look mean | saturation total |
|---|---|---|---|---|---|---|---|
| contrast 0.7 | 1166 | `64adc10af2ef` | **x0.85** | 0.739 | 0.199 | 0.658 | -3.56 |
| full 0.25 | 1166 | `31a1ffeb7791` | x1.86 | 0.737 | 0.268 | 0.829 | -2.08 |
| no anchor | 1166 | `400186539638` | x7.69 | 0.723 | 0.248 | 0.913 | -0.67 |
| no anchor r2 | 1166 | `d583614574c0` | x5.92 | 0.702 | 0.359 | 0.875 | +0.08 |
| contrast 0.7 | 2 | `bcc692b43053` | **x0.79** | 0.817 | 0.187 | 0.836 | -5.45 |
| full 0.25 | 2 | `a15f708a7929` | x0.46 | 0.815 | 0.177 | 0.695 | -3.70 |
| no anchor | 2 | `a5065e6fc09c` | x4.84 | 0.721 | 0.259 | 0.733 | -1.56 |
| no anchor r2 | 2 | `ff7fdd4ee615` | x3.41 | 0.748 | 0.249 | 0.871 | -2.31 |

**Where the columns come from:**
- **Face creep:** `bench/face_creep.py`, the median face sharpness of the
  last 1 s window over the first. Every arm at a seed shares the opening
  segment, so the ratios compare directly. Seed 2's first window is a sharp
  1 s spike (258), which lowers every seed-2 ratio alike.
- **`face_drop`:** the chain's segment check, from the manifest.
- **The other columns:** `bench/driver.py` measures.

### Against the pass rule (read against the no-anchor repeat spread)

- **Face creep falls, by far more than the spread.** At seed 1166 contrast is
  x0.85 against no anchor's x7.69 and x5.92 (a spread of 1.77). At seed 2 it
  is x0.79 against x4.84 and x3.41 (a spread of 1.43). Without an anchor the
  face sharpens 3-8x over the take; contrast holds it flat. Full 0.25 also
  holds it (x1.86, x0.46).
- **`face_drop` is no worse:**
  - At seed 1166, contrast ends at 0.199, under both no-anchor runs (0.248
    and 0.359) and under full (0.268).
  - At seed 2 it ends at 0.187, under no anchor (0.259 and 0.249, a spread
    of 0.010) and 0.010 over full (0.177).
- **Identity:** SFace from the first second to the last is level with no
  anchor at seed 1166 (0.739 against 0.723 and 0.702). At seed 2 it is
  better (0.817 against 0.721 and 0.748).
- **Seam look (reported):**
  - At seed 1166, contrast's 0.658 is under both no-anchor runs (0.913 and
    0.875, a spread of 0.038).
  - At seed 2, its 0.836 is inside no anchor's spread (0.733 to 0.871).
  - On the narrated take, contrast does not lose seam look the way it
    measured on the S2 arc.
- **Saturation (reported): contrast drains colour more than the controls.**
  Over the take it ends at -3.56 and -5.45, against no anchor's -0.67/+0.08
  and -1.56/-2.31, past the spread at seed 1166. Full sits between them.
  Check this by eye.
- **Level step:** 1.259 dB on every arm. The narration is held, so this does
  not separate the arms.

**Measured: pass.** Contrast 0.7 stops the face-sharpness creep at both seeds,
by far more than the repeat spread, with `face_drop` no worse and identity
held. The open question for Don's eye is the extra loss of saturation. The
clips are in Don's `~/Desktop/narrated-anchor-v2/`.

### Promotion (2026-12-11, #1814 plan v5)

Contrast 0.7 is now the default of `templates/minimax/narrated-take`'s
`shot: dialogue` preset (`anchor: segment_1`, `anchor_mode: contrast`,
`anchor_strength` 0.7; #1886), on this arm and #1645's *Turn-away walk*
(it kept the scene through the turn-away) below. It is not a long-take fix:
keep 30 s or less between resets, a cut or a turn-away (*Locked-off
speaker*: a grid builds on the face by 43 s under the anchor). Colour drains
a little more than with no anchor. It is not promoted for
`templates/minimax/chained-segments`, where `counters.md`'s *Look gate*
verdict stands. The plan:
https://github.com/dkackman/diffusers-workflow/issues/1814#issuecomment-7243427005

## Turn-away probe (#1645 stage 1, #1853), 2026-12-05

Four turn-away resets (`bench/workflows/turn-away-probe.json`, which runs
`turn-away-reset.json` from the last frame of an existing ~26 s
s3-dialogue-walk guide chain, counters.md `ctl-guide-s3-s1166`, job
20261104-084517-6db94fb9, and `ctl-guide-s3-s2`, job
20261104-090907-773b20e5), arms in
`bench/arms/turn-away-probe.json`: seeds 1166 and 2 × bridge move orbit-off
(the default `bridge_prompt`) and pan-to-landmark. `level` off, no
`hold_audio`. 960x544, 124 frames per clip, 5 steps, int4 + the 4-step turbo
LoRA.

**How it ran:**
- lem bench server, `cuda:0`, ~8 min per arm.
- The first attempt failed in every arm. First, the probe's sub-workflow
  didn't resolve (#1855, fixed in the driver). Second, the `bridge` step ran
  out of CUDA memory, because the Klein pipeline stayed whole on the card
  (fixed by `release_pipeline` on `location_edit`, `10684cc4`). The rows are
  the second run.
- Every manifest has the requested seed, and no step is `reused` or elided.
  At each seed, the two arms' turn-away clips are byte-identical. That's
  deterministic: the arms differ only in `bridge_prompt`, and the step cache
  was not hit.
- The plan's third output, the bridge's last frame, did not ship as a still
  when the probe composes the reset. `turn-away-reset.json` declares it as a
  PNG at `final/bridge-last`, but in the composed run the step `reset` saves
  only a one-frame `...-reset.1-0.0.mp4` under the composed step's name: there
  is no `bridge-last` file and no `bridge_last` manifest entry, and each of the
  four manifests warns that `bridge_last` is a one-frame video. It doesn't
  touch the S1 gate, but S2 chains from that frame (see *For S2*).

| arm | job | seed | move | (a) faces found, last 10 turn-away frames (YuNet) | (b) bridge held frames / mean motion (turn-away's own) | (c) bridge-last SFace vs walker.png | (d) Don's eye |
|---|---|---|---|---|---|---|---|
| turn-away-orbit-off-s1166 | `aa3f6ac37948` | 1166 | orbit-off | 5/10 | 0 of 124 / 4.85 (7.99) | 0.320 | turns away, comes back to her |
| turn-away-orbit-off-s2 | `acf6854858ad` | 2 | orbit-off | 4/10 | 2 of 124 / 5.30 (8.99) | 0.258 | turns away, comes back to her |
| turn-away-pan-to-landmark-s1166 | `11a1225b01b6` | 1166 | pan-to-landmark | 5/10 | 4 of 124 / 10.16 (7.99) | 0.231 | turns away, comes back to her |
| turn-away-pan-to-landmark-s2 | `b2a08ed28a2a` | 2 | pan-to-landmark | 4/10 | 4 of 124 / 14.62 (8.99) | 0.327 | turns away, comes back to her |

**Where the columns come from:**
- **(a):** YuNet (`face_detection_yunet_2023mar`, score 0.6) on each of the
  turn-away's last 10 frames. The first frame with no face is frame 92
  (3.83 s) in every arm.
- **(b):** `analyze_held_frames` through the bench server's assess route.
  Mean motion is the mean absolute frame-to-frame difference of
  240x136 gray frames. The plan asked for mean motion against the #1094
  bridges. That baseline was not measured: no #1094 bridge motion figure on
  this measure is in the tree, and the arms were not re-run for one. The
  turn-away clip's own mean motion (in brackets) stands in for it, as a
  same-run, same-seed reference for "does the bridge move".
- **(c):** SFace cosine between the mean feature of the bridge's last 10
  frames and `walker.png`; OpenCV's same-person threshold is 0.363. For
  scale: the guide chain's first frame is 0.429 and its last frame 0.242
  against `walker.png`, and the Klein location stills are 0.638 (s1166)
  and 0.579 (s2).
- **(d):** Don's eye on the turn-away and bridge clips, 2026-12-05.

**Gate (S2 is eligible if one move turns away on both seeds and its bridges
don't freeze): pass on Don's eye.**
- Every arm turns away and comes back to her. No bridge freezes: at most 4
  held frames of 124, and the pan bridges move more than the turn-away itself.
- (a) doesn't meet the plan's "no face in the last 10 frames": YuNet still
  finds a face in 4-5 of them. The face leaves the frame from 3.83 s, but the
  turned-away profile or the back of the head is still picked up on some
  frames. The eye overrides the measure.

**What Don saw, and why (2026-12-05):**
- **The turn-away clip is crunchy and distorted in every arm.** This is
  carried in, not caused by the probe. The chain's last frame, which the
  turn-away starts from, is already crunchy: it carries the
  face-sharpening creep `face_creep` measures on long chains (the anchor v2
  narrated record above). Five turbo steps don't clean it up. The bridge
  opens with the same crunch.
- **The bridge's far end is a different scene and a different quality.** The
  default `location_prompt` asks Klein to put her "on a quiet tree-lined
  street in late afternoon light". The walk is on a stone street, so the
  bridge lands somewhere else, in other light. A clean still is the point of
  the reset, but a still from another place reads as a scene change, not a
  hidden cut.
- **Identity drops across the bridge.** The Klein still holds her
  (0.58-0.64 against `walker.png`), but the bridge's last 10 frames come in
  at 0.23-0.33, under the same-person threshold and level with the drifted
  chain end (0.242). The re-entry doesn't land on the still's face.

**For S2 (Don, 2026-12-05):**
- Draw the reset still from the same scene: the chain's own clean first
  frame or the scene keyframe, with the same street and light, edited only
  so that she faces camera. Don't place her in a new location.
- Run each reset after a chain of 30 s or less, with `anchor_mode: contrast`
  0.7 against no anchor (#1814 ruling).
- Measure re-entry identity on the next chain's opening, not only the
  bridge's last frames.
- Take the bridge's last frame from the `bridge` clip (`get_last_frame` on
  it), or give the composed step a still output: the PNG declared in
  `turn-away-reset.json` does not reach `final/` when it is composed.

## Turn-away walk (#1645 stage 2, #1862)

**Launch (Don runs it; no session does).** The reset runs at tier best and
needs the whole 24 GB card, so:
1. `systemctl --user stop dw-serve`
2. Start the bench server with `BENCH_DEVICES=cuda:1` named explicitly, and run
   `bench/arms/turn-away-walk.json` (four arms, one job each).
3. `bench_server.sh stop`
4. `systemctl --user start dw-serve`

Lem estimate ~2.9 h (four resets ~24 min each, four openings ~19 min each);
stop at 4 h and bring it back.

**What each job does.** `turn-away-walk.json` takes chain 1 from one #1824
narrated take (`output:` paths to its six segment files) and builds three
arms from it:

| Arm | Pieces | File |
|---|---|---|
| A | segments 1-6 (no reset) | `arm-a-no-reset` |
| B | segments 1-4, then the next chain's opening (hard cut) | `arm-b-hard-cut` |
| C | segments 1-4, the reset (turn-away + bridge), the opening | `arm-c-turn-away` |

- Segments 1-4 end at frame 701 (29.25 s): the reset follows a chain of 30 s or
  less (Don, S1).
- The reset is `turn-away-reset.json` at 1344x768, int8, 20 steps, no turbo,
  from the chain's last frame, with the speaker still
  (`asset:bench/constitution-speaker.jpg`) as reference and as the bridge's
  `last_image` (`reset-still-given.json`, no Klein: Q9). Its soundscape is
  chain 1's park.
- The narration (`bench/constitution-narration-retimed.wav`) is sliced by
  frame at 24 fps: turn-away 702+124, bridge 826+124, opening 950+192. C's
  audio runs 0-47.58 s with no gap.
- The opening is `narrated-take.json` (`stop_after: 1`, dialogue) from the
  speaker still. Its `script` is `"."`, so the retime keeps Whisper's own
  words for the slice.
- Each job renders its own opening, so the opening is rendered four times,
  not two (the plan allows at most once per arm).

**Why S1's numbers don't compare.** S1 measured identity against
`walker.png`; S2's chain and still are the speaker still. Every SFace number
here is against `constitution-speaker.jpg`.

### Provenance

Run 2026-12-06 20:26-23:09 UTC on the lem bench server (port 8766, `cuda:1`)
at `5614515e`, with `bench/driver.py run --measure --timeout 14400`. `dw-serve`
was stopped at launch and started again by a watcher when the driver exited.

| Arm | Job | Seed | Anchor | #1824 chain 1 job | Card | `dw-serve` stopped | Run directory |
|---|---|---|---|---|---|---|---|
| walk-s1166-c07 | `725d5485f396` | 1166 | contrast 0.7 | `64adc10af2ef` | `cuda:1` | yes | `BenchTurnAwayWalk-s1166-c07/20261206-202611-6c5f0d6e` |
| walk-s1166-na | `b2611b7a4f3b` | 1166 | none | `400186539638` | `cuda:1` | yes | `BenchTurnAwayWalk-s1166-na/20261206-211200-1cb2db0c` |
| walk-s2-c07 | `c48c7e7a9f14` | 2 | contrast 0.7 | `bcc692b43053` | `cuda:1` | yes | `BenchTurnAwayWalk-s2-c07/20261206-215108-9d640f03` |
| walk-s2-na | `a16e70504496` | 2 | none | `a5065e6fc09c` | `cuda:1` | yes | `BenchTurnAwayWalk-s2-na/20261206-223002-148bc0b1` |

Each manifest's `arguments.seed` is the requested seed, its `elided_steps` is
empty (no reused steps), and its realized `still` is
`asset:bench/constitution-speaker.jpg`. Each #1824 run directory
(`BenchNarratedTake-av2n-{c07,na}/…`) holds `segment-000`-`005`, and its
manifest `image` is the speaker still. The `na` seed-2 directory is the
original take: the na-r2 reruns live in `BenchNarratedTake-av2n-na-r2/`.

**The opening is the same clip in both anchors of a seed.** Its video MD5 is
identical across c07 and na at each seed (it renders from the still on the
seed, and chain 1 does not reach it). So an opening fault is a per-seed fault,
seen twice.

### Measures (per arm; against the still)

Measured on the Mac from the run's `final/` files. YuNet's largest face,
SFace cosine to `constitution-speaker.jpg` (same person at >= 0.363),
Laplacian variance of the face crop for sharpness (`cut_windows.py`'s measure).
The scene row is the grey 64x36 thumbnail MAE (0-255) with the face region
blanked. The audio rows cross-correlate 10 ms RMS envelopes.

| Measure | s1166-c07 | s1166-na | s2-c07 | s2-na |
|---|---|---|---|---|
| Crunch: chain 1 face sharpness, last 1 s / first 1 s (segments 1-4) | 0.73 | 1.22 | 0.34 | 0.55 |
| Crunch: turn-away first 1 s / chain 1 last 1 s sharpness | 0.78 | 1.09 | 0.88 | 0.96 |
| Chain 1 SFace: first 1 s → last 1 s | 0.911 → 0.845 | 0.911 → 0.832 | 0.941 → 0.850 | 0.941 → 0.814 |
| Turn-away: first frame with no face (of 124) | 63 | 57 | 81 | 72 |
| Turn-away: frames with no face | 43 | 48 | 43 | 40 |
| Bridge: frames with no face (of 124) | 37 | 39 | 20 | 18 |
| Bridge: held frames, eps 1.0 (`held_frames.py`) | 2 | 0 | 1 (**hard cut at frame 96**) | 2 |
| Landing: bridge last 10 frames SFace | 0.938 | 0.943 | 0.951 | 0.937 |
| Scene: chain 1 last frame vs still | 19.8 | 22.3 | 40.1 | 43.3 |
| Scene: bridge last frame vs still | 2.4 | 2.2 | 2.2 | 2.0 |
| Re-entry: opening first 1 s SFace | 0.921 | 0.921 | 0.937 | 0.937 |
| Re-entry: opening mean SFace | 0.923 | 0.923 | 0.933 | 0.933 |
| Re-entry: A at the same point (39.58 s on) SFace | 0.766 | 0.760 | 0.780 | 0.706 |
| Seams: C jump mean/max (driver) | 0.42/0.99 | 0.46/1.16 | 0.52/1.03 | 0.61/1.28 |
| Seams: C look mean/max (driver) | 0.66/0.91 | 0.67/1.21 | 0.88/1.71 | 1.08/1.39 |
| Level: C step max at a join (warn 3 dB) | 1.18 dB | 1.18 dB | 1.18 dB | 1.18 dB |
| Audio: opening vs its narration slice (lag, r) | 0 ms, 1.00 | 0 ms, 1.00 | 0 ms, 1.00 | 0 ms, 1.00 |
| Audio: opening as placed in B and in C (lag, r) | 0 ms, 1.00 | 0 ms, 1.00 | 0 ms, 1.00 | 0 ms, 1.00 |
| Audio: C reset span vs narration 29.25-39.58 s (lag, r) | 0 ms, 1.00 | 0 ms, 1.00 | 0 ms, 1.00 | 0 ms, 1.00 |
| C audio length (47.58 s) | 47.583 s | 47.583 s | 47.583 s | 47.583 s |
| Wall minutes | 45.8 | 39.1 | 38.9 | 39.0 |

B's seams are not measured: the driver measures each job's final output, which
is C. A and B are judged by eye.

The 12 assembled takes (A, B, C × 2 seeds × 2 anchors) and the pieces are on
Don's desktop (`~/Desktop/s2-turn-away-walk/`).

**The gate is Don's eye on the videos, not contact sheets (#1571).** For each
arm, he answers three questions:
- Is C the same scene?
- Does C read as a hidden cut where B reads as a hard one, or as a loop back
  to the opening spot?
- Is the crunch gone at re-entry?

### Don's verdict (2026-12-06)

| Arm | Same scene? | Lip sync | Motion |
|---|---|---|---|
| s1166-c07 | yes (not flagged) | lost through the reset, **resumes** in the opening | a complete 360°, not a turn-away and back |
| s1166-na | **no**: the scene changes, the building is different | as s1166-c07 | as s1166-c07 |
| s2-c07 | **yes**: scene and character kept | lost | turns away and back |
| s2-na | **no**: the scene resets | lost in C; **B loses it at 30 s** | |

**S2 fails the gate.** The reset keeps the scene only with chain 1 under the
contrast 0.7 anchor, and lip sync breaks in every arm.

### Reading

1. **Identity: the reset does what it was for.** The bridge lands on the
   speaker (SFace 0.94-0.95 over its last 10 frames), and the opening holds
   0.92-0.93. A at the same point is 0.71-0.78. The face measure says the
   crunch is gone at re-entry. Don did not flag a crunch.
2. **Scene: the measure doesn't explain the anchor split.** The bridge lands on
   the still's scene every time (thumbnail MAE about 2). Chain 1's last frame
   is far from the still in every arm. Seed decides most of that distance
   (about 20 for 1166, about 42 for 2), and the na chain ends only 2.5-3
   further out than c07. That's in the direction of "the na chain drifted,
   so coming back reads as a new place", but too small to call. A thumbnail
   MAE also mixes framing with setting. What changes the place is the reset
   itself. Don saw the building change in na at both seeds and in neither c07
   arm. Read that as the anchor, on 2 + 2 arms.
3. **Lip sync through the reset is a design gap, not a fault.** The reset
   holds its narration slice (29.25-39.58 s, aligned to 0 ms), but the
   turn-away and the bridge are image-to-video renders with no speech of
   their own. A face shows on 76-84 of the turn-away's 124 frames and
   85-106 of the bridge's, all over running narration. Every arm will read
   as out of sync there, whatever it renders.
4. **The opening's sync is a seed property, not the assembly.** The opening's
   audio is its narration slice at 0 ms in the clip, in B and in C. Don saw
   seed 2's opening lose sync in B at 30 s, and seed 1166's resume sync. Each
   is the same clip in both anchors. The script `"."` gave Whisper's line
   ("the freedom of speech, or of the press, or the right of the people,
   peace…"), which reads right for the slice. So `"."` is not shown to be the
   cause, and not ruled out either: one seed in two lost sync.
5. **The 360°.** The turn-away hides the face from frame 57-81 on, and the
   s1166 bridges hide it again for 37-39 frames (the s2 bridges for 18-20).
   Two back-to-back turns read as one full rotation. The s2-c07 bridge also
   has a hard cut at frame 96, so it jumps to the still rather than arriving
   there.

**For S3 to settle** (to #1645):
- What's under the reset: the park ambience with the narration paused (C's
  narration then resumes at 29.25 s in the opening), or a face kept turned
  away for the whole slice.
- The bridge move: one turn in all, with the bridge only coming back.
- The opening's sync, with the same opening on more seeds, against the
  #1824 takes' first segment (a full script, not `"."`).
- Only the contrast 0.7 anchor kept the scene. Whether S3 runs na at all.


## Turn-away opening sync (#1645 stage 3, #1866)

_Built by claude-opus-5-5 (anthropic), plan v8 S3. Run and measured by
claude-fable-5-2 (anthropic) in Don's session, 2026-12-07._

**Launch (Don's call; a session launches only on his go-ahead).** The opening runs at tier best and
needs the whole 24 GB card, so:
1. `systemctl --user stop dw-serve`
2. Start the bench server with `BENCH_DEVICES=cuda:1` named explicitly, and run
   `bench/arms/turn-away-opening.json` (eight arms, one job each).
3. `bench_server.sh stop`
4. `systemctl --user start dw-serve`

Lem estimate ~2.5 h (eight openings at ~19 min each). Stop at 3.5 h and bring
it back.

**Keep the s1166 and s2 run directories on lem**
(`BenchTurnAwayOpening-s1166-*`, `BenchTurnAwayOpening-s2-*`). Stage 4 cites
the winning mode's openings with `output:` and renders none itself.

**What each job does.** `turn-away-opening.json` renders only the opening the
v8 walk lands on:
- It slices the narration (`bench/constitution-narration-retimed.wav`) by
  frame at 24 fps, 702+192 (29.25-37.25 s), where #1824 chain 1's segment 4
  ends. The narration is silent at 29.06-29.48 s, so the slice starts between
  words.
- The opening is `narrated-take.json` at tier best (1344x768, int8, 20 steps,
  no turbo), `shot: dialogue`, `stop_after: 1`. Its `image` is the speaker
  still (`asset:bench/constitution-speaker.jpg`), unedited.
- `script` is the mode under test.

| Arm | Seed | Script mode |
|---|---|---|
| opening-s1166-dot | 1166 | `"."` |
| opening-s1166-cut | 1166 | cut script |
| opening-s2-dot | 2 | `"."` |
| opening-s2-cut | 2 | cut script |
| opening-s7-dot | 7 | `"."` |
| opening-s7-cut | 7 | cut script |
| opening-s1645-dot | 1645 | `"."` |
| opening-s1645-cut | 1645 | cut script |

Seeds 7 and 1645 are the build's two new seeds.

**The cut script, verbatim:**

> Congress shall make no law respecting an establishment of religion, or prohibiting the free exercise

It runs from the slice's first whole word to its last. Its word times come
from Whisper (`openai/whisper-base`, `timestamps: "word"`, levelled as
`check_script` levels a take). It was run on S2's arm A s1166-c07 audio,
which holds the narration at 0 ms (`### Measures`, *Turn-away walk*):

| Word | Start (s) | End (s) |
|---|---|---|
| (before the slice) "Amendment 1," | 27.96 | 29.06 |
| **Congress** (first whole word) | 29.46 | 29.88 |
| … | | |
| **exercise** (last whole word) | 36.60 | 37.14 |
| (after the slice) "thereof," | 37.26 | 38.12 |

"thereof" starts 10 ms after the slice ends, so it is cut. The punctuation
is the source script's (`narrated-take.json`'s `script`). The words agree with the
retime's line split for segments 5 and 6 of the 192/170-frame chain, as
`bench/workflows/seam-restore-control.json` holds it ("... or prohibiting
the" / "free exercise thereof; ...").

### Provenance

Run 2026-12-07 03:52-06:06 UTC on the lem bench server (port 8766, `cuda:1`
only) at `c9ce7d29`, with `bench/driver.py run --measure --timeout 12600`.
`dw-serve` was stopped at launch (lem had no queued or running job) and
started again by a watcher when the driver exited. All eight jobs succeeded,
16.5-16.8 wall minutes each.

| Arm | Job | Seed | Script | Card | `dw-serve` stopped | Run directory |
|---|---|---|---|---|---|---|
| opening-s1166-dot | `d7c0078be676` | 1166 | `"."` | `cuda:1` | yes | `BenchTurnAwayOpening-s1166-dot/20261207-035230-26e71a86` |
| opening-s1166-cut | `02921da73e87` | 1166 | cut | `cuda:1` | yes | `BenchTurnAwayOpening-s1166-cut/20261207-040906-9c8ba73a` |
| opening-s2-dot | `749bda24e451` | 2 | `"."` | `cuda:1` | yes | `BenchTurnAwayOpening-s2-dot/20261207-042542-0d5101b9` |
| opening-s2-cut | `8bf285d89e27` | 2 | cut | `cuda:1` | yes | `BenchTurnAwayOpening-s2-cut/20261207-044219-2dc9194a` |
| opening-s7-dot | `1785a04fd3dc` | 7 | `"."` | `cuda:1` | yes | `BenchTurnAwayOpening-s7-dot/20261207-045859-3d7b6cb5` |
| opening-s7-cut | `3e28626d93fe` | 7 | cut | `cuda:1` | yes | `BenchTurnAwayOpening-s7-cut/20261207-051526-993d3810` |
| opening-s1645-dot | `e93925f7fb6d` | 1645 | `"."` | `cuda:1` | yes | `BenchTurnAwayOpening-s1645-dot/20261207-053208-335229e1` |
| opening-s1645-cut | `95626d330027` | 1645 | cut | `cuda:1` | yes | `BenchTurnAwayOpening-s1645-cut/20261207-054857-5992447b` |

Each manifest's `arguments` holds the requested seed and script, its
`elided_steps` is empty (no reused steps), and its `inputs` are
`asset:bench/constitution-speaker.jpg` and
`asset:bench/constitution-narration-retimed.wav`. Each run's `workflow.json`
has the slice at `start_frame` 702, `num_frames` 192, with `tier: "best"`,
`shot: dialogue` and `stop_after: 1`. The manifest's `device` reads `cuda`;
the card is `cuda:1` because the bench server was started with
`BENCH_DEVICES=cuda:1` and its health listed that one worker.

### Measures (per opening)

Measured on the Mac from each run's `final/opening-0.0.mp4`, with the same
tools as *Turn-away walk*: Whisper (`openai/whisper-base`) on the opening's
audio, 10 ms RMS envelopes cross-correlated against the narration at
29.25-37.25 s, and YuNet's largest face with SFace cosine to
`constitution-speaker.jpg`. A face is found on all 192 frames of every opening.

Whisper's line is the same for all eight openings and both reference takes:

> Congress shall make no law respecting an establishment of religion or prohibiting the free exercise

It is the cut script without its comma.

| Arm | Whisper's line vs cut script | Audio vs slice (lag, r) | SFace first 1 s | SFace mean | SFace lowest frame |
|---|---|---|---|---|---|
| opening-s1166-dot | same words, no comma | 0 ms, 1.00 | 0.916 | 0.897 | 0.730 |
| opening-s1166-cut | same words, no comma | 0 ms, 1.00 | 0.901 | 0.891 | 0.670 |
| opening-s2-dot | same words, no comma | 0 ms, 1.00 | 0.909 | 0.891 | 0.746 |
| opening-s2-cut | same words, no comma | 0 ms, 1.00 | 0.919 | 0.913 | 0.768 |
| opening-s7-dot | same words, no comma | 0 ms, 1.00 | 0.918 | 0.902 | 0.751 |
| opening-s7-cut | same words, no comma | 0 ms, 1.00 | 0.917 | 0.887 | 0.764 |
| opening-s1645-dot | same words, no comma | 0 ms, 1.00 | 0.884 | 0.900 | 0.594 |
| opening-s1645-cut | same words, no comma | 0 ms, 1.00 | 0.902 | 0.903 | 0.801 |
| reference: #1824 c07 s1166, 29.25-37.25 s | same words, no comma | 0 ms, 1.00 | 0.849 | 0.832 | 0.733 |
| reference: #1824 c07 s2, 29.25-37.25 s | same words, no comma | 0 ms, 1.00 | 0.848 | 0.843 | 0.782 |

**The two script modes gave the model almost the same line.** Each run's
`narration-lines-0.json` holds the line its prompt carried. With `"."` it is
Whisper's line above; with the cut script it is the script. They differ by one
comma. So on this slice the modes test a comma and whatever else the script
path changes, not two different texts. The clips do differ within a seed (the
files are not the same size).

None of these measures reads lip sync. The audio row says only that each clip
carries its slice unshifted.

**Reference row (no GPU).** This row covers the #1824 c07 takes over the same
span (29.25-37.25 s, full script): `BenchNarratedTake-av2n-c07/20261130-003648-afb691a3`
(s1166, job `64adc10af2ef`) and `BenchNarratedTake-av2n-c07/20261130-110506-964c9d5a`
(s2, job `bcc692b43053`). It is measured from frames 702-893 of S2's arm A
(`arm-a-no-reset-0.0.mp4` in each `BenchTurnAwayWalk-s<seed>-c07` run), the
last two rows of the table above.

The 8 openings are on Don's desktop as `~/Desktop/s3-opening-sync/opening-s<seed>-<dot|cut>.mp4`.

### Gate (Q14): Don's eye

Don marks sync as held or lost for each opening. A script mode wins only if
it holds sync on at least 3 of the 4 seeds. Stage 4 uses the mode that holds
on more seeds. With no winner, stage 4 doesn't build and #1645 goes back to
Don.

| Seed | `"."` | cut script |
|---|---|---|
| 1166 | held | held |
| 2 | held | held |
| 7 | held | held |
| 1645 | held | held |

### Don's verdict (2026-12-07)

"They all look similar, almost identical, and everything holds."

**S3 passes the gate, and it is a tie.** Both modes hold sync on 4 of 4 seeds,
so the rule "the mode that holds on more seeds" picks neither. That fits the
measures: the two modes gave the model the same line but for a comma.

- **Seed 2 held here.** In S2, Don saw seed 2's opening lose sync in B at
  30 s. That opening was a different slice of the narration (39.58 s on),
  under `"."`. On the 702 slice, seed 2 holds in both modes. So S2's loss was
  not the seed alone, and S3 does not say what it was.
- **Which mode S4 uses is open.** The gate does not choose. This session's
  suggestion, not Don's ruling: `"."`, the workflow's default, since the cut
  script bought nothing visible on this slice.

## Turn-away walk v8 (#1645 stage 4, #1867)

_Built by claude-opus-5-5 (anthropic), plan v8 S4. Run 2026-12-07; Don's
verdict below._

**Launch (Don runs it; no session does).** The reset runs at tier best and
needs the whole 24 GB card, so:
1. `systemctl --user stop dw-serve`
2. Check that both S3 openings resolve under `/home/don/bench-workspace/outputs/`:
   `BenchTurnAwayOpening-s1166-dot/20261207-035230-26e71a86/final/opening-0.0.mp4`
   and `BenchTurnAwayOpening-s2-dot/20261207-042542-0d5101b9/final/opening-0.0.mp4`.
3. Start the bench server with `BENCH_DEVICES=cuda:1` named explicitly, and run
   `bench/arms/turn-away-walk.json` (two arms, one job each).
4. For each arm, run `python bench/cuts.py` on the bridge: the composed
   reset's 124-frame bridge file under `final/` (a composed run saves its
   sub-steps as `...-reset.N-0.0.mp4`; see *Turn-away probe*). A clip with no
   shot map is measured whole. A largest ratio over 3.5 (narrated-take's
   `check.cut_ratio_max`) is a cut. Then run that seed's arm from
   `bench/arms/turn-away-walk-rerender.json` alone (a one-arm copy of the
   file), which renders the reset again with the bridge at seed + 1000. A
   second cut is recorded as a failed C.
5. Stop at 2 h and bring it back.
6. `bench_server.sh stop`
7. `systemctl --user start dw-serve`, last.

Lem estimate ~50 min: two resets at ~24 min each; the joins take seconds. A
re-render adds ~24 min, since the turn-away renders again on the same seed.

**What each job does.** `turn-away-walk.json` takes chain 1 from one #1824
narrated take under contrast 0.7 (`output:` paths to its six segment files).
It cites S3's opening at the same seed in the `"."` mode (Don, Q17). S4
renders no openings.

| Arm | Pieces | Length | File |
|---|---|---|---|
| A | segments 1-6 (no reset) | 1042 frames, 43.42 s | `final/arm-a-no-reset` |
| B | segments 1-4, then S3's opening (hard cut; the narration runs unbroken) | 894 frames, 37.25 s | `final/arm-b-hard-cut` |
| C | segments 1-4, the reset (turn-away + bridge), S3's opening | 1142 frames, 47.58 s | `final/arm-c-turn-away` |

| Arms file | Seed | Chain 1 (#1824 c07) | Opening (S3, `"."`) | Bridge seed |
|---|---|---|---|---|
| `turn-away-walk.json` | 1166 | `64adc10af2ef`, `20261130-003648-afb691a3` | `d7c0078be676` | 1166 |
| `turn-away-walk.json` | 2 | `bcc692b43053`, `20261130-110506-964c9d5a` | `749bda24e451` | 2 |
| `turn-away-walk-rerender.json` | 1166 | as above | as above | 2166 |
| `turn-away-walk-rerender.json` | 2 | as above | as above | 1002 |

- The reset is `turn-away-reset.json` at 1344x768, int8, 20 steps, no turbo,
  from segment 4's last frame. The speaker still is its reference and the
  bridge's `last_image` (`reset-still-given.json`, Q9).
- **One turn in all (Q11).** The turn-away prompt has her finish her
  sentence, fall silent and turn away to her left once. The bridge prompt
  has her turn back to her right, undoing it, toward a camera that holds its
  distance and doesn't orbit, in one continuous shot with no cut.
- **Narration paused (Q10).** No narration is held on the reset: both
  `hold_audio`s stay at the reset's null default. H3 makes its own sound
  from the park soundscape, which names no voice: "no voice and no speech at
  all: a soft steady breeze through the bare elm branches, the slow, even
  crunch of her shoes on the gravel, faint distant birdsong."
- **Levels (Q16).** A and B are `lufs`-levelled at concat_videos' default,
  -16 LUFS. C can't be levelled as one join, because that would lift the
  ambience to speech loudness. Instead, segments 1-4
  (`intermediate/arm-c-head`) and the opening
  (`intermediate/opening-levelled`) are each levelled to -16 LUFS, and the
  reset (`intermediate/reset-bed`) to `reset_lufs`, -31 LUFS, 15 LU under.
  C joins the three with `match_levels` off. The 15 LU step at each reset
  join is wanted. concat_videos warns of it as a level spread, and that
  warning is expected.
- The opening's narration is S3's 702+192 slice, which starts at 29.25 s of
  the source. In C it resumes 10.33 s later in the film, at 0 ms against the
  opening's start.

### Provenance

| Arm | Job | Seed | Bridge seed | Card | `dw-serve` stopped | Run directory |
|---|---|---|---|---|---|---|
| walk-s1166-c07 | `400948adb7c3` | 1166 | 1166 | `cuda:1` | yes | `BenchTurnAwayWalk-s1166-c07/20261207-164021-a58b5ffe` |
| walk-s2-c07 | `5a2c9af42ebf` | 2 | 2 | `cuda:1` | yes | `BenchTurnAwayWalk-s2-c07/20261207-170840-be82f34d` |

Run 2026-12-07 16:40-17:30 UTC on the lem bench server (port 8766, `cuda:1`
only) at `bc9bde70`, with `bench/driver.py --server http://127.0.0.1:8766 run
--measure --timeout 7200` (the driver's default server is the Mac's tunnel
port, 18766; on lem it must be named). `dw-serve` was stopped at launch (no
queued or running job) and started again by a watcher when the driver
exited. Both jobs succeeded. Each manifest's `arguments` holds the requested
`seed` and `bridge_seed` and the cited `opening`, and its `elided_steps` is
empty. Neither bridge cut (step 4), so no re-render ran.

Openings cited: S3's `d7c0078be676` (seed 1166) and `749bda24e451` (seed 2),
both `"."`.

### Measures (per arm)

| Measure | s1166 | s2 |
|---|---|---|
| Turn-away: first frame with no face (of 124) | 70 | 74 |
| Turn-away: frames with no face | 51 | 51 |
| Turn-away: Whisper on the reset's audio (expect no words) | **words**: "To go our end is self-in-out." (0.0-2.4 s) | **words**: "So, I have to be on the back-on." (0.0-3.3 s) |
| Bridge alone: Whisper | "Thank you for watching." at zero length (Whisper's silence hallucination: no speech) | same |
| Bridge: held frames of 124 (`held_frames.py`, eps 1.0) | 2 (one run of 1) | 1 |
| Bridge: largest within-clip cut ratio (`bench/cuts.py`, ceiling 3.5) | 1.09 (frame 77) | 1.19 (frame 87) |
| Bridge: frames with no face | 22 | 17 |
| Landing: SFace vs the still, bridge's last 10 frames | 0.952 (10/10 faces) | 0.962 (10/10) |
| Join bridge -> opening: frame jump / look | 0.18 / 0.75 | 0.52 / 1.72 |
| Re-entry: opening SFace, first 1 s / mean (beside A) | 0.911 / 0.896 (A at 39.58 s: 0.748) | 0.909 / 0.892 (A: 0.777) |
| Seams in B / C at 29.25 s (jump ratio) | B 5.38 (look 3.17) / C 0.09 | B 10.12 (look 7.41) / C 0.22 |
| Seams in C: turn-away -> bridge (jump / look) | 0.06 / 0.38 | 0.14 / 1.27 |
| Saturation per piece (segments 1-4 / reset / opening) | 70.4 / 64.8 / 69.3 | 67.9 / 62.1 / 71.2 |
| Audio: reset LUFS vs narration (target -31 vs -16) | -31.0 vs -15.9 (head), -16.0 (opening) | -31.0 vs -15.9, -16.0 |
| Audio: level step at the reset joins (in / out) | 18.2 / 21.8 dB | 17.9 / 15.2 dB |
| Audio: C length (47.58 ± 0.1 s) | 47.583 s (video and audio) | 47.583 s |
| Audio: opening narration offset (0 ms) | 0 ms, r 1.00 against S3's opening | 0 ms, r 1.00 |
| Wall minutes (driver) | 28.3 | 21.6 |

How measured: on the Mac from each run's `final/` files. YuNet 2023mar's
largest face, SFace 2021dec cosine to `constitution-speaker.jpg` (landing:
the mean feature of the last 10 frames; re-entry: the mean of per-frame
cosines over C's frames 950-1141, and A's frames 950-973). Whisper is
`openai/whisper-base` with word timestamps (whisper-small agrees on both
resets). Seams are `dw.tasks.assess.analyze_seams` with the shot map given
(192/170/170/170, then 124/124 and 192 in C, 192 in B). Loudness is ffmpeg
`ebur128` over C's spans 0-29.25 s, 29.25-39.58 s and 39.58-47.58 s. The
audio offset cross-correlates 10 ms RMS envelopes of C from 39.58 s against
S3's opening file. Saturation is the mean HSV S (0-255).

**The reset is not silent.** Both turn-aways open with about 2 s of H3's
own speech at speech level (0.5 s RMS of -12 to -17 dBFS over 0.5-2.5 s of
the reset file, then -42 to -57 dBFS). The prompt has her "finish her
sentence" before she falls silent, and H3 makes up the sentence: the words
are not the script's. In C that speech sits 15 LU under the narration it
follows, inside the -31 LUFS bed. So the plan's turn-away check ("no speech
heard in the reset") fails at both seeds. The s2 bridge's ambience is loud
for the whole bridge (about -16 dBFS RMS), which Whisper reads as no speech.

Everything else meets the plan. Neither bridge cuts, the landing holds the
speaker (0.95-0.96), C's joins are smooth (largest jump 0.52) where B's are
hard cuts (5.4 and 10.1), the reset sits exactly 15 LU under, C is
47.583 s, and the narration resumes at 0 ms on the opening.

The six takes (A, B and C at each seed), the reset pieces, the bridge-last
frames and both S3 openings are on Don's desktop
(`~/Desktop/s4-turn-away-walk-v8/`).

### Gate (Don's eye)

- Does C read as one person turning away and back once, with no orbit and
  no cut in the bridge?
- Does the narration pause sit right under the reset, and resume cleanly on
  the opening?
- C against A and B: is the turn-away worth its 10.33 s?

### Don's verdict (2026-12-07)

"The turn away has some quirks but is the best I've seen so far. There is
some weird gibberish during the turn." The gibberish is the ~2 s of made-up
speech the measures found at the head of each turn-away. Don asked whether a
speaker who isn't walking would make all of this easier: a question for
#1645, not a ruling.

**Gibberish fix, assembly only (Don, 2026-12-07).** The made-up speech ends
2.2 s (s1166) and 2.6 s (s2) into the reset. `arm-c-turn-away-quiet.mp4` in
each seed's desktop folder is C with its audio muted from 29.25 to 32.05 s
and faded back in over 1 s (ffmpeg `volume`, video copied). Whisper-small on
its 29.25-39.58 s span gives only the silence hallucination ("Thank you for
watching"). The opening is unchanged, at -16.0 LUFS. The workflow is
unchanged: a rerun still carries the speech, until a later stage mutes it in
the assembly or drops "finishes her sentence" from the turn-away prompt.

## Locked-off speaker (#1645 stage 5, #1868)

_Built by claude-opus-5-5 (anthropic), plan v10 S5. Run 2026-12-10; the
measures (S5r, #1884, claude-opus-5-5 via anthropic) and Don's verdict are
below._

**Launch (Don runs it; no session does).** Every job runs at tier best and
needs the whole 24 GB card, so:
1. `systemctl --user stop dw-serve`
2. Start the bench server with `BENCH_DEVICES=cuda:1` named explicitly, and run
   `bench/arms/locked-off-take.json` (three arms, one job each) with
   `--timeout 12000`. A dialogue job is a 1.9 h take plus a Klein edit and a
   ~19 min opening, which runs past the driver's 7200 s default.
3. Stop at 8 h and bring it back.
4. `bench_server.sh stop`
5. `systemctl --user start dw-serve`, last.

Lem estimate ~6.4 h: three takes at ~1.9 h each, two openings at ~19 min,
and one Klein edit per dialogue job (a minute or two each).

**Mechanism: one composed job per seed** (the plan's preferred one).
`bench/workflows/locked-off-reframe.json` renders the still, the opening, the
take and B' in one job. That means no second arms file and no run directory
to fill in at launch. The standing arm runs `narrated-take.json` directly
with the same take arguments, and gets no B'.

| Arm | Workflow | Seed | Shot | Outputs under `final/` |
|---|---|---|---|---|
| `locked-off-dialogue-s1166` | `locked-off-reframe.json` | 1166 | dialogue | `reframe-still`, `opening`, `take`, `b-prime-reframe-cut` |
| `locked-off-dialogue-s2` | `locked-off-reframe.json` | 2 | dialogue | as above |
| `locked-off-standing-s1166` | `narrated-take.json` | 1166 | standing (keystone `segment_1`, last slot) | the take |

**What each job does.**
- **The take.** #1824's c07 arguments (anchor `segment_1`, `contrast` 0.7)
  at `stop_after` 6, which is 1042 frames, 43.42 s, the length of S4's A.
  It starts from the speaker still, on the default narration, at tier best
  (1344x768, int8, 20 steps, no turbo). Two overrides take the walk out:
  - `scene`: the still's close-up, with her standing in place on the path
    and speaking to the camera. She has a small natural sway and the
    occasional small gesture. The camera is locked off on a tripod at the
    still's framing: no travel, pan, tilt or zoom.
  - `soundscape`: the park without footsteps, "a soft steady breeze through
    the bare elm branches, faint distant birdsong".

  The three arms' arguments are identical except for `shot` and the seed.
- **The still** (`final/reframe-still`). One FLUX 3 Klein edit of
  `constitution-speaker.jpg`, one shot size closer: a medium close-up from
  mid-chest up, with the face larger in the frame.
  - It runs at `reframe_seed` 1166 in both seeds' jobs, so both openings
    should start from the same picture. The record checks that the two files
    match.
  - Klein pulled the framing back before (*Keyframe v1*: face width 274 px
    against the still's 361), so the prompt asks outright for a larger face.
- **The opening** (`final/opening`). `narrated-take` from that still at
  tier best, `shot: dialogue`, `stop_after` 1. As in S3, it runs on the
  narration sliced at 702+192 frames (29.25-37.25 s), with script `"."`
  (Q17). Its scene is the take's locked-off scene, framed as the medium
  close-up.
- **B'** (`final/b-prime-reframe-cut`). The take's frames 0-701, then the
  opening as a hard cut at 29.25 s.
  - Frames 0-701 are segments 1-4 (29.25 s), cut by `trim_video` from the
    joined take, so they keep the chain's 80 ms audio crossfades at their
    joins.
  - `concat_videos` joins the two with trim 0, levelled to -16 LUFS.
  - B' is 894 frames, 37.25 s, and the narration runs unbroken across the
    cut.

  The still and the opening render before the take, so a Klein or opening
  failure shows within minutes.

**Measures, per take.** Each sits beside #1824's c07 walk at the same seed
(`64adc10af2ef` at 1166, `bcc692b43053` at 2), cut to the same 1042 frames.
The standing take also sits beside the seed-1166 dialogue take. Measures
cover provenance, SFace (first 1 s against last 1 s), face creep, scene MAE
per segment, seam jump and look, saturation per segment, `face_drop` and
wall minutes.

**Measures, for B'.** They cover the edited still and its SFace against the
still, the cut's jump ratio at 29.25 s (frame 702), face size before and
after the cut, the opening's SFace, and the narration's offset across the
cut.

The takes, the B' cuts, S4's quiet C and #1824's A went on Don's desktop
(`~/Desktop/s5-locked-off/`). The gate was Don's eye beside S4's best C, and
its outcome picks S6's recipe.

### Provenance

| Arm | Job | Seed | Device | Succeeded | Run directory (under `outputs/`) |
|---|---|---|---|---|---|
| `locked-off-dialogue-s1166` | `b68a9a8f6b92` | 1166 | `cuda:1` | yes | `BenchLockedOffReframe-s5-lo/20261210-020523-ccf7e5a7` |
| `locked-off-dialogue-s2` | `6d19d7713700` | 2 | `cuda:1` | yes | `BenchLockedOffReframe-s5-lo/20261210-042202-dff23ede` |
| `locked-off-standing-s1166` (first launch) | `5f68ab149e04` | 1166 | `cuda:1` | **no** | `BenchNarratedTake-s5-lo/20261210-063736-d31660e2` |
| `locked-off-standing-s1166` (re-run) | `30a7ef136da7` | 1166 | `cuda:1` | yes | `BenchNarratedTake-s5-lo/20261210-121618-d31660e2` |
| c07 walk (#1824), s1166 | `64adc10af2ef` | 1166 | | yes | `BenchNarratedTake-av2n-c07/20261130-003648-afb691a3` |
| c07 walk (#1824), s2 | `bcc692b43053` | 2 | | yes | `BenchNarratedTake-av2n-c07/20261130-110506-964c9d5a` |

The arms were launched with `bench/driver.py` at `1dcd31c6` on the lem bench
server (`BENCH_DEVICES=cuda:1`). They ran 2026-12-10, from 02:05 to 14:49 UTC.
Every manifest records dw 0.24.0-alpha.1, an empty `elided_steps`, the
speaker still and the narration as inputs, and the `scene` and `soundscape`
overrides.

- **The failed launch.** The first standing launch, `5f68ab149e04`, failed
  after 14 min with an empty `final/`. Its error was "Step 'take': 'NoneType'
  object has no attribute 'config'", caused by the network outage filed as
  #1877. `30a7ef136da7` re-ran it with the same arguments.
- **A retry in the standing take.** Segment 2's first attempt failed its
  check with `cut_ratio` 12.0, against a ceiling of 3.5. The take re-rendered
  it at seed 1001169, and every other segment passed on its first attempt.
- **Both dialogue jobs, segment 1.** The s2 job's `scaffold` step is marked
  `reused`. The reframe still runs at `reframe_seed` 1166 in both jobs, and
  both stills are byte-identical (md5 `4cad2859…`), as planned.
- **Standing, segment 1.** The standing take's segment 1 is the dialogue
  s1166 take's segment 1: the mean absolute difference over its frames is
  0.11/255. The arms part from segment 2 on (18.6/255).
- **Desktop copies.** The files on Don's desktop match the lem `final/`
  files by md5.

### Measures (per take, 1042 frames, 43.42 s)

| Measure | Dialogue s1166 | Dialogue s2 | Standing s1166 | c07 walk s1166 | c07 walk s2 |
|---|---|---|---|---|---|
| SFace, first 1 s vs last 1 s | 0.754 | 0.766 | **0.921** | 0.806 | 0.863 |
| Face creep (last 1 s / first 1 s sharpness) | x0.64 (293 -> 187) | x0.65 (321 -> 209) | x0.61 (293 -> 179) | x0.82 (109 -> 90) | x0.47 (259 -> 122) |
| Face width, first 1 s -> last 1 s (px; the still's is 362) | 358 -> 487 | 355 -> 437 | 358 -> 349 | 355 -> 315 | 358 -> 274 |
| Scene MAE at frames 191 / 361 / 531 / 701 / 871 / 1041 | 25.3 / 26.3 / 26.2 / 26.8 / 27.1 / 29.8 | 19.8 / 24.3 / 26.6 / 26.9 / 27.9 / 27.8 | 25.3 / **4.4 / 4.3 / 5.0 / 5.2 / 4.5** | 22.7 / 24.1 / 25.5 / 29.6 / 27.6 / 27.6 | 27.7 / 30.3 / 32.5 / 38.9 / 40.4 / 40.4 |
| Seam jump ratio, seams 1-5 | 0.79 / 0.57 / 1.19 / 0.48 / 0.68 | 0.59 / 0.56 / 1.11 / 0.48 / 0.79 | 0.83 / 0.55 / 0.64 / 0.64 / 0.45 | 0.49 / 0.65 / 1.00 / 0.67 / 0.86 | 0.70 / 0.84 / 1.03 / 0.53 / 0.76 |
| Seam look ratio, seams 1-5 | 0.41 / 0.38 / 0.40 / 0.30 / 0.36 | 0.44 / 0.36 / 0.25 / 0.13 / 0.52 | 0.40 / 0.63 / 0.43 / 1.54 / 0.37 | 0.41 / 0.66 / 0.91 / 1.00 / 0.76 | 0.43 / 0.98 / 1.71 / 1.30 / 1.08 |
| Saturation per segment 1-6 | 69.3 / 71.3 / 73.3 / 75.4 / 76.9 / 78.6 | 70.1 / 72.1 / 73.5 / 75.1 / 76.0 / 78.3 | 69.3 / 70.9 / 71.0 / 72.3 / 71.7 / 73.3 | 68.6 / 70.3 / 71.7 / 72.6 / 72.8 / 73.1 | 69.4 / 70.2 / 68.3 / 64.5 / 60.7 / 61.6 |
| `face_drop`, segments 2-6 | 0.064 / 0.068 / 0.076 / 0.093 / 0.162 | 0.015 / 0.049 / 0.073 / **0.458 / 0.465** | 0.025 / 0.022 / -0.005 / 0.005 / 0.013 | 0.016 / 0.037 / 0.052 / 0.062 / 0.139 | 0.013 / 0.028 / 0.043 / 0.052 / 0.117 |
| Wall minutes (driver, whole job) | 136.7 (take, still, opening, B') | 135.5 (same) | 152.9 (take only, with segment 2 rendered twice) | | |

**What the measures show.**
- **The dialogue takes push in.** A locked-off camera should hold the
  still's framing. Instead the face grows about 20-35% over 43 s: in the
  s1166 take, from 358 px to 418-441 px around 29 s and 487 px in the
  last second; the s2 take, from 355 px to 437 px, noisily (335-478 px
  from 26 s on). The scene MAE sits at 20-30 for the whole take, where the
  standing take's sits at 4-5.
- **The standing take holds the framing after segment 1.** Its segment 1
  is the dialogue take's, with the same push-in to about 420 px, and
  its re-rendered segment 2 holds that until about 14 s. From about 15 s
  on, the face sits at 342-361 px, the still's size, and the scene
  matches the still at MAE 4-5 (at the last frames of segments 2-6). It also holds identity best: SFace 0.921,
  and `face_drop` stays at or under 0.025 in every segment.
- **Sharpness creep is worse locked-off than walking at s1166.** It is
  x0.61-0.65 on all three locked-off takes, against the walk's x0.82. At s2
  the walk's own creep is x0.47, so that comparison doesn't hold across
  seeds.
- **The s2 dialogue take loses the face late.** Its `face_drop` jumps from
  0.073 to 0.458 at segment 5 and stays there (0.465). This is the take
  Don's "grid-like distortions by the end" applies to most.
- **Saturation climbs on the dialogue takes.** It rises steadily by about
  +9 S over the six segments at both seeds. Standing (+4) and the s1166
  walk (+4.5) climb less, and the s2 walk falls (-8).
- **No seam is near a cut.** The largest jump ratio is 1.19, and the
  largest look ratio is 1.54 (standing, seam 4).

### Measures (B')

| Measure | s1166 | s2 |
|---|---|---|
| Reframe still (both seeds, one file): size, face width, SFace vs the speaker still | 1344x768, 363 px (the still's: 362), 0.928 | same file |
| B' length | 894 frames (37.25 s) | 894 frames |
| Cut at 29.25 s (frame 702): jump / look ratio, level step | 15.20 / 4.34, 0.77 dB | 15.22 / 4.64, 0.77 dB |
| Face width, take's last 0.5 s before the cut -> opening's first 0.5 s | 424 -> 349 px (**-18%**) | 425 -> 357 px (-16%) |
| Face width over the opening, per second (29.25-37.25 s) | 357, 347, 360, 374, 373, 381, 367, 367 | 358, 350, 355, 374, 352, 349, 342, 351 |
| SFace vs the speaker still: take's last 1 s before the cut | 0.719 | 0.654 |
| Opening SFace, first 1 s / mean (faces found) | 0.875 / 0.894 (192/192) | 0.874 / 0.857 (192/192) |
| Opening saturation (mean S) | 80.6 | 81.9 |
| Narration offset against the narration file (before / after the cut) | 0 ms / 0 ms (r 1.00 both) | 0 ms / 0 ms (r 1.00) |

**What the B' measures show.**
- **The reframe did not reframe.** Klein's edit keeps the still's face size
  (363 px against 362). It was asked for a medium close-up with a larger
  face and returned the same shot size, though not a copy (SFace 0.928).
  *Keyframe v1*'s problem (Klein pulling back to 274 px) is gone, but the
  intended push-in did not happen either.
- **The cut is a pull-back, measured.** By 29.25 s the dialogue take has
  pushed in to about 424 px. The opening starts from the still's framing at
  about 350 px. So the cut itself moves the camera back by 16-18%.
  - The s1166 opening then pushes in again, from 347 px at 30.2 s to 381 px
    by 34.2 s.
  - Don saw "a slight, abrupt zoom-in at around 31 s". The measure doesn't
    settle whether that is the opening's own push-in or a reading of the
    cut itself.
- **The opening restores identity.** Opening SFace is 0.87-0.89, against
  0.65-0.72 in the take's last second before the cut.
- **The narration is unbroken.** The envelope correlation is 0 ms at r 1.00
  on both sides of the cut. The level step at the cut is 0.77 dB.

**How measured.** All measures ran on the Mac from each run's `final/`
files. The take's own files were used, not the driver's record, which
measured B' as the dialogue jobs' output.
- **Faces.** YuNet 2023mar's largest face at score 0.6, then SFace 2021dec
  cosine to `constitution-speaker.jpg`.
- **Creep and first/last SFace.** `bench/face_creep.py`.
- **Scene MAE.** `bench/scene_mae.py` against `constitution-speaker.jpg`.
- **Seams.** `dw.tasks.assess.analyze_seams` with the shot map 192/170×5,
  and with the opening as a `hard_cut` shot at frame 702 in B'.
- **Saturation.** The mean HSV S (0-255) over every fourth frame of each
  segment.
- **Face width.** The median YuNet box width per 1 s window.
- **Narration offset.** 10 ms RMS envelopes of B' cross-correlated against
  `constitution-narration-retimed.wav`, over 22-29 s and 29.25-36.25 s.
- **Other sources.** `face_drop` comes from each manifest's per-segment
  `check`, and wall minutes from the driver record.
- **The c07 columns.** They are #1824's c07 takes cut to segments 1-6: S4's
  `arm-a-no-reset` files from `BenchTurnAwayWalk-s1166-c07/20261207-164021-a58b5ffe`
  and `BenchTurnAwayWalk-s2-c07/20261207-170840-be82f34d`. The anchor v2
  table's c07 figures (x0.85 and x0.79 creep) are over all 86 s, so they
  differ from these.

### Gate (Don's eye)

1. Does locked-off hold the face, scene and sync to 43 s?
2. Does a static frame show the creep more plainly?
3. Standing against guide-only: which holds better?
4. Does B' read as an ordinary reframe cut?

### Don's verdict (2026-12-10)

Watched side by side with S4's A (no reset) and S4's quiet C, both seeds
(#1645, 2026-12-10T23:58:30Z; his notes, lightly cleaned up):

- "**Dialogue takes, s1166 and s2:** the background holds and so does lip
  sync. By the end her face picks up some **grid-like distortions**."
- "**Standing take, s1166:** the same, with perhaps **less distortion at
  the end**."
- "**B', s1166:** a slight, **abrupt zoom-in at around 31 s**. The face
  holds, but is a little shiny."
- "**B', s2:** the same as, or similar to, s1166."
- "**Walk with no reset (A), both seeds:** the background and the walking
  hold. She gets a bit distorted by the end, but it is **the best so far**."
- "**Turn-away (quiet C), both seeds:** for a second or two before the turn
  her lips move with no audio. Her face then resets (it had been getting
  smooth). The background audio changes on s2. s1166 does a **full 360°
  camera move** after the turn. After that, both pick up with a better face
  and good lip sync."

**The gate answered.** This is the session's reading, not Don's wording,
with what the measures add:
1. **The scene and sync hold, the face doesn't.** A grid-like texture
   builds by the end. The measures agree: creep is x0.61-0.65, and the s2
   take's `face_drop` is 0.46 from segment 5. "The background holds" also
   needs a qualifier: the dialogue takes push in steadily (face +20-35%).
2. **Yes, the static frame shows creep more plainly.** At s1166, creep is
   worse locked-off (x0.64) than walking (x0.82).
3. **Standing is slightly better at the end.** The measures make the
   difference larger than the eye did. Standing keeps the still's framing
   (scene MAE 4-5) and identity (SFace 0.921, `face_drop` ≤ 0.025), against
   the dialogue take's 0.754.
4. **B' does not read as an ordinary reframe cut.** It reads as an abrupt
   zoom-in. The face holds across it (opening SFace 0.87-0.89). The reframe
   still kept the original's shot size, so the cut returns to the still's
   framing from a take that had pushed in.

**Route: the walk** (plan v11 Q23, ruled by Don at defaults,
2026-12-11T00:21Z). The walk recipe is the turn-away reset between anchored
chains of about 30 s. Locked-off gets no recipe.

**The stationary finding (a finding only, no recipe).** A locked-off
speaker holds the scene and lip sync to 43 s, but not the face. The texture
creep shows more plainly on a static frame. The dialogue shot drifts into a
push-in that the scene prompt's "no zoom" doesn't stop. The standing shot
holds both framing and identity best, but still creeps in sharpness
(x0.61). A Klein "one size closer" edit of the speaker still returns the
same shot size, so a reframe cut from it does not hide a reset.

`bench/scene_mae.py` runs as
`python -I bench/scene_mae.py <yunet.onnx> <still.png> <label>=<clip.mp4> ...`.
`--frames i,j,...` overrides the segment ends. It blanks the union of YuNet's
largest face in the still and in the frame, each grown by a quarter of its
size on every side.

## Turn-away walk v11 (#1645 stage 6, #1885)

_Built by claude-opus-5-5 (anthropic), plan v11 S6. Run 2026-12-11; the
measures (claude-opus-5-5 via anthropic) and Don's verdict are below._

**Launch (Don runs it; no session does).** Klein, the reset and the opening
each need the whole 24 GB card, so:
1. `systemctl --user stop dw-serve`
2. Check that the c07 chain resolves under `/home/don/bench-workspace/outputs/`:
   `BenchNarratedTake-av2n-c07/20261130-003648-afb691a3/final/BenchNarratedTake-av2n-c07-take.0.segment-000.mp4`
   through `...segment-003.mp4`, and that `bench/constitution-speaker.jpg` and
   `bench/constitution-narration-retimed.wav` are server assets.
3. Start the bench server with `BENCH_DEVICES=cuda:1` named explicitly, and run
   `bench/arms/turn-away-walk-v11.json` (one arm, one job):
   `bench/driver.py --server http://127.0.0.1:8766 run --measure --timeout 7200`.
4. Run `python bench/cuts.py` on the bridge: the composed reset's 124-frame
   bridge file under `final/` (`...-reset.N-0.0.mp4`, as in *Turn-away walk
   v8*). A largest ratio over 3.5 is a cut, recorded as a failed C'. There is
   no re-render arm in v11.
5. Stop at 1.5 h and bring it back.
6. `bench_server.sh stop`
7. `systemctl --user start dw-serve`, last.

Lem estimate ~50 min: Klein ~2 min, the reset ~25 min, the opening ~19 min.
The mute, the fades, the pairing and the joins take seconds.

**What the job does.** `turn-away-walk-v11.json`, in step order:

| Step | What | Saved as |
|---|---|---|
| `reset_still` | `reset-still-klein.json`: one FLUX 3 Klein edit of `constitution-speaker.jpg` by `still_prompt` (same woman, path, trees, light and framing, a few steps further on, facing camera, mouth closed and neutral), rescaled to 1344x768 | `final/reset-still` |
| `chain_last` | the last frame of c07 segment 4 | `intermediate/chain-last` |
| `reset` | `turn-away-reset.json` from that frame at tier best (1344x768, int8, 20 steps, no turbo, `video_shift` 12), landing on the edited still through `reset-still-given.json`, so Klein runs once; both audio holds null | `final/reset` |
| `opening_audio`, `opening` | `narrated-take.json`, tier best, `shot: dialogue`, `stop_after 1`, from the edited still, on the narration's 702+192 slice (29.25-37.25 s), script `"."` | `final/opening` |
| `head` | c07 segments 1-4, -16 LUFS | `intermediate/head` |
| `reset_mute` | `gain_audio` -120 dB over 0-2.8 s of the reset's soundtrack (Q22) | not saved |
| `reset_fade_1`..`_5` | the 1 s fade-in, stepped: -30, -20, -12, -6, -2 dB over 0.2 s each, 2.8-3.8 s | `intermediate/reset-muted-audio` (last step) |
| `reset_paired` | `pair_audio` puts that track back on the reset's frames (`fit: video`) | `intermediate/reset-muted` |
| `reset_bed` | the muted reset levelled to `reset_lufs`, -31 LUFS | `intermediate/reset-bed` |
| `opening_levelled` | the opening at -16 LUFS | `intermediate/opening-levelled` |
| `take` | head, reset bed, opening joined with `match_levels` off | `final/c-prime-turn-away` |

| Arms file | Seed | Chain 1 (#1824 c07) | Bridge seed | C' length |
|---|---|---|---|---|
| `turn-away-walk-v11.json` | 1166 | `64adc10af2ef`, `20261130-003648-afb691a3` | 1166 | 702+248+192 = 1142 frames, 47.58 s |

- **Already silent (Q22).** The turn-away prompt is S4's with "walking and
  talking" and "finishes her sentence and falls silent" dropped: she opens
  already silent, lips closed, turns away to her left once and does not speak
  at any point. The bridge prompt is S4's verbatim.
- **The mute (Q22).** S4's gibberish ended 2.2 s (s1166) and 2.6 s (s2) into
  the reset, and Don's hand mute was 0-2.8 s of it plus a 1 s fade.
  `fade_audio` only fades from a track's head or tail, so the fade-in at
  2.8 s is five `gain_audio` steps instead.
- **The opening is rendered here,** not cited from S3: it starts from the
  edited still, which no earlier run has.

### Provenance

| Arm | Job | Seed | Bridge seed | Card | `dw-serve` stopped | Run directory (under `outputs/`) |
|---|---|---|---|---|---|---|
| `walk-v11-s1166-c07` | `775e793c44bd` | 1166 | 1166 | `cuda:1` (RTX 3090) | yes | `BenchTurnAwayWalkV11-s1166-c07/20261211-132747-19339b37` |

- **The run.** Don launched it 2026-12-11 on the lem bench server
  (`cuda:1` only), from a bench tree at develop `49573931`. It ran 13:27 to
  14:07 UTC: **39.4 min wall**, against the ~50 min estimate and the 1.5 h
  stop. The job succeeded.
- **Arguments** (`get_job`): the four c07 segments as `output:` paths into
  `BenchNarratedTake-av2n-c07/20261130-003648-afb691a3/final/`
  (`...segment-000.mp4` to `...segment-003.mp4`), `seed` 1166,
  `bridge_seed` 1166 and `script` `"."`.
- **Steps.** Every step in the table above has a manifest entry. None is
  marked `reused`, and none is missing. `elided_steps` is not in
  `get_job`'s response, so it was not read from the manifest file.
- **The failed first launch.** `f7ea9f7daff4` (2026-12-10, evening) failed
  in seconds with a CUDA OOM in Klein's upsampler. #1890's pi-H3 probe was
  holding 7.5 GB of `cuda:1` at the time, so it was not an S6 defect.
- **Desktop copies.** `~/Desktop/s6-turn-away-v11/` holds C'
  (`1-c-prime-turn-away-v11-s1166.mp4`, 1142 frames at 24 fps), the reset
  still, S4's quiet C and walk A at s1166.

### Measures

| Measure | s1166 |
|---|---|
| Edited still: size, face width (the original's: 362 px), face position | 1344x768, **355 px**, box at (491, 113) against (490, 110) |
| Edited still: SFace vs `constitution-speaker.jpg` | **0.927** |
| Edited still: whole-frame MAE vs the original, mean HSV S (original 64.8) | 9.9/255, **73.2** |
| Turn-away as rendered, before the mute: mean level (job warning) | **-55.4 dBFS**: near-silent; H3 made no speech |
| Reset in C', 0-2.8 s: 0.5 s RMS | -94 dBFS, then digital silence to 2.5 s; -70 at 2.5-3.0 s, -46 at 3.0-3.5 s (the stepped fade) |
| Whisper on the reset's audio (29.25-39.58 s of C') | base: "You"; small: "Thank you so much for watching, and don't forget to like and subscribe..." at zero length. Both are the silence hallucination: **no words** |
| Whisper on the turn-away and bridge spans alone (raw and peak-normalised) | the same hallucination family only ("Thank you (so much) for watching", "You") |
| Turn-away: frames with no face (of 124) | 62 |
| Bridge: largest within-clip cut ratio (`bench/cuts.py` on `final/bridge-0.0.mp4`, ceiling 3.5; Don's run) | **1.51** (frame 60): no cut |
| Bridge: frames with no face (of 124) | 23 |
| Landing: SFace, mean feature of the bridge's last 10 frames vs the edited still | **0.963** (10/10 faces; per frame 0.952-0.962) |
| Landing: the same vs `constitution-speaker.jpg` | 0.943 |
| Join bridge -> opening (39.58 s): jump / look | **0.44 / 1.03** (S4 s1166: 0.18 / 0.75) |
| Join segment 4 -> turn-away (29.25 s): jump / look | 0.12 / 0.75 |
| Join turn-away -> bridge (34.42 s): jump / look, level step | 0.16 / 0.40, **6.2 dB** |
| Re-entry: opening SFace vs `constitution-speaker.jpg`, first 1 s / mean | **0.883 / 0.844** (192/192 faces; S4 s1166: 0.911 / 0.896) |
| Re-entry: the same vs the edited still | 0.900 / 0.866 |
| Head's last 1 s (before the reset) vs `constitution-speaker.jpg` | 0.855 |
| Opening: median face width | 334 px |
| Saturation (mean S): head / reset / opening | 70.7 / 66.0 / **79.0** (S4 s1166: 70.4 / 64.8 / 69.3) |
| Audio: LUFS head / reset / opening (target -16 / -31 / -16) | -15.9 / **-31.0** / -16.0 (the reset after the mute, 32.05-39.58 s: -31.0) |
| Audio: level step at the reset joins (in / out) | 19.8 / 13.9 dB |
| Audio: C' length (47.58 ± 0.1 s) | **47.583 s** (1142 frames; audio 47.583 s) |
| Audio: opening narration offset (0 ms) | **0 ms**, r 1.00 against the narration's 29.25 s slice |
| Seams in the head, 1-3: jump | 0.49 / 0.65 / 1.00 (c07's own) |
| Wall minutes (whole job) | 39.4 |

How measured: on the Mac from the desktop copy of C' (cut by frame: head
0-701, turn-away 702-825, bridge 826-949, opening 950-1141) and
`reset-still.png`, except where a row names another source.
- **Faces.** YuNet 2023mar's largest face at score 0.6, SFace 2021dec
  cosine. Landing is the mean feature of the last 10 frames; re-entry and
  the head's last second are means of per-frame cosines.
- **Whisper.** `openai/whisper-base` and `whisper-small` with word
  timestamps, English, on each span raw and peak-normalised to -6 dBFS (so
  the -31 LUFS bed is heard at speech level).
- **Seams.** `dw.tasks.assess.analyze_seams` with the shot map
  192/170/170/170/124/124/192.
- **Loudness.** ffmpeg `ebur128` over 0-29.25, 29.25-39.58 and
  39.58-47.58 s. **Offset.** 10 ms RMS envelopes of C' from 39.58 s
  cross-correlated against `constitution-narration-retimed.wav` from
  29.25 s. **Saturation.** Mean HSV S (0-255) over every fourth frame.

**What the measures show.**
- **The gibberish is gone at its source.** With "finishes her sentence"
  dropped, H3 rendered the turn-away near-silent (-55.4 dBFS mean before
  any mute). The mute then holds 0-2.8 s at digital silence, and Whisper
  hears only its silence hallucination in every span. The mute is now a
  guard, not the fix.
- **The still keeps the framing, not visibly the place.** Klein's edit
  holds her identity (0.927) and the original's shot: face 355 px against
  362, its box within 4 px of the original's. Whether she stands "a few
  steps on" is for the eye: the whole frame differs from the original by
  9.9/255, and the edit is warmer (S 73.2 against 64.8).
- **The landing holds.** The bridge ends on the edited still at 0.963, with
  no cut inside it (1.51).
- **Re-entry is a step, not a cut.** The bridge-to-opening join is
  jump 0.44, look 1.03, larger than S4's 0.18 / 0.75 but far under a cut
  (S4's B was 5.4). The look step is mostly saturation: the opening runs at
  S 79.0 against the reset's 66.0, carrying the still's warmer grade. This
  is the "slight visual reset of the background" Don saw.
- **The background-sound change sits at the turn-away -> bridge join.** The
  reset bed is levelled as one unit, so the turn-away's near-silent ambience
  and the bridge's louder one (-41.6 dBFS mean, the job's warning) keep a
  6.2 dB step at 34.42 s. The loudest 0.5 s of the reset, -26.6 dBFS at
  5.0-5.5 s into it, straddles that join. The job warned that `match_levels`
  can't level inside a joined input. S7 can level the two shots apart.
- **Identity at re-entry is a little lower than S4's.** 0.883 / 0.844
  against S4's 0.911 / 0.896, measured against the original still. Against
  the edited still it is 0.900 / 0.866. Both stay above the head's last
  second (0.855).
- **Everything else meets the plan.** The reset sits at -31.0 LUFS between
  -15.9 and -16.0, C' is 47.583 s, and the narration resumes at 0 ms.

### Gate (Don's eye)

Does she land a few steps on, in the same place and light? Are the gibberish
and the moving lips gone from the reset? Is the turn one turn, with no orbit?

### Don's verdict (2026-12-11)

Watched beside S4's quiet C and walk A (no reset), both at s1166 (#1885,
2026-12-11T17:02Z; his notes, lightly cleaned up):

- "**C' (v11):** **no gibberish and no silent lip sync.** During the turn
  the **background sound changes** (a bird chirp, maybe a bell), then it
  goes back to her speaking, with a **slight visual reset of the
  background**."
- "**S4 quiet C:** the silent lip sync is shorter, and there is no
  background sound during the turn. It includes the **360° camera pan**."
- "**Walk A (no reset):** the same as in earlier no-reset takes. The walk
  and the background are good. By the end she is smooth-skinned, though not
  totally degraded."

Don did not say pass or fail in so many words, and his notes name no
blocker in C'.

**The gate answered.** This is the session's reading, not Don's wording,
with what the measures add:
1. **She lands in the same place and light,** with a slight background
   reset at re-entry. The measures put it at look 1.03 at the join, mostly
   the still's warmer grade (S +13 at re-entry).
2. **The gibberish and the silent lips are gone** (Q22). The prompt change
   alone made the turn-away near-silent, and the mute keeps 0-2.8 s at
   digital silence.
3. **One turn, no orbit, at this seed.** S4's 360° move did not recur. One
   seed can't rule it out (plan v11, *Risks*).

**Carried to S7.**
- **The ambience step.** Level the turn-away and the bridge apart, so the
  6.2 dB step at their join (the "bird chirp, maybe a bell") goes. A bell
  is not in the soundscape prompt; birdsong is.
- **The still's grade.** The edited still runs warmer than the original
  (S 73.2 against 64.8), and the opening carries it. Matching the edit's
  colour to the chain's last frame is a candidate, measured at the join.
