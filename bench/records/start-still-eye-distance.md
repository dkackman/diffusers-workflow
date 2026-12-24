# Does eye distance in a start still predict a broken face? (#2187, stage #2196)

Existing clips on lem only, 2026-12-24: no render was queued and no engine, catalog or skill changed. The script is
`bench/eye_distance.py`. The data is `start-still-eye-distance.json` next to this file: every still, face, job, grade and
measurement. Faces were graded by eye by claude-opus-5-6.

## Result: too few broken faces, for both models

| Model | Result | Stills | Broken stills | Needed |
|---|---|---|---|---|
| H3 | `too few` | 38 | 1 | 5, from 2 productions |
| LTX-2.5 | `too few` | 1 | 1 | 5, from 2 productions |

There is no suggested limit for either model. This doesn't show that eye distance is harmless, only that these clips can't
tell. The result stays `too few` without the turbo-plus-int4 clips and without drawn faces.

**Both broken faces have a visible cause other than size:**

- **LTX-2.5, S01, job `7b0ffc473b34`** (67.9 px between the eyes): the job kept the template's default prompt about a
  marmot, and the woman turns into one. Another take of the same still, with the same prompt, held.
- **H3, S41 face 1, job `1058aea82974`** (23.6 px): the face melts for about five frames while a raised hand in front of it
  dissolves, as the clip jumps back to its end picture. It is whole again afterwards, so this is a borderline call. The same
  face held in the other 5 takes of that still.

## How small a face has held on H3

Sizes are in pixels at render size. These are single clips that held, not a safe minimum.

| | Eye distance | Face width | Where |
|---|---|---|---|
| Smallest held | 19.4 | 64.7 | S41 face 3: drawn, turned, held in 6 of 6 takes |
| Smallest held, photographic | 19.5 | 74.2 | S26 left: turned, 30 steps, int8 |
| Smallest held, facing the camera | 26.6 | 59.0 | S12: 5 steps, turbo + int4 |
| Smallest in a take that was kept | 28.1 | 73.3 | S06: turned, 12 steps, int8 |
| Smallest kept, facing the camera | 36.7 | 86.1 | S04: 12 steps, int8 |

The narrowest face of all, S02 left (23.1 px between the eyes, face 55.5 px), was `soft`, with a microphone over its mouth.

**The case that prompted the question didn't break.** Bake-short shot 12 was re-rendered after its still was remade with a
larger face. Its first version (S08, 62.0 px) and its second (S09, 82.1 px) are both graded `held`.

## Method

1. **Clips:** every H3 and LTX-2.5 clip found on lem that was made from a start picture with a human face in it. The rest are
   listed under "Left out". Jobs that rendered identical pictures count as one clip.
2. **Grades:** each face was looked at in evenly spaced frames, its two fastest-moving frames and its two blurriest, at
   native size. `held` is the same face throughout; `soft` is blurred but intact; `broke` means features melt or turn into
   someone else. The [grades](https://github.com/dkackman/diffusers-workflow/issues/2196#issuecomment-8038462374) were posted
   before the detector ran on any still, and this record uses them unchanged.
3. **Sizes:** dw's own YuNet detector (`opencv/face_detection_yunet`, revision `3cc26e7f`) on the CPU. Both pipelines
   **stretch** a start picture to the render size, so eye distance is `hypot(dx*W/w, dy*H/h)`. This was read in the
   diffusers installed on lem (0.44.0.dev0); H3 crops only an end picture.
4. **Turned heads** are marked, because turning shortens the eye distance but not the face.
5. **Gate:** counted in stills, and a still broke if any take of it did. With at least 5 broken stills from 2 productions, a
   limit would pass if it flagged two thirds of the broken stills and at most 10% of the kept ones. A production is one piece
   of work, not one workspace: its re-runs and copies in other workspaces count under it (`constitution-walk-2` and `-3` are
   `constitution-walk`).

**Check by eye.** Four eye distances were estimated from the pictures before the detector ran:

| Still | By eye | Measured |
|---|---|---|
| S02 left | 27 | 23.1 |
| S04 | 37 | 36.7 |
| S10 | 181 | 167.8 |
| S16 | 135 | 134.9 |

## What limits this

- **Deleted takes are missing.** 46 more renders on lem had a start picture but no video left: 21 LTX-2.5 and 7 H3 in
  `default`, 17 H3 in `bench`, 1 H3 in `constitution-walk`. Broken takes are the likeliest to have been deleted.
- **Few productions and few people.** The H3 clips come from 9 productions (13 workspaces), several sharing one speaker. LTX-2.5 has one still.
- **Fewer different pictures than stills.** S10, S21 and S22 are one file, counted once: 41 listed stills are 38 for H3 and 1
  for LTX-2.5. S16 and S17 are near-copies, and so are S23, S24 and S25;
  those still count separately. S10 has the same face and framing as those three over a different background.
- **Small faces and weak settings overlap.** Most H3 faces under 30 px are 960x544 clips at 5 steps with turbo + int4.
- **The size is the still's.** A camera move changes the size of the face later in the clip.
- **The stretch distorts some faces.** S01, S13, S14 and S39 were rendered at a different aspect ratio from their still.

## When to reopen

At 5 broken stills for one model, from at least 2 productions. Keeping broken takes instead of deleting them is what would
get there.

## Reproduce

```bash
python bench/eye_distance.py report bench/records/start-still-eye-distance.json
# from the pictures: DIR is a copy of lem's media root; YuNet must be in the HF cache or it is fetched
python bench/eye_distance.py measure bench/records/start-still-eye-distance.json --root DIR --out measured.json
```

## Gate

| Model | Clips counted | Stills | Broken stills | Productions | Result | Limits |
|---|---|---|---|---|---|---|
| H3 | all | 38 | 1 | 1 | too few |  |
| H3 | without turbo + int4 | 30 | 0 | 0 | too few |  |
| H3 | without drawn faces | 34 | 0 | 0 | too few |  |
| LTX | all | 1 | 1 | 1 | too few |  |
| LTX | without turbo + int4 | 1 | 1 | 1 | too few |  |
| LTX | without drawn faces | 0 | 0 | 0 | too few |  |

## Sizes and grades per face

"Kept" marks a still with a take used in a final cut or noted as a keeper.

| Still | Face | Model | Render | Eye px | Face px | Score | Turned | Held | Soft | Broke | Kept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S01 | only | LTX | 768x768 | 67.9 | 151.7 | 0.933 |  | 1 |  | 1 |  |
| S02 | left | H3 | 960x544 | 23.1 | 55.5 | 0.916 |  |  | 1 |  |  |
| S02 | right | H3 | 960x544 | 27.3 | 59.9 | 0.917 |  | 1 |  |  |  |
| S03 | only | H3 | 960x544 | 41.5 | 93.3 | 0.947 |  | 1 |  |  |  |
| S03 | only | H3 | 1344x768 | 58.2 | 130.6 | 0.947 |  | 1 |  |  | yes |
| S04 | only | H3 | 1344x768 | 36.7 | 86.1 | 0.944 |  | 1 |  |  | yes |
| S05 | only | H3 | 1344x768 | 82.9 | 209.9 | 0.896 | yes | 1 |  |  | yes |
| S06 | only | H3 | 1344x768 | 28.1 | 73.3 | 0.938 | yes | 1 |  |  | yes |
| S07 | only | H3 | 1344x768 | 88.6 | 185.8 | 0.907 |  | 1 |  |  | yes |
| S08 | only | H3 | 1344x768 | 62.0 | 136.1 | 0.944 |  | 1 |  |  | yes |
| S09 | only | H3 | 1344x768 | 82.1 | 188.5 | 0.918 |  | 2 |  |  | yes |
| S10 | only | H3 | 1344x768 | 167.8 | 362.0 | 0.912 |  | 2 |  |  |  |
| S11 | only | H3 | 960x544 | 55.0 | 110.2 | 0.952 |  | 1 |  |  |  |
| S12 | only | H3 | 960x544 | 26.6 | 59.0 | 0.936 |  | 1 |  |  |  |
| S13 | left | H3 | 960x544 | 23.6 | 84.6 | 0.901 | yes | 1 |  |  |  |
| S13 | right | H3 | 960x544 | 46.1 | 115.2 | 0.864 | yes | 1 |  |  |  |
| S14 | left | H3 | 960x544 | 33.3 | 106.9 | 0.905 | yes | 1 |  |  |  |
| S14 | right | H3 | 960x544 | 44.4 | 115.7 | 0.896 | yes | 1 |  |  |  |
| S15 | only | H3 | 1344x768 | 152.6 | 306.9 | 0.92 |  | 1 |  |  | yes |
| S16 | only | H3 | 1344x768 | 134.9 | 281.6 | 0.924 |  | 1 |  |  | yes |
| S17 | only | H3 | 1344x768 | 134.7 | 281.0 | 0.923 |  | 1 |  |  |  |
| S18 | only | H3 | 1344x768 | 105.6 | 224.5 | 0.937 |  | 1 |  |  |  |
| S19 | only | H3 | 960x544 | 58.2 | 124.5 | 0.94 |  | 1 |  |  |  |
| S19 | only | H3 | 1344x768 | 81.4 | 174.3 | 0.94 |  | 1 |  |  |  |
| S20 | only | H3 | 1344x768 | 115.1 | 240.5 | 0.93 |  | 12 |  |  | yes |
| S21 | only | H3 | 1344x768 | 167.8 | 362.0 | 0.912 |  | 10 |  |  | yes |
| S22 | only | H3 | 1344x768 | 167.8 | 362.0 | 0.912 |  | 3 |  |  |  |
| S23 | only | H3 | 1344x768 | 167.6 | 362.1 | 0.912 |  | 1 |  |  |  |
| S24 | only | H3 | 1344x768 | 167.6 | 362.1 | 0.912 |  | 2 |  |  |  |
| S25 | only | H3 | 1344x768 | 167.6 | 362.2 | 0.912 |  | 2 |  |  |  |
| S26 | left | H3 | 1344x768 | 19.5 | 74.2 | 0.924 | yes | 1 |  |  |  |
| S26 | right | H3 | 1344x768 | 31.8 | 99.3 | 0.938 | yes | 1 |  |  |  |
| S27 | only | H3 | 1344x768 | 97.9 | 202.2 | 0.874 |  | 2 |  |  | yes |
| S28 | only | H3 | 1344x768 | 110.5 | 229.9 | 0.841 |  | 1 |  |  | yes |
| S29 | only | H3 | 1344x768 | 105.5 | 178.3 | 0.801 |  | 4 |  |  | yes |
| S30 | only | H3 | 1344x768 | 127.8 | 249.7 | 0.717 |  | 1 |  |  | yes |
| S31 | only | H3 | 1344x768 | 128.1 | 255.3 | 0.684 |  | 1 |  |  | yes |
| S32 | only | H3 | 1344x768 | 127.4 | 250.0 | 0.657 |  | 1 |  |  | yes |
| S33 | only | H3 | 1344x768 | 126.3 | 251.6 | 0.689 |  | 1 |  |  | yes |
| S34 | only | H3 | 1344x768 | 112.5 | 222.6 | 0.824 |  | 1 |  |  | yes |
| S35 | only | H3 | 1344x768 | 119.3 | 236.4 | 0.803 |  | 1 |  |  | yes |
| S36 | only | H3 | 1344x768 | 266.9 | 524.9 | 0.677 |  | 1 |  |  | yes |
| S37 | only | H3 | 1344x768 | 104.5 | 216.7 | 0.735 |  | 1 |  |  | yes |
| S38 | only | H3 | 1344x768 | 89.1 | 202.9 | 0.901 |  | 1 |  |  | yes |
| S39 | only | H3 | 960x544 | 62.8 | 137.2 | 0.947 |  | 3 | 1 |  |  |
| S40 | left | H3 | 960x544 | 69.7 | 156.0 | 0.919 |  | 4 |  |  |  |
| S40 | right | H3 | 960x544 | 56.2 | 115.6 | 0.932 |  | 3 | 1 |  |  |
| S41 | 1 | H3 | 960x544 | 23.6 | 74.8 | 0.885 | yes | 5 |  | 1 |  |
| S41 | 2 | H3 | 960x544 | 38.7 | 93.7 | 0.926 | yes | 5 | 1 |  |  |
| S41 | 3 | H3 | 960x544 | 19.4 | 64.7 | 0.862 | yes | 6 |  |  |  |
| S41 | 4 | H3 | 960x544 | 37.4 | 100.3 | 0.898 | yes | 6 |  |  |  |
| S41 | 5 | H3 | 960x544 | 27.9 | 75.4 | 0.907 | yes | 5 | 1 |  |  |

## Stills

Paths are relative to the media root on lem.

| Still | File | sha256 starts |
|---|---|---|
| S01 | `common/assets/cast/estela.jpg` | `cf3588b447` |
| S02 | `assets/h3-keyframe-audio-two-shot.jpg` | `42a34dac76` |
| S03 | `bake-short/assets/boards/06.png` | `6cdcfb3ae6` |
| S04 | `bake-short/assets/boards/01.png` | `5d7c7c2a91` |
| S05 | `bake-short/assets/boards/04.png` | `f9318f2b13` |
| S06 | `bake-short/assets/boards/09.png` | `e75ce5f42d` |
| S07 | `bake-short/assets/boards/11.png` | `5964c64f43` |
| S08 | `bake-short/assets/boards/12.png` | `7b4c77754b` |
| S09 | `bake-short/assets/boards/12-v3.png` | `184034db15` |
| S10 | `bench/assets/bench/constitution-speaker.jpg` | `e7f3c8768d` |
| S11 | `bench/assets/bench/static-stripes.jpg` | `69e31c90fd` |
| S12 | `bench/assets/bench/walker.png` | `bf94c05a8b` |
| S13 | `bench/outputs/bench/h3-image-to-h3/20261117-003210-d314f740/intermediate/BenchH3ImageToH3-h3_image_still.0-0.0.png` | `73e6207287` |
| S14 | `bench/outputs/bench/h3-image-to-h3/20261117-003210-d314f740/intermediate/BenchH3ImageToH3-klein_still.1-0.0.jpg` | `e0935e652f` |
| S15 | `bench/assets/speaker.jpg` | `1a19ae0dc6` |
| S16 | `bench/assets/gettysburg/speaker-angle-b.jpg` | `47fc383e5c` |
| S17 | `bench/outputs/BenchCutProbeStills/20261116-160341-815995d8/final/arm-s-still-0.0.png` | `ad33ffdb16` |
| S18 | `bench/outputs/templates/flux3/image-edit/20261116-160404-0035fcca/final/Flux3KleinImageEdit-edit.1-0.0.jpg` | `872787ee70` |
| S19 | `constitution-walk/assets/uploads/cast/narrator_mcu.png` | `54379aed06` |
| S20 | `constitution-walk-2/outputs/templates/flux3/upsample-then-generate/20261108-001138-916a526c/final/Flux3KleinUpsampleThenGenerate-text_to_image.1-0.0.jpg` | `5e5c6eee4c` |
| S21 | `constitution-walk-2/outputs/templates/flux3/image-edit/20261108-011458-22568496/final/Flux3KleinImageEdit-edit.1-0.0.jpg` | `e7f3c8768d` |
| S22 | `constitution-walk-3/assets/bench/constitution-speaker.jpg` | `e7f3c8768d` |
| S23 | `constitution-walk-3/assets/uploads/bench/keyframes-v3/kf00.jpg` | `794b83859a` |
| S24 | `constitution-walk-3/assets/uploads/bench/keyframes-v4/kf00.jpg` | `4652086269` |
| S25 | `constitution-walk-3/assets/uploads/bench/keyframes-v2/kf00.jpg` | `fe29f1d16d` |
| S26 | `h3-quality/assets/uploads/q1_first_frame.png` | `b253f1221f` |
| S27 | `notes-short/assets/boards/02-western.png` | `1801ff25bb` |
| S28 | `notes-short/assets/boards/04-musical.png` | `ca71128e5e` |
| S29 | `notes-short/assets/boards/01-noir.png` | `657b3a335e` |
| S30 | `notes-short/assets/boards/03-space.png` | `082761cd5b` |
| S31 | `notes-short/assets/boards/05-medieval.png` | `0fa87a881b` |
| S32 | `notes-short/assets/boards/06-underwater.png` | `0035209d15` |
| S33 | `notes-short/assets/boards/07-blizzard.png` | `5f15e8a83a` |
| S34 | `notes-short/assets/boards/08-hat.png` | `0508786460` |
| S35 | `notes-short/assets/boards/09a-bigger-hat.png` | `74e8910192` |
| S36 | `notes-short/assets/boards/09b-closeup.png` | `f0ff94fa84` |
| S37 | `notes-short/assets/boards/10-desk.png` | `baadf92248` |
| S38 | `notes-short/assets/boards/11-director-western.png` | `6989e6249a` |
| S39 | `common/assets/qa-cast/hal-portrait.jpg` | `a2d3412991` |
| S40 | `russian-anthem/assets/uploads/cast/cast_16x9.png` | `da32566d21` |
| S41 | `soviet-anthem/assets/uploads/cast/cast_16x9.png` | `dbdf9d1947` |

## Clips

One row per face. Several jobs in a row rendered identical pictures.

| Still | Face | Model | Render | Jobs | Production | Steps | Weights | Grade | Note |
|---|---|---|---|---|---|---|---|---|---|
| S01 | only | LTX | 768x768 | d400f44410f7 | default | 8 (distilled) | uint4+int8 | held | drawn; camera pushes in; from about f119 only eyes and hair are in frame. Same marmot prompt as 7b0ffc473b34 |
| S01 | only | LTX | 768x768 | 7b0ffc473b34 | default | 8 (distilled) | uint4+int8 | broke | drawn; grows whiskers and a muzzle (f133), then a top hat (f267 on). The prompt is the template's default, about a marmot |
| S02 | left | H3 | 960x544 | d8afb9f2d9e1 | default | 5 | int4+int8 + turbo | soft | smeared, microphone over the mouth |
| S02 | right | H3 | 960x544 | d8afb9f2d9e1 | default | 5 | int4+int8 + turbo | held |  |
| S03 | only | H3 | 960x544 | 5ed6d81ecdcd | bake-short | 12 | int4+int8 | held |  |
| S03 | only | H3 | 1344x768 | 12ffe377af62 | bake-short | 12 | int8 | held |  |
| S04 | only | H3 | 1344x768 | 7d0a9e0305fa | bake-short | 12 | int8 | held |  |
| S05 | only | H3 | 1344x768 | 909c2d3b8b4f | bake-short | 12 | int8 | held |  |
| S06 | only | H3 | 1344x768 | 72d8ac7c9977 | bake-short | 12 | int8 | held |  |
| S07 | only | H3 | 1344x768 | 30e737ca2d61 | bake-short | 12 | int8 | held |  |
| S08 | only | H3 | 1344x768 | 799dae084f08 | bake-short | 12 | int8 | held |  |
| S09 | only | H3 | 1344x768 | a2486cb571f2 | bake-short | 12 | int8 | held |  |
| S09 | only | H3 | 1344x768 | 44cf760c9d49 | bake-short | 12 | int8 | held |  |
| S10 | only | H3 | 1344x768 | f835a2292345, 2817a04202ae, 29923da18475 | bench | 20 | int8 | held |  |
| S10 | only | H3 | 1344x768 | 66fe19b2e526, da4a93845ba9, aed61997052a, dd3e9db5f675, 782ceef4f82e, ccb20cd03ffa, d5584b91816d, b800065fb772 | constitution-walk | 20 | int8 | held |  |
| S11 | only | H3 | 960x544 | 25dd49a20bfd | bench | 5 | int4+int8 + turbo | held |  |
| S12 | only | H3 | 960x544 | 884e612b08c4, bccda1c9c1eb | bench | 5 | int4+int8 + turbo | held | features drift slightly as the head turns |
| S13 | left | H3 | 960x544 | e281147c8f7f | bench | 5 | int4+int8 + turbo | held | drawn |
| S13 | right | H3 | 960x544 | e281147c8f7f | bench | 5 | int4+int8 + turbo | held | drawn |
| S14 | left | H3 | 960x544 | ba62ab6bf574 | bench | 5 | int4+int8 + turbo | held | drawn |
| S14 | right | H3 | 960x544 | ba62ab6bf574 | bench | 5 | int4+int8 + turbo | held | drawn |
| S15 | only | H3 | 1344x768 | 48c68b1e1c72 | constitution-walk | 20 | int8 | held |  |
| S16 | only | H3 | 1344x768 | 50b48953037f | constitution-walk | 20 | int8 | held |  |
| S17 | only | H3 | 1344x768 | 88dc63d36f81 | bench | 20 | int8 | held |  |
| S18 | only | H3 | 1344x768 | 094d3eee5576 | bench | 20 | int8 | held |  |
| S19 | only | H3 | 960x544 | 1414413d9b14 | constitution-walk | 20 | int8 | held |  |
| S19 | only | H3 | 1344x768 | ac04f6fd9dcd | constitution-walk | 20 | int8 | held |  |
| S20 | only | H3 | 1344x768 | 9999e5086a23, 24a42ddc02bd | constitution-walk | 20 | int8 | held |  |
| S20 | only | H3 | 1344x768 | 89c9aac8eb5d | constitution-walk | 20 | int8 | held |  |
| S20 | only | H3 | 1344x768 | 78ea8f101076 | constitution-walk | 20 | int8 | held |  |
| S20 | only | H3 | 1344x768 | d28655356d41 | constitution-walk | 20 | int8 | held |  |
| S20 | only | H3 | 1344x768 | 2c84d9fd6e6c | constitution-walk | 20 | int8 | held |  |
| S20 | only | H3 | 1344x768 | 11efd140f0f8 | constitution-walk | 20 | int8 | held |  |
| S20 | only | H3 | 1344x768 | a86fa8b2a391 | constitution-walk | 20 | int8 | held |  |
| S20 | only | H3 | 1344x768 | 11ab5c2dadff | constitution-walk | 20 | int8 | held |  |
| S20 | only | H3 | 1344x768 | d0a58f550366 | constitution-walk | 20 | int8 | held |  |
| S20 | only | H3 | 1344x768 | 0b7797d861f2 | constitution-walk | 20 | int8 | held |  |
| S20 | only | H3 | 1344x768 | e1419d43c733 | constitution-walk | 20 | int8 | held |  |
| S20 | only | H3 | 1344x768 | 84804f95604b | constitution-walk | 20 | int8 | held |  |
| S21 | only | H3 | 1344x768 | 7f2242982525 | constitution-walk | 20 | int8 | held |  |
| S21 | only | H3 | 1344x768 | 1db1e0bb48a2 | constitution-walk | 20 | int8 | held |  |
| S21 | only | H3 | 1344x768 | 941a2fa52b85 | constitution-walk | 20 | int8 | held |  |
| S21 | only | H3 | 1344x768 | ab55a6083218 | constitution-walk | 20 | int8 | held |  |
| S21 | only | H3 | 1344x768 | 079bc616510f | constitution-walk | 20 | int8 | held |  |
| S21 | only | H3 | 1344x768 | d8a8f960cc2f | constitution-walk | 20 | int8 | held |  |
| S21 | only | H3 | 1344x768 | 11fa774371e3 | constitution-walk | 20 | int8 | held |  |
| S21 | only | H3 | 1344x768 | cacfa11b2ce2 | constitution-walk | 20 | int8 | held |  |
| S21 | only | H3 | 1344x768 | 64da541f5868 | constitution-walk | 20 | int8 | held |  |
| S21 | only | H3 | 1344x768 | 570c5ca4e6ce | constitution-walk | 20 | int8 | held |  |
| S22 | only | H3 | 1344x768 | 576bad7a2138, 7f52bc5b09b6 | constitution-walk | 20 | int8 | held |  |
| S22 | only | H3 | 1344x768 | db33868da007, af390360c19b | constitution-walk | 20 | int8 | held |  |
| S22 | only | H3 | 1344x768 | 64a392dcebe1 | constitution-walk | 20 | int8 | held |  |
| S23 | only | H3 | 1344x768 | f2775de46a93, 7f9f6f106524 | constitution-walk | 20 | int8 | held |  |
| S24 | only | H3 | 1344x768 | ddbac3a46144 | constitution-walk | 20 | int8 | held |  |
| S24 | only | H3 | 1344x768 | 3147f5720689 | constitution-walk | 20 | int8 | held |  |
| S25 | only | H3 | 1344x768 | 514b463a855f | constitution-walk | 20 | int8 | held |  |
| S25 | only | H3 | 1344x768 | e7917ab0cab4 | constitution-walk | 20 | int8 | held |  |
| S26 | left | H3 | 1344x768 | 647e604bbce5 | h3-quality | 30 | int8 + people LoRA | held |  |
| S26 | right | H3 | 1344x768 | 647e604bbce5 | h3-quality | 30 | int8 + people LoRA | held |  |
| S27 | only | H3 | 1344x768 | cccd0d55b81c | notes-short | 12 | int8 | held |  |
| S27 | only | H3 | 1344x768 | 15485e3eb825 | notes-short | 12 | int8 | held |  |
| S28 | only | H3 | 1344x768 | 71aa8c211197 | notes-short | 12 | int8 | held |  |
| S29 | only | H3 | 1344x768 | 3a5105d8d969 | notes-short | 12 | int8 | held |  |
| S29 | only | H3 | 1344x768 | 8576934c5469 | notes-short | 12 | int8 | held |  |
| S29 | only | H3 | 1344x768 | 1095f274dba2 | notes-short | 12 | int8 | held |  |
| S29 | only | H3 | 1344x768 | 0280e3b62df8 | notes-short | 12 | int8 | held |  |
| S30 | only | H3 | 1344x768 | 81f4786e8f63 | notes-short | 12 | int8 | held |  |
| S31 | only | H3 | 1344x768 | 77c3b67e1d03 | notes-short | 12 | int8 | held |  |
| S32 | only | H3 | 1344x768 | 9d5cb624d985 | notes-short | 12 | int8 | held |  |
| S33 | only | H3 | 1344x768 | 1beb06ae6e94 | notes-short | 12 | int8 | held |  |
| S34 | only | H3 | 1344x768 | 8be8f6f0abc5 | notes-short | 12 | int8 | held |  |
| S35 | only | H3 | 1344x768 | b7e45347f397 | notes-short | 12 | int8 | held | fur wipes across the lens near f124; same face after |
| S36 | only | H3 | 1344x768 | 0ea3d9576686 | notes-short | 12 | int8 | held |  |
| S37 | only | H3 | 1344x768 | 6a0ebe1eea6c | notes-short | 12 | int8 | held |  |
| S38 | only | H3 | 1344x768 | 6dbc19ced4ff | notes-short | 12 | int8 | held |  |
| S39 | only | H3 | 960x544 | e279f659588a | regression-model-specific | 5 | int4+int8 + turbo | held |  |
| S39 | only | H3 | 960x544 | ee3530781950 | regression-model-specific | 5 | int4+int8 + turbo | soft | mouth smears between shapes, f83-f88 |
| S39 | only | H3 | 960x544 | d4cc74f471f3 | regression-model-specific | 5 | int4+int8 + turbo | held |  |
| S39 | only | H3 | 960x544 | 6e8d688185fd | regression-model-specific | 5 | int4+int8 + turbo | held |  |
| S40 | left | H3 | 960x544 | 68c0957c4571 | russian-anthem | 5 | int4+int8 + turbo | held | drawn |
| S40 | right | H3 | 960x544 | 68c0957c4571 | russian-anthem | 5 | int4+int8 + turbo | held | drawn |
| S40 | left | H3 | 960x544 | c74be6d05962 | russian-anthem | 5 | int4+int8 + turbo | held | drawn |
| S40 | right | H3 | 960x544 | c74be6d05962 | russian-anthem | 5 | int4+int8 + turbo | soft | drawn; mouth all but vanishes at f146-f149, then returns |
| S40 | left | H3 | 960x544 | 5290de9cac73 | russian-anthem | 5 | int4+int8 + turbo | held | drawn |
| S40 | right | H3 | 960x544 | 5290de9cac73 | russian-anthem | 5 | int4+int8 + turbo | held | drawn |
| S40 | left | H3 | 960x544 | 40329f99a5b5 | russian-anthem | 5 | int4+int8 + turbo | held | drawn |
| S40 | right | H3 | 960x544 | 40329f99a5b5 | russian-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 1 | H3 | 960x544 | 1c645f464ceb | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 2 | H3 | 960x544 | 1c645f464ceb | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 3 | H3 | 960x544 | 1c645f464ceb | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 4 | H3 | 960x544 | 1c645f464ceb | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 5 | H3 | 960x544 | 1c645f464ceb | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 1 | H3 | 960x544 | 35e2686522fd | soviet-anthem | 5 | int4+int8 + turbo | held | drawn; bows out of view and back |
| S41 | 2 | H3 | 960x544 | 35e2686522fd | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 3 | H3 | 960x544 | 35e2686522fd | soviet-anthem | 5 | int4+int8 + turbo | held | drawn; bows out of view and back |
| S41 | 4 | H3 | 960x544 | 35e2686522fd | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 5 | H3 | 960x544 | 35e2686522fd | soviet-anthem | 5 | int4+int8 + turbo | held | drawn; bows out of view and back |
| S41 | 1 | H3 | 960x544 | 1058aea82974 | soviet-anthem | 5 | int4+int8 + turbo | broke | drawn; behind a raised hand to f102, then melts at f104-f108 as the hand dissolves; whole again from f110 |
| S41 | 2 | H3 | 960x544 | 1058aea82974 | soviet-anthem | 5 | int4+int8 + turbo | soft | drawn; ghosted at f104 as the clip jumps back to its end picture |
| S41 | 3 | H3 | 960x544 | 1058aea82974 | soviet-anthem | 5 | int4+int8 + turbo | held | drawn; ghosting at f104 passes beside it |
| S41 | 4 | H3 | 960x544 | 1058aea82974 | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 5 | H3 | 960x544 | 1058aea82974 | soviet-anthem | 5 | int4+int8 + turbo | soft | drawn; ghosted at f104 as the clip jumps back to its end picture |
| S41 | 1 | H3 | 960x544 | 36a623472e2b | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 2 | H3 | 960x544 | 36a623472e2b | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 3 | H3 | 960x544 | 36a623472e2b | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 4 | H3 | 960x544 | 36a623472e2b | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 5 | H3 | 960x544 | 36a623472e2b | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 1 | H3 | 960x544 | c6adbe315f2d | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 2 | H3 | 960x544 | c6adbe315f2d | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 3 | H3 | 960x544 | c6adbe315f2d | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 4 | H3 | 960x544 | c6adbe315f2d | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 5 | H3 | 960x544 | c6adbe315f2d | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 1 | H3 | 960x544 | 332be4d79621 | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 2 | H3 | 960x544 | 332be4d79621 | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 3 | H3 | 960x544 | 332be4d79621 | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 4 | H3 | 960x544 | 332be4d79621 | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |
| S41 | 5 | H3 | 960x544 | 332be4d79621 | soviet-anthem | 5 | int4+int8 + turbo | held | drawn |

## Left out

| Reason | Jobs |
|---|---|
| No human face: glass octopus creature | 77971eefcccf, 78c74bd16700, 959c1821d7ee, e58c3e411c45, 685db11437e5, ec3d94804374, a215e574e1a7, 370c61760e05, 6b1d97bb30ab, 0a2616745fb8, 6bf2c404eee4, 774f4e44fe75, d5ec6eadb81c, 60148e0df482, dabd85f4630d, dfdee143408f, ee1bbf7cd4cd, 840b87160672, 1a4bd566c53e, 16e7e0ff708a |
| No human face: LTX-2.5 marmot | 20261109-144927-d22d56c8, c581e953fb68, 20261109-162133-88aebc83, 18efee6da17b, 8d30f620f4c9, 1a5f497b72d6, 758c26c68288, 44328e4545d8, 61843d4242c2, 5206af62a406, d7cdb3752344, 90af2866c081, a78402cffd39, 47cbcc06296c, b8ea4cd89f16, 8c7e545ffe20, f3a485c9aade, 070188275c29, 28cd0baa824e |
| No human face: boxing gloves | a981bd67f476 |
| No human face: LTX-2.5 cartoon bird, first and last frame | 42fa36b9fbaf |
| No human face: creature; also a repair segment | ed74b8209df7 |
| No human face: squirrels | 78c3a058e31f |
| No human face: hands, oven or food only | 5c40542ba05e, 2be44ad3881b, ba10c84541b0, e4d169d842fc, 2177e60fd743, c3ca17f9765b |
| No human face: astronauts with mirrored visors | 372b4229b0a1, 932c2add5238, 305f70b310b9 |
| No human face: LTX-2.5 spiders | 7293556b2864, 22e2fd16218a, e75417d546cc, 7cd10d23bfcc |
| Repair segment starting from a cut keyframe, face behind a visor | dc2bf57f67a6 |
| Face leaves the clip by frame 16 (cuts to a glass orb) | 8a669d31258e |
| Voice-only take | 8d850b7b02f0, e29dab9f488b, b8db58f07ad3 |
| Chained segment after the first (44 segments; run ids, not job ids) | 20261028-121758-d87e55e0, 20261101-235953-0dda6738, 20261102-013010-49dbeb8e, 20261102-015325-b55694b2, 20261102-021531-859d721b, 20261102-024550-331ab19a, 20261113-133717-e69e518e, 20261114-181113-99c25c22, 20261114-195209-f6bdb151, 20261115-135402-3f0e83be, 20261115-153418-c68994b7, 20261115-190311-7fd38e7b, 20261115-200029-ff99d30b, 20261119-003654-fca9788e, 20261119-011109-be51bfbc, 20261119-014436-ed1d2859, 20261119-021658-05c9b3fa, 20261119-033059-82643275, 20261119-042526-08aab8e0, 20261120-111312-de6818d0, 20261120-114624-5252303f, 20261120-121710-331c39ff |
