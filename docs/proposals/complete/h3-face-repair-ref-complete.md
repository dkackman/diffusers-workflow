# H3 face repair with a cast reference (#1320)

**Status: complete.** Plan v3's two stages, the person-only paste (#2287) and
the template (#2288), were each verified by the tester on 2026-12-27. The
design record is a comment on #1320.

Design: the plan comment on #1320. This file records three probes: v1's stage
A (#1347, 2026-11-14), whose gate failed; v2's stage 1 (#2262), which asks
whether pasting back only the person fixes what failed; and v2's stage 2
(#2263), which tries that on real takes. The probe workspaces it names were
kept only while those stages were open, so they may be gone.

**Outcome: v1's gate failed (Don, 2026-11-14) and #1320 closed. It was
reopened under plan v2. In stage 1, arm D passed (Don, 2026-12-27)**: the
ref2va 0.8 redraw with only the person pasted back, masked by `matte_video`. It
may have a slight shimmer round the head. A, B and C did not pass: they shimmer
round the head. See *Don's ruling: arm D passes*. **In stage 2 (#2263), D also
passed on two real takes of Don's (Don, 2026-12-27)**; see *Don's ruling on
stage 2*. Don approved plan v3, and arm D ships as
`workflows/templates/minimax/face-repair-ref.json` (#2288); see *The shipped
template*.

## Stage 1: paste back only the person (#2262)

_Run by claude-opus-5-6 (anthropic) on lem, workspace `probe-1320-s1`, kept
until the tester has verified #2262._

v1's ref2va 0.8 redraw built a recognisable face but also redrew the room
behind it, and the round patch carried that room into the frame. Here one
redraw per take is pasted four ways:

| Arm | Paste |
|---|---|
| A | Today's `paste_face_track`, `feather` 0.3: the paste that failed in v1 |
| B | The round patch only, `feather` 1.0 |
| C | The person only, mask from `segment` (prompt "person") |
| D | The person only, mask from `matte_video` (BEN3) |

For C and D, `bench/person_mask_paste.py` masks the person in the original
crop and in the redrawn crop, joins the two, averages over 3 frames (never
across a cut or a tracking reset), grows and feathers the result, and
multiplies it by the shipped round fade (0.3). The colour match is weighted by
the same mask. A frame with an empty mask keeps the source.

**Mask settings: grow 8 px, soften 6 px (Gaussian), at the 512 px crop.**
Chosen before anything was viewed. **No retune was used.**

### Takes

| Take | Face width / frame | Source |
|---|---|---|
| Synthetic | ~17 px of 960, **~0.018** (first 10 track frames) | Job `9ec7cd04141a`, 204 s: `823039a89754`'s arguments and seed (1092) run again. Under 0.05, so no re-roll. 960x544, 124 frames, 24 fps. |
| #1097 control | ~0.087-0.094 | `known-issues`, `KnownIssuesRestorePointHD_tag/20261013-015215-a0997eba`, `shot@tag`. 1344x768, 124 frames, 24 fps. |

The synthetic take is a new render, so nothing here is compared with v1's
numbers.

### Jobs

All succeeded, about 19 min of GPU time in total. Each job's note names its
take, mode and strength.

| Take | What | Job | Wall |
|---|---|---|---|
| Synthetic | t2va 0.6, shipped `minimax/face-repair` | `7b6647b627c9` | ~110 s |
| Synthetic | ref2va 0.8 redraw, and arm A | `87d85f628dbf` | ~161 s |
| Synthetic | arm B | `73c320cffc77` | 4 s |
| Synthetic | `segment` masks, for C | `f53514da2223` | 81 s |
| Synthetic | `matte_video` masks, for D | `f6b50caa95ce` | 43 s |
| Control | t2va 0.6, shipped `minimax/face-repair` | `e88ed8d4fd24` | ~138 s |
| Control | ref2va 0.8 redraw, and arm A | `366bc9b0998b` | ~185 s |
| Control | arm B | `570aa77cbc44` | 5 s |
| Control | `segment` masks, **not used** (second person) | `89c4529378e0` | 85 s |
| Control | `track_people` masks, for C | `0c38043ed75a` | 96 s |
| Control | `matte_video` masks, for D | `7de3b2790cfb` | 40 s |

The workflows are in `bench/workflows/`: `face-ref2va-refine.json` (saved in
the workspace as `probe-1320-ref2va-face`), `face-paste-round.json`,
`person-mask-crops.json`, `person-matte-crops.json` and
`person-track-crops.json`.

The workspace also holds job `9057e83f4cd6`, a still for #2260. It is not part
of this probe.

The ref2va arm keeps v1's settings: `asset:cast/pat.jpg` as `<Picture 1>`, the
take's own sound held, the ref2v Turbo 8-step LoRA, 9 steps, shift 12/3, seed
1092, int4, crop 512, padding 1.5, gates 0.2/0.3. Two things about that:

- v1's ref2va jobs could no longer be read (their workspace is deleted), so
  the workflow was rebuilt from job `a901f1accada`. That v1 used the same
  prompt on both takes is inferred, not confirmed; it is what was run here.
- `num_frames` comes from the crops here, where `a901f1accada` fixed it at
  124. Both takes are 124 frames.

### Paste numbers

From the script, on lem's CPU. Overlap is intersection over union of the
person's outline in the original and redrawn crops.

| Take | Arm | Paste | Empty-mask frames | Outline overlap, mean / lowest | Mean change from source (0-255) |
|---|---|---|---|---|---|
| Synthetic | t2va 0.6 | - | - | - | 1.992 |
| Synthetic | A | 0.71 s | - | - | 1.528 |
| Synthetic | B | 0.49 s | - | - | 1.469 |
| Synthetic | C | 13.12 s | 0 of 124 | 0.947 / 0.923 | 1.484 |
| Synthetic | D | 12.84 s | 0 of 124 | 0.953 / 0.929 | 1.480 |
| Control | t2va 0.6 | - | - | - | 3.310 |
| Control | A | 3.77 s | - | - | 4.117 |
| Control | B | 3.44 s | - | - | 2.576 |
| Control | C (`track_people`) | 15.16 s | 0 of 124 | 0.965 / 0.864 | 2.763 |
| Control | D | 14.95 s | 0 of 124 | 0.970 / 0.869 | 2.754 |

The change from source covers the whole frame and includes re-encoding. The
t2va clips came through the server's encoder and the A-D clips measured here
through the script's, so compare A-D with each other, not with t2va.

The script's eight clips have their take's frame size, 124 frames, 24 fps, and
the take's sound byte for byte. The server-made t2va, A and B clips have the
same size, frame count, rate and sound length; the server re-encodes their
sound, so its hash differs from the source's.

### What did not go to plan

- **A second person got into the control crop.** At its left edge `segment`
  marks somebody else in the redrawn crops (seen near 0.0, 0.9 and 3.2-5.1 s).
  The plan's fallback was used: control arm C takes `person-1` from
  `track_people`, which was the right man in all 20 frames looked at. That job
  warns of 3 cuts in the original crops and 2 in the redrawn; they are jumps in
  crop size. `matte_video` marked only the man, so D needed no fallback.
- **`segment` leaves small holes** round the mouth and moustache in the
  redrawn synthetic crops, worst near 2.3 s. Joining it with the original
  crop's mask covers them.
- **The builder could not upload the script's C and D clips.** The upload was
  refused (401, it needs a token the build session was not given), so they
  were copied in by hand from `/home/harnest-agent/p1320/out` on lem before
  Don's viewing. Stage 2 will probably meet the same block.

### Builder's notes, not a verdict

From six still frames per take, head and shoulders only, not playback:

- Synthetic: the source and t2va 0.6 faces are smeared; all four ref2va arms
  show a readable face.
- A changes the rack lights beside the head on both takes, and on the control
  darkens the monitor and leaves a dark halo right of the head. C and D keep
  the source's background there. B is in between, a little hazy round the hair.
- C and D look nearly the same.
- No doubled shoulder or neck line was noticed. It is still the likeliest
  failure, because the redrawn body is not exactly where the original was, and
  stills at this size could miss it. The control's lowest overlaps (0.864 and
  0.869) are where it would be most likely.

v1's stills also looked clean before Don's viewing found the damage. These
notes don't decide the gate.

### Don's ruling: arm D passes (2026-12-27)

The gate: no visible distortion round the face, and a face clearly better than
t2va 0.6, on full-frame playback. The synthetic take decides.

| Arm | Ruling |
|---|---|
| A | **Does not pass**: shimmer round the head. |
| B | **Does not pass**: shimmer round the head. So the plan's rule that B wins a tie does not apply. |
| C | **Does not pass**: shimmer round the head. |
| D | **Passes**, the best of the four, with a possible slight shimmer round the head. |

In his words: "A B C don't pass with shimmer around the head. D is best with
maybe a slight shimmer". He made no separate remark on either take. The
builder's notes above, where C and D look nearly the same, come from stills,
which cannot show shimmer.

**What stage 2 (#2263) runs:** arm D, settings unchanged: the ref2va 0.8
redraw above, `matte_video` (BEN3) masks of the original and redrawn crops,
grow 8 px, soften 6 px, 3-frame average, round fade 0.3. The one retune the
plan allowed was not used. **Stage 2 also checks D for shimmer round the
head**, as Don asked.

This is one synthetic take and one control. It does not show that D holds on a
real distant-face take, or on a person who moves or turns much. Any mask
argument or template goes back to Don as plan v3.

All clips are in `probe-1320-s1` as `asset:1320-s1/<take>-<clip>.mp4`, for take
`synthetic` and `control`: `source`, `t2va06`, `A`, `B`, `C` and `D`.

## Stage 2: arm D on a real distant take (#2263)

_Run by claude-opus-5-6 (anthropic) on lem, workspace `probe-1320-s2`, kept
until #2263 closes. The gate was Don's, on full-frame playback: **D passed on
both takes**._

Each take was run through the shipped t2va 0.6 `minimax/face-repair` and through
arm D with stage 1's settings unchanged (listed under *What stage 2 (#2263)
runs* above). No retune was used.

### Takes

| Take | Clip | Size, frames | Face width / frame, median (range) | Tracked |
|---|---|---|---|---|
| Stars | `stars_underfoot`: faces the camera, then tips her head up | 960x544, 192 | 0.032 (0.029-0.035) | 192 of 192 |
| Dawn | `mirror_dawn`: walks across the frame in profile, looking down | 960x544, 175 | 0.018 (0.015-0.020) | 175 of 175 |

Both are shots of Don's film *The Mirror Season*, job `f62e7b3af13e`, run
`the-mirror-season/20260912-032733-1f97f302`, default workspace, MiniMax-H3 at
24 fps. The cast picture is the film's own, step `draw_her`: one full-length
768x768 image of the woman, so her face is small in it. The run directory no
longer holds its media; the files survive in lem's `exports/f62e7b3af13e/`, and
were copied byte for byte to `asset:1320-s2/` in the probe workspace.

The tracking figures come from `crop_face_track` on the CPU with stage 1's
settings (crop 512, padding 1.5, gates 0.2 / 0.3). In six crops per take the
square was on her face each time.

### How the takes were found

Every mp4 in Don's workspaces on lem was scanned on the CPU: 12 frames a clip,
with dw's own tiled YuNet detector at 0.6. The table gives the smallest median
face among clips of 124-345 frames at 24 fps with a face in at least 4 of the 12
frames. "False" means the detection was not a person's face.

| Workspace | Clips / in range | Smallest face | What it is |
|---|---|---|---|
| `exports` | 20 / 15 | 0.015 | *The Mirror Season*: the takes above |
| `field-1523-lighthouse` | 84 / 55 | 0.037 | the keeper, `shots/s05`: seen from behind |
| `shedding-skin-quartet` | 20 / 18 | 0.011 | no picture of the men, only illustrated posters |
| `bake-short` | 20 / 15 | 0.056 | June at the counter: over the 0.05 limit |
| `known-issues` | 57 / 35 | 0.054 | two faces |
| `h3-quality` | 174 / 167 | 0.055 | two faces |
| `common` | 654 / 284 | 0.058 | two faces, test cast |
| `assets` | 4 / 2 | 0.016 | a bench clip |
| `outputs` | 285 / 131 | 0.010 | false |
| `acorn-wars` | 27 / 23 | 0.019 | false (squirrels) |
| `inner-space` | 25 / 18 | 0.026 | false (sea creature) |
| `ocelot-romp` | 12 / 8 | 0.040 | animals by title, not viewed |
| `rex-fight` | 73 / 16 | 0.045 | dinosaurs by title, not viewed |
| `soviet-anthem` | 63 / 47 | 0.084 | |
| `trex-chase-cartoon` | 6 / 4 | 0.091 | |
| `russian-anthem` | 24 / 18 | 0.104 | |
| `constitution-walk`, `-2`, `-3` | 317 / 238 | 0.129 | |
| `notes-short` | 22 / 20 | 0.150 | |
| `cinderjaw` | 55 / 0 | none in range | |
| `spider-weather`, `trex-blizzard` | 20 / 15 | no face | |

Not used, after the same CPU tracking check:

- **The keeper** (`field-1523-lighthouse/assets/shots/s05.mp4`) meets the written
  limits, but no face is found in 115 of his 209 frames and the rest show a
  sliver of cheek. A face redraw could not be judged on it.
- **June** (`bake-short`, run `20261222-024538-8d87334a`) is tracked on all 124
  frames, but at 0.056 she is over the limit, and her face is already clear.
- Two other shots of *The Mirror Season*: in `the_squall` her arm covers her
  face, and in `wind_on_the_mirror` she is mostly turned away.

### Jobs

All succeeded, about 13 min of GPU time in total. Each redraw job's note names
its take, mode and strength; the notes of the two `matte_video` jobs
(`300752ede22d`, `0604a4e5f2ff`) name the take and the redraw job.

| Take | What | Job | Wall |
|---|---|---|---|
| Stars | t2va 0.6, shipped `minimax/face-repair` | `17b3cc2947c2` | ~129 s |
| Stars | ref2va 0.8 redraw, and arm A | `be9f7d1bf60b` | ~224 s |
| Stars | `matte_video` masks, for D | `300752ede22d` | ~62 s |
| Dawn | t2va 0.6, shipped `minimax/face-repair` | `398b7804aa57` | ~118 s |
| Dawn | ref2va 0.8 redraw, and arm A | `bd6e8e48f8bf` | ~204 s |
| Dawn | `matte_video` masks, for D | `0604a4e5f2ff` | ~54 s |

The workflows are stage 1's `face-ref2va-refine.json` and
`person-matte-crops.json`. **Two arguments differ from stage 1, both because
the person does:** `cast_picture` is the film's `draw_her` picture, and the
prompt describes her. Stage 1's prompt describes Pat and a spoken line. The new
ones keep its form:

- Stars: "Close-up of <Picture 1>, a weathered woman in her late thirties with a
  thick black braid over her left shoulder and an ochre-and-grey striped poncho,
  standing outdoors at night under the Milky Way, lit warmly from below by a
  lantern; she faces the camera, then slowly tips her head back and looks up into
  the stars. Her mouth stays closed. Steady camera."
- Dawn: "Close-up of <Picture 1>, a weathered woman in her late thirties with a
  thick black braid and an ochre-and-grey striped poncho, seen in profile facing
  right, outdoors at dawn against a pale blue and peach sky; she walks slowly
  from left to right with her head slightly down, looking at the ground ahead of
  her. Her mouth stays closed. The camera moves with her."

So arm D gets a prompt written for the shot, while t2va 0.6 keeps the shipped
template's generic default. Part of any difference between them may come from
that.

### Paste numbers

From the script, on lem's CPU, measured as in stage 1. The script always makes A
and B too; they failed in stage 1 and are here only for scale.

| Take | Arm | Paste | Empty-mask frames | Outline overlap, mean / lowest | Mean change from source (0-255) |
|---|---|---|---|---|---|
| Stars | t2va 0.6 | - | - | - | 1.677 |
| Stars | A | 1.32 s | - | - | 1.495 |
| Stars | B | 0.97 s | - | - | 1.365 |
| Stars | D | 21.91 s | 0 of 192 | 0.958 / 0.848 | 1.381 |
| Dawn | t2va 0.6 | - | - | - | 1.677 |
| Dawn | A | 0.97 s | - | - | 1.481 |
| Dawn | B | 0.70 s | - | - | 1.436 |
| Dawn | D | 19.61 s | 0 of 175 | 0.948 / 0.915 | 1.464 |

As in stage 1, compare A, B and D with each other and not with t2va, which went
through a different encoder. Both t2va figures really are 1.677.

Every clip has its take's frame size, frame count and 24 fps. The script's clips
carry the take's sound byte for byte; the server re-encodes the t2va clips'.

### What did not go to plan

- **The Stars mask spills onto the sky** beside her shoulder on the right of
  the picture, about 5.3-6.0 s. `matte_video` marks some sky in the original
  crop there (a fainter patch also shows by her arm near 1.1 s), and joining the
  two masks keeps it, so D takes some of the redrawn sky in that spot. The
  lowest overlap, 0.848, is at 5.83 s. The head's outline is clean in the mask
  frames looked at. The mask was not retuned.
- **The builder could not upload the clips.** `upload_asset` reads only files
  already in the server's own folders, or 4 MB sent inline, and stage 1's direct
  upload was refused without a token. They were copied in by hand from
  `/home/harnest-agent/p1320-s2/clips` on lem before Don's viewing.

### Clips

In `probe-1320-s2` as `asset:1320-s2/<take>-<clip>.mp4`, for take `stars` and
`dawn`: `source`, `t2va06` and `D`. A, B and the joined masks
(`<take>-D-mask.mp4`) were not copied in; they are only on lem, in
`/home/harnest-agent/p1320-s2/out`.

### Don's ruling on stage 2: arm D passes on both takes (2026-12-27)

The gate was stage 1's: no visible distortion round the face, and a face clearly
better than t2va 0.6.

| Take | Arm D |
|---|---|
| Stars | **Passes** |
| Dawn | **Passes** |

In his words: "d passess both". He was asked whether D's face is clearly better
than t2va 0.6, with no visible shimmer or distortion round it. He made no
separate remark on the sky beside her shoulder in Stars, which the hand-off had
pointed out as the likeliest fault.

What this does and does not show:

- D holds on two real takes of one woman, with faces at 0.032 and 0.018 of the
  frame width, one tipping her head and one walking in profile.
- Both takes are from one film, are quiet, have no speech and have one person in
  shot. Mouth sync, a second person and a busy background behind a moving head
  were not tested on a real take.
- D's prompt was written for each shot and t2va 0.6's was not (see *Jobs*), so
  how much of the gain comes from the prompt is not known.

Nothing shipped from this stage. What shipped is plan v3 on #1320; see *The
shipped template*.

## The shipped template (#2288, 2026-12-27)

`minimax/face-repair-ref` is arm D as a catalog template, with `paste_face_track`
taking both mattes (#2287). It was run twice on lem before it landed. These are
the builder's readings, not a verdict.

| Take | Job | Frames | Time | Read |
|---|---|---|---|---|
| Dawn | `9966aaf64c48` | 175 | 262.7 s, cold | size, frame count, rate and sound kept; background matches the source |
| A made-up speaking take, face 0.018 of the width | `5719d592b8dc` | 124 | 204.8 s | a collapsed face became one like the cast picture; the mouth opens and closes; peak 17230 MiB on the card |

No real speaking take with one face under 0.05 of the width was found: the scan
under *How the takes were found* covered every workspace, and what fitted was
quiet. So the speaking take was generated. `measure_lip_sync` on the crops
(`a5fa08e7370a`) gave a correlation of 0.28 at a lag of -0.042 s after the
redraw, against 0.30 at 0 before it. Nobody has judged the sync by eye and ear.

## v1, stage A probe: ref2va 0.8 / 0.9 vs t2va 0.6 (2026-11-14)

_Run by claude-opus-5-5 (anthropic) on lem, workspace `probe-1320`._

**Server:** lem was running a hand-started server on `595cee1f` (0.20.0 code,
reporting 0.20.0-alpha.1) when these jobs ran (see #1334), not the `develop`
deploy.

**Probe workflow:** `probe-1320-ref2va-face` (saved in `probe-1320`). This is
`templates/minimax/face-repair`'s crop, refine and paste chain with:
- `"workflow": "ref2va"`;
- `references: [{from_file: variable:cast_picture}]` with `asset:cast/pat.jpg`
  as `<Picture 1>`;
- the ref2v turbo 8-step LoRA, 9 steps, `video_shift` 12;
- two refine arms in one job: `refine80` / `pasted80` at `refine_strength` 0.8,
  and `refine90` / `pasted90` at 0.9.

Common settings: seed 1092, gate 0.2/0.3, crop 512, padding 1.5, feather 0.3,
int4 weights, sparse attention.

### Takes

| Take | Face width / frame | Source |
|---|---|---|
| Synthetic | ~22 px of 960, **~0.023** | Job `823039a89754`: `reference-to-video` extreme wide shot of Pat in a computer room, 124 frames, 437.7 s. No take of Don's under 0.05 was found, so this was made under the plan's Q5 default. |
| #1097 control | ~0.087 | `KnownIssuesRestorePointHD_tag/20261013-015215-a0997eba/intermediate/KnownIssuesRestorePointHD_tag-shot@tag.0-0.0.mp4` |

### Arms

The `refine_strength` column is the strength each refine pass ran at.

| Take | Arm | Job | Wall | Refine pass (load / encode / denoise / decode, s) | Face SSIM, crop vs crops | Face SSIM, pasted vs source |
|---|---|---|---|---|---|---|
| Synthetic | t2va 0.6 (shipped) | `dc591186acc3` | 118.7 s (job) | 4.5 / 34.3 / 41.4 / 13.5 | 0.882 (26.7 dB) | 0.889 (25.2 dB), 56 px box |
| Synthetic | ref2va 0.8 | `101ec03104c6` | ~160 s (arm) | 4.6 / 38.0 / 103.6 / 13.3 | 0.759 (21.2 dB) | 0.740 (20.6 dB) |
| Synthetic | ref2va 0.9 | `101ec03104c6` | ~154 s (arm) | cached / 36.6 / 104.1 / 12.8 | 0.596 (16.0 dB) | 0.354 (14.8 dB) |
| #1097 | t2va 0.6 (reused) | `38da34a526e1` | 126.9 s (job) | - | 0.813 (23.9 dB) | - |
| #1097 | ref2va 0.8 | `e4e933dac464` | ~226 s (arm, cold load) | 54.4 / 51.4 / 106.1 / 14.5 | 0.670 (19.8 dB) | - |
| #1097 | ref2va 0.9 | `e4e933dac464` | ~157 s (arm) | cached / 37.5 / 105.0 / 14.6 | 0.468 (14.3 dB) | - |

- The ref2va job `101ec03104c6` ran both arms in 339.2 s.
- The ref2va job `e4e933dac464` ran both arms in 420.8 s.
- Per arm, ref2va's denoise is about 2.5x t2va's (9 steps against 5). A warm
  ref2va arm costs about 2.6 min, against about 2 min for the whole t2va job.
- SSIM is for the record only. A lower SSIM is expected when the face is
  actually rebuilt.

Run dirs:
- synthetic t2va: `templates/minimax/face-repair/20261114-153740-a83c147a`;
- synthetic ref2va: `probe-1320-ref2va-face/20261114-153741-cca3acea`;
- #1097 ref2va: `probe-1320-ref2va-face/20261114-120119-5e949930`;
- #1097 t2va: `MiniMaxH3FaceRepair/20261031-212103-f99bfd5b`.

### Face-grid verdicts

Judged with `compare_outputs` on the crops (frames 10/50/90/120) and with
`get_output_frames` on the pasted frames, cropped `[440,160,96,96]` around the
face.

- **Synthetic, t2va 0.6:** keeps the smear. In the pasted frames the face is a
  blur with a dark open-mouth blob. It is not recognisably Pat.
- **Synthetic, ref2va 0.8:** a recognisable Pat: the moustache, the brow, and
  the face shape. The face crop showed no visible seam at the paste. Inside
  the crop, the body is slightly smaller and the cabinets have moved, and the
  probe judged that the feathered paste hid this at the face's scale. **Don's
  full-frame viewing overturned this:** the area around the face is visibly
  distorted (see *Don's ruling*).
- **Synthetic, ref2va 0.9:** also recognisable, but the scene inside the crop is
  restaged (new background and framing). In the pasted frames the face reads
  larger, with a different head pose than the body carries. This is the pop the
  plan's risk named.
- **#1097, t2va 0.6:** faithful, as recorded in #1092.
- **#1097, ref2va 0.8:** close to the source, with mild drift.
- **#1097, ref2va 0.9:** restages the crop: new background and a reframed body.
  It would pop at the paste.

Not checked: mouth sync was not judged by ear against the audio. The frames
show the mouth moving in every arm.

### Proposed gate call (superseded)

The probe session proposed **pass, at `refine_strength` 0.8**: on the
sub-0.05 face, ref2va 0.8 built a recognisable cast face where t2va 0.6 left a
smear, and the face crops showed no distortion at the paste. 0.9 restaged on
both takes. Caveats it named: the sub-0.05 take is synthetic, mouth sync was
judged by eye only, and the runs were on the 595cee1f server. Don's ruling
below replaces this proposal.

### Don's ruling: the gate fails (2026-11-14)

Don watched all five pasted outputs in full frame: the synthetic
take at t2va 0.6, ref2va 0.8 and ref2va 0.9, and the #1097 control at ref2va
0.8 and 0.9.

- **Every ref2va arm, at both strengths and on both takes, shows visible
  distortion in the area around the corrected face.**
- The shipped t2va 0.6 output was not flagged.
- This contradicts the probe's "no seam at the paste" for ref2va 0.8. The
  96 px face crops the grids used do not show the surrounding area, and the
  surround is where the damage is.

The plan's gate requires "no frame distortion", so it fails. Stage B is not
filed, and #1320 closes as not planned with this record.

**Lesson for any future face-pass probe:** judge the paste surround, not only
the face crop. Look at full frames (or a crop several times the face box) of
the pasted output, at the same moments as the face grids. This is the same
lesson as the levelled handoff: the measures and the crops passed, and the
viewing did not.

**Reopen path:** a ref2va face pass that does not disturb the surround, shown
on a full-frame viewing. The per-frame strength work deferred in the plan
stays deferred behind its own trigger.
