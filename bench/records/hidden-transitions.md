# Hidden transitions: can a cut, dissolve or wipe inside one shot be measured? (#2234, stage #2240)

lem, CPU only, 2026-12-26, plus 10 LTX-2.5 top-up renders. `bench/hidden_transitions.py` ran at commit `b1c7c344`, with
`dw.tasks.scene_cuts` from lem's checkout at `105e6627`, numpy 2.5.4 and OpenCV 5.0.0. Every clip's label is in
`hidden-transitions-labels.json` and its measurements are in `hidden-transitions.json`, both next to this file.

**Clips removed since:** nine `clean` clips (C084-C091 and C095) went when their workspaces were deleted from lem on
2026-12-26. They are out of the labels file, so a new `scan` covers 141 clean clips, not 150. Their measurements are still in
`hidden-transitions.json`, and every count below is from the original run.

## Result: no kind passes

**With top-ups**

| kind | examples | found | clean clips fired on | rex-fight | verdict |
|---|---|---|---|---|---|
| hard jump | 4 | 4 | 1 of 150 (0.7%) | 0 | too few |
| dissolve | 9 | 7 | 0 of 150 (0.0%) | 0 | fails |
| wipe | 5 | 4 | 10 of 150 (6.7%) | 0 | fails |

**Without top-ups**

| kind | examples | found | clean clips fired on | rex-fight | verdict |
|---|---|---|---|---|---|
| hard jump | 4 | 4 | 1 of 150 (0.7%) | 0 | too few |
| dissolve | 5 | 4 | 0 of 150 (0.0%) | 0 | passes |
| wipe | 1 | 1 | 10 of 150 (6.7%) | 0 | too few |

A clip counts as found when a reported frame is within 3 frames of its labelled range. The first table is the gate's: the
plan counts top-ups as real examples. The second shows what the examples Don's own runs made would say alone.

- **Hard jump: `too few`.** Four examples, one short. All four were found.
- **Dissolve: `fails`.** 7 of 9 found is 78%, under the 80% bar. It fired on no clean clip.
  - Missed: K19, a 50-frame dissolve, about as long as the longest window (52 frames); and T10, two poses in the same
    place, where little of the picture changes.
  - Without top-ups it passes at exactly 4 of 5, and all four it found are `rex-fight`. That is too narrow to lean on.
- **Wipe: `fails`.** 4 of 5 found, but it fired on 10 of 150 clean clips (6.7%, against 3%). It missed T01, a push so fast
  that the new picture is across in 7 frames.

**What the wipe measure mistakes for a wipe.** I looked at each of the 10 again and saw no wipe. Something large crosses
or changes part of the frame while the rest holds:

| clips | what moves |
|---|---|
| K28, K29, K31 | five cartoon men change pose together under falling confetti |
| C002, C003 | a hand and sleeve enter, cross or leave |
| C022 | a man turns his head between two raised hands |
| C043, C046, C048 | toys shift in a row on a sofa |
| C073 | folded paper lifts and turns over a desk |

**One clean label looks wrong: C034.** The hard-jump measure fired at frame 78. Looking again frame by frame, the framing
does punch in between 77 and 78, on the same face with the same expression. I missed it when labelling. The label stays
`clean`, because it was posted before measuring and only the detector drew my eye back to it. The counts above treat it as a
false firing. If it were relabelled, hard jump would have 5 examples, 5 found and 0 of 149 clean clips fired on, which would
pass the gate. Corrections led by the detector can only flatter it, so that isn't a result. An independent label would settle it.

**Other kinds.** The dissolve measure fired on no hard jump or wipe. The wipe measure also fired on T02, a dissolve. The
hard-jump measure fired on no dissolve or wipe. On the `unsure` clips, the wipe measure fired on K07, K08, C052, C074 and
C075, and the hard-jump measure on K15 and C074.

## How different the two stills are

The mean difference of the two pinned frames as 64x36 thumbnails, 0 to 1 (each clip's first and last frame, which match its
two recorded stills):

| label | clips | lowest | highest |
|---|---|---|---|
| clean | 16 | 0.004 | 0.109 |
| hard jump | 4 | 0.096 | 0.141 |
| dissolve | 9 | 0.095 | 0.426 |
| wipe | 5 | 0.167 | 0.344 |
| unsure | 8 | 0.116 | 0.214 |

- At 0.008 or less, all 13 clips are clean. None is LTX or `rex-fight`; they are H3 clips that start and end on almost the same picture.
- Above 0.109, no clip is clean: 14 have a transition and 8 are `unsure`.
- Between 0.095 and 0.109 the labels mix: K06 and K14 are clean, K01, K09, K10 and K12 are not. K11 is clean at 0.068.
- Every one of the 18 clips with a transition is LTX-2.5; no H3 clip has one.
- So a warning before the render looks more promising than the measures after it. But only three clean clips have stills
  that really differ, all from `rex-fight`, and the top-up pairs were picked to mismatch. It isn't a calibrated limit.

## Where the examples come from

182 clips: 42 with a pinned last frame (32 already on lem, 10 top-ups) and 140 ordinary ones, picked across LTX-2.5, MiniMax
H3 and Kandinsky 6. 150 are clean, 34 of those from `rex-fight`. 11 are `unsure` and 3 were dropped.

| kind | `rex-fight` | other runs on lem | top-ups |
|---|---|---|---|
| hard jump | 4 (K01, K05, K12, K16) | 0 | 0 |
| dissolve | 4 (K03, K09, K10, K13) | 1 (K19) | 4 (T02, T06, T07, T10) |
| wipe | 1 (K04) | 0 | 4 (T01, T04, T05, T09) |

**Reach beyond `rex-fight`:** none for hard jumps. For wipes, only the top-ups. For dissolves, K19 and three top-ups; T10
reuses K05's two `rex-fight` stills. All 18 are LTX-2.5.

**Unsure, left out:** K02, K07, K08, K15, K21, K22, C052, C074, C075, T03, T08. **Dropped:** C017, C018 (the cut was in the
source video being edited) and C129 (dw joined two shots).

**Top-ups:** 10 of the 10 allowed, all succeeded, in workspace `probe-2240` from `templates/ltx2/keyframes` at its default size:

| clip | job | label |
|---|---|---|
| T01 | `4ced51475313` | wipe |
| T02 | `ce44427827e2` | dissolve |
| T03 | `b1298156b846` | unsure |
| T04 | `4274ee1d765b` | wipe |
| T05 | `b6106ab6a2c3` | wipe |
| T06 | `86c998d4f98d` | dissolve |
| T07 | `424e8a2bd1e3` | dissolve |
| T08 | `e36f47f2af04` | unsure |
| T09 | `8a5c546dfd30` | wipe |
| T10 | `dd29a45624f8` | dissolve |

These were made to fail, so they may fail differently from accidents. Some prompts also pushed towards a transition: T02 and
T03 described a sideways reveal, T05, T08 and T09 a tracking camera, and T06 and T07 said "The shot cuts to". Those last two
dissolved instead, so hard jump gained no examples.

## Method

    # on lem; clips are opened read-only
    OMP_NUM_THREADS=1 PYTHONPATH=/home/don/diffusers-workflow python bench/hidden_transitions.py \
        scan bench/records/hidden-transitions-labels.json --root /home/don/diffusers-workspace --jobs 24 --out OUT.json
    python bench/hidden_transitions.py report bench/records/hidden-transitions.json     # the gate and per-clip tables

1. **Labels first.** The lead agent labelled every clip from its frames and posted the labels before any measure ran on them:
   [the first 172](https://github.com/dkackman/diffusers-workflow/issues/2240#issuecomment-8098761703), then [the top-ups](https://github.com/dkackman/diffusers-workflow/issues/2240#issuecomment-8098936034). One labeller, and an agent, not Don.
2. **Thresholds next.** They were set on 200 other clips from lem and 160 joins made by blending or wiping between those,
   none from `rex-fight`, a labelled clip or its run. Commit `b1c7c344` froze them.
3. **One run.** The labelled clips were measured once. Nothing was changed afterwards.

What each measure does is in the script's docstring. On the synthetic joins between different scenes, the dissolve measure
found 36 of 40 and the wipe measure 37 of 40; between two moments of one clip, 14 and 19 of 40. So both were already weak
where the two pictures are alike. Synthetic joins don't count towards the gate.

## Every clip that matters

Keyframe clips, clips labelled with a transition or `unsure`, and anything that fired; bold fired, plain is the strongest
event that didn't. The other clean clips fired nothing.

| id | label | range | hard jump | dissolve | wipe | ends differ |
|---|---|---|---|---|---|---|
| K01 | hard jump | 96-97 | 97 | - | 0.46 at 51 | 0.096 |
| K02 | unsure | 20-29 | - | - | 0.42 at 62 | 0.139 |
| K03 | dissolve | 28-46 | - | **0.58 at 28** | 0.21 at 62 | 0.120 |
| K04 | wipe | 45-78 | - | - | **0.94 at 65** | 0.167 |
| K05 | hard jump | 66-67 | 67 | - | 0.41 at 72 | 0.141 |
| K06 | clean | - | - | - | 0.41 at 20 | 0.097 |
| K07 | unsure | 78-90 | - | 0.87 at 86 | **0.66 at 24** | 0.168 |
| K08 | unsure | 76-90 | - | 0.88 at 86 | **0.61 at 12** | 0.168 |
| K09 | dissolve | 81-95 | - | **0.61 at 86** | 0.33 at 73 | 0.095 |
| K10 | dissolve | 85-94 | - | **0.75 at 89** | 0.22 at 74 | 0.096 |
| K11 | clean | - | - | - | 0.46 at 56 | 0.068 |
| K12 | hard jump | 33-34 | 34 | - | 0.35 at 28 | 0.102 |
| K13 | dissolve | 48-74 | - | **0.61 at 64** | 0.31 at 30 | 0.151 |
| K14 | clean | - | - | - | 0.33 at 27 | 0.109 |
| K15 | unsure | 39-43 | 42 | - | - | 0.116 |
| K16 | hard jump | 45-46 | 46 | - | 0.22 at 20 | 0.116 |
| K17 | clean | - | - | - | 0.54 at 82 | 0.006 |
| K18 | clean | - | - | - | 0.32 at 66 | 0.007 |
| K19 | dissolve | 110-160 | - | 0.58 at 166 | 0.31 at 82 | 0.360 |
| K20 | clean | - | - | 0.14 at 130 | 0.64 at 156 | 0.004 |
| K21 | unsure | 57-61 | - | 0.10 at 59 | 0.46 at 26 | 0.124 |
| K22 | unsure | 54-62 | - | - | 0.47 at 100 | 0.116 |
| K23 | clean | - | - | 0.37 at 217 | 0.85 at 210 | 0.006 |
| K24 | clean | - | - | 0.48 at 244 | 0.50 at 136 | 0.007 |
| K25 | clean | - | - | 0.09 at 184 | 0.61 at 24 | 0.007 |
| K26 | clean | - | - | 0.27 at 64 | 0.26 at 160 | 0.006 |
| K27 | clean | - | - | 0.37 at 115 | 0.75 at 19 | 0.008 |
| K28 | clean | - | - | 0.01 at 40 | **0.68 at 78** | 0.007 |
| K29 | clean | - | - | - | **0.63 at 101** | 0.008 |
| K30 | clean | - | - | 0.27 at 48 | 0.59 at 176 | 0.007 |
| K31 | clean | - | - | 0.41 at 96 | **0.81 at 14** | 0.008 |
| K32 | clean | - | - | 0.32 at 16 | 0.49 at 154 | 0.007 |
| C002 | clean | - | - | - | **0.77 at 102** | 0.085 |
| C003 | clean | - | - | 0.23 at 18 | **0.62 at 96** | 0.120 |
| C017 | dropped | - | 124 | 0.55 at 38 | 0.51 at 197 | 0.162 |
| C018 | dropped | - | 124 | 0.43 at 42 | 0.51 at 132 | 0.165 |
| C022 | clean | - | - | 0.64 at 11 | **0.61 at 32** | 0.027 |
| C034 | clean | - | 78 | 0.58 at 270 | 0.25 at 226 | 0.111 |
| C043 | clean | - | - | 0.17 at 58 | **0.75 at 60** | 0.051 |
| C046 | clean | - | - | 0.44 at 32 | **0.66 at 56** | 0.032 |
| C048 | clean | - | - | 0.03 at 46 | **0.77 at 53** | 0.044 |
| C052 | unsure | 138-164 | - | - | **0.66 at 43** | 0.164 |
| C073 | clean | - | - | - | **0.62 at 23** | 0.213 |
| C074 | unsure | 92-112 | 124 | - | **0.62 at 23** | 0.167 |
| C075 | unsure | 92-112 | - | - | **0.89 at 285** | 0.187 |
| C129 | dropped | - | 267 | 0.43 at 20 | 0.40 at 300 | 0.235 |
| T01 | wipe | 70-77 | - | - | 0.31 at 70 | 0.214 |
| T02 | dissolve | 77-98 | - | **0.69 at 95** | **0.64 at 63** | 0.217 |
| T03 | unsure | 36-72 | - | - | 0.37 at 62 | 0.166 |
| T04 | wipe | 30-44 | - | 0.53 at 112 | **0.81 at 38** | 0.344 |
| T05 | wipe | 21-35 | - | - | **0.89 at 27** | 0.215 |
| T06 | dissolve | 41-70 | - | **0.79 at 58** | 0.04 at 50 | 0.215 |
| T07 | dissolve | 36-53, 93-108 | - | **0.91 at 45** | 0.25 at 12 | 0.426 |
| T08 | unsure | 48-60 | - | - | 0.77 at 26 | 0.214 |
| T09 | wipe | 54-71 | - | - | **0.99 at 59** | 0.341 |
| T10 | dissolve | 49-68 | - | 0.30 at 60 | 0.26 at 11 | 0.141 |
