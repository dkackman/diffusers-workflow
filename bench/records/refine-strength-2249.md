# Refine strength: does a stronger second pass fix a plastic H3 take? (#2249 stage 1, #2265)

Measured 2026-12-27 by claude-opus-5-6 via anthropic, on lem (RTX 3090, develop @ 147a2ba0).

**Verdict: the gate fails; no strength fixes the look.** Judged blind, Don had no clear preference on
clip A, and on clip B he liked the untouched source best. The measured parts of the gate (movement,
face drift, lip sync) pass at 0.5 and 0.6: the pass keeps the take, it just doesn't improve it.

## The question

`templates/minimax/h3-seam-pass` re-noises a finished take to `refine_strength` (the starting
sigma, default 0.3) and denoises it again. Would 0.5 or 0.6 make a single plastic-looking take
look less plastic, and keep its movement? One strength has to work on both clips.

This tests one recipe: H3 int4 with the fl2v turbo 4-step v1.2 768p LoRA, `sparse` attention
(tau 0.5, top-k 0.15), 4 evaluations at every strength. It covers two clips at one seed. A fail
refutes this recipe, not every second pass.

## What ran

Workspace `probe-2265`, everything on cuda:0. Both clips are 1344x768, 24 fps, 124 frames, which
is one refine window. Within a clip the realized workflows (`get_job_workflow`) differ only in
`refine_strength`; the seed is 2265 on every arm.

- **Clip A, faces and speech:** `h3-quality` job `84d317ad064a` (seed 7, int4, turbo, 5 steps,
  309 s). Two people; one enters at frame 11 and speaks.
- **Clip A, base-model re-render:** job `8881631623a3` (same prompt and seed, int8, no turbo LoRA,
  30 steps, 1593 s). A different take, so it is a reference for the look, not an arm.
- **Clip B, fast movement:** job `188705c0b838`, rendered for this stage from
  `templates/minimax/video-with-audio-768p` (seed 2265, 135.7 s). A boxing drill, no speech.

| clip | strength | job | job time | denoise |
|---|---|---|---|---|
| A | 0.3 (control) | `6dd049b2fd21` | 309.2 s | 79.0 s |
| A | 0.5 | `6a99bd5fb0d6` | 301.5 s | 76.5 s |
| A | 0.6 | `877b96806cdf` | 236.6 s | 76.5 s |
| B | 0.3 (control) | `fa6c10c1c000` | 306.6 s | 78.6 s |
| B | 0.5 | `c95c43447353` | 301.0 s | 75.9 s |
| B | 0.6 | `5226feb25e60` | 236.0 s | 75.9 s |

Strength doesn't change the cost. Both 0.6 arms are shorter only because they reused the encode of
the 0.5 arm just before them. Generation took 30.4 minutes with clip B's render. The task-only
measuring jobs held the card about 7.3 minutes more, mostly on the CPU.

Every arm has its source's width, height, frame count and frame rate, and has sound.

## Movement: in step at every strength

`python bench/refine_strength.py SOURCE ARM...`: the frame-to-frame change of each arm against its
source's, on 336x192 grey thumbnails.

| clip | strength | motion / source | correlation at lag 0 | best lag | pixel-by-pixel | nearest source frame is its own |
|---|---|---|---|---|---|---|
| A | 0.3 | 1.050 | 0.991 | 0 | 0.915 | 100% |
| A | 0.5 | 1.071 | 0.990 | 0 | 0.862 | 100% |
| A | 0.6 | 1.084 | 0.990 | 0 | 0.826 | 99.1% |
| B | 0.3 | 1.028 | 0.990 | 0 | 0.959 | 100% |
| B | 0.5 | 1.059 | 0.978 | 0 | 0.935 | 100% |
| B | 0.6 | 1.083 | 0.974 | 0 | 0.920 | 100% |

`compare_outputs` against the source, five frames per clip (A: 0, 18, 40, 80, 123; B: 0, 9, 40, 76,
123), full frame. Poses match in every column; the picture moves further from the source as the
strength rises.

| clip | strength | PSNR | SSIM | mean abs diff |
|---|---|---|---|---|
| A | 0.3 | 29.48 dB | 0.917 | 5.05 |
| A | 0.5 | 27.32 dB | 0.884 | 6.30 |
| A | 0.6 | 26.05 dB | 0.862 | 7.24 |
| B | 0.3 | 28.58 dB | 0.899 | 6.05 |
| B | 0.5 | 26.56 dB | 0.867 | 7.49 |
| B | 0.6 | 25.50 dB | 0.852 | 8.33 |

## Faces: no drift warning

`analyze_face_drift` (`bench/workflows/refine-strength-measure.json`, job `3c1db67b7e4a`), 16
samples against a frame of the source, same-person cutoff 0.363. No clip raised a finding. The
source is scored against its own frame, so its number is the ceiling to read the arms by.

| clip | | median | minimum | samples with a face |
|---|---|---|---|---|
| A | source | 0.790 | -0.038 | 16 |
| A | 0.3 | 0.732 | -0.058 | 16 |
| A | 0.5 | 0.669 | -0.050 | 16 |
| A | 0.6 | 0.624 | -0.075 | 16 |
| A | base re-render | 0.584 | -0.002 | 16 |
| B | source | 0.643 | 0.217 | 15 |
| B | 0.3 | 0.596 | 0.099 | 15 |
| B | 0.5 | 0.516 | 0.039 | 15 |
| B | 0.6 | 0.538 | 0.038 | 15 |

The median falls with strength on clip A (0.79 to 0.62) and is lower on both strong arms of clip B:
the face moves away from the source's while staying above the cutoff. The minimums are not drift.
Clip A's source has the same near-zero minimum, because the reference person is not in the first
frames, and clip B's source also dips under the cutoff during the drill.

## Lip sync: holds on clip A

Clip B has no speech. On clip A `measure_lip_sync` needs the speaker alone:
`bench/workflows/refine-strength-lips.json` (job `550f4143cb52`) cuts to frame 14 on, follows the
speaker into a crop, and scores each clip against the source's sound. The second pair of columns is
`bench/refine_strength.py --speaker-left-of 400`, which reads every clip through the same mouth
boxes, found on the source. The last column is the arm's mouth motion against the source's mouth.

| | task, near lag 0 | task, best (lag) | same boxes, near lag 0 | mouth against source's |
|---|---|---|---|---|
| source | 0.199 | 0.250 (0.67 s) | 0.237 | - |
| 0.3 | 0.299 | 0.299 (0.00 s) | 0.239 | 0.932 at lag 0 |
| 0.5 | 0.262 | 0.279 (0.63 s) | 0.263 | 0.912 at lag 0 |
| 0.6 | 0.265 | 0.269 (0.83 s) | 0.257 | 0.901 at lag 0 |

No arm scores below its source. The task's score is coarse (`narrated.md`, "Sync calibration"): even
the source scores only 0.2 with the speaker near profile. The mouth-against-source column is the
stronger evidence, since the refined picture keeps the source's own sound.

Two earlier readings are void, because they scored the listener. Over the whole frame the task reads
the largest face, which is the listener's. Job `3cd3df6f7696` cropped a face first, but
`crop_face_track` stays on the face it starts with, and at frame 0 only the listener is there.

## The look: no gain on A, worse than the source on B

`bench/workflows/refine-strength-sides.json` lays the source and the three arms two by two, shuffled
and unlabelled: `close` shows a 960x600 cut of each at its own pixel size, `whole` shows all of each.

- Clip A: job `8960d8397806`, `clip-a-close` and `clip-a-whole`; `clip-a-close-with-sound` (job
  `7a67a9fb4188`) is the first with the clip's sound, for lip sync.
- Clip A's base re-render, labelled as a different take: job `5c0be42cdf68`.
- Clip B: job `15b0746298f2`, `clip-b-close` and `clip-b-whole`.

Don's verdict, 2026-12-27, given before the key was opened, on the five files in the order they were
listed to him (1 `clip-a-close`, 2 `clip-a-close-with-sound`, 3 `clip-b-close`, 4 `clip-a-whole`,
5 `clip-b-whole`; TL, TR, BL, BR are the cells):

> 1 all mostly equal. 2 all mostly equal - lips hold. 3 TL blocky TR and BL about the same. BR best 4 all mostly equal 5 same as 3

| clip | verdict by cell | with the key | strength against source |
|---|---|---|---|
| A | all mostly equal | source = 0.3 = 0.5 = 0.6 | no clear preference, a fail |
| B | BR > TR = BL > TL (blocky) | source > 0.3 = 0.6 > 0.5 | every strength loses to the source |

He named no wrong movement and no changed face. The order on clip B doesn't follow the strength: 0.5
looked blocky and 0.6 did not. One seed can't say why.

## Gate

One strength has to pass all four on both clips.

| | 0.5 | 0.6 |
|---|---|---|
| 1. Don prefers it to the source for skin and cloth | **fail** (A: no preference; B: source better) | **fail** (A: no preference; B: source better) |
| 2. Movement in step with the source | pass | pass |
| 3. Face drift does not warn | pass | pass |
| 4. Lip sync holds on the speaking clip | pass | pass |

Neither strength passes, so the claim is refuted for this recipe: int4 with the turbo LoRA, two clips,
one seed. It says nothing about a second pass on the base model or at int8. For a plastic-looking take
the skill's advice stands: re-render on the base model at int8, which re-stages the take. Stage 2 of
#2249 (a second seed, a smaller source) is not approved.

## Key to the side-by-sides

| clip | top left | top right | bottom left | bottom right |
|---|---|---|---|---|
| A | source | 0.6 | 0.3 | 0.5 |
| B | 0.5 | 0.3 | 0.6 | source |
