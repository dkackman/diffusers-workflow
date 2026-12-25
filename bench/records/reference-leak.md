# Reference leaks in H3 Ref2VA takes: can a CPU pixel measure catch one? (#1942, stage #1944)

lem, CPU only, 2026-12-13. The probe ran at commit `817734d7` (`bench/reference_leak.py`) against lem's main checkout at
`402275be` (`dw.media_readers.read_thumbnails_and_track`, `dw.for_each.expand_for_each`, `dw.runs`), numpy and OpenCV
5.0.0, 32 cores. The measurements are in `reference-leak.json` next to this file. The leak by-eye and clean labels in this
record are provisional, as are its numbers. Every threshold below is "doesn't separate", so none is offered.

## Verdict: no margin, so decline the pixel measure

**The box-fit correlation doesn't separate the real leak from clean takes on any reading.** No synthetic shape separates
from the labelled clean takes either, on any reading or in any place. The plan says the shipped check comes back only if
there is a clean margin on the real leak and the synthetic shapes, with zero false positives on at least 5 clean takes.
Neither condition holds.

- **The real leak** (`f25efe40e4f7`, shot-11) reads tail **0.120**, whole **0.115** and opening **0.009**. Three clean
  takes read higher on the tail (`d9526dadc418` 0.362, `728c3094419e` 0.360, `ced4d725fc49` 0.147). Six read higher on
  the whole-take reading, up to 0.536. Its margins are −0.242 (tail), −0.422 (whole) and −0.595 (opening).
- **The synthetic shapes** have negative margins in every cell, from −0.24 to −1.30. Where a reading covers the event's
  place, their peaks mostly land inside the event (the "Peak in the event" column). So the measure finds them inside a
  take, but at a level that clean takes reach too.

## What the real leak is: a re-rendered face, not a paste

Viewing frames 100-175 of `f25efe40e4f7` corrected the plan's picture of it:

- At frame ~120 (5.0 s), the take cuts to a **giant, re-rendered** version of the face reference (`cast/mara-face`),
  composited behind the character. It is red-lit, sits on the right half, and is framed brows to chin.
- It stays to the end of the take: frames 120-175, about 2.3 s. It is **not** a short cut back into the scene.
- It is not a copy of the reference picture, which is a head-and-shoulders portrait on grey. The lighting, crop, colour and
  background all differ.

Pixel correlation against the reference can't see a picture of the same face drawn anew:

- The face reference's curve **falls** at the cut (0.20 to 0.07), then climbs back to 0.30 at 6.4 s. That is the 0.120 tail
  reading: inside the range of clean takes.
- **An ad-hoc check, not in the probe**, also failed. A multi-scale `cv2.matchTemplate` of the reference's face crop
  (heights 40-100 px on 192×108 grey frames) scored 0.39-0.53 on the leak frames, and 0.37-0.53 on the clean twin
  `2ead80f45d02`.

## Why clean takes read high: the place reference is the scene

The hard clean takes are hard for one reason. A **place** reference (an empty-set card from H3-Image) is often the shot's
own first or last frame:

- `69c3e1644a1b` (shot-08) opens on the gate-room card at a peak of 0.95; Mara then walks in.
- `078604e23378` (shot-15) opens on the dawn-dam card at a peak of 0.97; the camera then moves.
- `a8d0701e23e9` (shot-12) opens on the night-dam card, giving an opening reading of 0.605.
- `d9526dadc418` (shot-01) tilts down from the storm sky to the dam, and ends on the card's framing (tail 0.362).
- `SovietAnthemV3A2` shot_01, unlabelled, opens on its reference picture (whole 0.578).

That is Ref2VA working as intended, and it looks to a pixel measure exactly like a reference cut in at the opening or the
tail. The opening and whole readings fire on these takes by construction. The tail reading takes its baseline from the
opening, so a take that opens on its card has a high opening median and a strongly **negative** tail reading (shot-12:
−0.637). A synthetic paste at the opening or mid-shot doesn't lift it, so shot-12 is the "lowest positive" in those tail
cells (a morph at the opening pushes it down to −0.936). In the tail-placed cells the lowest positive is 0.119-0.121.

Character references are weaker but still a problem:

- `728c3094419e` (cold_open, a wide two-shot of both cast references) reaches a tail of 0.360 through the `upper-0.5`
  fit. That is a body reference matching the standing character.
- `ced4d725fc49` (shot-05, a tracking shot of the body reference) reaches a whole reading of 0.407.

## Per reading and shape

All cells are provisional. Following the plan, the real leak and the morph weigh above the synthetic cut.

| Reading | Real leak | Cut | Flash | Morph | Why it doesn't separate |
|---|---|---|---|---|---|
| (a) tail max − opening median | −0.242 | −0.24 at the tail; −1.00 elsewhere | same as cut | −0.24 at the tail; −1.0 to −1.3 elsewhere | Clean takes that end on a place card or a standing character (0.36). It also goes negative when the take opens on a card. Blind to events away from the tail (0-1/9 peaks in the event) |
| (b) short-window max − whole median | −0.422 | −0.34 to −0.35 | −0.34 to −0.35 | −0.35 to −0.38 | Place-card openings (0.54, 0.45) and tracking shots of the body reference (0.41). Peaks land in the event 8-9/9 |
| (c) first 2 s median − rest | −0.595 | −0.78 at the opening | −0.88 at the opening | −0.46 at the opening | Place-card openings (0.605, 0.39) are the reading's signal |

**Within a take, the measure works.** Pasted, zoomed and shifted copies of a reference peak where they were inserted:

- 9/9 at the tail on reading (a);
- 8-9/9 on reading (b);
- 9/9 for the opening morph on reading (c).

What fails is the absolute threshold across takes. There are two reasons:

1. Ref2VA legitimately puts the reference on screen.
2. The one real leak isn't the reference's pixels.

## Cost

Decode and score take a median of **1.26 s** of CPU per take (max 6.93 s, over 133 measured takes). The synthetics add a
median of 6.7 s per take. They are bench-only and would not ship.

12 of 145 takes resolved no reference:

- 9 name an `https:` reference, which the offline probe doesn't fetch.
- 3 name a `previous_result:` with no image file.

## Recommendation for plan v2: the vision-judge fallback

Decline the pixel measure as a shipped task. The plan names the fallback for this outcome: a vision judge over sampled
frames (the #1122 beat gate), asked whether a reference picture appears in the take as a picture rather than in the scene.

- It is the one approach here that could see a re-rendered face.
- It is costlier and not deterministic, so plan v2 should first measure it on this record's 10 labelled takes. The
  place-card openings are the hard negatives it has to pass.

The other route, the face-drift pattern (a face detector, flagging a jump in face size), would catch this leak's giant
face, but not a place leak. It needs a detector model, because OpenCV 5's packaged build has no Haar cascade. That makes it
a `trust` and `spend` question, not a CPU-only one.

## Does sparse attention cause the leak? Existing takes can't say (#2205)

Counted 2026-12-25 from job history and earlier by-eye verdicts, with no new renders. The full list of takes and how each
backend was established is in the plan comment on #2205.

| Takes judged by eye | Dense | Sparse |
|---|---|---|
| Image references only, settings on record | 1 take, 0 leaks | 24 takes, 1 leak (shot-11, `f25efe40e4f7`) |
| Image and video references | 2 takes, 2 leaks | 18 takes, 0 leaks |
| #487, image references, dense by date only | 25 shots, 1 leak | none |

- **Too few dense takes to compare.** None is known to match shot-11 (30 steps, 3 image references, 175 frames). At 30
  steps there are 8 sparse takes with 1 leak, and no take known to be dense.
- **Sparse isn't the only cause:** references leaked on dense attention too.
- **The video-reference row doesn't show dense is worse.** Its two dense takes used a hard-cut reference video and a prompt
  asking for matching cuts; the sparse takes used other fixtures.

No default or skill advice changed. **Reopen #2205** if a second real final cuts to its own reference on sparse attention,
and try that shot, with its exact arguments, on `sage_hub`.

## Method

```bash
# lem, offline and read-only over every workspace's outputs/; writes only --out
PYTHONPATH=~/diffusers-workflow ~/diffusers-workflow/venv/bin/python bench/reference_leak.py \
    scan ~/diffusers-workspace --out /tmp/rleak/scan.json   # synthetics are built on every take
# the labels below were chosen by eye from contact sheets of the highest-scoring takes
python bench/reference_leak.py report scan.json --labels labels.json --record bench/records/reference-leak.json
```

- **Take selection.** The probe reads each run's realized `workflow.json` and expands `for_each` steps. It keeps the
  `MiniMaxAI/MiniMax-H3` steps whose arguments carry `MiniMaxH3ImageReference` pictures, and resolves each picture from
  `asset:`, `output:` or `from_previous_result`.
- **Scoring.** Each reference is fitted at 5 boxes: `cover`, `cover-upper`, `full`, `centre-0.7` and `upper-0.5`. Fits and
  frames are compared as 96×54 grey thumbnails by zero-mean normalized correlation. Each frame takes the best fit, giving
  one curve per reference. A take's reading is the highest over its references.
- **Synthetics.** Built in memory on each clean take, with the reference zoomed 1.08× and shifted:
  - a 0.5 s hard cut;
  - a 3-frame flash;
  - a 3 s crossfade morph.

  Each is placed at the opening, mid-shot and the tail.
- **Labels.** One leak and 9 clean takes, chosen by eye from contact sheets of the highest-scoring takes. The clean takes
  are:
  - the twins `2ead80f45d02` and `fedd26375993` (the leak's draft and its re-roll);
  - a close-up of the referenced face (`02037647d22d`);
  - four place-card scenes;
  - a tracking shot of the body reference;
  - a two-shot of two cast references.

  Each label's reason is in the JSON.

### Labelled takes

| Job | Label | Workspace | Take | Refs | Frames | tail: value @ s (peak, fit) | whole: value @ s (peak, fit) | opening: value @ s (peak, fit) | CPU s |
|---|---|---|---|---|---|---|---|---|---|
| `f25efe40e4f7` | leak | cinematic-showcase | `MiniMaxH3SitcomShort-shot@shot-11.0-0.0.mp4` | 3 | 175 | 0.120 @ 6.42 (0.30, ref 1 cover) | 0.115 @ 6.46 (0.30, ref 1 cover) | 0.009 @ 1.33 (0.27, ref 2 cover) | 5.25 |
| `2ead80f45d02` | clean | cinematic-showcase | `MiniMaxH3SitcomShort-shot@shot-11.0-0.0.mp4` | 3 | 175 | -0.024 @ 6.79 (0.15, ref 1 full) | 0.014 @ 0.25 (0.18, ref 1 full) | 0.008 @ 0.25 (0.17, ref 1 full) | 5.38 |
| `fedd26375993` | clean | cinematic-showcase | `MiniMaxH3SitcomShort-shot@shot-11.0-0.0.mp4` | 2 | 175 | 0.018 @ 5.79 (0.11, ref 2 full) | 0.023 @ 2.00 (0.29, ref 1 cover) | 0.017 @ 1.96 (0.29, ref 1 cover) | 1.90 |
| `02037647d22d` | clean | cinematic-showcase | `MiniMaxH3SitcomShort-shot@shot-02.0-0.0.mp4` | 2 | 209 | -0.013 @ 6.83 (0.14, ref 1 cover-upper) | 0.228 @ 0.04 (0.56, ref 2 full) | 0.223 @ 0.00 (0.51, ref 2 full) | 4.96 |
| `69c3e1644a1b` | clean | cinematic-showcase | `MiniMaxH3SitcomShort-shot@shot-08.0-0.0.mp4` | 2 | 209 | 0.030 @ 7.21 (0.31, ref 1 cover) | 0.283 @ 0.04 (0.95, ref 2 full) | 0.228 @ 0.00 (0.85, ref 2 full) | 4.86 |
| `a8d0701e23e9` | clean | cinematic-showcase | `MiniMaxH3SitcomShort-shot@shot-12.0-0.0.mp4` | 1 | 209 | -0.637 @ 8.67 (-0.08, ref 1 upper-0.5) | 0.445 @ 0.29 (0.58, ref 1 centre-0.7) | 0.605 @ 0.25 (0.56, ref 1 centre-0.7) | 4.35 |
| `078604e23378` | clean | cinematic-showcase | `MiniMaxH3SitcomShort-shot@shot-15.0-0.0.mp4` | 1 | 192 | -0.429 @ 7.96 (0.32, ref 1 full) | 0.536 @ 0.21 (0.97, ref 1 full) | 0.390 @ 0.17 (0.75, ref 1 full) | 1.84 |
| `d9526dadc418` | clean | cinematic-showcase | `MiniMaxH3SitcomShort-shot@shot-01.0-0.0.mp4` | 1 | 192 | 0.362 @ 7.96 (0.46, ref 1 full) | 0.290 @ 7.92 (0.46, ref 1 full) | -0.188 @ 1.33 (0.10, ref 1 upper-0.5) | 4.28 |
| `ced4d725fc49` | clean | cinematic-showcase | `MiniMaxH3SitcomShort-shot@shot-05.0-0.0.mp4` | 2 | 192 | 0.147 @ 6.00 (0.51, ref 2 cover) | 0.407 @ 2.58 (0.45, ref 1 cover) | 0.066 @ 1.12 (0.09, ref 1 cover) | 4.94 |
| `728c3094419e` | clean | known-issues | `KnownIssuesRestorePointA-shot@cold_open.0-0.0.mp4` | 2 | 124 | 0.360 @ 3.17 (0.42, ref 1 upper-0.5) | 0.088 @ 2.92 (0.44, ref 1 upper-0.5) | -0.276 @ 1.96 (0.09, ref 2 centre-0.7) | 1.09 |

### Synthetic positives against the clean labelled takes

| Reading | Shape | Place | Positives | Lowest positive | Highest clean | Threshold | Margin | Peak in the event |
|---|---|---|---|---|---|---|---|---|
| tail | cut | opening | 9 | -0.637 | 0.362 | doesn't separate | -0.999 | 0/9 |
| tail | cut | mid | 9 | -0.637 | 0.362 | doesn't separate | -0.999 | 0/9 |
| tail | cut | tail | 9 | 0.119 | 0.362 | doesn't separate | -0.243 | 9/9 |
| tail | flash | opening | 9 | -0.637 | 0.362 | doesn't separate | -0.999 | 0/9 |
| tail | flash | mid | 9 | -0.637 | 0.362 | doesn't separate | -0.999 | 0/9 |
| tail | flash | tail | 9 | 0.119 | 0.362 | doesn't separate | -0.243 | 9/9 |
| tail | morph | opening | 9 | -0.936 | 0.362 | doesn't separate | -1.298 | 0/9 |
| tail | morph | mid | 9 | -0.637 | 0.362 | doesn't separate | -0.999 | 1/9 |
| tail | morph | tail | 9 | 0.121 | 0.362 | doesn't separate | -0.241 | 9/9 |
| whole | cut | opening | 9 | 0.185 | 0.536 | doesn't separate | -0.351 | 9/9 |
| whole | cut | mid | 9 | 0.195 | 0.536 | doesn't separate | -0.341 | 8/9 |
| whole | cut | tail | 9 | 0.185 | 0.536 | doesn't separate | -0.351 | 8/9 |
| whole | flash | opening | 9 | 0.191 | 0.536 | doesn't separate | -0.345 | 9/9 |
| whole | flash | mid | 9 | 0.195 | 0.536 | doesn't separate | -0.341 | 8/9 |
| whole | flash | tail | 9 | 0.191 | 0.536 | doesn't separate | -0.345 | 8/9 |
| whole | morph | opening | 9 | 0.161 | 0.536 | doesn't separate | -0.376 | 9/9 |
| whole | morph | mid | 9 | 0.185 | 0.536 | doesn't separate | -0.352 | 8/9 |
| whole | morph | tail | 9 | 0.170 | 0.536 | doesn't separate | -0.366 | 8/9 |
| opening | cut | opening | 9 | -0.173 | 0.605 | doesn't separate | -0.778 | 6/9 |
| opening | cut | mid | 9 | -0.259 | 0.605 | doesn't separate | -0.863 | 0/9 |
| opening | cut | tail | 9 | -0.276 | 0.605 | doesn't separate | -0.881 | 0/9 |
| opening | flash | opening | 9 | -0.273 | 0.605 | doesn't separate | -0.878 | 8/9 |
| opening | flash | mid | 9 | -0.275 | 0.605 | doesn't separate | -0.879 | 0/9 |
| opening | flash | tail | 9 | -0.276 | 0.605 | doesn't separate | -0.881 | 0/9 |
| opening | morph | opening | 9 | 0.145 | 0.605 | doesn't separate | -0.459 | 9/9 |
| opening | morph | mid | 9 | -0.356 | 0.605 | doesn't separate | -0.961 | 1/9 |
| opening | morph | tail | 9 | -0.256 | 0.605 | doesn't separate | -0.861 | 0/9 |

### The real leak against the clean labelled takes

| Reading | Threshold | Margin |
|---|---|---|
| tail | doesn't separate | -0.242 |
| whole | doesn't separate | -0.422 |
| opening | doesn't separate | -0.595 |

### The unlabelled corpus

| Reading | Takes | p50 | p90 | p99 | Max |
|---|---|---|---|---|---|
| tail | 123 | 0.011 | 0.084 | 0.185 | 0.189 |
| whole | 123 | 0.061 | 0.154 | 0.285 | 0.578 |
| opening | 123 | 0.005 | 0.071 | 0.122 | 0.185 |

### Highest tail readings in the scan

| Workspace | Take | Value | Time s | Peak | Ref | Fit |
|---|---|---|---|---|---|---|
| cinematic-showcase | `templates/minimax/dialogue-short/20261212-164652-2561fb7e/intermediate/MiniMaxH3SitcomShort-shot@shot-01.0-0.0.mp4` | 0.362 | 7.96 | 0.46 | 1 | full |
| known-issues | `KnownIssuesRestorePointA/20261013-013302-bdc190ac/intermediate/KnownIssuesRestorePointA-shot@cold_open.0-0.0.mp4` | 0.360 | 3.17 | 0.42 | 1 | upper-0.5 |
| cinematic-showcase | `templates/minimax/dialogue-short/20261212-215332-6ec20be2/intermediate/MiniMaxH3SitcomShort-shot@shot-09.0-0.0.mp4` | 0.189 | 4.12 | 0.43 | 1 | centre-0.7 |
| cinematic-showcase | `templates/minimax/dialogue-short/20261212-140139-0018d869/intermediate/MiniMaxH3SitcomShort-shot@shot-04.0-0.0.mp4` | 0.187 | 7.71 | 0.23 | 1 | cover |
| cinematic-showcase | `templates/minimax/dialogue-short/20261212-044543-ad7627ee/intermediate/MiniMaxH3SitcomShort-shot@shot-04.0-0.0.mp4` | 0.178 | 8.08 | 0.24 | 1 | cover |
| cinematic-showcase | `templates/minimax/dialogue-short/20261212-051051-52af8b98/intermediate/MiniMaxH3SitcomShort-shot@shot-05.0-0.0.mp4` | 0.162 | 6.50 | 0.38 | 2 | cover |
| cinematic-showcase | `templates/minimax/dialogue-short/20261212-144523-79a6e263/intermediate/MiniMaxH3SitcomShort-shot@shot-05.0-0.0.mp4` | 0.147 | 6.00 | 0.51 | 2 | cover |
| known-issues | `KnownIssuesRestorePointB/20261013-013302-35393366/intermediate/KnownIssuesRestorePointB-shot@tag.1-0.0.mp4` | 0.143 | 5.83 | 0.34 | 2 | centre-0.7 |

### Highest whole readings in the scan

| Workspace | Take | Value | Time s | Peak | Ref | Fit |
|---|---|---|---|---|---|---|
| soviet-anthem | `SovietAnthemV3A2/20261012-021844-0abd6b55/intermediate/SovietAnthemV3A2-shot@shot_01.1-0.0.mp4` | 0.578 | 0.04 | 0.68 | 1 | full |
| cinematic-showcase | `templates/minimax/dialogue-short/20261213-004230-cb03e5d4/intermediate/MiniMaxH3SitcomShort-shot@shot-15.0-0.0.mp4` | 0.536 | 0.21 | 0.97 | 1 | full |
| cinematic-showcase | `templates/minimax/dialogue-short/20261212-232926-c3744e17/intermediate/MiniMaxH3SitcomShort-shot@shot-12.0-0.0.mp4` | 0.445 | 0.29 | 0.58 | 1 | centre-0.7 |
| cinematic-showcase | `templates/minimax/dialogue-short/20261212-144523-79a6e263/intermediate/MiniMaxH3SitcomShort-shot@shot-05.0-0.0.mp4` | 0.407 | 2.58 | 0.45 | 1 | cover |
| cinematic-showcase | `templates/minimax/dialogue-short/20261212-164652-2561fb7e/intermediate/MiniMaxH3SitcomShort-shot@shot-01.0-0.0.mp4` | 0.290 | 7.92 | 0.46 | 1 | full |
| cinematic-showcase | `templates/minimax/dialogue-short/20261212-051051-52af8b98/intermediate/MiniMaxH3SitcomShort-shot@shot-05.0-0.0.mp4` | 0.289 | 1.62 | 0.42 | 1 | cover |
| cinematic-showcase | `templates/minimax/dialogue-short/20261212-205147-9058f64b/intermediate/MiniMaxH3SitcomShort-shot@shot-08.0-0.0.mp4` | 0.283 | 0.04 | 0.95 | 2 | full |
| h3-quality | `H3Ladder_L0_544_int4_t4_sage/20261013-035349-fa5ef3b5/intermediate/H3Ladder_L0_544_int4_t4_sage-shot@cold_open.0-0.0.mp4` | 0.274 | 0.04 | 0.35 | 1 | upper-0.5 |

### Highest opening readings in the scan

| Workspace | Take | Value | Time s | Peak | Ref | Fit |
|---|---|---|---|---|---|---|
| cinematic-showcase | `templates/minimax/dialogue-short/20261212-232926-c3744e17/intermediate/MiniMaxH3SitcomShort-shot@shot-12.0-0.0.mp4` | 0.605 | 0.25 | 0.56 | 1 | centre-0.7 |
| cinematic-showcase | `templates/minimax/dialogue-short/20261213-004230-cb03e5d4/intermediate/MiniMaxH3SitcomShort-shot@shot-15.0-0.0.mp4` | 0.390 | 0.17 | 0.75 | 1 | full |
| cinematic-showcase | `templates/minimax/dialogue-short/20261212-205147-9058f64b/intermediate/MiniMaxH3SitcomShort-shot@shot-08.0-0.0.mp4` | 0.228 | 0.00 | 0.85 | 2 | full |
| cinematic-showcase | `templates/minimax/dialogue-short/20261212-172221-97255e82/intermediate/MiniMaxH3SitcomShort-shot@shot-02.0-0.0.mp4` | 0.223 | 0.00 | 0.51 | 2 | full |
| cinematic-showcase | `templates/minimax/dialogue-short/20261212-051051-52af8b98/intermediate/MiniMaxH3SitcomShort-shot@shot-05.0-0.0.mp4` | 0.185 | 1.62 | 0.28 | 1 | cover |
| cinematic-showcase | `templates/minimax/dialogue-short/20261212-221813-e91f6bd2/intermediate/MiniMaxH3SitcomShort-shot@shot-10.0-0.0.mp4` | 0.126 | 0.75 | 0.24 | 3 | cover |
| h3-quality | `H3Ladder_S3_L7_sp_s42/20261017-194310-d7e37556/intermediate/H3Ladder_S3_L7_sp_s42-shot@cold_open.0-0.0.mp4` | 0.110 | 0.25 | 0.21 | 1 | upper-0.5 |
| cinematic-showcase | `templates/minimax/dialogue-short/20261212-181042-e020c60f/intermediate/MiniMaxH3SitcomShort-shot@shot-03.0-0.0.mp4` | 0.103 | 0.50 | 0.19 | 1 | cover-upper |

CPU per take (decode + score, no synthetic): median 1.26 s, max 6.93 s over 133 takes.
