# Composite probe: an actor's matte laid over a new place (#2248, stage #2259)

2026-12-26 (the run ids are UTC, 12-27). lem, dw at `2aece81c` (v0.29.0-alpha.1), two RTX 3090s, for every job. The
composites were made outside dw with `bench/composite_probe.py` (commit `9a5b5746`) on an Apple M4 Pro's CPU. Everything
is in workspace `probe-2248`.

**Verdict on the edge (Don, by eye, 2026-12-26, on #2248): it holds, long loose hair included, and he would use it.** He
could still tell that the backgrounds were replaced, and thinks it is their style. The rest of this record is what was made,
how, and what was measured; it makes no claim of its own about how anything looks. The comparison under "A background made to
match the shot" is not covered by that verdict.

## What to look at

Every file is 960x544, 24 fps, 124 frames, and carries its foreground's own sound. `raw` is the matte as decoded; `soft` is
the matte shrunk 2 px and feathered 1 px.

| foreground | background | raw | soft |
|---|---|---|---|
| 1, fast motion | still | `asset:uploads/composite/fg1-still-raw.mp4` | `asset:uploads/composite/fg1-still-soft.mp4` |
| 1, fast motion | clip | `asset:uploads/composite/fg1-clip-raw.mp4` | `asset:uploads/composite/fg1-clip-soft.mp4` |
| 2, head turn | still | `asset:uploads/composite/fg2-still-raw.mp4` | `asset:uploads/composite/fg2-still-soft.mp4` |
| 2, head turn | clip | `asset:uploads/composite/fg2-clip-raw.mp4` | `asset:uploads/composite/fg2-clip-soft.mp4` |
| 3, long loose hair | still | `asset:uploads/composite/fg3-still-raw.mp4` | `asset:uploads/composite/fg3-still-soft.mp4` |
| 3, long loose hair | clip | `asset:uploads/composite/fg3-clip-raw.mp4` | `asset:uploads/composite/fg3-clip-soft.mp4` |

To compare with: `asset:uploads/composite/fg1-still-swap.mp4`, foreground 1 put into the still's place by a Ref2VA
environment swap, with its original sound put back.

The composites do no light or colour match and add no shadow: the blend is the foreground's own colour over the background,
by the matte. The swap repaints the whole picture, the actor included.

## Inputs

All three foregrounds are H3-generated, 960x544, 24 fps, 124 frames (5.17 s), with 32 kHz stereo sound and a locked camera.

| | asset | what it shows |
|---|---|---|
| foreground 1 | `asset:bench/1946/performer.mp4` | A full-length performer in a yellow T-shirt and black shorts on a teal studio backdrop. Arms overhead near frame 15, a profile step near 50, arms and legs wide near 85, a crouch near 108. |
| foreground 2 | `asset:bench/2203/performer.mp4` | A close-up of a performer with short silver hair and a yellow sweater on a teal backdrop. The head turns near frames 86 to 104. |
| foreground 3 | `asset:composite/fg3-long-hair.mp4` | New, take 1, no retry. A waist-up performer with very long loose auburn hair and a green cardigan in a cluttered studio, a hand through the hair near frame 20. Quiet: -48 dBFS mean. |
| still | `asset:places/spillway-crest-dawn.png` | 2688x1536, cropped to fill 960x544. A walkway along the top of a dam at dawn. |
| clip | `asset:composite/bg-river-path.mp4` | New, take 1, no retry. An empty riverside path, with trees, blowing leaves and glinting water moving. Its own sound isn't used. |

**Why that still.** It looks straight along a walkway at eye level, with floor across the lower half, so a full-length
standing actor has somewhere to stand. `places/spillway-dam-exterior-dawn` and the lawn still were looked at and suit that less.
Neither background was chosen for the framing of foregrounds 2 and 3, which are cut off at the chest and waist.

## The shrink and feather setting: 2 px, 1 px

Chosen on foreground 1 over the still, then used unchanged for all three. Shrink is a grey erosion (each matte pixel takes
the lowest value within 2 px, a 5x5 square) and feather is a Gaussian blur of radius 1 px after it. Tried: raw, 1/1, 2/1,
2/2 and 3/1.5, viewed at frames 0, 15, 46 and 85. The raw matte keeps a thin line of the old teal backdrop round the actor,
and 1/1 keeps a faint one. 2/1 is the smallest setting tried where I saw none in those frames.

## Matte levels

BEN3 mattes from `templates/matte-video`, decoded from its mp4 to 8-bit grey. There is no hand-drawn truth, so "should be
background" and "should be actor" are read off the matte itself: pixels further than a margin from any pixel on the other
side of half. A whole region the matte gets wrong by more than half is therefore not caught here. "Off" is the distance from
0 in the background and from 255 in the actor, over all 124 frames.

| matte | margin | region | pixels | mean off | 99th percentile | worst pixel | exact |
|---|---|---|---|---|---|---|---|
| foreground 1 | 24 px | background | 54,874,989 | 0.0 | 0 | 3 | 99.99% |
| | | actor | 594,421 | 0.0 | 0 | 0 | 100.0% |
| | 6 px | background | 58,838,125 | 0.001 | 0 | 26 | 99.89% |
| | | actor | 2,658,481 | 0.026 | 1 | 121 | 98.33% |
| foreground 2 | 24 px | background | 34,783,578 | 0.0 | 0 | 36 | 100.0% |
| | | actor | 18,687,261 | 0.009 | 0 | 125 | 99.9% |
| | 6 px | background | 38,942,335 | 0.019 | 0 | 118 | 99.69% |
| | | actor | 22,825,130 | 0.02 | 0 | 127 | 99.46% |
| foreground 3 | 24 px | background | 42,721,214 | 0.003 | 0 | 83 | 99.93% |
| | | actor | 12,785,657 | 0.005 | 0 | 116 | 99.86% |
| | 6 px | background | 46,248,304 | 0.033 | 0 | 123 | 99.51% |
| | | actor | 16,129,091 | 0.082 | 1 | 120 | 98.77% |

- At 24 px, foreground 1's actor region is mostly torso: the arms, hands and legs are too thin to be that far from an edge.
  The 6 px rows are there for them.
- So video encoding doesn't lift the background off 0 or pull the actor off 255 in any amount that shows as a mean. The
  worst pixels are isolated.
- Seen in the mattes: on foreground 1 at frame 95 there is a dark hole at one hand, and part of the hand is missing from the
  composites. On foreground 3 at frame 20 the raised, motion-blurred hand is partly transparent.

## Time per frame

On the M4 Pro's CPU, one process, 960x544. Not lem's CPU, and decode and encode are outside these figures.

| step | ms per frame |
|---|---|
| blend | 3.3 to 3.6 over the 12 composites |
| shrink 2 + feather 1 (PIL) | 17.4 to 18.0 over the 6 `soft` ones |
| raw matte | nothing to refine |

The refine time follows the shrink: 8.6 ms at 1/1, 17.4 at 2/1, 17.5 at 2/2, 29.5 at 3/1.5. On lem, a matte job took 21 to
23 s start to finish, and the swap 929 s, 807 s of it denoising.

## Jobs

All in `probe-2248`, all succeeded, each with a note naming its arm.

| job | arm | output |
|---|---|---|
| `c0b862ba1155` | matte of foreground 1 | `templates/matte-video/20261227-035629-a75dc0ed/final/MatteVideo-matte.0-0.0.mp4` |
| `de61cd3a6527` | matte of foreground 2 | `templates/matte-video/20261227-035651-8fe010b2/final/MatteVideo-matte.0-0.0.mp4` |
| `79ed61dd61e0` | matte of foreground 3 | `templates/matte-video/20261227-040426-8358f830/final/MatteVideo-matte.0-0.0.mp4` |
| `ff2c4265be9c` | foreground 3, seed 2248 (`templates/minimax/video-with-audio`) | `templates/minimax/video-with-audio/20261227-035711-8c26e139/final/MiniMaxH3-text_to_video_audio.0-0.0.mp4`, kept as `asset:composite/fg3-long-hair.mp4` |
| `6b4ea576655e` | background clip, seed 2249 (same template) | `templates/minimax/video-with-audio/20261227-040313-e0f78689/final/MiniMaxH3-text_to_video_audio.0-0.0.mp4`, kept as `asset:composite/bg-river-path.mp4` |
| `655ca364c776` | swap of foreground 1 into the still, seed 2248 (`templates/minimax/composable-references`) | `templates/minimax/composable-references/20261227-040433-bafacdec/final/MiniMaxH3Ref2VAVideo-video_reference_to_video_audio.0-0.0.mp4` |
| `48e7a1687c7e` | foreground 1's sound put back on the swap (`bench/workflows/composite-probe-swap-audio.json`, `pair_audio`, `fit: "video"`) | `CompositeProbeSwapAudio/20261227-042109-260a5294/final/CompositeProbeSwapAudio-swap_with_sound.0-0.0.mp4`, uploaded as `asset:uploads/composite/fg1-still-swap.mp4` |

## Checks on the files

- **Size and length:** all 13 decode to 960x544, 24 fps, 124 frames.
- **Sound:** each composite's audio stream is copied, and its decoded samples hash the same as its foreground's. The swap's
  is encoded again by `pair_audio`, so its hash differs; it lines up with foreground 1's at zero lag (correlation 0.998, level
  within 0.03 dB).
- **Picture:** at frames 0, 20, 62 and 95 each composite shows its foreground's actor in the new place. In the swap the
  poses match foreground 1's at frames 15, 50, 85 and 108. The nearest street lamp's pole, whole at frame 0, is
  mostly gone from frame 15 on.

## A background made to match the shot (#2269)

2026-12-27 (UTC), lem at `23abe482`, `cuda:0`, 960x544, 24 fps, 124 frames. Foreground 3 over a background clip written for
it, composited twice in dw. **This doesn't say which looks better.** Compare with S1's `asset:uploads/composite/fg3-clip-soft.mp4`,
the same foreground and matte setting over a river path that wasn't written for it.

| what | file |
|---|---|
| background as made | `asset:composite/fg3-matched-as-is.mp4` |
| background adjusted with `grade` first | `asset:composite/fg3-matched-graded.mp4` |
| the background alone | `asset:composite/bg-greenhouse-matched.mp4` |

**The background's prompt** repeats foreground 3's style words and asks for its soft neutral daylight from the left, eye level,
waist-up framing and soft focus, in an empty greenhouse cafe with a locked camera. Take 1, no retry. The full prompt is in the
job.

**The grade** was set by eye, on the background only: `exposure` -0.2, `contrast` 0.92, `saturation` 0.82, `temperature` 0.12.
A first try (-0.35, 0.9, 0.8, 0.15, with `highlights` -0.3) was dropped because it greyed the window's whites. Both
composites use shrink 2 and feather 1, and the graded one reuses the first one's matte.

| job | arm | output |
|---|---|---|
| `9312042c7514` | background clip, seed 2250 (`templates/minimax/video-with-audio`) | kept as `asset:composite/bg-greenhouse-matched.mp4` |
| `3dd1bc14a447` | as made: `templates/composite-video`'s steps, run inline | `CompositeVideo/20261227-073504-7add7663/final/CompositeVideo-composite.1-0.0.mp4` |
| `6003fcaae2d7` | the dropped grade | not kept |
| `bdb1862536fc` | graded | `CompositeVideoGraded/20261227-073629-37ae6876/final/CompositeVideoGraded-composite.1-0.0.mp4` |
| `4cd24c2847a8` | the same steps with only a still, `asset:places/spillway-crest-dawn.png` | `CompositeVideo/20261227-073529-6f50a9ec/` |

**Times for the templates' `cost`:** the matte and composite took 27.6 s with a background clip and 23.9 s with a still, so
`composite-video` declares 0.5 minutes. The matte alone (`79ed61dd61e0`) took 23.1 s, so `matte-video` declares 0.4.

## Running it again

`$DIR` holds the downloaded clips and mattes.

    python bench/composite_probe.py levels --matte fg1=$DIR/fg1-matte.mp4 --margin 24
    python bench/composite_probe.py composite --foreground $DIR/fg1.mp4 --matte $DIR/fg1-matte.mp4 \
        --background $DIR/still.png --shrink 2 --feather 1 --out $DIR/fg1-still-soft.mp4
