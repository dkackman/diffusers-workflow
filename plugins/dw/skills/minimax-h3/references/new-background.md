# A new place behind an actor

Part of the `minimax-h3` skill. Two routes put an actor somewhere else:

- **Swap** (`templates/minimax/composable-references`): the clip as the sole
  video reference and a CHANGE/PRESERVE prompt. H3 repaints the whole picture,
  so the light fits the new place, and the actor is redrawn too.
- **Composite** (`templates/composite-video`): a matte of the clip, then the
  actor's own pixels and sound over a still or a clip. Nothing is redrawn. It
  takes about half a minute for a 5 s clip at 960x544; a swap of the same clip
  took about 15.

## Composite: what holds

The matte's edge was judged by eye and passed on three H3 clips, long loose
hair included, over a still and over a clip. A plain backdrop is not needed.
The new backgrounds could still be told from the shots, probably by their
style.

## Composite: choosing the background

**Untested.** This follows from that verdict; nobody has measured it.

1. Generate the background to match the shot. Use H3 again for an H3 clip and
   repeat its style words. Ask for the same light direction and warmth, camera
   height, shot size and background blur. Write an empty place and a locked
   camera.
2. Use a clip rather than a still when the place would really move: leaves,
   water, traffic.
3. Adjust by hand with the `grade` task, on the background or the finished
   composite, still or clip. It changes tone, not style. It cannot measure one
   picture and match another, so this is a hand adjustment, not a match.
4. Finish both halves together: `film_grain` or `apply_lut` over the
   composite.
5. If the light on the actor gives it away, use the swap.

## Composite: limits

- The camera in the clip is locked, or the background clip moves the same way.
  Nothing tracks it.
- A hole in the matte stays a hole. Look at the matte the run saves.
- The actor keeps the light they were shot in and casts no new shadow.
- `shrink` 2 and `feather` 1 were chosen at 960x544; a larger clip may need
  more. Shrinking can thin fine hair; 0 and 0 keep the matte as it came.
