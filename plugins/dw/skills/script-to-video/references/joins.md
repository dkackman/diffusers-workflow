# Script to video: cutaway, lead-in and bridge joins

Part of the `script-to-video` skill; step 2's per-shot `join` says when to
read this. Every join is composed from separate runs of existing templates,
joined in the cut by `concat_videos`. Nothing in a template reads `join`: it
tells you which shot is a shot's **source**, and what to render first.

**Joining two finished LTX-2.5 clips with a new one between them?** Go to
*LTX bridge: A, bridge, B* below; it is complete on its own.

The cutaway and lead-in recipes are written for `dw:minimax-h3`. An LTX-2.5
re-entry works the same way, through `templates/ltx2/image-to-video` from the
same still.

## Taking a frame off a finished shot

The cutaway and lead-in start from a still off a shot that already rendered. That is a
one-step run of the `get_last_frame` (or `get_first_frame`) task, reading the
shot's file by reference:

```json
{
    "id": "shot-frame",
    "steps": [
        {
            "name": "frame",
            "task": {
                "command": "get_last_frame",
                "arguments": { "video": "output:<shot file>" }
            },
            "result": { "content_type": "image/png", "role": "intermediate" }
        }
    ]
}
```

Pass the still on as `{"location": "output:<frame file>"}` (or `keep_output`
it and use `asset:`). It cannot be a step inside the shot's own run: there is
no step between two entries of one `for_each` list (`workflows` guide,
`for_each`).

## Cutaway: A, B, C

A is the scene, B the insert (B-roll, a reaction, a detail), C the return.
C's source is **A**, not B.

1. Render A.
2. Render B as its own shot: a `continue` off A (A's last frame into
   `templates/minimax/image-to-video`) or a fresh `cut`, whichever the script
   asks. Real B-roll is usually a cut.
3. Render C from A: `get_last_frame` of `output:<A>`.
   - A silent or action C: that still as `image` into
     `templates/minimax/image-to-video`.
   - A talking C: `templates/minimax/dialogue-short` with the same cast
     references (portraits and voices) as A, so the voice carries; one
     frame alone does not carry a voice.
   - C's prompt opens on A's `ending_state`, never on B's.
   - For a C that has to pick up motion mid-action, A's tail can go in as a
     video reference instead (`templates/minimax/chain-video-continuity`'s
     pattern): it keeps motion and audio context, at the cost of a
     reference slot and the VRAM that clip takes. It is an option, not the
     recipe.
   - **When A or C speaks, never pass A's whole clip** as that reference:
     pass only a short window of A's frames before the cut (its replayed
     opening trimmed off C), or no video reference. The whole clip risks C
     copying A's mouth motion, costs about 4.4x a pass, and pulls C back to
     A's angle. Measures and the window recipe: `dw:minimax-h3`'s
     `references/cuts.md`, *Visual memory at a cut*. The rule is about finished
     takes: a silent grey block-out goes in whole, for its camera
     (`minimax-h3/references/blockout.md`).
4. `concat_videos` A, B, C in **story order**. Both seams are real picture
   cuts, so their `hard_cut` record is honest.
5. Check the re-entry by comparing A's last frame with C's first
   (`get_output_frames` on each), not seam 2: seam 2 is B into C, a cut that
   is meant to jump.

## Lead-in: B into C

B's last frame is C's first frame. **Render the target first**: C before B.

1. Render C.
2. `get_first_frame` of `output:<C>`.
3. Render B with `templates/minimax/first-and-last-frame`: `image` is B's
   own opening (the source shot's last frame, or a still), `last_image` is
   C's first frame. When B has no fixed opening, use
   `templates/minimax/last-frame-only` (`last_image` alone).
4. `concat_videos` B, C in story order. The seam is pinned by construction,
   so its `hard_cut` skipping `seam_frame_jump` costs nothing; look at B's
   last frame and C's first with `get_output_frames` anyway.

Keep a lead-in short (the 124-frame floor or near it): the interpolation
between two pinned frames drifts mid-shot over a long B.
Bridging every other shot of a continuous take this way was probed and
is not a rule: `dw:minimax-h3`'s `references/cuts.md`, *Probed, not a rule:
odd shots, then bridges*.

## LTX bridge: A, bridge, B

A and B are finished clips. The bridge is a new LTX-2.5 clip that opens on a
frame of A and ends on a frame of B, and either frame can be inside its clip.

Before you start, check that A and B have the same `fps`, `width` and
`height` (`get_gallery_metadata`, `media`). If they don't, read *Limits*
first.

Pick A's **out frame** (the last frame of A to keep) and B's **in frame** (the
first frame of B to keep). Both are frame numbers counted from 0, not seconds;
`get_output_frames` with `at: ["frame:96"]` shows one. The blocks below use
out frame 96, in frame 24 and 24 fps: replace them with yours.

**1. Take both stills in one run.**

```json
{
    "id": "bridge-stills",
    "steps": [
        {
            "name": "out_frame",
            "task": {
                "command": "get_frame",
                "arguments": { "video": "output:<clip A>", "frame_index": 96 }
            },
            "result": { "content_type": "image/png", "role": "intermediate" }
        },
        {
            "name": "in_frame",
            "task": {
                "command": "get_frame",
                "arguments": { "video": "output:<clip B>", "frame_index": 24 }
            },
            "result": { "content_type": "image/png", "role": "intermediate" }
        }
    ]
}
```

A negative `frame_index` counts from the end (-1 is the last frame), but step
4 needs A's out frame as a count from the start.

**2. Render the bridge** with `templates/ltx2/keyframes`, passing:

- `first_image`: `"output:<out_frame file>"`, and `last_image`:
  `"output:<in_frame file>"`. Each is a plain string: this template adds the
  `{"location": ...}` wrapper itself.
- `frame_rate`: the clips' own rate. The template's default is 24.
- `width` and `height`: the clips' own size.
- `num_frames`: the bridge's length, `8k + 1` (121 is about 5 s at 24 fps).
- `prompt`: the action that leads from the first still to the last.

**3. Check it before cutting it in.** The same check serves any single clip
from `templates/ltx2/keyframes`: read "the bridge" as that clip. Run
`detect_cuts` on the bridge and read the `cuts` list in its JSON:

```json
{
    "id": "bridge-check",
    "steps": [
        {
            "name": "cuts",
            "task": {
                "command": "detect_cuts",
                "arguments": { "video": "output:<bridge>" }
            },
            "result": { "content_type": "application/json" }
        }
    ]
}
```

One entry means no hard jump was found. A second entry whose `detail.reason`
is `content` is a jump inside the bridge, at that entry's `start_frame`.
**`detect_cuts` misses dissolves, and no warning tells you the bridge
jumped**: the job succeeds either way, so judge by the list. So also look
across the clip with `get_output_frames` (`count: 12`) for a fade or a wipe
from one picture to the other. If you find any of these, render again with
another `seed` or a prompt that describes the move between the two stills.

The job can carry a warning about the *length* of the entries: `under 22
frames, so padded to 124 from almost nothing`, or `split near-equally` on a
bridge over 345 frames. A jump in a short bridge usually brings the first one,
but so does a bridge under 22 frames with no jump. Ignore its advice here
(merge a cut, `replace_cuts`): it is for re-rendering cuts on H3, and nothing
in the bridge is padded or changed.

**4. Trim and join.** A keeps frames 0 to its out frame, so its `num_frames`
is the out frame **plus one**. B starts on its in frame and runs to its end.

```json
{
    "id": "bridge-join",
    "steps": [
        {
            "name": "a",
            "task": {
                "command": "trim_video",
                "arguments": {
                    "video": "output:<clip A>",
                    "start_frame": 0,
                    "num_frames": 97
                }
            },
            "result": { "content_type": "video/mp4", "role": "intermediate" }
        },
        {
            "name": "b",
            "task": {
                "command": "trim_video",
                "arguments": { "video": "output:<clip B>", "start_frame": 24 }
            },
            "result": { "content_type": "video/mp4", "role": "intermediate" }
        },
        {
            "name": "join",
            "task": {
                "command": "concat_videos",
                "arguments": {
                    "videos": [
                        "previous_result:a",
                        "output:<bridge>",
                        "previous_result:b"
                    ],
                    "trim_frames": 1,
                    "fps": 24
                }
            },
            "result": { "content_type": "video/mp4", "role": "final" }
        }
    ]
}
```

- `trim_frames: 1` drops the first frame of the bridge and of B. The bridge
  opens on A's out frame and B opens on the bridge's last frame, so without it
  each would show twice.
- `fps` is the rate all three share. Without it the join stops with an error
  on clips that have sound, and LTX clips do.

Look at both joins with `get_output_frames` (`seams: true`) and listen across
them.

### Limits

- **One frame rate.** A, the bridge and B must share it. `concat_videos`
  re-times any clip whose rate isn't `fps`, with an `fps_overrides_input`
  warning: its picture plays faster or slower, and its sound doesn't follow.
  When A and B differ, give one of them the other's rate before step 1:
  render it again at that rate, or convert it in an editor and upload it. If
  neither is possible, use one clip's rate for the bridge and `fps`, and tell
  the user the other clip will change speed.
- **One size.** `concat_videos` refuses mixed frame sizes, and the bridge's
  `width` and `height` must be multiples of 32. A 1920x1080 pair can't take a
  bridge directly (1080 isn't one): first resize both clips,
  each with `video_frames`, `resize_rescale` to the new size, then `pair_audio`
  with `fit: "video"` to put its sound back. `resize_rescale` stretches, so
  keep the shape: 1024x576 is 16:9.
- **One shape.** A still whose shape isn't the bridge's is scaled and
  centre-cropped, so the framing jumps at that join.
- **Sound.** LTX writes its own soundtrack for the bridge, so the background
  sound can change at both joins.
- **One end can be a new picture** instead of a clip's frame: pass it as
  `first_image` or `last_image`, take only the other still in step 1, and
  leave the missing clip out of step 4.

## Render order and re-rolls

- Render order follows the sources, not the story: a lead-in's target goes
  before the lead-in, and a cutaway's return waits only on A.
- **Re-rolling C invalidates B** when B leads into C: B is re-rendered off
  the new C's first frame, and the quote names both.
- Re-rolling A invalidates any C that continues from it and any cutaway
  taken off it; quote them with A.
- A forced re-render counts as an attempt against the dependent shot's
  three-attempt budget.
- A title or chapter card is `text_card` at the cut's width and height, then
  `stills_to_video`; it joins like any other clip.
- A title or lower third over the footage is `text_overlay` on the clip or the
  finished cut, timed with `start_seconds`, `end_seconds` and `fade_seconds`.
- Captions are one `text_overlay` on the finished cut, its `captions` a list of
  `{text, start, end}` in seconds or a whole `transcribe_audio` result with
  `timestamps`. Read the transcript first, and pass a corrected list when the
  words matter.
- These are separate shots, so `concat_videos` is the assembly, not a splice:
  "never splice a re-rolled segment into a chain" still holds for chains.
