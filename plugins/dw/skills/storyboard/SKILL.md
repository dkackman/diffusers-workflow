---
name: storyboard
description: Storyboards, coverage sets and timed animatics. Use when a dw MCP server is connected and the user wants a storyboard - a set of boards (stills) for a scene drawn on FLUX 3 Klein from a character reference, a coverage set of one moment from six camera positions, boards used as the first frames of H3, LTX-2.5 or Kandinsky 6 shots (a cast still or keyframe for an H3 shot drawn on MiniMax-H3-Image when the host can run it), or a timed animatic of the boards with a scratch voice and music bed before any video is paid for.
---

# Storyboards on a dw server

A board is a still that says what a shot will look like before a video model
is paid for. This skill draws the boards on FLUX 3 Klein, builds a coverage
set of one moment, hands boards to a video family as start frames, and cuts
them into a timed animatic. It does not pick a video family's template or
size: that family's skill does, and its rules win. Camera and look words come
from `cinematography`; the shot list's fields from `script-to-video`.

## Before anything

This skill is written for dw `0.30.0-alpha.1`; `get_server_info`'s `plugin` says whether that is current.

1. `get_server_info`: Klein needs a CUDA card (`flux3-klein`'s rules apply:
   16 steps, no guidance, sides in multiples of 16, gated license). Board
   sheets, coverage sets and animatic boards stay on Klein.
2. Boards must be on the server: `keep_output(name, asset_name="boards/<scene>-NN")`
   after each draw. Leave the extension off - the engine adds the file's own
   (Klein writes `.jpg`) - and cite `asset:boards/<scene>-NN.jpg` later.
3. All boards of one animatic share one size: keep the same first reference,
   whose aspect ratio sets the board's, for every board of the scene.

## The request (three boards or more)

Three or more boards are a request: one ledger in the workspace that says
which draw is each board's keeper and what is left. Open it once the shot
list is saved, before the first draw (`script-to-video/references/request.md`
has the rules). One or two boards need none.

1. `save_prompt` each board's text as `<project>/board-NN` (`NN` the shot's
   `id`), and pass `prompt:<project>/board-NN` to both `validate_workflow`
   and `run_workflow`, never the text inline.
2. `set_request(request="<project>", title=..., goal=..., prompt=<the
   user's ask, verbatim>, revision=0, why="boards for <scene>", items=[...])`,
   one item per board, in order: `{"key": "board-NN", "title": ...,
   "workflow": <the board's template>, "arguments": {<its text argument>:
   "prompt:<project>/board-NN"}, "estimate_minutes": <plan.estimate.minutes>}`.
   The request id and keys are lower-case letters, digits and `-`.
3. Draw each board with `run_workflow(..., request="<project>/board-NN",
   note=...)`.
4. `get_request("<project>")` shows each board's `status`, `result` and
   attempts, and the request's `spent_minutes` and `remaining_minutes`: read
   the total there (wall-clock minutes, not GPU time). To keep a board, write the
   plan back with `set_request` at the `revision` it read, every item as
   read, and that board's `accepted: {"job": "<job id>"}`: not `set_note`.
   New boards alone are `set_request(request=..., revision=..., why=...,
   item={...})`, or `item=[{...}, ...]` to append many in one call; a key
   that exists or repeats refuses the whole call. Changing an existing board
   stays a whole-plan write.
5. Before redrawing or judging any board, `get_request` and read its `notes`
   (the user's, from the request page, job page or gallery), and `get_job`
   each earlier attempt for the `rejected:` lines in its `note`. When you
   reject a board, `set_note` its `run_dir` with its note plus a new line
   `rejected: <reason> - <correction>`
   (`script-to-video/references/beat-review.md`).

## 1. Draw the boards (Popcorn shape)

Higgsfield's Popcorn (the concept only; no code is borrowed) draws a whole
scene's boards from reference images in one pass. Here that is
`templates/flux3/multi-reference`: `images` is the character and location
references in order, and the `instruction` names each one by position, "image
one" the character, "image two" the location. It draws up to eight boards
per scene. Call the template once per board and keep the same references and
`seed` so the cast and place hold; the instruction changes the camera and the
action only, in `cinematography`'s `shot_size`, `move` and `light` words.
Use the set's place card (`asset:places/<set>`, `script-to-video` step 3)
as the location image, so the boards and the shots draw the same room.
A costume change: see *A costume change* in `minimax-h3/references/per-character.md`
(an outfit portrait's item id is `cast-<name>-<outfit>`).

- One idea per board: the single state a frame can show, as in the shot list.
- Past eight boards, split the scene. A scene that needs more has several
  beats and wants a second reference set.
- A board is a draw, not a promise. Look at it (`get_output_image`) against
  the reference before it goes anywhere else.
- To change one board and hold the rest, `templates/flux3/image-edit` with
  an instruction naming only the change.

## 2. Coverage of one moment (Shot Board shape)

Shot Board (MIT) names six cuts that cover any moment: establishing, medium,
face close-up, over-the-shoulder, insert and low angle. Pick the hero board
first - the one that best shows the moment - then redraw the other five from
it with `templates/flux3/multi-reference` or `image-edit`, the hero as
"image one". `references/coverage-set.md` has the six, what each frames, and
the instruction pattern. The eight-board cap holds across the set.

## 3. A board as a start frame

A board that passes review becomes a shot's first frame. The video family's
skill picks the template and size; the board must match that size, so resize
it first rather than letting the pipeline crop a face off.

For an H3 shot, a cast still or keyframe that will be filmed can instead be
drawn on the `minimax-h3-image` skill when `validate_workflow` passes its
host-RAM check (CUDA, about 70 GB of host RAM): that skill sizes it for the
H3 template. On a smaller host, or for a board sheet, it stays on Klein.

| Family | Template | Board goes in |
| --- | --- | --- |
| H3 | `templates/minimax/image-to-video` | `image` |
| LTX-2.5 | `templates/ltx2/image-to-video` | `image` |
| Kandinsky 6 | `templates/kandinsky6/image-to-video` | `image` |

Write that shot's prompt to say what happens next, not what the board
already shows. The board fixes the first frame only; later frames may drift
from it, so check the last frame (`get_output_frames`) against the board.
After the shots exist, `templates/face-drift-check` measures whether the
character's face held. A scene longer than one clip takes its shape (cuts, a
chain or a bridge) from the `long-form` skill before its boards are drawn.

### When the camera must be exact: a grey block-out (optional, H3)

A board fixes one frame. A **block-out** is a rough grey 3D clip of the shot
that H3 follows as a video reference, so it carries the camera, the places and
the timing for the whole length. It isn't the animatic (step 4): that holds the
boards as stills to judge the edit, and never goes into a render.

Try it last, after camera words with a place card and after a window of the
last take. dw doesn't render 3D: you write the script and the user's own
Blender runs it. No Blender: stay with the place card.

Tested on one room, one pair of people and two seeds, at 960x544 and 141 frames
only. It takes about 40% more time, arms come out stiff, one wide take had
weaker faces, one take in six had an unexplained smudge on a wall, and a later
take had a blue-grey ghost figure behind the walking man. Both faults came from
the reverse camera (2 of its 3 takes, 0 of 4 on wide and side), too few to blame
the angle. Redo a take that shows a ghost; don't use it. It missed its probe's
pass mark, and Don accepted it as optional. Settings, JSON, prompt and all the
limits: `minimax-h3/references/blockout.md`.

## 3b. Boards for a match cut

Same framing, same person, a new world each cut. Cast and seed hold the
person, not the framing; for that, edit board 1 instead of redrawing. Draw
board 1, then one edit per later board with
`templates/minimax-h3-image/multi-reference` (CUDA, host-RAM check as above;
else `flux3-klein`) at the video size, `images` = `[board 1, cast face]`, and a
prompt of the form: "Keep the framing of <Picture 1> exactly ... She is the
woman from <Picture 2> ... Replace everything else in <Picture 1> with
<the new world>." Head size and position then match board 1; six worlds
(western, space, musical, medieval, underwater, blizzard) each landed on the
first seed. To change one thing only (add a hat), a single-reference edit of
board 1 ("change only the hat") keeps the rest. Check the boards side by side
before any video. Each board then becomes a shot's first frame (section 3).

To show time passing, use the same framing twice: a loaf on the step, then the
step empty. Edit board 1 with an instruction naming only the change ("remove
only the loaf; the step is empty"). Removing the subject hasn't been tried for
this, so compare the two boards first. Craft guidance, not measured.

## 4. Animatic

Boards, a scratch voice and a music bed cut into one timed clip, cheaply, to
judge pacing and order before video. `references/animatic.md` has the recipe:
`templates/generate-speech` for the voice, `templates/minimax/music` for the
bed, then `templates/animatic` with the boards, one duration per board and
the soundtrack. Change a duration and re-run: it costs seconds, not GPU
hours. When the boards carry dialogue, its *Timing lines to boards* section
lets the measured lines set the holds and places each line on its board.

## Run and judge

`validate_workflow`, quote `plan.estimate`, `run_workflow`, `wait_for_job`,
`get_job`. A template's `subfolder` sorts what it writes: `final` for the
deliverable (the animatic), `intermediate` for scratch. Boards you keep as
assets are the deliverable of the drawing pass; set `"role": "intermediate"`
on a board that is only a step toward a hero. Read a project's shot list with
`get_prompt("<project>/shots")` (`list_prompts` finds the project). Judge boards
with `get_output_image` and the animatic with `get_output_frames`. Judge a set
of boards with one `compare_outputs`: up to 16 stills tile in one near-square
grid, each tile named with its position.

## Not in scope

- Video generation, the cut and the score of the final film: the family
  skills, `script-to-video` and `series-episodes`.
- Layout by box from a short request (`flux3-klein`'s `layout-boxes` is by
  hand).
- Sound timed to the picture beyond the animatic. The template holds boards
  and does not move audio, but dialogue lines can be timed to boards with
  `references/animatic.md`'s *Timing lines to boards* recipe: measure the
  lines, derive the holds, and place the lines with `mix_audio` `offsets`.

## Sources

`dw:flux3-klein`, `dw:cinematography`, `dw:script-to-video`; Higgsfield
Popcorn (concept only) and Shot Board (MIT) for the two shapes;
*How to Become an AI Film Director* (Alex Prompter) for time passing in 3b;
`workflows/templates/animatic.json`; `docs/TASKS.md` (`stills_to_video`).
