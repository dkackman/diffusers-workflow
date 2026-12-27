# A grey block-out as the camera reference

Part of the `minimax-h3` skill. **Optional, and the last thing to try.** A
block-out is a rough grey 3D clip of the shot: plain figures in a plain room,
filmed by the camera you want. H3 gets it as `<Video 1>` and takes the camera,
the framing, the places and the timing from it, and nothing of its look.

dw doesn't render 3D. You write the Blender script and **the user's own
Blender** runs it.

## When

Use it only when the camera or the places must be exact, and only after these:

1. Camera words with a place card (`references/cuts.md`, *A place card holds
   the set*).
2. A short window of the last take (`references/cuts.md`, *Visual memory at a
   cut*).
3. Then the block-out.

**No Blender, no block-out.** If the user can't run one, stay with the place
card and put the camera and the places in words.

It needs four files on the server (`upload_asset`, `keep_output`): a portrait
of each of the two people, a still of the room from this shot's own camera,
and the clip.

## 1. The clip

Write a script for the user to run with `blender -b -P <script>.py`, and look
at what comes back before using it. The clips that ran:

- 640x352, 24 fps, 141 frames, no sound.
- A plain room holding only the furniture the shot needs, in plain greys.
- Two plain grey figures, **one light and one dark**, so the prompt can say
  which is whom. The seated one stayed still, a hand on each thigh. The
  standing one held for the first second, slid 2.0 m from frame 24 to 102, and
  held to the end.
- One camera at standing chest height, 60 to 64 degrees across, with a small
  hand-held sway: the aim point moved by 2 to 3.5% of the picture. No pan, zoom
  or cut.
- **One more frame with the figures hidden**, from the same camera. The room
  still is made from it.

The renders came out darker than their script asked for. The takes didn't.

## 2. The room still

Run `templates/flux3/image-edit` with the empty frame as `image` and an
`instruction` that keeps the camera, the lens and the framing. This one ran, at
`seed` 42:

```text
Turn this plain grey 3D model of a room into a photograph of the finished room. Keep the camera, the lens and the framing exactly as they are, and keep every object at its own place, size and angle. The sofa is sage-green wool with square arms. The low table at the bottom of the picture is dark walnut with nothing on it. The door is plain oak with a white frame and a black lever handle, closed. The walls are matt cream plaster with white skirting boards, and the floor is pale oak boards. Soft overcast daylight falls from a window behind the camera. Nobody is in the room. Add no other furniture, pictures, rug, lamps, plants or text.
```

`cuts.md` says not to ask Klein's edit for a reverse card. This is different:
there Klein has to turn the view around, and here the empty frame already has
the right camera and only its surfaces change. Compare the still with the empty
frame, and try another seed or plainer words if anything moved. Two of the three
stills were right first time; the third took three tries.

## 3. The workflow

No template sets `canvas_short_edge`, so change a copy of
`templates/minimax/composable-references` (`get_workflow`, edit, then
`validate_workflow`).

**Take `cost` and `vram_estimate` out of the copy.** Both were measured without
these changes, and with them left in dw refuses the workflow as too big for a
24 GB card. Leave everything else not shown here as it is.

In `variables`, set `num_frames` and add the second portrait and the room
still. Pass your own files for all four names when you run it:

```json
{
    "subject": "asset:cast/<first>",
    "subject2": "asset:cast/<second>",
    "card": "asset:places/<room-from-this-camera>",
    "motion": "asset:<blockout-clip>",
    "num_frames": 141,
    "width": 960,
    "height": 544
}
```

**Keep `width` 960 and `height` 544 explicit.** Without them the 352 below also
becomes the output size, and nothing reports an error.

In the step's `pipeline.configuration`, add `configs` beside `component_type`.
It has the clip read at its own size, not scaled up to the default 768:

```json
{
    "configs": {"canvas_short_edge": 352}
}
```

In the step's `pipeline.arguments`, replace `references`. The pictures come
before the video, in the order the prompt numbers them:

```json
{
    "references": [
        {
            "reference_type": "diffusers.modular_pipelines.minimax_h3.MiniMaxH3ImageReference",
            "from_file": "variable:subject"
        },
        {
            "reference_type": "diffusers.modular_pipelines.minimax_h3.MiniMaxH3ImageReference",
            "from_file": "variable:subject2"
        },
        {
            "reference_type": "diffusers.modular_pipelines.minimax_h3.MiniMaxH3ImageReference",
            "from_file": "variable:card"
        },
        {
            "reference_type": "diffusers.modular_pipelines.minimax_h3.MiniMaxH3VideoReference",
            "from_file": "variable:motion",
            "fps": 24,
            "audio": null
        }
    ]
}
```

The clip goes in whole. The rule against passing a whole earlier clip
(`references/cuts.md`) is about finished takes, which bring their own look,
angle and mouth movement. A silent grey clip is there for its angle.

## 4. The prompt

It has to say what each picture and the clip is for, which grey figure is whom,
that the camera is as in `<Video 1>`, and that no grey figure or bare surface
appears. **Read left and right off the clip, not the floor plan**: a reverse
camera swaps them. The figure only slides, so put the walk in words. The prompt
that ran, on a reverse view of a sofa and a door:

```text
subject_definitions:
<Picture 1> is Dana, a woman with shoulder-length copper-red hair and small gold earrings, in a camel wool coat over a black crew-neck top. The portrait stops at the chest: below it she wears black trousers and black ankle boots.
<Picture 2> is Chet, a man with short dark hair greying at the temples, in a navy suit jacket, a white shirt and a dark red tie. The portrait stops at the chest: below it he wears navy suit trousers and black leather shoes.
<Picture 3> is the room seen from this shot's own camera, with nobody in it: a sage-green sofa, a low dark walnut table, a plain oak door, cream walls and a pale oak floor. It is the background of the shot, at the same angle and framing.
<Video 1> is a camera and staging reference: a plain grey 3D model of the shot. The light grey figure on the sofa marks Dana's place, and the dark grey figure marks Chet's. It carries the camera, the framing, the places and the timing only.

detailed_description:
The target video is in realistic photographic style. [Shot 1]
CHANGE: The camera is as in <Video 1>: the same place, angle, lens and framing, and the same small hand-held drift at the same moments. It looks across the low table at the sofa and the door in the wall behind it. Dana (<Picture 1>) sits on the left half of the picture, on the sage-green sofa, facing the camera, where the light grey figure sits in <Video 1>. Behind her are the back of the sofa and, above it, a bare cream wall. She sits upright with her feet flat on the floor and her knees together, and a hand resting on each thigh. She breathes quietly, blinks, and her fingers shift once on her knee; she stays seated. Chet (<Picture 2>) starts on the right half of the picture, further back, standing in front of the closed oak door with his arms at his sides. For the first second he stands still. Then he walks forward past the end of the sofa, towards the camera and slightly to the right, along the path and at the pace of the dark grey figure in <Video 1>, which only slides; Chet walks it: three unhurried steps, heel then toe, his knees bending, his weight passing from one foot to the other and his arms swinging a little opposite his legs. At about four seconds he sets his feet side by side and stops at the right of the picture, nearer the camera than Dana, with the bare cream side wall behind him, his arms relaxed and his hands open at his sides. He stands there to the end. Neither of them speaks, and both faces are in view all through the shot. The edge of the low walnut table crosses the bottom of the picture in front of Dana. Soft overcast daylight falls on their faces from behind the camera.
PRESERVE: Dana is exactly the woman in <Picture 1> and Chet is exactly the man in <Picture 2>, with the same faces, hair and clothes in every frame. The portraits' grey backdrops, poses and framing are not reused. The sofa, table, door, walls and floor look as they do in <Picture 3>. Nothing of the look of <Video 1> appears: no grey figures, no smooth blank heads, no block noses, no bare grey surfaces.
Consistency: one continuous shot with no cut or flicker; two people only, and the furniture never moves.

overall_soundscape:
A quiet room: faint traffic outside, three footsteps on wooden boards, the rustle of a suit jacket. No voices.

non_diegetic_music:
None.
```

## Cost

- **About 40% more time** than the same shot without the clip: 733 to 765
  seconds against 528 to 545 at one seed, on an RTX 3090.
- **dw's quote will be too high.** It doesn't read `canvas_short_edge`, so it
  prices the clip at the default size. Quote it, and say so.
- **Expect a memory warning.** Every run was projected at 24.41 GB on a 24 GB
  card, and none ran out.

## What held, and the limits

Six takes with a block-out, three cameras at two seeds, against six with the
same people, a place card and the camera in words:

| | With the block-out | Words and a place card |
|---|---|---|
| Camera as asked | 6 of 6 | 5 of 6 (a second reader: 3 of 6) |
| Furniture on the right side | 18 of 18 | 16 of 18 |

**These counts missed the pass mark the probe set beforehand.** Don watched the
takes and accepted the block-out as an optional technique, no more than that.
Tell the user these limits before spending on one:

- **One room, one pair of people, two seeds.** One action, one take each.
- **Weaker faces in one wide take.** Both people scored lower than without the
  block-out in the wide shot at one seed. In the other ten of twelve
  comparisons the block-out was better or no more than 0.05 lower. No take of
  either kind had a median at the face check's match line.
- **Stiff arms.** The walking figure's arms hang through the walk, most of all
  on the wide and reverse shots.
- **About 40% more time**, as above.
- **A smudge in one of the six takes** (reverse, seed 1947): a soft blue-grey
  patch on the wall beside the seated woman, cause unknown. Look for one in
  every take (`get_output_frames`) before you keep it.
- **A ghost figure in a seventh take**, run later (reverse, seed 12345): a
  blue-grey second figure behind the walking man, moving with him, its head
  edge, hand and shoes showing. The prompt's "no grey figures" was in place.
  It is easy to miss in a small frame: `crop` around each walking person, at
  the start, middle and end.
- **Both faults came from the reverse camera**: 2 of its 3 takes (seeds 1947
  and 12345), against 0 of 4 on wide and side. That is too few takes to say the
  angle is the cause.
- **Redo a take that shows a ghost. Don't use it.**
- **Run only at 960x544 and 141 frames.** Nothing is known about any other size
  or length.
- **What 352 does to a face isn't known.** Both kinds of take ran with it.
