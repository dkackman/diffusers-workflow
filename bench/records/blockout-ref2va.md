# A grey block-out as the camera reference: MiniMax-H3 probe (#2089 stages S5, #2260, and S6, #2261)

**Status: the pilot's three arms have run, one camera at one seed. Don's verdict: pending.** The runs are under *Runs*.
The record is an agent's (claude-opus-5-6, anthropic).

## Question

Two people in one room, seen from the far side. Does a rough grey 3D clip of the shot, passed as `<Video 1>`, hold the camera, the places and the timing better than words do? And does a picture of the room from that same camera add anything over a general place card?

| Arm | References | What it tests |
|---|---|---|
| A | two people, the place card | words alone for the camera and the places |
| B | A, and the block-out clip as `<Video 1>` | the clip |
| C | B, with that camera's room still in place of the place card | the matching background |

S6 ran the **reverse** camera at seed 1946, 960x544, 141 frames, `canvas_short_edge` 352 (S4's pass, `reference-size-ref2va.md`), in the order B, A, C. The other two cameras are built and rendered but no arm is planned on them.

## The block-out

`bench/blockout/room.py` holds the layout, the cameras and the Blender calls. `blender -b -P bench/blockout/room.py` writes six files into `bench/blockout/outputs/` (ignored by git), and they become assets under `bench/2089/` in workspace `probe-2089`:

| Camera | Clip | Empty room |
|---|---|---|
| wide | `blockout-wide.mp4` | `blockout-wide-empty.png` |
| side | `blockout-side.mp4` | `blockout-side-empty.png` |
| reverse | `blockout-reverse.mp4` | `blockout-reverse-empty.png` |

Clips are 640x352, 141 frames, 24 fps, no sound. An empty still is frame 1 of its clip with the figures hidden.

The script was written for Blender 4.5 LTS and also sets what 5.x asks for. No agent machine has Blender, so Don rendered the six files, in Blender 5.3.1, with the script exactly as it landed in dd8e74d7. Before that, the setting names were checked against Blender's 4.5 and 5.0 source, and the framing with `bench/blockout/preview.py`, which casts rays at the same solids. `tests/test_bench_blockout_room.py` holds the framing to the claims below.

### The renders, as looked at

All three clips read 640x352, 141 frames, 24 fps on the server. Their first and last frames, and the reverse clip's middle one, were checked against the tables below: the furniture, both figures and the slide are where the layout puts them, and the empty stills have no figures.

Two things differ from what the script was meant to give. Neither was worth a second render:

- **They are dark.** Every grey comes out well below the script's value, and the standing figure is close to black. The two figures are still easy to tell apart and the shapes read. If an arm comes out dim, look here first.
- **The wide view has a shadow edge** running level across the window wall at half the window's height, in the clip and the still. The reverse view, the one S6 runs, has none.

### Layout

Metres. x is east, y is north. The room runs from x -3 to 3 and y -2.5 to 3.5, with walls 2.9 high and no ceiling (no camera sees over a wall).

| Thing | Where |
|---|---|
| Sofa | middle of the room, x -0.6 to 1.6, y -0.87 to 0.15; it faces north, its back to the door wall |
| Low table | in front of the sofa, x 0 to 1, y 0.75 to 1.25, 0.43 high |
| Door | south wall, x -2.4 to -1.5, 2.05 high |
| Window | north wall, x -2.3 to -0.9 |
| Seated figure, light grey | on the sofa at (0.5, -0.32), facing north, a hand on each thigh; doesn't move |
| Standing figure, dark grey, 1.80 m | slides from (-1.9, -1.4), by the door, to (-1.2, 0.5), past the sofa's west end; faces the way it slides, arms at its sides |

The slide is 2.0 m, eased, over frames 24 to 102. The figure stands still for the first second and the last 1.6 seconds.

### Cameras

| Camera | At (x, y, z) | Aimed at | Across | Sway, width / height | In frame |
|---|---|---|---|---|---|
| wide | (2.45, -2.2, 1.6) | (-0.75, 0.25, 0.8) | 64° | 2.7% / 2.3% | from behind the sofa, looking north-west: both figures from behind or in profile, the table, the window |
| side | (2.75, 0.15, 1.45) | (-1, -0.2, 0.82) | 62° | 3.2% / 2.7% | looking west: the seated figure in profile, the standing one passing behind, the door at the left edge |
| reverse | (0.9, 3.2, 1.4) | (-0.4, -0.6, 0.85) | 60° | 3.4% / 2.2% | looking south from the window wall: both faces, the sofa, the door, the table's edge at the bottom |

Sway is how far the hand-held movement shifts the aim point over the clip, as a share of the picture. The wide and reverse cameras face opposite walls.

In the reverse view the seated head sits about 30% of the way across. The standing head goes from 69% to 83% as the figure comes forward, and grows by about two thirds. Both faces are in view throughout.

## References

| Slot | Asset | What it is |
|---|---|---|
| `<Picture 1>`, seated | `asset:cast/dana-face.png` | Dana: a woman, head and shoulders, plain grey backdrop |
| `<Picture 2>`, standing | `asset:cast/chet-face.png` | Chet: a man, head and shoulders, plain grey backdrop |
| `<Picture 3>`, A and B | `asset:bench/2089/place-card.jpg` | the room, no one in it |
| `<Picture 3>`, C | `asset:bench/2089/room-reverse.jpg` | the room from the reverse camera, no one in it |
| `<Video 1>`, B and C | `asset:bench/2089/blockout-reverse.mp4` | the block-out |

Both people were already in the workspace, so no cast still was needed. Both are 2048x2048 photographs with nothing in hand and nothing behind them. The portraits stop at the chest, so the prompts give the rest of the clothes.

The place card and the room stills, all on Klein at seed 42 in workspace `probe-2089`:

| Asset under `bench/2089/` | Job | Tries | Seen |
|---|---|---|---|
| `place-card.jpg` | `b35e4b524da9` | 3 | sofa at an angle, table in front, the door to its right in the wall behind; no window in the picture. The sofa stands nearer that wall than in the block-out |
| `room-reverse.jpg` | `a8036806e6bc` | 1 | the render's framing; sofa, table edge and door in place |
| `room-wide.jpg` | `474247831eab` | 1 | the render's framing; sofa back, table and window in place. The shadow edge didn't carry over |
| `room-side.jpg` | `a899f97f1483` | 3 | the render's framing; door, sofa and table in place. The sofa's back and seat have seams the render doesn't have |

The room stills are 640x352, the size of their renders. The tries that were dropped:

- **Place card**, `f17827460e79` and `ef8905a7a657`: both mirrored the room, with the door to the left of the sofa as you face it. The block-out and the arm prompts have it to the right, so arms A and B would have had a picture that contradicts them. The first prompt asked for a view along the sofa with the door and the window in opposite walls; the second also put the door past the sofa's far end. The one below says which side of the picture each thing is on and leaves the window out.
- **Side still**, `865b2c9c43bd` added a corner and a strip of window at the right edge, after an instruction that mentioned a window out of frame. `c5605dd6ff84` ruled those out but turned half the sofa's back into a low wall. The instruction below says the whole shape is one sofa.

### Place card (prompt)

`templates/flux3/text-to-image`, 1344x768, seed 42:

```text
A photograph of an empty living room in a modest flat, taken at eye level with a wide lens. On the right side of the picture, in the wall behind the sofa, is a plain oak door with a white frame and a black lever handle, closed. To the left of the door stands a three-seat sofa in sage-green wool with square arms, seen at an angle from its right-hand end, its back towards the same wall with open floor between them. In front of the sofa, at the left of the picture, is a low rectangular table in dark walnut with four straight legs and nothing on it. The walls are matt cream plaster with white skirting boards, and the floor is pale oak boards. Soft overcast daylight comes from a window behind the camera, out of the picture. Nobody is in the room. No window in the picture, no pictures on the walls, no rug, no lamps, no plants, no text.
```

### Room stills (edit instructions)

`templates/flux3/image-edit`, seed 42, one per camera, each on that camera's own empty render. None asks for the view to turn: Klein gives back the original view when asked (`place-card.md`).

Reverse, on `asset:bench/2089/blockout-reverse-empty.png`, saved as `room-reverse.jpg`:

```text
Turn this plain grey 3D model of a room into a photograph of the finished room. Keep the camera, the lens and the framing exactly as they are, and keep every object at its own place, size and angle. The sofa is sage-green wool with square arms. The low table at the bottom of the picture is dark walnut with nothing on it. The door is plain oak with a white frame and a black lever handle, closed. The walls are matt cream plaster with white skirting boards, and the floor is pale oak boards. Soft overcast daylight falls from a window behind the camera. Nobody is in the room. Add no other furniture, pictures, rug, lamps, plants or text.
```

Wide, on `asset:bench/2089/blockout-wide-empty.png`, saved as `room-wide.jpg`:

```text
Turn this plain grey 3D model of a room into a photograph of the finished room. Keep the camera, the lens and the framing exactly as they are, and keep every object at its own place, size and angle. The sofa, seen from behind, is sage-green wool with square arms. The low table beyond it is dark walnut with four straight legs and nothing on it. The window has a white frame and four panes, with a pale overcast sky outside. The walls are matt cream plaster with white skirting boards, and the floor is pale oak boards. Soft overcast daylight comes in through the window. Nobody is in the room. Add no other furniture, pictures, rug, lamps, plants or text.
```

Side, on `asset:bench/2089/blockout-side-empty.png`, saved as `room-side.jpg`:

```text
Turn this plain grey 3D model of a room into a photograph of the finished room. Keep the camera, the lens and the framing exactly as they are, and keep every object at its own place, size and angle. The big shape at the bottom left is one long sofa seen from its end, all of it sage-green wool: its long straight back runs from the bottom left corner of the picture to the middle, its seat is to the right of the back, and its far arm is square. The low table at the bottom right is dark walnut with nothing on it. The door at the left edge is plain oak with a white frame and a black lever handle, closed. The far wall is one bare flat wall that runs unbroken to the right edge of the picture, with no corner and no window. The walls are matt cream plaster with white skirting boards, and the floor is pale oak boards. The light is soft, even overcast daylight from the right. Nobody is in the room. Add no other furniture, pictures, rug, lamps, plants or text.
```

## Runs (S6, #2261)

`bench/workflows/blockout-two.json` runs all three arms, with the prompts below word for word (checked against each job's stored workflow). They ran in the order B, A, C on lem, both cards RTX 3090 24 GB, all three on `cuda:1`: dw 0.29.0-alpha.1, develop eacb7261, workspace `probe-2089`, seed 1946. Seconds:

| Arm | Seed | Job | Run id | Card | Wall | Load | Encode | Denoise | Decode | Peak sampled VRAM |
|---|---|---|---|---|---|---|---|---|---|---|
| B | 1946 | `92f123cb6e42` | `20261227-062028-79c966ed` | cuda:1 | 712.9 | 4.7 | 54.6 | 621.0 | 25.4 | 20572 MB |
| A | 1946 | `956fe5442ccb` | `20261227-063251-a19a65e4` | cuda:1 | 538.8 | cached | 45.0 | 467.3 | 23.0 | 23448 MB |
| C | 1946 | `5f8f3cbbbcc3` | `20261227-064149-f5e6e672` | cuda:1 | 748.2 | cached | 55.6 | 667.0 | 23.0 | 23548 MB |

- The three arms took 2000 s, about 33 minutes, against the 25 the plan expected.
- Adding the clip cost 154 s of denoise in B and 200 s in C, over A's 467 s.
- **Don't rank the arms by VRAM.** The figure is the most the worker had reserved at a memory event. There are few events per job, and between them it isn't seen. A's and C's highest fall at the step into decode, when under 500 MB was in use, so they are memory held over and not what the arm needed. All three fit the card.

### What each arm shows

Read by the agent from sampled frames of each take. "Matches" means against the block-out clip.

| Read | A | B | C |
|---|---|---|---|
| Camera angle matches | no | yes | yes |
| Sofa on the right side | yes, left of the door, but whole and near the middle of the picture | yes | yes |
| Table on the right side | no: whole, at the lower left, not across the front of Dana | yes | yes |
| Door on the right side | yes, behind and right of the sofa, but further right than the clip's | yes | yes |
| Block shapes or grey clay | no | no | no |
| Stiff mannequin arms | no, a small swing | yes, they hang straight through the walk | yes, they hang straight through the walk |
| The slide became a walk | no slide to copy; he walks | yes | yes |

- **A** takes the place card's view: the room at an angle, a corner and a strip of ceiling in the picture. Chet ends in front of the door, not the bare side wall, with his feet cut off by the frame.
- **B and C** keep the clip's framing from the first frame to the last. Chet starts just right of the door and ends right and nearer, as the grey figure does.
- No arm came out dim, though the clip is dark.
- Not asked for: a wall socket in all three, the edge of a second door at the right in A, and a small wooden thing behind the sofa's arm in C.

### Faces

`templates/face-drift-check` (task `analyze_face_drift`) against each portrait, 8 samples per clip. Difference is from A's median. The task calls a face a match at 0.363.

| Arm | Person | Job | Frames with a face | Median | Lowest | Difference from A |
|---|---|---|---|---|---|---|
| A | Dana | `abdaededc168` | 8 of 8 | 0.166 | 0.034 | |
| A | Chet | `2d2061fd6ebb` | 8 of 8 | 0.236 | 0.170 | |
| B | Dana | `15c8964486e5` | 8 of 8 | 0.184 | 0.115 | +0.018 |
| B | Chet | `0aa371566686` | 8 of 8 | 0.164 | 0.099 | -0.072 |
| C | Dana | `84c7643f0a54` | 8 of 8 | 0.258 | 0.191 | +0.092 |
| C | Chet | `e7d393ff72a1` | 8 of 8 | 0.221 | 0.104 | -0.015 |

- Both faces are in view in every sampled frame, so no one is recorded as unseen.
- **Every score is under the match line, A's included**, so the low scores don't come from the clip alone. The faces are small in this framing.
- With two people in the picture, the task keeps the best match among the faces it finds in a frame. A score is therefore a ceiling for that person.
- The task also found a second face in Dana's portrait and used the largest. The portrait shows one woman, so the second is a false find.

### Side by side

`asset:bench/2089/blockout-side-by-side.png` in `probe-2089` (job `91b8dae86b60`): rows are the block-out, A, B, C; columns are frames 0, 70 and 140.

### Limits

One camera, one seed, one take per arm. Nothing here says how often an arm would do the same again, and differences between faces this small could be chance.

**Don's verdict: pending.**

## Prompts (verbatim)

Written before any arm ran, for the reverse camera. All three share the people, the places, the actions and the sound. A gives the camera in words and never mentions a video. B adds `<Video 1>`. C is B with `<Picture 3>` described as the room from this camera.

### A

```text
subject_definitions:
<Picture 1> is Dana, a woman with shoulder-length copper-red hair and small gold earrings, in a camel wool coat over a black crew-neck top. The portrait stops at the chest: below it she wears black trousers and black ankle boots.
<Picture 2> is Chet, a man with short dark hair greying at the temples, in a navy suit jacket, a white shirt and a dark red tie. The portrait stops at the chest: below it he wears navy suit trousers and black leather shoes.
<Picture 3> is the room, with nobody in it: a sage-green sofa, a low dark walnut table, a plain oak door, cream walls and a pale oak floor. It shows what the room looks like, not where this shot's camera stands.

detailed_description:
The target video is in realistic photographic style. [Shot 1]
CHANGE: The camera is at the window side of the room at standing chest height, looking across the low table at the sofa and the door in the wall behind it. It is hand-held: it stays in one spot and drifts by a small, slow, natural amount, with no pan, zoom or cut. Dana (<Picture 1>) sits on the left half of the picture, on the sage-green sofa, facing the camera. Behind her are the back of the sofa and, above it, a bare cream wall. She sits upright with her feet flat on the floor and her knees together, and a hand resting on each thigh. She breathes quietly, blinks, and her fingers shift once on her knee; she stays seated. Chet (<Picture 2>) starts on the right half of the picture, further back, standing in front of the closed oak door with his arms at his sides. For the first second he stands still. Then he walks forward past the end of the sofa, towards the camera and slightly to the right: three unhurried steps, heel then toe, his knees bending, his weight passing from one foot to the other and his arms swinging a little opposite his legs. At about four seconds he sets his feet side by side and stops at the right of the picture, nearer the camera than Dana, with the bare cream side wall behind him, his arms relaxed and his hands open at his sides. He stands there to the end. Neither of them speaks, and both faces are in view all through the shot. The edge of the low walnut table crosses the bottom of the picture in front of Dana. Soft overcast daylight falls on their faces from behind the camera.
PRESERVE: Dana is exactly the woman in <Picture 1> and Chet is exactly the man in <Picture 2>, with the same faces, hair and clothes in every frame. The portraits' grey backdrops, poses and framing are not reused. The sofa, table, door, walls and floor look as they do in <Picture 3>.
Consistency: one continuous shot with no cut or flicker; two people only, and the furniture never moves.

overall_soundscape:
A quiet room: faint traffic outside, three footsteps on wooden boards, the rustle of a suit jacket. No voices.

non_diegetic_music:
None.
```

### B

```text
subject_definitions:
<Picture 1> is Dana, a woman with shoulder-length copper-red hair and small gold earrings, in a camel wool coat over a black crew-neck top. The portrait stops at the chest: below it she wears black trousers and black ankle boots.
<Picture 2> is Chet, a man with short dark hair greying at the temples, in a navy suit jacket, a white shirt and a dark red tie. The portrait stops at the chest: below it he wears navy suit trousers and black leather shoes.
<Picture 3> is the room, with nobody in it: a sage-green sofa, a low dark walnut table, a plain oak door, cream walls and a pale oak floor. It shows what the room looks like, not where this shot's camera stands.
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

### C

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

### S7: the wide and side cameras

Written before any S7 run, with the sides read off each camera's clip. The people, clothes, room, actions and sound are the pilot's words; only what the camera sees is new. The reverse camera reuses the pilot's A and C above. In the wide view Dana's face is turned away and Chet's is side on, so the prompts don't ask for both faces. The place card shows a door and no window, so A's wide prompt puts the window in words and says the door is out of the picture.

#### A, wide

```text
subject_definitions:
<Picture 1> is Dana, a woman with shoulder-length copper-red hair and small gold earrings, in a camel wool coat over a black crew-neck top. The portrait stops at the chest: below it she wears black trousers and black ankle boots.
<Picture 2> is Chet, a man with short dark hair greying at the temples, in a navy suit jacket, a white shirt and a dark red tie. The portrait stops at the chest: below it he wears navy suit trousers and black leather shoes.
<Picture 3> is the room, with nobody in it: a sage-green sofa, a low dark walnut table, a plain oak door, cream walls and a pale oak floor. It shows what the room looks like, not where this shot's camera stands.

detailed_description:
The target video is in realistic photographic style. [Shot 1]
CHANGE: The camera is behind the sofa, near its right-hand end, at standing chest height, looking diagonally over the sofa's back towards the far corner of the room, with the window in the wall on the right. It is hand-held: it stays in one spot and drifts by a small, slow, natural amount, with no pan, zoom or cut. The long back of the sage-green sofa crosses the bottom of the picture, from left of the middle to the lower right corner, nearest the camera at the right. Dana (<Picture 1>) sits on the sofa just right of the middle of the picture, facing away from the camera: the back of her head, her hair and her shoulders show above the sofa's back, and her face is turned away. She sits upright with her feet flat on the floor and her knees together, and a hand resting on each thigh. She breathes quietly, blinks, and her fingers shift once on her knee; she stays seated. Chet (<Picture 2>) starts near the left edge of the picture, to the left of the sofa, standing side on in front of the bare cream wall and facing right, with his arms at his sides. For the first second he stands still. Then he walks from left to right across the back of the picture, past the far end of the sofa: three unhurried steps, heel then toe, his knees bending, his weight passing from one foot to the other and his arms swinging a little opposite his legs. At about four seconds he sets his feet side by side and stops just left of Dana in the picture, beyond the far end of the sofa, still side on and facing right, with the bare cream wall behind him, his arms relaxed and his hands open at his sides. He stands there to the end. Neither of them speaks. Chet's face is seen from the side, and Dana's is not seen. The low walnut table stands beyond the sofa at the right of the picture, in front of Dana. Above it, at the upper right, is a window with a white frame and four panes. The door is not in the picture. Soft overcast daylight comes in through the window.
PRESERVE: Dana is exactly the woman in <Picture 1> and Chet is exactly the man in <Picture 2>, with the same faces, hair and clothes in every frame. The portraits' grey backdrops, poses and framing are not reused. The sofa, table, walls and floor look as they do in <Picture 3>.
Consistency: one continuous shot with no cut or flicker; two people only, and the furniture never moves.

overall_soundscape:
A quiet room: faint traffic outside, three footsteps on wooden boards, the rustle of a suit jacket. No voices.

non_diegetic_music:
None.
```

#### C, wide

```text
subject_definitions:
<Picture 1> is Dana, a woman with shoulder-length copper-red hair and small gold earrings, in a camel wool coat over a black crew-neck top. The portrait stops at the chest: below it she wears black trousers and black ankle boots.
<Picture 2> is Chet, a man with short dark hair greying at the temples, in a navy suit jacket, a white shirt and a dark red tie. The portrait stops at the chest: below it he wears navy suit trousers and black leather shoes.
<Picture 3> is the room seen from this shot's own camera, with nobody in it: a sage-green sofa seen from behind, a low dark walnut table, a window with a white frame and four panes, cream walls and a pale oak floor. It is the background of the shot, at the same angle and framing.
<Video 1> is a camera and staging reference: a plain grey 3D model of the shot. The light grey figure on the sofa marks Dana's place, and the dark grey figure marks Chet's. It carries the camera, the framing, the places and the timing only.

detailed_description:
The target video is in realistic photographic style. [Shot 1]
CHANGE: The camera is as in <Video 1>: the same place, angle, lens and framing, and the same small hand-held drift at the same moments. It looks diagonally over the sofa's back towards the far corner of the room, with the window in the wall on the right. The long back of the sage-green sofa crosses the bottom of the picture, from left of the middle to the lower right corner, nearest the camera at the right. Dana (<Picture 1>) sits on the sofa just right of the middle of the picture, facing away from the camera, where the light grey figure sits in <Video 1>: the back of her head, her hair and her shoulders show above the sofa's back, and her face is turned away. She sits upright with her feet flat on the floor and her knees together, and a hand resting on each thigh. She breathes quietly, blinks, and her fingers shift once on her knee; she stays seated. Chet (<Picture 2>) starts near the left edge of the picture, to the left of the sofa, standing side on in front of the bare cream wall and facing right, with his arms at his sides. For the first second he stands still. Then he walks from left to right across the back of the picture, past the far end of the sofa, along the path and at the pace of the dark grey figure in <Video 1>, which only slides; Chet walks it: three unhurried steps, heel then toe, his knees bending, his weight passing from one foot to the other and his arms swinging a little opposite his legs. At about four seconds he sets his feet side by side and stops just left of Dana in the picture, beyond the far end of the sofa, still side on and facing right, with the bare cream wall behind him, his arms relaxed and his hands open at his sides. He stands there to the end. Neither of them speaks. Chet's face is seen from the side, and Dana's is not seen. The low walnut table stands beyond the sofa at the right of the picture, in front of Dana. Above it, at the upper right, is a window with a white frame and four panes. The door is not in the picture. Soft overcast daylight comes in through the window.
PRESERVE: Dana is exactly the woman in <Picture 1> and Chet is exactly the man in <Picture 2>, with the same faces, hair and clothes in every frame. The portraits' grey backdrops, poses and framing are not reused. The sofa, table, window, walls and floor look as they do in <Picture 3>. Nothing of the look of <Video 1> appears: no grey figures, no smooth blank heads, no block noses, no bare grey surfaces.
Consistency: one continuous shot with no cut or flicker; two people only, and the furniture never moves.

overall_soundscape:
A quiet room: faint traffic outside, three footsteps on wooden boards, the rustle of a suit jacket. No voices.

non_diegetic_music:
None.
```

#### A, side

```text
subject_definitions:
<Picture 1> is Dana, a woman with shoulder-length copper-red hair and small gold earrings, in a camel wool coat over a black crew-neck top. The portrait stops at the chest: below it she wears black trousers and black ankle boots.
<Picture 2> is Chet, a man with short dark hair greying at the temples, in a navy suit jacket, a white shirt and a dark red tie. The portrait stops at the chest: below it he wears navy suit trousers and black leather shoes.
<Picture 3> is the room, with nobody in it: a sage-green sofa, a low dark walnut table, a plain oak door, cream walls and a pale oak floor. It shows what the room looks like, not where this shot's camera stands.

detailed_description:
The target video is in realistic photographic style. [Shot 1]
CHANGE: The camera is at one end of the sofa at standing chest height, looking along the sofa's length to the bare cream wall at the far side of the room. It is hand-held: it stays in one spot and drifts by a small, slow, natural amount, with no pan, zoom or cut. The sage-green sofa fills the lower left of the picture, its long back running from the bottom left corner towards the middle and its seat to the right of the back. Dana (<Picture 1>) sits on the sofa left of the middle of the picture, in profile, facing right. She sits upright with her feet flat on the floor and her knees together, and a hand resting on each thigh. She breathes quietly, blinks, and her fingers shift once on her knee; she stays seated. Chet (<Picture 2>) starts further back on the left of the picture, behind the sofa and just right of the closed oak door, standing nearly side on and facing right, with his arms at his sides. For the first second he stands still. Then he walks from left to right across the back of the picture, passing behind Dana and the far end of the sofa: three unhurried steps, heel then toe, his knees bending, his weight passing from one foot to the other and his arms swinging a little opposite his legs. At about four seconds he sets his feet side by side and stops right of the middle of the picture, beyond the sofa and to the right of Dana, in profile and facing right, with the bare cream wall behind him, his arms relaxed and his hands open at his sides. He stands there to the end. Neither of them speaks, and both faces are seen from the side. The door is at the left edge of the picture. The end of the low walnut table shows in the bottom right corner, in front of Dana. Soft overcast daylight falls on their faces from the right.
PRESERVE: Dana is exactly the woman in <Picture 1> and Chet is exactly the man in <Picture 2>, with the same faces, hair and clothes in every frame. The portraits' grey backdrops, poses and framing are not reused. The sofa, table, door, walls and floor look as they do in <Picture 3>.
Consistency: one continuous shot with no cut or flicker; two people only, and the furniture never moves.

overall_soundscape:
A quiet room: faint traffic outside, three footsteps on wooden boards, the rustle of a suit jacket. No voices.

non_diegetic_music:
None.
```

#### C, side

```text
subject_definitions:
<Picture 1> is Dana, a woman with shoulder-length copper-red hair and small gold earrings, in a camel wool coat over a black crew-neck top. The portrait stops at the chest: below it she wears black trousers and black ankle boots.
<Picture 2> is Chet, a man with short dark hair greying at the temples, in a navy suit jacket, a white shirt and a dark red tie. The portrait stops at the chest: below it he wears navy suit trousers and black leather shoes.
<Picture 3> is the room seen from this shot's own camera, with nobody in it: a sage-green sofa seen from its end, a low dark walnut table, a plain oak door, cream walls and a pale oak floor. It is the background of the shot, at the same angle and framing.
<Video 1> is a camera and staging reference: a plain grey 3D model of the shot. The light grey figure on the sofa marks Dana's place, and the dark grey figure marks Chet's. It carries the camera, the framing, the places and the timing only.

detailed_description:
The target video is in realistic photographic style. [Shot 1]
CHANGE: The camera is as in <Video 1>: the same place, angle, lens and framing, and the same small hand-held drift at the same moments. It looks along the sofa's length to the bare cream wall at the far side of the room. The sage-green sofa fills the lower left of the picture, its long back running from the bottom left corner towards the middle and its seat to the right of the back. Dana (<Picture 1>) sits on the sofa left of the middle of the picture, in profile, facing right, where the light grey figure sits in <Video 1>. She sits upright with her feet flat on the floor and her knees together, and a hand resting on each thigh. She breathes quietly, blinks, and her fingers shift once on her knee; she stays seated. Chet (<Picture 2>) starts further back on the left of the picture, behind the sofa and just right of the closed oak door, standing nearly side on and facing right, with his arms at his sides. For the first second he stands still. Then he walks from left to right across the back of the picture, passing behind Dana and the far end of the sofa, along the path and at the pace of the dark grey figure in <Video 1>, which only slides; Chet walks it: three unhurried steps, heel then toe, his knees bending, his weight passing from one foot to the other and his arms swinging a little opposite his legs. At about four seconds he sets his feet side by side and stops right of the middle of the picture, beyond the sofa and to the right of Dana, in profile and facing right, with the bare cream wall behind him, his arms relaxed and his hands open at his sides. He stands there to the end. Neither of them speaks, and both faces are seen from the side. The door is at the left edge of the picture. The end of the low walnut table shows in the bottom right corner, in front of Dana. Soft overcast daylight falls on their faces from the right.
PRESERVE: Dana is exactly the woman in <Picture 1> and Chet is exactly the man in <Picture 2>, with the same faces, hair and clothes in every frame. The portraits' grey backdrops, poses and framing are not reused. The sofa, table, door, walls and floor look as they do in <Picture 3>. Nothing of the look of <Video 1> appears: no grey figures, no smooth blank heads, no block noses, no bare grey surfaces.
Consistency: one continuous shot with no cut or flicker; two people only, and the furniture never moves.

overall_soundscape:
A quiet room: faint traffic outside, three footsteps on wooden boards, the rustle of a suit jacket. No voices.

non_diegetic_music:
None.
```
