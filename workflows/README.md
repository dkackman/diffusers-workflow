# Workflows

Where to start, by what you want to make. This is the short list; the whole
catalog is on the web UI's Workflows page, in `list_workflows` over MCP, and in
the two folders here:

- [`templates/`](templates/) - one file per capability. Start here.
- [`models/`](models/) - one file per checkpoint, with the settings that make it
  fit a real card.

Ask the agent for one by name (*"run `templates/animatic` with these boards"*),
or queue it on a running server:

```bash
python -m dw.run workflows/templates/text-to-image.json prompt="a cat"
```

Minutes are the catalog's own figures for an RTX 3090 (24 GB) at each workflow's
defaults, first-time downloads not included. `validate_workflow` quotes your
machine.

## Images

| To | Workflow | Minutes |
| --- | --- | --- |
| Check that the install works (SD 1.5) | [text-to-image](templates/text-to-image.json) | 0.2 |
| Make a picture on the model this server prefers | [preferred/text-to-image](templates/preferred/text-to-image.json) | |
| Get a detailed picture from a short request | [flux3/upsample-then-generate](templates/flux3/upsample-then-generate.json) | |
| Edit a picture by instruction | [flux3/image-edit](templates/flux3/image-edit.json) | |
| Widen a picture to 16:9 or another shape | [flux3/outpaint](templates/flux3/outpaint.json) | |
| Combine several reference pictures | [flux3/multi-reference](templates/flux3/multi-reference.json) | |
| Make a set of one subject, varied one way at a time | [consistent-set](templates/consistent-set.json) | 11.5 |
| Repaint a masked area | [inpaint](templates/inpaint.json) | |
| Erase an object by name | [segment-and-remove](templates/segment-and-remove.json) | 1.2 |
| Cut out a subject on transparency | [qwen/transparent](templates/qwen/transparent.json) | |
| Upscale a picture | [upscale-spandrel](templates/upscale-spandrel.json) | 0.2 |

## Video with sound

| To | Workflow | Minutes |
| --- | --- | --- |
| Make a clip from text | [ltx2/text-to-video](templates/ltx2/text-to-video.json), [minimax/video-with-audio](templates/minimax/video-with-audio.json), [kandinsky6/text-to-video](templates/kandinsky6/text-to-video.json) | 1.8, 1.5, 3.5 |
| Animate a still | [ltx2/image-to-video](templates/ltx2/image-to-video.json), [minimax/image-to-video](templates/minimax/image-to-video.json) | |
| Draft stills, then animate the best one | [best-of-n-to-video](templates/best-of-n-to-video.json) | |
| Keep a subject and voice from references | [minimax/reference-to-video](templates/minimax/reference-to-video.json) | 7.9 |
| Make a dialogue scene with cuts | [minimax/dialogue-short](templates/minimax/dialogue-short.json) | 21.2 |
| Make a music video, song included | [minimax/music-video](templates/minimax/music-video.json) | 35 |
| Go past one clip's length | [minimax/chained-segments](templates/minimax/chained-segments.json), [ltx2/chained-segments](templates/ltx2/chained-segments.json) | 5.3, - |

## Music, speech and sound

| To | Workflow | Minutes |
| --- | --- | --- |
| Write a song or an instrumental | [minimax/music](templates/minimax/music.json), [ace-step/music](templates/ace-step/music.json) (faster, simpler) | 3.6, 0.25 |
| Speak a line in a cloned voice | [voice-clone](templates/voice-clone.json) | |
| Narrate a long text | [narration-long](templates/narration-long.json) | |
| Make a sound effect | [text-to-sound-effect](templates/text-to-sound-effect.json) | |
| Put sound effects under a clip | [video-to-sound-effects](templates/video-to-sound-effects.json) | |
| Transcribe speech | [transcribe-audio](templates/transcribe-audio.json) | |

## Work on footage you have

| To | Workflow | Minutes |
| --- | --- | --- |
| Time a storyboard before rendering any video | [animatic](templates/animatic.json) | |
| Cut shots together and score them | [assemble-and-score](templates/assemble-and-score.json) | 0.2 |
| Lay sounds at chosen seconds over a finished film | [layer-sounds](templates/layer-sounds.json) | |
| Slow a clip down or speed it up | [change-speed](templates/change-speed.json) | |
| Raise a clip's frame rate | [interpolate-frames](templates/interpolate-frames.json) | |
| Play a clip backwards | [reverse-clip](templates/reverse-clip.json) | |
| Punch in on part of a clip, or push in slowly | [punch-in](templates/punch-in.json) | |
| Shake the camera at an impact | [camera-shake](templates/camera-shake.json) | |
| Re-render a clip at twice the size | [ltx2/upscale-clip](templates/ltx2/upscale-clip.json) | 3.4 |
| Colourize black-and-white footage | [ltx2/restore-colorize](templates/ltx2/restore-colorize.json) | 2.5 |
| Pull a soft alpha matte | [ltx2/alpha-matte](templates/ltx2/alpha-matte.json) | 3.9 |
| Put a clip's subject over a new background | [composite-video](templates/composite-video.json) | 0.5 |
| Fix one region of a take | [minimax/regional-edit](templates/minimax/regional-edit.json) | 2.1 |
| Redo one bad segment of a long take | [minimax/repair-segment](templates/minimax/repair-segment.json) | 8.1 |
| Replace a performer | [minimax/replace-performer](templates/minimax/replace-performer.json) | 10.2 |
| Check that a face holds across a video | [face-drift-check](templates/face-drift-check.json) | |

## By model family

Each of these explains its templates in reading order:
[MiniMax H3 and Music 3](templates/minimax/README.md),
[MiniMax-H3-Image](templates/minimax-h3-image/README.md),
[LTX-2.5](templates/ltx2/README.md),
[Kandinsky 6](templates/kandinsky6/README.md),
[FLUX 3 Klein](templates/flux3/README.md) and
[ACE-Step](templates/ace-step/README.md).

Model weights keep their own licences, and some limit where or how you may use
them. The MiniMax H3 family's licences exclude the EU, the UK, South Korea and the
United States, outputs included; Qwen-Image-2.1 (`qwen/transparent`) and the
MMAudio sound effects are non-commercial. Read
[the terms](../docs/ATTRIBUTIONS.md#model-weights-with-their-own-terms) and the model's own page first.

To write your own, see the [Workflow Guide](../docs/WORKFLOW_GUIDE.md) and the
[task commands](../docs/TASKS.md).
