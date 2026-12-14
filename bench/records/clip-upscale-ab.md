# A 2x upscale of the user's clip: Kandinsky VSR 2.0 vs LTX IC-LoRA vs a plain resize (#1938)

One H3 clip upscaled 2x through `templates/kandinsky6/upscale-clip`,
`templates/ltx2/upscale-clip` and a plain resize, each at its template defaults,
so each output is what a user gets. This is the A/B behind the routing of
"upscale this clip 2x" (#1934 stage C).

**Verdict (Don, by eye, 2026-12-13): Kandinsky is the route.** Don watched the
three finals side by side and confirmed that LTX ages the face. "Upscale this clip
2x" goes to `kandinsky6/upscale-clip`. `ltx2/upscale-clip` stays named as the
alternative: more invented detail, may redraw faces, about 3x faster. The H3 arm
is enough, and no real-footage arm was run.

Run 2026-12-13 on lem, an RTX 3090 (24 GB), with dw at develop @ d18debfa, in
workspace `ab-1938`. The runs were done by claude-opus-5-5 via anthropic (lead,
build session for #1938).

## Setup

- **Source.** `asset:k6up/h3-25fps-432x240-121f.mp4`, an H3 clip: 432x240, 25 fps,
  121 frames, with audio. Every arm returned 864x480 at 121 frames.
- **Kandinsky.** `kandinsky6/upscale-clip` on VSR 2.0 (revision `8e0e442f`), defaults.
- **LTX.** `ltx2/upscale-clip`, defaults.
- **Plain resize.** An inline `fit_to_model` (stretch) to 864x480.

## Results

| Arm | Job | Wall time | GPU memory (sampled reserved / allocated) | Host committed peak |
|---|---|---|---|---|
| `kandinsky6/upscale-clip` | `ea1751b74905` | 273 s (warm load; denoise 240 s, 30 passes, compiled) | 22.9 GB / 9.4 GB | 23.1 GB |
| `ltx2/upscale-clip` | `4b543e4c67fe` | 89 s (cold load 28 s; denoise 45 s, 8 passes) | 20.5 GB / 13.2 GB | 27.5 GB |
| plain resize | `709150d67a2b` | 7 s | none | shared worker |

The GPU figures are the worker's memory samples, not a true high-water mark. Both
models fit a 24 GB card. The template's own memory figure for VSR 2.0 is being
corrected separately (#1961).

`compare_outputs` against the plain resize, at frames 10, 60 and 110:

| | Full frame PSNR / SSIM | Face crop `[520,20,240,240]` PSNR / SSIM | Fine-band (2-8 px) Y energy vs resize |
|---|---|---|---|
| Kandinsky | 31.4 dB / 0.939 | 31.2 dB / 0.933 | about 1.5x |
| LTX | 22.4 dB / 0.779 | 22.1 dB / 0.702 | about 2.0x |

## What differs

- **Kandinsky** is the same picture as the source, only sharper. Eyes, lashes,
  earrings and the poster text are crisper, with no change to identity, the cup or
  the background.
- **LTX** adds more detail, but re-generates the content. The woman's face ages
  and drifts (deeper lines, a new mark on her left cheek in every frame), and the
  cup's contents and the posters behind her are redrawn. Its PSNR against the
  resize is 9 dB lower, which agrees.
- **The plain resize** is soft, but faithful.

## Not run

No real-footage clip was on lem: every candidate asset checked by frame was
AI-generated. Don ruled on the H3 arm alone, since H3 clips are this feature's
main input.
