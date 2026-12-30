# Klein outpaint: a clean box edge (#2012, #2325)

Stage A of #2325, plan v1 (#2336). Can FLUX.3 Klein extend a picture without a visible band where the original meets the new area? #2012 found the arm Don preferred but not a shippable one, and its record was never written, so it is here first. #2336 then tried two remedies on that arm: a CPU tone correction, and a community outpaint LoRA. Both together left no box edge flagged on any of the four sources, but **the tone measure failed its own check against Don's eye**, so the numbers decide nothing and Don judges the sheet. #2345 (plan v3) then ran the winning pair, LoRA plus correction, on two new seeds and four new pictures.

## #2012: which arm

Run in workspace `probe-2012` (deleted from lem on 2026-12-26), with dw at develop `278ddf1d` and the kit at `7482ab1c`: 20 jobs, four sources by five arms, seed 2012. FLUX Fill was not run (no download was approved). `K` is Klein edit with no mask, `Z-base` Z-Image inpaint; `mb` pads with a blurred mirror, `flat` with the mean colour; `u` upsamples the prompt, `v` sends it verbatim.

Centre drift MAE / PSNR / seam / haze:

| source | `K-mb-u` | `K-mb-v` | `K-flat-u` | `K-flat-v` | `Z-base` |
|---|---|---|---|---|---|
| astronaut | 6.64 / 25.68 / 1.09 / 0.28 | 5.48 / 29.11 / 1.10 / 0.26 | 6.50 / 27.15 / 1.19 / 0.28 | 5.77 / 28.64 / 1.14 / 0.26 | 2.13 / 36.87 / 3.39 / 0.40 |
| cat | 6.15 / 29.85 / 2.00 / 0.15 | 4.70 / 32.25 / 1.60 / 0.12 | 6.87 / 28.96 / 2.07 / 0.16 | 5.57 / 30.74 / 2.14 / 0.13 | 1.72 / 40.55 / 3.82 / 0.21 |
| dog | 16.52 / 19.71 / 1.84 / 0.40 | 10.86 / 22.77 / 1.38 / 0.12 | 7.93 / 26.32 / 1.12 / 0.54 | 11.63 / 22.16 / 1.30 / 0.46 | 3.75 / 32.10 / 7.64 / 0.53 |
| mug | 6.05 / 29.62 / 1.04 / 0.16 | 5.91 / 30.68 / 1.02 / 0.15 | 6.55 / 27.93 / 0.94 / 0.16 | 7.00 / 29.18 / 0.97 / 0.13 | 2.99 / 35.86 / 13.02 / 0.05 |

**Don's verdict (2026-12-19):** mask-less Klein beats Z-Image inpaint, which invents a different scene in the pad. `K-mb-v` is the preferred arm; the upsampler bought nothing visible. It is not shippable: every Klein arm has a tonal band at the box edge, vertical strips on astronaut and cat and a horizontal line low on dog and mug, strongest on the flat arms. `seam` misses that band, so a tone-step measure was owed.

## #2336: tone correction and the LoRA

Run on 2026-12-30, on lem (2x RTX 3090), with dw at develop `0e9bf20a` and diffusers 0.44.0.dev0. Eight renders, about 3 minutes of GPU time. The kit is `bench/outpaint_pad.py`, `outpaint_score.py`, `outpaint_tone.py` and `bench/arms/outpaint-2325.json`.

### Vendor facts

| Fact | Value | Source |
|---|---|---|
| LoRA | `ausboss/FLUX-3-Image-Klein-Outpaint-LoRA` @ `b12111c044be18b2004875270e735c27ff5524c4` | the repo |
| File | `flux-3-image-klein-outpaint.safetensors`, 160,697,104 bytes, sha256 `25385da7f6bfac0c18513e52729dc29f96cda543f0d086df9e5dda3842dede83` | the repo |
| Licence | FLUX Kommunity License, accepted for this private probe only (#2325 Q3) | the plan |
| Settings | distilled Klein, strength 1.5, 16 steps, CFG 1, pad `#808080` | the card |
| Instruction | "Outpaint the image: replace the solid gray areas with a seamless continuation of the scene, keeping the existing picture unchanged." | the card |
| Claim | plain Klein moved the picture in 36 of 40 runs; with the LoRA 15 of 16 stayed within 2 px | the author |

**Key check: passed.** 516 of 516 LoRA tensors match a Klein module by name and shape. Klein's config is gated, so this used the class defaults, on diffusers 0.43.0. On lem no LoRA job warned of unmatched keys.

### Arms

Sources astronaut, cat, dog and mug (`SOURCES` in `outpaint_pad.py`), all inside the LoRA's trained 45-93% coverage. Seed 2012 and 16 steps on every render.

| Arm | Pad | Prompt | LoRA | Jobs (astronaut, cat, dog, mug) |
|---|---|---|---|---|
| `K-mb-v` | mirror blur | #2012's, verbatim | none | 8a9476a2fca5, 7030f6140562, 5c8f36c75b92, 5c9268a9e8e3 |
| `K-lora` | flat grey | the card's instruction | strength 1.5 | 93093e842c6d, 43ca6a54a937, 98707708a033, 8f838a633b6a |
| `K-mb-v-corr`, `K-lora-corr` | - | - | - | none: `outpaint_tone.py` on the raw outputs above |

### The measure check: failed

The tone step is the mean L\* 8-40 px outside a box edge minus the same inside it, on the composite, less the same step on the uncorrected raw. An edge is flagged at 1.0 or more. The rule was that it must flag the six edges Don named, on plain `K-mb-v`, before any other arm was scored.

| edge Don named | mean | worst segment | flagged |
|---|---|---|---|
| astronaut left | -0.06 | -1.90 | **no** |
| astronaut right | +1.55 | +4.58 | yes |
| cat left | -2.01 | -3.44 | yes |
| cat right | -0.03 | -2.16 | **no** |
| dog bottom | -1.90 | -6.67 | yes |
| mug bottom | -1.32 | -3.13 | yes |

Catching the two misses needs a threshold of 0.03, which flags every edge, so the allowed adjustment was not used and the threshold stayed at 1.0. A strip that changes sign along the edge averages to nothing. The worst 64 px segment at 1.9 would flag all six and mug top, but that was seen after the numbers: a lead for a later measure, not a pass. The plan didn't say mean or worst; the mean was chosen before scoring.

### Results

Every composite is the canvas's size, and the source is byte-identical inside the box.

| source | arm | canvas size, box identical | drift MAE / PSNR | seam | haze | shift px | tone step L\*: mean (worst; composite only) |
|---|---|---|---|---|---|---|---|
| astronaut | `K-mb-v` | 1568x880, yes | 5.47 / 29.03 | 1.09 | 0.26 | 0.7 | left -0.1 (-1.9; +0.4)<br>right +1.6 (+4.6; +2.0) **flagged** |
| astronaut | `K-mb-v-corr` | 1568x880, yes | 3.13 / 30.22 | 1.06 | 0.26 | 0.7 | left -0.1 (-1.1; +0.3)<br>right -0.1 (-0.7; +0.5) |
| astronaut | `K-lora` | 1568x880, yes | 4.13 / 31.13 | 1.09 | 0.24 | 0.4 | left -0.6 (-1.4; -0.1)<br>right +0.8 (+2.4; +1.4) |
| astronaut | `K-lora-corr` | 1568x880, yes | 2.52 / 32.28 | 1.09 | 0.24 | 0.4 | left -0.1 (-0.5; +0.4)<br>right -0.0 (-0.6; +0.6) |
| cat | `K-mb-v` | 1264x704, yes | 5.03 / 31.64 | 1.45 | 0.12 | 0.3 | left -2.0 (-3.4; -5.7) **flagged**<br>right -0.0 (-2.2; -1.5) |
| cat | `K-mb-v-corr` | 1264x704, yes | 1.73 / 39.38 | 1.04 | 0.12 | 0.3 | left +0.1 (+0.3; -3.6)<br>right -0.1 (-0.4; -1.6) |
| cat | `K-lora` | 1264x704, yes | 6.97 / 28.94 | 1.52 | 0.09 | 0.1 | left -0.5 (+1.9; -6.9)<br>right -0.1 (-1.3; -4.1) |
| cat | `K-lora-corr` | 1264x704, yes | 1.51 / 40.48 | 1.45 | 0.09 | 0.1 | left +0.4 (+0.7; -6.0)<br>right +0.2 (+0.3; -3.8) |
| dog | `K-mb-v` | 1024x1824, yes | 11.09 / 22.45 | 6.33 | 0.00 | 18.3 | top +0.2 (+1.7; -7.5)<br>bottom -1.9 (-6.7; -3.9) **flagged** |
| dog | `K-mb-v-corr` | 1024x1824, yes | 10.53 / 22.57 | 6.32 | 0.00 | 18.3 | top +0.4 (+0.7; -7.3)<br>bottom -1.2 (-5.8; -3.2) **flagged** |
| dog | `K-lora` | 1024x1824, yes | 6.41 / 29.41 | 1.12 | 0.76 | 0.1 | top -0.8 (-1.4; -0.6)<br>bottom -1.5 (-2.3; -2.8) **flagged** |
| dog | `K-lora-corr` | 1024x1824, yes | 4.13 / 31.30 | 1.12 | 0.76 | 0.1 | top +0.1 (+0.6; +0.2)<br>bottom -0.3 (-0.9; -1.6) |
| mug | `K-mb-v` | 1024x1824, yes | 5.22 / 31.53 | 0.97 | 0.13 | 0.2 | top -1.0 (-2.9; -0.7)<br>bottom -1.3 (-3.1; -0.5) **flagged** |
| mug | `K-mb-v-corr` | 1024x1824, yes | 3.22 / 34.39 | 0.94 | 0.13 | 0.2 | top +0.0 (+0.6; +0.3)<br>bottom -0.0 (-0.8; +0.8) |
| mug | `K-lora` | 1024x1824, yes | 6.67 / 29.54 | 0.98 | 0.12 | 0.2 | top -2.4 (-3.8; -2.8) **flagged**<br>bottom -1.2 (-3.2; +0.2) **flagged** |
| mug | `K-lora-corr` | 1024x1824, yes | 2.94 / 35.20 | 0.95 | 0.12 | 0.2 | top -0.0 (-0.7; -0.4)<br>bottom -0.1 (-1.4; +1.2) |

- **Shift.** The LoRA kept the picture within 0.5 px on 4 of 4; plain Klein on 3 of 4 within 1 px, with dog 18 px out. That agrees with the author's claim for the LoRA, but the plain arm moved far less often than claimed. One seed only.
- **Flags.** Plain `K-mb-v` 4 edges, corrected 1; `K-lora` 3 (dog bottom, both mug edges), corrected 0.

### What the sheet shows (the agent's reading, not a verdict)

- **`K-mb-v`:** strips on astronaut right and both cat edges. Dog's two pads and mug's bottom pad came back as the blurred mirror, not new scene, with a hard line at each. The dog raw also stretched the picture vertically, so its line falls beside the box edge.
- **`K-mb-v-corr`:** the strips are gone on astronaut and cat. Correction can't fill a pad the model left blurred, so dog and mug keep their lines.
- **`K-lora`:** real scene in every pad on all four, but a tone or colour step remains: cat's edges greyer, dog bottom warmer, mug bottom redder.
- **`K-lora-corr`:** no obvious step on astronaut, dog or mug. A faint darkening stays at cat left, slightly at cat right; most of it is in the raw output too, so the correction leaves it.

## #2345: two new seeds and four new pictures

Run on 2026-12-30, on lem, with dw at develop `b421a59d`: 16 renders in workspace `probe-2325`, about 6 minutes of GPU time. One arm only, `K-lora-corr`, with #2336's recipe unchanged: grey pad, the card's instruction verbatim, the LoRA at its pinned revision, strength 1.5, 16 steps. Seeds 2345 and 7101. The arms file is `bench/arms/outpaint-2345.json`. The bar, set by the plan and judged by Don: at least 14 of 16 clean, and no picture failing at both seeds.

### The new pictures

| name | what it tests | source | licence | canvas, box | coverage |
|---|---|---|---|---|---|
| man | a person | [Man by a brick wall](https://unsplash.com/photos/k_VgiuhGLeU), fetched from `https://images.unsplash.com/photo-1468606069560-ce4e8c1b1fe9?w=1280&fm=jpg&q=90` | CC0 (Commons, "File:Man by a brick wall (Unsplash).jpg") | 1280x1280, [0,214,1280,1065] | 66.5% |
| deluge | an illustration | Charles Guilloux, [The Deluge](https://clevelandart.org/art/2003.19), 1893, fetched from `https://openaccess-cdn.clevelandart.org/2003.19/2003.19_web.jpg` | CC0 (Cleveland Museum of Art) | 1568x880, [168,0,1400,880] | 78.6% |
| lighthouse | one side only: pad on top, `--anchor bottom` | [Lighthouse on a cloudy day](https://unsplash.com/photos/EEXWQ40ELNg), fetched from `https://images.unsplash.com/photo-1486357641016-fe5bb6e043b4?w=1280&fm=jpg&q=90` | CC0 (Commons, "File:Lighthouse on a cloudy day (Unsplash).jpg") | 1280x1280, [0,444,1280,1280] | 65.3% |
| fox | 45-50% coverage | [Fox by a field](https://unsplash.com/photos/uLMM6TyPfGw), fetched from `https://images.unsplash.com/photo-1475470422741-f5bcb9e5db57?w=960&fm=jpg&q=90` | CC0 (Commons, "File:Fox by a field (Unsplash).jpg") | 960x1376, [0,367,960,1008] | 46.6% |

sha256 of the files fetched: man `df4bc81f8e04dc2954a8d5835d4505564c892df5b50fb95a8ef25c7da6c69b2f`, deluge `9a79ac8cc940d0a4af25daec24983cd209653a1cfe5f96f14511a98b8159a914`, lighthouse `007a2ac8c6e89b405876f9db4b82210651e68a52d40ec1495daa00dca0e2d5b3`, fox `b16196d02619971652d332fc6c5aa6816e05451eb24a5f010489469ffeded716`.

### Results, 16 renders

All 16 completed. Every composite is the canvas's size, and the source is byte-identical inside the box.

| source, seed | job | canvas size, box identical | drift MAE / PSNR | seam | haze | shift px | tone step L\*: mean (worst; composite only) |
|---|---|---|---|---|---|---|---|
| astronaut-s2345 | de05510b1eb2 | 1568x880, yes | 2.65 / 31.95 | 1.14 | 0.14 | 0.5 | left -0.0 (-0.7; -1.0)<br>right -0.0 (-0.7; -0.3) |
| astronaut-s7101 | 20519a0f1955 | 1568x880, yes | 2.79 / 31.96 | 1.11 | 0.26 | 0.4 | left +0.1 (+0.7; -0.1)<br>right +0.1 (+1.1; -1.9) |
| cat-s2345 | 43aed6ef2fdd | 1264x704, yes | 1.56 / 40.24 | 1.20 | 0.07 | 0.1 | left +0.2 (+0.5; -4.4)<br>right +0.1 (+0.3; -3.0) |
| cat-s7101 | 63cca8b5e995 | 1264x704, yes | 1.55 / 40.17 | 1.41 | 0.08 | 0.1 | left +0.3 (+0.6; -4.7)<br>right +0.2 (+0.3; -2.9) |
| dog-s2345 | fbcc96166361 | 1024x1824, yes | 4.30 / 30.94 | 1.17 | 0.86 | 0.2 | top -0.0 (-0.5; +1.9)<br>bottom +0.9 (+2.2; +1.8) |
| dog-s7101 | 1d39cce07b6f | 1024x1824, yes | 4.46 / 30.48 | 1.14 | 1.43 | 0.1 | top +0.0 (+0.6; +1.4)<br>bottom +0.2 (-2.0; +1.7) |
| mug-s2345 | 7a4c9c075466 | 1024x1824, yes | 2.95 / 35.17 | 1.06 | 0.14 | 0.2 | top -0.1 (-0.8; +0.4)<br>bottom +1.0 (+2.2; +4.5) **flagged** |
| mug-s7101 | 029743cf2aaa | 1024x1824, yes | 3.18 / 34.35 | 1.20 | 0.10 | 0.2 | top -0.1 (-0.9; -1.8)<br>bottom +0.7 (+2.4; +4.8) |
| man-s2345 | 6ff14ef7047b | 1280x1280, yes | 2.97 / 34.03 | 1.28 | 0.20 | 0.4 | top +0.1 (+0.6; -2.4)<br>bottom +0.1 (+0.6; -3.2) |
| man-s7101 | 6af3f24e065b | 1280x1280, yes | 2.93 / 34.24 | 1.50 | 0.39 | 0.2 | top +0.2 (+0.9; -0.8)<br>bottom +0.1 (+0.6; -0.8) |
| deluge-s2345 | 575917d728d7 | 1568x880, yes | 5.54 / 30.63 | 1.00 | 0.60 | 0.5 | left -0.1 (-0.7; +1.4)<br>right +0.5 (+1.2; +2.8) |
| deluge-s7101 | 489e5e2d6527 | 1568x880, yes | 5.60 / 30.50 | 1.00 | 0.65 | 0.5 | left -0.1 (-0.6; -0.1)<br>right +0.4 (+1.0; +8.9) |
| lighthouse-s2345 | 7374029b4129 | 1280x1280, yes | 2.37 / 33.71 | 0.84 | 0.01 | 0.2 | top +0.1 (+1.3; +0.5) |
| lighthouse-s7101 | 94711e17ef12 | 1280x1280, yes | 2.25 / 33.70 | 0.97 | 0.01 | 0.2 | top +0.1 (+0.7; -0.4) |
| fox-s2345 | 3e608ac5ec8f | 960x1376, yes | 2.10 / 38.24 | 1.11 | 1.61 | 0.1 | top +0.1 (+1.4; -4.9)<br>bottom -0.0 (-0.6; -4.3) |
| fox-s7101 | 4643244020d2 | 960x1376, yes | 2.54 / 37.23 | 1.18 | 2.05 | 0.4 | top -0.2 (-0.8; -5.0)<br>bottom -0.4 (-1.1; -5.0) |

- **Shift.** 16 of 16 stayed within 0.5 px.
- **Flags.** 1 of 30 edges, mug-s2345 bottom. The measure failed its check in #2336, so neither the flag nor its absence decides anything: it passes both cat pictures, the weakest edges below.

### What the sheet shows (the agent's reading, not a verdict)

Every pad came back as real scene, with no blur, no grey left and no second subject.

| picture | seed 2345 | seed 7101 |
|---|---|---|
| astronaut | no edge found; the hill is a little uneven at the right box edge in the crop | no edge found |
| cat | wall darkens towards both sides, gradually. The rear bamboo rail stops short in the right pad | **the weakest of the 16:** a darker vertical strip on both sides, starting at the box edge, visible at normal size |
| dog | no edge found; sand a little softer below the box | no edge found, same softening; adds a large mound of dug sand at the bottom left |
| mug | no line, but the table turns warmer and softer below the box (the flagged edge); trees and power lines appear in the window | same, less strong; a faint change across the window and curtain at the top edge |
| man | no edge found; a small pinkish smudge on the bricks at the lower right | no edge found; adds a cropped print to the plain shirt, at the bottom |
| deluge | no edge found; paper creases and a dark blue patch at the far left that the original lacks | no edge found; adds paper stains, and the far right is patchy and darker |
| lighthouse | no edge found | no edge found; the new clouds are streakier than the original's |
| fox | no edge found; both pads darken away from the box; chest and forelegs are muddled in the grass | no edge found; same darkening; fur at the right turns strongly orange-red |

The cat is the picture to look at for "fails at both seeds": it darkens at both seeds here, and #2336's cat was slightly dark at the left edge too.

The sheet's left column, headed "canvas", shows the mirror-blur preview pad, not the grey canvas these renders were given.

## Limits

- #2012 and #2336: one seed per source, four sources. That can rule an arm out, not prove one. #2345 adds two seeds and four pictures for `K-lora-corr` only, with one picture each for a person, an illustration, a single side and low coverage.
- **The measures miss an unfilled pad.** Dog's `K-mb-v` pads are pure blur, yet only `haze` (0.00) and `seam` (6.33) show it, and `frame` doesn't.
- The dog `K-mb-v` render is not #2012's: seam 6.33 against 1.38, haze 0.00 against 0.12, same seed and prompt. The rebuilt canvas (Deviations) is a possible cause, untested.
- Dog and mug come back 752 px wide and are upscaled to 1024, so their pads are softer than the source.

## Deviations from the plan

- The canvases were rebuilt on the server from the public sources, because the session had no upload token. Grey canvases and masks are identical to `outpaint_pad.py`'s. Mirror-blur ones differ in the pad only, by at most 5 levels of 255 (mean 0.06-0.16).
- Both arms ran 16 steps, so the step-count difference the issue expected isn't there.
- #2345: the three Unsplash pictures were found on Wikimedia Commons but fetched from Unsplash, because Wikimedia refuses lem's client (403). `deluge` was first cropped from 1243x893 to 1232x880 to fit the 16 px grid. Its canvases, like #2336's, were built on the server, and match `outpaint_pad.py`'s exactly for all eight sources.
