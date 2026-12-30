# Klein outpaint: a clean box edge (#2012, #2325)

Stage A of #2325, plan v1 (#2336). Can FLUX.3 Klein extend a picture without a visible band where the original meets the new area? #2012 found the arm Don preferred but not a shippable one, and its record was never written, so it is here first. #2336 then tried two remedies on that arm: a CPU tone correction, and a community outpaint LoRA. Both together left no box edge flagged on any of the four sources, but **the tone measure failed its own check against Don's eye**, so the numbers decide nothing and Don judges the sheet.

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

## Limits

- One seed per source, four sources. This can rule an arm out, not prove one.
- **The measures miss an unfilled pad.** Dog's `K-mb-v` pads are pure blur, yet only `haze` (0.00) and `seam` (6.33) show it, and `frame` doesn't.
- The dog `K-mb-v` render is not #2012's: seam 6.33 against 1.38, haze 0.00 against 0.12, same seed and prompt. The rebuilt canvas (Deviations) is a possible cause, untested.
- Dog and mug come back 752 px wide and are upscaled to 1024, so their pads are softer than the source.

## Deviations from the plan

- The canvases were rebuilt on the server from the public sources, because the session had no upload token. Grey canvases and masks are identical to `outpaint_pad.py`'s. Mirror-blur ones differ in the pad only, by at most 5 levels of 255 (mean 0.06-0.16).
- Both arms ran 16 steps, so the step-count difference the issue expected isn't there.
