# ERNIE-Image-Turbo on lem: dense text and panel layout against Klein and Qwen

Stage A of #2117 (#2120). Status: **done, gate failed**. Measured on lem 2026-12-23 (dw
0.28.0-alpha.1, diffusers 0.44.0.dev0 at `e4de3717`, transformers 5.23.0, torch
2.14.1+cu130, develop @ c8ff1ca1, 2× RTX 3090 24 GB, 128 GB host RAM), every job on
`cuda:0` in the workspace `probe-2117`. Run and scored by claude-opus-5-6 (anthropic).

**Verdict: ERNIE-Image-Turbo wins neither category, so it gets no template.** It runs
comfortably on a 24 GB card and letters well, but its dense text is level with Klein's
(94.2% against 93.5%) and its panel layout is behind Klein's (17 of 20 against 20), at
about 29 s an image against Klein's 8 s.

## Workflows

| File | Arm | Notes |
|---|---|---|
| `bench/workflows/ernie-image-turbo-t2i.json` | ERNIE | `baidu/ERNIE-Image-Turbo` @ `bc68c81e`, `ErnieImagePipeline`, bf16, model offload, 8 steps, guidance 1.0, `use_pe` false with `pe` and `pe_tokenizer` null, so the prompt enhancer is neither downloaded nor loaded |
| `bench/workflows/ernie-probe-klein-t2i.json` | Klein | `black-forest-labs/flux-3-image-klein`, the recipe of `templates/flux3/typography` (bf16 on the GPU, 16 steps, tiled VAE), saved as png |
| `bench/workflows/ernie-probe-qwen-t2i.json` | Qwen | `Qwen/Qwen-Image-2.1`, the recipe of `models/qwen-image-2.1` (40 steps, model offload, sliced and tiled VAE) |

Each holds the same 14-entry `prompts` list, so one job is one whole arm.

## Method

- 14 images per arm at 1024x1024: C1, C2, P1 and P2 at seed 2117; D1–D3 and L1, L2 at
  seeds 2117 and 2118. An image is named `<prompt>_<seed>`.
- The typography suffix (`Clean, legible typography; every word spelled exactly as
  quoted, in crisp printed letters, nothing else written.`) is on every text prompt in
  every arm and on no still.
- Score: words rendered exactly / words asked, read by eye at full size. Case and
  punctuation count, and a half-rendered word scores 0. Stray text is noted, not scored.
- A panel counts when it is in the right position, shows the right subject and carries
  its own caption or label.
- One reader, who knew which arm was which. A badly garbled image can be read a word or
  two either way; where that happened the range is given.

## The prompts

The full text is in the workflow files.

| # | Shape | Words |
|---|---|---|
| C1 | control: honey jar label (`ideogram4.md` prompt 4) | 16 |
| C2 | control: jazz flyer in three blocks (`ideogram4.md` prompt 5) | 10 |
| D1 | dense: fundraising poster, headline, paragraph, foot line | 55 |
| D2 | dense: heat pump infographic, title, four labels, foot line | 34 |
| D3 | dense: cafe menu, seven priced dishes in three sections | 41 |
| L1 | layout: comic page, 2x2 panels with captions | 19, 4 panels |
| L2 | layout: storyboard sheet, 2 rows of 3 labelled frames | 24, 6 panels |
| P1 | still: fisherman mending a net | – |
| P2 | still: three friends at a kitchen table | – |

## Fit, time and memory

| Arm | First image | Warm image | Whole job | Peak VRAM GiB | Host RAM GiB |
|---|---|---|---|---|---|
| ERNIE | ~36 s (cold, separate job) | ~29 s | 415 s | 15.8 | 25.1 |
| Klein | ~23 s | ~8 s | 134 s | 21.6 | 24.5 (see below) |
| Qwen | ~67 s | ~57 s | 815 s | 14.0 | 34.2 |

- **Fit:** ERNIE ran on the first try with plain model offload, with no OOM.
- **Peak VRAM** is the highest sampled `gpu_memory_reserved_mb` (ERNIE 16,190, Klein
  22,086, Qwen 14,366), so it is a floor. Qwen's first sample, 19,236 MB, is left out: it
  is what Klein had left on the card.
- **Host RAM** is `host_memory_job_peak_committed_mb`. Klein's is not its own need: the
  peak is from the start of the job, with ERNIE still resident, and it fell to 2,269 MB
  right after. ERNIE's cold-load job peaked higher than its arm, at 32.7 GiB.
- **First image:** the ERNIE arm started warm, after the fit check. Its cold figure is
  from job `403ccbddec08`, run after Qwen had held the worker. The weights may have come
  from the OS page cache, so a first load after a boot can be slower.
- **Where a warm image's time goes:** ERNIE encode 3.1 s, denoise 17.8–18.1 (first pass
  10.9, then 1.0 a pass), decode 7.6–7.9. Qwen encode 7.2, denoise 41.3–41.4, decode
  8.2–8.3. Klein's denoise is 0.5 s a pass.
- About 26 GPU minutes in all, of the 120 allowed, plus 18 s for the side-by-sides.

## Scores

### Words

| Image | Asked | ERNIE | Klein | Qwen |
|---|---|---|---|---|
| C1_2117 | 16 | 16 | 16 | 16 |
| C2_2117 | 10 | 10 | 10 | 10 |
| D1_2117 | 55 | 53 | 54 | 24 |
| D1_2118 | 55 | 51 | 49 | 55 |
| D2_2117 | 34 | 32 | 24 | 33 |
| D2_2118 | 34 | 33 | 34 | 34 |
| D3_2117 | 41 | 38 | 41 | 39 |
| D3_2118 | 41 | 38 | 41 | 40 |
| **Dense text (D)** | **260** | **245 (94.2%)** | **243 (93.5%)** | **225 (86.5%)** |
| **Dense words wrong** | | **15** | **17** | **35** |
| L1_2117 | 19 | 19 | 19 | 19 |
| L1_2118 | 19 | 19 | 19 | 19 |
| L2_2117 | 24 | 24 | 24 | 24 |
| L2_2118 | 24 | 24 | 24 | 24 |
| **Captions (L)** | **86** | **86** | **86** | **86** |

Klein's dense total could be read as 241 to 244 (D2_2117 as 22, D1_2118 as 50), and
Qwen's as 226 if the period it added to D3_2117's foot line is forgiven. No reading
changes the gate.

### Panels

| Image | Asked | ERNIE | Klein | Qwen |
|---|---|---|---|---|
| L1_2117 | 4 | 4 | 4 | 4 |
| L1_2118 | 4 | 4 | 4 | 4 |
| L2_2117 | 6 | 4 | 6 | 6 |
| L2_2118 | 6 | 5 | 6 | 5 |
| **Total** | **20** | **17** | **20** | **19** |

L1 asks for a *dark* lighthouse and every arm drew it lit, in both seeds. The table
counts that panel. Not counting it takes 2 off each arm (15, 18, 17) and leaves the gaps
as they are.

### What went wrong

- **ERNIE** misspells a word here and there rather than losing a passage: "volurters",
  "volunters", "quey" (D1, with "thousand pounds" run together as "thousandpoc" and stray
  "prounds" and "wls"), "calt", "refngrent", "refrovent" (D2), "Mackeral", "Trecale",
  "Treccle", "ue" for "us" (D3). Both D2 images put steps 3 and 4 out of clockwise order,
  and one draws a person as the valve icon. In L2, SHOT 3 shows only the guard's back in
  both seeds, and SHOT 6 of seed 2117 has a figure on the empty platform.
- **Klein** is either clean or loses a passage. Both menus are perfect. D1_2117 garbles
  "thousand" and D1_2118 the line after "nine". D2_2117 breaks up three of its four
  labels, adds a stray one and gets the loop wrong. D2_2118 has every word but adds a
  garbled fifth node and turns some arrows the wrong way.
- **Qwen** wrote D1_2118 perfectly and lost most of D1_2117's paragraph after "ground
  flour". "Treacle" is wrong in both menus. D2 has its steps out of order in both seeds.
  SHOT 6 of L2_2118 has a figure on the empty platform. Most of its images also show
  faint, regularly spaced grid lines; the cause was not looked into.
- All three print gibberish on the ticket in L2, which is part of the scene and not
  scored.

## Gate

| Category | ERNIE must | Measured | Result |
|---|---|---|---|
| Dense text | beat the better of Klein and Qwen by 5 points, with at most half its wrong words | +0.8 points over Klein (94.2 against 93.5); 15 wrong against 17, where 8 was the most allowed | **fail** |
| Layout | get at least 4 more panels right than the better one, with no fewer caption words right | 3 fewer than Klein (17 against 20); caption words equal at 86 | **fail** |

ERNIE had to win one category and won neither, so the 2048x2048 fairness check was not
run. Klein got all 20 panels, which left no room for a layout win on this set: the layout
result says ERNIE is no better than Klein here, not how the two compare on harder pages.
Two seeds a prompt is a small sample, and D1_2117 and D2_2117 show how far one image can
move an arm.

**Stills.** Picture quality is Don's to judge, on P1 and P2, and was still pending when
this was written. The gate doesn't wait on it: his view could only have failed an ERNIE
that won a category.

## Side-by-sides

Job `d8838119a056`, in `probe-2117` under
`ErnieProbeSideBySide/20261223-194131-5228ad6c/final/`: one sheet per prompt and seed,
three images in a row, left to right **ERNIE, Klein, Qwen**, with no labels on the image.
The stills are `ErnieProbeSideBySide-sheet@P1_2117.12-0.0.png` and
`ErnieProbeSideBySide-sheet@P2_2117.13-0.0.png`.

## Jobs

| Job | What | Run |
|---|---|---|
| `a473c2c4fc67` | ERNIE fit check, 2 images of a one-line jar label, seeds 1 and 2; 167 s with the download | `20261223-191105-01bdca80` |
| `046ecee4c1b1` | ERNIE arm, 14 images | `20261223-191440-ac9ab3bd` |
| `54ae5a6f2b76` | Klein arm, 14 images | `20261223-192137-3758a0cc` |
| `74222f4e8038` | Qwen arm, 14 images | `20261223-192350-c2f7240d` |
| `403ccbddec08` | ERNIE cold load, 1 image (jar label, seed 1), 40 s | `20261223-193906-6e1cea69` |
| `d8838119a056` | side-by-sides, 14 sheets, no model | `20261223-194131-5228ad6c` |

## Weights

`baidu/ERNIE-Image-Turbo` came down in the fit check's job as 12 files, 23,950,508,511
bytes, without the prompt enhancer. **Deleted from lem on 2026-12-23** after the gate
failed, freeing the same 23,950,508,511 bytes; `list_models` no longer shows it. The
probe's three saved workflows were removed from `probe-2117` too. The jobs, their images
and the side-by-sides stay.
