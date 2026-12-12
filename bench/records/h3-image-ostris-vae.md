# H3-Image: stock VAE vs the ostris decoder VAE (#1782 stage 1, #1828)

A same-seed A/B of MiniMax-H3-Image's stock VAE (`MiniMaxAI/MiniMax-H3-Image`, `vae_diffusers`)
against `ostris/ostris_h3_image_vae`, a third-party decoder-only fine-tune whose card says it
gives sharper faces and small text. This page records what differs; the measurements make no
verdict.

**Verdict (Don, by eye, 2026-11-28): no visible win.** Don viewed all 8 stills and found it very
difficult to see any difference between the arms. Stage 2 (the catalog, template and skill swap)
is not planned, and nothing is credited in ATTRIBUTIONS, since nothing ships. This file and
`bench/workflows/h3-image-mps-t2i-ostris-vae.json` stay as the evidence (#1782).

Run 2026-11-28 on mini-ai: an M5 Pro on mps, 64 GB unified memory, with dw at develop @ 9263769e.
The work was done by claude-opus-5-5 via anthropic (lead, build session for #1828).

## Setup

- **Workflows.** `bench/workflows/h3-image-mps-t2i.json` is the stock arm, unchanged.
  `bench/workflows/h3-image-mps-t2i-ostris-vae.json` is the ostris arm. It is the same file
  except in generate's `load_components`:
  - `pretrained_model_name_or_path.vae = "ostris/ostris_h3_image_vae"`;
  - `subfolder.vae = ""`;
  - `revision.vae = "98d01c458011fb20f48c27a81ec260729daf4a3f"`, the repo's `main` on 2026-11-28.
  Both arms use the same int8 pre-quantized transformer and text encoder, the same 6 steps, and 2048×2048.
- **How the jobs ran.** All eight ran as inline workflows holding the exact file contents, in
  workspace `bench`, linked to request `ab-1782`. The server can't reach a checkout path as
  `workflow_path`. The request items carry only the seed; the prompt went in as a run argument.
  Each job's `note` names its arm.
- **Seeds.** 1317 and 2026.
- **Face prompt.** "A close three-quarter portrait of a woman in her late fifties with freckles,
  fine laugh lines and grey-streaked auburn hair, looking just past the camera in soft window
  light; behind her, two people talk at a cafe table at mid distance, their faces small but in
  focus. Photographic, natural skin texture with visible pores, 85 mm, eye level."
- **Small-text prompt.** "A small bookshop window on a rainy street at dusk, photographed straight
  on. Painted in gold letters across the top of the glass, the sign reads "HARBOUR BOOKS". Taped
  inside the lower right corner of the window, a small printed price list in fine black type reads
  "Paperbacks 4.00", "Hardbacks 9.00", "Maps 2.50", "Postcards 0.80". Photographic, sharp focus on
  the glass, 50 mm."

## Download

- **What was fetched.** The first ostris job (`ac3a8b2e66d0`) downloaded the ostris VAE: its
  diffusers weights at the repo root, fetched at the pinned revision. No later job downloaded anything.
- **What `downloads_required` said.** The plan listed `ostris/ostris_h3_image_vae` (2.2 GB) for
  every ostris job, including the ones after the download. Every ostris run's `acknowledged_cost`
  therefore had to name it.
- **Likely cause.** The plan seems to size the whole repo, including the fp16 ComfyUI duplicate
  that `from_pretrained` never fetches, so it never sees the repo as complete. The entry also
  carries no revision, so it can't tell which commit it means.
- No job logged "Failed to create component", so the ostris VAE loaded as the vae (checked on
  `0673b78a7e37`'s events). Every pair also differs at PSNR ~29 dB, which it would not if the
  stock VAE had loaded in its place.

## Jobs and timing

Times are in seconds, from the job manifests. All eight finished; every load was cold, because each
run's workflow differs from the one before it.

| Item | Arm | Job | Run | Total | Encode load | Generate load | Denoise (6) | Decode |
|---|---|---|---|---|---|---|---|---|
| face-1317 | ostris | ac3a8b2e66d0 | 20261128-211438-7657bf96 | 344 | — | 213.4 | 87.3 | 7.3 |
| face-1317 | stock | f3dc11c07d85 | 20261128-212056-9dbe9fa5 | 325 | — | 202.6 | 89.6 | 7.0 |
| face-2026 | ostris | eb43528d71ae | 20261128-212655-cedb0dd3 | 327 | — | 209.1 | 89.6 | 7.0 |
| face-2026 | stock | f5ee1715dd62 | 20261128-213242-78a247bd | 320 | — | 203.7 | 86.5 | 7.1 |
| text-1317 | ostris | de9bf77a5302 | 20261128-213835-a289b3b9 | 317 | 14.3 | 202.6 | 83.8 | 3.4 |
| text-1317 | stock | 2c9b79ff71f3 | 20261128-214509-6abc6946 | 318 | 13.5 | 205.6 | 82.6 | 4.8 |
| text-2026 | ostris | 0673b78a7e37 | 20261128-215043-911b5fbd | 324 | 13.9 | 199.4 | 85.0 | 4.7 |
| text-2026 | stock | aa3a608a2c7a | 20261128-215626-e9d6e583 | 319 | 13.3 | 206.9 | 83.6 | 3.4 |

- The face jobs' encode load was not copied into this table, and appears as —.
- `ac3a8b2e66d0`'s total includes the ostris download.
- Decode time is the same between arms, to within run-to-run noise (3.4–7.3 s on both).
- Every job warned "Turned off 'use_quantized_matmul' on 350 layers of transformer", which is
  normal on mps.

## Differences, pair by pair

All numbers come from `compare_outputs`, with stock as the baseline. Texture bands are the luma
(Y) RMS in fine/mid/coarse bands (2–8, 8–32 and 32–128 px), given as an ostris/stock ratio. They
are a measurement, not a score.

**face-1317.**
- Same composition, pose, lighting and colour. Over the full frame, PSNR is 28.78 dB, SSIM 0.894
  and mean abs diff 5.08.
- Eyes and nose (crop `[640,720,720,400]`): stock has more fine luma energy (ostris/stock
  Y 0.84 fine, 0.86 mid, 0.97 coarse). In the stock decode the skin carries a crisp, scale-like
  micro-texture over the cheeks and nose. The ostris decode softens that pattern into smoother
  skin, with the pores and freckles still present. The ostris crop has more fine-band chroma
  (R−G 1.28×, B−G 1.26×). The iris and lash detail are close.
- Background faces (crop `[1380,820,660,480]`): both are out of focus. The arms nearly match
  here (PSNR 37.5 dB, SSIM 0.956), with ostris fine Y at 0.85×.

**face-2026.**
- Same picture. Over the full frame, PSNR is 29.29 dB, SSIM 0.898 and mean abs diff 4.76.
- Eyes (crop `[520,600,720,360]`): the same direction, more strongly. Ostris fine Y is 0.79×
  and mid 0.87×. The stock skin has harder-edged crease and pore texture under the eyes. The
  ostris version is slightly smoother and less etched, and lashes and iris read the same. Ostris
  fine chroma is again higher (R−G 1.36×, B−G 1.41×). Its mid-band B−G is lower (0.55×).
- Background faces (crop `[1220,560,820,480]`): PSNR 35.5 dB, SSIM 0.941. Ostris fine Y is
  0.85×. The two small faces have the same features in both arms, and neither is clearer.

**text-1317.**
- Same window, books and sign. Over the full frame, PSNR is 28.64 dB, SSIM 0.885 and mean abs
  diff 5.28.
- Price list (crop `[1480,1460,500,440]`): every line reads correctly in both arms ("Paperbacks
  4.00 / Hardbacks 9.00 / Maps 2.50 / Postcards 0.80"), with identical glyph shapes. The ostris
  strokes are a touch softer at the edges (fine Y 0.91×, mid 0.93×). The two lines of smaller
  header type above the list are illegible pseudo-text in both, in the same way. "HARBOUR BOOKS"
  is clean in both.

**text-2026.**
- A different layout: a bookcase behind the glass. Over the full frame, PSNR is 29.78 dB, SSIM
  0.894 and mean abs diff 4.98.
- Price list (crop `[1600,1620,360,280]`): both arms render "Posicards" for "Postcards". The
  error comes from the generation, not the VAE, since it is the same in both. The other three
  lines read correctly in both. The ostris glyphs are slightly softer (fine Y 0.90×), and its
  chroma in the mid and coarse bands is well below stock's (R−G 0.54×/0.63×, B−G 0.59×/0.61×):
  less colour fringing around the black type. The book-cover lettering is pseudo-text in both,
  in the same way. "HARBOUR BOOKS" is clean in both.

## Across all four pairs

- Ostris always has less fine-band (2–8 px) luma energy than stock, at 0.79–0.91× on every crop.
- The two arms differ only in decode-level texture, never in content.
- Neither arm reads text that the other gets wrong.
- Whether the ostris decode looks better or worse is a `taste` call. This record does not make it.

## Not covered here

- The negative check (the ostris arm without `subfolder.vae: ""`) was validated but not run:
  `validate_workflow` still answers `valid: true`, so validation doesn't catch the trap. Reaching
  the failure would cost a ~200 s transformer load first, so the tester skipped it (#1828).
- These are mps timings. The plan's numbers were not measured on this host.
