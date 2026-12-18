# Ideogram 4.6 dev on lem: lettering A/B against Klein

Stage A of #1945 (#1948). The audit is
`docs/proposals/audits/2026-12-13-ideogram-4.6-audit.md`. Status: **done**, measured on
lem 2026-12-13 (dw 0.25.0-alpha.1, diffusers 0.44.0.dev0, torch 2.14.1+cu130, develop @
81df5365, 2× RTX 3090 24 GB, 128 GB host RAM). Workflows saved in the `bench` workspace
as `probe-1945/ideogram4-t2i` and `probe-1945/klein-t2i-lettering`.

## Workflows

| File | Arm | Notes |
|---|---|---|
| `bench/workflows/ideogram4-t2i.json` | Ideogram 4.6 dev, 2048² (default) and 1024² (`width=1024 height=1024`) | `Ideogram46Pipeline` via ModularPipeline, 12 steps, no CFG (the pipeline defaults). SDNQ int8 transformer and text encoder, transformer block-level group offload, text encoder leaf offload, VAE tiled decode |
| `bench/workflows/klein-t2i-lettering.json` | Klein (Flux.3 Klein), as-is and typography-prompted | The `workflows/templates/flux3/text-to-image.json` recipe, prompt upsampler removed, 1024² default, run at 2048² for the size-matched arm |

Same seed for every arm: 1945.

## Download gate

The first `validate_workflow` (2026-12-13) found `ideogram-ai/Ideogram-4.6-dev` gated
(`access_blocked: true`). Don accepted the licence the same day, and `download_model`
(job c1ee7d9ca884) then fetched **the whole repo: 37.98 GB (37,978,447,532 bytes) in
~3 min**, `magic_prompt_lora` included. That is a deviation from the plan's ~35 GB
estimate and from `ideogram4-t2i.json`'s description: `download_model` takes the repo,
not the files the workflow loads. The bench still does not load the LoRA. Klein needed
no download.

## Method

- Both arms on lem, one card per job, in the bench workspace, on the same deploy.
- Timing: one cold run (first load) and one warm run per Ideogram size. Peak VRAM and
  host RAM come from the job's events.
- Lettering: 5 prompts × 2 arms (Ideogram, Klein as-is), plus a Klein typography arm
  (alternative (b)). One seed each, at 1024². Prompt (4) also runs Ideogram at 2048²,
  to check the tiled decode for seams.
- Score: words spelled exactly / words asked, read with `get_output_image`. Case and
  punctuation count, and a word only half rendered scores 0. For (5), whether each
  block lands in its box. Side-by-sides via `compare_outputs`, job ids in Jobs.
- Ideogram gets plain prose for (1)–(4) and a hand-written JSON caption for (5).
  Magic prompt is left out (a plan v1 non-goal), so Ideogram's best path is not
  measured here.

## The lettering set

| # | Shape | Target text | Words |
|---|---|---|---|
| 1 | Poster, headline + subhead | `VISIT PORT ELLEN` / `Sun, Sand and Sea Since 1821` | 9 |
| 2 | Shop sign in a street scene | `HARBOUR LANE BAKERY` / `Fresh Bread Daily` | 6 |
| 3 | Title card, 6-word title | `The Last Train to Brightwater Bay` | 6 |
| 4 | Product label, small text | `WILDFLOWER HONEY` / `Raw & Unfiltered` / `Net Wt 12 oz (340 g)` / `Packed by Alder Hill Apiary, Vermont` | 16 |
| 5 | Three-block layout | `BLUE HOUR` (top band) / `Jazz at the Lantern Club` (middle left) / `Friday 9 PM` (bottom band) | 10 |

### Prompts: Ideogram and Klein as-is

1. A vintage travel poster of a sunlit island harbour with the headline "VISIT PORT ELLEN" across the top and the subhead "Sun, Sand and Sea Since 1821" beneath it.
2. A cobbled street at dusk with a small shop whose painted wooden sign reads "HARBOUR LANE BAKERY" and, below it, "Fresh Bread Daily".
3. A cinematic film title card, dark background, with the title "The Last Train to Brightwater Bay" centred.
4. A product photo of a glass honey jar with a paper label reading "WILDFLOWER HONEY", "Raw & Unfiltered", "Net Wt 12 oz (340 g)" and, in small print, "Packed by Alder Hill Apiary, Vermont".
5. Klein (prose): A jazz flyer with "BLUE HOUR" in large letters across the top band, "Jazz at the Lantern Club" in the middle on the left half, and "Friday 9 PM" across the bottom band, a saxophone silhouette on the right.

   Ideogram (caption; bbox is `[y_min, x_min, y_max, x_max]` on 0–1000):

   ```json
   {"high_level_description":"A jazz club flyer with three blocks of text and a saxophone silhouette.","style_description":{"aesthetics":"moody, elegant","lighting":"flat even light","medium":"graphic_design","art_style":"flat vector illustration","color_palette":["#0B1C3D","#F2C14E","#F5F1E6"]},"compositional_deconstruction":{"background":"A deep navy blue background.","elements":[{"type":"text","bbox":[40,80,220,920],"text":"BLUE HOUR","desc":"Large bold gold sans-serif headline across the top band."},{"type":"text","bbox":[400,60,600,480],"text":"Jazz at the Lantern Club","desc":"Cream serif text, left-aligned in the middle of the left half."},{"type":"obj","bbox":[300,560,780,940],"desc":"A gold saxophone silhouette on the right."},{"type":"text","bbox":[820,200,960,800],"text":"Friday 9 PM","desc":"Cream sans-serif text centred across the bottom band."}]}}
   ```

### Prompts: Klein typography arm (b)

Each as-is prompt, with this appended: `Clean, legible typography; every word spelled exactly as quoted, in crisp printed letters, nothing else written.`

## Results

Minutes are the job's wall time (load + encode + denoise + decode + save), from
`get_job` step timing. VRAM is the highest `gpu_memory_reserved_mb` among the job's
sampled memory events. Those are samples, so it is a floor on the true peak, not a
`max_memory_reserved`. Host RAM is `host_memory_job_peak_committed_mb` (anonymous
memory; Ideogram also maps ~11–23 GB of file-backed weights on top of it).

| Arm | Cold min | Warm min | Peak VRAM GiB | Host RAM GiB | Notes |
|---|---|---|---|---|---|
| Ideogram 4.6, 2048² | 2.9 (b5b0a170d21c, cuda:0) | 2.2 (f69a4c35d7b2, cuda:1) | 17.1 cold / 17.0 warm | 21.4 cold / 18.8 warm | 12 passes at 8.7 s (cuda:0) / 10.0 s (cuda:1); cold load 50.8 s from disk |
| Ideogram 4.6, 1024² | 0.8 (b7bb21eb6c1d, cuda:1, weights in page cache) | 1.0 (7fb4f5ee1245, cuda:0) | ≥4.3 (sampled after denoise) | 18.4–20.1 | 3.9 s/pass on cuda:0, 1.3 s/pass on cuda:1; see Timing |
| Klein, 1024² | 0.47 (8f7b9aeabefc) | 0.15 (9 warm jobs, 8.7–9.5 s) | 21.6 | 1.3 cold / 0.9 warm | 16 passes at 0.5 s; load 18.4 s |
| Klein, 2048² | **OOM** (3fa4cbdc6176) | — | 21.7 at decode, then +2 GiB refused | 1.4 | Load 15.5 s and all 16 passes in 39.7 s (2.5 s/pass) ran, then the VAE decode ran out of memory |

### Lettering scores

Words spelled exactly / words asked, all arms at 1024², seed 1945. Every image was read at
full or near-full resolution.

| # | Ideogram | Klein as-is | Klein (b) | Layout (5): Ideogram / Klein as-is / Klein (b) |
|---|---|---|---|---|
| 1 | 9/9 | 9/9 | 9/9 | |
| 2 | 6/6 | 6/6, plus stray garbled text ("FARERUAN LITY" on a plaque, a chalkboard) | 6/6 | |
| 3 | 6/6 | 6/6 | 6/6 | |
| 4 | 16/16 (2048²: 16/16, **no seams**) | 16/16 | 16/16 | |
| 5 | 10/10 | 9/10 ("thhe") | 10/10 | 3/3 / 3/3 / 3/3 blocks in their bands, sax on the right in all three |
| **Total** | **47/47** | **46/47** | **47/47** | |

- **Seams (prompt 4 at 2048², f69a4c35d7b2):** a full-resolution crop of the label
  (x 700–1400, y 920–1360, which crosses both 1024-pixel midlines) shows no seam, step
  or tone shift through any letter, small print included.
- **Ideogram at 2048² on prompt 1 (b5b0a170d21c):** the words are right, but it set
  "VISIT PORT ELLEN" in small caps (large V, P and E). Under a strict case rule that
  counts 6/9; at 1024² the caps are exact. It is not in the totals, which are the
  1024² set.
- **Ideogram renders a mockup:** prompts 1 and 4 came back as a poster or a product
  cut-out on a grey checkerboard "transparent" background, inside a smaller frame.
  The text is right, but the scene is not what the prose asked for. Klein filled the
  frame every time.
- **The typography suffix (b)** fixed both of Klein's misses: the typo on 5 and the
  stray text on 2.

Side-by-sides (`compare_outputs`, rows Ideogram / Klein as-is / Klein (b)) were viewed
for all five prompts. Ideogram's and Klein's scenes differ wholesale (SSIM 0.20–0.29 on
1, 2 and 5; 0.49–0.81 on 3 and 4), so the comparison is legibility, not pixels.

**Verdict: Klein is enough.** On this set Klein with the typography suffix (b) spells as
well as Ideogram 4.6 dev (47/47 each) and lays out three blocks as well, in ~9 s warm
against ~60 s at 1024². It needs no 38 GB download and no licence. Pick Ideogram only
for native 2048² on a 24 GB card (2.2–2.9 min, no seams), or for bbox-placed
layout beyond three blocks, which this set did not test. Klein at 2048² ran out
of memory in VAE decode as-is. A tiled decode fixes it: 0.8–0.9 min, no seams, 16/16
(*Klein 2048², tiled*, #1960).

## Jobs

All in workspace `bench`, seed 1945. Outputs are `<workflow>/<run>/final/*-still.0-0.0.png`.

| Job | Arm | Size | Prompt | Card | Run |
|---|---|---|---|---|---|
| c1ee7d9ca884 | download | — | — | — | — |
| b5b0a170d21c | Ideogram | 2048 | 1 (cold) | cuda:0 | 20261213-222051-0061c538 |
| 390e8c4e15d2 | Ideogram | 2048 | 1 (served from the step cache, no timing) | — | — |
| 7fb4f5ee1245 | Ideogram | 1024 | 1 | cuda:0 | 20261213-222429-62ebc92a |
| 1a507c0cec77 | Ideogram | 1024 | 2 | cuda:0 | 20261213-222529-eb496e3b |
| ee2e1a1d4cd7 | Ideogram | 1024 | 3 | cuda:0 | 20261213-222628-6a668dce |
| b7bb21eb6c1d | Ideogram | 1024 | 4 | cuda:1 | 20261213-222702-96f760fa |
| 408036ac54bf | Ideogram | 1024 | 5 (JSON caption) | cuda:0 | 20261213-222732-c0073821 |
| f69a4c35d7b2 | Ideogram | 2048 | 4 (seam check, warm 2048) | cuda:1 | 20261213-222747-4903a1a3 |
| 8f7b9aeabefc | Klein as-is | 1024 | 1 (cold) | cuda:0 | 20261213-221804-ef65bc4b |
| 320ca013c25f | Klein as-is | 1024 | 2 | cuda:0 | 20261213-221832-6c863fa0 |
| 25472ac49781 | Klein as-is | 1024 | 3 | cuda:0 | 20261213-221840-e8c56880 |
| 032257f9711c | Klein as-is | 1024 | 4 | cuda:0 | 20261213-221849-ec17671f |
| 299453f8d44e | Klein as-is | 1024 | 5 | cuda:0 | 20261213-221858-d971885c |
| d800321b5036 | Klein (b) | 1024 | 1 | cuda:0 | 20261213-221908-340c2dd9 |
| 606ff30363ba | Klein (b) | 1024 | 2 | cuda:0 | 20261213-221916-82380911 |
| 0fde57bd5e9d | Klein (b) | 1024 | 3 | cuda:0 | 20261213-221925-345ad9bf |
| 7a1b89e93860 | Klein (b) | 1024 | 4 | cuda:0 | 20261213-221934-d5f3be7a |
| 9c3d677827ff | Klein (b) | 1024 | 5 | cuda:0 | 20261213-221943-eddd3012 |
| 3fa4cbdc6176 | Klein as-is | 2048 | 1 (OOM in decode) | cuda:0 | 20261213-223440-d5654bf0 |

## Timing

- **Ideogram, 2048² cold (b5b0a170d21c):** load 50.8 s (from disk), encode 8.5 s,
  denoise 109.3 s (12 passes; first 13.1 s, then 8.7 s/pass), decode 2.6 s (tiled), save
  0.6 s; 174.7 s in all.
- **Ideogram, 2048² warm (f69a4c35d7b2, cuda:1):** load cached, encode 4.7 s, denoise
  124.6 s (first 13.7 s, then 10.0 s/pass), decode 2.5 s; 133.6 s in all. The planned
  warm repeat of b5b0a170d21c (390e8c4e15d2) had identical arguments and was served
  from the step cache, so this job is the warm figure.
- **Ideogram, 1024²:** on cuda:0, 59–65 s per job (encode 6.8–10.7 s, denoise
  50–54 s at ~3.9 s/pass, decode 1.0 s). The JSON caption on 5 encoded slowest
  (10.7 s). On cuda:1 (b7bb21eb6c1d) the same size took 46.4 s *including* a
  16.4 s load from the page cache, with denoise at 20.0 s (1.3 s/pass). The events
  show nothing to explain a 3× per-pass gap between the cards. It is recorded rather
  than explained: group offload's transfer cost depends on the card's PCIe link and on
  what else the host was doing, and the cuda:0 jobs ran back to back with Klein work
  queued. Read the 1024² figures as 1–1.1 min, with that caveat.
- **Klein, 1024²:** cold 28 s (load 18.4 s, denoise 7.3 s), warm 8.7–9.5 s
  (16 passes at 0.5 s).
- **Klein, 2048² (3fa4cbdc6176):** load 15.5 s, denoise 39.7 s (2.5 s/pass), then OOM
  on entering decode.

## Memory

- **Ideogram:** 17.0–17.1 GiB reserved at 2048², with the int8 transformer streamed
  block by block (group offload), so the card has ~6 GiB to spare. At 1024² the only
  sample inside the job body is 4.3 GiB, taken after denoise. Read it as a floor. Host
  committed is 18.4–21.4 GiB. RSS reached ~45 GB on the cold load, including
  ~23 GB of file-backed weight pages, which a box with 64 GB of RAM would feel.
- **Klein:** all four components resident in bf16 take 18.8 GiB (19216 MB allocated)
  before a step runs. At 1024² decode reserved peaks at 21.6 GiB. At 2048² the denoise
  fits (21.7 GiB reserved entering decode), and the untiled VAE decode then asks
  for 2 GiB more than the card has. Host RAM is ~1 GiB. The 2048 job's
  `host_memory_job_peak_committed_mb` reads 19.0 GiB because its first sample was
  taken before the worker released the cached Ideogram models. The Klein figure itself
  is 1.4 GiB.

## Klein 2048², tiled

Stage 1 of #1945 (#1960), measured on lem 2026-12-13 (develop @ d18debfa, cuda:1, RTX 3090
24 GB, workspace `bench`). The workflow is `workflows/templates/flux3/typography.json` as
built, prompt 4 with the typography suffix (b), and the one change from the OOM run above
is the VAE's `enable_tiling: true`. Tiling alone was enough, so the `on_demand` residency
fallback was not needed.

| Job | Run | Size | Seed | Wall | Peak VRAM reserved | Host committed | Notes |
|---|---|---|---|---|---|---|---|
| 997ebf61cec6 | 20261213-234901-5d3a2c71 | 2048² | 1945 | 0.9 min (55 s) | 21.8 GiB (22286 MB) | 1.7 GiB | cold: load 3.9 s (weights in the page cache), encode 0.3 s, denoise 44.4 s (16 passes at 2.8 s), tiled decode 1.6 s, save 0.1 s |
| 421ae8eb6648 | 20261213-235017-f2357257 | 2048² | 1946 | 0.8 min (48.7 s) | 21.8 GiB (22286 MB) | 1.6 GiB | warm (a new seed, so the step cache could not serve it): encode 0.1 s, denoise 46.2 s (2.9 s/pass), decode 1.5 s |
| d9d508b78511 | 20261213-235114-14f30344 | 1024² | 1945 | 9.8 s | — | — | the template's default size, tiling on: denoise 8.6 s (0.5 s/pass), decode 0.2 s |

- **Seams: none.** At full resolution, a crop of 997ebf61cec6's label (x 700–1400,
  y 920–1360) crosses both 1024-pixel midlines and shows no seam, step or tone shift
  through any letter: "HONEY" and "Raw & Unfiltered" both sit across a midline. A second
  crop (x 824–1224, y 1420–1620) on the small print "Alder Hill Apiary", across the
  x midline, is clean too.
- **Lettering:** 16/16 at 2048² (997ebf61cec6) and 16/16 at 1024² (d9d508b78511), with
  nothing else written. Tiling leaves the 1024² result as it was.
- **Memory:** the minimum free reading was 1.5 GB, and allocated peaked at 19.2 GB.
  2048² fits a 24 GB card, with little to spare.
- **Verdict:** with a tiled decode, Klein at 2048² is a measured option at ~0.9 min cold
  and ~0.8 min warm. The Results row's OOM stands as the untiled figure.

**Ideogram weights deleted (Q2, plan v3).** Because Klein passed at 2048², the
remaining case for Ideogram (native 2048²) is met without it, so
`ideogram-ai/Ideogram-4.6-dev` was removed from lem with `delete_model` on 2026-12-13,
freeing 37,967,019,590 bytes (~38.0 GB). `bench/workflows/ideogram4-t2i.json` now needs
that download again before it can run.
