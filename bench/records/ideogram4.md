# Ideogram 4.6 dev on lem: lettering A/B against Klein

Stage A of #1945 (#1948). The audit is
`docs/proposals/audits/2026-12-13-ideogram-4.6-audit.md`. Status: **blocked on the
download gate** (below). Nothing has run yet. Every Results row is pending.

## Workflows

| File | Arm | Notes |
|---|---|---|
| `bench/workflows/ideogram4-t2i.json` | Ideogram 4.6 dev, 2048² (default) and 1024² (`width=1024 height=1024`) | `Ideogram46Pipeline` via ModularPipeline, 12 steps, no CFG (the pipeline defaults). SDNQ int8 transformer and text encoder, transformer block-level group offload, text encoder leaf offload, VAE tiled decode |
| `bench/workflows/klein-t2i-lettering.json` | Klein (Flux.3 Klein), as-is and typography-prompted | The `workflows/templates/flux3/text-to-image.json` recipe, prompt upsampler removed, 1024² default, run at 2048² for the size-matched arm |

Same seed for every arm: 1945.

## Download gate

`validate_workflow` on lem (dw 0.25.0-alpha.1, diffusers 0.44.0.dev0), 2026-12-13:
`ideogram-ai/Ideogram-4.6-dev is gated and not accessible with this box's Hugging Face
token`. `downloads_required` reports `access_blocked: true`. The repo files come to
~35.0 GB without `magic_prompt_lora`, which the bench doesn't load (from the HF API's
file sizes; see the audit). Klein needs no download.

Per plan v1, the stage stops here until lem's HF account accepts the licence at
https://huggingface.co/ideogram-ai/Ideogram-4.6-dev.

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

| Arm | Cold min | Warm min | Peak VRAM GiB | Host RAM GiB | Notes |
|---|---|---|---|---|---|
| Ideogram 4.6, 2048² | pending | pending | pending | pending | |
| Ideogram 4.6, 1024² | pending | pending | pending | pending | |
| Klein, 1024² | pending | pending | pending | pending | |
| Klein, 2048² | pending | pending | pending | pending | |

### Lettering scores

| # | Ideogram | Klein as-is | Klein (b) | Layout (5): Ideogram / Klein |
|---|---|---|---|---|
| 1 | pending | pending | pending | |
| 2 | pending | pending | pending | |
| 3 | pending | pending | pending | |
| 4 | pending | pending | pending | seams: pending |
| 5 | pending | pending | pending | pending / pending |

**Verdict:** pending.

## Jobs

None yet.

## Timing

Pending.

## Memory

Pending.
