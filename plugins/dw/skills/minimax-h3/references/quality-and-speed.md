# MiniMax H3: the base-model quality path and measured speed levers

Part of the `minimax-h3` skill; its *Hard rules* say when to read this.

Measured on a CUDA box (RTX 3090 24 GB, `sage_hub`), 1344x768, 4 references
(2 portraits, 2 voice clips), 124 frames, seed 42, #863. **These are CUDA
numbers**: MPS has no sage backend and runs several times slower, so take the
ordering, not the minutes. Face score is realism at native-resolution crops,
judged from frames by a model (5 = cinema-grade photographic).

## Quality ladder

Base model = `lora_model_name: null`, shift video 12 / audio 3. Turbo = the
shift the LoRA names.

| Rung | Canvas | Weights | LoRA | Steps | Attn | Min | Face /5 |
|---|---|---|---|---|---|---|---|
| L0 | 960x544 | int4 | ref2v 4-step v0.1 | 5 | sage_hub | 3.5 | 2 |
| L1 | 1344x768 | int4 | ref2v 4-step v0.1 | 5 | sage_hub | 5.4 | 2.5 |
| L7 | 1344x768 | int8 | ref2v 4-step v0.1 | 5 | sage_hub | 7.2 | 3 |
| L3 | 1344x768 | int8 | ref2v 8-step v1.0 768p | 9 | sage_hub | 11.2 | 3 |
| L4 | 1344x768 | int8 | ref2v 8-step v1.0 768p | 9 | native | 14.5 | 3 |
| B4 | 960x544 | int4 | none | 12 | sage_hub | 6.6 | 3 |
| B1 | 960x544 | int4 | none | 30 | sage_hub | 15.1 | 3 |
| B5 | 1344x768 | int4 | none | 12 | sage_hub | 11.8 | 3.5 |
| B6 | 1344x768 | int4 | none | 8 | sage_hub | 8.5 | 1.5 (duplicated a character) |
| B3 | 1344x768 | int8 | none | 12 | sage_hub | 12.9 | 3.5 |
| L5 | 1344x768 | int8 | none | 30 | sage_hub | 29.5 | 4 |
| L6 | 1344x768 | int8 | none | 30 | native | 44.2 | 4 |
| P1 | 1344x768 | int8 | none | 30 | sage_hub + `first_block` 0.05 | 23.1 | 4 |
| P6 | 1344x768 | int8 | none | 30 | sage_hub + `first_block` 0.08 | 19.5 | = P1 (Don) |
| M2 | 1344x768 | int8 | none | 30 | sage_hub + `mag` 0.06, H3 ratios | 18.1 | = P1 (Don) |
| C1 / C2 (close-up) | 1344x768 | int8 | none | 12 / 30 | sage_hub | 13.9 / 22.8 | 4 / 4 |
| L1s / L7s | 1344x768 | int4 / int8 | ref2v 4-step v0.1 | 5 | sparse | 5.2 / 6.5 | = L1 / L7 (Don, 3 seeds) |
| B3s | 1344x768 | int8 | none | 12 | sparse | 12.1 | = B3 (Don, 3 seeds) |
| L5s | 1344x768 | int8 | none | 30 | sparse | 26.6 | = L5 (Don, 3 seeds) |

- **Faces**: turbo LoRAs plus int4 cause the smeary faces, not resolution. The
  base model at int8 fixes it: `lora_model_name: null`, 12-30 steps, shift
  12/3. A close-up is already 4/5 at 12 steps.
- **Composition** (who stands where): `sage_hub` against `native` never moves
  it. `sparse` against either keeps the shot but shifts details (a figure's
  height, props), so a draft and its final use the same backend. Quantization
  doesn't move it on a turbo LoRA (L1 = L7) but does on the base model (int4
  vs int8); a different LoRA family re-stages; base step count doesn't move
  blocking on the measured seeds, but a final can still cut away or paste a
  reference in that its draft didn't (#1911), so check the final's whole take
  (*Ramp* §3).
- **Steps**: the base floor is 12. 8 steps duplicated a character (B6).
- **Two-character shots at 960x544 smear** (~60 px faces): render them at
  1344x768 from the start, not at 544 and upscaled.
- **Draft then final**: pick the path by target and render a cheap draft
  before the final. See *Ramp* below.
- **Transformer build** (`transformer_build`, on these minimax
  templates: `reference-to-video`, `composable-references`,
  `chain-matched-and-aligned`, `chain-matched-to-audio`,
  `chain-video-continuity`, `dialogue-short`, `music-video`):
  `comfy_int8` loads ComfyUI's
  ready-made int8 transformer in place of `sdnq`, the default. At 1344x768 it
  took 7-20% less time per pass than SDNQ int8 and about 16 GB less host RAM
  (51 GB against 67); Don judged its clips as good as SDNQ int8's or better.
  Against SDNQ int4 it is faster (33 s a pass against 38.5) but takes more host
  RAM (41-51 GB against 29). `weights_dtype` then sets only the text encoder.
  It needs CUDA and diffusers 0.44 or newer (`validate_workflow` refuses it
  otherwise: use `sdnq`), and its first run downloads 34 GB. **The same seed
  gives a different clip on each build**, so a draft and its final use the same
  one. The rungs above were all measured on `sdnq`.
- **Submit freely**: the server holds a second heavy job, queued with
  `waiting_for`, until host RAM frees.
- **Frame ceiling** at 1344x768 with 4 references is 124; 141 was refused
  (23.9 GB > 23.6). Write to 124 or drop a reference.

## Ramp

Spend GPU time on quality in two tiers: a draft to approve the shot, then a
final of the same shot. Pick the path by the target **before the first
render**, because a draft only carries to a final on its own path.

### 1. Pick the path

Both tiers use the same template (`templates/minimax/reference-to-video`, or
`templates/minimax/dialogue-short` for a cut). `attention_backend=sage_hub`
is an argument on every H3 template, `dialogue-short` included. Set it at
both tiers only on a CUDA server with `DIFFUSERS_TRUST_REMOTE_KERNELS=true`
(it never moves composition). Without that the job fails at load and
`validate_workflow` warns `attention_backend_unavailable`: keep the default
`sparse` at both tiers.

The H3 templates default to `attention_backend=sparse` with top-k routing
(`sparse_topk` 0.15), which shifts details against sage (see *Composition*).
The sparse rows below were timed at `sparse_tau` 0.5, 6-12% faster than
`sage_hub` with equal faces and staging on 3 seeds (#931). Top-k is faster
again at equal or better faces (#932): L7 ~6.0 min, L5 ~24.4 min. Its
draft-to-final carry is not separately measured (a reference cut on top-k is
recorded once, #1911); the draft and the final share the setting either way. Draft and final always share one backend: pass
the backend the row names at both tiers.

**`dialogue-short` at 1344x768** (every rung below is that canvas): a shot
with 4 references must be 124 frames (*Frame ceiling* above). The default
`shots` list's `tag` (`shots[4]`) is 141 frames with 4 references, so
`validate_workflow` refuses it at `variables.shots[4]`. Pass your own
`shots` argument at both tiers: `get_workflow` the template, copy
`variables.shots`, set `shots[4].num_frames` to 124 (or drop a reference
from it), and pass the list unchanged at draft and final. A cut you write
follows the same rule: every 4-reference shot at 124. Check the trimmed
shot's line still fits 5.17 s.

| Target | Draft | Final | Only these change |
|---|---|---|---|
| **TV** (sitcom, social, previs) | **L1s**, ~5.2 min | **L7s**, ~6.5 min | `weights_dtype` `{int4}` to `{int8}` |
| **Cinema** (realistic faces), sage | **B3**, ~12.9 min | **M2**, ~18.1 min (or L5, ~29.5) | `num_inference_steps` 12 to 30; M2 adds `cache` |
| **Cinema**, sparse | **B3s**, ~12.1 min | **L5s**, ~26.6 min | `num_inference_steps` 12 to 30 |
| **Close-up** | **C1**, ~13.9 min | ship the draft | nothing |

- **TV.** Both rungs are 1344x768 on the 4-step Ref2VA v0.1 LoRA:
  `lora_model_name` `lightx2v/Minimax-h3-Turbo`, `lora_weight_name`
  `minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors`,
  `num_inference_steps` 5, `video_shift` 12, `audio_shift` 3. L1 is
  `weights_dtype` `{int4}`, L7 is `{int8}`; `attention_backend=sparse` (the
  default) at both tiers. Under sparse, L1s -> L7s kept staging on 3 of 3
  seeds and matched sage; the TV faces smear a little under either backend
  (the turbo LoRA, not attention; #931). **L0** (the same at 960x544,
  ~3.5 min) is a throwaway sketch only. Its staging did carry to L7 (below),
  but it smeared a face at both new seeds, so a face can't be approved on it,
  and two-character shots at 960x544 smear. Render those at 1344x768 from
  the start. The L7 final (3/5) is **not confirmed by ear or in playback**.
- **Cinema.** The base model: `lora_model_name` `null`, `weights_dtype`
  `{int8}`, 1344x768, `video_shift` 12, `audio_shift` 3. B3 is 12 steps, L5 is
  30. On `dialogue-short`, add the 124-frame `shots` above at both tiers. **M2** is L5 plus the template's `cache` argument set to the MagCache
  object with the H3 ratios (-39%; *Speed levers*). The staging carry below
  was measured with P1 (`first_block` 0.05) as the final, not M2. Both tiers warn `lora_disabled`. That is expected: the warning asks
  for the base schedule, and these values are it. Never draft at B4 (960x544
  int4 base) for a 1344x768 final: its staging held on only 2 of 4 seeds.
  The sparse pair (B3s -> L5s) is the same arguments with
  `attention_backend=sparse`: skin equal to sage and staging carried on 3 of 3
  seeds (#931). The sage pair with M2 is still the fastest cinema final;
  sparse with either cache is not measured, so don't combine them.
- **Close-ups**: C1 is B3's arguments on a close-up shot. It scores 4/5 at
  12 steps (C1 = C2), so the draft is the deliverable.

### 2. What carries from draft to final

The composition rules under *Quality ladder* hold: sage never moves
staging, sparse shifts details (so it never changes between tiers), and
base step count doesn't move blocking on the measured seeds (but a final can
still cut away or paste a reference in that its draft didn't, #1911, below); a
different LoRA family re-stages; so does int4 against int8 on the base model. On top of
those:

- keep the seed, canvas, prompt and references identical between the tiers;
- blocking carries, but props and set dressing sometimes don't (a jacket on
  a chair in C1 only).

Measured (#861) on seeds 42, 7 and 1234, judged by Don: B3 -> P1, C1 -> C2
and L0 -> L7 each held staging on **3 of 3** seeds, and B3s -> L5s under
sparse too (#931). L1 = L7 (the TV pair
itself) is measured on **1 seed** (42). B4 -> B5 held on only 2 of 4 seeds
(42, 7, 1234, 99). At seed 1234, B5 (int4) staged like B3 (int8): on the
base model the canvas moved staging more than the weights did. That is one
seed against the int4/int8 rule, which stands until it's measured further.

One counter-sample (#1911): a B3s -> L5s pair on the default top-k routing,
3 references (face, body, place), 175 frames, seed 1011, with identical
arguments but the step count, gave a clean draft and a final that cut hard
to a reference portrait. The 3-of-3 record above measured blocking at
`sparse_tau` 0.5, not reference paste-ins and not top-k, so it doesn't cover
this case. A re-run of that shot with 2 references came out clean; that is
one take, not a rule that 2 references are safer. Keep drafting for
blocking, and check the final on its own (§3).

### 3. What to approve at each tier

- **Draft:** blocking, line delivery, timing and head count. Re-roll the
  seed or the prompt here, and only here.
- **Final:** faces, skin and hair, and its own composition check. A same-seed
  draft doesn't guarantee the final's composition (#1911): before accepting
  a final, check the whole take, frames across it and not just the opening,
  for a hard cut or a reference image pasted in (`reference_leak` in
  `script-to-video/references/beat-review.md`).
- **A final that re-stages or leaks:** first compare its arguments with the
  draft's. One the table doesn't allow is the cause; fix it and re-render.
  If the arguments match the draft's, don't hunt for an argument diff:
  re-roll the final's seed (the draft is spent) or drop a reference, then
  check the whole take again.

### 4. How to judge

- Face crops at native resolution, at fixed frames
  (`get_output_frames`), the same frames at both tiers.
- A contact sheet (`get_output_frames(count=12)`) for staging.
- Head counts on a wide or group shot: count on a few frames from
  `get_output_frames` with `max_dimension` raised or a `crop` on the group,
  not from the sheet. An outside band-video run reports small review frames
  hid a doubled drummer (`references/staging.md` § Reported from outside,
  not probed here).
- `check-script` for the lines.
- A 1-5 face score, recorded on the run with `set_note`.

Claude can't judge audio by ear (voice timbre, lip-sync feel, room sound)
or motion (smear, flicker) in playback. Say so in the note, and ask a
human for those.

### 5. Cost

Quote `validate_workflow`'s `plan.estimate` for each tier, draft plus
final. For `dialogue-short` and `reference-to-video` the quote is a declared
per-step price (#1908), not observed history or a proportional scaling of
frames: each shot costs `setup_s` (150 s) plus its steps times a step time
that grows with its frames, its reference count and its canvas, and the shots
are summed. It is `derived`, whatever this box has run; what it has run at the same
drivers, `transformer_build` included, is beside it in `observed_minutes` and
`observed_runs`. It is fitted on image
references, so only image references with a source set are counted; a voice
reference (about 4 s a step) is not (#1959). Other templates scale by
steps, canvas and frames (#866), but not by
`weights_dtype`, `attention_backend`, `cache` or a null LoRA. When one of
those moves it sets `low_confidence` and names the variable in `differs`.
Every rung above moves one. Quote that rung's minutes from the ladder instead
(the *Attn* column says which backend they were measured with), and say
which figure you are quoting.

A batch is not each job's minutes over the card count. Read
`plan.host_memory.concurrent` on the same answer: how many of these runs the
host's RAM holds at once (absent on a single-card host, where it is 1). Quote
the batch as finishing at now + Σ estimates ÷ `concurrent`. At 1 the jobs run
one at a time however many cards are free, and validate warns so: say that
in the quote, before the user approves the batch.

## Past 768p: the latent refine

H3 renders at most 768x1344. A sharper deliverable is a second pass on the
take's own latents, not a re-render: `upscale_h3_latents` scales the base
take's latents (cap 1920x1088 or 1088x1920), and an H3 step with `latents`,
`hold_audio` (the take's soundtrack) and `refine_strength` re-denoises them -
in feathered tiles (`refine_tiles: {width, height, overlap}` on the 32 px
grid) so 1080p fits a 24 GB card, about 12 min on an RTX 3090 for 124
frames. The recipe, the strength bands and the one-decode rule are the
`workflows` guide's *Refining above 768p in tiles*, *Promoting an H3 take to
768p in latent space* and *Refining the upscaled latents: refine_strength*;
`refine_sigmas` (*Explicit refine sigmas*) replaces the shift-spaced schedule
with the sigma points themselves when a measured schedule is wanted. Validate
refuses a full-frame refine whose size disagrees with the upscaled latents,
and references, guides and keyframes in tile mode. A regional fix of one area
of a good take is `templates/minimax/regional-edit` (`references/regional-edit.md`),
not a refine of the whole canvas.

## Prompting the base model

- It invents an extra person unless every subject is placed explicitly
  ("Howie at frame left, Pat at the right end of the desk"). A head-count
  sentence ("exactly two people") alone failed three times.
- Name the set dressing (chair, desk items) in every shot of a sequence, or
  each shot draws its own set: a chair changed between two close-ups.

## What does not help

- **Realism People LoRA**: its header says `base_model: minimax-h3-fl2va`,
  `training: text_to_video`, rank 32. It is inert on `reference-to-video`
  (Ref2VA) despite `r2v` in the filename. It works on FL2VA/I2VA (4/5) but
  those lose the voice and identity references.
- **LTX-2.5 refine-in-place on an H3 shot** is not a face fix: cleaner edges,
  waxy skin, identity drift (2.5/5, 2/5).
- **A stronger whole-frame second pass on a plastic-looking turbo take**
  (`templates/minimax/h3-seam-pass` at `refine_strength` 0.5 or 0.6, int4):
  it keeps the movement and lip sync, but judged blind it gave no visible gain
  on one clip and looked worse than the untouched take on the other. Re-render
  on the base model at int8 instead.

## Speed levers

Per phase, from the job event log (minutes unless noted):

| Rung | Change | Denoise | s/pass | Total | vs baseline |
|---|---|---|---|---|---|
| B3 | 12 steps | 10.24 | 55.8 | 12.89 | |
| P2 | + `first_block` 0.05 | 10.31 | 56.3 | 12.79 | 0% |
| P4 | + `text_kv` | 10.24 | 55.9 | 12.69 | ~0% |
| P3 | + compile `repeated_blocks` | 14.02 | 288.6 first, 55.2 rest | 16.58 | +29% |
| L5 | 30 steps | 26.97 | 55.8 | 29.49 | |
| P1 | + `first_block` 0.05 | 20.61 | 42.2 avg | 23.06 | **-22%** |
| P5 | + `taylorseer` interval 3 order 1 | | | OOM at 2 min | |

Denoise is 80-91% of a job, ~56 s/pass with int8 weights streamed by
block-level group offload: compute-bound, not PCIe-bound.

- **`sage_hub`**: -23% at turbo 8-step, -33% at base 30 against `native`,
  visually lossless. `attention_backend` is an argument on every H3 template
  (the H3 step only); the default is `sparse`, 6-12% faster than `sage_hub`
  on the ramp rungs and runnable without extra packages. `sage_hub` needs
  CUDA, the `kernels` package and `DIFFUSERS_TRUST_REMOTE_KERNELS=true`; on
  mps or cpu it passes validate and fails at run time, while `sparse` there
  falls back to dense with a warning. Pick the backend before seed-hunting:
  sparse and dense give different samples for one seed, so switching on a
  kept seed (or changing `sparse_tau`/`sparse_topk`) re-rolls the motion.
- **Caches at 30 base steps** (#875, `sage_hub`, int8, against L5 at 29.5 min):
  - **MagCache 0.06 with the H3 ratios**: 18.1 min, **-39%**, skipping 15 of
    29 forwards. The cinema-final cache. Copy the whole `cache` object from
    `get_guide("acceleration", section="MiniMax-H3 ratios")`; its
    `num_inference_steps` 29 goes with a 30-step call.
  - **`first_block` 0.08**, `{"type": "first_block", "threshold": 0.08}`:
    19.5 min, -34%. The fallback where no calibrated ratios apply (another
    step count, say). 0.10 reached -40% but is past the ship line.
  - `first_block` 0.05: 23.1 min, -22%, held on a second seed and a close-up.
  - At 20 steps the saving is the step cut: 18.9 min with `first_block` 0.05,
    20.3 min uncached.
  - Don judged P1 (`first_block` 0.05) and both picks `ok` against L5, motion
    and audio included.
- **Using a cache**: `cache` is an argument on every H3 template and `null`
  (the default) is off. Use it at ~20 or more base steps only, never with the
  turbo LoRAs: it skips nothing on a short schedule yet still perturbs the
  result.
- **A new shape's first pass**: it was about +6 min (351 s at 226 frames,
  374 s at 243 on a 3090) the first time a box ran a size, dtype, attention
  backend or frame count (#1697): SDNQ's Triton autotune. #1910 pinned it
  away, so no H3 template's quote adds a first-pass term now (#1959) and a
  new shape needs no extra budget for it.
- **`torch.compile`**: +289 s on the first pass, ~1% per pass after. A net
  loss for one job; it breaks even only across ~16 shots at one shape in one
  warm worker.
- **`text_kv`**: no measurable effect on Ref2VA.
- **`taylorseer`**: OOM at this canvas with 4 references.
- **pi-H3 (4-step DWD adapter)** is not a speed lever. It is a 4-step adapter that runs
  on the AdaLN-pruned H3 in LakonLab's own stack, outside dw. At 960x544x124 on a 3090 it
  took 97-377 s to generate, plus 2.5-3 min of load in every process. The shipping
  turbo-4step `image-to-video` took 87-89 s cached (106 s cold).
  - Its face hold was better on 5 of 6 matched clips, but one fight clip lost the face
    entirely.
  - dw doesn't run it: it would need a second transformer and a non-VAE latent path.
  - Use the turbo LoRA.
- **Did a speed setting change the output?** Run it with and without the setting (same seed) and pass both to `compare_outputs`; read the PSNR against the bands in the workflow guide's *Assessing a run's output* (about 44 dB is rerun noise, 23-27 dB is changed numerics with the same shot, about 19 dB is a re-staged shot). An H3 chain can differ rerun to rerun at one seed (workflow guide, the H3 guides section), so for a chain run the baseline twice too and count only a difference well outside that gap.
