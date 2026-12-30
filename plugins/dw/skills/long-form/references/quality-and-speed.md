# Quality, speed and cost for long pieces

Part of the `long-form` skill. Always quote `plan.estimate` from
`validate_workflow`. These figures are here to explain a quote and to plan
a piece, not to replace the estimate.

## Measured costs (RTX 3090, 24 GB)

Unless a row says otherwise, these are H3 chains at the template defaults:
960x544, 5 steps with the 4-step turbo LoRA, int4, sparse attention.

| What | Wall time | Source |
| --- | --- | --- |
| `templates/minimax/chained-segments` cost row, guide, 3 x 124 frames | 5.3 min | the template's `cost` (median of 5 runs); the earlier seam A/B measured guide at 13.5 min against last_frame's 9.6 |
| 10-segment take (about 43 s), check on, `retries: 0` | 20.6 min (S1), 18.2 min (S2) | `bench/records/check.md` |
| 6-segment take, one segment re-rolled | 14.4 min | `bench/records/check.md` |
| 2-minute take, guide, no counter | 52 min | `bench/records/counters.md`, *Round 3* |
| 2-minute take, `shot: static` (anchor 0.25) | 69 min (+32%) | same |
| 2-minute take, last_frame + `look_hold` + anchor 0.25 (a knob) | 48 min | same |
| 2-minute take, `shot: static_long` (keystone slot `last`) | 57-62 min | `bench/records/structural.md`, *Keystone slot*; plain keystone 53 min |
| `templates/minimax/repair-segment`, one segment | 8.1 min | `bench/records/repair.md` |

- **Per output minute.** From the two-minute walls, that is about 26 min per
  minute for a guide chain and about 35 min for a static one. A short chain
  costs more per minute, because the model load and the first-pass stall
  are fixed costs.
- **The cost row is a 3-segment figure.** The catalog template itself, run
  for 2 minutes with `shot: static_long`, took 59.2 min
  (`bench/records/tiers.md`). Quote `plan.estimate` and scale by length from
  that.
- **Same seed does not promise the same take.** dw's settings default to
  `cudnn_benchmark: false` with `cudnn_deterministic: true`, which cost
  nothing measurable on H3 (`bench/records/determinism.md`), yet an H3 chain
  has still differed run to run on one seed, sometimes from frame 0 (cause
  unknown). Rerun the baseline before crediting a difference between two
  takes to what you changed. The first job on a fresh worker narrates the
  flags it ran with (`torch: cudnn benchmark=...`).
- **A same-seed draft doesn't guarantee the final's composition** across
  tiers either. On the H3 cinema ramp a 30-step final with the draft's exact
  arguments cut hard to a reference portrait that its 12-step draft never
  showed (#1911). The draft still approves blocking; before accepting the
  final, check the whole take, frames across it and not just the opening.
  The `minimax-h3` skill's quality-and-speed reference (*Ramp* §3) says what
  to do when it cuts away.

## The tier dial

The design names three tiers for every family:

- **draft**: approve blocking, timing, head count and line delivery. It is
  the cheapest path whose staging usually carries to the final; check the
  final's frames.
- **standard**: the default for a deliverable, chosen quality-first.
- **best**: the highest measured quality, at any cost.

Defaults favour quality. A speedup with no marked loss becomes a default.

- **The `tier` argument** (measured, `bench/records/tiers.md`) is on
  `minimax/chained-segments`, the three `chain-*` templates,
  `dialogue-short` and `music-video`. `tier: draft` uses fewer steps on
  the same canvas and weights: 4 steps for a guide chain, 5 for the Ref2VA
  ones. It is 28-44% cheaper and keeps the standard take's staging at the
  same seed, so approve blocking and timing on it, never texture.
  `standard` is the default. `tier: best` is 1344x768 on int8 weights, the
  cleanest take measured, at 1.3-1.7x standard's wall time. It re-stages,
  needs about 65 GB of host RAM per job, and runs one at a time on a 128 GB
  box. On a static shot, `weights_dtype: "{int8}"` alone at standard is
  cleaner for 0-5% more time (2-minute `static_long`: seam look 1.50 to
  0.66). Offer it when the host runs one H3 job at a time; it is not the
  default. Any argument you pass still wins over the tier. Promote a draft
  you like with `rerun_job(job_id, arguments={"tier": "standard"})`: the
  rerun keeps the draft's seed, so usually its staging; check the final's
  frames. `best` re-stages, so it is a
  render of its own, not a promotion. LTX chains have no tier: their
  schedule is fixed, and the step up is `ltx2/upscale-clip`.
- **The transformer build** (`transformer_build`, measured on single clips in
  `bench/records/h3-comfy-int8.md`) is on the three `chain-*` templates,
  `dialogue-short` and `music-video`, not on `chained-segments`. `sdnq` is
  the default. `comfy_int8` loads ComfyUI's ready-made int8 transformer: at
  1344x768 with the int8 text encoder of `tier: best` it peaked at 51 GB of
  host RAM against SDNQ int8's 67, at 7-20% less time per pass. It declares
  `host_ram_gb` 50 under every `tier`, so pass it with `tier: best` on a host
  too small for that tier's 69. Two `best` jobs with it ran at once on a
  128 GB box with a card each, peaking at about 52 GB apiece; the server
  queues the second if host RAM is short. At `draft` and `standard` it is faster than SDNQ
  int4 but takes more host RAM. It needs CUDA and diffusers 0.44 or newer,
  and its first run downloads 34 GB. **The same seed gives a different take
  on each build**: keep one build from draft to final.
- **LTX-2.5 parity** (Task 23, `bench/records/ltx.md`): measured.
  `last_frame` stays the `templates/ltx2/chained-segments` default. Cap an
  LTX take at about 15-20 s (3-4 segments), then cut and start the next
  shot from a fresh still of the subject. `templates/ltx2/extend-clip` is a
  knob at about 2.1x the wall time, for a subject that stays in frame.
  `look_hold` on LTX wins on numbers, is invisible by eye and is safe on a
  moving camera; it is the `ltx2/chained-segments` default (pass false for
  the plain chain).
- **Windowed refine seam pass** (`templates/minimax/h3-seam-pass`):
  measured. It wins as a seam pass on every shot type and is not a burn fix
  (`bench/records/structural.md`, *Step 4*). It costs about 36-40 GPU-min
  per minute of take on a 24 GB card (18.5 min for a 26 s take, model load
  included) at about 16 GiB peak, on top of the chain that made the take;
  offer it only for a take worth that.

## What does not buy quality on a long take

- **More counters on a moving shot.** Every guide counter lost seam look on
  the arc (`bench/records/counters.md`).
- **Re-rolling texture drift.** The re-roll inherits the carry
  (`bench/records/check.md`).
- **A longer static chain on `shot: static`.** Cut at about 30 s, or use
  `shot: static_long`. A two-minute static take is unusable on every counter
  in `bench/records/counters.md` (*Round 3*); keystone slot `last` holds it
  for two minutes on both seeds, with the pose easing back every 4.25 s
  (`bench/records/structural.md`, *Keystone slot*; `levers.md`).

## Apple Silicon

`templates/minimax/chained-segments` at its defaults is refused on a 24 GB
Mac: about 18.3 GB is projected against an approximate 17.8 GB working set (the device reports the real limit). 768x448 passes
under guide continuity. `num_frames` cannot be lowered below 124
(`docs/ACCELERATION.md`). The bench ran on CUDA only. The design carries the
levers' ordering to MPS, but not the minutes.
