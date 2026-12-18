# Kandinsky 6.0 VSR 2.0 (distilled, 2 steps) - audit for #1937

Research date: 2026-12-13. Audited by claude-opus-5-5 (anthropic), as the build of stage #1937 (feature #1934, stage B).
This record covers `kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers` and asks whether it can
replace VSR 1.0 (`kandinskylab/Kandinsky-6.0-VSR-distilled2steps-5s-Diffusers` @ `627b5841`) in
`workflows/templates/kandinsky6/upscale-clip.json`. The 6.0 family as a whole is in
`2026-10-06-kandinsky-6-audit.md`.

**Verdict: pass.** The template is repinned to 2.0 @ `8e0e442f31ddb946d5249da15f4d4ab1eff3bbb4`.
`generate-and-upscale.json` stays on 1.0, which is a non-goal of the plan.

Abbreviations: `P` = diffusers at lem's installed commit `c09288269fc9aa6902686dc29c38ef6af77c8d65`
(`__version__` 0.44.0.dev0, read through `get_diffusers_state`). The local venv runs 0.43.0. Its
`pipeline_kandinsky6_sr.py` and `transformer_kandinsky6_sr.py` are byte-identical to lem's, so the line numbers
below hold for both.

## Sources

| Source | Type | Contribution |
|---|---|---|
| HF API `models/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers` (`?blobs=true`), rev `8e0e442f` (created 2026-11-23, last modified 2026-12-02) | primary | File list, LFS shas, sizes |
| Same for VSR 1.0 @ `627b5841` | primary | Baseline for the blob comparison |
| 2.0 `README.md` (model card), `model_index.json`, `scheduler/scheduler_config.json`, `transformer/config.json` | primary | Usage, lineage tag, sampler config |
| `P/pipelines/kandinsky6/pipeline_kandinsky6_sr.py`, `P/models/transformers/transformer_kandinsky6_sr.py`, `P/schedulers/scheduling_piflow.py` | primary (code) | What the pipeline actually does with frames, fps and the shift |
| lem `list_models` after `download_model` | primary (measured) | Size on disk, resolved commit |
| Job `b9bafb70e692` on lem (RTX 3090), the template at its defaults on `asset:k6up/h3-25fps-864x480-121f.mp4` | primary (measured) | Time and peak memory on 2.0 |

## What changed from 1.0 (blob comparison)

| Path | 1.0 vs 2.0 |
|---|---|
| `model_index.json` | identical (same `Kandinsky6SRPipeline` and component classes) |
| `vae/` (config + weights) | identical blobs |
| `latent_upscaler/` (config + weights) | identical blobs |
| `transformer/diffusion_pytorch_model.safetensors` | **new weights**, same size (3,187,645,192 bytes), sha `e7213abb…` |
| `transformer/config.json` | one key: `sr_params.scheduler_scale` 3.5 → 5.0 |
| `scheduler/scheduler_config.json` | one key: `shift` 3.5 → 5.0 |

Repo size at `8e0e442f`: 17,483,305,817 bytes (16.28 GiB). That is under the plan's 20 GB stop line and about the
same as 1.0 (17.46 GB). The card's own summary matches the blobs: "same architecture, pipeline code and VAE /
latent-upscaler bank as VSR 1.0; only the SR DiT weights and the sampler shift (3.5 → 5) change."

## The four questions

### 1. Do 15 s clips need a newer diffusers? **No.**

- `check_inputs` (`pipeline_kandinsky6_sr.py:193-211`) sets the only frame rule: `1 + 4k` frames. There is no cap.
- The transformer's RoPE (`Kandinsky6SRRoPE3D`, `transformer_kandinsky6_sr.py:329-342`) has
  `max_pos = (128, 128, 128)` latent positions. That allows up to `(128 - 1) * 4 + 1 = 509` frames. 15 s at 24 fps is
  361 frames, or 91 latent frames, so it fits.
- The real limit on a long clip is memory. The pipeline keeps a full-canvas fp32 accumulator
  (`video_acc`, `pipeline_kandinsky6_sr.py:346`) that scales with frames × output area. It already measured 19.3 GiB
  at 121 frames of 1728x960 output on 24GB.
- Longer clips are outside this stage: the template keeps its 121-frame cap. If longer clips are wanted, that is a
  memory question, not a diffusers bump. No bump is needed or made.

### 2. Does the shift-5 scheduler config ship in the repo? **Yes.**

- `scheduler/scheduler_config.json` declares `PiflowScheduler` with `shift: 5.0`, `nfe: 2`, `n_grid: 10` and
  128 policy substeps.
- `PiflowScheduler` is a `ConfigMixin` with `shift` as a registered config value (`scheduling_piflow.py:157,171-175`;
  its code default is also 5.0). `from_pretrained` therefore loads the repo's 5.0, and the template needs no
  scheduler override.
- `sr_params.scheduler_scale: 5.0` in `transformer/config.json` is not read by the diffusers model (see Q3).

### 3. Does the pipeline resample fps? **No.**

- `Kandinsky6SRPipeline.__call__` has no fps argument.
- Its only `F.interpolate` calls are spatial: the 2.25x pre-upscale at `pipeline_kandinsky6_sr.py:292` and the
  tile resize at `:339`.
- The transformer config's `sr_params` block (including `fps: 24`) and its `attention_params` appear nowhere in
  diffusers. `Kandinsky6SRTransformer3DModel.__init__` takes neither, so they are inert config kept from the
  vendor's own trainer. 1.0 shipped the same `fps: 24`, and stage A (#1936) verified a 25 fps source comes back at
  25 fps.
- The card's example exports at `fps=24`, which is the caller's choice in `export_to_video`.
- Segmind's "24 fps; faster sources resampled" describes Segmind's hosted wrapper, not the pipeline. In this
  template, `restore_to_source(fps: "source")` owns the output fps.
- The measured run (below) on the 25 fps fixture is the check, and the tester's re-run of stage A's cases is the
  verification.

### 4. Does `base_model: VSR-5s-Diffusers` conflict with "retrained from scratch" in a way that matters? **No.**

- The card's front matter tags `base_model: kandinskylab/Kandinsky-6.0-VSR-5s-Diffusers`, and the vendor says the
  SR DiT was retrained from scratch.
- The blobs settle what each statement means. The DiT weights are new (blob table above). The VAE and latent-upscaler
  bank are byte-identical to 1.0, and the architecture config is unchanged except for the scheduler scale. So the
  tag records lineage and component reuse, and "from scratch" is about the DiT weights only.
- For dw, the same pipeline class, transformer class, tile sizes, compile path and input rules apply. Nothing in the
  template depends on how the weights were initialised.

## Measured on 2.0 (lem, RTX 3090, the template at its defaults)

The job was `b9bafb70e692`: 864x480x121 in, 1728x960 out, on the 25 fps fixture with audio. The worker was warm and
the compile cache hit (first pass 7.4 s). The output was deleted after measuring.

| | VSR 1.0 (stage A, #1936) | VSR 2.0 (this audit) |
|---|---|---|
| Job, end to end (warm) | 282–300 s | 283 s |
| SR step | - | load 3.7 s, encode 9.9 s, denoise 243.1 s (30 passes, 1.9 s each), decode 15.0 s |
| Peak GPU reserved | 19,764 MB (19.3 GiB) | 19,764 MB (19.3 GiB) |
| Host committed peak | - | 23.6 GB |

The time and memory are unchanged. The template's `cost` therefore stays at 6.5 min, the figure stage A left in
place after measuring 1.0 at the same warm time. A cold first run (download, load, compile) took 646.7 s on 1.0 and
is not re-measured here: the 2.0 compile is the same graph. The
864-side/19.3 GiB texts in the template, the README row and the skill stay true as written.

**Correction (#1961, 2026-12-13).** The 19.3 GiB figure above does not hold, for either checkpoint. Re-measured on
`develop` @ 795928e2 at the same defaults, the highest sampled reserved memory was 22.8 GiB on a warm 2.0 run
(job `2366350bcf69`, 23,304 MB, 9,390 MB allocated), 21.0 GiB on a first 2.0 run (`cf235f23c259`, 21,504 MB, 9,514 MB
allocated) and 21.8 GiB on a 1.0 `generate-and-upscale` run (`362714304464`, 22,364 MB, 9,514 MB allocated).
`nvidia-smi` showed up to 24,114 MiB of the card's 24,576 during them. The events sample memory only where a phase
starts, so none of these is a true maximum. The template and README texts now carry the new figures.

## Out of scope / not done

- No diffusers bump. None is needed, and the plan says one would be reported rather than made.
- `generate-and-upscale.json` stays on 1.0 (a non-goal of the plan).
- No A/B of picture quality between 1.0 and 2.0. That would be a `taste` question and is not part of this stage.
