# TaoMate-RefVSR probe: its upsampler and ref2va adapter against dw's v1 upscale + tiled refine

Stage 1 of #2019 (#2037), plan v1. The question: does TaoMate-RefVSR's upsampler, together with its Ref2VA LoRA adapter, beat dw's own v1 latent upscale plus a `refine_tiles` refine on an H3 take? This record holds what the probe found. **It stopped at gate G1:** dw's strict v1 loader refused TaoMate's upsampler. Under the plan, a failing gate stops arm B, and there is no B′ arm. The build-or-not is Don's (the question at the end).

Run on 2026-12-19, on lem (2x RTX 3090), with dw at develop `f08e7f57`. Total GPU time was about 1 minute: the one G1 job.

## Vendor facts

| What | Value |
|---|---|
| Repo | HF `TaoLiveAIGC/TaoMate-RefVSR` |
| Commit seen | `af5609462769ef88096229319e75963ed65e4c79` (lastModified 2026-12-17T11:42:05Z) |
| Files | `.gitattributes`, `LICENSE`, `NOTICE`, `README.md`, `adapter.safetensors`, `config.json`, `upsampler.safetensors` |
| `config.json` base | `MiniMaxAI/MiniMax-H3` at `base_revision` `12253298adb81e36757eabebb81d2ba1c0cc70cc`, `base_variant` `Ref2VA` |
| lem's base | `MiniMaxAI/MiniMax-H3` `main` on lem is `12253298adb81e36757eabebb81d2ba1c0cc70cc`, taken from `list_models`. **It matches.** Nothing was re-downloaded. |
| `config.json` defaults | `default_steps` 2, `default_sigma` 0.5, `default_scale` 2, `lora_rank`/`lora_alpha` 128, `dtype` float32, `inference_mode` `full_clip`, fps 24. It names no 3-step midpoint, so arm B kept the plan's `refine_sigmas [0.5, 0.25, 0.0]`. |
| Vendor peak memory | 19.20 GiB of GPU memory and **50.23 GiB of host RSS**, for a 121-frame 480p to 2K pass (README) |

The README's usage notice, quoted:

> governed by the MiniMax H3 Community License … For academic research and demonstration; no commercial use under this release's usage notice.

No TaoMate GitHub code was fetched or run. The only download was `upsampler.safetensors` (1.29 GB). `adapter.safetensors` was never downloaded, because G1 failed before arm B's refine could need it.

## Arms and input

| Arm | Workflow | What it runs |
|---|---|---|
| A | `bench/workflows/refvsr-a.json` | Encodes the take with `encode_h3_latents`, then dw v1 `upscale_h3_latents` to 1920x1088. Then a t2va refine with `refine_tiles` (1344x768, overlap 256) at strength 0.2, 5 steps, `video_shift` 6, with the turbo fl2v 768p LoRA, `hold_audio` and no references. Then decode and `pair_audio`. |
| B | `bench/workflows/refvsr-b.json` | Encodes the take, then runs TaoMate's `upsampler.safetensors` through `upscale_h3_latents` and decodes a preview (the G1 frames). Then one untiled ref2va refine with the two cast stills as `<Picture 1>`/`<Picture 2>` and the `adapter.safetensors` LoRA at `revision` `af560946…`, scale 1.0. It refines at `refine_strength` 0.5 for 3 steps on `refine_sigmas [0.5,0.25,0.0]`, with `hold_audio` and the take's prompt. Then decode and `pair_audio`. |
| G1 | the first 4 steps of arm B (encode, upscale, preview decode, mux) | The gate: does the upsampler strict-load as v1, and do its frames decode before any refine? |

Both workflows declare `host_ram_gb: 56` and pass `python -m dw.validate`. `bench/arms/refvsr-2019.json` lists the two arms. It files them under the closest existing scene, `s3-dialogue-walk` (two faces, dialogue), with their own moments (frames 12, 62, 112), so that `bench/scenes.json` gains no unverified crop.

Input: workspace `h3-quality` take `H3Ladder_L0_544_int4_t4_sage/20261013-035349-fa5ef3b5/final/H3Ladder_L0_544_int4_t4_sage-episode.1-0.0.mp4` (job `533333052e2a`), hard-linked into workspace `bench-refvsr`. It is 960x544, 124 frames at 24 fps (5.17 s), with 32 kHz stereo audio (`pcm_sha256 ead05a17…a03a`). It shows two faces (Howie, Pat; references `asset:cast/howie.jpg`, `asset:cast/pat.jpg`) and a crossword grid. **The take has no legible text**, so the plan's text-crop comparison had no text to test. The H3 latents were re-encoded from the saved mp4, since the original run saved none.

## Gates

| Gate | Result | Evidence |
|---|---|---|
| G1: upsampler strict-loads as v1 and decodes frames | **FAIL** | Job `6d58eea01914` (run `20261219-125005-43f199c6`, cuda:1, about 60 s wall). Step `upscale` failed with: "The upscaler weights are not the v1 MiniMax-H3 latent upscaler this task runs: 4 unexpected (first: spatial_residual.depthwise.bias). Point weight_name at a v1 checkpoint". There were 0 missing keys and no reshapes. Host peak committed was 29,217 MB (28.5 GiB) at the failure, against the vendor's 50.23 GiB for a full pass. No frames were decoded. |
| G2: adapter LoRA keys map (fails at 0) | **not reached** | Arm B stopped at G1, and the adapter was not downloaded. |

## Per-arm results

| Arm | Job | Wall | Peak VRAM | Peak host RSS (vendor 50.23 GiB) | SFace cosine (`face_drift`) | Audio unchanged |
|---|---|---|---|---|---|---|
| A | not run | - | - | - | - | - |
| B | stopped at G1 (`6d58eea01914`) | ~60 s to the failure | not reported | 28.5 GiB committed at the failure | - | - |

There were no `compare_outputs` text crops: no arm produced output, and the take has no text.

## Deviations from the plan

- **Arm A was not run.** The plan's comparison is A against B. With B stopped at G1, A alone answers nothing the ladder records don't already hold, so its ~20 minutes of GPU time were saved. It is ready to run, as `bench/workflows/refvsr-a.json`, if B comes back.
- **Arm A's prompt is reference-free.** `refine_tiles` refuses a prompt that names `<Picture N>`: a tile refine sees only the latents canvas. So arm A uses the take's description with the subjects described inline, the same soundscape and the same music.
- **No HD first-frame reference in B.** dw has no first-frame extract task (only `get_last_frame`), so arm B's references are the two cast stills only. The plan allowed this ("if it can be placed").
- **The upsampler is read at `main`, not pinned.** `upscale_h3_latents` pins a revision only for a `KNOWN_UPSCALER_SOURCES` entry, which this stage may not add. G1's validate showed `revision: null`. The commit seen above, `af560946…`, is what `main` was on the day. The adapter LoRA is pinned by `revision` in arm B.

## Reading

TaoMate's `upsampler.safetensors` is not a v1 MiniMax-H3 latent upscaler. It is v1's full key set, with nothing missing and nothing reshaped, plus a `spatial_residual` depthwise branch of 4 extra tensors. dw's loader is strict by design: it refuses unexpected keys rather than dropping them silently. Running TaoMate's upsampler as its authors intend needs that branch in dw's upscaler module, which is an engine change this stage was barred from. Loading it non-strictly would discard the branch: that would test a model TaoMate didn't ship, which is the B′ the plan rules out. The adapter half was never reached, so whether its rank-128 LoRA maps onto dw's Ref2VA transformer is still open. The release is research-only, with no commercial use under its usage notice, so even a passing probe would add a non-commercial dependency to whatever adopted it. On this evidence TaoMate is not adoptable without an engine stage. Whether one is worth it is Don's call.

**Decision for Don:** stop here (TaoMate not adopted), or plan an engine stage that loads the upsampler's `spatial_residual` branch and then re-runs this probe (G2, arms A and B).
**Kind:** scope   **Default:** stop: #2019 closes with TaoMate not adopted, and this record stands.
**If otherwise:** a re-plan adds an engine stage (the residual branch in the v1 upscaler module, plus a `KNOWN_UPSCALER_SOURCES` pin), then this probe re-runs, with the release's non-commercial notice as a known constraint.   **Reversible:** yes
