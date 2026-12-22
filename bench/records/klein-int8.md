# Klein W8A8 int8 probe: does int8 matmul buy wall time on a resident DiT?

Stage 1 of #2015 (#2028), plan v1. The question: on an RTX 3090 (sm_86, int8 tensor cores at twice bf16's dense rate), does a W8A8 int8 FLUX 3 Klein transformer step beat the best bf16 step by at least 15%, with no visible loss? This record holds the numbers. The picture verdict is Don's (Q2 of the plan; the question at the end).

Run on 2026-12-19 on lem, `cuda:0` (NVIDIA GeForce RTX 3090, 24 GB), every arm as a workflow over MCP. Software: dw 0.26.0-alpha.1, torch 2.14.1+cu130 (CUDA 13.0), torchao 0.18.0, sdnq 0.2.8, diffusers 0.44.0.dev0, transformers 5.23.0. Total GPU time was about 9 minutes.

## Arms

All five share the prompt, 1024x1024, 16 steps, `black-forest-labs/flux-3-image-klein` as a `ModularPipeline` with the prompt upsampler removed, and text encoder, transformer and VAE resident on cuda in bf16 (as `workflows/models/flux3-klein.json`). Only the transformer's quantization and compile differ.

| Arm | Workflow | Transformer | Compile |
|---|---|---|---|
| B0 | `bench/workflows/klein-int8-b0.json` | bf16 | off |
| B1 | `bench/workflows/klein-int8-b1.json` | bf16 | `repeated_blocks` |
| S | `bench/workflows/klein-int8-s.json` | SDNQ `{int8}`, `use_quantized_matmul: true` | off |
| T0 | `bench/workflows/klein-int8-t0.json` | `TorchAoConfig`, `quant_type` `torchao.quantization.Int8DynamicActivationInt8WeightConfig` (torchao defaults: the JSON builder instantiates the class with no arguments) | off |
| T1 | `bench/workflows/klein-int8-t1.json` | as T0 | `repeated_blocks` |
| R | not run (see *Rotation arm*) | | |

Prompt: "A weathered fisherman in a yellow oilskin coat mends a net on a wooden pier at dawn, gulls overhead, a red lighthouse behind him, soft golden side light, fine detail in the rope and the wrinkles of his face, 35mm photograph".

## Method

- **Warm-up:** each arm's first job ran seed 1 and isn't counted. It carries the cold load, the quantize and, for B1/T1, the compile. The counted jobs ran seeds 42, 7 and 1234, each with `load_cached: true`.
- **Step cache:** a rerun at a seed already run is served from the step cache and measures nothing. That is why the warm-up uses its own seed. A reproduction must use an unrun seed or `rerun_job(new_seed=true)`.
- **`pass_s`** is the manifest's median warm step (the passes after the first), at 0.1 s resolution. At these step times that's coarse (0.3 vs 0.4 is a 25% step), so the table also gives `denoise_s`, the 16-step denoise wall time from the same manifest, as the finer comparison.
- **Peak VRAM** is the largest `gpu_memory_reserved_mb` across the job's memory events. The manifest has no peak field, and those events are taken at phase boundaries, so it is a lower bound. Every arm reached it at the decode boundary. **Resident** is allocated memory after load.
- **Load** is the warm-up's `load_s`, including quantization for S/T0/T1. It is kept out of the comparison. TorchAO isn't in dw's quantized cache (SDNQ only), so T0/T1 re-quantize on every cold load.

## Results

No arm crashed, refused or warned.

| Arm | Warm-up job (seed 1) | Load s | Warm-up `first_pass_s` | Seed 42 | Seed 7 | Seed 1234 | `compiled` | `first_pass_s` | `pass_s` | `denoise_s` (42 / 7 / 1234) | Resident MB | Peak reserved MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | `64dfe058a4ce` | 9.6 | 0.4 | `60cb5994e16a` | `79d014fc8379` | `1137a4ae7ac9` | false | 0.5 | 0.5 | 7.2 / 7.3 / 7.3 | 19216 | 22072 |
| B1 | `fabf286a2ef5` | 9.0 | 6.9 (compile) | `c636348da89b` | `3a3d4df73b13` | `4675cc84afbe` | true | 0.4 | 0.4 | 6.0 / 6.0 / 5.9 | 19216 | 22072 |
| S | `09a885004f07` | 23.3 | 7.9 | `a380428635e7` | `dccb73261c07` | `9d38a9a50928` | false | 0.4 | 0.4 | 6.8 / 6.8 / 6.8 | 14007 | 16856 |
| T0 | `6e612c851a3d` | 22.8 | 2.1 | `c865d3a86379` | `98f4a0b2ee95` | `6a98ee3abe94` | false | 2.0 | 2.0 | 31.8 / 31.9 / 31.9 | 13932 | 16780 |
| T1 | `69b39fd3d755` | 23.1 | 5.5 (compile) | `0c07994cb4a7` | `eb5469983c17` | `8ffc6507505b` | true | 0.3 | 0.3 | 5.0 / 5.0 / 5.0 | 13932 | 16780 |

Host peak committed memory on the warm-ups: B1 ~2.4 GB, S 6.7 GB, T0/T1 ~5.4 GB.

Against the best baseline, B1 (`pass_s` 0.4, mean `denoise_s` 5.97):

| Arm | `pass_s` vs B1 | `denoise_s` vs B1 | Peak VRAM vs B0 | Time gate (≥ 15%) |
|---|---|---|---|---|
| S | 0% | 14% slower (7% faster than B0) | −5.2 GB | fails |
| T0 | 5x slower | 5.3x slower | −5.3 GB | fails |
| T1 | 25% faster | 16% faster | −5.3 GB | **passes**, narrowly on `denoise_s` |

What the numbers say:
- **TorchAO W8A8 needs compile.** Uncompiled (T0), the dynamic activation quantize costs more per call than int8 matmul saves: 2.0 s a step against 0.5 for bf16. Compiled (T1), it's the fastest arm and the only one past the gate.
- **SDNQ int8 with quantized matmul, uncompiled (S),** beats uncompiled bf16 (B0) but not compiled bf16 (B1). S with compile wasn't an arm.
- **Every int8 arm frees about 5.2 GB** of peak reserved VRAM against bf16 (22.1 to 16.8 GB). B0's 22072 MB matches the 22.1 GB the Klein README gives.
- The "TorchAO int8 is slow on Ampere" rule in `docs/QUANTIZATION.md` and `docs/RECIPES_24GB.md` was measured on weight-only int8. It doesn't hold for compiled W8A8 on Klein. This record changes no rule; that's for a later plan.

## Pictures

Every counted output is kept as an asset in the `default` workspace, `asset:klein-int8-<arm>-s<seed>.png`:

| Arm | Seed 42 | Seed 7 | Seed 1234 |
|---|---|---|---|
| B0 | `klein-int8-b0-s42.png` | `klein-int8-b0-s7.png` | `klein-int8-b0-s1234.png` |
| B1 | `klein-int8-b1-s42.png` | `klein-int8-b1-s7.png` | `klein-int8-b1-s1234.png` |
| S | `klein-int8-s-s42.png` | `klein-int8-s-s7.png` | `klein-int8-s-s1234.png` |
| T0 | `klein-int8-t0-s42.png` | `klein-int8-t0-s7.png` | `klein-int8-t0-s1234.png` |
| T1 | `klein-int8-t1-s42.png` | `klein-int8-t1-s7.png` | `klein-int8-t1-s1234.png` |

The build session's read (not the verdict): B0 against T1, all three seeds, plus a face crop on seed 42. Same composition, subject, light and palette on every seed. I saw no loss in the face, rope or net detail. The drift is small and local: on seed 7, T1 has a pier post where B0 has a rope coil, and the net's folds differ slightly.

## Picture verdict (Don, 2026-12-19)

Don's Q2 verdict, from the [#2015 verdict comment](https://github.com/dkackman/diffusers-workflow/issues/2015) (latest comment), judged on the 15 kept outputs against B0 plus a 1:1 face crop on seed 42: **T1 passes "no visible loss".**

- No quantization artifacts in any int8 arm (S, T0, T1): no banding, blotching, colour shift or mushy texture. T1 keeps skin pores, stubble, hair strands and oilskin texture as well as B0/B1.
- The int8 arms are different, not worse: same scene, subject and quality, with small composition shifts. Seeds 42 and 7 are near-identical; seed 1234 shifts most (the fisherman kneels upright instead of sitting cross-legged; the pier is reframed). That accounts for the low PSNR (about 19 dB, SSIM about 0.78 on seed 1234, against 23-30 dB elsewhere); it is not degradation. T0 and T1 are practically identical.
- **Caveat:** W8A8 does not reproduce a bf16 image seed-for-seed. Fine for new work; it matters when re-rendering a bf16 keeper.

The gate is cleared: T1 is 16% faster per denoise than compiled bf16 with 5.2 GB less VRAM at equal quality. R is not needed. Whether T1 becomes a Klein recipe or default is a separate decision; `docs/QUANTIZATION.md` and `docs/RECIPES_24GB.md` are unchanged.

## Rotation arm (R)

R runs only if an int8 arm passes the time gate but fails the picture gate. T1 passed the time gate. On the read above it doesn't fail the picture gate, so R was skipped and `bench/klein_w8a8_rotation_probe.py` wasn't written. If Don judges T1 visibly worse than B0, R becomes the follow-up. It is about 10-15 GPU-min, and past 30 it comes back to him as `spend`.

## For Don

**Decision for Don:** is T1 (TorchAO W8A8 + `repeated_blocks` compile) visibly worse than B0 on any of the three seeds?
**Kind:** taste   **Default:** no visible loss, so W8A8 clears the gate (16% faster per denoise than compiled bf16, 5.2 GB less VRAM), and a Klein int8 build plan is worth writing.
**If otherwise:** R (the Hadamard rotation arm) runs as the follow-up.   **Reversible:** yes
