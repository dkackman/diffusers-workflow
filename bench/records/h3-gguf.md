# MiniMax H3 ref2va: GGUF Q4_K_M transformer against SDNQ int8 (#2031)

Measured 2026-12-19 by claude-opus-5-5 via anthropic, on lem (2x RTX 3090 24 GB, 126 GB host RAM; develop @ bc41087e, diffusers as pinned there).

**Verdict: not a pass on lem; blocked by diffusers' BF16-as-GGUFParameter load, not by speed.** The file loads, but the first transformer forward fails, so no step ran and nothing was measured. Don accepted this as the probe's verdict on 2026-12-19 (#2014, plan v2, Q5 (a)): the probe ends here, with no dw engine shim and no upstream issue filed. If a later diffusers fixes the GGUF dtype cast for H3, the A/B can be reopened.

diffusers' GGUF loader keeps every tensor that isn't F32/F16 as a uint8-storage `GGUFParameter`, and that includes this file's 264 BF16 tensors. The MiniMax-H3 forward casts each projection's input to `get_parameter_dtype(<module>)`, and for a module whose weight and bias are both `GGUFParameter` that dtype is `uint8`. The first such module is `context_embedder` (`condition_proj`, BF16), and the run fails there. A workflow can't route around this: dw builds the quantization config as `GGUFQuantizationConfig(**arguments)`, and that constructor takes only `compute_dtype`, so `modules_to_not_convert` can't be set. The A/B (arm A SDNQ int8, arm B GGUF) wasn't run. Without arm B there is nothing to compare arm A to.

## Header check (`bench/h3_gguf_probe.py`, output `h3-gguf/header.json`)

The check read only each file's header, over HTTP range requests. Nothing was downloaded for it.

| File | Bytes | Tensors | Converter fit |
|---|---|---|---|
| `minimax_h3_ref2va-Q4_K_M.gguf` | 18,779,848,448 | 535 (BF16 264, Q4_K 208, Q4_0 50, F32 13) | fits: 0 missing, 0 unexpected, 0 shape mismatches against `MiniMaxH3Transformer3DModel` (MiniMax-H3 `transformer` config) |
| pruned Q4_K_M | 11,420,663,904 | 532 | refused: diffusers' converter raises on `adaln_t_table` (1025, 8) |
| pruned Q2_K_M | 6,724,190,304 | (same layout as pruned Q4_K_M) | refused, same reason |

- **qkv:** 52 tensors of `[21504, 5376]` Q4_K. The converter's layout is `stacked` by default, and the checkpoint can't tell stacked from interleaved.
- **Quant types by tensor:**
  - Q4_K: qkv, out_proj and mlp fc1/fc2 (blocks and token refiner);
  - Q4_0: `blocks.N.adaln_proj.linear.weight`;
  - BF16: the norms, `condition_proj`, `final_layer.adaln_proj`, and every adaln bias;
  - F32: the patch projections, the output heads, `time_embedder` and rope.
- **What the pruned files drop:**
  - `time_embedder.proj_in` and `time_embedder.proj_out`;
  - they add an `adaln_t_table` [1025, 8];
  - they shrink 51 adaln_proj weights from [96768, 2688] to [96768, 8].

## Arm B load, job `50e36c6c01f9`

- **Run:** `bench/h3-gguf-ref2va` (`bench/workflows/h3-gguf-ref2va.json`), the warm-up at seed 7, on cuda:1. Run dir `bench/h3-gguf-ref2va/20261219-142937-1eafadd2`.
- **The load worked:**
  - The single file (18.8 GB) was fetched into the hub cache by this run, and the transformer was built from it as `transformer_ref`.
  - It loaded through S1's declared-component path (#2030): the declared `transformer_ref` block is registered on the modular pipeline before `load_components`, so no stock transformer was loaded.
  - The template's turbo LoRA loaded onto it with no error, and the PEFT forward wrapper (`peft_utils.py:352`) is in the stack.
  - The job's host peak committed was 20,494 MB. The job took 158 s in total, download included.
- **The failure:** `RuntimeError: mat1 and mat2 must have the same dtype, but got Byte and BFloat16`, at `transformer_minimax_h3.py:674` (`self.context_embedder(encoder_hidden_states.to(get_parameter_dtype(self.context_embedder)))`), then `gguf/utils.py:616 forward_native`. No denoise step ran.
- **Not measured:** s/step, peak VRAM in denoise, and outputs. Whether dequantize-every-forward was used is moot, and group offload with `GGUFParameter` was never reached.
- **Not proven:** whether PEFT wraps `GGUFLinear` cleanly, since no forward got through the wrapped layers.

## More failures to expect behind `context_embedder` (read from the code, not run)

- **The same uint8 cast hits other modules.** `MiniMaxH3AdaLayerNormModulation` and `MiniMaxH3AdaLayerNormOut` (lines 130 and 153) do the same cast on `adaln_proj.linear`. In every block that module's weight is Q4_0 and its bias BF16, so both are `GGUFParameter`.
- **Excluding them would cost the saving.** Moving the 50 block adaln_proj weights into `modules_to_not_convert` would dequantize each [96768, 2688] weight to bf16, about 26 GB in total.
- **The BF16 norm weights** (`norm1`, `norm2`, `q_norm`, `k_norm`) also load as `GGUFParameter` in non-Linear modules. Nothing dequantizes them before use.

So a working GGUF path needs a code change, in one of two places:
- **In diffusers (the likely one-line fix):** have `load_gguf_checkpoint` keep BF16 tensors as plain torch tensors, as it already does F32/F16. Every module with a BF16 bias would then report bf16 from `get_parameter_dtype`. This is read from the code, not run. Another route is to have the H3 forward read `compute_dtype` for a GGUF module.
- **In dw:** load the GGUF state dict with BF16 tensors converted before the model sees them.

Either is outside this stage, which allowed no engine change, and Don's ruling (Q5 (a)) takes neither for now.

## Arm A, had the A/B run

- The plan named arm A as SDNQ int8. The template it copies, `workflows/templates/minimax/reference-to-video.json`, defaults `weights_dtype` to `{int4}` for both `transformer_ref` and `text_encoder`, so arm A would have run the template with `weights_dtype={int8}`, not at its default.
- The bench workflow likewise defaults `weights_dtype` to `{int8}`. There it reaches only the text encoder (the transformer is the GGUF file), so both arms would have shared an int8 text encoder. This is the one place the bench workflow departs from the template's defaults.

## Spend

- The download: the one 18.8 GB file (`minimax_h3_ref2va-Q4_K_M.gguf`, in lem's hub cache).
- GPU time: about 3 minutes, against a 60-100 min budget.
- Not done: no `kernels` package, no pruned/Q2 load, no GGUF text encoder, no catalog/MCP/REST/syntax change.
