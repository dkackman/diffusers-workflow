# ai-toolkit LoRA load-path probe (#2040, stage 1 #2042)

Does a LoRA saved by ostris' ai-toolkit load in dw for FLUX 3 Image Klein,
LTX-2.5 and MiniMax-H3 (fl2va), with every key kept? This probe answers that
offline (a key-diff against each family's real diffusers converter) and on the
GPU (one short dw job per family, with and without the LoRA, on the same
seed). Nothing here is part of dw: the workflows are not in the catalog, and
`keydiff.py` only calls diffusers. The record is
`bench/records/aitoolkit-lora-load.md`: Klein and H3 pass, and LTX-2.5 is
unchecked: no file. No public ai-toolkit LTX-2.5 file exists, so `arm-ltx.json`
runs an LTX-trainer file with the same layout, as a proxy only.

| file | what it is |
|---|---|
| `keydiff.py` | `check <family> <repo::file \| path>` reads a LoRA's safetensors header (a Hub range read; no weights are downloaded), runs it through the family's `<Mixin>.lora_state_dict`, and sorts every converted key as matched / unmatched / diff / alpha / other against the transformer's module names (built on the meta device); `--rewrite-ltx` first rewrites a diffusers-layout LTX file with ai-toolkit's save map; `rewrite-ltx <src> <dst>` writes that file |
| `arm-klein.json` | Klein text to image, 1024x1024, 16 steps, seed 7, with `DenRakEiw/Flux_3_klein_360_Degree` / `360_f3.safetensors` |
| `arm-ltx.json` | LTX-2.5 text to video, 960x544, 49 frames, distilled sigmas, seed 42, with `aztro/ltx-2.5-tessy-lora` / `checkpoints/lora_weights_step_01500.safetensors` |
| `arm-h3.json` | H3 fl2va, 544x544, 124 frames (the minimum), turbo LoRA on, seed 42, with `JOKER141/MiniMaxH3-GunFu-Gunfight-LORA` / `GunFu.safetensors` |

Each arm is its catalog template with one more `loras` entry named `probe`,
whose repo, file and scale are the variables `probe_lora_model_name`,
`probe_lora_weight_name` and `probe_lora_scale`. Run the arm with
`probe_lora_model_name=null` for the no-LoRA arm: dw skips a null-model LoRA
and warns that it did.

## Runs

Key-diff, from the repo root (needs the diffusers this checkout pins):

    venv/bin/python scripts/probes/aitoolkit_lora/keydiff.py check klein DenRakEiw/Flux_3_klein_360_Degree::360_f3.safetensors
    venv/bin/python scripts/probes/aitoolkit_lora/keydiff.py check h3 JOKER141/MiniMaxH3-GunFu-Gunfight-LORA::GunFu.safetensors
    venv/bin/python scripts/probes/aitoolkit_lora/keydiff.py check ltx aztro/ltx-2.5-tessy-lora::checkpoints/lora_weights_step_01500.safetensors
    venv/bin/python scripts/probes/aitoolkit_lora/keydiff.py check ltx pm77/ltx2.5-flow-dpo-captaincook::pytorch_lora_weights.safetensors --rewrite-ltx

The Klein and LTX bases are gated: the transformer config read needs a Hub
login with access. A downloaded file is untrusted data: run the script with
`python -I` when you point it at a local copy, and keep that copy in its own
directory.

Arms, over MCP: pass the arm's JSON as `inline_workflow` (it is not on the
server's library path), `validate_workflow` it with the arguments you will
run, then `run_workflow` with the plan bound in `acknowledged_cost`. Then
`compare_outputs` the two files of a pair.

`tests/test_probe_aitoolkit_lora.py` pins the key-diff's sorting and the LTX
save map on synthetic headers, through the real Flux3 and LTX2 converters.
