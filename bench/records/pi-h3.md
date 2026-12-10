# pi-H3: the 4-step DWD adapter on the AdaLN-pruned H3, on a 3090 (#1871 stage A, #1874)

Measured 2026-12-10 by claude-opus-5-5 via anthropic, on lem's cuda:1 (RTX 3090, 24 GB),
outside dw: a side venv, `bench/pih3_probe.py`. Run records: `bench/records/pi-h3.json`
(every clip and failed attempt, each with every setting, version and pin).

**Answer (route A, 2026-12-10): it runs and fits.** On the AdaLN-pruned base
(`multimodalart/MiniMax-H3-Pruned`'s `transformer/` only, everything else from dw's
snapshot), with int8 and group offload, the 4-step DWD adapter makes both clips on one 3090,
with a real picture and audio. The first two clips, made on dw's own snapshot, are flat grey
and stay in the record as invalid (below).

## Clips (valid: the pruned base)

Prompt 3, seed 1, 4 steps, 124 frames at 24 fps, `--quant int8 --offload group`,
`PYTORCH_ALLOC_CONF=expandable_segments:True`, imported into workspace `probe-1871`.
`get_gallery_metadata` reads each back at its size, with 124 frames, 5.175 s, and a
32 kHz stereo audio stream of the same length, and no findings. Frames 0, 62 and 123 show
the young woman in front of the striped wall, as prompt 3 asks. The adapter's time table
loads non-zero (abs mean 0.0339; it was 0 on dw's snapshot).

| clip | asset | load | generate (wall) | peak load | peak generate | audio peak / LUFS | mp4 sha256 |
|---|---|---|---|---|---|---|---|
| 960x544x124 | `asset:uploads/pih3/pih3p-960x544-s1.mp4` | 149.7 s | 109.5 s | 10.26 GiB | 15.09 GiB | -1.8 dBFS / -12.4 | `ee73a363021b855fad52d603261eb991e119f236efd444cf2a1ede477bc8f008` |
| 1344x768x124 | `asset:uploads/pih3/pih3p-1344x768-s1.mp4` | 159.6 s | 625.6 s | 10.26 GiB | 17.72 GiB | -4.1 dBFS / -16.3 | `f8f4a5deffa114a0e8a0606712607b68099b8fa434c44e7ffd9ea5d1b3430615` |

- The 1344 denoise ran at 41.7 s/step under block-level offload; most of its wall time is
  the 4 steps and the full-canvas DWD decode. The 960 clip is about a sixth of that.
- cuda:1's dw-serve worker held nothing during these runs (4 MiB used before each).
- No audio levelling: the probe writes the pipeline's audio as it comes. Neither clip
  reaches full scale now.

### How the pruned base is loaded

- `transformer/` is loaded into LakonLab's own H3 class (`LOCAL_CLASS_MAPPING`,
  `_MiniMaxH3Transformer3DModelMod`, `adaln_rank` 8), **not** the repo's
  `modeling_minimax_h3_pruned.py` remote code. diffusers' stock class can't take the pruned
  shapes (`norm_out.linear.weight` [10752, 8]).
- The checkpoint stores the AdaLN biases as `*.folded_bias`. LakonLab renames them in
  `_fix_state_dict_keys_on_load`, which diffusers 0.40's `from_pretrained` never calls, so
  the probe loads them itself as `adaln_proj.linear.bias` and refuses to go on if any tensor
  stays on meta (the first attempt failed in the adapter loader's `.to(device)`).
- The probe refuses to run if the time table is all zeros after the adapter loads.
- Text encoder, tokenizer, processor and both VAEs are dw's snapshot: no 52 GB text
  encoder download.

## Root cause

The adapter's `config.json` turns the transformer into the AdaLN-pruned architecture,
`adaln_rank: 8` and `time_table_size: 1025` (LakonLab
`lakonlab/models/architectures/diffusers/minimax_h3.py:405-424`):

- The timestep MLP becomes `MiniMaxH3PrunedTimeEmbedder`, a 1025x8 table of the coordinates
  `c(t)` of `silu(time_embedder(t))` in an 8-dimensional basis. It is a buffer initialised
  to **zeros** (`minimax_h3.py:310`).
- Every block's `adaln_proj.linear` becomes `Linear(8 -> 96768)`. Its weight comes from the
  adapter, and its folded bias is `b + W @ mean`.

dw's released snapshot (`MiniMaxH3Transformer3DModel`, no `adaln_rank`) holds neither the
table nor the folded biases. Those live only in H3-Pruned's `transformer/` shards and its
`transformer/adaln_affine.safetensors` (the mean and basis, 97 KB). H3-Pruned's
`transformer/config.json` names a different class, `MiniMaxH3PrunedTransformer3DModel`,
with the same two fields. On dw's snapshot the table stays zero, so `temb` is 0 at every
step: the AdaLN modulation is timestep-blind, and the final-step DWD features are nearly
constant across tokens. The loader raises nothing, which is why the first hand-off read the
run as a success.

### How it was narrowed (dumps from `--debug`, 960x544x124, prompt 3, seed 1)

| run | transformer / text encoder | DWD features (std, cos to mean token) | pixels (mean, std) | picture |
|---|---|---|---|---|
| dbg2 | `int8_convrot` / `int8_convrot` | 0.935, 0.98 | -1.01, 0.104 | flat grey |
| dbg3 | bf16 / `int8_convrot` | 0.936 | -1.09, 0.103 | flat grey |
| offline | the DWD pixel refiner alone, weights loaded strictly from the adapter, bf16, on dbg2's saved features | - | -1.01, 0.104 | flat grey |

- **Quantization is ruled out:** bf16 gives the same field.
- **The refiner and its weights are ruled out:** they reproduce the field exactly from the
  features, and the features themselves carry no spatial content (per-channel std across
  tokens 0.136).
- **The adapter's LoRA is real:** all 138 `lora_B` tensors are non-zero.
- An unoffloaded run (dbg4) does not fit: OOM at load, 23.19 GiB allocated.

### The fix (Q2; Don ruled route A)

- **A:** download H3-Pruned's `transformer/` (40.24 GB, 14 shards) and run the adapter on it,
  as LakonLab's demos do. The card says its fold matches the released model to a relative
  RMS error of 1.45e-5. Its truncated text encoder (52 GB) is optional: dw's released
  encoder gives bitwise-identical embeddings.
- **B:** download only `adaln_affine.safetensors` (97 KB), then fold dw's released weights
  into the pruned form in the probe (the table and 51 biases). That is more probe code, and
  any mismatch with the fold the adapter was trained on reads as a model fault.

## The grey clips (dw's snapshot, invalid)

### Bounce history

- **Hand-off 1** claimed two working clips. The tester found both to be flat grey, with
  held frames, and audio peaking at +2/+3 dBFS (about -3 LUFS). This record replaces that
  claim. The audio isn't judged here: it comes from the same timestep-blind transformer.
- **The face frame is valid.** Prompt 3 (`bench/workflows/s1-static.json`) on
  `static-stripes.jpg` is one young woman in front of the striped wall, so frame 0 should
  show her.

### Clips (invalid: flat grey, kept for the record)

Both from prompt 3, seed 1, 4 steps, 124 frames at 24 fps, imported into workspace
`probe-1871` on the main server. `get_gallery_metadata` reads each back at its size, with
124 frames, 5.175 s, and a 32 kHz stereo audio stream of the same length.

| clip | asset | load | generate (wall) | peak load | peak generate | mp4 sha256 |
|---|---|---|---|---|---|---|
| 960x544x124 | `asset:uploads/pih3/pih3-960x544-s1.mp4` | 153.6 s | 91.0 s | 10.26 GiB | 16.23 GiB | `3b828cd51209dd79edbffd3e0f4156a5fa756a8019f66f0954acf0f66705ba9f` |
| 1344x768x124 | `asset:uploads/pih3/pih3-1344x768-s1.mp4` | 157.3 s | 238.3 s | 10.26 GiB | 17.72 GiB | `b49345811544c4182785333f53001558bb27ae1e13cbc571257ad2e0c6e0c46b` |

- Peak is `torch.cuda.max_memory_allocated` in the probe's process. The server's idle
  cuda:1 worker held another 1.86 GiB on the same card.
- The wall time is the pipeline call: text encode, 4 steps, DWD decode, audio decode and
  mp4 write. Load is the components, the adapter and int8 quantization of both big
  modules.
- Both audio tracks peak above full scale: +2.1 / +3.1 dBFS, flagged `full_scale` by the
  server. The probe writes the pipeline's audio as it comes, with no levelling.

## Pins

- **LakonLab** `c379a26a5748feea5d709bdff00b75662c72a9ae`
  (https://github.com/Lakonik/LakonLab), licence Apache-2.0 (`LICENSE`, "Copyright 2026
  Hansheng Chen"), installed editable as `lakonlab 0.3.0`.
- **Adapter** `Lakonik/pi-H3`, subfolder `pi_h3_1_5_4step_dwd_adapter`, HF revision
  `dc5e89e06d898f014f705e6b1108fa5b25f3b396`:
  - `config.json` sha256 `794b2c0d7b1bdb3a1ce65530ccd892c068fe3b079e698aa099ed7ab05df7efab`
  - `diffusion_pytorch_model.safetensors` sha256
    `92fcc236b3dbe780e698f250795a51f40bf63f00d954af089da1d20677822d6b`
- **Base transformer** `multimodalart/MiniMax-H3-Pruned`, `transformer/` only, revision
  `1a0ef5e65b639e84af81d883817968532180e9c7` (38 GB: 14 shards and
  `adaln_affine.safetensors`), downloaded per Don's route A ruling.
- **Rest of the base** dw's own `MiniMaxAI/MiniMax-H3` snapshot
  `12253298adb81e36757eabebb81d2ba1c0cc70cc` (refs/main in lem's HF cache).
- **Stack** (side venv): Python 3.10.22 (uv-managed), torch 2.10.0+cu128 (CUDA 12.8),
  diffusers 0.40.0, transformers 5.16.1, accelerate 1.15.0, uv 0.13.13.

## Settings

As LakonLab's `demo/` at the pin, except where a 3090 forces otherwise:

- `MiniMaxH3DWDBlocks` modular pipeline, bfloat16. `FlowEulerODEScheduler`, video shift
  12, audio shift 3, `num_train_timesteps=1`, `max_raw_t=1.0`,
  `final_step_size_scale=0.5`. 4 steps.
- Attention is dense, because SM86 has no Sol-Attn; the DWD pixel refiner uses varlen.
- `quantize_frozen_linears(type='int8')` for the two clips (the probe's default is now `int8_convrot`, with `--text-quant` and `--debug` added while narrowing the fault) on the transformer, excluding `lora`,
  `norm_out`, `proj_out` and `dwd_linear_head`, and on the text encoder, excluding
  `lm_head`. There is no FP8 on SM86.
- Offload: `--offload group`, diffusers `apply_group_offloading` with a CUDA stream. The
  transformer and the text encoder are each about 31 GB in int8, so neither fits
  resident:
  - **Transformer:** block level, one block per group.
  - **Text encoder:** leaf level. The pipeline calls the Qwen3-VL encoder's inner
    `.model` directly, past a block-level root hook (attempt 1).
  - **Transformer DWD heads:** the decode step calls the bound
    `transformer.forward_dwd_head` directly, past the root hook, so the probe wraps it to
    move `dwd_linear_head`, `first_frame_dwd_linear_head` and `dwd_pixel_refiner` to the
    card (attempt 2).
  - **Video VAE (1344 only):** before the DWD decode, the probe moves the video VAE to the
    CPU. DWD decodes pixels itself, so the VAE only encodes the first frame. The log
    shows allocated memory going from 10.69 to 0.99 GiB. The 960 clip ran before this was
    added and fit without it.
- The grey 1344 run and both pruned-base runs had `PYTORCH_ALLOC_CONF=expandable_segments:True`; the grey 960 run didn't.
- Staged load: the transformer is loaded, given the adapter and quantized before the
  text encoder is loaded, so 125 GB of host RAM never holds both bf16 copies (about
  62 GB each).

## Failed attempts (all recorded in the json)

| attempt | error | where | fix |
|---|---|---|---|
| 960, 1 | `RuntimeError: Expected all tensors to be on the same device ... index is on cuda:0 ... cpu (index_select)` | Qwen3-VL embedding, block-level offload on the text encoder | leaf level on the text encoder |
| 960, 2 | `ValueError: Pointer argument (at 1) cannot be accessed from Triton (cpu tensor?)` after 81.5 s, peak 15.09 GiB | `MiniMaxH3DWDDecodeStep`: int8 `feature_expand` in the pixel refiner, weights still on CPU | DWD heads onloaded at decode |
| pruned 960, 1 | `ValueError: norm_out.linear.weight expected shape [10752, 2688], got [10752, 8]` | the modular spec's stock diffusers class | load into LakonLab's class |
| pruned 960, 2 | `NotImplementedError: Cannot copy out of meta tensor` | `load_lakonlab_adapter`'s `.to(device)`: the `folded_bias` keys never loaded | the probe loads them |
| 1344, 1 | `OutOfMemoryError: ... Tried to allocate 1.14 GiB ... 593.69 MiB is free`, after 189.9 s, peak 20.93 GiB | DWD decode (`quantize_int8_rowwise` in the refiner); denoise had finished | video VAE off the card before decode, expandable segments |

The 4-step denoise itself fit at both sizes. Only the full-canvas DWD decode was tight
at 1344x768.

## Deviations from the plan and bench/README

- **The main server was not stopped.** bench/README says to stop it first, but the
  harness guard refuses stopping or restarting `dw-serve` (R3), and Don's ruling was to
  leave it as found. The probe ran on cuda:1 alongside that card's idle worker, which held
  1.86 GiB. That is part of why 1344 attempt 1 missed by about 0.5 GiB.
- **Prompt 3 is taken from `bench/workflows/s1-static.json`**, including its
  `non_diegetic_music` line ("A soft, slow solo piano with a warm string pad underneath,
  quiet and unhurried."). sha256 of `prompt3.txt`:
  `137cbca295171c8c4a64d8025e67f0a4513db33e12815c8d3af4fb079caf2d11`.
- **First frame:** `static-stripes.jpg` (960x544, sha256
  `69e31c90fdfa714d11ad5a63219c0425bbd7b000c2e1eac493cf05c010c48bc7`, from the bench's
  `bench/` assets). For 1344x768 it is LANCZOS-fit to the canvas, as the demo does.
- **Staged load and group offload** are the probe's, not the demo's: see Settings above.
  The demo assumes a card that holds int8 or FP8 resident.

## For #1873's revisit list (Q4)

The **b25-49 hybrid arm** the plan names (Q4) is not run here. Per Q4 it goes on #1873's revisit list, not this stage.

## Reproduce (lem)

```bash
mkdir -p ~/pih3-probe && cd ~/pih3-probe
python3 -m venv uvtool && uvtool/bin/pip -q install uv
export UV_PYTHON_INSTALL_DIR=~/pih3-probe/python UV_CACHE_DIR=~/pih3-probe/uv-cache
uvtool/bin/uv venv venv --python 3.10 --managed-python
export VIRTUAL_ENV=~/pih3-probe/venv
uvtool/bin/uv pip install wheel
uvtool/bin/uv pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/Lakonik/LakonLab.git
git -C LakonLab checkout c379a26a5748feea5d709bdff00b75662c72a9ae
(cd LakonLab && ../uvtool/bin/uv pip install -e . --no-build-isolation)
cp <dw checkout>/bench/pih3_probe.py .   # plus prompt3.txt and static-stripes.jpg (above)

venv/bin/hf download multimodalart/MiniMax-H3-Pruned --revision 1a0ef5e65b639e84af81d883817968532180e9c7 \
  --include 'transformer/*'
S=~/.cache/huggingface/hub/models--MiniMaxAI--MiniMax-H3/snapshots/12253298adb81e36757eabebb81d2ba1c0cc70cc
P=~/.cache/huggingface/hub/models--multimodalart--MiniMax-H3-Pruned/snapshots/1a0ef5e65b639e84af81d883817968532180e9c7
PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=1 HF_HUB_DISABLE_TELEMETRY=1 \
  venv/bin/python -I pih3_probe.py --base $S --transformer-base $P --image static-stripes.jpg \
  --prompt-file prompt3.txt --height 768 --width 1344 --frames 124 --seed 1 --offload group \
  --quant int8 --lakonlab LakonLab --label pih3p-1344x768-s1 --out out-pruned
```

For the 960 clip, use `--height 544 --width 960 --label pih3p-960x544-s1`. Without
`--transformer-base` the probe now refuses at load (zero time table). The adapter
comes from the Hub at run time, and the probe records the revision it got. Nothing here
touches dw's venv, its engine or the main server, beyond the four clips placed in
`probe-1871`'s assets.
