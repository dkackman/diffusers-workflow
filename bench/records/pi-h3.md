# pi-H3: the 4-step DWD adapter on dw's H3 snapshot, on a 3090 (#1871 stage A, #1874)

Measured 2026-12-10 by claude-opus-5-5 via anthropic, on lem's cuda:1 (RTX 3090, 24 GB),
outside dw: a side venv, `bench/pih3_probe.py`. Run records: `bench/records/pi-h3.json`
(both clips and the three failed attempts, each with every setting, version and pin).

**Answer:** it loads on dw's own MiniMax-H3 snapshot, and it fits on a 3090 with int8 and
group offload: 960x544x124 and 1344x768x124, both with audio, peak 16.2 / 17.7 GiB. Q2's
stop path did not trigger: `multimodalart/MiniMax-H3-Pruned` was not downloaded. No look
or listening verdict is given here. The clips are for Don (stage B).

## Clips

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
- **Base** dw's own `MiniMaxAI/MiniMax-H3` snapshot
  `12253298adb81e36757eabebb81d2ba1c0cc70cc` (refs/main in lem's HF cache): no new base
  download.
- **Stack** (side venv): Python 3.10.22 (uv-managed), torch 2.10.0+cu128 (CUDA 12.8),
  diffusers 0.40.0, transformers 5.16.1, accelerate 1.15.0, uv 0.13.13.

## Settings

As LakonLab's `demo/` at the pin, except where a 3090 forces otherwise:

- `MiniMaxH3DWDBlocks` modular pipeline, bfloat16. `FlowEulerODEScheduler`, video shift
  12, audio shift 3, `num_train_timesteps=1`, `max_raw_t=1.0`,
  `final_step_size_scale=0.5`. 4 steps.
- Attention is dense, because SM86 has no Sol-Attn; the DWD pixel refiner uses varlen.
- `quantize_frozen_linears(type='int8')` on the transformer, excluding `lora`,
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
- The 1344 run had `PYTORCH_ALLOC_CONF=expandable_segments:True`; the 960 run didn't.
- Staged load: the transformer is loaded, given the adapter and quantized before the
  text encoder is loaded, so 125 GB of host RAM never holds both bf16 copies (about
  62 GB each).

## Failed attempts (all recorded in the json)

| attempt | error | where | fix |
|---|---|---|---|
| 960, 1 | `RuntimeError: Expected all tensors to be on the same device ... index is on cuda:0 ... cpu (index_select)` | Qwen3-VL embedding, block-level offload on the text encoder | leaf level on the text encoder |
| 960, 2 | `ValueError: Pointer argument (at 1) cannot be accessed from Triton (cpu tensor?)` after 81.5 s, peak 15.09 GiB | `MiniMaxH3DWDDecodeStep`: int8 `feature_expand` in the pixel refiner, weights still on CPU | DWD heads onloaded at decode |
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

S=~/.cache/huggingface/hub/models--MiniMaxAI--MiniMax-H3/snapshots/12253298adb81e36757eabebb81d2ba1c0cc70cc
PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=1 HF_HUB_DISABLE_TELEMETRY=1 \
  venv/bin/python -I pih3_probe.py --base $S --image static-stripes.jpg --prompt-file prompt3.txt \
  --height 768 --width 1344 --frames 124 --seed 1 --offload group --lakonlab LakonLab \
  --label pih3-1344x768-s1 --out out
```

For the 960 clip, use `--height 544 --width 960 --label pih3-960x544-s1`. The adapter
comes from the Hub at run time, and the probe records the revision it got. Nothing here
touches dw's venv, its engine or the main server, beyond the two uploads to
`probe-1871`.
