# pi-H3: the 4-step DWD adapter on the AdaLN-pruned H3, on a 3090 (#1871 stages A and B, #1874, #1890)

Measured 2026-12-10 by claude-opus-5-5 via anthropic, on lem's cuda:1 (RTX 3090, 24 GB),
outside dw: a side venv, `bench/pih3_probe.py`. Run records: `bench/records/pi-h3.json`
(every clip and failed attempt, each with every setting, version and pin).

**Answer (route A, 2026-12-10): it runs and fits.** On the AdaLN-pruned base
(`multimodalart/MiniMax-H3-Pruned`'s `transformer/` only, everything else from dw's
snapshot), with int8 and group offload, the 4-step DWD adapter makes both clips on one 3090,
with a real picture and audio. The first two clips, made on dw's own snapshot, are flat grey
and stay in the record as invalid (below).

## Stage B: pi-H3 against shipping turbo-4step at 960x544 (#1890)

Measured 2026-12-11 UTC on lem by claude-opus-5-5 via anthropic. Every clip, job, setting,
hash and score is in `pi-h3.json` under `stage_b`. All 14 clips are in workspace
`probe-1871`.

**Verdict (Don, 2026-12-11): don't adopt.** pi-H3 holds the face better than the turbo arm on 5 of 6
matched clips, each past the floor. But it is slower per clip, not faster. One fight clip
loses the face entirely (min -0.118). Adopting it would mean a second 38 GB transformer, a
torch 2.10 / Py3.10 dependency and a non-VAE latent path through every H3 template (below).
Don's look at the side-by-sides agreed with the measure, and only that far: on the fight (P1) he
could hardly tell the arms apart. On the walk (P2) turbo's eyes were distorted and pi-H3's
better, and on the stationary stripes shot (P3) the same held, by less. A gain in the eyes on
people shots doesn't carry the adoption cost. The side venv, adapter and pruned base were
removed from lem on 2026-12-11, and #1873 closed as not fired.

### Arms

| | pi-H3 | turbo-4step (shipping) | dialogue path |
|---|---|---|---|
| how it ran | `bench/pih3_probe.py`, one process per clip, cuda:1 | dw job, inline `templates/minimax/image-to-video.json`, cuda:0 | same template, cuda:0 |
| transformer | AdaLN-pruned base `multimodalart/MiniMax-H3-Pruned` @1a0ef5e6 + pi-H3 4-step DWD adapter @dc5e89e0 | released H3 + FL2VA turbo-4step v1.2 LoRA | released H3, no LoRA |
| quant | int8 transformer and text encoder (torchao) | int4 SDNQ transformer and text encoder, int8 VAE | same as turbo |
| attention | dense (native; varlen in the DWD refiner) | `sparse` | `sparse` |
| offload | group (block level) | group | group |
| steps / shift | 4, video 12 / audio 3 | 5, 6 / 3 | 12, 12 / 3 |
| scheduler | LakonLab `FlowEulerODEScheduler` (final_step_size_scale 0.5) | the template's flow-match Euler | same |
| decoder | DWD pixel refiner (no VAE latents) | H3 VAE | H3 VAE |
| stack | torch 2.10, Py3.10, diffusers 0.40, LakonLab c379a26a | dw's venv | dw's venv |
| clips | P1-P3 × seeds 1, 2 (P3 seed 1 is stage A's clip) | P1-P3 × seeds 1, 2 | P2 × seeds 1, 2 |

All runs are 960x544x124 at 24 fps, from the same first frame per prompt, the same prompt
text and the same seeds.
- **P1:** a new fight prompt for this stage. Its first frame is a Klein still from dw job
  `23db3a229a0f`, seed 1871.
- **P2:** the dialogue walk, `bench/workflows/s3-dialogue-walk.json`'s `prompt` with
  `asset:bench/walker.png`.
- **P3:** stage A's static striped wall.

### Per clip

SFace is the similarity to the first frame from one `analyze_face_drift` job
(`6a6e65ceeb0c`, run `20261211-025131-649ff9d9`, 16 samples per clip, threshold 0.363); every
sample found a face except pi-H3 P1 s2 (14 of 16). Wall is the probe JSON's
generate time for pi-H3 (its load, paid once per process, is separate) and the dw job's
`started_at`→`finished_at` for the others.

| clip | wall s | pi-H3 load s | SFace median | SFace min | Δ median vs turbo | Δ min vs turbo | motion |
|---|---|---|---|---|---|---|---|
| pi-H3 P1 s1 | 97.0 | 149.1 | 0.811 | **-0.118** | +0.137 | -0.127 | 15.9 |
| pi-H3 P1 s2 | 181.4 | 155.3 | 0.801 | 0.296 | +0.109 | +0.148 | 17.2 |
| pi-H3 P2 s1 | 187.9 | 170.8 | 0.451 | 0.361 | +0.036 | +0.127 | 2.8 |
| pi-H3 P2 s2 | 174.0 | 181.4 | 0.395 | 0.214 | -0.109 | -0.178 | 3.2 |
| pi-H3 P3 s1 (stage A) | 109.5 | 149.7 | 0.800 | 0.745 | +0.057 | +0.099 | 1.3 |
| pi-H3 P3 s2 | 377.2 | 181.0 | 0.791 | 0.716 | +0.068 | +0.037 | 1.6 |
| turbo P1 s1 | 106.2 (5.9 load, cold) | | 0.674 | 0.009 | | | 13.3 |
| turbo P1 s2 | 87.1 | | 0.692 | 0.148 | | | 13.5 |
| turbo P2 s1 | 88.1 | | 0.415 | 0.234 | | | 3.7 |
| turbo P2 s2 | 86.7 | | 0.504 | 0.392 | | | 3.6 |
| turbo P3 s1 | 89.1 | | 0.743 | 0.646 | | | 1.7 |
| turbo P3 s2 | 86.7 | | 0.723 | 0.679 | | | 2.0 |
| dialogue P2 s1 | 165.6 (6.0 load) | | 0.433 | 0.322 | | | 2.8 |
| dialogue P2 s2 | 159.9 | | 0.510 | 0.375 | | | 2.7 |

**Every delta is past the floor** (median 0.016, min 0.030; `face-encode-floor.md`):
- Median: 5 of 6 for pi-H3, 1 (P2 s2) for turbo.
- Min: 4 of 6 for pi-H3, 2 for turbo (P1 s1, P2 s2).

| arm | median of medians | mean median | lowest min | mean min |
|---|---|---|---|---|
| pi-H3 | 0.796 | 0.675 | -0.118 | 0.369 |
| turbo-4step | 0.683 | 0.625 | 0.009 | 0.351 |
| dialogue (12 steps, no LoRA) | 0.472 | 0.472 | 0.322 | 0.349 |

**Motion** is the mean absolute frame-to-frame difference (0-255). It is there so a higher
SFace can't be read as a stiller clip. pi-H3 moves as much as turbo or more on the fight,
and the same on P2 and P3. So its higher face scores aren't bought by freezing.

**Media:** all 14 clips are 960x544, 124 frames at 24 fps, with one 32 kHz stereo audio
stream. Frame 0 against the first frame (resized to 960x544) is 30.3-33.8 dB PSNR for every
clip. Both checks were decoded with PyAV in dw's venv on lem, since lem has no ffprobe.

### Wall time

- **turbo-4step:** 86.7-89.1 s per clip with the model cached, 106.2 s cold. Each pass is
  about 12.1 s; the phases are encode ~16 s, denoise ~49-52 s, decode ~19 s.
- **pi-H3:** 97.0-377.2 s generate, plus 149-181 s of load in every process.
  - The spread is not the model. lem was under host memory pressure during the run: PSI
    memory full avg60 31.7 and avg300 35.7, about 566 MB in swap.
  - dw's cuda:0 worker held Klein (19.5 GB host) the whole time.
  - Another session's job hit cuda:1 at 02:12 and failed after 8 s.
  - Its two fastest clips (97.0, 109.5 s) are the honest number. Even they are slower
    than turbo's cached 87 s.
- **Dialogue path:** 160-166 s. 12 passes at about 11.0 s.

pi-H3's best case is about 10-25% slower than turbo per clip once loaded. Its load is 2.5
min per process, against dw's cached worker. Its 4 steps don't buy the time back. The
likely causes are the DWD pixel refiner's full-canvas decode and dense int8 attention
against int4 `sparse`. Neither was timed apart here: the probe records only load and
generate.

### Adoption cost (if Don rules adopt)

- **Dependency:** LakonLab (torch 2.10, Py3.10). It is a second stack beside dw's venv, or
  a torch move for all of dw.
- **Trust:** `lakonlab` on the trust allowlist, as third-party model code.
- **Engine:**
  - a hook for `load_lakonlab_adapter`;
  - a pruned-transformer loader that maps `*.folded_bias` and loads into LakonLab's H3 class
    (`adaln_rank` 8), since diffusers' stock class can't take the pruned shapes;
  - the `FlowEulerODEScheduler`.
- **Disk:** a second 38 GB H3 transformer (the pruned base) beside the released one.
- **DWD-aware path:** the chain latent carry, `h3_latent_upscale`, tiles and guides all
  assume VAE latents. Each would need a DWD route or be closed to pi-H3 clips. That is
  every long-form and refine template.

### Verdict detail

- **For adopting:** pi-H3 holds the face better on 5 of 6 clips. The gain is largest on the
  fight (+0.11 to +0.14 median), and the motion is no less.
- **Against adopting:**
  - It loses the face entirely on one fight clip: min -0.118, where turbo's worst is 0.009.
  - It is worse on P2 s2 by more than the gain on P2 s1.
  - It is slower per clip.
  - Its cost touches every H3 path above.
- The turbo arm's gap to pi-H3 is smaller than the gap from either to the dialogue path:
  P2's faces score 0.40-0.51 in every arm. So the walk prompt's faces are hard for all
  three arms, not just turbo.
- **Ruled (Don, 2026-12-11):** don't adopt. #1873 is closed. Revisit only if a release ships
  the adapter on the released base and in diffusers' own scheduler.

### Deviations

- **Asset names:** uploads named `uploads/...` landed at `asset:uploads/uploads/ab/...`
  (walker, stripes). The references above use the names as stored.
- **Stage A's clip reused:** P3 seed 1 for pi-H3 is stage A's `pih3p-960x544-s1.mp4`, as
  the plan says. Its timings are stage A's.
- **Load is not comparable:** pi-H3 reloads in every process, by the plan's per-clip mode.
  dw's worker caches the model after the first job. The table keeps pi-H3's load separate
  for this reason.
- **Different cards:** pi-H3 ran on cuda:1 and dw on cuda:0. Both are RTX 3090s.
- **Memory pressure:** the pi-H3 runs were not re-run under a quieter host, and the spread
  is recorded as measured (above).
- **Clean-up done (2026-12-11):** `~/pih3-probe` (venv, LakonLab, probe outputs; 9 GB) and the
  `MiniMax-H3-Pruned` and `pi-H3` cache repos with their blobs (44 GB) were deleted from lem after
  Don's verdict. The clips in workspace `probe-1871` stay as evidence.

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
