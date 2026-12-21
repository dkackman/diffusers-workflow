# ReFrame H3 LoRA load check (#2087, stage S2 #2096)

Measured 2026-12-21 by claude-opus-5-5 via anthropic. The jobs ran on lem: cuda:0 RTX 3090 24 GB, develop @ 207c660f, workspace `probe-2087`. The bench workflow is `bench/workflows/reframe-2087-load.json`.

**Verdict: the LoRA loads, both arms succeed, and S3 runs turbo-stacked.**
- The key-diff matched 600 / 600 keys. No key was dropped or left unmatched.
- Both jobs loaded the ReFrame LoRA and produced a real 124-frame video. Their only warning was the expected `adapter_unrecognized`.
- The record picks turbo-stacked, so Don's condition (a new S3 GPU estimate for any other configuration) does not apply. S3 stays inside its approved 1.5 h.

## LoRA

- Hub repo: `VoidEclipseAI/MiniMax-H3-ReFrame-VideoInpainting-LoRA`.
- File: `ReFrameVideo-H3-LoRA-v1.safetensors`. Don's ruling on #2087 covered the download. It went into the HF cache on the first job's load. The revision was not pinned in the workflow.
- Key format: kohya/musubi `lora_unet_blocks_N_{attn_qkv_proj,attn_out_proj,mlp_fc1,mlp_fc2}`, blocks 0-49. The header has no ai-toolkit metadata.

## Key-diff

Command:

    venv/bin/python -I scripts/probes/aitoolkit_lora/keydiff.py check h3 "VoidEclipseAI/MiniMax-H3-ReFrame-VideoInpainting-LoRA::ReFrameVideo-H3-LoRA-v1.safetensors"

It ran against `MiniMaxAI/MiniMax-H3/transformer/config.json`.

| input | converted | matched | unmatched | diff | alpha | other | unchecked | not loaded | raised |
|---|---|---|---|---|---|---|---|---|---|
| 600 | 600 | **600** | 0 | 0 | 0 | 0 | 0 | none | none |

**Key match: complete, 600 / 600.**

## Jobs

Both arms used the same settings:
- H3 `ref2va` (`transformer_ref`), int4 (sdnq), sparse attention, block-level group offload;
- seed 2087, shift 12 (video) and 3 (audio);
- 544x960, 124 frames, black letterbox fill, `refine_strength` 1.0, `hold_audio` on the source;
- source `asset:qa-cast/ep3-shot1-incident.mp4`.

| | Job 1: alone / plain | Job 2: turbo-stacked |
|---|---|---|
| job | `490dd0d9c034` | `c07b1862bb11` |
| run | `20261221-195147-4b7bf503` | `20261221-200327-dbdfa5d0` |
| loras | `reframe` (turbo entry skipped, `turbo_model_name` null) | `turbo` (`lightx2v/Minimax-h3-Turbo` :: `minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors`) + `reframe` |
| steps | 30 (29 passes) | 9 (8 passes) |
| status | succeeded | succeeded |
| warnings | `adapter_unrecognized` only | `adapter_unrecognized` only |
| wall time | **648.6 s (10.8 min)** | **263.5 s (4.4 min)** |
| edit: load | 0.0 s (cached from `a1f55512a12f`) | 7.4 s (turbo adapter added, not cached) |
| edit: encode | 62.9 s | 63.4 s |
| edit: denoise | 558.8 s (first pass 21.2 s, then 19.2 s per pass) | 165.7 s (first pass 20.8 s, then 20.7 s per pass) |
| edit: decode | 19.9 s | 20.1 s |
| peak GPU reserved (memory events) | 16610 MB (~16.2 GiB) at 625.5 s | 17864 MB (~17.4 GiB) at 240.1 s |
| host peak committed | 27084 MB | 25835 MB |
| final output | `Reframe2087Load/20261221-195147-4b7bf503/final/Reframe2087Load-paste.3-0.0.mp4` | `Reframe2087Load/20261221-200327-dbdfa5d0/final/Reframe2087Load-paste.3-0.0.mp4` |

Each job's note names its arm.

Notes on the measurements:
- The peak VRAM is the largest `gpu_memory_reserved_mb` in the job's memory events. The events report no max-allocated figure. The card has 24124 MB.
- Both runs reused the `fit` step from `20261221-194727-ab9f5f08`. Job 2 also reused `window` from job 1.
- Both final videos were checked as 4-frame contact sheets: 124 frames at 24 fps, a real picture, and the bars above and below are filled with scene. Looking at the frames only rules out noise. It is not a quality verdict, which belongs to S3.

Warning text (both jobs, `steps[2].pipeline.loras[1].weight_name`): "'ReFrameVideo-H3-LoRA-v1.safetensors' names neither 'ref2v' nor 'fl2v', so it cannot be checked against this step's 'ref2va' workflow…". This is expected: the file name names no partition. Both jobs loaded and applied the adapter.

## Failed attempts (same workspace)

1. **`761c4f35d46e`** failed after 16 s with "mask_video is not a video … got Image". `fit_to_model`'s `.mask` is one PNG, so the edit takes `mask_image`. This was a workflow error, not a LoRA load failure.
2. **`a1f55512a12f`** (run `20261221-194817-e645c52a`, ~116 s) ran out of CUDA memory: "Tried to allocate 6.71 GiB … this process has 17.91 GiB memory in use".
   - It failed during denoise, inside peft's LoRA forward (`lora_B(lora_A(x))`) on the ff projection. So the LoRA had loaded and was being applied.
   - The cause was using the whole 124-frame plate as the `<Video 1>` reference, which doubles the token sequence.
   - Fixed with a 22-frame window as the reference, as `plugins/dw/skills/minimax-h3/references/cuts.md` advises.

`validate_workflow` caught neither problem.

## S3 configuration

**turbo-stacked.** S3 runs:
- `turbo_model_name: lightx2v/Minimax-h3-Turbo`, `num_inference_steps: 9`, shift 12/3, int4, `refine_strength` 1.0;
- `mask_image` from `fit.mask`;
- a 22-frame `trim_video` window of the fitted plate as `<Video 1>` (`audio: null`), never the whole plate.

Timing for S3:
- One 124-frame 544x960 arm takes ~4.4 min of wall time with the pipeline warm. A cold load adds the first job's pipeline load.
- That fits S3's approved 1.5 h.
- The plain 30-step arm takes ~10.8 min warm, about 2.5x as long. It is not chosen, so no new estimate is owed.

## Stop rules

- Key match complete: yes (600 / 600).
- Both jobs loaded the LoRA: yes.
- Configuration other than turbo-stacked: no.

**No stop is triggered. The feature continues to S3.**

## Deviations from plan v2

1. **`mask_image` in place of `mask_video`.** `fit.mask` is a single PNG, not a video.
2. **The `<Video 1>` reference is a 22-frame window** (`window_start` 51, `window_frames` 22, a `trim_video` step) **instead of the whole plate.** The whole plate ran out of memory on 24 GB (`a1f55512a12f`).
3. **Black fill.** S2 checks loading only and does not depend on S1's grey fill.
4. **int4 on both arms.**
5. **The original LoRA load time is unmeasured.** Job 1 ran with the pipeline and LoRA cached from `a1f55512a12f`, which loaded them inside its ~116 s.
