# #1943 Turbo-Fusion vs the shipped turbo LoRAs (#1951)

_Bench by the lead agent, model `claude-opus-5-5` via `anthropic`, 2026-12-13._

The question: does `lightx2v/Minimax-H3-Turbo-Fusion` hold identity as well as or better
than the turbo LoRAs the templates ship, on the H3 TV final (L7s), at the same step
count? Every arm uses the same size (1344x768), weights (`{int8}`), sparse attention
(tau 0.5, top-k 0.15), seed (42) and prompt. Only the LoRA file and the step count change.
The shots are the three identity-referenced ep 6 `known-issues` shots: button, deflect
and cold-open. The workflows are `bench/workflows/turbo-fusion-{button,deflect,cold-open}.json`
and the arms are `bench/arms/turbo-fusion-{a0,a1,b0,b1}.json`.

**Answer: Fusion could not be compared. As published, neither Fusion file loads through
diffusers `load_lora_weights` (R1). The Fusion arms were stopped after the first one
failed, and no engine fix was made.** The controls ran in full and are recorded below as
the baseline that a loadable Fusion would be measured against.

| Arm | LoRA file | Steps (evals) | Shift video/audio | Shot | Job | Run | Workspace |
|---|---|---|---|---|---|---|---|
| A0 | `minimax_h3_ref2v_turbo_4step_v0.1_bf16` | 5 (4) | 12/3 | button | `910779fefefd` | 20261213-214315-feb390e8 | probe-1943 |
| A0 | ″ | 5 (4) | 12/3 | deflect | `e0ea4c7dca68` | 20261213-214745-aac7a362 | probe-1943 |
| A0 | ″ | 5 (4) | 12/3 | cold-open | `fadc42eca27c` | 20261213-215210-7422a17f | probe-1943 |
| A1 | `minimax_h3_ref2v_turbo_fusion_4step_v1.0` | 5 | 12/3 | button | `1c7d1f900104` **failed at LoRA load** | 20261213-214159-abf9343a | probe-1943 |
| A1 | ″ | 5 | 12/3 | deflect | not queued (R1) | - | - |
| A1 | ″ | 5 | 12/3 | cold-open | not queued (R1) | - | - |
| B0 | `minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16` | 9 (8) | 12/3 | button | `eba8924c9192` | 20261213-215723-20e6d1b3 | probe-1943 |
| B0 | ″ | 9 (8) | 12/3 | deflect | `bf10ea1857d3` | 20261213-220342-2fcc90f3 | probe-1943 |
| B0 | ″ | 9 (8) | 12/3 | cold-open | `5c3f9a6dc846` | 20261213-220955-e45f9d27 | probe-1943 |
| B1 | `minimax_h3_ref2v_turbo_fusion_8step_v1.0` | 9 | 12/3 | all three | not queued (R1) | - | - |

- **Shift.** The Fusion card says "Euler sampling with video flow shift 12 and audio flow
  shift 3", the same as the ref2v controls, so R2 did not apply.
- **Runs.** One H3 job at a time on lem (cuda:0, RTX 3090), develop @ 95d08f36. Each run
  has a `note` that names its arm, gives a face score and records the SFace result.

### Build

`get_diffusers_state` at the bench:

    {"status": "idle", "version": "0.44.0.dev0",
     "commit": "c09288269fc9aa6902686dc29c38ef6af77c8d65", "revert": false}

Every arm ran on the same build on the same day.

### R1: Fusion does not load

A1-button failed about 77 s into the job, at LoRA load (peak host memory 33,280 MB):

    Step 'shot': Invalid LoRA checkpoint. Make sure all LoRA param names contain `'lora'` substring.

The error is raised by diffusers `load_lora_weights`, which the engine reaches through
`dw/pipeline_processors/adapters.py` `load_loras`. The file downloaded, so this is a
loading failure, not a download failure.

The cause shows in the safetensors headers, read without loading any tensor:

| File | Keys | `lora_A`/`lora_B` (`.default.weight`) | bare `<module>.alpha` | Dtypes | Header metadata |
|---|---|---|---|---|---|
| 4-step v1.0 | 1089 | 726 | 363 | BF16 726, F32 363 | recipe `{"cm2200":1.0,"pika_ref2va":0.4,"larry_v4":0.4}`, plus the input paths and hashes |
| 8-step v1.0 | 1089 | 726 | 363 | BF16 1089 | `{"format":"pt","alpha":"320","key_format":"preserve","floating_dtype":"bfloat16"}` |

- **Matched keys: 0 of 1089.** diffusers refuses the whole state dict when any key lacks
  `lora`, so the 363 bare `.alpha` scalars sink all 726 LoRA tensors with them.
- **The names are PEFT-saved** (`.lora_A.default.weight`). The rank varies by module, for
  example 32 on `norm_out` and 320 on attention, and each module carries its own alpha.
  This is an extracted difference rather than a trained fixed-rank LoRA.
- The card calls this file the "LightX2V/Diffusers-style layout". The `_comfyui`
  variants are a separate layout, and none of them were tried here.

Under R1, A1 deflect and cold-open and all of B1 were not queued.

### Measures (controls only)

**Time.** Time spent per stage on the RTX 3090. Peak host memory was 62.7 to 63.2 GB on
every run.

| Arm | Shot | Wall | Denoise | Denoise passes | Load / encode / decode (s) |
|---|---|---|---|---|---|
| A0 | button | 269.4 s (4.5 min) | 132.7 s (2.2 min) | 4 | 43.8 / 50.9 / 34.3 |
| A0 | deflect | 264.6 s (4.4 min) | 131.3 s (2.2 min) | 4 | 43.1 / 42.6 / 39.8 |
| A0 | cold-open | 313.0 s (5.2 min) | 184.5 s (3.1 min) | 4 | 41.1 / 40.7 / 39.1 |
| B0 | button | 378.8 s (6.3 min) | 256.5 s (4.3 min) | 8 | 41.8 / 31.2 / 41.8 |
| B0 | deflect | 372.9 s (6.2 min) | 255.2 s (4.3 min) | 8 | 40.9 / 31.2 / 38.2 |
| B0 | cold-open | 489.7 s (8.2 min) | 363.8 s (6.1 min) | 8 | 40.9 / 40.3 / 36.3 |

**SFace.** Measured with `templates/face-drift-check`: 8 samples per shot, threshold
0.363, 8 of 8 faces found, and findings `[]` on every run.

| Arm | Shot | Reference | Drift job | SFace median | SFace min |
|---|---|---|---|---|---|
| A0 | button | pat | `e2d2ce2f7528` | 0.870 | 0.807 |
| A0 | deflect | pat | `d77b9ec595b2` | 0.868 | 0.835 |
| A0 | cold-open | pat | `07844aee1648` | 0.780 | 0.753 |
| A0 | cold-open | howie | `d16f0fe866ca` | 0.567 | -0.051 |
| B0 | button | pat | `3676d9bcee2b` | 0.902 | 0.831 |
| B0 | deflect | pat | `8befbf40ae12` | 0.890 | 0.854 |
| B0 | cold-open | pat | `0f7cace531c1` | 0.803 | 0.713 |
| B0 | cold-open | howie | `2dee2c6dc31b` | 0.590 | -0.061 |

**Fixed frames.** `compare_outputs` at frames 0, 62 and 123 (the arms' `moments`). With no
Fusion output to compare against its control, the PSNR below is **B0 against A0**: the
8-step against the 4-step.

| Shot | Crop | PSNR mean | SSIM mean |
|---|---|---|---|
| button | [384,0,576,576] | 10.53 dB | 0.345 |
| deflect | [384,0,576,576] | 9.81 dB | 0.310 |
| cold-open | full frame | 11.42 dB | 0.336 |

The low PSNR is about framing, not quality. A0 frames the man left of centre and B0
centres him. A0 has to be read at crop [0,0,576,576] to show his face.

**Face scores** (1 to 5, my read of the fixed frames). Motion and playback are left to Don.
- A0 button 4, A0 deflect 4, B0 button 4, B0 deflect 4. The same man (mustache, tan shirt)
  is consistent across frames.
- A0 cold-open 4. Both people are clean.
- B0 cold-open 3. A faint extra head appears behind the woman at frames 62 and 123, while
  the seated man stays clean.

**Contact sheets.** 12-frame sheets at 384 px were fetched for A0 and B0 button. They were
too small to score a face, so the scores above come from the fixed-frame crops.

### Provenance

- **Repo.** `lightx2v/Minimax-H3-Turbo-Fusion` at sha `660ce29d8082a504bc14bf6b7299e60441c05633`
  (lastModified 2026-11-24T11:10:21Z). It is public and not gated, so R4 needed no ask.
- **Licence.** `minimax-h3-community-license-agreement` (LICENSE, 17,604 bytes). This is
  the same MiniMax H3 Community License the base model and the shipped turbo LoRAs use,
  so there is no `trust` flag. Its Excluded Territories are the EU, the UK, the Republic
  of Korea and the USA. NOTICE: "MiniMax H3 is licensed under the MiniMax H3 Community
  License Agreement, Copyright © 2026 MiniMax. All Rights Reserved."
- **Card recipe.** LightX2V turbo ×1.0 + Pika Ref2VA Flex ×0.4 + Larry Turbo v4 EMA ×0.4.
- **Files.**

| File | Bytes | sha256 |
|---|---|---|
| `minimax_h3_ref2v_turbo_fusion_4step_v1.0.safetensors` | 3,778,242,236 | `7b17448dfa7645bac7d0cc4048019e0be9b39c5a687cc91a02db680dc9d99018` |
| `minimax_h3_ref2v_turbo_fusion_8step_v1.0.safetensors` | 3,778,245,950 | `d199f017c340e78c11ad5c1d089e0c12d9216832279794bbb284a9c12d318e15` |
| `..._4step_v1.0_lite_r32.safetensors` (not tried) | 665,148,804 | `a6000c4dcf11fd691fcb139f3b7b85bec6c972579829140413ed8c7fd850bfad` |
| `..._8step_v1.0_lite_r32.safetensors` (not tried) | 665,148,812 | `e3f198fca517b61440db6c5ce4f2c3f943132787cfd2125188c152cfc02b0b92` |

The repo also holds `_comfyui` variants (5.2 GB full, 808 MB lite) and `pruned/`
variants, none of which were tried.

### Limits

- **No Fusion output exists**, so this record cannot say whether Fusion holds identity
  better or worse. Every measure above is a baseline.
- **One seed (42) per arm.**
- **Button and deflect share a setting and framing**, so they are closer to two takes of
  one shot than to two independent shots.
- **Cold-open is a two-person shot.** Against howie, SFace has minimums near -0.05, most
  likely frames where the detector picked the other person's face. Its median is the
  better guide.
- **The probe copies on lem were trimmed.** To fit the server's length limits, the copies
  in probe-1943 have shortened `vram_estimate`, `cost.per_step.fit` and width/height
  constraint `reason` prose. The values that drive the run match the repo files.
- **The face scores are one reader's call.** I read 3 frames per run and did not watch
  motion.
- **Excluded Territories.** The licence excludes the EU, the UK, Korea and the USA. That is
  already true of the shipped H3 files, so it is not new to Fusion, but a swap would
  inherit it.

### Recommendation

**Keep `turbo_4step_v0.1` and `turbo_8step_v1.0_768p`.** Fusion is not loadable through
the engine's LoRA path as published, so there is nothing to swap to yet. Do not swap on
the card's claims alone.

A swap would need the following. None of these edits are made here.
1. **Loading.** One of:
   - a key conversion that strips `.default` and folds each `<module>.alpha` into its
     module's scale. That is engine work in or before `load_loras`
     (`dw/pipeline_processors/adapters.py`), and it would need its own plan;
   - upstream diffusers support for per-module alpha keys on the H3 pipeline;
   - a test showing that one of the `_comfyui` layouts loads as it is.
2. **A Fusion bench.** Re-run this bench's A1 and B1 arms, with no changes to the arm
   files, once a file loads.
3. **Catalog.** New `loras/minimax-h3/` entries beside `turbo-4step-reference.json` and
   `turbo-reference.json`, carrying their sha, size, licence and shift 12/3.
4. **Templates.** `lora_weight_name` in the ref2v templates under
   `workflows/templates/minimax/` (`reference-to-video.json`, `chain-video-continuity.json`
   and the others that name these files), plus `workflows/templates/minimax/README.md`.
5. **Docs (plugin skill).** `plugins/dw/skills/minimax-h3/references/quality-and-speed.md`
   and `checkpoints-and-loras.md`.
6. **Tests.** `tests/test_h3_adapters.py` and `tests/test_h3_schedule.py`, which pin the
   current file names and step counts.

A cheaper follow-up than the full files would be the `_lite_r32` variants (665 MB). Their
key layout was not read here.
