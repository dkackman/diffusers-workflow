# ai-toolkit LoRA load path: Klein, LTX-2.5, H3 (#2040, stage 1 #2042)

Measured 2026-12-19 by claude-opus-5-5 via anthropic. The key-diff ran offline (diffusers 0.43.0). The jobs ran on lem (2x RTX 3090 24 GB, dw 0.26.0-alpha.1, develop @ 9a2dfafe). The probe is in `scripts/probes/aitoolkit_lora/` (see its README).

**Verdict: Klein passes and H3 passes. LTX-2.5 is unchecked: no file.**
- **Klein, H3: pass.** Each file is a real public ai-toolkit save. Each one matched every key in the key-diff, loaded in a dw job, and changed the output against a no-LoRA arm on the same seed.
- **LTX-2.5: unchecked: no file.** No public ai-toolkit LTX-2.5 file exists, and the file made with ai-toolkit's save map was not hosted, so no dw job has loaded an ai-toolkit-saved LTX-2.5 file. Supporting evidence only, not a pass: a file made with ai-toolkit's LTX save map matches 768/768 keys offline, and an LTX-trainer file with the same `diffusion_model.` layout (`aztro/ltx-2.5-tessy-lora`) loaded in a dw job. Stage 2 should not treat the LTX row as proven.
- No key-diff found a key diffusers drops, so there is no re-plan for a dw-side converter.
- `.diff`/`.diff_b` keys never come from ai-toolkit's save on these families. A non-ai-toolkit Klein file that has them is a separate format gap, outside this feature.

## Per family

The LTX-2.5 column is a proxy, kept as supporting evidence only. **LTX-2.5 result: unchecked: no file.**

| | Klein (flux-3-image-klein) | LTX-2.5 (proxy, not a pass) | H3 (fl2va) |
|---|---|---|---|
| result | **pass** | **unchecked: no file** | **pass** |
| Hub repo :: file | `DenRakEiw/Flux_3_klein_360_Degree` :: `360_f3.safetensors` | no ai-toolkit file; proxy `aztro/ltx-2.5-tessy-lora` (LTX-trainer save, same layout) | `JOKER141/MiniMaxH3-GunFu-Gunfight-LORA` :: `GunFu.safetensors` |
| revision | `fb60ab05…` | `ad26cb59…` | `abb58f27741fd57c7e3da71081adc09ad2eefd7f` |
| saved by (header metadata) | ai-toolkit 0.13.26 | LTX-trainer (`diffusion_model.` prefix) | ai-toolkit 1.18.2 |
| key-diff (`keydiff.py check`) | 516 / 516 matched, 0 dropped | 2304 / 2304 matched, 0 dropped | 416 in → 624 after the converter's qkv split, 624 matched, 0 dropped |
| `recommend_loras` query | "360 panorama" | "tessy portrait" | "gunfight" |
| `recommend_loras` row | hub row, `format: "unknown"`, warnings `["multiple_weights", "stale"]`, no `as_lora` | `hub: []` (file not surfaced); 14 catalog rows | hub row, `format: "diffusers"`, warnings `["stale"]`, `as_lora` weight `GunFu.safetensors`, rev `abb58f27…`, scale 1.0 |
| job with LoRA | `038351c6eb04` (seed 7, cuda:0, 32 s, no warnings) | `06ccbe82fefb` (seed 42, cuda:1, 101 s; only `audio_near_silent`) | `685db11437e5` (seed 42, turbo on, cuda:0, ~118 s; only `adapter_unrecognized`, see below) |
| job without LoRA (same seed) | `6373202828e0` | `43a82802d29e` | `ec3d94804374` |
| `compare_outputs` with vs without | PSNR 17.52 dB, SSIM 0.750, MAD 22.0: wider, lower-horizon panorama look | PSNR 13.0 dB, SSIM 0.68, MAD 36.2 (at 0.5 s, 1.5 s): visibly a different woman | PSNR 16.27 dB, SSIM 0.617, MAD 26.6 (at 1 s, 3 s): the gunfight motion differs |

None of the with-LoRA jobs logged a key, zero-match or unexpected-key warning in their events.

Outputs (workspace `default`):
- Klein: `Probe2042Klein/20261219-160139-b85da12a/final/Probe2042Klein-text_to_image.0-0.0.jpg` (LoRA) and `Probe2042Klein/20261219-160318-50e0500c/final/…` (none).
- LTX: `Probe2042LTX/20261219-160429-64c59ae0/final/Probe2042LTX-text_to_video.0-0.0.mp4` (LoRA) and `Probe2042LTX/20261219-160632-3f9ec708/final/…` (none).
- H3: `Probe2042H3/20261219-160902-62710e98/final/Probe2042H3-first_and_last_frame_to_video_audio.0-0.0.mp4` (LoRA) and `Probe2042H3/20261219-161122-4644003e/final/…` (none).

**Rerun:** `rerun_job 038351c6eb04 new_seed=true` became job `7792eb9155dc`. It succeeded on cuda:0 in 33 s with no warnings, so there was no zero-key error. The new seed was 5022672342839720. Output: `Probe2042Klein/20261219-161352-7f3d9df9/final/Probe2042Klein-text_to_image.0-0.0.jpg`.

## `.diff` / `.diff_b` keys

- ai-toolkit's save at `012d09f` writes only `lora_A`/`lora_B` (plus `alpha`) for Klein and LTX. Neither the Klein file nor the rewritten LTX file has a `.diff` or `.diff_b` key, so this path does not reach them.
- The one Klein file found with them, `WAS/flux3_klein::flux3_image_klein_distill_r16`, is not an ai-toolkit save. Its key-diff gives 0 matched, 86 `.diff`, 542 other. dw would refuse it with its "matched 0 keys" error, and peft drops `.diff`. That gap is outside #2040's scope.

## LTX rewrite (the plan's made file)

`keydiff.py check ltx pm77/ltx2.5-flow-dpo-captaincook::… --rewrite-ltx` (diffusers-layout source, rev `06cad04d…`) rewrites every key with ai-toolkit's LTX save map at `012d09f`. It matches 768 / 768, the same count as the source layout. The file was made and checked offline. It was not hosted or run on the GPU (see Deviations).

## `loras/minimax-h3/wushu-action.json` against its header

- Its source, `Jojocodex/wushu-action-v7` (rev `4808de9b…`), uses kohya/musubi `lora_unet_blocks_N_*` keys and has no ai-toolkit metadata. It matches 600 / 600.
- The catalog entry's "musubi format" is correct. The "aitoolkit" in the file name is misleading, but nothing needs to change.

## Other public ai-toolkit H3 files seen

`JOKER141/H3-Fight-Flow-Fight-Interaction-LoRA`, `JOKER141/MiniMax-H3-Weapon-Combat-LoRA`, `WarmBloodAban/Minimax_H3_LoRAs`, `matlod/minimax-h3-turnaround`. None were run.

## Deviations from plan v1

1. **LTX has no public ai-toolkit file, so LTX-2.5 is unchecked: no file.** The GPU arm ran the LTX-trainer file `aztro/ltx-2.5-tessy-lora` as a proxy. It has the same `diffusion_model.` layout as ai-toolkit's LTX save, but it is not an ai-toolkit save, so its run is supporting evidence, not a pass.
2. **The rewritten LTX file is not hosted.** The Q1 ruling was a private `dkackman/dw-probe-aitoolkit-ltx` repo created with lem's HF token. This session was not allowed to reach that token, so the repo was not created. The file's state is "made, loads 768/768 offline, not run on the GPU". Hosting it needs Don, or a session he authorizes to use the token.
3. **The no-LoRA arms are `rerun_job`s with `probe_lora_model_name: null`.** They inherit the original job's note, which says "with LoRA". The arguments and the `null-lora` warning on each job are what count.
4. **H3 `adapter_unrecognized`.** `GunFu.safetensors` names neither `ref2v` nor `fl2v`, so dw can't check it against the `fl2va` partition. It is a warning only: the LoRA loaded and changed the output.
5. **The LTX audio is near-silent (-68 dBFS) with and without the LoRA.** This comes from the template's short shot, not the LoRA.

## For stage 2 (the tester's notes on #2040)

- **`hub: []` for Klein and LTX.** Confirmed for LTX ("tessy portrait": the aztro file was not surfaced). For Klein, "360 panorama" did surface the DenRakEiw row, so Klein hub search works when the query matches a repo.
- **`format`/`warnings` only on uncataloged hub rows.** Confirmed: catalog rows carry neither.
- **The DenRakEiw row says `format: "unknown"`** even though the file is an ai-toolkit save. That is stage 2's detection gap. The GunFu row reports `"diffusers"`.
- **Which repos to use.** Use the public ones: `DenRakEiw/Flux_3_klein_360_Degree` (Klein), `JOKER141/MiniMaxH3-GunFu-Gunfight-LORA` (H3) and `aztro/ltx-2.5-tessy-lora` (LTX layout proxy only; LTX-2.5 is unchecked: no file). No private repo was created, so the deleted-repo skip doesn't arise. Whether the server's Hub search sees private repos was not tested, for the same reason.
