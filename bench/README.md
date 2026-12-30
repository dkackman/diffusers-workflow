# Long-form bench server

A second `dw.serve` on lem for benching long video takes, so the main server (the automated tester's, port 8765) is never disturbed.

| | |
|---|---|
| Port | 8766 (`http://lem:8766`) |
| Card | `cuda:1` (`BENCH_DEVICES` overrides). A bench run stops the main server first and starts it again after `bench_server.sh stop` (the launch steps in `records/narrated.md`, *Turn-away walk*): a long take needs the whole card |
| Workspace | `/home/don/bench-workspace` |
| Code | worktree `/home/don/dw-bench`, detached at `origin/<branch>`; the main checkout is never touched |
| Token | `BENCH_TOKEN`, else `/home/don/.dw-bench-token` (mode 600) |
| Log | `/home/don/dw-bench.log` |

## Use

```bash
# first time (the worktree does not exist yet): from any lem shell
ssh lem 'git -C ~/diffusers-workflow fetch origin feat/long-form-media && git -C ~/diffusers-workflow worktree add --detach ~/dw-bench origin/feat/long-form-media'
# afterwards
ssh lem 'bash ~/dw-bench/scripts/bench_server.sh deploy feat/long-form-media'
ssh lem 'bash ~/dw-bench/scripts/bench_server.sh start'    # waits up to 120 s for /api/health
ssh lem 'bash ~/dw-bench/scripts/bench_server.sh status'
ssh lem 'bash ~/dw-bench/scripts/bench_server.sh stop'     # SIGTERM, SIGKILL after 30 s
```

A code change needs `stop`, `deploy`, `start`: the server runs persistent workers.

## Host RAM rule

The two servers do not share the host-RAM hold. lem has 125 GB (122 GB available idle), but no recent H3 chain with a projected `host_ram_need` was on the main server to confirm that both servers' largest jobs fit together. Until that is measured, run the bench only while the main server is idle (`curl localhost:8765/api/jobs?status=running` on lem).

They share no step cache either: an arms file goes to one server (`bench/driver.py --server`) for its whole life, including measure and rerun, because another server's run is a cache miss.

## Reaching it from the Mac

lem's firewall passes 8765 but not 8766 (a rule needs sudo: `sudo ufw allow 8766/tcp`, if ufw is the filter). Until then, tunnel: `ssh -f -N -L 18766:127.0.0.1:8766 lem`, then use `http://127.0.0.1:18766`.

## Bench workspace on mini-ai

The workspace `bench` on mini-ai (`~/diffusers-workspace/bench`) runs the mps H3-Image bench (`records/h3-image.md` *mini-ai (mps)*, `records/h3-image-ostris-vae.md`). It is host state, not checked in. This section says what it holds and how to rebuild it. Its root must be a real directory, not a symlink ([docs/WORKSPACES.md](../docs/WORKSPACES.md#several-workspaces-on-one-server)).

| Path in the workspace | What | Where it comes from |
|---|---|---|
| `./assets/h3-prequantized-int8/text_encoder/` | int8 text encoder, about 33 GB (`MiniMaxAI/MiniMax-H3`, `text_encoder`) | lem's quantized cache, `<HF_HOME>/dw-quantized/<key>/`, key `8af1b3e94634…` |
| `./assets/h3-prequantized-int8/transformer/` | int8 transformer, about 32 GB (`MiniMaxAI/MiniMax-H3-Image`, `transformer_diffusers`) | the same, key `64d6f2b19b2a…` |
| `./outputs/` | run folders | `sync` creates it |
| `./workflows/bench/h3-image-mps-t2i.json` | stored as `bench/h3-image-mps-t2i` | byte for byte from `bench/workflows/` |
| `./workflows/bench/h3-image-mps-edit3.json` | stored as `bench/h3-image-mps-edit3` | the same |
| `./workflows/bench/h3-image-mps-t2i-ostris-vae.json` | stored as `bench/h3-image-mps-t2i-ostris-vae` | the same |

The edit workflow also reads `cast/estela.jpg`, `cast/aurelio.jpg` and `bench/runner.png` as assets; on mini-ai they are in the shared library, `~/diffusers-workspace/common/assets/`.

Each int8 folder is one quantized-cache entry (its `entry.json` names the model, commit, quantizer and full key; `docs/QUANTIZATION.md` *Cached on-the-fly*), copied whole and renamed to the component. A spare copy of both is on mini-ai at `/Volumes/NVME/dw-bench/assets/h3-prequantized-int8/`. The workflows name the folders by their absolute path under `/Users/don/diffusers-workspace/bench/`, so a workspace elsewhere needs those paths changed.

### Rebuild and check

On mini-ai:

```bash
mkdir -p ~/diffusers-workspace/bench/assets
# about 65 GB; a copy, never a symlink
cp -R /Volumes/NVME/dw-bench/assets/h3-prequantized-int8 ~/diffusers-workspace/bench/assets/
~/diffusers-workflow/scripts/bench_workspace.sh sync    # stored workflows and outputs/
~/diffusers-workflow/scripts/bench_workspace.sh check   # exit 1 names what is missing or differs
```

Run `check` before queuing a bench job. Both commands take another workspace path as a second argument. Neither deletes anything or writes to the int8 folders. If the spare copy is gone, copy the two cache entries from lem again.

## Records

A new `records/*.md` owes its row in a family's `plugins/dw/skills/<family>/references/intents.md` in the same change, and the row's entry in `tests/intents_evidence.json`, which is where the record's path goes: an installed plugin has no `bench/records/` to open, so the shipped index carries the verdict and the test's file carries the citation. The session that lands the record adds both for the result its verdict settles. `tests/test_plugin_intents.py` fails on a record no row's entry cites, naming the file, unless the test's `EXEMPT` list holds it with a one-line reason (a record for a family with no index, or the bench's own infrastructure).

`h3_audio_vae_probe.py <song>` measures how far a hard-cut held slice's H3 audio-VAE tokens drift from a continuous encode of the whole song, and whether pre- or post-context brings them back; its record is `records/h3-audio-encode-context.md` (#1516).

`held_frames.py scan <workspace root>` lists every video in Don's workspaces (read-only; the JSON goes to `/tmp`), finds the H3 ones from each run's `workflow.json`, and counts held frames - a frame repeating its predecessor while the picture around it moves, the 12-shown-as-24 judder; `report` prints the tables and `file` measures loose clips. Its record is `records/held-frames.md` (#1527, #1551).

`temporal_flicker.py run <clip> --out-dir <dir>` runs the flow-compensated temporal IIR over a clip on the CPU (DIS flow, forward-backward consistency mask, forward and backward passes averaged), measures flicker on the static region and gradient energy on what moves, before and after, and writes the before/after/side-by-side videos and a JSON record; `report` prints the table. Its record is `records/temporal-flicker.md` (#1747, #1749).

`encode_cadence.py run --out-dir <dir> [--clip <clip> ...]` encodes a deterministic synthetic line-art pan, and any real clip given, four ways on the CPU: dw's audio path (`writers.encode_video`), its silent path (`export_to_video`), libx264 `bf=0` and libx264 crf 18. It decodes each and reports PSNR and SSIM against the source, B-frame against P-frame PSNR, the strongest short period in the per-frame PSNR, and file size; `report` prints the table. Its record is `records/encode-cadence.md` (#1748, #1752).

`sbs_canvas.py compose <source> --out-dir <dir>` lays a clip out as a side-by-side canvas (the source as a 448x256 strip at the top of a 1024x896 frame, a guard band, a 1024x576 region to draw) and writes its 32 px-grid mask; `crop` cuts the drawn region out of a render and puts the source audio back, and `g1` measures how well the render kept the strip (PSNR). `sbs_flow.py g2 <canvas> <render>` correlates the strip's motion with the drawn region's (DIS flow, as `temporal_flicker.py`). The arms are `workflows/sbs-canvas-*.json` and the record is `records/side-by-side-canvas.md` (#1870, #1875).

`matting_probe.py ben3 --model <ben3.onnx> --revision <sha> --out <dir> <inputs>` runs BEN3's ONNX graph through `onnxruntime-gpu` outside dw (run with `python -I` in its own venv; the `ben3` package is never installed or imported), keeps the mask with the highest ranking logit, and prints one `RECORD {json}` line per input with seconds, card peak VRAM and alpha coverage. `coverage` measures any alpha or mask files the same way, `matte` writes a clip's per-frame mattes as an mp4, `sheet` lays 1:1 crops of each arm's alpha over the source on a checkerboard and on mid-grey, and `flicker` scores each arm's matte clip with `temporal_flicker.py`'s static-region flicker (with `--reference NAME`, also as a ratio to that arm's and as mean |Δ| from its matte). The dw arms are ordinary jobs in workspace `bench-matting`; the record is `records/matting.md` (#2011, #2026).

`scripts/probes/aitoolkit_lora/keydiff.py check <family> <repo::file>` runs a LoRA's safetensors header (a Hub range read) through the family's diffusers converter and sorts every converted key against the transformer's modules - matched, unmatched (peft drops it), `.diff`/`.diff_b`, leftover; `rewrite-ltx` makes an ai-toolkit-layout LTX-2.5 file from a diffusers one. The arms are `scripts/probes/aitoolkit_lora/arm-*.json` (Klein, LTX-2.5, H3 fl2va, each with and without one probe LoRA) and the record is `records/aitoolkit-lora-load.md` (#2040, #2042).

`scripts/probes/cast_lora/` is the Klein cast-LoRA identity probe: `stills.json` makes the 18 training stills and the held-out still, `klein_cast_lora.yaml` is the ai-toolkit (`012d09f`) training config, `arm-a.json`/`arm-b.json`/`arm-c.json` run reference-only, LoRA-only and LoRA + reference Klein on the same 6 scenes x 2 seeds with SFace scoring and a contact sheet built in, and `score.json` rescores any image list against the held-out still. The record, with its pre-registered pays margin, is `records/cast-lora-klein.md` (#2040, #2044).

`eye_distance.py measure STILLS.json --root DIR` measures the eye distance and face width of the listed faces in start stills, scaled to each render size, and `report` prints the tables and the gate per model: does eye distance in the still predict a broken face in the clip? `records/start-still-eye-distance.json` holds the graded stills and their measurements, so `report` needs no pictures; the record is `records/start-still-eye-distance.md` (#2187, #2196).

`image_crf.py` measures the LTX-2.5 start-image compression probe: does a clip move more, or start moving sooner, when its start still is compressed harder (`image_crf` 33 against 18). `bench/workflows/image-crf-stills.json` makes the four start stills, `bench/workflows/image-crf-i2v.json` is `ltx2/image-to-video` with `image_crf` as a variable, and `bench/workflows/image-crf-pairs.json` lays two clips side by side, silent. `score` reads whole-frame and background flow, camera drift, the time until the subject moves, face drift and frame 0 against the still; `sides` draws once which clip goes on which side; `report` prints the tables and the numeric gate. The videos were judged blind. The result was no change: 18 stays. The key, scores and verdict are in the record, `records/ltx-image-crf.md` (#2186, #2197).

`bench/workflows/zimage-variety.json` is the Z-Image Turbo seed-variety run: 6 prompt ideas, each as one prompt on 8 seeds and as 8 rewordings on the same 8 seeds, 96 pictures in one job. Don compared the contact sheets blind: the seeds looked nearly the same on all 6 prompts, and rewording was more varied on all 6. The record, with the prompts, the rewording rule, the sheet key and the verdict, is `records/zimage-seed-variety.md` (#2183, #2193).

`bench/workflows/face-performance.json` is the Ref2VA face-performance probe: a generated performer's close-up (smile, blink, look away, head turn, eyebrows) put on a cast still in a new scene, as a reference video, as a guide, and in words only as the control, at two seeds each. The record, with the prompts, the beats, the scores and the gate verdicts, is `records/face-performance-ref2va.md` (#2203, #2214).

`hidden_transitions.py` asks whether a clip meant as one continuous shot hides a hard jump, a dissolve or a wipe between its two pinned stills. `scan LABELS.json --root DIR` runs one measure per kind over clips labelled by eye, `report` prints the gate and the per-clip table, and `file` measures loose clips. No kind passed: too few hard jumps to tell, dissolves found 7 times in 9, and wipes confused with large things moving through the frame. `records/hidden-transitions-labels.json` holds the labels and `records/hidden-transitions.json` the measurements, so `report` needs no clips. Its record is `records/hidden-transitions.md` (#2234, #2240).

`transnet_probe.py` asks whether TransNetV2, a trained shot-boundary network, does better on the same labelled clips. `scan LABELS.json --root DIR --weights transnetv2.onnx` checks the ONNX file's SHA-256, runs a control on 20 made-up joins, then scores every clip on the CPU (run with `python -I` in its own venv with `onnxruntime`; none of the author's code is used), and `report` prints the tables from JSON alone. The control passed and the network failed: 4 of 9 dissolves and 0 of 5 wipes found, with 1 of 141 clean clips flagged. dw doesn't use it. `records/transnet-probe.json` holds the scores and the record is `records/transnet-probe.md` (#2278, #2285).

`composite_probe.py composite` lays an actor over a new place, a still or a clip, using the clip's matte video, optionally shrunk and feathered, and copies the clip's own sound across. `levels` measures how far a decoded matte sits from 0 and 255 away from its edge, and `sheet` tiles the same frames of several clips. The mattes and clips are ordinary dw jobs in workspace `probe-2248`; `bench/workflows/composite-probe-swap-audio.json` puts the original sound back on the Ref2VA swap they are compared with. Its record is `records/composite-video.md` (#2248, #2259).

`person_mask_paste.py paste` pastes a redrawn face crop back into its take four ways: today's round patch (A), the patch with a wider fade (B), and only the person, through each `--mask ARM=ORIGINAL.mp4,REDRAWN.mp4` pair of person mattes (C, D). It copies the take's sound across, writes the mask it used, and prints one `RECORD {json}` line per arm with the empty-mask frames and the overlap of the two outlines. The redraw comes from `bench/workflows/face-ref2va-refine.json`, the mattes from `bench/workflows/person-mask-crops.json`, `bench/workflows/person-matte-crops.json` or, with a second person in the crop, `bench/workflows/person-track-crops.json`; `bench/workflows/face-paste-round.json` is arm B as a dw job. Arm D, a matte of each set of crops, was chosen and ships as `workflows/templates/minimax/face-repair-ref.json`. The record is `docs/proposals/complete/h3-face-repair-ref-complete.md` (#1320, #2262, #2288).

`refine_strength.py SOURCE ARM...` checks that a refined H3 take still moves with its source: frame-to-frame change, its lag, and whether each frame still matches its own source frame; `--speaker-left-of X` adds the speaker's mouth. `bench/workflows/refine-strength-measure.json` scores face drift, `bench/workflows/refine-strength-lips.json` lip sync, and `bench/workflows/refine-strength-sides.json` lays four clips out two by two, unlabelled. Don judged them blind: a second pass at 0.5 or 0.6 did not make a plastic-looking take look better. The record is `records/refine-strength-2249.md` (#2249, #2265).

`bench/workflows/vanish-anything.json` removes something from a clip with one sentence and the H3 Vanish-Anything LoRA: the clip is both the video reference and a guide from frame 0, and its sound is held. `canvas_short_edge` sizes the reference. On the wind-turbines clip at 384 the turbines were gone in every sampled frame, in 11 minutes on a 24 GB card. `bench/workflows/vanish-anything-control.json` is the same run without the LoRA, and `bench/workflows/remove-object-per-frame.json` does the job with `segment` and `remove_object` on every frame. `removal_arms_score.py --source SRC --mask MASK --arm NAME=CLIP ... --out-dir DIR` measures what each arm changed outside the target (PSNR), its flicker, and any one-frame jump in brightness; `bench/workflows/removal-arms-side-by-side.json` lays the source and five arms out, labelled. The probe was stopped as a fail: both seeds have sudden brightness steps in the sky and smear a post, and `remove_object` did better on most counts. The LoRA is no longer on lem. The record is `records/vanish-anything.md` (#2277, #2283, #2284).

`blender -b -P bench/blockout/room.py` renders the block-out room: one grey scene, three hand-held cameras, a clip and an empty-room still each, into `bench/blockout/outputs/`. Run with plain Python it prints the framing instead, and `bench/blockout/preview.py OUT_DIR` draws the views without Blender. `bench/workflows/blockout-two.json` runs the pilot's three arms on the reverse camera, and S7 ran arms A and C on all three cameras at two seeds. The counts missed the gate, and Don accepted arm C as an optional technique: `plugins/dw/skills/minimax-h3/references/blockout.md`. The record is `records/blockout-ref2va.md` (#2089, #2260, #2261, #2273, #2286).

`bench/workflows/h3-comfy-int8-ref2va.json` runs H3 reference-to-video with ComfyUI's int8 transformer in place of the SDNQ one. Pass `checkpoint_path` a file already on the server, since the default downloads 34 GB; `weights_dtype` reaches only the text encoder. At 1344x768 it took less time per pass than SDNQ int8 in every group and about 16 GB less host memory. Two at once needed the int4 text encoder on a 126 GB host. Don judged its clips as good as or better than SDNQ int8's, so the stage passed. The record is `records/h3-comfy-int8.md` (#2334, #2338).

## Measures

`python bench/driver.py measure <record>` re-measures a record's succeeded runs; `report` prints them as a table. Each run's `measures`:

| Key | From | Meaning |
|---|---|---|
| `seam_jump_mean`, `seam_jump_max` | `analyze_seams` `seams[].jump_ratio` | Picture jump at each seam |
| `seam_look_mean`, `seam_look_max` | `seams[].look_ratio` | Look change at each seam |
| `seam_level_step_db_mean`, `seam_level_step_db_max` | `seams[].level_step_db` | Audio level step at each seam, absolute |
| `texture_<band>_seg_last` | compare's `texture_bands` on the scene crop | `\|ln(last/first)\|` of the band's luma energy, first moment to last (fine, mid, coarse) |
| `split_<m>_total` | `analyze_seams` `segment_looks` | End-to-end change of look measure `<m>` (saturation, lightness, contrast, detail): the last segment's last second minus the first segment's first second |
| `split_<m>_seams` | `segment_looks` | Sum over seams of the next segment's first second minus this one's last second |
| `split_<m>_segments` | `segment_looks` | Sum over segments of their last second minus their first second |
| `split_<m>_seam_share` | | `seams / (\|seams\| + \|segments\|)`; left out when both are 0 |
| `split_<m>_seam_sign` | | Fraction of seams whose step has the sign of `split_<m>_seams`: how consistent the seam half is |
| `wall_minutes` | the job | Run time |

`total = seams + segments` exactly, because both halves use the same endpoint windows. A segment missing a measure is skipped and the seam step bridges it. A take with no `segment_looks` (one shot, no picture, or a server before #1324) gets no `split_*` keys.

The split says *where* a measure changes, not whether a viewer sees the change: it informs a viewing verdict and doesn't replace one (#1324: the "progressively glossy" levelled carry was missed by the measures). The concept is from [ComfyUI-Continuity](https://github.com/roadmaus/ComfyUI-Continuity) (MIT; no code adapted).

**Face scores:** a face-score margin must clear the encode floor in `records/face-encode-floor.md` (0.016 on the median, 0.030 on the min, a lower bound; a first-encode H3 clip has shown 0.045 on a minimum, #1400, so 0.030 is not enough margin for H3 output), and an in-job score (frames in memory) is compared only with other in-job scores, never with a score of the saved file (#1420).

## Outpaint probes (#2012, #2325)

`bench/outpaint_pad.py --src-dir DIR --out PADS` writes each source's mirror-blur and flat canvases and its mask (the arms in `bench/arms/outpaint-2012.json` read them as `uploads/probe-2012/` assets; the `probe-2012` workspace was deleted from lem on 2026-12-26, so upload the pads again before a rerun); `bench/outpaint_score.py --pads PADS --outputs OUTS` scores the `<source>--<arm>--raw|composite` files for centre drift, seam, frame and haze, and writes `outpaint-2012.json` and a contact sheet.

For #2325 the pad script also writes a flat `#808080` canvas (the Klein outpaint LoRA's pad), `bench/outpaint_tone.py --pads PADS --outputs OUTS --arm K-mb-v` writes that arm's tone-corrected `-corr` files on the CPU, and the scorer adds the tone step at each box edge and how far the picture moved. Name its arms and output with `--arms K-mb-v,K-mb-v-corr,K-lora,K-lora-corr --name outpaint-2325`. The renders are `bench/arms/outpaint-2325.json`; the results of both probes, and why the tone step's threshold is not to be trusted, are in `records/klein-outpaint.md`.

`bench/arms/outpaint-2345.json` repeats `K-lora` on eight sources at two seeds (#2345). `outpaint_pad.py --source FILE --aspect W:H --name NAME --anchor bottom` pads one picture against a canvas edge, so a single side is extended. The scorer pairs a pad record with its outputs by name, so give each seed its own record: `cat-s2345.json` goes with `cat-s2345--K-lora--raw.png`.
