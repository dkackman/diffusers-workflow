# Klein cast-LoRA identity probe (#2040, stage 3 #2044)

Does a character LoRA trained with ai-toolkit keep a cast member's face better than reference-only FLUX 3 Image Klein? The record and verdict are in `bench/records/cast-lora-klein.md`.

ai-toolkit is never imported into dw and is not in this repo. It was installed at `012d09f` (`~/ai-toolkit`), with its own venv (`~/aitk-venv`), under `harnest-agent`'s home on lem. Only its training config is here.

| File | What |
|---|---|
| `stills.json` | The cast stills on Klein (`Probe2044CastStills`). A `base` frontal portrait, 18 `train` stills that edit it into new poses, scenes and light (`image: [base]` plus an identity clause naming `<ref_image_0>`), and one `heldout` still (seed 300) that only scoring uses. |
| `klein_cast_lora.yaml` | ai-toolkit training config: Klein base (`arch: flux3`), LoRA rank 16, 1500 steps, adamw8bit, lr 1e-4, convrot8 quantization, buckets 512/768/1024, trigger `zk4ra`. |
| `arm-a.json` | Arm A, reference only: the base portrait as `<ref_image_0>`, no LoRA. |
| `arm-b.json` | Arm B, LoRA only: `dkackman/dw-probe-cast-lora-klein` at scale 1.0, no reference image. |
| `arm-c.json` | Arm C: the LoRA plus the base portrait reference. |
| `score.json` | SFace for any list of same-size stills against the held-out still (`images=[output:...]`). |

Each arm job runs the same 6 scenes × seeds 500/501 (none of the scenes is in the training set). It then scores its 12 images against the held-out still (`stills_to_video` holds each still as one shot; `analyze_face_drift` with `samples_per_shot: 1`) and writes a 12-panel contact sheet (`ingredients_grid`). The arms share the scene text and the written identity description, and differ only in how identity is supplied: reference, trigger word, or both.

## Reproduce

1. Run `stills.json` on a dw server. Copy each `train/` still to `~/p2044/dataset/<name>.png` with a caption `<name>.txt` of the form `a photo of zk4ra woman, <scene>`. The captions carry no identity words, so the LoRA carries identity.
2. Train on an idle card:
   `CUDA_VISIBLE_DEVICES=<n> timeout 3h ~/aitk-venv/bin/python ~/ai-toolkit/run.py klein_cast_lora.yaml`.
   The Klein base goes into the trainer's HF cache.
3. Upload the final `dw_probe_cast_lora_klein.safetensors` to the private Hub repo `dkackman/dw-probe-cast-lora-klein`. The dw server's HF login must be able to read it.
4. Fix the `output:` paths in the arms to your stills run, then run `arm-a.json`, `arm-b.json` and `arm-c.json`. Each job's `score/` JSON holds per-shot `similarity`, and `sheet/` holds the contact sheet.
