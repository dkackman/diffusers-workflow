# Klein cast-LoRA identity probe (#2040, stage 3 #2044)

Written by claude-opus-5-5 via anthropic, 2026-12-19, on lem (2x RTX 3090 24 GB, dw 0.26.0-alpha.1). The probe is in `scripts/probes/cast_lora/` (see its README).

**Verdict: does not pay.** Neither LoRA arm beats reference-only Klein by the pre-registered margin. B (LoRA only) has a median SFace of 0.8195 against A's 0.913. C (LoRA and reference) has 0.9225, which is +0.0095 against a +0.05 bar. See *Verdict*. The look verdict on the contact sheets is Don's [taste]. The pre-registration below was committed before any arm ran.

## Pre-registration (committed before any arm ran)

The question: does a character LoRA trained on 18 stills keep a face better than reference-only Klein, on scenes that aren't in the training set?

- **Identity score.** SFace cosine similarity (`analyze_face_drift`, YuNet + SFace, `samples_per_shot: 1`) of each arm image against the held-out still (`heldout`, seed 300). The held-out still is in no arm's reference and no training caption. Each arm job scores its own 12 images in its `sface` step.
- **Per arm:** the median of its 12 scores. An image with no detected face scores 0 (it counts against the arm). The arm also reports its count of images under 0.363, SFace's same-person cut-off.
- **Pays margin.** B or C pays when **both** of these hold:
  1. its median SFace ≥ A's median **+ 0.05**;
  2. its count under 0.363 is no greater than A's.
- **Prompt adherence.** I judge each of the 12 sheet cells as "scene held": the named setting, action and light are present. This is recorded per arm. Pays also requires the arm to hold **at least as many** scenes as A. Don's look verdict on the contact sheets is the taste check. A "no" from Don there overrides a numeric pay.
- **Why 0.05.** It is a judgment, not a measured noise floor: a median gain under 0.05 cosine is small next to the 0.363 cut-off. With only two seeds per scene it could be seed noise, and it would not justify a training run per character.
- **Fixed in advance:** the six scenes, seeds 500 and 501, 1024x1024, 16 steps, LoRA scale 1.0, and A/C's single reference (the base portrait). None is tuned after seeing a score.

## Setup

- **Stills.** `stills.json`, job `b5753e058b43`, run `Probe2044CastStills/20261219-181538-a60f86b7`, on distilled Klein (`black-forest-labs/flux-3-image-klein`). It made one base portrait (`base`, seed 0), 18 training stills (`train`, seeds 100-117) and the held-out still (`heldout`, seed 300). Each training still is captioned `a photo of zk4ra woman, <scene>`.
- **Trainer.** ai-toolkit `012d09f` in its own venv at `/home/harnest-agent/ai-toolkit` (Python 3.14, torch 2.13.0+cu130). It is never imported into dw. Config: `klein_cast_lora.yaml`: `arch: flux3` on `black-forest-labs/flux-3-image-klein-base`, convrot8 quantization, rank/alpha 16, 1500 steps, adamw8bit, lr 1e-4, trigger `zk4ra`. The base download went in harnest-agent's HF cache.
- **GPU window (spend ruling Q2: one run, ≤ 3 h, dw's card idle).** Before launch, `get_health` showed both dw workers with `current_job: null`.
  - Attempt 1 started 18:32:59Z. It crashed at step 0: `Cannot re-initialize CUDA in forked subprocess` in a DataLoader worker. The config now sets `num_workers: 0`.
  - Attempt 2 ran 18:35:51Z to 19:14:30Z: 1500/1500 steps in 38:21, final loss 0.464. Total GPU wall time was about 42 min of the 3 h cap.
  - A mid-run `get_health` (step ~469) again showed both workers idle.
- **LoRA.** `dw_probe_cast_lora_klein.safetensors`: 80,381,600 bytes, sha256 `a50f12fff4ed05b726d5212bb35a4140fa02a032072be160bf0c935b7eeaa8c3`, ai-toolkit `diffusion_model.` keys. It is uploaded to the **private** Hub repo `dkackman/dw-probe-cast-lora-klein`, and arms B and C load it from there by `model_name`/`weight_name`.
- **Arms.** Each arm ran in one dw job on distilled Klein at 1024x1024 with 16 steps. Each runs 6 scenes × seeds 500/501, then the `sface` step against `heldout`, then a 12-cell contact sheet (`sheet`). A ran before training started, after the pre-registration was committed.

## Results

| Arm | Job | Run | Median SFace | Under 0.363 | Scenes held |
|---|---|---|---|---|---|
| A, reference only | `5e9cfb8a8e57` | `Probe2044ArmA/20261219-182830-c6eba5eb` | **0.913** | 0 | 10/12 |
| B, LoRA only | `ad33fea17da9` | `Probe2044ArmB/20261219-191526-7783091b` | **0.8195** | 0 | 10/12 |
| C, LoRA and reference | `4737a9b2708d` | `Probe2044ArmC/20261219-191938-2edb2c74` | **0.9225** | 0 | 10/12 |

Per image (SFace vs `heldout`; every image had a face found):

| Shot | A | B | C |
|---|---|---|---|
| rain_bicycle_500 | 0.947 | 0.857 | 0.931 |
| rain_bicycle_501 | 0.943 | 0.819 | 0.932 |
| kitchen_dough_500 | 0.892 | 0.865 | 0.918 |
| kitchen_dough_501 | 0.908 | 0.801 | 0.901 |
| snow_ridge_500 | 0.940 | 0.849 | 0.927 |
| snow_ridge_501 | 0.943 | 0.843 | 0.899 |
| library_lamp_500 | 0.915 | 0.801 | 0.938 |
| library_lamp_501 | 0.886 | 0.797 | 0.896 |
| sailboat_sunset_500 | 0.911 | 0.824 | 0.938 |
| sailboat_sunset_501 | 0.884 | 0.820 | 0.898 |
| lab_goggles_500 | 0.924 | 0.803 | 0.935 |
| lab_goggles_501 | 0.899 | 0.809 | 0.887 |

The scores come from each job's `score/Probe2044Arm<X>-sface.13-0.json`. The contact sheets for Don are each run's `sheet/Probe2044Arm<X>-sheet.14-0.0.jpg`. Every shot is `shots/Probe2044Arm<X>-shots@<shot>.<index>-0.0.png`, with indexes 0-11 in table order.

**Scenes held.** In all three arms, both `rain_bicycle` cells show the woman on a wet neon street, but no bicycle: the action is lost, so 10/12 everywhere. The lab cells show goggles, a test tube and cold light, but they are frontal, not the asked three-quarter view. That counts as framing, not setting, action or light, so they are held in every arm.

**For the tester's SFace check** (`analyze_face_drift` of the image against the held-out still, `samples_per_shot: 1`):
- B `Probe2044ArmB/20261219-191526-7783091b/shots/Probe2044ArmB-shots@rain_bicycle_500.0-0.0.png`: 0.857.
- A `Probe2044ArmA/20261219-182830-c6eba5eb/shots/Probe2044ArmA-shots@rain_bicycle_500.0-0.0.png`: 0.947.
- Held-out: `Probe2044CastStills/20261219-181538-a60f86b7/heldout/Probe2044CastStills-heldout.19-0.0.png`.
- These scores were taken in-job from an assembled strip (`scored_from: video frames, reference file`). A score taken straight from the saved PNG can differ by up to ~0.016 (`face-encode-floor.md`).

**Reproduction.** `rerun_job(ad33fea17da9, new_seed=false)` ran as job `f2aba9b3a691` (run `20261219-192347-7783091b`). It ran fresh, not `reused`. Its `rain_bicycle_500` is pixel-identical to the original (`compare_outputs`: PSNR identical, SSIM 1.0, mean abs diff 0.0), and its SFace for that shot is again 0.857.

## Verdict

**The probe does not pay.**
- **B fails the margin.** Its median is 0.8195 against A's 0.913. It is 0.0935 **below** A, where the bar is A + 0.05 = 0.963.
- **C fails the margin.** Its median is 0.9225, 0.0095 above A, under the 0.05 margin.
- **The other two conditions hold.** No arm has an image under 0.363, and every arm holds 10/12 scenes. Neither changes the verdict.

What I saw on the sheets (the look verdict is Don's [taste]):
- **A** copies the reference strongly. Nearly every cell repeats its frontal, centred pose. This is why it scores high against a held-out still of the same face.
- **B** carries the identity with no reference: the grey streak, copper hair, freckles and scar are all there, and poses vary more than in A. But the skin reads over-baked, leathery and heavily textured. 1500 steps at rank 16 is likely over-fit on 18 stills.
- **C** looks like A in pose and has B's skin texture.

The LoRA is a no-reference way to hold the character, at about 0.09 cosine below reference-only Klein, with a texture cost. It does not beat a single reference image. Don's look verdict can only turn a numeric pay into a no-pay, so it cannot change this result.

## Cleanup

- **Done (19:25Z):** deleted the klein-base snapshot (41 GB) from harnest-agent's HF cache on lem. The cache now holds 12 MB.
- **Still in place:** the ai-toolkit venv (16 GB) and `~/p2044` (stills dataset, checkpoints, logs; 361 MB) under harnest-agent's home. They stay until the verdict is final.
- **Still in place:** the private Hub repo `dkackman/dw-probe-cast-lora-klein`. The plan deletes it after the verdict unless the probe pays, but the verdict is Don's to confirm: it still holds the LoRA the tester's `get_job`/`rerun_job` checks load. The scoped write token is Don's to revoke.
