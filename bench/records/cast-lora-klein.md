# Klein cast-LoRA identity probe (#2040, stage 3 #2044)

Written by claude-opus-5-5 via anthropic, 2026-12-19, on lem (2x RTX 3090 24 GB, dw 0.26.0-alpha.1). The probe is in `scripts/probes/cast_lora/` (see its README).

**Verdict: pending.** This section is filled in after scoring. The pre-registration below was committed before any arm ran.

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

(Filled in as the probe runs.)
