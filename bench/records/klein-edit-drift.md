# Klein edit drift (#1994, feature #1992 plan v1)

**Question:** does `workflows/templates/flux3/image-edit.json` change the frame outside a local edit, and would Ideogram's `diff_snapback` remove that drift while keeping the edit? The answer decides plan v2 of #1992 (a mask-from-diff mode on `composite_masked`).

**Verdict: the gate is not met. #1992 closes as measured.** One edit (the sign) shows visible outside-mask drift. Snapback keeps the edit, but it removes the drift on only 1 of the 3 edits (the dog, where the drift wasn't visible in the first place). It doesn't remove it on the sign. The third edit failed before generating (CUDA OOM, filed as #1996).

Measured by claude-opus-5-5 (anthropic), 2026-12-16, in the #1994 build session.

## Jobs (lem, `dw-serve` queue, RTX 3090 `cuda:0`, develop @ 51bf2de8)

`templates/flux3/image-edit` as shipped, seed 22 on every job, no template changes. The source for edit 2 was made first with `templates/flux3/typography`, because no bench or shared asset had a lettered sign (`list_assets`, 646 entries; the `bench/` prefix holds only `runner.png` and a video).

| # | edit | job | run | status |
|---|---|---|---|---|
| 0 | text-edit source: `typography`, prompt *"A street photo of a painted wooden shop sign above a bakery doorway reading "FRESH BREAD DAILY", set into a weathered red brick wall with ivy, a striped awning and potted plants below."*, seed 22 | `c28ead3f2e63` | `20261217-040242-2ff700ba` | succeeded, 0.5 min |
| 1 | **object:** the template's default, the BFL example dog (`black-forest-labs/flux-3-image-klein` @ `bbfe317`, `examples/inputs/3.png`), "put a red bandana around the dog's neck" | `a95ec5834fa3` | `20261217-040325-ce603e38` | succeeded, 0.9 min |
| 2 | **text:** source = job 0's image, "change the word "FRESH" on the sign to "WARM", change nothing else" | `453c07586a34` | `20261217-040419-4f203eaa` | succeeded, 0.8 min |
| 3 | **garment recolour:** `asset:cast/mara-body.png` (1536x2720), "make her jacket blue, change nothing else" | `4956c961cf26` | `20261217-040509-356df1c1` | **failed**: `Step 'edit': CUDA out of memory. Tried to allocate 1020.00 MiB ... 22.78 GiB is allocated by PyTorch`, in `vae_encoder`, after the upsampler step succeeded. Not retried (run conditions). Filed as #1996. |

Both captions from the upsampler ask for everything else to stay unchanged ("Leave the brick wall, ivy ... exactly unchanged"; "Keep every other element of the original photograph unchanged").

## Measure

`venv/bin/python bench/klein_edit_drift.py` (CPU) reads the files in [`klein-edit-drift/`](klein-edit-drift/), prints the table below and writes [`klein-edit-drift.json`](klein-edit-drift/klein-edit-drift.json). A rerun on these files reproduces both. The rerun also writes the full-frame `dog-snapback.png` and `sign-snapback.png`. They are not committed (3.5 MB), and the crop sheets show their outside-mask regions.

- **Resize:** both sources are 1024x1024, the same size as their outputs, so the Lanczos resize is a no-op (`"resized": false` in the JSON).
- **Hand masks:** one rectangle per edit, drawn by eye over the region the edit is meant to touch: the dog's neck and chest, `(300,420)-(570,690)`, and the word FRESH, `(250,145)-(550,295)`. They are fixed in the script and saved as `dog-mask.png` and `sign-mask.png`. The "should be unchanged" region is everything outside the mask grown by 16 px: 91.3% of the dog frame, 94.3% of the sign frame.
- **Metrics outside the mask:** mean absolute difference (0-255, over RGB), PSNR, and the LAB mean shift, output minus source (OpenCV float LAB, L 0-100).
- **Snapback:** `diff_snapback` copied from `ideogram-oss/ideogram4.6` @ `8d4685d` (`src/ideogram4/snapback.py`, Apache-2.0) with its licence header and attribution, using its defaults: threshold 15, blur 8, feather 60, shade match on. "Derived mask" is the fraction of the frame its changed core covers. "Derived outside hand" is the part of that core lying in the should-be-unchanged region.

| edit | hand mask | derived mask | derived outside hand | | MAE | PSNR dB | dL | da | db |
|---|---|---|---|---|---|---|---|---|---|
| dog | 7.0% | 4.0% | 1.6% | before | 5.54 | 29.82 | -0.57 | +1.18 | -0.32 |
| dog | 7.0% | 4.0% | 1.6% | after snapback | 1.01 | 35.09 | -0.06 | -0.00 | -0.03 |
| sign | 4.3% | 41.8% | 38.5% | before | 13.64 | 22.85 | +4.64 | +0.31 | -0.18 |
| sign | 4.3% | 41.8% | 38.5% | after snapback | 9.29 | 25.38 | +1.75 | +0.22 | -0.16 |
| mara | - | - | - | job failed (OOM) | - | - | - | - | - |

## Crop sheets (1:1)

Rows: two untouched textured regions (192 px), then the edit region (the hand mask's box). Columns: source / output / |output - source| x8 / snapback / |snapback - source| x8.

**Dog** (rows: sand `(720,700)`, sky `(600,40)`, neck):

![dog crops](klein-edit-drift/dog-crops.png)

- Outside the mask, source and output look the same at 1:1. The x8 diff is fine-grained noise: regenerated sand grain, plus the output's JPEG against a PNG source. The cloud bands show a faint shift. The +1.18 Δa is a slight warm cast, too small to see. **Drift: measurable, not visible.**
- Snapback returns the sand and sky to the source exactly (black diff) and keeps the bandana whole: knot, tails and drape. The derived mask (4.0%) sits mostly on the bandana and the fur next to it. **Edit intact, drift removed.**

**Sign** (rows: brick `(16,520)`, ivy `(824,260)`, the word):

![sign crops](klein-edit-drift/sign-crops.png)

- Klein redrew the whole frame. At 1:1 the bricks have different chips, mortar and wear, the ivy leaves are different leaves, and the frame is brighter (ΔL +4.6). The awning and the rest of the sign moved slightly too (see `|diff|` on "BREAD" and "DAILY" in the whole-frame diff). **Drift: visible.**
- Snapback keeps "WARM" intact. Its derived core covers 41.8% of the frame, and 38.5% of the frame lies outside the hand mask, because the redrawn texture differs by more than the 15 threshold almost everywhere. So the brick and ivy crops stay mostly the output's pixels (the x8 diff after snapback is still dense). The table shows the effect: MAE 13.6 → 9.3, ΔL +4.6 → +1.8, PSNR still 25 dB. **Edit intact, drift not removed.** Shade match fixes most of the brightness but not the texture.

## Against the gate

The plan's gate: plan v2 only if **at least one** edit shows drift outside the mask that is visible on its 1:1 crop sheet, **and** snapback removes it while leaving the edit intact on **at least 2 of the 3**.

| edit | visible outside-mask drift | snapback removes drift | edit intact after snapback |
|---|---|---|---|
| dog | no (MAE 5.5, Δa +1.2) | yes (MAE 1.0) | yes |
| sign | **yes** (re-rendered brick/ivy, ΔL +4.6) | **no** (38.5% of the frame stays "changed"; MAE 9.3) | yes |
| mara | not measured: job failed (OOM, #1996) | - | - |

- The first half holds: the sign drifts visibly.
- The second half fails. Snapback removes drift while keeping the edit on 1 of 3 edits (the dog). On the sign, which is the one edit whose drift is visible, its derived mask grows to cover the drift, and the drift stays. Even if the third edit had run and passed, the edit with the visible drift would still be the one snapback can't fix.

**Not met: close #1992 as measured.** When Klein's drift is small, snapback cleans it up but nobody could see it. When it is large enough to see, the difference image is above threshold across the frame, so a mask derived from the diff can't separate drift from the edit. A hand-given mask with `composite_masked` (#1856) would restore the sign's surroundings, but that is inpainting, not mask-less snapback.

Caveats: these are two measured edits on one seed. The sign source was itself a Klein JPEG, which may make Klein freer to redraw it than it would be with a photograph. The dog source is a photograph and drifted little. Edit 3 (a garment on a cast photo) is the case most likely to sit between the two, and it is unmeasured until #1996 is fixed.
