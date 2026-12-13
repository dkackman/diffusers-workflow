# ACE-Step workflows

Music generation with [ACE-Step 1.5](https://huggingface.co/ACE-Music/Ace-Step1.5), loaded
through diffusers' `AceStepPipeline` from the diffusers-format XL turbo checkpoint
[ACE-Music/acestep-v15-xl-turbo-diffusers](https://huggingface.co/ACE-Music/acestep-v15-xl-turbo-diffusers)
(audited at `200ba991`). `music.json` writes a song from a caption and lyrics, or an
instrumental when `lyrics` is empty, in 8 steps: fast, lightweight, with its own style.

On an RTX 3090 it writes a minute of 48 kHz stereo in about 15 seconds and 10 minutes in
under one, with about 11 GB of GPU memory and no offload. `audio_duration` takes whole
seconds from 1 to 600. The VAE decodes in tiles (`vae.enable_tiling`), without which a
5-minute track runs out of memory at decode on 24 GB. The wav is normalized to -3 dBFS
and the mp3 to -4 dBFS, so the mp3 encoder's overshoot still peaks at or under -3.
Apple Silicon and CPU have no record.

The sources, the probe and the XL measurements are in the audit,
[docs/proposals/audits/2026-12-ace-step-1.5-audit.md](../../../docs/proposals/audits/2026-12-ace-step-1.5-audit.md).

**Licence.** ACE-Step 1.5 and the diffusers checkpoint are MIT licensed. See
[docs/ATTRIBUTIONS.md](../../../docs/ATTRIBUTIONS.md).
