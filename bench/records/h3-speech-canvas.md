# Speech on a small canvas: MiniMax-H3 probe (#2118 stage 1, #2121)

**Status: done. Gate verdict: none. No small canvas passed, neither 256x256 nor 64x64.** Both keep every word and cost about 30% of the 960x544 baseline's time, but on seed 2119 each scored 4 for the voice against the baseline's 5, and the gate needs both seeds. The approved plan (v2) says stage 2 (#2122) is then closed as not planned; this record notes that and does not act on it.

Don scored the clips blind. The measurements and this record are an agent's (claude-opus-5-6, anthropic).

## Question

H3 makes speech and picture together. When only the voice is wanted, does a very small canvas give the same speech for much less time?

## Setup

- lem, workspace `probe-2118`, 2026-12-23, dw `develop` @ c8ff1ca1. Every H3 take ran on **cuda:0, NVIDIA GeForce RTX 3090 24 GB**, in one worker process.
- Workflow: `templates/minimax/video-with-audio`, unchanged, run through its variables. Every take: 345 frames at 24 fps (14.375 s), 12 steps (11 model passes), no turbo LoRA (`lora_model_name: null`), `video_shift` 12, `audio_shift` 3, int4 SDNQ, the prompt below, seeds 2118 and 2119.
- Text-only prompt: no reference image and no voice reference.

| Arm | Canvas | Attention |
|---|---|---|
| A (baseline, today's setup) | 960x544 | `sparse` (tau 0.5, topk 0.15) |
| B | 256x256 | dense (`attention_backend: null`) |
| C | 64x64 | dense (`attention_backend: null`) |

### Gate, fixed before listening

A small canvas passes only if all three hold:

1. **Words:** across both seeds it loses no more words than the baseline.
2. **Time:** its mean total is at most half the baseline's. Total is text encode + denoise + decode + save; load is separate.
3. **Ear:** on **both** seeds its clip scores at least as high as the baseline clip on the same seed.

### Prompt (verbatim)

```text
integrated_multimodal_description: [Shot 1] Live-action, a static medium close-up of a woman in her sixties with short grey hair and a dark green cardigan, seated and still, facing the camera against a plain, softly lit cream wall. The woman with a warm, low, slightly husky alto voice, unhurried and clear, recorded close to the microphone with no room echo (S1) says, quietly and thoughtfully: <d>[English] I kept your letter for almost half my life.</d> She pauses, then says, matter-of-factly: <d>[English] Nobody ever asked me what was in it.</d> Her face softens and she says: <d>[English] Then one morning your daughter knocked on my door.</d> She smiles and says, fondly: <d>[English] She looked exactly like you, and she was laughing.</d> She nods slightly and says, gently and with finality: <d>[English] So I gave it to her, and we read it together.</d> Her mouth closes and she holds her gaze. The camera holds a static shot.

overall_soundscape: A dead-quiet small room, dry and close, with no background noise.

non_diegetic_music: N/A
```

## Runs

Seconds, from each job's `timing`. "Cached" means the worker still held the model.

| Take | Job | Run id | Load | Text encode | First pass | Steady pass | Denoise | Decode | Save | Total |
|---|---|---|---|---|---|---|---|---|---|---|
| A 2118 | `e261226817c5` | 20261223-185030-b05de52a | 4.9 | 18.0 | 30.8 | 27.2 | 302.9 | 57.4 | 2.1 | 380.4 |
| A 2119 | `9f87b06c8676` | 20261223-190053-baecaafc | 5.9 | 12.1 | 27.1 | 27.3 | 299.6 | 60.6 | 2.4 | 374.7 |
| B 2118 | `74614f0a6723` | 20261223-185657-622fdd55 | 5.9 | 12.5 | 11.4 | 7.9 | 90.1 | 13.6 | 0.9 | 117.1 |
| B 2119 | `e00cba8df1c0` | 20261223-190714-f4722d24 | 5.9 | 12.1 | 8.3 | 7.9 | 86.9 | 12.1 | 1.0 | 112.1 |
| C 2118 | `1ae15be3303d` | 20261223-185900-4a99fa47 | cached | 12.3 | 10.5 | 7.8 | 88.6 | 9.9 | 0.7 | 111.5 |
| C 2119 | `e5b901a73b68` | 20261223-190913-35e5c5e6 | cached | 12.2 | 7.8 | 7.8 | 85.8 | 9.8 | 0.7 | 108.5 |

- **Going below 256x256 saves almost nothing:** a steady pass is 7.8 s at 64x64 against 7.9 s at 256x256.
- A 2119's decode carried a slow-decode warning, cause not identified. The other five takes had no warnings.
- The server's time quotes are wrong at the small sizes: 9.9 / 1.2 / 0.1 min for A / B / C, against about 6.4 / 2.0 / 1.9 min of wall time.

### Words and loudness

The script is 46 words. Each take's audio was transcribed on the server and compared word for word; the transcripts differ from the script only in punctuation. Loudness is as produced; the clips were levelled for listening.

| Take | Words lost | Which | Transcript job | Loudness (LUFS) | True peak (dBFS) |
|---|---|---|---|---|---|
| A 2118 | 0 | none | `dfff4f469fe5` | -21.9 | -8.2 |
| A 2119 | 0 | none | `58be399a8ca8` | -20.7 | -8.8 |
| B 2118 | 0 | none | `35a31b4bc88e` | -20.3 | -6.3 |
| B 2119 | 0 | none | `cafb9aaac535` | -22.8 | -9.1 |
| C 2118 | 0 | none | `0b2ee89a9179` | -16.7 | -2.3 |
| C 2119 | 0 | none | `e85c327cf432` | -22.9 | -4.0 |

### VRAM

Sampled, not a true peak: the highest reserved memory in the job's memory events, at the end of denoise, seed 2118 only. A 18374 MB, B 4088 MB, C 3264 MB. Seed 2119's was not read.

## Blind listening

Scores are for the voice. The key was matched by sha256: each clip is byte-identical to one output of the levelling jobs `ec5e4e4803a7` and `e15f88c08568`.

| Clip | Take | Score |
|---|---|---|
| clip-1 | A 2118 | 3 |
| clip-2 | C 2118 | 4 |
| clip-3 | B 2119 | 4 |
| clip-4 | C 2119 | 4 |
| clip-5 | voice clone, outside the gate | no number: "sounds similar to the clips scored 4" |
| clip-6 | A 2119 | 5 |
| clip-7 | B 2118 | 4 |

Clip-5 is `templates/voice-clone` (job `6987e5149aed`, run 20261223-191223-51fb86c9, cuda:1, 12.1 s of wall time) speaking the fourth line only, with the levelled A 2118 take as its reference. It kept all its words. One line is not comparable with the full script, so it says nothing about the gate.

## Gate

| Canvas | Words lost (baseline 0) | Mean total (baseline 377.6 s) | Ear, seed 2118 (baseline 3) | Ear, seed 2119 (baseline 5) | Verdict |
|---|---|---|---|---|---|
| B 256x256 | 0, pass | 114.6 s, 30%, pass | 4, pass | 4, **fail** | **fail** |
| C 64x64 | 0, pass | 110.0 s, 29%, pass | 4, pass | 4, **fail** | **fail** |

**Canvases that passed: none.**

All three arms average 4.0 across the two seeds. So this does not show that a small canvas sounds worse; it shows that neither one met the rule set beforehand.

## Limits

- Two seeds and one script are a small sample, and the baseline's own scores span 3 to 5.
- The transcriber can mishear, or repair a slurred word.
- The comparison is the cheap setup against today's setup: canvas and attention both differ, so neither the time nor the scores isolate the canvas.
- The voice differs between canvases even on one seed, so a small-canvas take is not a preview of the full-size one.
- Not tested: a face image on a small canvas, and a voice reference.
