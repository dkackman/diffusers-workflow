# Speech on a small canvas: MiniMax-H3 probe (#2121, #2127)

**Status: done, two rounds. Round 2 verdict: 256x256 passes.** On four new seeds and two scripts it kept every word, took 31% of the 960x544 baseline's time, and averaged 4.0 by ear against the baseline's 3.6 (*Round 2* below, #2126 stage 1, #2127).

**Round 1 verdict: none passed, neither 256x256 nor 64x64** (#2118 stage 1, #2121). Both kept every word and cost about 30% of the baseline's time, but on seed 2119 each scored 4 for the voice against the baseline's 5, and that gate needed both seeds. That result stands: the rounds had different gates and their takes are not pooled. 64x64 was not retested. Everything from *Question* to *Limits* is round 1.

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

## Round 2: 256x256 on four new seeds (#2126 stage 1, #2127)

Round 1 left the question open: its arms averaged the same, and the gate turned on one seed. This round retests 256x256 only, with more seeds, a second script and a gate on the mean.

Don scored the clips blind. The measurements and this section are an agent's (claude-opus-5-6, anthropic).

### Round 2 setup

- lem, workspace `probe-2126`, 2026-12-23, dw `develop` @ 4804232b. Every H3 take ran on **cuda:0, NVIDIA GeForce RTX 3090 24 GB**.
- Workflow and settings as in round 1: `templates/minimax/video-with-audio` unchanged, 345 frames at 24 fps, 12 steps (11 model passes), `lora_model_name` null, `video_shift` 12, `audio_shift` 3, int4 SDNQ, text-only prompt.
- **A** is 960x544 with `sparse` attention (tau 0.5, topk 0.15); **B** is 256x256 with dense attention (`attention_backend: null`).
- Seeds 2126 and 2127 use script 1, the round 1 prompt above (46 words). Seeds 2128 and 2129 use script 2 (53 words). Within a seed only canvas and attention differ.
- Run seed by seed, A then B. No take was rerun. The H3 takes used 33.3 min of card time, against a cap of 42.

Script 2, verbatim:

```text
integrated_multimodal_description: [Shot 1] Live-action, a static medium close-up of a man in his forties with a short dark beard and a navy wool sweater, standing and still, facing the camera against a plain, softly lit grey wall. The man with a clear, bright baritone voice, brisk and friendly, recorded close to the microphone with no room echo (S1) says, warmly: <d>[English] Good morning, everyone, and thank you for coming in early.</d> He pauses, then says, matter-of-factly: <d>[English] The bridge will close tonight, so please plan another way home.</d> He nods and says, reassuringly: <d>[English] Buses will run until midnight, and they are free this week.</d> He smiles and says, lightly: <d>[English] If you get lost, just ask anyone in a yellow jacket.</d> He straightens and says, cheerfully and with finality: <d>[English] That is all I have, so let's get to work.</d> His mouth closes and he holds his gaze. The camera holds a static shot.

overall_soundscape: A dead-quiet small room, dry and close, with no background noise.

non_diegetic_music: N/A
```

### Round 2 gate, fixed before the runs

256x256 passes only if all four hold:

1. **Words:** it loses no more words in total than the baseline.
2. **Time:** its mean total is at most half the baseline's.
3. **Ear:** its mean score over the four seeds is at least the baseline's.
4. **Bad clips:** at most one of its four clips scores 1 or 2.

### Round 2 runs

Seconds, from each job's `timing`. The total leaves the load out, as in round 1. Every take loaded the model.

| Take | Job | Run id | Load | Text encode | First pass | Steady pass | Denoise | Decode | Save | Total |
|---|---|---|---|---|---|---|---|---|---|---|
| A 2126 | `53c7e4f7db19` | 20261223-214649-62c4b5cb | 4.3 | 13.6 | 27.8 | 27.3 | 300.4 | 61.8 | 2.2 | 378.0 |
| B 2126 | `e21ceba926a3` | 20261223-215312-05c60a7b | 5.7 | 12.2 | 8.7 | 7.9 | 87.7 | 12.3 | 1.0 | 113.2 |
| A 2127 | `0f1c044223ab` | 20261223-215512-290978f6 | 5.8 | 12.2 | 27.2 | 27.3 | 300.0 | 54.1 | 2.2 | 368.5 |
| B 2127 | `7b53228ce97f` | 20261223-220127-23d819d6 | 5.8 | 12.2 | 8.4 | 7.9 | 87.4 | 12.2 | 1.0 | 112.8 |
| A 2128 | `8017bbdb6094` | 20261223-220326-412a27b9 | 5.7 | 12.2 | 29.7 | 27.3 | 302.5 | 54.3 | 2.4 | 371.4 |
| B 2128 | `b397a9adcf44` | 20261223-220944-2006ffa5 | 5.8 | 12.2 | 11.1 | 7.9 | 90.2 | 12.3 | 1.0 | 115.7 |
| A 2129 | `741e8bda9b93` | 20261223-221147-4968a87b | 5.8 | 12.2 | 27.2 | 27.3 | 300.0 | 53.9 | 2.4 | 368.5 |
| B 2129 | `39940c96e498` | 20261223-221802-9de94e0f | 5.9 | 12.2 | 8.4 | 7.9 | 87.6 | 12.2 | 1.0 | 113.0 |

- A 2126 carried a slow-decode warning, cause not identified. B 2128 carried a warning that its audio decodes above full scale. The other six had none.
- VRAM was not read this round.

### Round 2 words and loudness

Transcribed with `templates/transcribe-audio` at its default model (whisper-base) and compared word for word. The transcripts differ from the scripts only in punctuation. Loudness is as produced, read from the levelling job's log (`5b6f4463f4a0`).

| Take | Words lost | Which | Transcript job | Loudness (LUFS) | Peak (dBFS) |
|---|---|---|---|---|---|
| A 2126 | 0 | none | `8ad4d033a27d` | -22.9 | -8.8 |
| B 2126 | 0 | none | `3fa4e30cccd8` | -21.6 | -6.0 |
| A 2127 | 0 | none | `80166d28dad3` | -24.0 | -10.5 |
| B 2127 | 0 | none | `aa2806cf2473` | -14.8 | -0.4 |
| A 2128 | 0 | none | `ba9f276dda67` | -28.3 | -14.2 |
| B 2128 | 0 | none | `161763cd3b9c` | -11.3 | +0.3 |
| A 2129 | 0 | none | `e5f1384ef66c` | -23.7 | -9.3 |
| B 2129 | 0 | none | `72fca2bb405d` | -11.0 | 0.0 |

**B came out louder on every seed,** and three of its four takes peaked at or near full scale. Round 1's B takes did not (-6.3 and -9.1). So level a small-canvas take before using it.

### Round 2 blind listening

Eight audio-only clips, levelled to -21 LUFS and shuffled, in a separate workspace (`listen-2126`). Scores are for how good the speech sounds, 1 to 5. The key is the levelling job's workflow, where each clip names its source run.

| Clip | Take | Score | Don's note |
|---|---|---|---|
| clip-1 | A 2127 | 3 | "a bit digitized" |
| clip-2 | A 2129 | 3.5 | "better, maybe a touch digitized" |
| clip-3 | B 2128 | 4 | |
| clip-4 | A 2126 | 4 | |
| clip-5 | B 2129 | 3.5 | |
| clip-6 | B 2127 | 4 | "good natural pacing" |
| clip-7 | A 2128 | 4 | |
| clip-8 | B 2126 | 4.5 | "nice emphasis in the right places" |

| Seed | A | B |
|---|---|---|
| 2126 | 4 | 4.5 |
| 2127 | 3 | 4 |
| 2128 | 4 | 4 |
| 2129 | 3.5 | 3.5 |
| **Mean** | **3.625** | **4.0** |

### Round 2 verdict

| Gate | A 960x544 | B 256x256 | Result |
|---|---|---|---|
| Words lost | 0 | 0 | pass |
| Mean total | 371.6 s | 113.7 s, 31% | pass |
| Mean ear score | 3.625 | 4.0 | pass |
| Clips at 1 or 2 | none | none | pass |

**256x256 passes.** It is good enough for a take where only the voice is kept. B scored at least as high as A on every seed, but four pairs don't show that it sounds better.

### Round 2 limits

- Four pairs is still a small sample. Before the runs, the plan put the chance of a pass at about 60% if the canvases are equally good, and about 5% if 256x256 is a full point worse.
- Script and seed are tied, two seeds each, so this can't say which script suits a canvas.
- As in round 1: canvas and attention both differ, so neither is isolated; the transcriber can mishear or repair a word; and the voice differs between canvases on one seed, so a small take is not a preview.
- It covers one speaker per take, a text-only prompt and these settings. Not tested: a face image, a voice reference.
