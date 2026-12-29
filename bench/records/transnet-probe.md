# TransNetV2: does a trained network find the hidden dissolves and wipes? (#2278, stage #2285)

lem, CPU only, 2026-12-27. `bench/transnet_probe.py` ran at commit `c95ebef2`, once, over the clips #2240 labelled
(`hidden-transitions-labels.json`). Its scores are in `transnet-probe.json`, next to this file. The run, and every
description of a picture below, is the lead agent's: `claude-opus-5-6` via `anthropic`, one viewer, not Don.

**dw doesn't use this network and still doesn't detect dissolves or wipes.**

## Control: passes

Before any labelled clip was scored, the network was run on 20 joins made in memory from clean clips:

| joins | found | needed |
|---|---|---|
| hard cut | 10 of 10 | 9 |
| 15-frame dissolve | 10 of 10 | 8 |

So the ONNX file works on ordinary cuts and dissolves between different scenes. The control has no wipes, and it can't rule
out a small inaccuracy in the conversion. The joins are listed under "The control's joins".

## Result: neither kind passes

Gate, unchanged from #2240: at least 80% found within 3 frames of the labelled range (8 of 9 dissolves, 4 of 5 wipes), at
most 3% of clean clips flagged (4 of 141), and none of them `rex-fight`.

| kind | measure | found | clean clips flagged | rex-fight | verdict |
|---|---|---|---|---|---|
| dissolve | TransNetV2 | 4 of 9 | 1 of 141 (0.7%) | 0 | fails |
| dissolve | #2240 | 7 of 9 | 0 of 141 (0.0%) | 0 | fails |
| wipe | TransNetV2 | 0 of 5 | 1 of 141 (0.7%) | 0 | fails |
| wipe | #2240 | 4 of 5 | 10 of 141 (7.1%) | 0 | fails |
| hard jump | TransNetV2 | 4 of 4 | 1 of 141 (0.7%) | 0 | too few |
| hard jump | #2240 | 4 of 4 | 1 of 141 (0.7%) | 0 | too few |

- **Same clips on both sides.** #2240 published its rates over 150 clean clips. Nine have been deleted since, so its rows are
  recounted here on the 173 clips that remain, 141 of them clean. All 173 were read; none is missing.
- **One false-alarm rate.** The network says "transition here", not which kind, so its one false alarm counts against all
  three. #2240 had a measure per kind.
- **Hard jumps are reported only.** There are 4 examples and the gate needs 5.
- **It found fewer than the hand-made measures did**, for dissolves and for wipes. On wipes it was much quieter on clean clips.
- **A lower threshold wouldn't pass either kind on these clips.** Finding 8 of 9 dissolves means going below T10's highest
  score, 0.18, and C109, a clean `rex-fight` clip, reaches 0.30. Four of the five wipes never score above 0.02. The threshold
  was not tuned; this is read off the per-clip table.

## What the missed clips show

Found: K09, K10, T02 and T07. "Highest" is the network's highest score inside the labelled range; it needed more than 0.5.

| clip | label | range | highest | what is on screen |
|---|---|---|---|---|
| K03 | dissolve | 28-46 | 0.34 | a dinosaur lying in dust fades into one walking at the camera, in the same garden |
| K13 | dissolve | 48-74 | 0.37 | two dinosaurs fade into the same two in new positions, in the same garden |
| K19 | dissolve | 110-160 | 0.14 | a blue bird close up on the ground fades slowly into a blue bird flying among clouds |
| T06 | dissolve | 41-70 | 0.26 | a waterfall fades into a tree-lined path to a columned building |
| T10 | dissolve | 49-68 | 0.18 | two dinosaurs fade into a second pose and camera in the same place |
| K04 | wipe | 45-78 | 0.00 | a hard vertical edge crosses left to right, uncovering a dinosaur lying on bricks |
| T01 | wipe | 70-77 | 0.37 | the path slides away to the right as the waterfall comes in from the left behind a seam |
| T04 | wipe | 30-44 | 0.02 | a soft edge crosses left to right, from a cook in a kitchen to a cowboy eating |
| T05 | wipe | 21-35 | 0.01 | a hard vertical edge crosses left to right, from a woodland path to a red wall and floor |
| T09 | wipe | 54-71 | 0.01 | a hard vertical edge crosses left to right, from a kitchen to a flower workshop with a cat |

I agree with all ten labels: the transition is plain to see in each. The missed dissolves run 18 to 50 frames and the
found ones 9 to 21, so length may matter, but nine examples can't show that.

**The one false alarm is C034**, at frame 77 (0.79). Between 77 and 78 a woman's face is suddenly
larger and lower in the frame, with the same expression. #2240 saw the same step and kept the `clean` label, because its own
detector had pointed to it. The plan keeps that label here too, so this counts as a false alarm.

## The second output, not gated

The network also scores every frame inside a transition. At the same threshold:

| kind | found | clean clips flagged | rex-fight |
|---|---|---|---|
| dissolve | 8 of 9 | 5 of 141 (3.5%) | 1 |
| wipe | 1 of 5 | 5 of 141 (3.5%) | 1 |
| hard jump | 3 of 4 | 5 of 141 (3.5%) | 1 |

It finds more dissolves (all but T10) but would fail the gate too: more than 3% of clean clips, one of them `rex-fight`.
The only wipe it finds is T01, and it misses the hard jump K12. The clean clips it flags:

| clip | frame | what is on screen |
|---|---|---|
| K17 | 40 | a tentacled glass figure spins round fast and blurs |
| C015 | 51 | a similar figure moves its tentacles while the background darkens steadily |
| C034 | 77 | the step in framing described above |
| C109 | 119 | a dinosaur's head fills the frame and blurs in the clip's last frames (`rex-fight`) |
| C134 | 88, 97 | a burst of snow covers a metal dinosaur's head and clears |

## Clips not scored

- **`unsure` (11):** K02, K07, K08, K15, K21, K22, C052, C074, C075, T03, T08. The gated output fired on K07 (86) and K08 (84).
- **Dropped by #2240 (3):** C017, C018 (the cut was in the source video) and C129 (dw joined two shots). It fired on all
  three, at 123, 123 and 266.

## CPU time

| part | median | highest | total | per 100 frames |
|---|---|---|---|---|
| decode and resize | 2.29 | 7.44 | 423 | 1.57 |
| network | 5.63 | 13.86 | 1078 | 3.99 |
| both | 7.59 | 17.43 | 1501 | 5.56 |

Seconds of CPU per clip, each on one thread, with 24 clips running at once; a clip on its own may be faster. The whole scan
took 76 seconds. The "per 100 frames" column is the total over all frames.

## Method

| setting | value |
|---|---|
| Weights | `elya5/transnetv2` at `e1cfcb717af91e41ffb84b5fd851505682c576ee`, `transnetv2.onnx`, SHA-256 `c4d54a682bace32f25136ef83ca2c9d403e8f8193775efeb995172a0d95a8e0c`, checked before loading |
| Runtime | onnxruntime 1.32.0 on the CPU, in a bench-only venv on lem as `harnest-agent`; none of the author's code |
| Input | whole frame resized to 48x27 (Pillow, bicubic), RGB, 0-255 |
| Windows | 100 frames, step 50, the middle 50 kept; ends padded with the first and last frame |
| Gated output | the centre-frame output (`534` in the graph), above 0.5 |
| Reported frame | the highest-scoring frame of each run above 0.5 |
| Second output | the "every frame in a transition" output (`535`), above 0.5, reported only |

    # on lem; clips are opened read-only
    python -I bench/transnet_probe.py scan bench/records/hidden-transitions-labels.json \
        --root /home/don/diffusers-workspace --weights transnetv2.onnx --jobs 24 --out OUT.json
    # the control, the gate and the per-clip table, from the JSON alone
    python bench/transnet_probe.py report bench/records/transnet-probe.json \
        --labels bench/records/hidden-transitions-labels.json --baseline bench/records/hidden-transitions.json

1. **The outputs were read from the graph first.** Both end in a sigmoid, so the scores are already 0 to 1. On the control's
   dissolves the second output covers the whole blend and the gated one only a frame or two in its middle, as expected.
2. **Then the control**, alone, and again at the start of the scan with the same result.
3. **Then one scan.** No setting was changed after a labelled clip was scored.

Frames count from 0. For a cut the network reports the last frame before the change, #2240's measure the first one after.

**Limits.** Nine dissolves and five wipes, all from LTX-2.5, and the same clips #2240 studied. That is enough to say the
network fails this gate, not to say how often it would work on other footage.

## The control's joins

Each is 110 frames, joined after the resize because the clips differ in size. The rule is `control_plan` in the script.

| join | kind | from | range | gated output | second output | result |
|---|---|---|---|---|---|---|
| J01 | cut | C001 + C049 | 29-30 | 29 (0.99, 29-29) | 29 (0.96, 29-29) | found |
| J02 | dissolve | C002 + C050 | 30-44 | 37 (0.97, 37-37) | 36 (0.99, 30-44) | found |
| J03 | cut | C009 + C051 | 33-34 | 33 (0.99, 33-33) | 33 (0.94, 33-33) | found |
| J04 | dissolve | C010 + K17 | 34-48 | 40 (0.92, 40-41) | 39 (1.00, 34-48), 74 (0.61, 74-74) | found |
| J05 | cut | C011 + C053 | 37-38 | 37 (0.99, 37-37) | 37 (0.95, 37-37) | found |
| J06 | dissolve | C012 + C054 | 38-52 | 45 (0.99, 45-45) | 44 (1.00, 38-53) | found |
| J07 | cut | C013 + C061 | 41-42 | 41 (0.99, 41-41) | 41 (0.96, 41-41) | found |
| J08 | dissolve | C014 + C062 | 42-56 | 49 (0.93, 49-49) | 54 (0.99, 43-56) | found |
| J09 | cut | C015 + C068 | 45-46 | 45 (0.95, 45-45) | 27 (0.63, 26-28), 31 (0.60, 30-32), 34 (0.58, 34-35), 38 (0.67, 37-40), 45 (0.92, 45-45) | found |
| J10 | dissolve | C016 + C069 | 46-60 | 53 (0.99, 53-53) | 51 (1.00, 47-60) | found |
| J11 | cut | C019 + C070 | 49-50 | 49 (0.99, 49-49) | 49 (0.98, 49-49) | found |
| J12 | dissolve | C025 + K20 | 50-64 | 57 (0.95, 57-57) | 62 (1.00, 50-64) | found |
| J13 | cut | C026 + C071 | 53-54 | 53 (0.99, 53-53) | 53 (0.96, 53-53) | found |
| J14 | dissolve | C027 + C072 | 54-68 | 61 (0.98, 61-61) | 59 (1.00, 54-68) | found |
| J15 | cut | C029 + C073 | 57-58 | 57 (0.99, 57-57) | 57 (0.93, 57-57) | found |
| J16 | dissolve | C030 + C083 | 58-72 | 65 (0.99, 65-65) | 63 (1.00, 59-72) | found |
| J17 | cut | C031 + C092 | 61-62 | 61 (0.99, 61-61) | 61 (0.97, 61-61) | found |
| J18 | dissolve | C032 + C094 | 62-76 | 69 (0.96, 69-69) | 74 (0.99, 62-76) | found |
| J19 | cut | C033 + C096 | 65-66 | 65 (0.99, 65-65) | 65 (0.97, 65-65) | found |
| J20 | dissolve | C041 + C097 | 66-80 | 73 (0.98, 72-73) | 71 (1.00, 66-81) | found |

## Every clip

"Highest" is the gated output's highest score and its frame. A run is written as peak frame (score, first-last frame). Every
one of the 173 clips is here.

| id | label | rex-fight | range | gated output | highest | highest in range | second output | result | CPU s |
|---|---|---|---|---|---|---|---|---|---|
| K01 | hard jump | yes | 96-97 | 96 (0.86, 96-96) | 0.86 at 96 | 0.86 | 96 (0.62, 96-96) | found | 7.93 |
| K02 | unsure | yes | 20-29 | - | 0.14 at 21 | 0.14 | - | not scored | 6.08 |
| K03 | dissolve | yes | 28-46 | - | 0.34 at 38 | 0.34 | 46 (0.86, 32-49) | missed | 5.06 |
| K04 | wipe | yes | 45-78 | - | 0.00 at 62 | 0.00 | - | missed | 4.44 |
| K05 | hard jump | yes | 66-67 | 66 (0.90, 66-66) | 0.90 at 66 | 0.90 | 66 (0.73, 66-66) | found | 7.91 |
| K06 | clean | yes | - | - | 0.00 at 33 | - | - | quiet | 5.57 |
| K07 | unsure | yes | 78-90 | 86 (0.81, 86-86) | 0.81 at 86 | 0.81 | 48 (0.53, 48-48), 57 (0.63, 54-59), 87 (0.86, 83-89) | not scored, fired | 6.43 |
| K08 | unsure | yes | 76-90 | 84 (0.71, 84-85) | 0.71 at 84 | 0.71 | 87 (0.96, 81-88) | not scored, fired | 6.89 |
| K09 | dissolve | yes | 81-95 | 85 (0.65, 85-86) | 0.65 at 85 | 0.65 | 90 (0.92, 77-93) | found | 7.75 |
| K10 | dissolve | yes | 85-94 | 88 (0.60, 88-88) | 0.60 at 88 | 0.60 | 86 (0.73, 85-90) | found | 7.97 |
| K11 | clean | yes | - | - | 0.00 at 15 | - | - | quiet | 5.73 |
| K12 | hard jump | yes | 33-34 | 33 (0.54, 33-33) | 0.54 at 33 | 0.54 | - | found | 6.25 |
| K13 | dissolve | yes | 48-74 | - | 0.37 at 60 | 0.37 | 59 (0.73, 56-71) | missed | 5.53 |
| K14 | clean | yes | - | - | 0.01 at 13 | - | - | quiet | 4.37 |
| K15 | unsure | yes | 39-43 | - | 0.41 at 41 | 0.41 | - | not scored | 5.33 |
| K16 | hard jump | yes | 45-46 | 45 (0.91, 45-45) | 0.91 at 45 | 0.91 | 45 (0.71, 45-45) | found | 4.99 |
| K17 | clean | - | - | - | 0.42 at 40 | - | 40 (0.63, 40-40) | quiet | 6.70 |
| K18 | clean | - | - | - | 0.21 at 72 | - | - | quiet | 6.65 |
| K19 | dissolve | - | 110-160 | - | 0.14 at 128 | 0.14 | 121 (0.52, 121-123), 130 (0.52, 129-131), 161 (0.63, 157-168) | missed | 11.80 |
| K20 | clean | - | - | - | 0.00 at 25 | - | - | quiet | 9.59 |
| K21 | unsure | - | 57-61 | - | 0.06 at 59 | 0.06 | - | not scored | 7.67 |
| K22 | unsure | - | 54-62 | - | 0.00 at 57 | 0.00 | - | not scored | 8.55 |
| K23 | clean | - | - | - | 0.00 at 24 | - | - | quiet | 12.61 |
| K24 | clean | - | - | - | 0.00 at 11 | - | - | quiet | 12.29 |
| K25 | clean | - | - | - | 0.00 at 75 | - | - | quiet | 17.24 |
| K26 | clean | - | - | - | 0.00 at 75 | - | - | quiet | 12.04 |
| K27 | clean | - | - | - | 0.00 at 142 | - | - | quiet | 17.01 |
| K28 | clean | - | - | - | 0.03 at 81 | - | - | quiet | 7.35 |
| K29 | clean | - | - | - | 0.04 at 10 | - | - | quiet | 7.32 |
| K30 | clean | - | - | - | 0.00 at 29 | - | - | quiet | 12.61 |
| K31 | clean | - | - | - | 0.01 at 107 | - | - | quiet | 15.86 |
| K32 | clean | - | - | - | 0.00 at 15 | - | - | quiet | 17.43 |
| C001 | clean | - | - | - | 0.00 at 17 | - | - | quiet | 9.67 |
| C002 | clean | - | - | - | 0.01 at 102 | - | - | quiet | 7.33 |
| C003 | clean | - | - | - | 0.00 at 94 | - | - | quiet | 8.35 |
| C004 | clean | - | - | - | 0.00 at 75 | - | - | quiet | 8.14 |
| C005 | clean | - | - | - | 0.00 at 121 | - | - | quiet | 6.81 |
| C006 | clean | - | - | - | 0.00 at 25 | - | - | quiet | 7.97 |
| C007 | clean | - | - | - | 0.00 at 21 | - | - | quiet | 6.32 |
| C008 | clean | - | - | - | 0.00 at 122 | - | - | quiet | 11.64 |
| C009 | clean | - | - | - | 0.00 at 14 | - | - | quiet | 6.65 |
| C010 | clean | - | - | - | 0.00 at 112 | - | - | quiet | 7.59 |
| C011 | clean | - | - | - | 0.00 at 25 | - | - | quiet | 5.61 |
| C012 | clean | - | - | - | 0.00 at 69 | - | - | quiet | 5.96 |
| C013 | clean | - | - | - | 0.00 at 71 | - | - | quiet | 6.82 |
| C014 | clean | - | - | - | 0.00 at 76 | - | - | quiet | 8.93 |
| C015 | clean | - | - | - | 0.45 at 39 | - | 51 (0.88, 23-53) | quiet | 11.15 |
| C016 | clean | - | - | - | 0.00 at 20 | - | - | quiet | 6.63 |
| C017 | dropped | - | - | 123 (0.97, 123-123) | 0.97 at 123 | - | 123 (0.85, 123-123) | not scored, fired | 11.57 |
| C018 | dropped | - | - | 123 (0.95, 123-123) | 0.95 at 123 | - | 123 (0.74, 123-123) | not scored, fired | 12.47 |
| C019 | clean | - | - | - | 0.00 at 74 | - | - | quiet | 6.42 |
| C020 | clean | - | - | - | 0.00 at 71 | - | - | quiet | 6.67 |
| C021 | clean | - | - | - | 0.00 at 26 | - | - | quiet | 7.17 |
| C022 | clean | - | - | - | 0.01 at 28 | - | - | quiet | 6.34 |
| C023 | clean | - | - | - | 0.00 at 92 | - | - | quiet | 6.78 |
| C024 | clean | - | - | - | 0.03 at 107 | - | - | quiet | 6.63 |
| C025 | clean | - | - | - | 0.00 at 179 | - | - | quiet | 11.46 |
| C026 | clean | - | - | - | 0.00 at 126 | - | - | quiet | 12.60 |
| C027 | clean | - | - | - | 0.00 at 206 | - | - | quiet | 12.91 |
| C028 | clean | - | - | - | 0.00 at 2 | - | - | quiet | 14.30 |
| C029 | clean | - | - | - | 0.00 at 33 | - | - | quiet | 17.43 |
| C030 | clean | - | - | - | 0.00 at 174 | - | - | quiet | 10.74 |
| C031 | clean | - | - | - | 0.00 at 23 | - | - | quiet | 8.63 |
| C032 | clean | - | - | - | 0.00 at 74 | - | - | quiet | 7.85 |
| C033 | clean | - | - | - | 0.00 at 121 | - | - | quiet | 10.20 |
| C034 | clean | - | - | 77 (0.79, 77-77) | 0.79 at 77 | - | 77 (0.59, 77-77) | false alarm | 15.31 |
| C035 | clean | - | - | - | 0.00 at 125 | - | - | quiet | 11.83 |
| C036 | clean | - | - | - | 0.00 at 20 | - | - | quiet | 9.88 |
| C037 | clean | - | - | - | 0.00 at 121 | - | - | quiet | 7.49 |
| C038 | clean | - | - | - | 0.00 at 71 | - | - | quiet | 13.61 |
| C039 | clean | - | - | - | 0.00 at 138 | - | - | quiet | 11.56 |
| C040 | clean | - | - | - | 0.00 at 225 | - | - | quiet | 15.39 |
| C041 | clean | - | - | - | 0.00 at 154 | - | - | quiet | 9.62 |
| C042 | clean | - | - | - | 0.00 at 144 | - | - | quiet | 11.74 |
| C043 | clean | - | - | - | 0.00 at 129 | - | - | quiet | 10.46 |
| C044 | clean | - | - | - | 0.00 at 13 | - | - | quiet | 10.44 |
| C045 | clean | - | - | - | 0.00 at 62 | - | - | quiet | 10.38 |
| C046 | clean | - | - | - | 0.00 at 20 | - | - | quiet | 10.10 |
| C047 | clean | - | - | - | 0.00 at 116 | - | - | quiet | 8.19 |
| C048 | clean | - | - | - | 0.00 at 46 | - | - | quiet | 10.04 |
| C049 | clean | - | - | - | 0.00 at 119 | - | - | quiet | 6.80 |
| C050 | clean | - | - | - | 0.00 at 29 | - | - | quiet | 7.06 |
| C051 | clean | - | - | - | 0.00 at 21 | - | - | quiet | 7.12 |
| C052 | unsure | - | 138-164 | - | 0.05 at 27 | 0.00 | - | not scored | 16.24 |
| C053 | clean | - | - | - | 0.01 at 13 | - | - | quiet | 7.33 |
| C054 | clean | - | - | - | 0.00 at 74 | - | - | quiet | 5.60 |
| C055 | clean | - | - | - | 0.00 at 75 | - | - | quiet | 6.87 |
| C056 | clean | - | - | - | 0.00 at 74 | - | - | quiet | 6.50 |
| C057 | clean | - | - | - | 0.00 at 25 | - | - | quiet | 6.11 |
| C058 | clean | - | - | - | 0.00 at 23 | - | - | quiet | 6.71 |
| C059 | clean | - | - | - | 0.00 at 18 | - | - | quiet | 6.31 |
| C060 | clean | - | - | - | 0.00 at 75 | - | - | quiet | 6.16 |
| C061 | clean | - | - | - | 0.01 at 92 | - | - | quiet | 6.91 |
| C062 | clean | - | - | - | 0.00 at 51 | - | - | quiet | 5.78 |
| C063 | clean | - | - | - | 0.00 at 16 | - | - | quiet | 6.27 |
| C064 | clean | - | - | - | 0.00 at 21 | - | - | quiet | 6.06 |
| C065 | clean | - | - | - | 0.02 at 3 | - | - | quiet | 7.30 |
| C066 | clean | - | - | - | 0.00 at 107 | - | - | quiet | 5.74 |
| C067 | clean | - | - | - | 0.02 at 115 | - | - | quiet | 7.02 |
| C068 | clean | - | - | - | 0.00 at 4 | - | - | quiet | 14.50 |
| C069 | clean | - | - | - | 0.00 at 70 | - | - | quiet | 6.85 |
| C070 | clean | - | - | - | 0.00 at 17 | - | - | quiet | 6.22 |
| C071 | clean | - | - | - | 0.00 at 18 | - | - | quiet | 9.19 |
| C072 | clean | - | - | - | 0.00 at 68 | - | - | quiet | 7.45 |
| C073 | clean | - | - | - | 0.09 at 23 | - | - | quiet | 16.63 |
| C074 | unsure | - | 92-112 | - | 0.34 at 36 | 0.12 | 36 (0.54, 36-36) | not scored | 15.75 |
| C075 | unsure | - | 92-112 | - | 0.13 at 34 | 0.00 | - | not scored | 16.53 |
| C076 | clean | - | - | - | 0.00 at 111 | - | - | quiet | 7.08 |
| C077 | clean | - | - | - | 0.00 at 111 | - | - | quiet | 6.33 |
| C078 | clean | - | - | - | 0.00 at 75 | - | - | quiet | 7.03 |
| C079 | clean | - | - | - | 0.00 at 121 | - | - | quiet | 7.13 |
| C080 | clean | - | - | - | 0.01 at 25 | - | - | quiet | 6.37 |
| C081 | clean | - | - | - | 0.00 at 27 | - | - | quiet | 7.32 |
| C082 | clean | - | - | - | 0.00 at 40 | - | - | quiet | 6.70 |
| C083 | clean | - | - | - | 0.00 at 68 | - | - | quiet | 6.56 |
| C092 | clean | - | - | - | 0.00 at 76 | - | - | quiet | 8.16 |
| C093 | clean | - | - | - | 0.01 at 17 | - | - | quiet | 7.19 |
| C094 | clean | - | - | - | 0.00 at 119 | - | - | quiet | 11.89 |
| C096 | clean | - | - | - | 0.00 at 68 | - | - | quiet | 6.24 |
| C097 | clean | - | - | - | 0.01 at 182 | - | - | quiet | 17.07 |
| C098 | clean | yes | - | - | 0.01 at 78 | - | - | quiet | 8.19 |
| C099 | clean | yes | - | - | 0.00 at 17 | - | - | quiet | 8.85 |
| C100 | clean | yes | - | - | 0.00 at 139 | - | - | quiet | 13.25 |
| C101 | clean | yes | - | - | 0.00 at 81 | - | - | quiet | 10.29 |
| C102 | clean | yes | - | - | 0.02 at 132 | - | - | quiet | 9.19 |
| C103 | clean | yes | - | - | 0.00 at 67 | - | - | quiet | 7.58 |
| C104 | clean | yes | - | - | 0.00 at 81 | - | - | quiet | 8.57 |
| C105 | clean | yes | - | - | 0.00 at 112 | - | - | quiet | 7.69 |
| C106 | clean | yes | - | - | 0.00 at 100 | - | - | quiet | 8.47 |
| C107 | clean | yes | - | - | 0.00 at 46 | - | - | quiet | 11.33 |
| C108 | clean | yes | - | - | 0.01 at 34 | - | - | quiet | 8.03 |
| C109 | clean | yes | - | - | 0.30 at 119 | - | 119 (0.61, 119-119) | quiet | 8.81 |
| C110 | clean | yes | - | - | 0.00 at 17 | - | - | quiet | 5.65 |
| C111 | clean | yes | - | - | 0.00 at 13 | - | - | quiet | 5.79 |
| C112 | clean | yes | - | - | 0.01 at 93 | - | - | quiet | 5.60 |
| C113 | clean | yes | - | - | 0.04 at 16 | - | - | quiet | 7.35 |
| C114 | clean | yes | - | - | 0.02 at 119 | - | - | quiet | 7.96 |
| C115 | clean | yes | - | - | 0.02 at 13 | - | - | quiet | 6.27 |
| C116 | clean | yes | - | - | 0.00 at 119 | - | - | quiet | 7.42 |
| C117 | clean | yes | - | - | 0.00 at 27 | - | - | quiet | 5.47 |
| C118 | clean | yes | - | - | 0.00 at 69 | - | - | quiet | 8.00 |
| C119 | clean | yes | - | - | 0.00 at 21 | - | - | quiet | 7.67 |
| C120 | clean | yes | - | - | 0.00 at 17 | - | - | quiet | 6.15 |
| C121 | clean | yes | - | - | 0.00 at 14 | - | - | quiet | 8.10 |
| C122 | clean | yes | - | - | 0.00 at 14 | - | - | quiet | 8.09 |
| C123 | clean | yes | - | - | 0.00 at 11 | - | - | quiet | 7.89 |
| C124 | clean | yes | - | - | 0.03 at 16 | - | - | quiet | 5.77 |
| C125 | clean | yes | - | - | 0.00 at 82 | - | - | quiet | 5.79 |
| C126 | clean | yes | - | - | 0.00 at 44 | - | - | quiet | 8.04 |
| C127 | clean | yes | - | - | 0.00 at 67 | - | - | quiet | 7.89 |
| C128 | clean | yes | - | - | 0.00 at 19 | - | - | quiet | 7.48 |
| C129 | dropped | - | - | 266 (0.95, 266-266) | 0.95 at 266 | - | 266 (0.81, 266-266) | not scored, fired | 15.67 |
| C130 | clean | - | - | - | 0.02 at 15 | - | - | quiet | 7.59 |
| C131 | clean | - | - | - | 0.00 at 130 | - | - | quiet | 12.81 |
| C132 | clean | - | - | - | 0.07 at 132 | - | - | quiet | 11.82 |
| C133 | clean | - | - | - | 0.02 at 84 | - | - | quiet | 12.09 |
| C134 | clean | - | - | - | 0.30 at 96 | - | 88 (0.54, 88-89), 97 (0.66, 92-102) | quiet | 13.39 |
| C135 | clean | - | - | - | 0.04 at 42 | - | - | quiet | 10.45 |
| C136 | clean | - | - | - | 0.00 at 156 | - | - | quiet | 8.92 |
| C137 | clean | - | - | - | 0.00 at 166 | - | - | quiet | 9.16 |
| C138 | clean | - | - | - | 0.00 at 71 | - | - | quiet | 10.30 |
| C139 | clean | - | - | - | 0.00 at 27 | - | - | quiet | 5.25 |
| C140 | clean | - | - | - | 0.00 at 136 | - | - | quiet | 9.53 |
| T01 | wipe | - | 70-77 | - | 0.37 at 75 | 0.37 | 68 (0.58, 67-68), 76 (0.69, 73-76) | missed | 7.15 |
| T02 | dissolve | - | 77-98 | 91 (0.62, 91-92) | 0.62 at 91 | 0.62 | 95 (0.86, 79-105) | found | 5.06 |
| T03 | unsure | - | 36-72 | - | 0.00 at 17 | 0.00 | - | not scored | 5.41 |
| T04 | wipe | - | 30-44 | - | 0.02 at 30 | 0.02 | - | missed | 6.16 |
| T05 | wipe | - | 21-35 | - | 0.01 at 30 | 0.01 | - | missed | 5.09 |
| T06 | dissolve | - | 41-70 | - | 0.26 at 56 | 0.26 | 68 (0.88, 36-71) | missed | 6.71 |
| T07 | dissolve | - | 36-53, 93-108 | 41 (0.87, 41-42) | 0.87 at 41 | 0.87 | 50 (1.00, 31-52), 108 (0.67, 97-110) | found | 4.82 |
| T08 | unsure | - | 48-60 | - | 0.07 at 52 | 0.07 | - | not scored | 4.82 |
| T09 | wipe | - | 54-71 | - | 0.01 at 62 | 0.01 | - | missed | 5.52 |
| T10 | dissolve | - | 49-68 | - | 0.18 at 61 | 0.18 | - | missed | 5.76 |
