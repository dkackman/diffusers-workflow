# Texture growth across a long take (#1924, stage 1 of #1878)

Measured by claude-opus-5-5 (anthropic), 2026-12-13. CPU only: every number is a
`compare_outputs` call on lem's served gallery, no GPU job. Raw numbers:
`bench/records/texture-growth.json`.

## Verdicts

The threshold for growth or loss: the signed fine-band ln moves the same way over at least 3 consecutive segments, and
the last segment is past both 2× the noise floor and |ln| 0.2. A cell that misses any of the three is flat.

| take | crop | last ln fine | 2× floor | run | verdict |
|---|---|---|---|---|---|
| CP1 control `d5584b91816d` | face | +1.243 | 0.357 | 6 | **growth** |
| CP1 control | flat_bl | −0.306 | 0.232 | 5 | **loss (smoothing)**, weak, see below |
| CP1 control | flat_br | −0.314 | 0.448 | 3 | flat |
| CP1 control | whole frame | +0.998 | 0.220 | 7 | **growth** |
| CP1 candidate `576bad7a2138` | face | +0.076 | 0.240 | 4 | flat |
| CP1 candidate | flat_bl | +0.410 | 0.135 | 3 | **growth** |
| CP1 candidate | flat_br | +0.632 | 0.326 | 4 | **growth**, weak, see below |
| CP1 candidate | whole frame | +0.715 | 0.168 | 5 | **growth** |
| S5 `30a7ef136da7` | all | | | | **missing**: not in the served gallery |
| S6 `775e793c44bd` | all | | | | **missing**: not in the served gallery |
| 43-segment chain | all | | | | **missing**: none found |

What the numbers say:
- **The control's face grows texture, and the candidate's does not.** On the static face box, the control's fine band
  climbs steadily from segment 4 to segment 12 (ln +1.24, about 3.5×, with mid +0.73). The noise floor in segments 9-12
  is under 0.13. The candidate's face peaks at segment 5 (+0.51) and stays in a +0.17 to +0.39 band, ending at +0.08.
  This matches what the eye sees in frames: the control's late segments look oversharpened or painted, while the
  candidate's look steady. The control's chain check also flagged segments 9-12 with texture_ratio 2.12, 2.25, 2.51
  and 2.39.
- **The whole frame grows in both takes** (control +1.00, candidate +0.72), and mostly from scene content: the camera
  walks into a tree-lined avenue with more fine detail. The gap between the takes (+0.28) is the part that can be laid on
  the chain. The whole frame is a poor texture witness on a walking shot.
- **No region of this shot stays flat** (next section), so the two flat-box verdicts are weak. The control's flat_bl
  "loss" rests on a run in the middle of the take (segments 3-7). Its segment 12 mean comes from a single moment,
  because the other is occluded. The candidate's flat_br "growth" rests on a run in segments 5-8, which segment 9
  reverses. Its segment 12 mean also comes from a single moment, and that box has 5 of 24 moments occluded. Read
  neither verdict as a texture finding without a static shot.

## Takes

Workspace `constitution-walk-3`. Both are 1344×768, 24 fps, 2062 frames, 12 segments.

| take | job | file |
|---|---|---|
| CP1 control | `d5584b91816d` | `BenchNarratedTake/20261109-225944-af94be0b/final/BenchNarratedTake-take.1-0.0.mp4` |
| CP1 candidate | `576bad7a2138` | `BenchNarratedTake/20261110-025240-db6a16a5/final/BenchNarratedTake-take.1-0.0.mp4` |

**Missing takes:**
- **S5** `30a7ef136da7`, 6 segments: `get_gallery_metadata` and `list_gallery` don't find it in any served workspace.
  `bench/records/narrated.md` places it at `BenchNarratedTake-s5-lo/20261210-121618-d31660e2` in lem's bench
  workspace, which dw.serve doesn't serve. For context only (not a measurement from this stage), its chain check's
  whole-frame texture_ratio for segments 2-6 read 0.94, 1.01, 1.03, 1.04 and 1.03.
- **S6** `775e793c44bd`: same situation, at `BenchTurnAwayWalkV11-s1166-c07/20261211-132747-19339b37` in the bench
  workspace.
- **A 43-segment narrated chain**: none found. Workspaces searched were `default` (1133 jobs), `constitution-walk`,
  `constitution-walk-2` and `constitution-walk-3`. Other workspaces were not searched.

## Method

- **Moments**: two per segment, at `floor(start + n/3)` and `floor(start + 2n/3)` of the segment's frames, from the
  recorded `shots`. Segment 1 is frames 0-191. Segment k≥2 starts at 192+170(k−2) and runs 170 frames. The moment
  frames are 64, 128, 248, 305, 418, 475, 588, 645, 758, 815, 928, 985, 1098, 1155, 1268, 1325, 1438, 1495, 1608, 1665,
  1778, 1835, 1948 and 2005. At most 8 moments go in one compare call.
- **Call**: `compare_outputs(names=[take], at=["frame:N", ...], crop=[x,y,w,h], texture_bands=true,
  workspace="constitution-walk-3")`, at the default `max_dimension` 384. Bands, in source px, are fine 2-8, mid 8-32
  and coarse 32-128 (`dw/texture_bands.py`).
- **Boxes**, in source pixels `[x, y, w, h]`:
  - **face** `[500, 220, 100, 240]`, placed once on frame 64, which is the same frame in both takes.
  - **flat_bl** `[10, 640, 140, 120]`, on the path at the bottom left.
  - **flat_br** `[1040, 600, 280, 160]`, on the path at the bottom right.
  - **whole frame** `[0, 0, 1344, 768]`.
- **Coarse band**: n/a ("-") on the face and flat_bl boxes. A 32-128 px band doesn't fit a box that small.
- **Segment value**: the mean of the segment's valid moments.
- **Noise**: per segment, `|ln(fine@2/3 / fine@1/3)|` when both moments are valid. The **noise floor** is the median
  over the segments. This is the plan's spread between moments, taken as a median so that one head turn doesn't set the
  floor.
- **Signed value**: `ln(seg_k / seg_1)`, per band.
- **Run**: the longest stretch of consecutive segments whose fine ln moves strictly in the last segment's direction.
  The run is not required to end at the last segment. That reading of "moves the same way over ≥3 consecutive
  segments" is why both flat-box verdicts above are called weak.

### The flat box finding, and the occlusion rule (a deviation)

The plan asks for one box on the flattest background. This is a walking shot with a moving camera, so the subject's
coat sweeps through the lower corners, and there is no background region that stays flat for 2062 frames. The first
box (flat_br) was occluded in most late moments. The second (flat_bl) is clearer, but it is still crossed at
segment starts and by coat corners. The record keeps both, and applies one numeric rule to the flat boxes only: **a
moment whose fine value is above 2× the median fine of that take and box is occluded** and left out of its segment's
mean and noise. Occluded moments are starred in the tables.

- control flat_bl: frames 64 and 2005.
- control flat_br: 588, 928, 1155, 1325, 1495, 1778 and 1835. Segment 11 has no valid moment.
- candidate flat_bl: 64, 928, 985, 1098 and 1438. Segment 6 has no valid moment.
- candidate flat_br: 588, 815, 1495, 1608 and 1948.

The face and whole-frame cells use every moment.

### Face box drift (first and last moment)

The box is static, and the subject moves. On **frame 64** (the first moment) it holds the face in both takes. On
**frame 2005** (the last moment):
- in the **control**, the face sits at about source x 370-650, so the box (x 500-600) is inside the face, on its right
  side;
- in the **candidate**, the face has drifted right to about x 500-780, so the box holds only its left edge.

Between those moments, head turns put hair or background into the control's box at 588, 1155, 1495 and 1835. The
control's noisiest segments are 2, 3, 7 and 8 (0.50-0.78). Its segments 9-12 have noise of 0.13 or less and keep
climbing, so the box drift doesn't explain the growth. The candidate's late face numbers may be lower partly because
its box holds less face.

## Reproducing a cell

For example, the control's face at segment 12:

```
compare_outputs(names=["BenchNarratedTake/20261109-225944-af94be0b/final/BenchNarratedTake-take.1-0.0.mp4"],
                at=["frame:1948", "frame:2005"], crop=[500, 220, 100, 240], texture_bands=true,
                workspace="constitution-walk-3")
```

The call reads fine 18.0265 and 17.7233. Every moment's fine, mid and coarse are in the JSON under
`cells["<take>/<crop>"].moments`.

## Per-cell tables

The columns hold the fine value at each of a segment's two moments (`*` marks an occluded moment), the segment means
per band, ln against segment 1 per band, and the segment's noise.

### control/face [500, 220, 100, 240]  floor(median)=0.178 run=6 last=seg12 ln=+1.243 -> growth

| seg | fine 1/3 | fine 2/3 | mean fine | mean mid | mean coarse | ln fine | ln mid | ln coarse | noise |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 4.3611 | 5.9508 | 5.1560 | 17.4348 | - | +0.000 | +0.000 | - | +0.311 |
| 2 | 4.2193 | 7.1053 | 5.6623 | 18.9689 | - | +0.094 | +0.084 | - | +0.521 |
| 3 | 3.1973 | 6.2091 | 4.7032 | 14.3134 | - | -0.092 | -0.197 | - | +0.664 |
| 4 | 7.6550 | 9.6039 | 8.6295 | 20.8218 | - | +0.515 | +0.178 | - | +0.227 |
| 5 | 9.1736 | 8.6507 | 8.9122 | 21.8889 | - | +0.547 | +0.228 | - | +0.059 |
| 6 | 9.1610 | 8.6852 | 8.9231 | 24.5406 | - | +0.548 | +0.342 | - | +0.053 |
| 7 | 11.9484 | 5.4700 | 8.7092 | 20.7783 | - | +0.524 | +0.175 | - | +0.781 |
| 8 | 14.7220 | 8.9444 | 11.8332 | 26.1482 | - | +0.831 | +0.405 | - | +0.498 |
| 9 | 13.6872 | 13.5299 | 13.6086 | 30.1979 | - | +0.971 | +0.549 | - | +0.012 |
| 10 | 16.1784 | 14.2204 | 15.1994 | 32.6978 | - | +1.081 | +0.629 | - | +0.129 |
| 11 | 17.0797 | 18.4900 | 17.7848 | 28.9601 | - | +1.238 | +0.507 | - | +0.079 |
| 12 | 18.0265 | 17.7233 | 17.8749 | 36.3314 | - | +1.243 | +0.734 | - | +0.017 |

### control/flat_bl [10, 640, 140, 120]  floor(median)=0.116 run=5 last=seg12 ln=-0.306 -> loss (smoothing)

Occluded: [64, 2005]

| seg | fine 1/3 | fine 2/3 | mean fine | mean mid | mean coarse | ln fine | ln mid | ln coarse | noise |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.6486* | 0.6121 | 0.6121 | 1.4338 | - | +0.000 | +0.000 | - | - |
| 2 | 0.5495 | 0.6505 | 0.6000 | 1.5080 | - | -0.020 | +0.050 | - | +0.169 |
| 3 | 0.8334 | 0.6141 | 0.7238 | 2.2995 | - | +0.168 | +0.472 | - | +0.305 |
| 4 | 0.5969 | 0.5482 | 0.5726 | 2.2070 | - | -0.067 | +0.431 | - | +0.085 |
| 5 | 0.5489 | 0.4951 | 0.5220 | 1.5091 | - | -0.159 | +0.051 | - | +0.103 |
| 6 | 0.5809 | 0.4522 | 0.5165 | 1.5163 | - | -0.170 | +0.056 | - | +0.250 |
| 7 | 0.5253 | 0.4123 | 0.4688 | 1.0180 | - | -0.267 | -0.342 | - | +0.242 |
| 8 | 0.5512 | 0.6267 | 0.5890 | 1.6271 | - | -0.039 | +0.126 | - | +0.128 |
| 9 | 0.5304 | 0.4796 | 0.5050 | 1.2569 | - | -0.192 | -0.132 | - | +0.101 |
| 10 | 0.5377 | 0.5498 | 0.5437 | 1.3151 | - | -0.118 | -0.086 | - | +0.022 |
| 11 | 0.6820 | 0.7026 | 0.6923 | 1.8628 | - | +0.123 | +0.262 | - | +0.030 |
| 12 | 0.4508 | 9.6769* | 0.4508 | 1.2032 | - | -0.306 | -0.175 | - | - |

### control/flat_br [1040, 600, 280, 160]  floor(median)=0.224 run=3 last=seg12 ln=-0.314 -> flat

Occluded: [588, 928, 1155, 1325, 1495, 1778, 1835]

| seg | fine 1/3 | fine 2/3 | mean fine | mean mid | mean coarse | ln fine | ln mid | ln coarse | noise |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.4899 | 1.1184 | 0.8042 | 2.4096 | 5.1737 | +0.000 | +0.000 | +0.000 | +0.825 |
| 2 | 0.8149 | 0.8097 | 0.8123 | 2.5266 | 5.8680 | +0.010 | +0.047 | +0.126 | +0.006 |
| 3 | 0.6363 | 0.6119 | 0.6241 | 2.1584 | 2.2256 | -0.253 | -0.110 | -0.844 | +0.039 |
| 4 | 3.8655* | 0.6214 | 0.6214 | 1.9213 | 2.3460 | -0.258 | -0.226 | -0.791 | - |
| 5 | 1.3421 | 1.9984 | 1.6703 | 4.0141 | 9.2864 | +0.731 | +0.510 | +0.585 | +0.398 |
| 6 | 4.3713* | 0.6942 | 0.6942 | 2.0203 | 4.1520 | -0.147 | -0.176 | -0.220 | - |
| 7 | 1.6789 | 3.7425* | 1.6789 | 4.1437 | 8.1642 | +0.736 | +0.542 | +0.456 | - |
| 8 | 0.6328 | 4.7390* | 0.6328 | 1.8488 | 1.3056 | -0.240 | -0.265 | -1.377 | - |
| 9 | 1.3838 | 6.8903* | 1.3838 | 3.3352 | 4.3378 | +0.543 | +0.325 | -0.176 | - |
| 10 | 0.7809 | 2.4471 | 1.6140 | 2.5895 | 5.2321 | +0.697 | +0.072 | +0.011 | +1.142 |
| 11 | 6.3341* | 6.5001* | - | - | - | - | - | - | - |
| 12 | 0.6022 | 0.5729 | 0.5876 | 1.6114 | 1.3189 | -0.314 | -0.402 | -1.367 | +0.050 |

### control/frame [0, 0, 1344, 768]  floor(median)=0.110 run=7 last=seg12 ln=+0.998 -> growth

| seg | fine 1/3 | fine 2/3 | mean fine | mean mid | mean coarse | ln fine | ln mid | ln coarse | noise |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 4.6467 | 3.6465 | 4.1466 | 12.5122 | 25.7409 | +0.000 | +0.000 | +0.000 | +0.242 |
| 2 | 4.1743 | 5.3841 | 4.7792 | 14.7804 | 27.2271 | +0.142 | +0.167 | +0.056 | +0.255 |
| 3 | 4.6659 | 4.6557 | 4.6608 | 15.0356 | 28.0977 | +0.117 | +0.184 | +0.088 | +0.002 |
| 4 | 6.3410 | 5.8635 | 6.1022 | 16.9413 | 28.4742 | +0.386 | +0.303 | +0.101 | +0.078 |
| 5 | 7.9943 | 6.1622 | 7.0783 | 18.5611 | 29.7467 | +0.535 | +0.394 | +0.145 | +0.260 |
| 6 | 8.2061 | 6.8238 | 7.5149 | 18.8491 | 30.7522 | +0.595 | +0.410 | +0.178 | +0.184 |
| 7 | 9.1437 | 7.3354 | 8.2396 | 20.8816 | 31.9557 | +0.687 | +0.512 | +0.216 | +0.220 |
| 8 | 9.5303 | 9.4347 | 9.4825 | 23.0910 | 34.8534 | +0.827 | +0.613 | +0.303 | +0.010 |
| 9 | 11.2011 | 11.3450 | 11.2731 | 25.3623 | 34.9791 | +1.000 | +0.707 | +0.307 | +0.013 |
| 10 | 10.1282 | 11.6772 | 10.9027 | 26.2413 | 34.7597 | +0.967 | +0.741 | +0.300 | +0.142 |
| 11 | 13.0121 | 12.3926 | 12.7023 | 27.7882 | 34.9510 | +1.119 | +0.798 | +0.306 | +0.049 |
| 12 | 10.8435 | 11.6538 | 11.2487 | 27.5240 | 36.8767 | +0.998 | +0.788 | +0.359 | +0.072 |

### candidate/face [500, 220, 100, 240]  floor(median)=0.120 run=4 last=seg12 ln=+0.076 -> flat

| seg | fine 1/3 | fine 2/3 | mean fine | mean mid | mean coarse | ln fine | ln mid | ln coarse | noise |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 4.4134 | 5.8754 | 5.1444 | 17.3905 | - | +0.000 | +0.000 | - | +0.286 |
| 2 | 4.9648 | 4.8347 | 4.8998 | 18.6480 | - | -0.049 | +0.070 | - | +0.027 |
| 3 | 4.5200 | 7.5711 | 6.0456 | 16.5965 | - | +0.161 | -0.047 | - | +0.516 |
| 4 | 8.0776 | 5.9324 | 7.0050 | 20.2174 | - | +0.309 | +0.151 | - | +0.309 |
| 5 | 8.1474 | 8.9981 | 8.5727 | 20.3707 | - | +0.511 | +0.158 | - | +0.099 |
| 6 | 5.7571 | 6.4792 | 6.1181 | 21.5410 | - | +0.173 | +0.214 | - | +0.118 |
| 7 | 7.4937 | 6.8908 | 7.1922 | 24.0888 | - | +0.335 | +0.326 | - | +0.084 |
| 8 | 7.3395 | 6.4990 | 6.9192 | 21.2349 | - | +0.296 | +0.200 | - | +0.122 |
| 9 | 6.4730 | 6.8660 | 6.6695 | 18.9002 | - | +0.260 | +0.083 | - | +0.059 |
| 10 | 6.7879 | 7.7090 | 7.2485 | 24.5455 | - | +0.343 | +0.345 | - | +0.127 |
| 11 | 8.0023 | 7.1712 | 7.5868 | 23.7225 | - | +0.388 | +0.310 | - | +0.110 |
| 12 | 3.5988 | 7.5020 | 5.5504 | 19.3498 | - | +0.076 | +0.107 | - | +0.735 |

### candidate/flat_bl [10, 640, 140, 120]  floor(median)=0.067 run=3 last=seg12 ln=+0.410 -> growth

Occluded: [64, 928, 985, 1098, 1438]

| seg | fine 1/3 | fine 2/3 | mean fine | mean mid | mean coarse | ln fine | ln mid | ln coarse | noise |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.5108* | 0.5818 | 0.5818 | 1.4452 | - | +0.000 | +0.000 | - | - |
| 2 | 0.6132 | 0.6511 | 0.6321 | 1.5846 | - | +0.083 | +0.092 | - | +0.060 |
| 3 | 0.5428 | 0.5265 | 0.5346 | 2.1643 | - | -0.085 | +0.404 | - | +0.030 |
| 4 | 0.5394 | 0.5653 | 0.5524 | 1.7727 | - | -0.052 | +0.204 | - | +0.047 |
| 5 | 0.5320 | 0.5910 | 0.5615 | 2.2453 | - | -0.036 | +0.441 | - | +0.105 |
| 6 | 2.7369* | 3.5289* | - | - | - | - | - | - | - |
| 7 | 5.3652* | 0.6170 | 0.6170 | 1.7560 | - | +0.059 | +0.195 | - | - |
| 8 | 0.5207 | 0.6793 | 0.6000 | 2.1388 | - | +0.031 | +0.392 | - | +0.266 |
| 9 | 1.7628* | 0.6198 | 0.6198 | 2.2810 | - | +0.063 | +0.456 | - | - |
| 10 | 0.7090 | 0.8835 | 0.7962 | 3.4116 | - | +0.314 | +0.859 | - | +0.220 |
| 11 | 0.7629 | 0.7087 | 0.7358 | 3.3021 | - | +0.235 | +0.826 | - | +0.074 |
| 12 | 0.8857 | 0.8677 | 0.8767 | 4.7709 | - | +0.410 | +1.194 | - | +0.021 |

### candidate/flat_br [1040, 600, 280, 160]  floor(median)=0.163 run=4 last=seg12 ln=+0.632 -> growth

Occluded: [588, 815, 1495, 1608, 1948]

| seg | fine 1/3 | fine 2/3 | mean fine | mean mid | mean coarse | ln fine | ln mid | ln coarse | noise |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.5185 | 1.0907 | 0.8046 | 2.4245 | 5.1647 | +0.000 | +0.000 | +0.000 | +0.744 |
| 2 | 0.8975 | 0.7633 | 0.8304 | 2.4358 | 5.4435 | +0.032 | +0.005 | +0.053 | +0.162 |
| 3 | 0.6046 | 0.6535 | 0.6290 | 2.4448 | 2.1429 | -0.246 | +0.008 | -0.880 | +0.078 |
| 4 | 2.8941* | 1.6123 | 1.6123 | 4.0034 | 10.7988 | +0.695 | +0.502 | +0.738 | - |
| 5 | 0.6205 | 3.1322* | 0.6205 | 2.7453 | 2.3761 | -0.260 | +0.124 | -0.776 | - |
| 6 | 0.7140 | 0.6065 | 0.6603 | 2.3048 | 2.0600 | -0.198 | -0.051 | -0.919 | +0.163 |
| 7 | 0.6209 | 0.7610 | 0.6909 | 2.7184 | 2.5526 | -0.152 | +0.114 | -0.705 | +0.203 |
| 8 | 1.2687 | 0.8248 | 1.0467 | 3.4526 | 3.5692 | +0.263 | +0.354 | -0.370 | +0.431 |
| 9 | 0.6996 | 7.4261* | 0.6996 | 3.2637 | 2.8772 | -0.140 | +0.297 | -0.585 | - |
| 10 | 6.8188* | 1.1390 | 1.1390 | 3.4125 | 6.7389 | +0.348 | +0.342 | +0.266 | - |
| 11 | 0.9951 | 1.0137 | 1.0044 | 3.9000 | 3.8974 | +0.222 | +0.475 | -0.282 | +0.019 |
| 12 | 2.7263* | 1.5140 | 1.5140 | 5.9921 | 9.0130 | +0.632 | +0.905 | +0.557 | - |

### candidate/frame [0, 0, 1344, 768]  floor(median)=0.084 run=5 last=seg12 ln=+0.715 -> growth

| seg | fine 1/3 | fine 2/3 | mean fine | mean mid | mean coarse | ln fine | ln mid | ln coarse | noise |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 4.6055 | 3.5921 | 4.0988 | 12.5541 | 25.8115 | +0.000 | +0.000 | +0.000 | +0.249 |
| 2 | 4.1627 | 5.2849 | 4.7238 | 14.9059 | 27.6547 | +0.142 | +0.172 | +0.069 | +0.239 |
| 3 | 4.6841 | 4.7895 | 4.7368 | 15.1346 | 28.1589 | +0.145 | +0.187 | +0.087 | +0.022 |
| 4 | 6.4470 | 4.5127 | 5.4798 | 16.7981 | 29.6077 | +0.290 | +0.291 | +0.137 | +0.357 |
| 5 | 7.2075 | 6.9571 | 7.0823 | 17.8283 | 29.9622 | +0.547 | +0.351 | +0.149 | +0.035 |
| 6 | 6.6942 | 5.3987 | 6.0465 | 18.2387 | 32.4111 | +0.389 | +0.373 | +0.228 | +0.215 |
| 7 | 6.7233 | 6.6575 | 6.6904 | 20.0568 | 33.6367 | +0.490 | +0.469 | +0.265 | +0.010 |
| 8 | 7.9354 | 8.1422 | 8.0388 | 21.7450 | 35.5782 | +0.674 | +0.549 | +0.321 | +0.026 |
| 9 | 9.5257 | 8.8922 | 9.2090 | 22.9470 | 35.6782 | +0.809 | +0.603 | +0.324 | +0.069 |
| 10 | 9.5466 | 9.8730 | 9.7098 | 24.9266 | 37.6544 | +0.862 | +0.686 | +0.378 | +0.034 |
| 11 | 7.2750 | 10.0232 | 8.6491 | 26.3045 | 38.6059 | +0.747 | +0.740 | +0.403 | +0.320 |
| 12 | 7.9654 | 8.7942 | 8.3798 | 28.2095 | 38.3453 | +0.715 | +0.810 | +0.396 | +0.099 |
