# Seam flash: is frame k+1 of a guide-chain join a one-frame spike? (#1833 stage A, #1834)

Measured 2026-11-28 by claude-opus-5-5 via anthropic. CPU only: no generation.

## What ran

- Arm file: `bench/arms/seam-flash.json` (`python bench/seam_flash.py arm`), workflow
  `bench/workflows/seam-flash.json`: one `analyze_seams` step (`device: cpu`) over an existing
  joined take, with `shots` overriding the take's own records - one one-frame record per frame,
  so each `segment_looks` entry is that frame's lightness, contrast, saturation and detail.
- Jobs (lem, workspace `bench`, develop @ d4c78b10, both succeeded):

| take | job | measured video | its source job | joins (k+1) |
|---|---|---|---|---|
| N | 52d086f421a7 -> `BenchSeamFlash/20261128-220334-85dcb5bd/final/seams-0.json` | `output:bench/seam-restore-control/20261114-181113-99c25c22/final/SeamRestoreControl-take.22-0.0.mp4` (narrated, seam-restore control arm, seed 1, #1351) | aed61997052a | 192, 362, 532, 702, 872 |
| S1 | b6bbd20015ef -> `BenchSeamFlash/20261128-220538-bd92ce92/final/seams-0.json` | `output:s1-static/20261107-142307-1730300e/final/BenchS1Static-chained_keyframe_to_video_audio.0-0.0.mp4` (S1 static guide chain, 10 segments, #1205) | 25dd49a20bfd | 124, 226, 328, 430, 532, 634, 736, 838, 940 |

- `get_diffusers_state`: diffusers 0.44.0.dev0, commit ffd566461df1ab130c46bee8b0131469bcc756ed.
- Tables: `python bench/seam_flash.py record n.json:N s1.json:S1` over the two results.

## Measures

Per join (k = earlier segment's last frame, k+1 = later shot's `start_frame`) and measure, in raw
0-255 levels:

- **spike** = v(k+1) - mean(v(k), v(k+2)), beside the claimed ~+5 lightness lift;
- **rate** = max(LOOK_RATE_FLOOR 1.0, `_look_rate` of the segment before, `_look_rate` of the
  segment after) - `measure_seam_look`'s `look_ratio` denominator, from the same functions;
  **ratio** = |spike| / rate;
- **control spike**: the same spike at k' = k - 60, inside the earlier segment, no join.

Verdict per measure: pass when |mean spike| > the control spikes' 95th percentile of |spike|,
sign agreement >= 80%, and mean ratio > 0.44; confirmed when any measure passes; under 10 joins
"not enough to tell". Two readings the verdict does not use are added beside it: **fall-back**
v(k+1) - v(k+2) and **step** mean(v(k+2), v(k+3)) - mean(v(k-1), v(k)).

## Verdict

**Flash confirmed (14 joins; passes in lightness and contrast)** - but about **+0.8 levels** of
lightness, not ~+5. On N (narrated) the mean lightness spike is +1.46 (all 5 joins positive,
e.g. 102.55 / 104.47 / 102.55 at join 532); on S1 it is +0.46 (7 of 9 positive). Contrast spikes
+0.56 and falls back at every join. Saturation misses on sign (79%) and detail on the ratio
(0.18).

Read with care:

- **The spike also scores steps.** A clean step at the join (v(k) = a, v(k+1) = v(k+2) = b)
  reads as a spike of (b - a)/2. Detail is that case: it steps up about +0.33 at every join and
  does not fall back (fall-back +0.01, 36% agreement) - a step, not a flash. Lightness and
  contrast do fall back at every join (+1.27 and +0.59 mean), so k+1 sits above k+2 there; on S1
  lightness also begins falling at the join (mean step -1.16 over both takes), which inflates
  the fall-back, so N's joins are the cleaner flash evidence.
- **Most spikes sit under the rate floor.** On S1 every rate is the 1.0 floor, so the ratio is
  |spike| itself; 6 of 14 lightness spikes exceed 1.0 level (5 of them on N, where the rate is 1.6-2.1).
- The controls are quiet (|control| p95 0.11 lightness, 0.04 contrast), so the joins' spikes are
  well outside in-segment frame-to-frame noise even at this size.

## Tables

| take | join (k+1) | measure | v(k-1..k+3) | spike | fall-back | step | rate | ratio | control spike |
|---|---|---|---|---|---|---|---|---|---|
| N | 192 | lightness | 98.70 / 98.94 / 101.16 / 101.07 / 101.32 | +1.156 | +0.090 | +2.376 | 1.950 | 0.593 | +0.133 |
| N | 192 | contrast | 43.22 / 43.37 / 44.63 / 44.61 / 44.60 | +0.647 | +0.026 | +1.313 | 1.000 | 0.647 | -0.023 |
| N | 192 | saturation | 25.82 / 25.86 / 26.08 / 26.13 / 26.25 | +0.084 | -0.049 | +0.343 | 1.000 | 0.084 | -0.033 |
| N | 192 | detail | 5.49 / 5.49 / 5.83 / 5.87 / 5.81 | +0.151 | -0.040 | +0.353 | 1.000 | 0.151 | -0.024 |
| N | 362 | lightness | 98.48 / 98.14 / 99.22 / 97.61 / 96.64 | +1.347 | +1.614 | -1.191 | 2.058 | 0.655 | +0.017 |
| N | 362 | contrast | 45.40 / 45.19 / 46.30 / 45.82 / 45.61 | +0.795 | +0.483 | +0.416 | 1.000 | 0.795 | -0.013 |
| N | 362 | saturation | 25.71 / 25.79 / 25.84 / 25.75 / 25.68 | +0.065 | +0.082 | -0.035 | 1.000 | 0.065 | -0.018 |
| N | 362 | detail | 6.22 / 6.17 / 6.53 / 6.49 / 6.48 | +0.198 | +0.040 | +0.289 | 1.000 | 0.198 | +0.003 |
| N | 532 | lightness | 102.25 / 102.55 / 104.47 / 102.55 / 101.58 | +1.925 | +1.923 | -0.334 | 2.058 | 0.935 | +0.097 |
| N | 532 | contrast | 48.68 / 48.78 / 50.23 / 49.40 / 49.48 | +1.145 | +0.833 | +0.712 | 1.000 | 1.145 | -0.023 |
| N | 532 | saturation | 25.51 / 25.56 / 25.97 / 25.94 / 25.85 | +0.228 | +0.038 | +0.361 | 1.000 | 0.228 | +0.020 |
| N | 532 | detail | 6.71 / 6.74 / 7.14 / 7.08 / 7.00 | +0.227 | +0.056 | +0.317 | 1.000 | 0.227 | -0.025 |
| N | 702 | lightness | 98.75 / 98.40 / 99.34 / 98.02 / 97.23 | +1.131 | +1.321 | -0.952 | 1.645 | 0.688 | +0.008 |
| N | 702 | contrast | 50.27 / 50.10 / 51.35 / 50.83 / 50.67 | +0.883 | +0.523 | +0.563 | 1.000 | 0.883 | +0.013 |
| N | 702 | saturation | 25.12 / 25.15 / 25.37 / 25.35 / 25.30 | +0.122 | +0.024 | +0.189 | 1.000 | 0.122 | -0.020 |
| N | 702 | detail | 7.26 / 7.24 / 7.60 / 7.54 / 7.43 | +0.208 | +0.059 | +0.233 | 1.000 | 0.208 | +0.008 |
| N | 872 | lightness | 99.67 / 99.50 / 101.31 / 99.67 / 99.45 | +1.728 | +1.644 | -0.022 | 1.816 | 0.952 | +0.065 |
| N | 872 | contrast | 52.68 / 52.67 / 54.17 / 53.27 / 53.19 | +1.200 | +0.902 | +0.553 | 1.000 | 1.200 | -0.013 |
| N | 872 | saturation | 25.63 / 25.61 / 25.79 / 25.82 / 25.79 | +0.079 | -0.025 | +0.182 | 1.000 | 0.079 | -0.005 |
| N | 872 | detail | 7.83 / 7.85 / 8.25 / 8.15 / 8.19 | +0.255 | +0.105 | +0.329 | 1.000 | 0.255 | +0.004 |
| S1 | 124 | lightness | 108.73 / 108.94 / 109.22 / 108.62 / 108.44 | +0.442 | +0.602 | -0.310 | 1.000 | 0.442 | -0.067 |
| S1 | 124 | contrast | 61.63 / 61.59 / 62.12 / 61.93 / 61.87 | +0.360 | +0.186 | +0.295 | 1.000 | 0.360 | -0.004 |
| S1 | 124 | saturation | 97.97 / 97.97 / 100.10 / 99.99 / 99.95 | +1.121 | +0.115 | +1.995 | 1.000 | 1.121 | -0.080 |
| S1 | 124 | detail | 4.85 / 4.85 / 5.00 / 5.00 / 5.00 | +0.068 | -0.006 | +0.146 | 1.000 | 0.068 | -0.001 |
| S1 | 226 | lightness | 106.86 / 106.93 / 107.23 / 106.36 / 106.02 | +0.585 | +0.867 | -0.701 | 1.000 | 0.585 | -0.013 |
| S1 | 226 | contrast | 60.94 / 60.97 / 61.67 / 61.43 / 61.31 | +0.467 | +0.238 | +0.413 | 1.000 | 0.467 | -0.024 |
| S1 | 226 | saturation | 98.00 / 98.04 / 99.54 / 99.28 / 99.24 | +0.881 | +0.262 | +1.239 | 1.000 | 0.881 | -0.099 |
| S1 | 226 | detail | 5.10 / 5.09 / 5.33 / 5.36 / 5.36 | +0.109 | -0.021 | +0.261 | 1.000 | 0.109 | +0.003 |
| S1 | 328 | lightness | 105.12 / 105.16 / 104.50 / 101.88 / 100.86 | +0.984 | +2.621 | -3.768 | 1.000 | 0.984 | -0.097 |
| S1 | 328 | contrast | 60.51 / 60.52 / 60.98 / 60.17 / 59.91 | +0.630 | +0.803 | -0.468 | 1.000 | 0.630 | -0.009 |
| S1 | 328 | saturation | 98.30 / 98.29 / 98.97 / 98.26 / 98.10 | +0.695 | +0.712 | -0.118 | 1.000 | 0.695 | -0.098 |
| S1 | 328 | detail | 5.53 / 5.53 / 5.75 / 5.78 / 5.79 | +0.097 | -0.026 | +0.254 | 1.000 | 0.097 | -0.001 |
| S1 | 430 | lightness | 102.32 / 102.50 / 101.72 / 100.35 / 99.79 | +0.293 | +1.369 | -2.340 | 1.000 | 0.293 | +0.069 |
| S1 | 430 | contrast | 60.43 / 60.43 / 60.92 / 60.10 / 59.93 | +0.655 | +0.820 | -0.414 | 1.000 | 0.655 | -0.041 |
| S1 | 430 | saturation | 97.92 / 97.95 / 98.23 / 97.97 / 97.87 | +0.274 | +0.267 | -0.019 | 1.000 | 0.274 | -0.075 |
| S1 | 430 | detail | 5.98 / 5.99 / 6.28 / 6.30 / 6.30 | +0.139 | -0.020 | +0.317 | 1.000 | 0.139 | -0.000 |
| S1 | 532 | lightness | 100.21 / 100.25 / 100.22 / 99.27 / 98.75 | +0.462 | +0.953 | -1.218 | 1.000 | 0.462 | -0.096 |
| S1 | 532 | contrast | 59.85 / 59.85 / 60.31 / 59.70 / 59.49 | +0.530 | +0.605 | -0.255 | 1.000 | 0.530 | +0.035 |
| S1 | 532 | saturation | 97.07 / 97.09 / 97.24 / 96.96 / 96.88 | +0.216 | +0.282 | -0.163 | 1.000 | 0.216 | -0.061 |
| S1 | 532 | detail | 6.50 / 6.50 / 6.84 / 6.85 / 6.83 | +0.170 | -0.002 | +0.336 | 1.000 | 0.170 | +0.003 |
| S1 | 634 | lightness | 100.73 / 100.74 / 100.33 / 99.16 / 98.84 | +0.384 | +1.176 | -1.736 | 1.000 | 0.384 | +0.088 |
| S1 | 634 | contrast | 60.09 / 60.10 / 60.23 / 59.50 / 59.36 | +0.430 | +0.726 | -0.659 | 1.000 | 0.430 | -0.039 |
| S1 | 634 | saturation | 96.63 / 96.63 / 95.94 / 95.56 / 95.52 | -0.160 | +0.376 | -1.087 | 1.000 | 0.160 | +0.015 |
| S1 | 634 | detail | 7.20 / 7.20 / 7.58 / 7.58 / 7.57 | +0.186 | -0.009 | +0.380 | 1.000 | 0.186 | -0.002 |
| S1 | 736 | lightness | 100.81 / 100.84 / 100.79 / 98.28 / 97.55 | +1.232 | +2.510 | -2.910 | 1.000 | 1.232 | -0.085 |
| S1 | 736 | contrast | 59.28 / 59.28 / 59.10 / 57.78 / 57.79 | +0.572 | +1.320 | -1.496 | 1.000 | 0.572 | +0.005 |
| S1 | 736 | saturation | 95.39 / 95.39 / 94.88 / 93.80 / 93.48 | +0.284 | +1.082 | -1.755 | 1.000 | 0.284 | -0.099 |
| S1 | 736 | detail | 7.83 / 7.83 / 8.22 / 8.21 / 8.21 | +0.197 | +0.010 | +0.374 | 1.000 | 0.197 | +0.001 |
| S1 | 838 | lightness | 99.68 / 99.73 / 98.81 / 98.18 / 97.78 | -0.150 | +0.626 | -1.728 | 1.000 | 0.150 | -0.092 |
| S1 | 838 | contrast | 58.49 / 58.46 / 57.59 / 57.16 / 57.10 | -0.213 | +0.437 | -1.344 | 1.000 | 0.213 | +0.004 |
| S1 | 838 | saturation | 93.65 / 93.68 / 91.55 / 91.36 / 91.25 | -0.969 | +0.191 | -2.364 | 1.000 | 0.969 | -0.102 |
| S1 | 838 | detail | 8.39 / 8.39 / 8.91 / 8.93 / 8.93 | +0.254 | -0.016 | +0.537 | 1.000 | 0.254 | -0.012 |
| S1 | 940 | lightness | 98.80 / 98.72 / 98.04 / 97.63 / 97.13 | -0.133 | +0.413 | -1.380 | 1.000 | 0.133 | -0.081 |
| S1 | 940 | contrast | 57.44 / 57.43 / 56.56 / 56.19 / 56.10 | -0.254 | +0.370 | -1.292 | 1.000 | 0.254 | +0.034 |
| S1 | 940 | saturation | 90.26 / 90.23 / 88.14 / 88.06 / 87.83 | -1.008 | +0.079 | -2.304 | 1.000 | 1.008 | -0.096 |
| S1 | 940 | detail | 8.94 / 8.95 / 9.37 / 9.39 / 9.37 | +0.203 | -0.017 | +0.435 | 1.000 | 0.203 | -0.004 |

| measure | joins | mean spike | sd | sign agree | mean ratio | max ratio | control mean | control sd | control abs p95 | claimed | pass | mean fall-back | fall-back agree | mean step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lightness | 14 | +0.813 | 0.643 | 86% | 0.606 | 1.232 | -0.004 | 0.083 | 0.110 | ~+5 | yes | +1.266 | 100% | -1.158 |
| contrast | 14 | +0.560 | 0.417 | 86% | 0.627 | 1.200 | -0.007 | 0.023 | 0.040 | - | yes | +0.591 | 100% | -0.119 |
| saturation | 14 | +0.137 | 0.590 | 79% | 0.442 | 1.121 | -0.054 | 0.045 | 0.100 | - | no | +0.245 | 86% | -0.253 |
| detail | 14 | +0.176 | 0.057 | 100% | 0.176 | 0.255 | -0.003 | 0.010 | 0.024 | - | no | +0.008 | 36% | +0.326 |

**Verdict:** flash confirmed (14 joins; passes in lightness, contrast)

## Deviations from the plan

- **Per-frame records, offline maths.** The plan names records at k-1..k+3; the arm records every
  frame, because the local rate needs every frame of the segments either side. The spike, rate,
  ratio, controls and verdict are computed by `bench/seam_flash.py` from the `segment_looks`
  values (rounded to 3 decimals by `measure_segment_looks`), not by `analyze_seams` itself.
- **Ratio check on the mean.** "Ratio > 0.44 in at least one measure" is read as the mean ratio
  over the joins (max ratio is in the table too).
- **Takes.** S1 (9 joins) and N (5 joins), 14 in total, the two guide-chain takes still in the
  gallery with no retried segments; the S3 takes are left out (the broken-segment arm, with
  retries).
- **Submission.** The two jobs went in through MCP `run_workflow` with the workflow inline and
  the arm's arguments, not `bench/driver.py`: the same workflow and arguments as the arm file.
- Fall-back and step columns are added beside the plan's measures; the verdict does not use them.
- Superseded: pilot 1f37f7026a66 (10 records) and sparse-record runs d4b70cca240a / aa537842515c,
  run while the per-frame results could not be read back; not used here.
