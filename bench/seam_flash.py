"""The seam flash (#1833 stage A, #1834): is frame k+1 of a guide-chain join a
one-frame spike?

On an H3 guide chain every later segment drops its 22 guide frames, so at a
join frame k is the earlier segment's last frame and k+1 (the later shot's
`start_frame`) is the later segment's frame 22. The claim measured here:
frame k+1 alone is lifted about 5 levels and k+2 falls back.

`arm` writes bench/arms/seam-flash.json: one arm per take in TAKES, running
bench/workflows/seam-flash.json (analyze_seams, CPU only) with one one-frame
shot record per frame of the take, so each record's `segment_looks` entry is
that one frame's look (`first` == `last`, rounded to 3 decimals). That is a
superset of the k-1..k+3 records the plan names: the local rate below needs
every frame of the segments either side.

`record SEAMS.json[:TAKE] ...` reads those results and prints the record's
tables. Per join and measure:

  spike  v(k+1) - mean(v(k), v(k+2)), raw 0-255 levels
  rate   max(LOOK_RATE_FLOOR, _look_rate of the segment before the join, and
         of the segment after) - the denominator measure_seam_look's
         look_ratio uses, from the same functions
  ratio  |spike| / rate

beside two readings the verdict does not use - fall-back v(k+1) - v(k+2)
(a flash falls back, a step does not; a clean step scores a spike of half
its height) and step mean(v(k+2), v(k+3)) - mean(v(k-1), v(k)) - and the
same spike at a control window centred 60 frames before the join
(k' = k - 60, inside the earlier segment, no join). The verdict per measure
is a pass only when the mean spike's size exceeds the control spikes' 95th
percentile (of |spike|), its sign agrees at >= 80% of the joins, and the
mean ratio is > 0.44; the flash is confirmed when any measure passes. Under
10 joins measured the verdict is "not enough to tell".

usage: python bench/seam_flash.py arm
       python bench/seam_flash.py record seams-a.json:A seams-b.json:B [--json]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dw.tasks.image_ops import LOOK_MEASURES, LOOK_RATE_FLOOR, _look_rate  # noqa: E402

CONTROL_OFFSET = 60
MIN_JOINS = 10
SIGN_AGREEMENT = 0.8
RATIO_BAR = 0.44
CONTROL_PERCENTILE = 95
CLAIMED_LIFT = 5.0

# Takes on lem still in the gallery (checked 2026-11-28). `joins` are the
# later shots' start_frame (k+1); `frames` the take's frame count.
TAKES = {
    "S1": {
        "job": "25dd49a20bfd",
        "scene": "s1-static",
        "workspace": "bench",
        "video": "output:s1-static/20261107-142307-1730300e/final/BenchS1Static-chained_keyframe_to_video_audio.0-0.0.mp4",
        "frames": 1042,
        "joins": [124, 226, 328, 430, 532, 634, 736, 838, 940],
        "about": "S1 static guide chain, 10 segments, check true retries 0 (#1205 chk-s1-fp)",
    },
    "N": {
        "job": "aed61997052a",
        "scene": "s6-narration",
        "workspace": "bench",
        "video": "output:bench/seam-restore-control/20261114-181113-99c25c22/final/SeamRestoreControl-take.22-0.0.mp4",
        "frames": 1042,
        "joins": [192, 362, 532, 702, 872],
        "about": "narrated take, seam-restore control arm, seed 1 (#1351)",
    },
}


def frame_shots(frames):
    """One record per frame, start_frame only: measure_segment_looks ends each
    at the next one's start, so each is one frame long."""
    return [{"start_frame": index} for index in range(frames)]


def build_arms():
    return [
        {
            "name": f"seam-flash-{key.lower()}",
            "scene": take["scene"],
            "workflow": "seam-flash.json",
            "arguments": {"video": take["video"], "shots": frame_shots(take["frames"])},
            "seed": 0,
        }
        for key, take in TAKES.items()
    ]


def frame_looks(result):
    """(frames, 4) float array of per-frame looks from analyze_seams' result
    over one-frame shot records, in LOOK_MEASURES order (NaN where a frame
    has no record)."""
    entries = result["segment_looks"]
    looks = np.full((len(entries), len(LOOK_MEASURES)), np.nan)
    for index, entry in enumerate(entries):
        look = entry.get("first")
        if entry.get("between_frames") is not None:
            index = entry["between_frames"][0]
        if look is not None:
            looks[index] = [look[m] for m in LOOK_MEASURES]
    return looks


def spike(column, k):
    """v(k+1) - mean(v(k), v(k+2))."""
    return float(column[k + 1] - (column[k] + column[k + 2]) / 2.0)


def join_rows(looks, joins):
    """One dict per join and measure: spike, rate, ratio, control spike.

    The rate is measure_seam_look's look_ratio denominator, from the same
    functions: max(LOOK_RATE_FLOOR, _look_rate of the segment before the
    join, _look_rate of the segment after). The control spike is the same
    spike at k - CONTROL_OFFSET, None when that falls outside the segment
    before the join."""
    rows = []
    bounds = [0] + list(joins) + [looks.shape[0]]
    for position, start in enumerate(joins):
        k = start - 1
        before = looks[bounds[position] : start]
        after = looks[start : bounds[position + 2]]
        control_k = k - CONTROL_OFFSET
        for column, measure in enumerate(LOOK_MEASURES):
            rates = [_look_rate(before[:, column]), _look_rate(after[:, column])]
            rate = max([LOOK_RATE_FLOOR] + [r for r in rates if r is not None])
            value = spike(looks[:, column], k)
            control = (
                spike(looks[:, column], control_k)
                if control_k >= bounds[position]
                else None
            )
            rows.append(
                {
                    "join": start,
                    "measure": measure,
                    "window": [float(looks[i, column]) for i in range(k - 1, k + 4)],
                    "spike": value,
                    "fallback": float(looks[k + 1, column] - looks[k + 2, column]),
                    "step": float(
                        (looks[k + 2, column] + looks[k + 3, column]) / 2.0
                        - (looks[k - 1, column] + looks[k, column]) / 2.0
                    ),
                    "rate": rate,
                    "ratio": abs(value) / rate,
                    "control_k": control_k,
                    "control_spike": control,
                }
            )
    return rows


def summarize(rows):
    """Per measure: the stats and verdict the plan names."""
    joins = len({(r.get("take"), r["join"]) for r in rows})
    out = {}
    for measure in LOOK_MEASURES:
        mine = [r for r in rows if r["measure"] == measure]
        spikes = np.array([r["spike"] for r in mine])
        ratios = np.array([r["ratio"] for r in mine])
        controls = np.array(
            [r["control_spike"] for r in mine if r["control_spike"] is not None]
        )
        mean = float(spikes.mean())
        sign = np.sign(mean) or 1.0
        agree = float(np.mean(np.sign(spikes) == sign))
        p95 = float(np.percentile(np.abs(controls), CONTROL_PERCENTILE))
        checks = {
            "above_control_p95": abs(mean) > p95,
            "sign_agrees": agree >= SIGN_AGREEMENT,
            "ratio_above_bar": float(ratios.mean()) > RATIO_BAR,
        }
        out[measure] = {
            "joins": len(mine),
            "spike_mean": mean,
            "spike_sd": float(spikes.std(ddof=1)) if len(spikes) > 1 else 0.0,
            "sign_agreement": agree,
            "ratio_mean": float(ratios.mean()),
            "fallback_mean": float(np.mean([r["fallback"] for r in mine])),
            "fallback_agreement": float(
                np.mean([np.sign(r["fallback"]) == sign for r in mine])
            ),
            "step_mean": float(np.mean([r["step"] for r in mine])),
            "ratio_max": float(ratios.max()),
            "control_n": int(controls.size),
            "control_mean": float(controls.mean()),
            "control_sd": float(controls.std(ddof=1)) if controls.size > 1 else 0.0,
            "control_abs_p95": p95,
            "checks": checks,
            "pass": all(checks.values()),
        }
    if joins < MIN_JOINS:
        verdict = f"not enough to tell ({joins} joins measured, under {MIN_JOINS})"
    elif any(s["pass"] for s in out.values()):
        passing = ", ".join(m for m, s in out.items() if s["pass"])
        verdict = f"flash confirmed ({joins} joins; passes in {passing})"
    else:
        verdict = f"flash not confirmed ({joins} joins; no measure passes all three)"
    return {"joins": joins, "measures": out, "verdict": verdict}


def markdown(rows, summary):
    lines = [
        "| take | join (k+1) | measure | v(k-1..k+3) | spike | fall-back | step | rate | ratio | control spike |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        window = " / ".join(f"{v:.2f}" for v in r["window"])
        control = "-" if r["control_spike"] is None else f"{r['control_spike']:+.3f}"
        lines.append(
            f"| {r['take']} | {r['join']} | {r['measure']} | {window} | "
            f"{r['spike']:+.3f} | {r['fallback']:+.3f} | {r['step']:+.3f} | {r['rate']:.3f} | {r['ratio']:.3f} | {control} |"
        )
    lines += [
        "",
        "| measure | joins | mean spike | sd | sign agree | mean ratio | max ratio |"
        " control mean | control sd | control abs p95 | claimed | pass |"
        " mean fall-back | fall-back agree | mean step |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for measure, s in summary["measures"].items():
        claimed = f"~+{CLAIMED_LIFT:.0f}" if measure == "lightness" else "-"
        lines.append(
            f"| {measure} | {s['joins']} | {s['spike_mean']:+.3f} | {s['spike_sd']:.3f} | "
            f"{s['sign_agreement']:.0%} | {s['ratio_mean']:.3f} | {s['ratio_max']:.3f} | "
            f"{s['control_mean']:+.3f} | {s['control_sd']:.3f} | {s['control_abs_p95']:.3f} | "
            f"{claimed} | {'yes' if s['pass'] else 'no'} | "
            f"{s['fallback_mean']:+.3f} | {s['fallback_agreement']:.0%} | {s['step_mean']:+.3f} |"
        )
    lines += ["", f"**Verdict:** {summary['verdict']}"]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("arm")
    rec = sub.add_parser("record")
    rec.add_argument("results", nargs="+", help="SEAMS.json:TAKE (TAKE a key of TAKES)")
    rec.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "arm":
        path = Path(__file__).resolve().parent / "arms" / "seam-flash.json"
        path.write_text(json.dumps(build_arms(), indent=1) + "\n")
        print(path)
        return 0
    rows = []
    for spec in args.results:
        file, _, key = spec.rpartition(":")
        looks = frame_looks(json.loads(Path(file).read_text()))
        for row in join_rows(looks, TAKES[key]["joins"]):
            row["take"] = key
            rows.append(row)
    summary = summarize(rows)
    if args.json:
        print(json.dumps({"rows": rows, "summary": summary}, indent=1))
    else:
        print(markdown(rows, summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
