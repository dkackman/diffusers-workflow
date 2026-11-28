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

and the same spike at a control window centred 60 frames before the join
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
from dw.tasks.image_ops import (  # noqa: E402
    LOOK_MEASURES,
    LOOK_RATE_FLOOR,
    LOOK_WINDOW,
    TYPICAL_DELTA_PERCENTILE,
)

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
        "workspace": "bench",
        "video": "output:s1-static/20261107-142307-1730300e/final/BenchS1Static-chained_keyframe_to_video_audio.0-0.0.mp4",
        "frames": 1042,
        "joins": [124, 226, 328, 430, 532, 634, 736, 838, 940],
        "about": "S1 static guide chain, 10 segments, check true retries 0 (#1205 chk-s1-fp)",
    },
    "N": {
        "job": "aed61997052a",
        "workspace": "bench",
        "video": "output:bench/seam-restore-control/20261114-181113-99c25c22/final/SeamRestoreControl-take.22-0.0.mp4",
        "frames": 1042,
        "joins": [192, 362, 532, 702, 872],
        "about": "narrated take, seam-restore control arm, seed 1 (#1351)",
    },
}


RATE_STRIDE = 2 * LOOK_WINDOW
RATE_RECORDS = 4


def take_shots(take):
    """The shot records one take is measured by, as {start_frame} dicts.

    Per join (s = the later shot's start_frame, k = s - 1):
      - one-frame records at k-1..k+3, the spike window;
      - one-frame records at k'-1..k'+3, k' = k - CONTROL_OFFSET, the control;
      - RATE_RECORDS records of RATE_STRIDE frames either side of the join
        (before: ending at k-1; after: from k+4), for the local rate.
    measure_segment_looks ends each record at the next one's start, so a
    one-frame record's `first` is that frame's look, and an 8-frame record's
    `first`/`last` are the means of its first and last LOOK_WINDOW frames
    (shorter than two seconds, it splits in half), whose difference is one
    of the 4-frame-mean steps `_look_rate` takes the percentile of.
    """
    starts = {0}
    for s in take["joins"]:
        k = s - 1
        starts.update(range(k - 1, k + 5))
        c = k - CONTROL_OFFSET
        starts.update(range(c - 1, c + 5))
        before = k - 1 - RATE_STRIDE * RATE_RECORDS
        starts.update(before + RATE_STRIDE * i for i in range(RATE_RECORDS))
        starts.update(k + 4 + RATE_STRIDE * i for i in range(RATE_RECORDS + 1))
    return [{"start_frame": f} for f in sorted(x for x in starts if 0 <= x < take["frames"])]


def build_arms():
    return [
        {
            "name": f"seam-flash-{key.lower()}",
            "scene": "seam-flash",
            "workflow": "seam-flash.json",
            "arguments": {"video": take["video"], "shots": take_shots(take)},
            "seed": 0,
        }
        for key, take in TAKES.items()
    ]


def record_looks(result):
    """{begin frame: (count, first, last)} from analyze_seams' segment_looks,
    first and last as arrays in LOOK_MEASURES order."""
    out = {}
    for entry in result["segment_looks"]:
        if entry.get("between_frames") is None or entry.get("first") is None:
            continue
        begin, end = entry["between_frames"]
        out[begin] = (
            end - begin + 1,
            np.array([entry["first"][m] for m in LOOK_MEASURES], dtype=float),
            np.array([entry["last"][m] for m in LOOK_MEASURES], dtype=float),
        )
    return out


def spike(values, k):
    """v(k+1) - mean(v(k), v(k+2)), from a {frame: value} lookup."""
    return float(values[k + 1] - (values[k] + values[k + 2]) / 2.0)


def sampled_rate(steps):
    """TYPICAL_DELTA_PERCENTILE of |4-frame-mean steps| - _look_rate's
    statistic over the steps sampled every RATE_STRIDE frames - or None."""
    if not steps:
        return None
    return float(np.percentile(np.abs(steps), TYPICAL_DELTA_PERCENTILE))


def join_rows(records, joins):
    """One dict per join and measure: spike, rate, ratio, control spike."""
    frame = {b: r[1] for b, r in records.items() if r[0] == 1}
    rows = []
    for start in joins:
        k = start - 1
        c = k - CONTROL_OFFSET
        before_begin = k - 1 - RATE_STRIDE * RATE_RECORDS
        before = [before_begin + RATE_STRIDE * i for i in range(RATE_RECORDS)]
        after = [k + 4 + RATE_STRIDE * i for i in range(RATE_RECORDS)]
        for column, measure in enumerate(LOOK_MEASURES):
            values = {f: v[column] for f, v in frame.items()}
            rates = []
            for side in (before, after):
                steps = [
                    records[b][2][column] - records[b][1][column]
                    for b in side
                    if b in records and records[b][0] == RATE_STRIDE
                ]
                rates.append(sampled_rate(steps))
            rate = max([LOOK_RATE_FLOOR] + [r for r in rates if r is not None])
            value = spike(values, k)
            control = (
                spike(values, c)
                if all(f in values for f in (c, c + 1, c + 2))
                else None
            )
            rows.append(
                {
                    "join": start,
                    "measure": measure,
                    "window": [float(values[i]) for i in range(k - 1, k + 4)],
                    "spike": value,
                    "rate": rate,
                    "rate_before": rates[0],
                    "rate_after": rates[1],
                    "ratio": abs(value) / rate,
                    "control_k": c,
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
        "| take | join (k+1) | measure | v(k-1..k+3) | spike | rate | ratio | control spike |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        window = " / ".join(f"{v:.2f}" for v in r["window"])
        control = "-" if r["control_spike"] is None else f"{r['control_spike']:+.3f}"
        lines.append(
            f"| {r['take']} | {r['join']} | {r['measure']} | {window} | "
            f"{r['spike']:+.3f} | {r['rate']:.3f} | {r['ratio']:.3f} | {control} |"
        )
    lines += [
        "",
        "| measure | joins | mean spike | sd | sign agree | mean ratio | max ratio |"
        " control mean | control sd | control abs p95 | claimed | pass |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for measure, s in summary["measures"].items():
        claimed = f"~+{CLAIMED_LIFT:.0f}" if measure == "lightness" else "-"
        lines.append(
            f"| {measure} | {s['joins']} | {s['spike_mean']:+.3f} | {s['spike_sd']:.3f} | "
            f"{s['sign_agreement']:.0%} | {s['ratio_mean']:.3f} | {s['ratio_max']:.3f} | "
            f"{s['control_mean']:+.3f} | {s['control_sd']:.3f} | {s['control_abs_p95']:.3f} | "
            f"{claimed} | {'yes' if s['pass'] else 'no'} |"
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
        records = record_looks(json.loads(Path(file).read_text()))
        for row in join_rows(records, TAKES[key]["joins"]):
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
