"""bench/seam_flash.py (#1834): the k+1 spike reader on synthetic per-frame
looks - an injected one-frame lift reads as a spike that falls back and
passes, a clean step reads as half its height and does not fall back, and
under MIN_JOINS joins the verdict is "not enough to tell"."""

import sys
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parent.parent / "bench"
sys.path.insert(0, str(BENCH))
import seam_flash as sf  # noqa: E402

FRAMES = 400
JOINS = [100, 200, 300]


def _result(looks):
    """analyze_seams' result over one-frame records, as the reader sees it."""
    return {
        "segment_looks": [
            {
                "shot": None,
                "between_frames": [i, i],
                "first": {m: float(v) for m, v in zip(sf.LOOK_MEASURES, row)},
                "last": {m: float(v) for m, v in zip(sf.LOOK_MEASURES, row)},
            }
            for i, row in enumerate(looks)
        ]
    }


def _looks(seed=0, lift=0.0, step=0.0):
    rng = np.random.default_rng(seed)
    looks = 100.0 + rng.normal(0, 0.02, size=(FRAMES, 4))
    for start in JOINS:
        looks[start, 0] += lift
        looks[start:, 3] += step
    return looks


def test_frame_shots_are_one_frame_each():
    shots = sf.frame_shots(5)
    assert [s["start_frame"] for s in shots] == [0, 1, 2, 3, 4]


def test_frame_looks_reads_each_record_by_its_frame():
    looks = _looks()
    read = sf.frame_looks(_result(looks))
    assert read.shape == (FRAMES, 4)
    np.testing.assert_allclose(read, looks)


def test_an_injected_lift_reads_as_a_spike_that_falls_back():
    rows = sf.join_rows(sf.frame_looks(_result(_looks(lift=5.0))), JOINS)
    light = [r for r in rows if r["measure"] == "lightness"]
    assert len(light) == len(JOINS)
    for r in light:
        assert abs(r["spike"] - 5.0) < 0.2
        assert abs(r["fallback"] - 5.0) < 0.2
        assert abs(r["step"]) < 0.2
        assert r["rate"] == sf.LOOK_RATE_FLOOR
        assert r["control_k"] == r["join"] - 1 - sf.CONTROL_OFFSET
        assert abs(r["control_spike"]) < 0.2


def test_a_clean_step_reads_as_half_a_spike_and_no_fall_back():
    rows = sf.join_rows(sf.frame_looks(_result(_looks(step=2.0))), JOINS)
    for r in (r for r in rows if r["measure"] == "detail"):
        assert abs(r["spike"] - 1.0) < 0.2
        assert abs(r["fallback"]) < 0.2
        assert abs(r["step"] - 2.0) < 0.2


def test_the_verdict_needs_min_joins():
    rows = []
    for take in range(4):  # 4 takes x 3 joins = 12 >= MIN_JOINS
        looks = _looks(seed=take, lift=5.0)
        for row in sf.join_rows(sf.frame_looks(_result(looks)), JOINS):
            row["take"] = take
            rows.append(row)
    summary = sf.summarize(rows)
    assert summary["joins"] == 12
    assert summary["measures"]["lightness"]["pass"]
    assert not summary["measures"]["contrast"]["pass"]
    assert summary["verdict"].startswith("flash confirmed")
    few = [r for r in rows if r["take"] == 0]
    assert sf.summarize(few)["verdict"].startswith("not enough to tell")


def test_no_lift_is_not_confirmed():
    rows = []
    for take in range(4):
        for row in sf.join_rows(sf.frame_looks(_result(_looks(seed=take))), JOINS):
            row["take"] = take
            rows.append(row)
    assert sf.summarize(rows)["verdict"].startswith("flash not confirmed")


def test_the_arm_file_matches_the_takes():
    import json

    arms = json.loads((BENCH / "arms" / "seam-flash.json").read_text())
    assert arms == sf.build_arms()
    for arm, take in zip(arms, sf.TAKES.values()):
        assert len(arm["arguments"]["shots"]) == take["frames"]
