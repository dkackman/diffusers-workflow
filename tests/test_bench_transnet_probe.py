"""bench/transnet_probe.py (#2285), with a fake network: the windows and their
padding, one score per frame, a run's reported frame, the control's joins, the
counting, and a file with the wrong checksum refused."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

import transnet_probe as tp  # noqa: E402

LABELS = ROOT / "bench" / "records" / "hidden-transitions-labels.json"


def _numbered(count):
    """Thumbnails whose every pixel is the frame's own number."""
    return np.stack([np.full((27, 48, 3), i, np.uint8) for i in range(count)])


def _echo(window):
    """A fake network: a frame's score is its pixel value, and minus that."""
    assert window.shape == (100, 27, 48, 3) and window.dtype == np.float32
    return window[:, 0, 0, 0], -window[:, 0, 0, 0]


@pytest.mark.parametrize(
    "count,expected,after",
    [(1, 1, 74), (49, 1, 26), (50, 1, 25), (100, 2, 25), (121, 3, 54)],
)
def test_windows_cover_a_clip_padded_with_its_end_frames(count, expected, after):
    got = tp.windows(_numbered(count))
    assert len(got) == expected
    assert all(w.shape == (100, 27, 48, 3) for w in got)
    first, last = got[0][:, 0, 0, 0], got[-1][:, 0, 0, 0]
    assert (first[:25] == 0).all() and first[25] == 0
    assert (last[-after:] == count - 1).all()
    # a one-frame clip is its own padding on both sides
    assert (last == count - 1).sum() == (100 if count == 1 else after + 1)
    if len(got) > 1:
        assert (got[0][50:] == got[1][:50]).all()


@pytest.mark.parametrize("count", [1, 49, 50, 100, 121])
def test_one_score_per_frame_in_order(count):
    got = tp.scores(_echo, _numbered(count))
    assert got["centre"].tolist() == list(range(count))
    assert got["every"].tolist() == [-i for i in range(count)]


def test_a_clip_with_no_frames_is_an_error():
    with pytest.raises(ValueError, match="no frames"):
        tp.scores(_echo, _numbered(1)[:0])


def test_a_run_is_reported_at_its_highest_frame():
    values = np.array([0.9, 0.1, 0.5, 0.6, 0.8, 0.7, 0.2, 0.51])
    assert tp.runs(values) == [
        {"frame": 0, "score": 0.9, "first": 0, "last": 0},
        {"frame": 4, "score": 0.8, "first": 3, "last": 5},
        {"frame": 7, "score": 0.51, "first": 7, "last": 7},
    ]
    assert tp.runs(np.full(5, 0.5)) == []


def test_the_highest_score_near_a_range_is_kept():
    values = np.zeros(40)
    values[[10, 30]] = 0.4, 0.9
    kept = tp.reduce_scores({"centre": values}, [[13, 20]])["centre"]
    assert (kept["highest"], kept["at"], kept["in_range"]) == (0.9, 30, 0.4)


def test_the_wrong_checksum_is_refused(tmp_path):
    path = tmp_path / "transnetv2.onnx"
    path.write_bytes(b"not the pinned file")
    with pytest.raises(ValueError, match="SHA-256"):
        tp.load_network(path)


def test_control_joins_are_from_different_workflows():
    plan = tp.control_plan(json.loads(LABELS.read_text()))
    assert [p["kind"] for p in plan].count("cut") == 10 and len(plan) == 20
    assert len({p[side] for p in plan for side in "ab"}) == 40
    assert len({tp.workflow_folder(q) for p in plan for q in p["paths"]}) == 40


@pytest.mark.parametrize("at", [30, 66])
def test_a_join_changes_only_inside_its_range(at):
    a, b = (
        np.full((90, 27, 48, 3), 16, np.uint8),
        np.full((90, 27, 48, 3), 176, np.uint8),
    )
    cut, span = tp.join("cut", a, b, at)
    assert span == [at - 1, at]
    assert (cut[:at] == 16).all() and (cut[at:] == 176).all()
    mixed, span = tp.join("dissolve", a, b, at)
    assert span == [at, at + 14] and len(mixed) == 110
    levels = mixed[:, 0, 0, 0].astype(int)
    assert (levels[:at] == 16).all() and (levels[at + 15 :] == 176).all()
    assert (np.diff(levels[at - 1 : at + 16]) == 10).all()


def _clip(name, label, frames, span=None, rex=False):
    run = [{"frame": f, "score": 0.9, "first": f, "last": f} for f in frames]
    side = {"runs": run, "highest": 0.9, "at": 0, "in_range": None}
    measured = {"centre": side, "every": side, "frames": 100}
    clip = {"id": name, "label": label, "rex_fight": rex, "frames": 100}
    return {
        **clip,
        "range": span,
        "measured": {**measured, "cpu_read": 1, "cpu_network": 1},
    }


def test_the_gate_counts_the_networks_runs():
    clips = [_clip(f"D{i}", "dissolve", [33], [20, 30]) for i in range(4)]
    clips += [_clip("D4", "dissolve", [34], [20, 30])]
    clips += [_clip(f"C{i}", "clean", []) for i in range(40)]
    as_dissolve = [tp.as_kinds(c, "centre") for c in clips]
    counted = tp.gate(as_dissolve, "dissolve")
    assert (len(counted["found"]), counted["missed"]) == (4, ["D4"])
    assert counted["verdict"] == "passes"
    assert [tp.outcome(c) for c in clips[3:6]] == ["found", "missed", "quiet"]
    clips.append(_clip("C40", "clean", [5], rex=True))
    counted = tp.gate([tp.as_kinds(c, "centre") for c in clips], "dissolve")
    assert counted["false_rex_fight"] == ["C40"] and counted["verdict"] == "fails"


def _control(misses=0):
    out = []
    for i in range(20):
        item = _clip(f"J{i}", "", [5 if i % 2 and i < 2 * misses else 31], [30, 31])
        out.append({**item, "kind": ("cut", "dissolve")[i % 2], "a": "A", "b": "B"})
    return out


def test_a_failed_control_gives_no_verdict(tmp_path, capsys):
    assert tp.control_passes(_control(2)) and not tp.control_passes(_control(3))
    path = tmp_path / "out.json"
    path.write_text(json.dumps({"control": _control(3)}))
    tp.report(path, LABELS, LABELS)
    text = capsys.readouterr().out
    assert "Conversion not trusted" in text and "verdict |" not in text


def test_the_report_names_a_clip_it_could_not_read(tmp_path, capsys):
    broken = {**_clip("K02", "wipe", [], [3, 9]), "measured": {"error": "OSError: x"}}
    clips = [_clip("K01", "wipe", [5], [3, 9]), broken]
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps(clips + [_clip("K03", "clean", [])]))
    path, baseline = tmp_path / "out.json", tmp_path / "baseline.json"
    path.write_text(json.dumps({"control": _control(), "clips": clips}))
    baseline.write_text("[]")
    tp.report(path, labels, baseline)
    text = capsys.readouterr().out
    assert "Not read, left out of every count: K02" in text
    assert "Not scanned: K03" in text
    assert "not read: OSError: x" in text
