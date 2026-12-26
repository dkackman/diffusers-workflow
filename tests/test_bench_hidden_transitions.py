"""bench/hidden_transitions.py (#2240): each kind's measure on synthetic frames
- it fires on its own join at the right frame, and on neither a moving picture
nor the other kinds' joins - and the gate's counting."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

import hidden_transitions as ht  # noqa: E402

FRAMES, FIRST, LENGTH = 72, 26, 16


def _picture(seed):
    """A 192x120 field of soft blobs with fine grain: a scene with structure at
    the thumbnail's own scale."""
    import cv2

    rng = np.random.default_rng(seed)
    coarse = cv2.resize(rng.uniform(0, 255, (8, 13, 3)).astype(np.float32), (192, 120))
    fine = cv2.resize(rng.uniform(-70, 70, (40, 64, 3)).astype(np.float32), (192, 120))
    return np.clip(coarse + fine, 0, 255)


def _shot(seed, count=FRAMES):
    """A slow pan over one picture, 160x90."""
    picture = _picture(seed)
    return [picture[10:100, i // 3 : i // 3 + 160] for i in range(count)]


def _join(mix):
    """Two shots joined over LENGTH frames by `mix(a, b, t)`, 0 < t < 1."""
    a, b = _shot(1), _shot(2)
    out = []
    for i in range(FRAMES):
        t = np.clip((i - FIRST + 1) / (LENGTH + 1), 0, 1)
        out.append(mix(a[i], b[i], t).astype(np.uint8))
    return out


def _dissolve(a, b, t):
    return a * (1 - t) + b * t


def _wipe(a, b, t):
    edge = int(round(t * a.shape[1]))
    return np.concatenate([b[:, :edge], a[:, edge:]], axis=1)


def _cut(a, b, t):
    return a if t < 0.5 else b


def _still_shot():
    return [f.astype(np.uint8) for f in _shot(1)]


def _fired(frames):
    measured = ht.measure_frames(frames)
    return {kind: ht.reported(measured, kind) for kind in ht.KINDS}


@pytest.mark.parametrize(
    "mix, kind", [(_cut, "hard jump"), (_dissolve, "dissolve"), (_wipe, "wipe")]
)
def test_a_join_fires_its_own_measure_only_and_at_its_frame(mix, kind):
    fired = _fired(_join(mix))

    assert [k for k in ht.KINDS if fired[k]] == [kind]
    assert all(FIRST <= frame < FIRST + LENGTH for frame in fired[kind])


def test_a_moving_picture_and_a_light_change_fire_nothing():
    pan = _still_shot()
    dimming = [(f * (1 - 0.5 * i / FRAMES)).astype(np.uint8) for i, f in enumerate(pan)]

    assert not any(_fired(pan).values())
    assert not any(_fired(dimming).values())


def test_a_clip_shorter_than_every_window_measures():
    assert not any(_fired(_still_shot()[:5]).values())


def test_a_cell_that_moved_a_little_costs_nothing_and_another_picture_does():
    x = ht.thumbnails(_shot(1, 1))[0]
    thumbs = np.stack([x, np.roll(x, 2, axis=1), ht.thumbnails(_shot(2, 1))[0]])
    moved, other = ht.cell_costs(thumbs, [(0, 1), (0, 2)])

    assert np.median(moved) < 0.5
    assert np.median(other) > 20


def _clip(ident, label, span=None, frames=(), **flags):
    events = [{"frame": f, "score": 0.9, "fires": True} for f in frames]
    measured = {"hard jump": [], "dissolve": events, "wipe": []}
    return {"id": ident, "label": label, "range": span, "measured": measured, **flags}


def _verdict(hits, examples, false, clean, rex=False):
    clips = [
        _clip(f"d{i}", "dissolve", [20, 30], [33] if i < hits else [34])
        for i in range(examples)
    ]
    clips += [
        _clip(f"c{i}", "clean", None, [5] if i < false else [], rex_fight=rex)
        for i in range(clean)
    ]
    clips.append(_clip("u", "unsure", [1, 9], [5]))
    return ht.gate(clips, "dissolve")["verdict"]


def test_the_gate_counts_as_the_plan_says():
    assert _verdict(4, 5, 3, 100) == "passes"  # 80% found, 3% false
    assert _verdict(3, 5, 0, 100) == "fails"
    assert _verdict(5, 5, 4, 100) == "fails"
    assert _verdict(5, 5, 1, 100, rex=True) == "fails"
    assert _verdict(4, 4, 0, 100) == "too few"


def test_a_clip_with_two_ranges_is_found_in_either():
    assert ht.found(_clip("t", "dissolve", [[10, 20], [60, 70]], [65]), "dissolve")
    assert not ht.found(_clip("t", "dissolve", [[10, 20], [60, 70]], [40]), "dissolve")


def test_the_committed_labels_are_readable_by_the_gate():
    labels = json.loads(
        (ROOT / "bench/records/hidden-transitions-labels.json").read_text()
    )

    assert len({c["id"] for c in labels}) == len(labels)
    assert {c["label"] for c in labels} <= {*ht.KINDS, "clean", "unsure", "dropped"}
    for clip in labels:
        for low, high in ht.ranges(clip):
            assert 0 <= low <= high < clip["frames"]
        assert bool(ht.ranges(clip)) or clip["label"] in ("clean", "dropped")
    assert sum(bool(c.get("top_up")) for c in labels) <= 10
