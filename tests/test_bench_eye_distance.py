"""bench/eye_distance.py (#2196): the scaling, the choice of face, the gate."""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))

import cv2  # noqa: E402
import eye_distance as ed  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402


def row(x, y, w, h, right, left, nose, score=0.9):
    return [x, y, w, h, *right, *left, *nose, 0, 0, 0, 0, score]


SMALL = row(20, 40, 40, 50, (30, 60), (50, 60), (40, 70))
LARGE = row(200, 20, 120, 150, (230, 80), (290, 80), (287, 110), 0.8)


def stills(tmp_path, at, renders):
    path = tmp_path / "still.png"
    cv2.imwrite(str(path), np.zeros((200, 400, 3), np.uint8))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:10]
    faces = {name: {"at": point, "drawn": False} for name, point in at.items()}
    still = {"id": "S01", "still": "still.png", "sha": sha, "faces": faces}
    return {"stills": [{**still, "renders": renders}]}


def test_each_axis_scales_by_its_own_stretch():
    tilted = row(0, 0, 50, 60, (10, 10), (40, 50), (25, 30))
    face = ed.measure_face(tilted, (100, 100), (200, 50))
    # dx 30 -> 60, dy 40 -> 20
    assert face["eye_distance"] == pytest.approx(63.2)
    assert face["face_width"] == 100.0
    assert not face["turned"]


def test_measure_reads_the_listed_face_at_every_render_size(tmp_path):
    data = stills(
        tmp_path,
        {"left": [0.1, 0.32], "right": [0.65, 0.45], "nobody": [0.4, 0.9]},
        [{"model": "H3", "w": 400, "h": 200}, {"model": "H3", "w": 200, "h": 200}],
    )
    full = lambda rgb: [LARGE, SMALL] if rgb.shape[1] == 400 else []  # noqa: E731
    native, narrow = ed.measure(data, tmp_path, full)["stills"][0]["renders"]
    assert native["measured"]["left"] == {
        "eye_distance": 20.0,
        "face_width": 40.0,
        "score": 0.9,
        "turned": False,
    }
    assert native["measured"]["right"]["eye_distance"] == 60.0
    assert native["measured"]["right"]["turned"]
    assert narrow["measured"]["left"]["eye_distance"] == 10.0
    # a face the detector misses is never swapped for one it found
    assert native["measured"]["nobody"] is None


def test_a_face_found_only_in_a_smaller_copy_is_in_the_stills_own_pixels():
    half = [value / 2 for value in LARGE[:14]] + [0.8]
    found = ed.find_face(
        np.zeros((200, 400, 3), np.uint8),
        [0.65, 0.45],
        lambda rgb: [half] if rgb.shape[1] == 200 else [],
    )
    assert found == pytest.approx(LARGE)


def test_a_changed_still_is_refused(tmp_path):
    data = stills(tmp_path, {"only": [0.5, 0.5]}, [])
    data["stills"][0]["sha"] = "0000000000"
    with pytest.raises(ValueError, match="not the listed file"):
        ed.measure(data, tmp_path, lambda rgb: [])


def point(value, broke=False, kept=False, production="a"):
    productions = {production} if broke else set()
    base = {"broke": broke, "kept": kept, "productions": productions}
    return {**base, "eye_distance": value, "face_width": value * 2}


def test_gate_needs_five_broken_stills_from_two_productions():
    kept = [point(v, kept=True) for v in range(50, 60)]
    four = [point(20, True, production=p) for p in "aabb"]
    assert ed.gate(four + kept)["result"] == "too few"
    assert ed.gate([point(20, True)] * 5 + kept)["result"] == "too few"
    five = four + [point(90, True, production="b")]
    found = ed.gate(five + kept)
    assert found["result"] == "limit found"
    # 4 of 5 broken fall under it, and one kept still of ten may
    assert found["limits"]["eye_distance"] == (20, 51)
    small_kept = [point(v, kept=True) for v in range(10, 20)]
    assert ed.gate(five + small_kept)["result"] == "no limit"


def test_a_still_whose_takes_disagree_counts_as_broken_once():
    base = {"face": "only", "production": "a", "kept": False, "weights": "int8"}
    takes = [{**base, "grade": g} for g in ("held", "broke", "held")]
    face = {"eye_distance": 30, "face_width": 70, "score": 0.9, "turned": False}
    render = {"model": "H3", "w": 960, "h": 544, "takes": takes}
    render["measured"] = {"only": face}
    still = {"id": "S01", "sha": "aa", "faces": {"only": {"drawn": True}}}
    still["renders"] = [render]
    data = {"stills": [still]}
    (one,) = ed.still_points(data, "H3")
    assert one["broke"] and one["grades"] == {"held": 2, "broke": 1}
    assert one["eye_distance"] == 30
    lines = ed.report(data)
    assert "| S01 | only | H3 | 960x544 | 30 | 70 | 0.9 |  | 2 |  | 1 |  |" in lines
    assert "| H3 | without drawn faces | 0 | 0 | 0 | too few |  |" in lines


def test_one_picture_under_two_names_is_one_still():
    face = {"eye_distance": 30, "face_width": 70, "score": 0.9, "turned": False}
    take = {"face": "only", "production": "a", "kept": False, "weights": "int8"}
    copies = []
    for name, sha, grade in (("S01", "aa", "held"), ("S02", "aa", "broke")):
        render = {"model": "H3", "w": 960, "h": 544, "measured": {"only": face}}
        render["takes"] = [{**take, "grade": grade}]
        faces = {"only": {"drawn": False}}
        copies.append({"id": name, "sha": sha, "faces": faces, "renders": [render]})
    (one,) = ed.still_points({"stills": copies}, "H3")
    assert one["id"] == "S01/S02" and one["broke"]
    copies[1]["sha"] = "bb"
    assert len(ed.still_points({"stills": copies}, "H3")) == 2
