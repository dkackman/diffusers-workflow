"""The block-out room's layout and framing (#2089, #2260), checked without Blender."""

import importlib.util
import math
import os
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "blockout_preview", os.path.join(REPO_ROOT, "bench", "blockout", "preview.py")
)
preview = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(preview)
room = preview.room

MIDDLE = (1 + room.FRAMES) // 2
CHECKED_FRAMES = (1, MIDDLE, room.FRAMES)


@pytest.fixture(scope="module")
def views():
    """What each camera shows at each checked frame, a quarter of full size."""
    return {
        (name, frame): preview.cast(name, frame, shrink=4)
        for name in room.CAMERAS
        for frame in CHECKED_FRAMES
    }


def _pixels(view, wanted):
    index, _, solids = view
    return sum(int((index == i).sum()) for i, s in enumerate(solids) if wanted(s))


def _extent(solid):
    """The solid's bounding box in the room."""
    reach = [
        sum(abs(axis[i]) * half for axis, half in zip(solid.axes, solid.half))
        for i in range(3)
    ]
    return [(c - r, c + r) for c, r in zip(solid.centre, reach)]


def _overlap(a, b, slack=0.0):
    return all(
        low < other_high - slack and other_low < high - slack
        for (low, high), (other_low, other_high) in zip(_extent(a), _extent(b))
    )


def test_the_layout_loads_without_blender():
    assert "bpy" not in sys.modules


def test_the_clip_and_the_six_file_names():
    assert (room.WIDTH, room.HEIGHT, room.FPS, room.FRAMES) == (640, 352, 24, 141)
    assert sorted(room.output_names()) == [
        "blockout-reverse-empty.png",
        "blockout-reverse.mp4",
        "blockout-side-empty.png",
        "blockout-side.mp4",
        "blockout-wide-empty.png",
        "blockout-wide.mp4",
    ]


def test_the_standing_figure_is_real_height_and_on_the_floor():
    spans = [_extent(s)[2] for s in room.standing_figure()]
    assert min(low for low, _ in spans) == pytest.approx(0.0, abs=0.001)
    assert max(high for _, high in spans) == pytest.approx(1.80, abs=0.01)


def test_the_slide_holds_at_both_ends_and_goes_somewhere():
    start, end = room.SLIDE_FRAMES
    assert room.standing_at(1) == room.standing_at(start) == room.SLIDE_FROM
    assert room.standing_at(end) == pytest.approx(room.SLIDE_TO)
    assert room.standing_at(room.FRAMES) == pytest.approx(room.SLIDE_TO)
    assert math.dist(room.SLIDE_FROM, room.SLIDE_TO) > 1.5


def test_the_slide_passes_through_nothing():
    for frame in range(1, room.FRAMES + 1, 5):
        solids = room.scene_solids(frame)
        others = [s for s in solids if s.group != "standing" and s.name != "floor"]
        for part in (s for s in solids if s.group == "standing"):
            assert not [o.name for o in others if _overlap(part, o)], (frame, part.name)


def test_the_seated_figure_is_clear_of_the_table_and_the_sofa_back():
    solids = room.scene_solids(1)
    fixed = [s for s in solids if s.name.startswith(("table", "sofa-back"))]
    for part in (s for s in solids if s.group == "seated"):
        assert not [o.name for o in fixed if _overlap(part, o)], part.name


@pytest.mark.parametrize("name", room.CAMERAS)
def test_the_sway_moves_the_picture_two_to_five_percent(name):
    for share in room.sway(name):
        assert 0.02 <= share <= 0.05


@pytest.mark.parametrize("name", room.CAMERAS)
def test_a_camera_stays_in_the_room_and_never_sees_past_the_walls(name):
    for frame in range(1, room.FRAMES + 1, 10):
        x, y, z = room.camera_pose(name, frame)[0]
        assert room.ROOM_X[0] < x < room.ROOM_X[1]
        assert room.ROOM_Y[0] < y < room.ROOM_Y[1]
        assert z > 1.0
        # There is no ceiling, so a ray that hits nothing went over a wall.
        assert (preview.cast(name, frame, shrink=8)[0] >= 0).all()


@pytest.mark.parametrize("name", room.CAMERAS)
def test_both_heads_are_in_every_view(views, name):
    for frame in CHECKED_FRAMES:
        for group in ("seated", "standing"):
            shown = _pixels(views[name, frame], lambda s: s.name == f"{group}-head")
            assert shown > 15, (name, frame, group)


def test_only_the_reverse_camera_faces_the_door_wall():
    facing = {name: room.camera_pose(name, 1)[3] for name in room.CAMERAS}
    assert facing["reverse"][1] < -0.8
    assert facing["wide"][1] > 0.4
    assert facing["side"][0] < -0.9
    assert room.dot(facing["wide"], facing["reverse"]) < 0


def test_the_furniture_each_camera_shows(views):
    shows = {
        "wide": {"window-pane", "table-top", "sofa-back"},
        "side": {"door", "table-top", "sofa-back"},
        "reverse": {"door", "table-top", "sofa-back", "sofa-seat"},
    }
    for (name, frame), view in views.items():
        for thing in shows[name]:
            assert _pixels(view, lambda s: s.name == thing) > 40, (name, frame, thing)
    for frame in CHECKED_FRAMES:
        assert _pixels(views["wide", frame], lambda s: s.name == "door") == 0
        assert _pixels(views["reverse", frame], lambda s: "window" in s.name) == 0


def test_the_reverse_camera_sees_both_faces(views):
    """The nose blocks show, and most of each head is its front half."""
    for frame in CHECKED_FRAMES:
        index, normals, solids = views["reverse", frame]
        facing = {"seated": room.SEATED_FACING, "standing": room.SLIDE_HEADING}
        for group, degrees in facing.items():
            names = [s.name for s in solids]
            assert (index == names.index(f"{group}-nose")).any(), (frame, group)
            head = index == names.index(f"{group}-head")
            front = np.array(room.turn((1.0, 0.0, 0.0), degrees))
            assert (normals[head] @ front > 0).mean() > 0.7, (frame, group)


def test_the_empty_room_has_no_figure():
    groups = {s.group for s in room.scene_solids(1, figures=False)}
    assert groups == {"room"}


def test_the_figures_are_plain_and_told_apart():
    assert room.SEATED_GREY - room.STANDING_GREY > 0.4
