"""The reference-leak probe's scorer (bench/reference_leak.py, #1944): a pasted
reference scores above an unrelated frame, the box fit finds a reference at a
smaller box, and the readings and synthetic leaks find what was put in."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))

import reference_leak as rl  # noqa: E402

RNG = np.random.default_rng(1944)
W, H = rl.WORK_W, rl.WORK_H


def _picture(height=160, width=120):
    """A structured grey picture: smooth blobs, so resizing keeps it."""
    y, x = np.mgrid[0:height, 0:width] / max(height, width)
    out = np.zeros((height, width), dtype=np.float32)
    for _ in range(6):
        cy, cx, s = RNG.uniform(0, 1, 3)
        out += 255 * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (0.02 + 0.05 * s))
    return np.clip(out / out.max() * 255, 0, 255)


def _scene(n=48):
    """n frames of a slowly panning unrelated picture with a little noise."""
    base = rl._resize(_picture(80, 200), 2 * W, H)
    frames = [base[:, i * W // n : i * W // n + W] for i in range(n)]
    return np.stack(frames) + RNG.normal(0, 2, (n, H, W)).astype(np.float32)


def test_pasted_reference_scores_above_an_unrelated_frame():
    reference = _picture()
    fitted = rl.fits_for(reference)
    scene = _scene(4)
    pasted = rl.paste_of(reference)
    curve, _ = rl.score_curve(np.concatenate([scene, pasted[None]]), fitted)
    assert curve[-1] > 0.8
    assert curve[-1] > curve[:-1].max() + 0.3


def test_box_fit_finds_a_reference_at_a_smaller_box():
    reference = _picture()
    fitted = rl.fits_for(reference)
    names = [name for name, *_ in fitted]
    frame = _scene(1)[0].copy()
    _, template, y0, x0 = fitted[names.index("upper-0.5")]
    h, w = template.shape
    frame[y0 : y0 + h, x0 : x0 + w] = template
    curve, best = rl.score_curve(frame[None], fitted)
    assert names[best[0]] == "upper-0.5"
    assert curve[0] > 0.99
    # without the small box no fit sees it
    others = [f for f in fitted if f[0] != "upper-0.5"]
    without, _ = rl.score_curve(frame[None], others)
    assert without[0] < curve[0] - 0.3


def test_flat_frame_scores_zero_not_nan():
    fitted = rl.fits_for(_picture())
    curve, _ = rl.score_curve(np.full((2, H, W), 128.0), fitted)
    assert np.all(curve == 0)


@pytest.mark.parametrize("place", rl.PLACES)
@pytest.mark.parametrize("shape", rl.SHAPES)
def test_synthetic_leaks_land_where_they_are_put(shape, place):
    n, fps = 120, 24.0
    alpha, first, last = rl.event_alpha(shape, place, n, fps)
    assert alpha.max() == pytest.approx(1.0, abs=0.05)
    assert alpha[:first].sum() == 0 and alpha[last + 1 :].sum() == 0
    expected = {"cut": round(rl.CUT_S * fps), "flash": rl.FLASH_FRAMES}.get(
        shape, round(rl.MORPH_S * fps)
    )
    assert last - first + 1 == expected


def test_readings_find_a_tail_cut_and_a_clean_take_stays_low():
    reference = _picture()
    fitted = [rl.fits_for(reference)]
    scene = _scene(120)
    _, clean = rl.score_take(scene, fitted, 24.0)
    found = rl.synthetic(scene, [reference], fitted, 24.0)
    cut = found["cut/tail"]["readings"]
    for reading in ("tail", "whole"):
        assert cut[reading]["value"] > clean[reading]["value"] + 0.3
        assert cut[reading]["hit"]
    opening = found["morph/opening"]["readings"]["opening"]
    assert opening["value"] > clean["opening"]["value"] + 0.2


def test_separation():
    assert rl.separation([0.6, 0.7], [0.1, 0.3]) == (0.45, 0.3)
    assert rl.separation([0.2, 0.7], [0.1, 0.3]) == (None, -0.1)
    assert rl.separation([], [0.1]) == (None, None)


def _ws(tmp_path):
    """A workspace root with one for_each Ref2VA run: an asset reference in the
    shared library and a from_previous_result one."""
    root = tmp_path / "root"
    (root / "common" / "assets" / "cast").mkdir(parents=True)
    from PIL import Image

    Image.fromarray(_picture().astype(np.uint8)).save(
        root / "common/assets/cast/face.png"
    )
    run = root / "outputs" / "templates" / "short" / "20261213-000000-abcd"
    (run / "intermediate").mkdir(parents=True)
    Image.fromarray(_picture().astype(np.uint8)).save(run / "intermediate/char.png")
    (run / "intermediate" / "Short-shot@a.0-0.0.mp4").write_bytes(b"")
    ref = "diffusers.modular_pipelines.minimax_h3.MiniMaxH3ImageReference"
    workflow = {
        "id": "short",
        "variables": {"shots": [], "ref_type": ref},
        "steps": [
            {
                "name": "char",
                "pipeline": {"from_pretrained_arguments": {"model_name": "x"}},
            },
            {
                "name": "shot",
                "for_each": "variable:shots",
                "pipeline": {
                    "from_pretrained_arguments": {"model_name": rl.H3_MODEL},
                    "arguments": {"references": "item:references"},
                },
            },
        ],
    }
    manifest = {
        "run_id": "20261213-000000-abcd",
        "arguments": {
            "shots": [
                {
                    "name": "a",
                    "references": [
                        {
                            "reference_type": "variable:ref_type",
                            "from_file": "asset:cast/face.png",
                        },
                        {"reference_type": ref, "from_previous_result": "char"},
                        {"reference_type": "other.Audio", "from_file": "asset:x.wav"},
                    ],
                }
            ]
        },
        "steps": [
            {"step": "char", "files": ["intermediate/char.png"]},
            {"step": "shot@a", "files": ["intermediate/Short-shot@a.0-0.0.mp4"]},
        ],
    }
    (run / "workflow.json").write_text(json.dumps(workflow))
    (run / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_walk_resolves_for_each_references(tmp_path):
    root = _ws(tmp_path)
    takes = rl.walk(root, ["default"])
    assert len(takes) == 1
    take = takes[0]
    assert take["step"] == "shot@a"
    assert take["unresolved"] == []
    assert [Path(p).name for p in take["reference_paths"]] == ["face.png", "char.png"]
    assert take["references"] == ["asset:cast/face.png", "previous_result:char"]


def test_scan_refuses_out_inside_the_root(tmp_path):
    root = _ws(tmp_path)
    with pytest.raises(SystemExit):
        rl.main(["scan", str(root), "--out", str(root / "x.json")])


def test_record_names_paths_relative_to_the_root():
    root = "/srv/ws"
    value = {"a": [f"{root}/x/y.mp4", "/elsewhere/z.png"], "b": {"c": f"{root}/r.png"}}
    assert rl._relative(value, root) == {
        "a": ["x/y.mp4", "/elsewhere/z.png"],
        "b": {"c": "r.png"},
    }
