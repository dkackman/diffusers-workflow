"""The H3 frame-anchored templates quote a price at the family canvas (#1110)."""

import json
from pathlib import Path

import pytest

from dw.cost_scaling import _driver_scaling, _scaled, scale_curated

ROOT = Path(__file__).resolve().parent.parent / "workflows/templates/minimax"


@pytest.mark.parametrize("name", ["last-frame-only", "first-and-last-frame"])
def test_960x544_is_priced_near_the_measured_run(name):
    definition = json.loads((ROOT / f"{name}.json").read_text())
    minutes = definition["cost"][0]["minutes"]
    defaults = definition["variables"]
    scaled, axes = scale_curated(
        minutes,
        {k: defaults[k] for k in ("width", "height")},
        {"width": 960, "height": 544},
    )
    assert axes and scaled == pytest.approx(3.5, abs=0.1)


def test_a_scales_with_field_that_cannot_be_summed_leaves_no_figure():
    # music-long's sections: one side's entries omit audio_duration, so the
    # sum cannot be taken - quoting the curated figure unscaled would hide
    # sections asking 3x the default
    from dw.cost_scaling import _list_frames_scaling

    default = [{"audio_duration": 60}, {"audio_duration": 60}]
    moved = [{"audio_duration": 180}, {"prompt": "no duration"}]
    assert (
        _list_frames_scaling("sections", default, moved, {}, "audio_duration") is None
    )
    # Unmoved, an unsummable field is still the curated figure
    assert _list_frames_scaling("sections", moved, moved, {}, "audio_duration") == (
        1.0,
        None,
    )


@pytest.mark.parametrize("side, ran_minutes", [(64, 1.8), (256, 2.0)])
def test_a_canvas_far_below_the_measured_one_is_not_scaled_to_nothing(
    side, ran_minutes
):
    """#2125: the real template at the arms that ran `ran_minutes` on the card,
    which straight proportion quoted at 0.1 and 1.2 min."""
    definition = json.loads((ROOT / "video-with-audio.json").read_text())
    arguments = {
        "width": side,
        "height": side,
        "num_frames": 345,
        "num_inference_steps": 12,
        "attention_backend": "native",
    }
    expanded = {"variables": {**definition["variables"], **arguments}}
    price = _scaled(
        {"minutes": definition["cost"][0]["minutes"], "basis": "catalog"},
        _driver_scaling(definition, expanded, {}),
    )
    assert ran_minutes <= price["minutes"] <= ran_minutes * 1.5
    assert price["basis"] == "derived" and price["low_confidence"] is True
    assert "counted as 1/4" in price["scaled"]


def test_a_canvas_at_the_floor_scales_in_proportion():
    measured = {"width": 1024, "height": 1024}
    minutes, axes = scale_curated(4.0, measured, {"width": 512, "height": 512})
    assert minutes == pytest.approx(1.0) and "counted as" not in axes[0]
