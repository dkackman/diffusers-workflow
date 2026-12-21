"""#2097 (feature #2087 stage S3): the masked-reframe arms.

`bench/workflows/reframe-2087-{a,b,c}.json`: A is #1066's black x 1.0 arm of the
withdrawn reframe template, B the ReFrame recipe in S2's turbo-stacked
configuration, C is B plus frame 0 outpainted as `<Picture 1>`.
"""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from bench.reframe_canvas import canvas_and_mask

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / "bench" / "workflows"
ARMS = ("a", "b", "c")
CANVASES = ((544, 960), (1344, 544))


def _load(name):
    path = WORKFLOWS / f"reframe-2087-{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _step(definition, name):
    (step,) = (s for s in definition["steps"] if s["name"] == name)
    return step


@pytest.mark.parametrize("canvas", CANVASES, ids=lambda c: f"{c[0]}x{c[1]}")
@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_validates_on_both_canvases(arm, canvas):
    from dw.workflow import Workflow

    definition = _load(arm)
    definition["variables"].update(width=canvas[0], height=canvas[1])
    path = str(WORKFLOWS / f"reframe-2087-{arm}.json")
    assert Workflow(definition, None, path).validation_errors({}) == []


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_carries_the_h3_licence(arm):
    definition = _load(arm)
    assert definition["license"] == _load("load")["license"]
    assert definition["license"] in definition["description"]


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_fits_edits_the_plate_and_pastes_the_source_back(arm):
    definition = _load(arm)
    variables = definition["variables"]
    assert variables["align"] == 32
    assert variables["refine_strength"] == 1.0
    assert variables["num_frames"] % 17 == 5
    fit = _step(definition, "fit")["task"]
    assert fit["command"] == "fit_to_model"
    assert fit["arguments"]["mode"] == "letterbox"
    edit = _step(definition, "edit")["pipeline"]["arguments"]
    assert edit["source_video"] == "previous_result:fit.video"
    assert edit["mask_image"] == "previous_result:fit.mask"
    assert edit["hold_audio"] == "variable:source_video"
    paste = _step(definition, "paste")["task"]
    assert paste["command"] == "paste_into_box"
    assert paste["arguments"]["content_box"] == "previous_result:fit.fit"


def test_the_control_has_black_bars_and_no_reframe_lora():
    definition = _load("a")
    assert definition["variables"]["fill"] == "black"
    pipeline = _step(definition, "edit")["pipeline"]
    assert pipeline["from_pretrained_arguments"]["workflow"] == "t2va"
    assert "references" not in pipeline["arguments"]
    assert "ReFrame" not in json.dumps(pipeline)
    assert "ReFrame" not in json.dumps(definition["variables"])


def test_b_is_the_load_workflow_turbo_stacked_on_grey():
    b, load = _load("b"), _load("load")
    changed = {
        k for k in b["variables"] if b["variables"][k] != load["variables"].get(k)
    }
    assert changed == {"fill", "prompt", "num_inference_steps", "turbo_model_name"}
    assert b["variables"]["fill"] == "grey"
    assert b["variables"]["turbo_model_name"] == "lightx2v/Minimax-h3-Turbo"
    assert b["variables"]["num_inference_steps"] == 9
    assert b["steps"] == load["steps"]


def test_c_differs_from_b_only_by_the_outpainted_first_frame():
    b, c = _load("b"), copy.deepcopy(_load("c"))
    assert c["variables"].pop("first_frame").startswith("asset:")
    assert c["variables"]["prompt"].startswith(b["variables"].pop("prompt"))
    assert "<Picture 1>" in c["variables"].pop("prompt")
    assert c["variables"] == b["variables"]
    picture = _step(c, "edit")["pipeline"]["arguments"]["references"].pop(0)
    assert picture["reference_type"].endswith("MiniMaxH3ImageReference")
    assert picture["from_file"] == "variable:first_frame"
    assert c["steps"] == b["steps"]


@pytest.mark.parametrize(
    "size,box", [((64, 32), (0, 20, 32, 44)), ((32, 64), (20, 0, 44, 32))]
)
def test_the_canvas_keeps_the_picture_and_masks_the_bars(size, box):
    frame = np.full((*size, 3), 128, dtype=np.uint8)
    x0, y0, x1, y1 = box
    rng = np.random.default_rng(0)
    frame[y0:y1, x0:x1] = rng.integers(180, 255, (y1 - y0, x1 - x0, 3))
    canvas, mask = canvas_and_mask(frame, box)
    canvas, mask = np.asarray(canvas), np.asarray(mask)
    assert (canvas[y0:y1, x0:x1] == frame[y0:y1, x0:x1]).all()
    assert (mask[y0:y1, x0:x1] == 0).all()
    assert (mask == 255).sum() == mask.size - (y1 - y0) * (x1 - x0)
    # the bars hold the picture's blurred mirror, none of the plate's grey
    assert canvas[mask == 255].min() >= 180


def test_the_record_holds_the_wide_prompts_the_descriptions_point_to():
    record = (ROOT / "bench" / "records" / "reframe-2087.md").read_text(
        encoding="utf-8"
    )
    assert "**A:** The same shot in a wide frame:" in record
    assert "**B:** Extend <Video 1> into a wide frame." in record
    # C's wide prompt is B's plus the suffix its portrait default carries
    b, c = (_load(arm)["variables"]["prompt"] for arm in "bc")
    assert c.removeprefix(b).strip() in record
