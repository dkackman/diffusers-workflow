"""#2032 (feature #2017 stage A): the Viggle Remake probe workflows validate,
and each carries the settings the plan names - Viggle's LoRA on ref2va, the
source clip as <Video 1>, `source_video` and `hold_audio`, refine_strength 1.0
on sample.py's grid for its mode, 124 frames at 832x480, seed 0."""

import json
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parent.parent / "bench" / "workflows"
PROBES = sorted(BENCH.glob("probe-viggle-*.json"))

# Viggle-Remake inference/sample.py SIGMAS, one list per mode
GRID = {
    "swap": [1.0, 0.990476, 0.965243, 0.923077, 0.8, 0.631579, 0.0],
    "edit": [1.0, 0.983607, 0.96, 0.923077, 0.857143, 0.705882, 0.0],
}
VIDEO_REFERENCE = "diffusers.modular_pipelines.minimax_h3.MiniMaxH3VideoReference"
IMAGE_REFERENCE = "diffusers.modular_pipelines.minimax_h3.MiniMaxH3ImageReference"


def _mode(path):
    # stage C's pinned probes (#2034) run the same mode grid as stage A's
    return path.stem.removeprefix("probe-viggle-").removesuffix("-pinned")


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _step(definition):
    (step,) = definition["steps"]
    return step["pipeline"]


def test_both_modes_have_a_probe():
    assert sorted({_mode(p) for p in PROBES}) == ["edit", "swap"]


@pytest.mark.parametrize("path", PROBES, ids=lambda p: p.stem)
def test_the_probe_validates_on_the_24gb_card(path, monkeypatch):
    # validated as lem's RTX 3090 sees it, not this machine's device
    import dw.validation
    from dw.workflow import Workflow

    monkeypatch.setattr(dw.validation, "get_device_type", lambda: "cuda")
    monkeypatch.setattr(dw.validation, "device_capacity_gb", lambda: 23.6)
    # the pinned probes' keyframes are experimental, as lem's server runs them
    monkeypatch.setenv("DW_EXPERIMENTAL_REMAKE_KEYFRAMES", "1")
    assert Workflow(_load(path), None, str(path)).validation_errors({}) == []


@pytest.mark.parametrize("path", PROBES, ids=lambda p: p.stem)
def test_the_viggle_lora_rides_ref2va(path):
    definition = _load(path)
    pipeline = _step(definition)
    assert pipeline["from_pretrained_arguments"]["workflow"] == "ref2va"
    (lora,) = pipeline["loras"]
    assert lora["model_name"] == "Viggle/Viggle-Remake"
    assert lora["subfolder"] == "variable:lora_subfolder"
    # Named, not guessed: diffusers' weight-name guess lists the whole repo and
    # ignores `subfolder`, so lora/swap resolved to lora/swap/lora/edit/... (job 86daff7cc459)
    assert lora["weight_name"] == "pytorch_lora_weights.safetensors"
    assert definition["variables"]["lora_subfolder"] == f"lora/{_mode(path)}"


@pytest.mark.parametrize("path", PROBES, ids=lambda p: p.stem)
def test_the_source_is_video_1_source_video_and_hold_audio(path):
    arguments = _step(_load(path))["arguments"]
    references = arguments["references"]
    videos = [r for r in references if r["reference_type"] == VIDEO_REFERENCE]
    images = [r for r in references if r["reference_type"] == IMAGE_REFERENCE]
    assert videos == [
        {
            "reference_type": VIDEO_REFERENCE,
            "from_file": "variable:source",
            "fps": 24,
            "audio": None,
        }
    ]
    assert [r["from_file"] for r in images] == ["variable:ref1", "variable:ref2"]
    assert arguments["source_video"] == "variable:source"
    assert arguments["hold_audio"] == "variable:source"
    assert "mask_video" not in arguments


@pytest.mark.parametrize("path", PROBES, ids=lambda p: p.stem)
def test_refine_runs_the_modes_grid_from_pure_noise(path):
    definition = _load(path)
    arguments = _step(definition)["arguments"]
    grid = GRID[_mode(path)]
    assert arguments["refine_strength"] == 1.0
    assert arguments["refine_sigmas"] == grid
    assert definition["variables"]["num_inference_steps"] == len(grid)


@pytest.mark.parametrize("path", PROBES, ids=lambda p: p.stem)
def test_sample_py_shape_and_seed(path):
    definition = _load(path)
    variables = definition["variables"]
    assert definition["seed"] == "variable:seed"
    assert variables["seed"] == 0
    assert (variables["num_frames"], variables["width"], variables["height"]) == (
        124,
        832,
        480,
    )
