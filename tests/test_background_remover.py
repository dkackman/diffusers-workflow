"""remove_background's model choice (#2051): BEN3 on onnxruntime beside
RMBG-2.0, a fixed list validate refuses anything outside, the weights each
choice loads, and BEN3's inference with a faked onnxruntime session."""

import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from dw.events import RunContext, activate_context, deactivate_context
from dw.introspection import describe_task
from dw.tasks import background_remover
from dw.tasks.background_remover import (
    BEN3_FILE,
    BEN3_REPO,
    BEN3_REVISION,
    BEN3_SIZE,
    MODEL_CHOICES,
    RMBG_REPO,
    ben3_alpha,
    ben3_providers,
    remove_background,
)
from dw.tasks.registry import required_weights_hook
from dw.validation import workflow_errors
from dw.workflow import Workflow


def _workflow(arguments):
    return {
        "id": "cutout",
        "steps": [
            {
                "name": "cut",
                "task": {
                    "command": "remove_background",
                    "arguments": {"image": "asset:subject.png", **arguments},
                },
                "result": {"content_type": "image/png"},
            }
        ],
    }


def _errors(arguments):
    """The validate errors about the step's arguments - an asset the test
    box does not hold is not this file's concern."""
    found = workflow_errors(Workflow(_workflow(arguments), "outputs", None))
    return [e for e in found if "image" not in e["path"]]


class FakeSession:
    """An onnxruntime session stand-in: records its input, answers with
    fixed masks and scores, and names its providers."""

    def __init__(self, masks, scores, providers=("CPUExecutionProvider",)):
        self.masks = masks
        self.scores = scores
        self.providers = list(providers)
        self.inputs = []

    def run(self, outputs, feeds):
        assert outputs == ["masks", "scores"]
        self.inputs.append(feeds["images"])
        return [self.masks, self.scores]

    def get_providers(self):
        return self.providers


def _session(best_index=1, providers=("CPUExecutionProvider",)):
    masks = np.zeros((1, 3, 8, 8), np.float32)
    masks[0, best_index] = 1.0  # the winning mask is fully opaque
    masks[0, 0] = 0.5
    scores = np.array([[0.2, 0.1, 0.05]], np.float32)
    scores[0, best_index] = 0.9
    return FakeSession(masks, scores, providers)


class TestTheChoices:
    def test_the_choices_are_fixed(self):
        assert MODEL_CHOICES == ("ben3", "rmbg-2.0")

    def test_get_task_shows_the_real_parameters(self):
        described = describe_task("remove_background")
        assert described["accepts_kwargs"] is False
        assert "ControlNet" not in described["summary"]
        by_name = {p["name"]: p for p in described["parameters"]}
        assert set(by_name) == {"image", "model_name", "device"}
        assert by_name["model_name"]["choices"] == ["ben3", "rmbg-2.0"]
        description = by_name["model_name"]["description"]
        assert "docs/ATTRIBUTIONS.md" in description
        assert "CC BY-NC 4.0" in description and "gated" in description

    @pytest.mark.parametrize("model_name", MODEL_CHOICES)
    def test_a_choice_validates(self, model_name):
        assert _errors({"model_name": model_name}) == []

    def test_an_unknown_choice_is_refused_naming_the_choices(self):
        errors = _errors({"model_name": "u2net"})
        assert errors, "an unknown model_name validated"
        message = " ".join(e["message"] for e in errors)
        assert "ben3" in message and "rmbg-2.0" in message

    def test_a_repo_id_is_not_a_choice(self):
        assert _errors({"model_name": "someone/evil-matting"})

    def test_an_unknown_argument_is_refused(self):
        errors = _errors({"strength": 0.5})
        assert any("strength" in e["path"] for e in errors), errors

    @pytest.mark.parametrize("trusted", ["0", "1"])
    def test_remote_code_is_refused_trusted_or_not(self, trusted, monkeypatch):
        monkeypatch.setenv("DW_TRUST_WORKFLOWS", trusted)
        errors = _errors({"trust_remote_code": True})
        assert any("trust_remote_code" in e["path"] for e in errors), errors

    def test_the_run_refuses_an_unknown_choice(self):
        with pytest.raises(ValueError, match="ben3"):
            remove_background(Image.new("RGB", (4, 4)), model_name="u2net")


class TestTheWeights:
    @pytest.mark.parametrize(
        "arguments, expected",
        [
            ({}, [{"repo": RMBG_REPO}]),
            ({"model_name": "rmbg-2.0"}, [{"repo": RMBG_REPO}]),
            (
                {"model_name": "ben3"},
                [{"repo": BEN3_REPO, "filename": BEN3_FILE, "revision": BEN3_REVISION}],
            ),
            # a value another step supplies is not read as a choice
            ({"model_name": "variable:model"}, [{"repo": RMBG_REPO}]),
        ],
    )
    def test_each_choice_lists_its_own(self, arguments, expected):
        for command in ("remove_background", "Remove_Background"):
            assert required_weights_hook(command)(arguments) == expected

    def test_ben3_is_pinned_to_a_commit(self):
        assert BEN3_REVISION == "65375e59851e9ce58ca5033bfa44f4ff75aa00d5"


class TestBen3Inference:
    def test_the_input_is_unnormalised_chw_at_1024(self):
        session = _session()
        image = Image.new("RGB", (40, 30), (255, 128, 0))
        ben3_alpha(session, image)
        (x,) = session.inputs
        assert x.shape == (1, 3, BEN3_SIZE, BEN3_SIZE)
        assert x.dtype == np.float32
        # /255 only: no ImageNet mean or std
        assert np.allclose(x[0, 0], 1.0)
        assert np.allclose(x[0, 1], 128 / 255.0)
        assert np.allclose(x[0, 2], 0.0)

    def test_the_highest_scoring_mask_is_the_matte(self):
        alpha = ben3_alpha(_session(best_index=2), Image.new("RGB", (40, 30)))
        assert alpha.size == (40, 30)
        assert alpha.mode == "L"
        assert np.asarray(alpha).min() == 255

    def test_a_mask_outside_the_unit_range_is_clipped(self):
        session = _session()
        session.masks = session.masks * 3.0 - 1.0
        alpha = np.asarray(ben3_alpha(session, Image.new("RGB", (8, 8))))
        assert alpha.max() == 255

    def test_the_cutout_is_rgba_at_the_source_size(self, monkeypatch):
        monkeypatch.setattr(background_remover, "_ben3_session", lambda d: _session())
        out = remove_background(Image.new("RGB", (40, 30)), "ben3", device="cpu")
        assert out.mode == "RGBA"
        assert out.size == (40, 30)


class TestDevices:
    def test_cuda_asks_for_its_own_card_then_the_cpu(self, monkeypatch):
        monkeypatch.setattr("dw.get_device_type", lambda d=None: "cuda")
        assert ben3_providers("cuda:1") == [
            ("CUDAExecutionProvider", {"device_id": 1}),
            "CPUExecutionProvider",
        ]
        assert ben3_providers("cuda")[0] == ("CUDAExecutionProvider", {"device_id": 0})

    @pytest.mark.parametrize("device", ["mps", "cpu"])
    def test_anything_else_runs_on_the_cpu(self, device, monkeypatch):
        monkeypatch.setattr("dw.get_device_type", lambda d=None: device)
        assert ben3_providers(device) == ["CPUExecutionProvider"]

    def _run(self, device_type, providers, monkeypatch, times=1):
        monkeypatch.setattr("dw.get_device_type", lambda d=None: device_type)
        session = _session(providers=providers)
        monkeypatch.setattr(background_remover, "_ben3_session", lambda d: session)
        events = []
        context = RunContext(on_event=lambda event: events.append(event))
        token = activate_context(context)
        try:
            for _ in range(times):
                remove_background(Image.new("RGB", (8, 8)), "ben3", device=device_type)
        finally:
            deactivate_context(token)
        return [e for e in events if e.get("event") == "warning"]

    def test_mps_warns_once_a_run_that_the_cpu_ran_it(self, monkeypatch):
        warnings = self._run("mps", ["CPUExecutionProvider"], monkeypatch, times=3)
        assert len(warnings) == 1
        assert "CPU" in warnings[0]["message"]

    def test_cuda_falling_back_warns_and_continues(self, monkeypatch):
        warnings = self._run("cuda", ["CPUExecutionProvider"], monkeypatch)
        assert len(warnings) == 1
        assert "CUDA" in warnings[0]["message"]

    def test_cuda_on_cuda_is_silent(self, monkeypatch):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        assert self._run("cuda", providers, monkeypatch) == []

    def test_the_session_is_cached_per_model_and_device(self, monkeypatch):
        keys = []
        monkeypatch.setattr(
            background_remover,
            "cached_model",
            lambda key, loader: keys.append(key) or _session(),
        )
        background_remover._ben3_session("cuda:1")
        assert keys == [("background_remover", "PramaLLC/BEN3", "cuda:1")]


def test_onnxruntime_is_not_imported_by_the_server_or_the_plan():
    script = (
        "import sys\n"
        "import dw.serve\n"
        "from dw.tasks.registry import required_weights_hook\n"
        "required_weights_hook('remove_background')({'model_name': 'ben3'})\n"
        "from dw.introspection import describe_task\n"
        "describe_task('remove_background')\n"
        "assert 'onnxruntime' not in sys.modules, 'onnxruntime was imported'\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)
