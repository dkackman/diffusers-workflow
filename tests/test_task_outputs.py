"""A task returning several named values says so in get_task: the keys and the
previous_result:<step>.<key> form a later step reads one by (#2221)."""

import numpy
import pytest
from PIL import Image

from dw.introspection import describe_task
from dw.task_domains import TASK_OUTPUTS
from dw.tasks.audio_dynamics import analyze_audio
from dw.tasks.fit import fit_to_model
from dw.tasks.task import _COMMAND_INFO
from dw.tasks.text_takes import split_takes_task
from dw.tasks.video_utils import FrameList


def keys_of(command):
    return {entry.split(" ", 1)[0] for entry in TASK_OUTPUTS[command]}


@pytest.mark.parametrize("command", sorted(TASK_OUTPUTS))
def test_get_task_names_the_keys_and_the_reference_form(command):
    summary = describe_task(command)["summary"]

    for entry in TASK_OUTPUTS[command]:
        assert entry in summary
    assert "previous_result:<step>.<key>" in summary


def test_every_json_command_declares_its_outputs():
    json_commands = {
        name for name, info in _COMMAND_INFO.items() if info.get("returns") == "json"
    }

    assert json_commands - set(TASK_OUTPUTS) == set()


def test_the_field_report_tasks_keys():
    summary = describe_task("fit_to_model")["summary"]

    assert "previous_result:<step>.video" in summary
    assert keys_of("fit_to_model") == {"video", "fit", "mask"}


def test_a_scalar_task_says_nothing_of_keys():
    assert "previous_result" not in describe_task("judge")["summary"]


@pytest.mark.parametrize("mode", ["letterbox", "crop", "stretch"])
def test_fit_to_model_returns_the_declared_keys(mode):
    video = FrameList([Image.new("RGB", (64, 36), "red")] * 5, fps=24)

    returned = set(fit_to_model(video, 64, 64, 5, mode=mode))

    expected = keys_of("fit_to_model")
    assert returned == (expected if mode == "letterbox" else expected - {"mask"})


def test_analyze_audio_returns_the_declared_keys():
    wave = numpy.random.default_rng(0).uniform(-0.5, 0.5, (2, 48000))

    returned = analyze_audio(wave.astype("float32"), sample_rate=48000)

    assert set(returned) == keys_of("analyze_audio")


def test_split_takes_returns_the_declared_keys():
    assert set(split_takes_task("One line. Another line.")) == keys_of("split_takes")


@pytest.mark.parametrize("command", sorted(TASK_OUTPUTS))
def test_get_task_lists_the_keys_once(command):
    summary = describe_task(command)["summary"]

    assert summary.count("Returns {") == 1


# TASK_OUTPUTS too: image processors are in it and not in _COMMAND_INFO
@pytest.mark.parametrize("command", sorted({*_COMMAND_INFO, *TASK_OUTPUTS}))
def test_a_summary_ends_its_sentences(command):
    summary = describe_task(command)["summary"]
    own = summary.split(" Returns {")[0].split(" The result is JSON")[0]

    assert not own or own.endswith((".", "!", "?"))
