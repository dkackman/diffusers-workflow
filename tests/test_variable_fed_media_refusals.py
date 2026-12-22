"""A wrong-media refusal names the variable that fed it (#1896).

The extension checks walk the substituted definition, where a template's
`"video": "variable:segment"` already reads as the caller's file. A caller
of a template can't edit its steps, so when the refused value came through a
declared variable the error carries `variable` and says what to pass to it;
a value written literally in the step keeps the step-level advice.
"""

import copy
import json
from pathlib import Path

from dw import introspection, media_alternatives, references, video_extensions
from dw.introspection import task_signature_errors
from dw.validation import workflow_errors
from dw.video_extensions import image_extension_errors, video_extension_errors
from dw.workflow import workflow_from_definition

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "workflows/templates/minimax/turn-away-reset.json"
STILL = "asset:qa-cast/priya-portrait.jpg"
VIDEO = "asset:qa-cast/ep6-shot1-priya.mp4"


def _written(arguments, variables):
    return {
        "variables": dict.fromkeys(variables),
        "steps": [
            {"name": "s", "task": {"command": "resize_rescale", "arguments": arguments}}
        ],
    }


def _substituted(written, values):
    expanded = copy.deepcopy(written)
    arguments = expanded["steps"][0]["task"]["arguments"]
    for key, value in list(arguments.items()):
        if isinstance(value, str) and value.startswith("variable:"):
            arguments[key] = values[value.removeprefix("variable:")]
    return expanded


class TestUnit:
    def test_a_still_fed_to_a_video_names_the_variable(self):
        written = _written({"video": "variable:segment"}, ["segment"])
        errors = video_extension_errors(
            _substituted(written, {"segment": STILL}), None, written
        )
        assert len(errors) == 1, errors
        assert errors[0]["variable"] == "segment"
        assert errors[0]["path"] == "steps[0].task.arguments.video"
        assert "pass a video to 'segment'" in errors[0]["message"]
        assert "still image" in errors[0]["message"]
        assert "media_type" not in errors[0]["message"]

    def test_a_video_fed_to_an_image_names_the_variable(self):
        written = _written({"image": "variable:landing_still"}, ["landing_still"])
        errors = image_extension_errors(
            _substituted(written, {"landing_still": VIDEO}), None, written
        )
        assert len(errors) == 1, errors
        assert errors[0]["variable"] == "landing_still"
        assert "pass a still image to 'landing_still'" in errors[0]["message"]
        assert "get_first_frame" not in errors[0]["message"]

    def test_a_literal_value_keeps_the_step_advice(self):
        written = _written({"video": STILL, "image": VIDEO}, [])
        video = video_extension_errors(written, None, written)
        image = image_extension_errors(written, None, written)
        assert "variable" not in video[0] and "media_type" in video[0]["message"]
        assert "variable" not in image[0] and "get_first_frame" in image[0]["message"]

    def test_an_undeclared_variable_keeps_the_step_advice(self):
        written = _written({"video": "variable:segment"}, [])
        errors = video_extension_errors(
            _substituted(written, {"segment": STILL}), None, written
        )
        assert "variable" not in errors[0]

    def test_without_the_written_definition_the_step_advice_stands(self):
        written = _written({"video": "variable:segment"}, ["segment"])
        errors = video_extension_errors(_substituted(written, {"segment": STILL}))
        assert "variable" not in errors[0]


class TestTemplate:
    """C-F1590 arms 4 and 5, through the validate path a server call takes."""

    def _errors(self, tmp_path, **arguments):
        definition = json.loads(TEMPLATE.read_text())
        workflow = workflow_from_definition(definition, str(tmp_path))
        return workflow_errors(workflow, arguments)

    def test_a_still_as_the_segment_names_segment(self, tmp_path):
        errors = self._errors(
            tmp_path, segment=STILL, reference=STILL, landing_still=STILL
        )
        assert errors, "a still as the segment validated clean"
        assert [e.get("variable") for e in errors] == ["segment"], errors
        assert "pass a video to 'segment'" in errors[0]["message"]

    def test_a_video_as_the_landing_still_names_landing_still(self, tmp_path):
        errors = self._errors(
            tmp_path, segment=VIDEO, reference=STILL, landing_still=VIDEO
        )
        assert [e.get("variable") for e in errors] == ["landing_still"], errors
        assert "pass a still image to 'landing_still'" in errors[0]["message"]

    def test_the_right_media_validates(self, tmp_path):
        assert (
            self._errors(tmp_path, segment=VIDEO, reference=STILL, landing_still=STILL)
            == []
        )


class TestOneOwner:
    """`references.fed_variable` is the one owner of "which declared variable
    fed this argument": the #364 null-argument refusal and the #1896
    wrong-media refusals both ask it, and both name the same variable for the
    same written shape (architecture map, *Variable-fed refusals*)."""

    def test_both_callers_name_the_variable_through_the_one_owner(self, monkeypatch):
        written = {
            "variables": {"audio": None, "segment": None, "clip": None},
            "steps": [
                {
                    "name": "a",
                    "task": {
                        "command": "resample_audio",
                        "arguments": {
                            "audio": "variable:audio",
                            "target_sample_rate": 16000,
                        },
                    },
                },
                {
                    "name": "v",
                    "task": {
                        "command": "resize_rescale",
                        "arguments": {"video": "variable:segment"},
                    },
                },
                {
                    "name": "cut",
                    "task": {
                        "command": "remove_background",
                        "arguments": {"image": "variable:clip"},
                    },
                },
            ],
        }
        expanded = copy.deepcopy(written)
        del expanded["steps"][0]["task"]["arguments"]["audio"]
        expanded["steps"][1]["task"]["arguments"]["video"] = STILL
        expanded["steps"][2]["task"]["arguments"]["image"] = "asset:clip.mp4"

        asked = []
        real = references.fed_variable

        def spy(written_definition, source, path):
            asked.append((source, tuple(path)))
            return real(written_definition, source, path)

        monkeypatch.setattr(references, "fed_variable", spy)
        null = [
            e
            for e in task_signature_errors(expanded, written_definition=written)
            if e["path"] == "steps[0].task.arguments.audio"
        ]
        media = video_extension_errors(expanded, None, written)
        named = media_alternatives.media_alternative_errors(expanded, None, written)

        assert [e["variable"] for e in null] == ["audio"], null
        assert [e["variable"] for e in media] == ["segment"], media
        assert [e["variable"] for e in named] == ["clip"], named
        assert (0, ("task", "arguments", "audio")) in asked
        assert (1, ("task", "arguments", "video")) in asked
        assert (2, ("task", "arguments", "image")) in asked

    def test_no_caller_keeps_its_own_copy(self):
        for module in (introspection, video_extensions, media_alternatives):
            assert not [
                name for name in vars(module) if name.endswith("fed_variable")
            ], module.__name__

    def test_a_for_each_member_or_a_bad_index_names_nothing(self):
        written = _written({"video": "variable:segment"}, ["segment"])
        path = ("task", "arguments", "video")
        assert references.fed_variable(written, 0, path) == "segment"
        assert references.fed_variable(written, None, path) is None
        assert references.fed_variable(written, 1, path) is None
        assert references.fed_variable(written, -1, path) is None
        assert references.fed_variable(None, 0, path) is None
