"""Task argument discovery: the registered implementation's signature is the
command's argument schema, so the editor's forms and the pre-run warnings
read the same truth the dispatch calls."""

import importlib
import inspect
import re
from pathlib import Path

import pytest

from dw.introspection import (
    describe_task,
    list_tasks,
    unknown_task_arguments,
)
from dw.argument_warnings import workflow_argument_warnings
from dw.tasks.task import _COMMAND_INFO, _VIDEO_PROCESSOR_INFO


ROOT = Path(__file__).resolve().parent.parent


def resolve(path):
    module_name, _, function_name = path.rpartition(".")
    return getattr(importlib.import_module(module_name), function_name)


class TestRegistryIntegrity:
    """The drift-killers: a registration that rots fails here, not in a form."""

    def all_info(self):
        entries = dict(_COMMAND_INFO)
        entries.update(_VIDEO_PROCESSOR_INFO)
        return entries

    def test_every_implementation_path_resolves_to_a_callable(self):
        for command, info in self.all_info().items():
            if info["implementation"] is None:
                continue
            implementation = resolve(info["implementation"])
            assert callable(implementation), command

    def test_every_provided_name_is_a_real_parameter(self):
        for command, info in self.all_info().items():
            if info["implementation"] is None or not info["provided"]:
                continue
            parameters = inspect.signature(resolve(info["implementation"])).parameters
            for name in info["provided"]:
                assert name in parameters, f"{command}: '{name}' not in signature"


class TestDescribeTask:
    def names(self, description):
        return [p["name"] for p in description["parameters"]]

    def test_signature_becomes_the_schema(self):
        description = describe_task("qr_code")
        by_name = {p["name"]: p for p in description["parameters"]}
        assert by_name["qr_code_contents"]["required"]
        assert by_name["height"]["default"] == 768
        assert not description["accepts_kwargs"]

    def test_fit_to_model_lists_its_arguments_and_the_mode_choices(self):
        description = describe_task("fit_to_model")
        by_name = {p["name"]: p for p in description["parameters"]}
        for name in ("video", "width", "height", "num_frames", "mode"):
            assert name in by_name
        assert by_name["mode"]["choices"] == ["letterbox", "stretch", "crop"]
        assert by_name["mode"]["default"] == "letterbox"

    def test_fit_to_model_mode_names_crop_as_the_reframe(self):
        # #1085: the served mode text, not the fit.py docstring, is what
        # get_task shows, so the reframe pointer must live there.
        description = describe_task("fit_to_model")
        mode = {p["name"]: p for p in description["parameters"]}["mode"]
        assert "reframe a clip to another aspect" in mode["description"]
        assert "Reframe to another aspect" in mode["description"]

    def test_restore_to_source_lists_video_and_fit(self):
        names = self.names(describe_task("restore_to_source"))
        assert "video" in names
        assert "fit" in names

    def test_provided_parameters_are_hidden(self):
        # get_last_frame pins frame_index itself; batch_decode gets its
        # processor from a pipeline reference, not from arguments
        assert "frame_index" not in self.names(describe_task("get_last_frame"))
        assert "frame_index" in self.names(describe_task("get_frame"))
        assert "processor" not in self.names(describe_task("batch_decode_post_process"))

    def test_device_is_always_offered(self):
        # In the signature where the implementation takes it, appended where
        # the dispatch alone consumes it
        assert "device" in self.names(describe_task("upscale"))
        assert "device" in self.names(describe_task("concat_videos"))

    def test_image_processors_and_free_form_commands_are_open_ended(self):
        canny = describe_task("canny")
        assert canny["accepts_kwargs"]
        assert "image" in self.names(canny)
        gather = describe_task("gather_inputs")
        assert gather["accepts_kwargs"]
        assert gather["parameters"] == []

    def test_every_command_has_a_closed_summary(self):
        # get_task with no summary and no parameters gives a caller nothing
        # to author a step from (#2230)
        listed = list_tasks()
        names = set(listed["commands"]) | set(listed["image_processors"])
        names |= set(listed["video_processors"])
        assert "gather_inputs" in names
        for name in sorted(names):
            summary = describe_task(name)["summary"]
            assert summary.endswith((".", ")")), (name, summary)

    def test_the_list_says_what_each_command_does(self):
        # 86 bare names gave a caller nothing to search for "trim" or "mix",
        # so it cut the film with local ffmpeg instead
        listed = list_tasks()
        summaries = listed["summaries"]
        assert set(summaries) == set(listed["commands"] + listed["video_processors"])
        for name, line in summaries.items():
            assert line and not line.startswith("Task command"), (name, line)
            # cut at a sentence's end, not at "e.g." or an ellipsis
            assert not line.endswith(("...", "e.g.")), (name, line)

    def test_the_finishing_guide_names_real_commands_and_templates(self):
        text = (ROOT / "docs" / "WORKFLOW_GUIDE.md").read_text(encoding="utf-8")
        section = text.split("\n## Finishing in dw\n")[1].split("\n## ")[0]
        templates = re.findall(r"`(templates/[^`]+)`", section)
        assert len(templates) > 5
        for name in templates:
            assert (ROOT / "workflows" / f"{name}.json").is_file(), name
        tasks = list_tasks()
        listed = tasks["commands"] + tasks["image_processors"]
        table = section.split("| Task commands |")[1].split("\n\n")[0]
        for row in table.splitlines()[2:]:
            named = re.findall(r"`([a-z_]+)`", row.split("|")[-2])
            commands = [name for name in named if name in listed]
            assert commands, row
            arguments = {a for c in commands for a in self.names(describe_task(c))}
            assert set(named) - set(commands) <= arguments, row

    def test_a_command_that_cannot_import_does_not_take_the_list_down(
        self, monkeypatch
    ):
        from dw import introspection

        def describe(name):
            if name == "broken":
                raise ImportError("no such library")
            return {"summary": "Task command: does it. And more."}

        monkeypatch.setattr(introspection, "describe_task", describe)
        lines = introspection._one_line_summaries.__wrapped__(("fine", "broken"))
        assert lines == {"fine": "Does it."}

    def test_gather_inputs_says_how_its_result_is_read(self):
        summary = describe_task("gather_inputs")["summary"]
        assert "previous_result:<step>.<key>" in summary
        assert "`inputs`" in summary

    def test_unknown_command_raises(self):
        with pytest.raises(ValueError, match="Unknown task command"):
            describe_task("not_a_task")


class TestTaskArgumentWarnings:
    def test_a_typo_is_flagged(self):
        assert unknown_task_arguments("concat_videos", ["videos", "trim_framse"]) == [
            "trim_framse"
        ]

    def test_device_is_never_flagged(self):
        assert unknown_task_arguments("concat_videos", ["videos", "device"]) == []

    def test_kwargs_and_unknown_commands_stay_silent(self):
        # A warning must never be wrong
        assert unknown_task_arguments("upscale", ["anything_at_all"]) == []
        assert unknown_task_arguments("not_a_task", ["x"]) == []

    def test_a_task_typo_is_an_error_rather_than_a_warning(self):
        """It used to be a warning beside `valid: true`, so a step with every
        argument it was given rejected still validated - and then failed the
        job on Python's own TypeError. task_signature_errors owns it now
        (#141), and it is reported once."""
        from dw.introspection import task_signature_errors

        definition = {
            "steps": [
                {
                    "name": "join",
                    "task": {
                        "command": "concat_videos",
                        "arguments": {"videos": [], "trim_framse": 1},
                    },
                }
            ]
        }
        assert workflow_argument_warnings(definition) == []
        errors = task_signature_errors(definition)
        assert len(errors) == 1
        assert errors[0]["path"] == "steps[0].task.arguments.trim_framse"
        assert "concat_videos" in errors[0]["message"]

    def test_inputs_style_task_steps_are_left_alone(self):
        definition = {
            "steps": [
                {
                    "name": "fan",
                    "task": {"command": "concat_videos", "inputs": [{"videos": []}]},
                }
            ]
        }
        assert workflow_argument_warnings(definition) == []


class TestDocumentedKwargs:
    """A task whose real arguments live behind **kwargs still has to offer
    them: the docstring's nested block is the only place they are declared,
    so discovery reads it."""

    def names(self, description):
        return [p["name"] for p in description["parameters"]]

    def test_nested_kwargs_become_parameters(self):
        description = describe_task("text_generation")
        names = self.names(description)
        assert description["accepts_kwargs"]
        for name in (
            "prompt",
            "device",
            "model_name",
            "system_prompt",
            "max_new_tokens",
            "image",
            "repetition_penalty",
            "generate_kwargs",
        ):
            assert name in names, name

    def test_documented_kwargs_are_optional_and_described(self):
        by_name = {p["name"]: p for p in describe_task("text_generation")["parameters"]}
        assert not by_name["system_prompt"]["required"]
        assert by_name["system_prompt"]["default"] is None
        assert "system instruction" in by_name["system_prompt"]["description"].lower()

    def test_a_typeless_docstring_header_still_describes(self):
        # Google-style 'name: description' has no parenthesized type, and the
        # named parameters of these tasks are written that way
        by_name = {p["name"]: p for p in describe_task("text_generation")["parameters"]}
        assert "prompt" in by_name["prompt"]["description"].lower()

    def test_named_parameters_win_over_the_nested_block(self):
        # device is a real parameter; it must not be duplicated by anything
        # the kwargs block says
        names = self.names(describe_task("text_generation"))
        assert names.count("device") == 1


class TestAnalyzeBeatsRegistration:
    def test_analyze_beats_is_registered_as_a_json_answer(self):
        from dw.tasks.task import task_command_info

        info = task_command_info("analyze_beats")
        assert info["implementation"] == "dw.tasks.beats.analyze_beats"
        assert info["returns"] == "json"
        assert "assessment" not in info


class TestAnalyzePhrasesRegistration:
    def test_analyze_phrases_is_registered_as_a_json_answer(self):
        from dw.tasks.task import task_command_info

        info = task_command_info("analyze_phrases")
        assert info["implementation"] == "dw.tasks.phrases.analyze_phrases"
        assert info["returns"] == "json"
        assert "assessment" not in info

    def test_its_arguments_are_described(self):
        by_name = {p["name"]: p for p in describe_task("analyze_phrases")["parameters"]}
        assert set(by_name) >= {
            "audio",
            "min_gap_seconds",
            "min_phrase_seconds",
            "floor_db",
            "centre",
        }
        assert by_name["audio"]["required"]
        assert by_name["min_gap_seconds"]["default"] == 0.35
        assert by_name["min_phrase_seconds"]["default"] == 0.3
        assert by_name["floor_db"]["default"] is None
        assert by_name["centre"]["default"] is True
        assert "bridged" in by_name["min_gap_seconds"]["description"]


def test_every_json_command_says_its_result_is_json():
    """#2158: get_task is where a caller learns the result content type."""
    from dw.tasks.task import _COMMAND_INFO

    json_commands = [n for n, i in _COMMAND_INFO.items() if i.get("returns") == "json"]
    assert "find_loop_bed" in json_commands
    for name in json_commands:
        assert "application/json" in describe_task(name)["summary"], name
    assert "application/json" not in describe_task("loop_audio")["summary"]
