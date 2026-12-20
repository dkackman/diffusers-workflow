"""assemble-and-score's per-shot in and out points (#2070).

The template's `cut` step is a for_each of trim_video over `shots`; these
tests run the real substitution, expansion, field reading and shot naming
against the shipped template.
"""

import copy
import json
import os
from unittest.mock import patch

import numpy
import pytest
from PIL import Image

from dw.for_each import entry_field_warnings, expand_for_each, list_fields
from dw.media_types import AudioVideo
from dw.result import Result
from dw.shots import (
    file_named_steps,
    name_unsaved_shots,
    shot_reference_names,
    step_shots,
)
from dw.task_domains import frames_to_samples
from dw.tasks.concat_videos import concat_videos
from dw.tasks.trim import trim_video
from dw.variables import replace_variables

TEMPLATE = os.path.normpath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "workflows",
        "templates",
        "assemble-and-score.json",
    )
)


def load_definition():
    with open(TEMPLATE) as f:
        return json.load(f)


def expanded(shots):
    """The template with `shots` substituted, then expanded as Workflow.run does."""
    definition = load_definition()
    variables = copy.deepcopy(definition["variables"])
    variables["shots"] = shots
    substituted = replace_variables(definition, variables)
    return expand_for_each(substituted)


def members(definition):
    return [s for s in definition["steps"] if s["name"].startswith("cut@")]


def trim_arguments(step):
    return step["task"]["arguments"]


MIXED = [
    "asset:a.mp4",
    {"video": "asset:b.mp4", "start_frame": 12, "num_frames": 24},
    {"name": "tail", "video": "asset:c.mp4", "start_frame": 5},
]


class TestExpansion:
    def test_one_member_per_entry_keyed_by_index_or_name(self):
        steps = members(expanded(MIXED))
        assert [s["name"] for s in steps] == ["cut@0", "cut@1", "cut@tail"]

    def test_each_member_carries_its_entry_values(self):
        a, b, tail = (trim_arguments(s) for s in members(expanded(MIXED)))
        assert a == {"video": "asset:a.mp4", "start_frame": 0, "num_frames": None}
        assert b == {"video": "asset:b.mp4", "start_frame": 12, "num_frames": 24}
        assert tail == {"video": "asset:c.mp4", "start_frame": 5, "num_frames": None}

    def test_edit_joins_the_gathered_members_in_order(self):
        definition = expanded(MIXED)
        edit = next(s for s in definition["steps"] if s["name"] == "edit")
        assert edit["task"]["arguments"]["videos"] == [
            "previous_result:cut@0",
            "previous_result:cut@1",
            "previous_result:cut@tail",
        ]

    def test_cut_runs_before_edit_and_for_each_is_gone(self):
        definition = expanded(MIXED)
        names = [s["name"] for s in definition["steps"]]
        assert names.index("cut@tail") < names.index("edit")
        assert all("for_each" not in s for s in definition["steps"])

    def test_an_old_plain_string_list_is_whole_clip_trims(self):
        shots = ["asset:shot_1.mp4", "asset:shot_2.mp4", "asset:shot_3.mp4"]
        steps = members(expanded(shots))
        assert [s["name"] for s in steps] == ["cut@0", "cut@1", "cut@2"]
        for step, shot in zip(steps, shots):
            assert trim_arguments(step) == {
                "video": shot,
                "start_frame": 0,
                "num_frames": None,
            }
        assert entry_field_warnings(load_definition(), {"shots": shots}) == []

    def test_the_shipped_default_has_no_warnings(self):
        assert entry_field_warnings(load_definition()) == []


class TestFields:
    def test_list_fields_reports_the_object_form(self):
        spec = list_fields(load_definition())["shots"]
        assert spec["fields"] == ["name", "num_frames", "start_frame", "video"]
        assert spec["steps"] == ["cut"]

    def test_catalog_lists_block_reports_the_same_fields(self):
        from dw.server.catalog_shape import derive_catalog_metadata

        lists = derive_catalog_metadata(load_definition())["lists"]
        assert lists["shots"]["fields"] == [
            "name",
            "num_frames",
            "start_frame",
            "video",
        ]
        assert lists["shots"]["entries"] == 3

    def test_a_misspelled_key_warns_at_its_entry(self):
        shots = ["asset:a.mp4", {"video": "asset:b.mp4", "start_frmae": 3}]
        warnings = entry_field_warnings(load_definition(), {"shots": shots})
        assert len(warnings) == 1
        assert warnings[0].startswith("arguments.shots[1]:")
        assert "'start_frmae'" in warnings[0]
        assert "start_frame" in warnings[0]

    def test_a_correct_object_entry_does_not_warn(self):
        shots = [{"name": "x", "video": "asset:b.mp4", "num_frames": 3}]
        assert entry_field_warnings(load_definition(), {"shots": shots}) == []


class TestFileNamedSteps:
    def test_a_trim_of_a_file_is_file_named(self):
        steps = members(expanded(MIXED))
        assert file_named_steps(steps) == {"cut@0", "cut@1", "cut@tail"}

    def test_a_trim_of_a_previous_result_is_not(self):
        steps = [
            {
                "name": "trim@x",
                "task": {
                    "command": "trim_video",
                    "arguments": {"video": "previous_result:shot@0"},
                },
            },
            {
                "name": "trim@y",
                "task": {
                    "command": "trim_video",
                    "arguments": {"video": "asset:y.mp4"},
                },
            },
        ]
        assert file_named_steps(steps) == {"trim@y"}

    def test_other_commands_are_not(self):
        steps = [
            {
                "name": "edit",
                "task": {
                    "command": "concat_videos",
                    "arguments": {"videos": "asset:a.mp4"},
                },
            },
            {"name": "gen", "pipeline": {"type": "X"}},
        ]
        assert file_named_steps(steps) == frozenset()

    def test_tolerates_missing_steps(self):
        assert file_named_steps(None) == frozenset()


class TestReferenceNames:
    def test_a_file_named_step_keeps_the_source_name(self):
        refs = ["previous_result:cut@0", "previous_result:other", "asset:x.mp4"]
        assert shot_reference_names(refs, frozenset({"cut@0"})) == [
            None,
            "other",
            None,
        ]

    def test_a_property_reference_to_a_file_named_step_keeps_it_too(self):
        refs = ["previous_result:cut@1.frames"]
        assert shot_reference_names(refs, frozenset({"cut@1"})) == [None]

    def test_default_names_every_step(self):
        assert shot_reference_names(["previous_result:cut@0"]) == ["cut@0"]


def frames(count):
    return [Image.new("RGB", (4, 4), (index, 0, 0)) for index in range(count)]


def clip(count, fps=24, sample_rate=48000):
    samples = frames_to_samples(count, fps, sample_rate)
    audio = numpy.zeros((1, samples), dtype=numpy.float32)
    return AudioVideo(frames(count), audio, sample_rate, fps=fps)


class TestJoinedShotsKeepFileNames:
    def trims(self, tmp_path):
        sources = {"shot_1.mp4": clip(30), "shot_2.mp4": clip(30)}
        out = []
        for name, source in sources.items():
            path = str(tmp_path / name)
            with patch("dw.tasks.trim.load_audio_video", return_value=source):
                out.append(trim_video(path, 6, 12))
        return out

    def test_the_trim_of_each_file_is_named_after_it(self, tmp_path):
        trims = self.trims(tmp_path)
        assert [t.shots[0]["name"] for t in trims] == ["shot_1.mp4", "shot_2.mp4"]
        assert all(t.shots[0]["num_frames"] == 12 for t in trims)

    def test_the_run_names_keep_the_files_when_the_steps_are_file_named(self, tmp_path):
        steps = members(expanded(["asset:shot_1.mp4", "asset:shot_2.mp4"]))
        file_named = file_named_steps(steps)
        references = ["previous_result:cut@0", "previous_result:cut@1"]

        joined = concat_videos(self.trims(tmp_path), fps=24)
        result = Result({})
        result.add_result(joined)
        name_unsaved_shots(result, references, file_named)
        assert [s["name"] for s in result.get_artifacts()[0].shots] == [
            "shot_1.mp4",
            "shot_2.mp4",
        ]

    def test_step_shots_keeps_the_file_names_too(self, tmp_path):
        steps = members(expanded(["asset:shot_1.mp4", "asset:shot_2.mp4"]))
        file_named = file_named_steps(steps)
        references = ["previous_result:cut@0", "previous_result:cut@1"]
        joined = concat_videos(self.trims(tmp_path), fps=24)
        saved = {"out.mp4": joined.shots}

        shots = step_shots(saved, ["out.mp4"], references, file_named)
        assert [s["name"] for s in shots] == ["shot_1.mp4", "shot_2.mp4"]

    def test_without_file_named_the_step_names_win(self, tmp_path):
        references = ["previous_result:cut@0", "previous_result:cut@1"]
        joined = concat_videos(self.trims(tmp_path), fps=24)
        shots = step_shots({"out.mp4": joined.shots}, ["out.mp4"], references)
        assert [s["name"] for s in shots] == ["cut@0", "cut@1"]


def test_an_entry_past_the_limit_is_refused():
    from dw.for_each import MAX_FOR_EACH_ENTRIES, ForEachError

    with pytest.raises(ForEachError):
        expanded([f"asset:s{i}.mp4" for i in range(MAX_FOR_EACH_ENTRIES + 1)])
