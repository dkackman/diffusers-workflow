"""A list a caller's variable feeds is refused where they wrote it (#2178)."""

import json
from pathlib import Path

import pytest

from dw.server.admission import workflow_from_definition

TEMPLATE = Path(__file__).parent.parent / "workflows/templates/assemble-and-score.json"
CLIP = "asset:a.mp4"


def errors_for(tmp_path, arguments=None, definition=None):
    definition = definition or json.loads(TEMPLATE.read_text())
    workflow = workflow_from_definition(definition, str(tmp_path), None, None)
    return workflow.validation_errors(arguments=arguments)


@pytest.mark.parametrize(
    "shots, fragment",
    [([CLIP] * 33, "33 entries; the limit is 32"), ([], "empty list")],
)
def test_a_supplied_list_is_refused_at_its_argument(tmp_path, shots, fragment):
    errors = errors_for(tmp_path, {"shots": shots})
    assert [e["path"] for e in errors] == ["arguments.shots"]
    assert fragment in errors[0]["message"]
    assert "variable 'shots'" in errors[0]["message"]
    assert errors[0]["variable"] == "shots"


def test_a_stored_default_is_refused_at_the_variable(tmp_path):
    definition = json.loads(TEMPLATE.read_text())
    definition["variables"]["shots"] = []
    errors = errors_for(tmp_path, definition=definition)
    assert [e["path"] for e in errors] == ["variables.shots"]


@pytest.mark.parametrize(
    "entry", [{"start_frame": 24, "num_frames": 31}, {"name": "tail"}]
)
def test_an_object_entry_without_video_is_refused(tmp_path, entry):
    errors = errors_for(tmp_path, {"shots": [CLIP, entry]})
    assert [e["path"] for e in errors] == ["arguments.shots[1]"]
    assert "no 'video' field" in errors[0]["message"]


def test_a_location_object_is_still_a_whole_entry(tmp_path):
    errors = errors_for(tmp_path, {"shots": [{"location": "a.mp4", "name": "x"}]})
    assert not any("field" in e["message"] for e in errors)
