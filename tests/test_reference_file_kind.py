"""A reference's from_file of the wrong media kind is refused at validation (#2164)."""

import pytest

from dw.video_extensions import reference_file_errors
from dw.workflow import workflow_from_definition

H3 = "diffusers.modular_pipelines.minimax_h3.MiniMaxH3"
TEMPLATE = "workflows/templates/minimax/reference-to-video.json"


def _definition(kind, value):
    entry = {"reference_type": f"{H3}{kind}Reference", "from_file": value}
    return {
        "steps": [{"name": "s", "pipeline": {"arguments": {"references": [entry]}}}]
    }


@pytest.mark.parametrize(
    "kind, value",
    [
        ("Audio", "asset:qa/hal.jpg"),
        ("Image", "asset:qa/hal.wav"),
        ("Image", "asset:qa/hal.mp4"),
        ("Video", "asset:qa/hal.png"),
        ("Video", "output:run/hal.wav"),
    ],
)
def test_the_wrong_kind_is_refused(kind, value):
    errors = reference_file_errors(_definition(kind, value))
    assert [e["path"] for e in errors] == [
        "steps[0].pipeline.arguments.references[0].from_file"
    ]
    assert value in errors[0]["message"]


@pytest.mark.parametrize(
    "kind, value",
    [
        ("Audio", "asset:qa/hal.wav"),
        ("Audio", "asset:qa/hal.mp4"),
        ("Audio", "asset:qa/hal.m4a"),
        ("Audio", "https://example.com/hal.jpg"),
        ("Audio", "previous_result:draw"),
        ("Image", "asset:qa/hal.jpg"),
        ("Video", "asset:qa/hal.mp4"),
        ("Video", "asset:qa/hal.gif"),
    ],
)
def test_a_readable_or_unknowable_file_passes(kind, value):
    assert reference_file_errors(_definition(kind, value)) == []


def test_the_template_names_the_variable_that_fed_it(tmp_path):
    """The issue's call, through validation_errors on the shipped template."""
    import json

    with open(TEMPLATE) as handle:
        definition = json.load(handle)
    workflow = workflow_from_definition(definition, str(tmp_path))
    errors = workflow.validation_errors(
        arguments={"voice": "asset:qa-cast/hal-portrait.jpg", "num_frames": 124}
    )
    mine = [e for e in errors if e.get("variable") == "voice"]
    assert len(mine) == 1, errors
    assert "audio reference" in mine[0]["message"]
