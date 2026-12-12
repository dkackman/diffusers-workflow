"""A video file named for an image argument is refused at validate (#1892)."""

import pytest

from dw.video_extensions import image_extension_errors


def wf(arguments, command="resize_rescale"):
    return {
        "steps": [{"name": "s", "task": {"command": command, "arguments": arguments}}]
    }


@pytest.mark.parametrize("value", ["clip.mp4", "ep.MOV"])
def test_video_in_image_argument_refused(value):
    errors = image_extension_errors(wf({"image": value}))
    assert [e["path"] for e in errors] == ["steps[0].task.arguments.image"]
    assert "video" in errors[0]["message"]


def test_other_image_suffix_key_refused():
    assert image_extension_errors(wf({"last_image": "a.mp4"}))


@pytest.mark.parametrize(
    "arguments",
    [
        {"image": "a.png"},
        {"image": "previous_result:x"},
        {"image": "https://h/x.mp4"},
        {"image": {"media_type": "video", "location": "a.mp4"}},
        {"video": "a.mp4"},
    ],
)
def test_valid_or_unknown_passes(arguments):
    assert image_extension_errors(wf(arguments)) == []


def test_template_refuses_video_landing_still(tmp_path):
    from dw.validation import workflow_errors
    from dw.workflow import workflow_from_file

    template = workflow_from_file(
        "workflows/templates/minimax/turn-away-reset.json", str(tmp_path)
    )
    errors = workflow_errors(
        template,
        {
            "segment": "s.mp4",
            "reference": "p.jpg",
            "landing_still": "ep.mp4",
        },
    )
    assert any("ep.mp4" in str(e) and "video" in str(e) for e in errors), errors


def test_declared_still_argument_refused_under_its_task():
    """analyze_face_drift's `reference` loads a still under another name (#1893)."""
    import dw.tasks.task  # noqa: F401 - registers every command

    refused = image_extension_errors(
        wf({"video": "a.mp4", "reference": "p.mp4"}, "analyze_face_drift")
    )
    assert [e["path"] for e in refused] == ["steps[0].task.arguments.reference"]
    assert (
        image_extension_errors(
            wf({"video": "a.mp4", "reference": "p.png"}, "analyze_face_drift")
        )
        == []
    )
    # the same name on a task that does not declare it is left alone
    assert image_extension_errors(wf({"reference": "p.mp4"}, "measure_sync")) == []
