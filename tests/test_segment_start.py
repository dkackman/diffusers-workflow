"""The `segment_start` event a chained take sends before each segment it
renders, and the step kinds `workflow_start` names (#2310)."""

import pytest

from dw.events import RunContext, activate_context, deactivate_context
from dw.pipeline_processors.chain import run_chain
from dw.pipeline_processors.timing import first_pass_field, mark, step_timer
from dw.workflow_run import _step_kind
from tests import test_chain_reroll as reroll
from tests import test_chain_resume as resume
from tests.test_chain import FakePipeline
from tests.test_chain_resume import outputs  # noqa: F401 - a fixture


@pytest.fixture
def events():
    seen = []
    token = activate_context(RunContext(on_event=seen.append))
    yield seen
    deactivate_context(token)


def _starts(events, *fields):
    return [
        tuple(event[field] for field in fields)
        for event in events
        if event["event"] == "segment_start"
    ]


COUNT = ("segment", "total_segments")


def test_each_segment_says_its_place_and_the_frames_ahead(outputs, events):  # noqa: F811
    pipeline = resume._pipeline(outputs, resume.FIRST_RUN, resume._factory())
    with step_timer({"name": "take", "pipeline": {}}):
        run_chain(pipeline, resume._chain(), resume._arguments())

    assert _starts(events, *COUNT) == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert _starts(events, "step", "attempt") == [("take", 1)] * 4
    assert _starts(events, "frames", "frames_ahead") == [
        (9, 27),
        (9, 18),
        (9, 9),
        (9, 0),
    ]


def test_stop_after_counts_only_the_segments_it_renders(outputs, events):  # noqa: F811
    pipeline = resume._pipeline(outputs, resume.FIRST_RUN, resume._factory())
    run_chain(pipeline, resume._chain(stop_after=2), resume._arguments())

    assert _starts(events, *COUNT, "frames_ahead") == [(1, 2, 9), (2, 2, 0)]


def test_kept_segments_are_not_counted(outputs, events):  # noqa: F811
    hint = resume._dead_run(outputs, events)
    events.clear()
    pipeline = resume._pipeline(outputs, resume.SECOND_RUN, resume._factory())
    run_chain(
        pipeline, resume._chain(resume_from=hint["resume_from"]), resume._arguments()
    )

    assert _starts(events, *COUNT, "frames_ahead") == [(1, 2, 9), (2, 2, 0)]


def test_a_re_roll_is_another_attempt_at_the_same_segment(events):
    pipeline = FakePipeline(reroll._output({1}))
    run_chain(pipeline, reroll._chain(), {"num_frames": 8, "seed": 5})

    assert _starts(events, "segment", "attempt") == [(1, 1), (2, 1), (2, 2), (3, 1)]


@pytest.mark.parametrize(
    "step, kind, frames",
    [
        ({"pipeline": {"arguments": {"num_frames": 97}}}, "pipeline", 97),
        ({"pipeline": {"arguments": {"num_frames": True}}}, "pipeline", None),
        ({"pipeline_reference": {"reference_name": "a"}}, "pipeline", None),
        (
            {"pipeline": {"chain": {"segments": 3}, "arguments": {"num_frames": 97}}},
            "pipeline",
            None,
        ),
        ({"task": {"command": "x", "arguments": {"num_frames": 9}}}, "task", None),
        ({"workflow": {"path": "builtin:x"}}, "workflow", None),
    ],
)
def test_a_step_says_its_kind_and_a_plain_frame_count(step, kind, frames):
    assert _step_kind({"name": "s", **step}) == {
        "step": "s",
        "kind": kind,
        "frames": frames,
    }


def test_only_a_calls_first_pass_carries_its_seconds():
    assert first_pass_field() == {}
    with step_timer({"name": "s", "pipeline": {}}):
        for _ in range(2):
            mark("call_started")
            mark("denoise_started")
            mark("pass_ended")
            assert first_pass_field()["first_pass_s"] >= 0
            mark("pass_ended")
            assert first_pass_field() == {}
        # a call whose denoise start nothing marked says nothing
        mark("call_started")
        mark("pass_ended")
        assert first_pass_field() == {}
