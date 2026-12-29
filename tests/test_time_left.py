"""`progress.time_left` (#2310, dw/server/time_left.py): what a running job
has left, from the pieces it has already finished."""

import time
from unittest.mock import patch

import pytest

from dw.events import RunContext
from dw.server.job_record import CANCELLED, FAILED, RUNNING, SUCCEEDED, Job
from dw.server.time_left import TimeLeft
from tests.test_events import _run


class Run:
    """A job's events on a clock the test moves."""

    def __init__(self, *steps):
        self.now = 1000.0
        self.tracker = TimeLeft()
        self.say(
            "workflow_start",
            step_kinds=[
                {"step": name, "kind": kind, "frames": frames}
                for name, kind, frames in steps
            ],
        )

    def say(self, event, **data):
        self.tracker.note({"event": event, **data}, self.now)
        return self

    def wait(self, seconds):
        self.now += seconds
        return self

    def start(self, name, iterations=1, **data):
        self.say("step_start", step=name, **data)
        return self.iteration(1, iterations)

    def iteration(self, number, total):
        return self.say(
            "iteration_start", step="s", iteration=number, total_iterations=total
        )

    def segment(self, number, total, frames=None, ahead=None, attempt=1):
        return self.say(
            "segment_start",
            step="take",
            segment=number,
            total_segments=total,
            frames=frames,
            frames_ahead=ahead,
            attempt=attempt,
        )

    def end(self, name, **data):
        return self.say("step_end", step=name, **data)

    def piece(self, name, seconds, **data):
        return self.start(name).wait(seconds).end(name, **data)

    def passes(self, first, gaps, lead_in=0):
        """One denoise loop."""
        self.wait(lead_in + first)
        self.say("pipeline_step", step=1, total_steps=9, first_pass_s=first)
        for number, gap in enumerate(gaps, 2):
            self.wait(gap).say("pipeline_step", step=number, total_steps=9)
        return self

    @property
    def left(self):
        return self.tracker.time_left(self.now)

    @property
    def seconds(self):
        return self.left and self.left["seconds"]


def members(count, group="shots", kind="pipeline", frames=None):
    return [(f"{group}@{n}", kind, frames) for n in range(1, count + 1)]


# Members


def test_a_list_is_paced_by_its_finished_members():
    run = Run(*members(4))
    run.start("shots@1").wait(100)
    assert run.left is None
    run.end("shots@1")
    assert run.left == {
        "seconds": 300,
        "basis": "members",
        "finished": 1,
        "total": 4,
        "not_counted": [],
    }
    run.start("shots@2").wait(40)
    assert run.seconds == 260
    run.wait(60).end("shots@2").piece("shots@3", 400)
    # the median of 100, 100 and 400
    assert run.seconds == 100 and run.left["finished"] == 3


def test_a_running_piece_past_its_pace_counts_nothing_and_the_last_is_null():
    run = Run(*members(3)).piece("shots@1", 100)
    run.start("shots@2").wait(500)
    assert run.seconds == 100
    run.end("shots@2").start("shots@3").wait(299)
    assert run.seconds == 1
    run.wait(1)
    assert run.left is None
    run.wait(500)
    assert run.left is None
    run.end("shots@3")
    assert run.left is None


def test_members_are_weighted_by_frames_only_when_every_count_is_known():
    known = Run(
        ("shots@1", "pipeline", 50),
        ("shots@2", "pipeline", 100),
        ("shots@3", "pipeline", 200),
    ).piece("shots@1", 100)
    assert known.seconds == 600
    unknown = Run(
        ("shots@1", "pipeline", 50),
        ("shots@2", "pipeline", 100),
        ("shots@3", "pipeline", None),
    ).piece("shots@1", 100)
    assert unknown.seconds == 200


def test_a_reused_member_sets_no_pace_and_drops_out():
    run = Run(*members(4)).piece("shots@1", 1, reused=True)
    assert run.left is None
    run.piece("shots@2", 100)
    assert run.left["seconds"] == 200
    assert (run.left["finished"], run.left["total"]) == (1, 3)
    run.piece("shots@3", 1, reused=True)
    assert run.left["seconds"] == 100
    assert (run.left["finished"], run.left["total"]) == (1, 2)


def test_a_wholly_reused_run_never_shows_a_figure():
    run = Run(*members(3))
    for name in ("shots@1", "shots@2", "shots@3"):
        run.piece(name, 5, reused=True)
        assert run.left is None


# What is ahead


def test_a_utility_task_ahead_is_named_and_null_while_it_runs():
    run = Run(*members(2), ("join", "task", None)).piece("shots@1", 100)
    assert run.seconds == 100 and run.left["not_counted"] == ["join"]
    run.piece("shots@2", 100)
    assert run.left is None
    run.start("join").wait(5)
    assert run.left is None


def test_a_list_of_tasks_ahead_is_named_once_by_its_group():
    run = Run(*members(2), *members(3, "titles", "task")).piece("shots@1", 100)
    assert run.left["not_counted"] == ["titles"]


def test_a_task_running_before_measured_work_is_still_not_counted():
    run = Run(
        ("shots@1", "pipeline", None),
        ("level", "task", None),
        ("shots@2", "pipeline", None),
    ).piece("shots@1", 100)
    run.start("level").wait(5)
    assert run.seconds == 100 and run.left["not_counted"] == ["level"]


@pytest.mark.parametrize("kind", ["pipeline", "workflow"])
def test_an_unpaced_pipeline_or_workflow_ahead_is_null_until_reached(kind):
    run = Run(("cover", kind, None), *members(2), ("poster", kind, None))
    run.piece("cover", 50).piece("shots@1", 100)
    assert run.left is None
    run.piece("shots@2", 100).start("poster").wait(5)
    assert run.left is None

    run = Run(("cover", kind, None), *members(2)).piece("cover", 50)
    assert run.left is None
    run.piece("shots@1", 100)
    assert run.seconds == 100


def test_one_step_with_no_repeated_part_is_null_throughout():
    run = Run(("image", "pipeline", None)).start("image")
    assert run.left is None
    run.passes(5, [1, 1])
    assert run.left is None
    run.end("image")
    assert run.left is None


def test_a_start_that_names_no_kinds_is_null():
    run = Run()
    run.tracker = TimeLeft()
    run.say("workflow_start", steps=["shots@1", "shots@2"]).piece("shots@1", 10)
    assert run.left is None


# Loading and the first pass


def test_loading_is_left_out_of_a_piece():
    run = Run(*members(3))
    run.say("step_start", step="shots@1").say("phase", phase="loading").wait(200)
    run.say("download_progress").wait(100)
    run.say("phase", phase="loading", detail="vae").wait(100)
    run.iteration(1, 1).wait(50).end("shots@1")
    assert run.seconds == 100
    # and out of the running one's elapsed time, during the load and after
    run.say("step_start", step="shots@2").wait(10)
    run.say("phase", phase="loading").wait(500)
    assert run.seconds == 90
    run.iteration(1, 1).wait(10)
    assert run.seconds == 80


def test_a_task_that_loads_inside_its_work_sets_no_pace():
    run = Run(*members(3, "songs", "task")).start("songs@1")
    run.say("phase", phase="loading").wait(300).end("songs@1")
    assert run.left is None
    run.piece("songs@2", 40)
    assert run.seconds == 40 and run.left["finished"] == 2


def test_a_mid_work_load_that_reaches_the_save_sets_no_pace():
    run = Run(*members(3, "songs", "task")).start("songs@1")
    run.say("phase", phase="loading").wait(300)
    run.say("phase", phase="saving").wait(1).end("songs@1")
    assert run.left is None


def test_the_first_pass_counts_as_the_median_pass():
    run = Run(("take", "pipeline", None)).start("take").segment(1, 3)
    # 20 s of encoding, 550 s for the first pass, 47 s for the others
    run.passes(550, [47, 40, 60], lead_in=20).segment(2, 3)
    assert run.seconds == 2 * (20 + 47 + 147)
    # the running piece's own slow first pass is taken out as well, once a
    # second pass says what one takes
    run.passes(200, [50])
    assert run.seconds == 214 + (214 - 100)


def test_each_denoise_loop_replaces_its_own_first_pass():
    run = Run(*members(2)).start("shots@1")
    run.passes(100, [10, 10]).passes(50, [5, 5]).end("shots@1")
    assert run.seconds == 30 + 15


def test_a_lone_pass_is_left_as_it_is():
    run = Run(*members(2)).start("shots@1").passes(100, []).end("shots@1")
    assert run.seconds == 100


# Segments


def test_a_chained_take_is_paced_by_its_segments():
    run = Run(("take", "pipeline", None)).start("take").segment(1, 4)
    assert run.left is None
    run.wait(100).segment(2, 4)
    assert run.left == {
        "seconds": 300,
        "basis": "segments",
        "finished": 1,
        "total": 4,
        "not_counted": [],
    }
    run.wait(100).segment(3, 4).wait(100).segment(4, 4).wait(30)
    assert run.seconds == 70 and run.left["finished"] == 3


def test_segments_are_weighted_by_frames_when_all_are_known():
    run = Run(("take", "pipeline", None)).start("take").segment(1, 3, 50, 150)
    run.wait(100).segment(2, 3, 100, 50)
    assert run.seconds == 300
    run = Run(("take", "pipeline", None)).start("take").segment(1, 3, 50, None)
    run.wait(100).segment(2, 3, 100, None)
    assert run.seconds == 200


def test_a_new_attempt_restarts_the_running_segments_clock():
    run = Run(("take", "pipeline", None)).start("take").segment(1, 3)
    run.wait(100).segment(2, 3).wait(90)
    assert run.seconds == 110
    run.segment(2, 3, attempt=2)
    assert run.seconds == 200 and run.left["finished"] == 1
    # the segment's pace is its last attempt's
    run.wait(100).segment(3, 3)
    assert run.seconds == 100


def test_a_chained_take_inside_a_list():
    run = Run(*members(2)).start("shots@1").segment(1, 2)
    run.wait(100).segment(2, 2)
    # the second member has no pace of its own yet
    assert run.left is None
    run.wait(100).end("shots@1")
    assert run.seconds == 200 and run.left["basis"] == "members"
    # its first segment is paced by the first member's segments
    run.start("shots@2").segment(1, 2).wait(20)
    assert run.seconds == 180
    assert (run.left["finished"], run.left["total"]) == (1, 2)


# Iterations


def test_iterations_are_paced_when_there_are_several():
    run = Run(("images", "pipeline", None)).start("images", iterations=3).wait(10)
    assert run.left is None
    run.iteration(2, 3).wait(4)
    assert run.left == {
        "seconds": 16,
        "basis": "iterations",
        "finished": 1,
        "total": 3,
        "not_counted": [],
    }


def test_a_chain_per_iteration_waits_for_a_whole_iteration():
    run = Run(("takes", "pipeline", None)).start("takes", iterations=2)
    run.segment(1, 2).wait(100).segment(2, 2)
    assert run.left is None
    run.wait(100).iteration(2, 2).segment(1, 2).wait(150)
    # nothing is left of the segment past its pace, all of the next
    assert run.seconds == 100 and run.left["basis"] == "iterations"


# Composed workflows


def test_composed_members_are_paced_whole_and_their_inner_steps_are_not_pieces():
    run = Run(*members(3, "episode", "workflow"))
    for name, seconds in (("episode@1", 60), ("episode@2", 60)):
        run.say("step_start", step=name)
        run.say(
            "workflow_start",
            step_kinds=[{"step": "episode@3", "kind": "task", "frames": None}],
        )
        run.say("step_start", step="inner", parent_step=name).iteration(1, 4)
        run.wait(seconds / 2).iteration(2, 4).wait(seconds / 2)
        if name == "episode@1":
            assert run.left is None
        run.say("step_end", step="inner", parent_step=name)
        run.end(name)
    assert run.seconds == 60
    assert run.left["basis"] == "members" and run.left["finished"] == 2


# On the job


def clocked_job(events):
    """A running job fed (seconds, event) pairs, and the clock it read."""
    job = Job({"workflow_name": "take"})
    job.status, job.started_at = RUNNING, 1000.0
    seen = []
    for at, event in events:
        with patch.object(time, "time", return_value=1000.0 + at):
            job.add_event(event)
            seen.append((job.events[-1], job.progress()))
    return job, seen


def _take(total=3):
    kinds = [{"step": "take", "kind": "pipeline", "frames": None}]
    yield 0, {"event": "workflow_start", "steps": ["take"], "step_kinds": kinds}
    yield 0, {"event": "step_start", "step": "take", "index": 0, "total_steps": 1}
    yield 0, {"event": "iteration_start", "iteration": 1, "total_iterations": 1}
    for number in range(1, total + 1):
        yield (
            (number - 1) * 100,
            {
                "event": "segment_start",
                "step": "take",
                "segment": number,
                "total_segments": total,
                "frames": 9,
                "frames_ahead": 9 * (total - number),
                "attempt": 1,
            },
        )


def test_the_stamped_figure_is_the_one_progress_gives_at_that_moment():
    job, seen = clocked_job(_take())
    stamped = [
        (event["time_left_seconds"], progress["time_left"])
        for event, progress in seen
        if event["event"] == "segment_start"
    ]
    assert stamped[0] == (None, None)
    assert [seconds for seconds, _ in stamped[1:]] == [200, 100]
    assert all(seconds == left["seconds"] for seconds, left in stamped[1:])


@pytest.mark.parametrize("status", [SUCCEEDED, FAILED, CANCELLED])
def test_a_job_that_is_not_running_has_no_figure(status):
    job, seen = clocked_job(_take())
    assert seen[-1][1]["time_left"] is not None
    job.finish(status)
    progress = job.progress()
    assert progress is None or progress["time_left"] is None


def test_a_list_run_through_the_engine_paces_itself(tmp_path):
    """The real step loop's events, folded by the job as the worker's are."""
    definition = {
        "id": "listed",
        "steps": [
            {
                "name": "shots",
                "for_each": [{"prompt": "a"}, {"prompt": "b"}, {"prompt": "c"}],
                "pipeline": {
                    "configuration": {
                        "component_type": "{FakePipeline}",
                        "no_generator": True,
                    },
                    "from_pretrained_arguments": {"model_name": "model"},
                    "arguments": {"prompt": "item:prompt", "num_inference_steps": 3},
                },
                "result": {"content_type": "image/png"},
            }
        ],
    }
    job = Job({"workflow_name": "listed"})
    job.status = RUNNING
    clock = [5000.0]
    job.started_at = clock[0]
    seen = []

    def receive(event):
        if event["event"] == "step_end":
            clock[0] += 10
        with patch.object(time, "time", return_value=clock[0]):
            job.add_event(event)
            seen.append((event, job.progress()["time_left"]))

    _run(str(tmp_path), definition, RunContext(on_event=receive))

    (start,) = [event for event, _ in seen if event["event"] == "workflow_start"]
    assert [kind["kind"] for kind in start["step_kinds"]] == ["pipeline"] * 3
    left = [left for event, left in seen if event["event"] == "step_end"]
    assert [entry and entry["seconds"] for entry in left] == [20, 10, None]
    assert [entry["finished"] for entry in left[:2]] == [1, 2]
    assert left[0]["basis"] == "members" and left[0]["total"] == 3
