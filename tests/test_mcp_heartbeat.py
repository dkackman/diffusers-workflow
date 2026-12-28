"""The progress heartbeat a blocking wait sends (#1930, dw_mcp/heartbeat.py)."""

import pytest

pytest.importorskip("mcp", reason="the mcp extra is not installed")

from dw_mcp import diagnose, heartbeat  # noqa: E402
from dw_mcp.heartbeat import Heartbeat, progress_message  # noqa: E402
from dw_mcp.tools_jobs import reporter_for  # noqa: E402

from tests.test_mcp_diagnose import sequenced  # noqa: E402


def generating(denoise=None, step_index=1, since=6.0):
    progress = {
        "phase": "generating",
        "phase_detail": "MiniMax-H3",
        "step_index": step_index,
        "total_steps": 3,
        "denoise_total_steps": 30,
        "seconds_since_event": since,
    }
    if denoise is not None:
        progress["denoise_step"] = denoise
    return {"id": "job-1", "status": "running", "progress": progress}


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, progress, total, message):
        self.calls.append((progress, total, message))


def test_the_message_says_where_the_job_has_got_to():
    assert (
        progress_message(generating(denoise=14))
        == "generating (MiniMax-H3) step 2/3, denoise 14/30, 6s since event"
    )
    assert (
        progress_message(generating())
        == "generating (MiniMax-H3) step 2/3, denoise not started, 6s since event"
    )
    assert (
        progress_message({"status": "queued", "queue_position": 2})
        == "queued, position 2"
    )
    assert progress_message({"status": "running"}) == "running"


def test_a_silent_stretch_still_beats_at_the_heartbeat_spacing():
    """Nothing changes for a minute (a lead-in): a report at the first poll,
    then one per HEARTBEAT_SECONDS - never more often, never a gap longer."""
    clock, report = FakeClock(), Recorder()
    beat = Heartbeat(report, total=600, clock=clock)
    sent_at = []
    job = generating()
    for second in range(61):
        clock.now = float(second)
        before = len(report.calls)
        beat.beat(job, waited=float(second))
        if len(report.calls) > before:
            sent_at.append(second)
    assert sent_at == [0, 15, 30, 45, 60]
    progress = [call[0] for call in report.calls]
    assert progress == sorted(set(progress)), "progress must grow"
    assert {call[1] for call in report.calls} == {600}


def test_a_phase_change_sends_one_notification():
    clock, report = FakeClock(), Recorder()
    beat = Heartbeat(report, total=600, clock=clock)
    beat.beat(generating(), waited=0.0)
    clock.now = 1.0
    beat.beat(generating(), waited=1.0)
    assert len(report.calls) == 1, "nothing moved: no report"
    clock.now = 2.0
    beat.beat(generating(denoise=1), waited=2.0)
    clock.now = 3.0
    beat.beat(generating(denoise=1), waited=3.0)
    assert len(report.calls) == 2, "one report for the change, not one per poll"
    assert report.calls[1][2].startswith("generating (MiniMax-H3) step 2/3, denoise 1")


def test_a_failing_report_never_ends_the_wait():
    def broken(progress, total, message):
        raise RuntimeError("client went away")

    Heartbeat(broken, total=10).beat(generating(), waited=0.0)


def test_wait_for_job_reports_growing_progress_until_terminal(monkeypatch):
    monkeypatch.setattr(diagnose, "WAIT_POLL_SECONDS", 0.01)
    monkeypatch.setattr(heartbeat, "HEARTBEAT_SECONDS", 0.0)
    client, _ = sequenced(
        ("GET", "/api/jobs/job-1"),
        [
            generating(),
            generating(denoise=1),
            generating(denoise=2),
            {"id": "job-1", "status": "succeeded", "manifest": ["out.png"]},
        ],
    )
    report = Recorder()
    result = diagnose.wait_for_job(client, "job-1", timeout_seconds=30, report=report)
    assert result["status"] == "succeeded"
    assert len(report.calls) == 3, "one per non-terminal poll"
    progress = [call[0] for call in report.calls]
    assert progress == sorted(progress)
    assert {call[1] for call in report.calls} == {30}


def test_no_reporter_sends_nothing_and_changes_no_field(monkeypatch):
    monkeypatch.setattr(diagnose, "WAIT_POLL_SECONDS", 0.01)
    bodies = [
        generating(),
        {"id": "job-1", "status": "succeeded", "manifest": ["out.png"]},
    ]
    client, _ = sequenced(("GET", "/api/jobs/job-1"), bodies)
    plain = diagnose.wait_for_job(client, "job-1", timeout_seconds=30)
    client, _ = sequenced(("GET", "/api/jobs/job-1"), bodies)
    report = Recorder()
    reported = diagnose.wait_for_job(client, "job-1", timeout_seconds=30, report=report)
    plain.pop("waited_seconds")
    reported.pop("waited_seconds")
    assert plain == reported, "a heartbeat must not change the reply"


def test_a_handler_called_outside_a_request_gets_no_reporter():
    class NoRequest:
        @property
        def request_context(self):
            raise ValueError("Context is not available outside of a request")

    assert reporter_for(None, "wait_for_job") is None
    assert reporter_for(NoRequest(), "wait_for_job") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("with_token", [True, False])
async def test_the_tool_reports_only_to_a_client_that_asked(monkeypatch, with_token):
    """Through the real SDK, in process: a call with a progress callback (so a
    progressToken) gets notifications; one without gets none, and the same
    result."""
    from mcp.client import Client

    from dw_mcp.server import build_server

    monkeypatch.setattr(diagnose, "WAIT_POLL_SECONDS", 0.01)
    monkeypatch.setattr(heartbeat, "HEARTBEAT_SECONDS", 0.0)
    client, _ = sequenced(
        ("GET", "/api/jobs/job-1"),
        [
            generating(),
            generating(denoise=1),
            {"id": "job-1", "status": "succeeded", "manifest": ["out.png"]},
        ],
    )
    received = []

    async def on_progress(progress, total, message):
        received.append((progress, total, message))

    async with Client(build_server(client)) as session:
        result = await session.call_tool(
            "wait_for_job",
            {"job_id": "job-1", "timeout_seconds": 30},
            progress_callback=on_progress if with_token else None,
        )
    assert not result.is_error
    if with_token:
        assert len(received) == 2
        assert received[0][2] == (
            "generating (MiniMax-H3) step 2/3, denoise not started, 6s since event"
        )
    else:
        assert received == []


def test_the_time_left_figure_is_not_a_change_to_report():
    """It moves on every read, so counting it would send one per poll."""
    first, later = generating(denoise=3), generating(denoise=3)
    first["progress"]["time_left"] = None
    later["progress"]["time_left"] = {"seconds": 90, "basis": "segments"}

    assert heartbeat._change_key(first) == heartbeat._change_key(later)
