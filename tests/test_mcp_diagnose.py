"""Running and diagnosing jobs. The gate on run_workflow is the point: a
run costs GPU time on an engine that runs one job at a time."""

import json
import time

import httpx
import pytest

from dw_mcp import catalog, diagnose
from dw_mcp.client import DwApiError, DwClient

WORKFLOW = {"id": "w", "steps": []}
SUBMITTED = {"id": "job-1", "status": "queued", "queue_position": 2}


def scripted(routes):
    seen = []

    def handler(request):
        key = (request.method, request.url.path)
        seen.append(
            {
                "key": key,
                "body": request.read(),
                "params": dict(request.url.params),
                "url": str(request.url),
            }
        )
        if key not in routes:
            return httpx.Response(404, json={"detail": f"unrouted {key}"})
        status, body = routes[key]
        return httpx.Response(status, json=body)

    return DwClient(transport=httpx.MockTransport(handler)), seen


def submitting():
    return scripted({("POST", "/api/jobs"): (201, SUBMITTED)})


def test_run_refuses_without_an_acknowledged_cost():
    """The client-agnostic floor of the confirm gate. Claude Code does not
    implement MCP elicitation today, so this is what actually fires."""
    client, seen = submitting()

    with pytest.raises(DwApiError) as caught:
        diagnose.run_workflow(client, workflow_path="w.json")

    assert "acknowledged_cost" in str(caught.value)
    assert seen == [], "nothing may be queued before the cost is acknowledged"


def test_run_submits_once_the_cost_is_acknowledged():
    client, seen = submitting()

    result = diagnose.run_workflow(
        client, workflow_path="w.json", acknowledged_cost=True
    )

    assert result["job_id"] == "job-1"
    assert result["status"] == "queued"
    assert result["queue_position"] == 2
    # A generation takes minutes and no MCP client holds a call open: the
    # contract is submit-then-poll, so one request goes out and the answer
    # names the tool to poll with
    assert [entry["key"] for entry in seen] == [("POST", "/api/jobs")]
    assert "get_job_events" in result["next"]


def test_run_sends_an_inline_workflow_when_given_one():
    client, seen = submitting()

    diagnose.run_workflow(client, inline_workflow=WORKFLOW, acknowledged_cost=True)

    assert b'"workflow"' in seen[0]["body"]


def test_run_never_sends_base_dir():
    """base_dir decides where an inline workflow's relative paths resolve -
    a path-authority parameter the tool surface deliberately withholds."""
    client, seen = submitting()

    diagnose.run_workflow(client, inline_workflow=WORKFLOW, acknowledged_cost=True)

    assert b"base_dir" not in seen[0]["body"]


def test_run_refuses_both_workflow_sources():
    client, seen = submitting()

    with pytest.raises(DwApiError, match="exactly one"):
        diagnose.run_workflow(
            client,
            workflow_path="w.json",
            inline_workflow=WORKFLOW,
            acknowledged_cost=True,
        )
    assert seen == []


def test_run_refuses_neither_workflow_source():
    client, seen = submitting()

    with pytest.raises(DwApiError, match="exactly one"):
        diagnose.run_workflow(client, acknowledged_cost=True)
    assert seen == []


def test_run_passes_variable_overrides():
    client, seen = submitting()

    diagnose.run_workflow(
        client,
        workflow_path="w.json",
        arguments={"prompt": "a cat"},
        acknowledged_cost=True,
    )

    assert b"a cat" in seen[0]["body"]


def test_get_job_returns_the_detail_payload():
    client, _seen = scripted(
        {
            ("GET", "/api/jobs/job-1"): (
                200,
                {"id": "job-1", "status": "failed", "error": "CUDA out of memory"},
            )
        }
    )

    assert diagnose.get_job(client, "job-1")["error"] == "CUDA out of memory"


def test_get_job_events_pages_from_the_event_log():
    client, seen = scripted(
        {
            ("GET", "/api/jobs/job-1/event-log"): (
                200,
                {
                    "id": "job-1",
                    "status": "running",
                    "events": [{"seq": 3, "event": "phase"}],
                    "last_seq": 3,
                    "truncated": True,
                    "note": None,
                },
            )
        }
    )

    result = diagnose.get_job_events(client, "job-1", after=2, limit=50)

    assert seen[0]["params"] == {"after": "2", "limit": "50"}
    assert result["last_seq"] == 3
    assert result["truncated"] is True


def test_get_job_events_defaults_to_the_whole_log():
    client, seen = scripted(
        {("GET", "/api/jobs/job-1/event-log"): (200, {"events": [], "last_seq": -1})}
    )

    diagnose.get_job_events(client, "job-1")

    assert seen[0]["params"]["after"] == "-1"
    assert "kinds" not in seen[0]["params"]


def test_get_job_events_forwards_kinds():
    client, seen = scripted(
        {("GET", "/api/jobs/job-1/event-log"): (200, {"events": [], "last_seq": -1})}
    )

    diagnose.get_job_events(client, "job-1", kinds=["log", "warning"])

    assert "kinds=log" in seen[0]["url"] and "kinds=warning" in seen[0]["url"]


def test_cancel_rerun_and_move_call_their_routes():
    client, seen = scripted(
        {
            ("POST", "/api/jobs/job-1/cancel"): (
                200,
                {"id": "job-1", "status": "cancelled"},
            ),
            ("POST", "/api/jobs/job-1/rerun"): (
                201,
                {"id": "job-2", "status": "queued"},
            ),
            ("POST", "/api/jobs/job-1/move"): (200, {"id": "job-1", "queue": []}),
        }
    )

    diagnose.cancel_job(client, "job-1")
    diagnose.rerun_job(client, "job-1", acknowledged_cost=True)
    diagnose.move_job(client, "job-1", "front")

    assert [entry["key"][1] for entry in seen] == [
        "/api/jobs/job-1/cancel",
        "/api/jobs/job-1/rerun",
        "/api/jobs/job-1/move",
    ]
    assert b"front" in seen[2]["body"]


def test_rerun_posts_argument_overrides():
    client, seen = scripted({("POST", "/api/jobs/job-1/rerun"): (201, {"id": "job-2"})})

    diagnose.rerun_job(
        client, "job-1", acknowledged_cost=True, arguments={"tier": "best"}
    )

    assert json.loads(seen[0]["body"])["arguments"] == {"tier": "best"}


def test_rerun_refuses_without_an_acknowledged_cost():
    """A rerun queues the same generation from a stored spec - the same GPU
    minutes on the same one-job-at-a-time engine. The gate on run_workflow
    would be pointless if a job id from list_jobs bought a way around it."""
    client, seen = scripted({("POST", "/api/jobs/job-1/rerun"): (201, {"id": "job-2"})})

    with pytest.raises(DwApiError) as caught:
        diagnose.rerun_job(client, "job-1")

    assert "acknowledged_cost" in str(caught.value)
    assert seen == [], "nothing may be queued before the cost is acknowledged"


def test_rerun_reuses_the_run_refusal_message():
    """One gate, one wording - a second message would drift from the first."""
    client, _seen = scripted({})

    with pytest.raises(DwApiError) as caught:
        diagnose.rerun_job(client, "job-1")

    assert str(caught.value) == diagnose.COST_REFUSAL


def test_rerun_submits_once_the_cost_is_acknowledged():
    client, seen = scripted(
        {("POST", "/api/jobs/job-1/rerun"): (201, {"id": "job-2", "status": "queued"})}
    )

    result = diagnose.rerun_job(client, "job-1", acknowledged_cost=True)

    assert result["id"] == "job-2"
    assert [entry["key"][1] for entry in seen] == ["/api/jobs/job-1/rerun"]


BATCH_ROUTE = ("POST", "/api/jobs/job-1/rerun-restart-batch")


def test_restart_batch_preview_passes_through_without_an_acknowledgement():
    """The batch form's preview is how its cost gets quoted, and the server
    queues nothing without consent - so the client gate lets it through
    where a single rerun is refused (#1266)."""
    preview = {"queued": [], "would_queue": [{"id": "job-1"}], "skipped": []}
    client, seen = scripted({BATCH_ROUTE: (200, preview)})

    result = diagnose.rerun_job(client, "job-1", restart_batch=True)

    assert result == preview
    assert [entry["key"] for entry in seen] == [BATCH_ROUTE]
    assert json.loads(seen[0]["body"] or b"{}").get("acknowledged_cost") in (
        None,
        False,
    ), "a preview must not carry an acknowledgement"


def test_restart_batch_sends_the_acknowledgement_to_queue():
    client, seen = scripted({BATCH_ROUTE: (200, {"queued": [], "skipped": []})})

    diagnose.rerun_job(client, "job-1", restart_batch=True, acknowledged_cost=True)

    assert json.loads(seen[0]["body"])["acknowledged_cost"] is True


@pytest.mark.parametrize(
    "override",
    [{"new_seed": True}, {"arguments": {"tier": "best"}}],
    ids=["new_seed", "arguments"],
)
@pytest.mark.parametrize("acknowledged", [False, True])
def test_restart_batch_refuses_overrides_before_any_request(override, acknowledged):
    client, seen = scripted({BATCH_ROUTE: (200, {})})

    with pytest.raises(DwApiError) as caught:
        diagnose.rerun_job(
            client,
            "job-1",
            restart_batch=True,
            acknowledged_cost=acknowledged,
            **override,
        )

    assert str(caught.value) == diagnose.RESTART_BATCH_OVERRIDE_REFUSAL
    assert seen == [], "a refused override must not reach the server"


def sequenced(route, bodies):
    """Like `scripted`, but one route replays a list of bodies in order -
    for a poller that expects the job to look different call to call. The
    last body repeats once the list runs out."""
    seen = []

    def handler(request):
        key = (request.method, request.url.path)
        seen.append({"key": key, "params": dict(request.url.params)})
        if key != route:
            return httpx.Response(404, json={"detail": f"unrouted {key}"})
        index = min(len(seen) - 1, len(bodies) - 1)
        return httpx.Response(200, json=bodies[index])

    return DwClient(transport=httpx.MockTransport(handler)), seen


def test_wait_for_job_returns_promptly_once_terminal(monkeypatch):
    """Two polls: running, then succeeded. Should return right after the
    second poll rather than waiting out the timeout."""
    monkeypatch.setattr(diagnose, "WAIT_POLL_SECONDS", 0.01)
    client, seen = sequenced(
        ("GET", "/api/jobs/job-1"),
        [
            {"id": "job-1", "status": "running"},
            {"id": "job-1", "status": "succeeded", "manifest": ["out.png"]},
        ],
    )

    result = diagnose.wait_for_job(client, "job-1", timeout_seconds=5)

    assert result["status"] == "succeeded"
    assert result["still_running"] is False
    assert result["job"]["manifest"] == ["out.png"]
    assert len(seen) == 2, "must not keep polling once the job is terminal"


def test_wait_for_job_reports_still_running_at_timeout(monkeypatch):
    """The job never finishes within the budget: returns still_running
    rather than hanging past timeout_seconds, and never oversleeps it."""
    monkeypatch.setattr(diagnose, "WAIT_POLL_SECONDS", 0.01)
    client, seen = sequenced(
        ("GET", "/api/jobs/job-1"), [{"id": "job-1", "status": "running"}]
    )

    started = time.monotonic()
    result = diagnose.wait_for_job(client, "job-1", timeout_seconds=0.03)
    elapsed = time.monotonic() - started

    assert result["status"] == "running"
    assert result["still_running"] is True
    assert "next" in result
    assert len(seen) >= 2, "should have polled more than once inside the budget"
    assert elapsed < 1, "must return once timeout_seconds elapses, not hang"


def test_wait_for_job_caps_the_timeout_it_is_given(monkeypatch):
    """A caller asking for an absurd timeout does not get an absurd wait -
    the value is clamped before it ever reaches the poll loop. The job never
    finishes, so only the cap can end the call."""
    monkeypatch.setattr(diagnose, "WAIT_POLL_SECONDS", 0.01)
    monkeypatch.setattr(diagnose, "MAX_WAIT_SECONDS", 0.05)
    client, seen = sequenced(
        ("GET", "/api/jobs/job-1"), [{"id": "job-1", "status": "running"}]
    )

    started = time.monotonic()
    result = diagnose.wait_for_job(client, "job-1", timeout_seconds=10_000)
    elapsed = time.monotonic() - started

    assert result["still_running"] is True
    assert elapsed < 2, "the cap, not the requested 10,000s, bounds the wait"
    assert len(seen) >= 2, "it still polls inside the capped budget"


def test_wait_for_job_says_when_it_capped_the_timeout(monkeypatch):
    """Asking for ten minutes gets a minute. The reply has to say so - a
    caller cannot otherwise tell a capped return from an elapsed one, and
    would read "still running after 600s" into a job that had 59s of wait."""
    monkeypatch.setattr(diagnose, "WAIT_POLL_SECONDS", 0.01)
    monkeypatch.setattr(diagnose, "MAX_WAIT_SECONDS", 0.03)
    client, _seen = sequenced(
        ("GET", "/api/jobs/job-1"), [{"id": "job-1", "status": "running"}]
    )

    result = diagnose.wait_for_job(client, "job-1", timeout_seconds=600)

    assert result["still_running"] is True
    assert result["timeout_capped"] is True
    assert result["timeout_requested_seconds"] == 600
    assert result["timeout_applied_seconds"] == 0.0
    assert result["waited_seconds"] >= 0
    assert "600" in result["next"], "the reply names what was asked for"


def test_wait_for_job_reports_an_uncapped_budget_honestly(monkeypatch):
    """Under the cap, nothing was capped - and the same fields are present
    on a terminal return, so a caller reads them without branching."""
    monkeypatch.setattr(diagnose, "WAIT_POLL_SECONDS", 0.01)
    client, _seen = sequenced(
        ("GET", "/api/jobs/job-1"), [{"id": "job-1", "status": "succeeded"}]
    )

    result = diagnose.wait_for_job(client, "job-1", timeout_seconds=5)

    assert result["timeout_capped"] is False
    assert result["timeout_applied_seconds"] == 5.0
    assert result["timeout_requested_seconds"] == 5.0
    assert "waited_seconds" in result


FAT_JOB = {
    "id": "job-1",
    "workflow_name": "minimax/dialogue-short",
    "status": "running",
    "created_at": 1.0,
    "started_at": 2.0,
    "finished_at": None,
    "workspace": "default",
    "run_id": None,
    "arguments": {"shot_1_cold_open": "x" * 6000},
    "warnings": [],
    "manifest": None,
    "error": None,
    "traceback": None,
    "event_count": 12,
    "run_dir": None,
}


def test_wait_for_job_does_not_echo_the_arguments_on_every_poll(monkeypatch):
    """An H3 workflow's arguments are 4-6k tokens of prompt text; a
    45-minute render is polled many times. They are get_job's to serve,
    once."""
    monkeypatch.setattr(diagnose, "MAX_WAIT_SECONDS", 0)
    client, _ = scripted({("GET", "/api/jobs/job-1"): (200, FAT_JOB)})

    result = diagnose.wait_for_job(client, "job-1", timeout_seconds=0)

    assert result["still_running"] is True
    assert "arguments" not in result["job"]
    assert "traceback" not in result["job"]
    assert result["job"]["status"] == "running"
    assert result["job"]["event_count"] == 12


def test_wait_for_job_keeps_the_manifest_and_error_once_terminal(monkeypatch):
    done = {**FAT_JOB, "status": "failed", "manifest": {"steps": []}, "error": "boom"}
    client, _ = scripted({("GET", "/api/jobs/job-1"): (200, done)})

    result = diagnose.wait_for_job(client, "job-1")

    assert result["job"]["manifest"] == {"steps": []}
    assert result["job"]["error"] == "boom"
    assert "arguments" not in result["job"]
    assert "get_job" in result["next"]


def test_wait_for_job_names_the_run_the_way_the_gallery_will(monkeypatch):
    """The job that just finished is the one a person asks about next, and
    the gallery labels its files 'v5' - so the slim job carries the number
    beside the run id rather than sending the caller to get_job for it."""
    done = {
        **FAT_JOB,
        "status": "succeeded",
        "run_id": "20260922-212005-cd189c68",
        "run_version": 5,
    }
    client, _ = scripted({("GET", "/api/jobs/job-1"): (200, done)})

    result = diagnose.wait_for_job(client, "job-1")

    assert result["job"]["run_id"] == "20260922-212005-cd189c68"
    assert result["job"]["run_version"] == 5


def test_wait_for_job_reports_queue_position_for_a_still_queued_job(monkeypatch):
    monkeypatch.setattr(diagnose, "MAX_WAIT_SECONDS", 0)
    queued = {**FAT_JOB, "status": "queued", "queue_position": 2}
    client, _ = scripted({("GET", "/api/jobs/job-1"): (200, queued)})

    result = diagnose.wait_for_job(client, "job-1", timeout_seconds=0)

    assert result["job"]["queue_position"] == 2


def running_then_done(submit_body=SUBMITTED, bodies=None):
    """POST /api/jobs queues; GET /api/jobs/job-1 walks `bodies`, repeating
    the last one - a run that is then polled."""
    seen = []
    bodies = bodies or [{"id": "job-1", "status": "succeeded", "manifest": ["x"]}]

    def handler(request):
        key = (request.method, request.url.path)
        seen.append({"key": key, "params": dict(request.url.params)})
        if key == ("POST", "/api/jobs"):
            return httpx.Response(201, json=submit_body)
        if key == ("GET", "/api/jobs/job-1"):
            polls = sum(1 for entry in seen if entry["key"] == key)
            return httpx.Response(200, json=bodies[min(polls - 1, len(bodies) - 1)])
        return httpx.Response(404, json={"detail": f"unrouted {key}"})

    return DwClient(transport=httpx.MockTransport(handler)), seen


def test_run_with_wait_seconds_zero_is_the_plain_queue():
    """The default: one POST, the queued-job shape, nothing polled - what
    every caller before `wait_seconds` existed gets unchanged."""
    client, seen = running_then_done()

    result = diagnose.run_workflow(
        client, workflow_path="w.json", acknowledged_cost=True, wait_seconds=0
    )

    assert [entry["key"] for entry in seen] == [("POST", "/api/jobs")]
    assert result["job_id"] == "job-1"
    assert result["status"] == "queued"
    assert "still_running" not in result
    assert "waited_seconds" not in result


def test_run_with_wait_seconds_folds_the_first_wait_in(monkeypatch):
    """Queue, then wait on the same call: the answer is the queued-job
    fields plus everything wait_for_job would have returned - status,
    budget fields, the slim job with its manifest."""
    monkeypatch.setattr(diagnose, "WAIT_POLL_SECONDS", 0.01)
    client, seen = running_then_done(
        bodies=[
            {"id": "job-1", "status": "running", "progress": {"step": "s"}},
            {"id": "job-1", "status": "succeeded", "manifest": ["out.png"]},
        ]
    )

    result = diagnose.run_workflow(
        client, workflow_path="w.json", acknowledged_cost=True, wait_seconds=5
    )

    assert [entry["key"] for entry in seen] == [
        ("POST", "/api/jobs"),
        ("GET", "/api/jobs/job-1"),
        ("GET", "/api/jobs/job-1"),
    ]
    assert result["job_id"] == "job-1"
    assert result["queue_position"] == 2, "the queued-job fields survive"
    assert result["status"] == "succeeded", "the wait's status wins"
    assert result["still_running"] is False
    assert result["job"]["manifest"] == ["out.png"]
    assert result["timeout_requested_seconds"] == 5.0
    assert result["timeout_applied_seconds"] == 5.0
    assert result["timeout_capped"] is False
    assert "waited_seconds" in result
    assert "get_job" in result["next"]


def test_run_with_wait_seconds_reports_still_running_at_the_budget(monkeypatch):
    monkeypatch.setattr(diagnose, "WAIT_POLL_SECONDS", 0.01)
    client, _seen = running_then_done(
        bodies=[{**FAT_JOB, "status": "running"}],
    )

    result = diagnose.run_workflow(
        client, workflow_path="w.json", acknowledged_cost=True, wait_seconds=0.03
    )

    assert result["status"] == "running"
    assert result["still_running"] is True
    assert "arguments" not in result["job"], "the slim job, as wait_for_job's"
    assert "wait_for_job" in result["next"]


def test_run_with_wait_seconds_is_clamped_like_wait_for_job(monkeypatch):
    """The cap is the deployment's, not the caller's: asking for 600 here
    gets the same clamp and the same honest budget fields as wait_for_job."""
    monkeypatch.setattr(diagnose, "WAIT_POLL_SECONDS", 0.01)
    monkeypatch.setattr(diagnose, "MAX_WAIT_SECONDS", 0.03)
    client, _seen = running_then_done(bodies=[{"id": "job-1", "status": "running"}])

    result = diagnose.run_workflow(
        client, workflow_path="w.json", acknowledged_cost=True, wait_seconds=600
    )

    assert result["still_running"] is True
    assert result["timeout_capped"] is True
    assert result["timeout_requested_seconds"] == 600
    assert result["timeout_applied_seconds"] == 0.0
    assert "600" in result["next"]


def test_run_with_wait_seconds_still_refuses_without_an_acknowledged_cost():
    """Folding the wait in changes nothing about the gate."""
    client, seen = running_then_done()

    with pytest.raises(DwApiError, match="acknowledged_cost"):
        diagnose.run_workflow(client, workflow_path="w.json", wait_seconds=30)

    assert seen == []


def test_run_with_wait_seconds_waits_on_nothing_when_the_queue_is_refused():
    """A 409 (stale plan) surfaces as before and no poll follows it."""
    client, seen = scripted(
        {("POST", "/api/jobs"): (409, {"detail": {"message": "plan changed"}})}
    )

    with pytest.raises(DwApiError, match="plan changed"):
        diagnose.run_workflow(
            client, workflow_path="w.json", acknowledged_cost=True, wait_seconds=30
        )

    assert [entry["key"] for entry in seen] == [("POST", "/api/jobs")]


class TestGetJobWorkflow:
    def test_a_realized_workflow_comes_back_with_the_flag_set(self):
        client, seen = scripted(
            {
                ("GET", "/api/jobs/job-1/workflow"): (
                    200,
                    {"id": "job-1", "definition": WORKFLOW, "realized": True},
                )
            }
        )

        result = diagnose.get_job_workflow(client, "job-1")

        assert result["job_id"] == "job-1"
        assert result["realized"] is True
        assert result["workflow"] == WORKFLOW
        assert len(seen) == 1

    def test_a_pre_tracking_job_reports_the_submitted_definition(self):
        client, _ = scripted(
            {
                ("GET", "/api/jobs/job-1/workflow"): (
                    200,
                    {"id": "job-1", "definition": WORKFLOW, "realized": False},
                )
            }
        )

        result = diagnose.get_job_workflow(client, "job-1")

        assert result["realized"] is False
        assert result["workflow"] == WORKFLOW

    def test_next_names_the_two_tools_that_use_it(self):
        client, _ = scripted(
            {
                ("GET", "/api/jobs/job-1/workflow"): (
                    200,
                    {"id": "job-1", "definition": WORKFLOW, "realized": True},
                )
            }
        )

        result = diagnose.get_job_workflow(client, "job-1")

        assert "save_workflow" in result["next"]
        assert "run_workflow" in result["next"]


def test_run_pins_a_job_to_a_named_workspace_without_switching():
    """A session restart resets the session workspace to default, and a
    concat job then resolved output: references against the wrong root.
    A run can name its workspace itself, for that one request."""
    client, seen = submitting()
    client.workspace = "music-video"

    diagnose.run_workflow(
        client, workflow_path="w", acknowledged_cost=True, workspace="dialogue-short"
    )

    assert seen[0]["params"]["workspace"] == "dialogue-short"
    assert client.workspace == "music-video"


def test_run_sends_the_session_workspace_when_none_is_named():
    client, seen = submitting()
    client.workspace = "music-video"

    diagnose.run_workflow(client, workflow_path="w", acknowledged_cost=True)

    assert seen[0]["params"]["workspace"] == "music-video"


def test_the_refusal_says_to_quote_the_plan():
    from dw_mcp.diagnose import COST_REFUSAL

    assert "plan" in COST_REFUSAL
    assert "validate_workflow" in COST_REFUSAL


BOUND = {"fingerprint": "sha256:abc", "minutes": 4.0, "downloads": ["org/x"]}


def test_run_forwards_a_bound_acknowledgement_verbatim():
    import json

    client, seen = submitting()
    diagnose.run_workflow(client, workflow_path="w.json", acknowledged_cost=BOUND)
    assert json.loads(seen[0]["body"])["acknowledged_cost"] == BOUND


def test_run_sends_a_bare_true_so_the_job_records_the_form():
    """The boolean gate is this layer's, but the server still has to record
    which form queued the job - it read `none` for a bare true while the
    body omitted it (#85)."""
    import json

    client, seen = submitting()
    diagnose.run_workflow(client, workflow_path="w.json", acknowledged_cost=True)
    assert json.loads(seen[0]["body"])["acknowledged_cost"] is True


def test_rerun_sends_a_bare_true_so_the_job_records_the_form():
    import json

    client, seen = scripted(
        {("POST", "/api/jobs/job-1/rerun"): (201, {"id": "job-2", "status": "queued"})}
    )
    diagnose.rerun_job(client, "job-1", acknowledged_cost=True)
    assert json.loads(seen[0]["body"])["acknowledged_cost"] is True


def test_run_refuses_a_bound_form_without_a_fingerprint():
    client, seen = submitting()
    with pytest.raises(DwApiError, match="fingerprint"):
        diagnose.run_workflow(
            client, workflow_path="w.json", acknowledged_cost={"minutes": 4}
        )
    assert seen == []


def test_run_refuses_an_empty_dict_as_unacknowledged():
    client, seen = submitting()
    with pytest.raises(DwApiError, match="acknowledged_cost"):
        diagnose.run_workflow(client, workflow_path="w.json", acknowledged_cost={})
    assert seen == []


def test_a_409_surfaces_with_the_new_estimate():
    client, _seen = scripted(
        {
            ("POST", "/api/jobs"): (
                409,
                {
                    "detail": {
                        "message": "The run's shape changed since it was "
                        "acknowledged: the workflow or its arguments differ "
                        "from what was validated",
                        "reason": "fingerprint",
                        "acknowledged": BOUND,
                        "acknowledge": {
                            "fingerprint": "sha256:def",
                            "minutes": 19.0,
                            "downloads": ["org/y"],
                        },
                        "plan": {
                            "fingerprint": "sha256:def",
                            "steps": 6,
                            "list_entries": {"shots": 5},
                            "cached_steps": None,
                            "downloads_required": [{"repo": "org/y", "gb": 3.5}],
                            "estimate": {
                                "minutes": 19.0,
                                "basis": "per_entry",
                                "device": "cuda",
                                "measured_on": "card",
                                "partial": False,
                            },
                        },
                    }
                },
            )
        }
    )
    with pytest.raises(DwApiError) as caught:
        diagnose.run_workflow(client, workflow_path="w.json", acknowledged_cost=BOUND)
    message = str(caught.value)
    assert "shape changed" in message
    assert "19.0" in message and "per_entry" in message
    assert "org/y" in message
    # The shape to resend, not just the new fingerprint (#85)
    assert '"fingerprint": "sha256:def"' in message
    assert '"minutes": 19.0' in message
    assert '"downloads": ["org/y"]' in message
    assert "sha256:def" in message


def test_rerun_forwards_a_bound_acknowledgement():
    import json

    client, seen = scripted({("POST", "/api/jobs/job-1/rerun"): (201, SUBMITTED)})
    diagnose.rerun_job(client, "job-1", acknowledged_cost=BOUND, new_seed=True)
    body = json.loads(seen[0]["body"])
    assert body["acknowledged_cost"] == BOUND and body["new_seed"] is True


def test_the_refusal_teaches_the_bound_form():
    from dw_mcp.diagnose import COST_REFUSAL

    assert "fingerprint" in COST_REFUSAL


def test_a_bound_acknowledgement_is_sent_verbatim():
    """A `from_single_file` URL sits in downloads_required with repo: null;
    the server drops it, so the client sends what the agent quoted."""
    import json

    client, seen = submitting()
    diagnose.run_workflow(
        client,
        workflow_path="w.json",
        acknowledged_cost={"fingerprint": "sha256:abc", "downloads": ["org/x", None]},
    )
    assert json.loads(seen[0]["body"])["acknowledged_cost"]["downloads"] == [
        "org/x",
        None,
    ]


def test_a_409_without_a_measured_estimate_says_so():
    client, _seen = scripted(
        {
            ("POST", "/api/jobs"): (
                409,
                {
                    "detail": {
                        "message": "The run's shape changed since it was acknowledged",
                        "reason": "fingerprint",
                        "acknowledged": BOUND,
                        "plan": {
                            "fingerprint": "sha256:def",
                            "steps": 1,
                            "list_entries": {},
                            "cached_steps": None,
                            "downloads_required": [],
                            "estimate": {
                                "minutes": None,
                                "basis": "unknown",
                                "device": "cuda",
                                "measured_on": None,
                                "partial": False,
                            },
                        },
                    }
                },
            )
        }
    )
    with pytest.raises(DwApiError) as caught:
        diagnose.run_workflow(client, workflow_path="w.json", acknowledged_cost=BOUND)
    message = str(caught.value)
    assert "None minutes" not in message
    assert "no measured estimate" in message


def test_a_409_on_an_unpriced_plan_quotes_its_reason():
    """#1913: a task-only plan says why it has no figure; the refusal
    quotes that, not the bare null or the generic no-estimate line."""
    reason = "no declared rate: compose_text - a task-only workflow"
    client, _seen = scripted(
        {
            ("POST", "/api/jobs"): (
                409,
                {
                    "detail": {
                        "message": "The run's shape changed since it was acknowledged",
                        "reason": "fingerprint",
                        "acknowledged": BOUND,
                        "plan": {
                            "fingerprint": "sha256:def",
                            "steps": 1,
                            "list_entries": {},
                            "cached_steps": None,
                            "downloads_required": [],
                            "estimate": {
                                "minutes": None,
                                "basis": "unknown",
                                "device": "cuda",
                                "measured_on": None,
                                "partial": False,
                                "unpriced_reason": reason,
                            },
                        },
                    }
                },
            )
        }
    )
    with pytest.raises(DwApiError) as caught:
        diagnose.run_workflow(client, workflow_path="w.json", acknowledged_cost=BOUND)
    message = str(caught.value)
    assert f"unpriced: {reason}" in message
    assert "None minutes" not in message
    assert "no measured estimate" not in message


@pytest.mark.parametrize("raw", ["", "abc", "0", "-5", "nan", "inf"])
def test_a_bad_wait_cap_keeps_the_default(raw, caplog):
    """Parsed at import: a bad value must not fail the import, which would
    take dw.serve's --mcp mount down with it."""
    assert diagnose._max_wait_seconds(raw) == diagnose.DEFAULT_MAX_WAIT_SECONDS
    assert "DW_MCP_MAX_WAIT_SECONDS" in caplog.text


def test_a_wait_cap_is_read_from_the_environment():
    assert diagnose._max_wait_seconds(None) == diagnose.DEFAULT_MAX_WAIT_SECONDS
    assert diagnose._max_wait_seconds("120") == 120.0


def test_run_forwards_a_note_only_when_given():
    client, seen = submitting()
    diagnose.run_workflow(
        client, workflow_path="w.json", acknowledged_cost=True, note="seed sweep 1/4"
    )
    assert json.loads(seen[0]["body"])["note"] == "seed sweep 1/4"

    client, seen = submitting()
    diagnose.run_workflow(client, workflow_path="w.json", acknowledged_cost=True)
    assert "note" not in json.loads(seen[0]["body"])


def test_set_note_puts_target_and_note():
    from dw_mcp import assets

    client, seen = scripted(
        {
            ("PUT", "/api/notes"): (
                200,
                {"target": "wf/run", "note": "shift 5", "note_source": "run"},
            )
        }
    )
    result = assets.set_note(client, "wf/run", "shift 5")
    assert seen[0]["key"] == ("PUT", "/api/notes")
    assert json.loads(seen[0]["body"]) == {"target": "wf/run", "note": "shift 5"}
    assert result["note_source"] == "run"


def test_set_note_none_clears():
    from dw_mcp import assets

    client, seen = scripted({("PUT", "/api/notes"): (200, {})})
    assets.set_note(client, "asset:a.png", None)
    assert json.loads(seen[0]["body"]) == {"target": "asset:a.png", "note": None}


def test_set_note_workspace_pins_the_call():
    from dw_mcp import assets

    client, seen = scripted({("PUT", "/api/notes"): (200, {})})
    assets.set_note(client, "wf/run", "n", workspace="music-video")
    assert seen[0]["params"]["workspace"] == "music-video"
    assets.set_note(client, "wf/run", "n")
    assert "workspace" not in seen[1]["params"]


def test_list_jobs_clips_long_notes():
    body = {"jobs": [{"id": "j", "note": "x" * 500}, {"id": "k", "note": "hi"}]}
    client, _ = scripted({("GET", "/api/jobs"): (200, body)})
    jobs = {j["id"]: j for j in catalog.list_jobs(client)["jobs"]}
    assert len(jobs["j"]["note"]) == 201 and jobs["j"]["note_truncated"] is True
    assert jobs["k"]["note"] == "hi" and "note_truncated" not in jobs["k"]


def test_clip_note_leaves_other_entries_alone():
    from dw_mcp.client import clip_note

    assert clip_note({"name": "a"}) == {"name": "a"}
    assert clip_note({"note": None}) == {"note": None}


def test_gallery_shows_only_first_line_of_multiline_note():
    note = "score 4/5 · judged_by x\nsubject: apple\ndefects: none"
    gallery = {"files": [{"name": "a.png", "note": note}]}
    client, _ = scripted({("GET", "/api/gallery"): (200, gallery)})
    entry = catalog.list_gallery(client)["files"][0]
    assert entry["note"] == "score 4/5 · judged_by x"
    assert entry["note_truncated"] is True


def test_gallery_clips_long_notes_but_metadata_does_not():
    gallery = {"files": [{"name": "a.png", "note": "x" * 500, "role": "final"}]}
    client, _ = scripted({("GET", "/api/gallery"): (200, gallery)})
    entry = catalog.list_gallery(client)["files"][0]
    assert len(entry["note"]) <= 201 and entry["note_truncated"] is True

    gallery = {"files": [{"name": "a.png", "note": "short"}]}
    client, _ = scripted({("GET", "/api/gallery"): (200, gallery)})
    entry = catalog.list_gallery(client)["files"][0]
    assert entry["note"] == "short" and "note_truncated" not in entry

    meta = {"note": "y" * 500}
    client, _ = scripted({("GET", "/api/gallery/a.png/metadata"): (200, meta)})
    assert len(catalog.get_gallery_metadata(client, "a.png")["note"]) == 500
