"""Phase 1 server: job lifecycle over the API, SSE replay, cancellation,
request validation, and workflow browsing confinement."""

import asyncio
import json
import logging
import os
import queue
import time

import pytest
from fastapi.testclient import TestClient

from dw.server.jobs import JobManager
from dw.server.job_record import TERMINAL_STATES
from dw.worker_manager import WorkerManager
from dw.server.app import create_app


def valid_workflow(job_id="server_test"):
    return {
        "id": job_id,
        "variables": {"prompt": "d"},
        "steps": [
            {
                "name": "gen",
                "pipeline": {
                    "configuration": {"component_type": "{Fake}", "no_generator": True},
                    "from_pretrained_arguments": {"model_name": "m"},
                    "arguments": {"prompt": "variable:prompt"},
                },
            }
        ],
    }


def admitted_for(
    manager,
    workflow=None,
    workflow_path=None,
    base_dir=None,
    workflow_dir=None,
    output_dir=None,
):
    """The Workflow admission would hand JobManager.submit (or rerun) for
    this request - for a test that queues on the manager directly rather
    than through a route that admits."""
    import copy

    from dw.workflow import workflow_from_definition, workflow_from_file

    root = workflow_dir or manager.workflow_dir
    out = output_dir or manager.output_dir
    if workflow_path is not None:
        return workflow_from_file(workflow_path, out, root)
    return workflow_from_definition(copy.deepcopy(workflow), out, base_dir, root)


def video_workflow(job_id, with_cost=False):
    workflow = {
        "id": job_id,
        "description": "One clip from a prompt. It runs a while.",
        "variables": {"prompt": "d"},
        "steps": [
            {
                "name": "gen",
                "pipeline": {
                    "configuration": {"component_type": "{Fake}", "no_generator": True},
                    "from_pretrained_arguments": {"model_name": "m"},
                    "arguments": {
                        "prompt": "variable:prompt",
                        "output": ["videos", "audio"],
                    },
                },
                "result": {"content_type": "video/mp4"},
            }
        ],
    }
    if with_cost:
        workflow["cost"] = [
            {"device": "cuda", "name": "RTX 4090", "vram_gb": 20, "minutes": 2}
        ]
    return workflow


class ScriptedWorkerManager(WorkerManager):
    """Answers execute commands with a scripted message sequence. A
    WorkerManager with the process and its queues replaced, so request()
    and crash_details() are the real ones."""

    def __init__(self, script=None):
        super().__init__()
        self.script = script
        self.commands = []
        self.worker_active = False
        self.worker_process = None
        self._results = queue.Queue()
        # What a probe_cache command answers with
        self.cached_steps = []

    def ensure_worker(self, log_level="INFO"):
        self.worker_active = True

    def send_command(self, command):
        self.commands.append(command)
        if command["type"] == "execute":
            for message in self.script(command):
                self._results.put(message)
        elif command["type"] == "cancel":
            self._results.put({"type": "cancelled", "message": "cancelled"})
        elif command["type"] == "memory_status":
            self._results.put(
                {
                    "type": "memory_status",
                    "request_id": command.get("request_id"),
                    "info": {"gpu_available": True},
                }
            )
        elif command["type"] == "probe_cache":
            self._results.put(
                {
                    "type": "probe_cache",
                    "request_id": command.get("request_id"),
                    "cached": list(self.cached_steps),
                }
            )

    def get_result(self, timeout=None):
        return self._results.get(timeout=timeout if timeout is not None else 10)

    def shutdown_worker(self):
        self.worker_active = False

    def cancel(self):
        self.send_command({"type": "cancel"})

    def mark_crashed(self):
        self.worker_active = False
        self.crashed = True


class DyingWorkerManager(ScriptedWorkerManager):
    """A worker killed by a signal: it sends nothing, and get_result raises
    the way the real WorkerManager's liveness poll does."""

    def __init__(self, detail="killed by SIGKILL (typically the out-of-memory killer)"):
        super().__init__(script=lambda command: [])
        self.detail = detail
        self.crashed = False

    def get_result(self, timeout=None):
        raise RuntimeError("Worker process died while waiting for results")

    def crash_details(self):
        return self.detail


def success_script(command):
    yield {
        "type": "progress",
        "event": "step_start",
        "step": "gen",
        "index": 0,
        "total_steps": 1,
    }
    yield {"type": "progress", "event": "pipeline_step", "step": 1, "total_steps": 2}
    yield {
        "type": "progress",
        "event": "step_end",
        "step": "gen",
        "index": 0,
        "total_steps": 1,
        "files": ["/out/a.png"],
    }
    yield {
        "type": "success",
        "message": "ok",
        "run_count": 1,
        "manifest": [{"step": "gen", "files": ["/out/a.png"]}],
    }


def failing_script(command):
    # The worker caught an exception in the run and reported it
    yield {
        "type": "progress",
        "event": "step_start",
        "step": "gen",
        "index": 0,
        "total_steps": 1,
    }
    yield {
        "type": "error",
        "message": "Workflow execution error: CUDA out of memory",
        "traceback": "Traceback (most recent call last):\n  ...\nOutOfMemoryError",
    }


def failing_mid_phase_script(command):
    # Dies inside a known phase, the way an OOM during denoising does -
    # progress() should keep that phase rather than going null (#269)
    yield {
        "type": "progress",
        "event": "step_start",
        "step": "gen",
        "index": 0,
        "total_steps": 1,
    }
    yield {"type": "progress", "event": "phase", "phase": "generating"}
    yield {
        "type": "error",
        "message": "Workflow execution error: CUDA out of memory",
        "traceback": "Traceback (most recent call last):\n  ...\nOutOfMemoryError",
    }


def crashing_script(command):
    # The worker process itself died - the message the watcher synthesizes
    yield {"type": "worker_crashed", "message": "exit code -11", "traceback": None}


def hanging_script(command):
    # Emits progress but no terminal message - the job ends only on cancel
    yield {
        "type": "progress",
        "event": "step_start",
        "step": "gen",
        "index": 0,
        "total_steps": 1,
    }


@pytest.fixture
def server(tmp_path):
    workflow_dir = tmp_path / "workflows"
    workflow_dir.mkdir()
    (workflow_dir / "Basic.json").write_text(json.dumps(valid_workflow("basic")))
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir()

    def make(script):
        manager = JobManager(
            str(tmp_path / "outputs"),
            worker_manager=ScriptedWorkerManager(script),
            history_path=str(tmp_path / "jobs.sqlite"),
        )
        app = create_app(
            workflow_dir=str(workflow_dir),
            output_dir=str(tmp_path / "outputs"),
            job_manager=manager,
            prompt_dir=str(prompt_dir),
        )
        return TestClient(app, base_url="http://localhost")

    return make


def wait_for_status(client, job_id, statuses, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        detail = client.get(f"/api/jobs/{job_id}").json()
        if detail["status"] in statuses:
            return detail
        time.sleep(0.02)
    raise AssertionError(f"job never reached {statuses}: {detail}")


def test_job_lifecycle_success(server):
    with server(success_script) as client:
        response = client.post(
            "/api/jobs",
            json={"workflow": valid_workflow(), "arguments": {"prompt": "hi"}},
        )
        assert response.status_code == 201
        job = response.json()
        assert job["workflow"] == "server_test"

        detail = wait_for_status(client, job["id"], ["succeeded"])
        assert detail["manifest"] == [{"step": "gen", "files": ["/out/a.png"]}]

        # the worker received the inline definition and the arguments
        manager = client.app.state.job_manager
        execute = [c for c in manager.worker_manager.commands if c["type"] == "execute"]
        assert execute[0]["definition"]["id"] == "server_test"
        assert execute[0]["arguments"] == {"prompt": "hi"}


def test_a_running_job_carries_the_workers_device_and_a_queued_one_does_not(
    server, monkeypatch
):
    label = "cuda:1 NVIDIA GeForce RTX 3090"
    monkeypatch.setattr(
        ScriptedWorkerManager,
        "device_fields",
        lambda self: ("cuda:1", "NVIDIA GeForce RTX 3090"),
    )
    with server(hanging_script) as client:
        running = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        detail = wait_for_status(client, running["id"], ["running"])
        queued = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()

        assert detail["device"] == label
        assert client.get(f"/api/jobs/{queued['id']}").json()["device"] is None
        summaries = {job["id"]: job for job in client.get("/api/jobs").json()["jobs"]}
        assert summaries[running["id"]]["device"] == label
        assert summaries[queued["id"]]["device"] is None

        client.post(f"/api/jobs/{queued['id']}/cancel")
        client.post(f"/api/jobs/{running['id']}/cancel")
        wait_for_status(client, running["id"], ["cancelled"])


def test_worker_info_names_the_jobs_workspace(server):
    with server(hanging_script) as client:
        running = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        wait_for_status(client, running["id"], ["running"])

        workers = client.get("/api/health").json()["workers"]
        busy = [w for w in workers if w["current_job"] == running["id"]]
        assert busy and busy[0]["workspace"]

        client.post(f"/api/jobs/{running['id']}/cancel")
        wait_for_status(client, running["id"], ["cancelled"])
        idle = client.get("/api/health").json()["workers"]
        assert all("workspace" not in w for w in idle)


def test_a_finished_jobs_device_is_remembered_in_history(server, monkeypatch):
    label = "cuda:1 NVIDIA GeForce RTX 3090"
    monkeypatch.setattr(
        ScriptedWorkerManager,
        "device_fields",
        lambda self: ("cuda:1", "NVIDIA GeForce RTX 3090"),
    )
    with server(success_script) as client:
        job = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        detail = wait_for_status(client, job["id"], ["succeeded"])

        assert detail["device"] == label
        manager = client.app.state.job_manager
        assert manager.history.get(job["id"])["device"] == label


def test_failed_job_surfaces_the_error_and_traceback(server):
    """The failure path is what every user sees when a run goes wrong -
    the error and traceback must reach the detail, the event log must
    close with a terminal status, and history must remember the outcome."""
    with server(failing_script) as client:
        job = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        detail = wait_for_status(client, job["id"], TERMINAL_STATES)
        assert detail["status"] == "failed"
        assert "CUDA out of memory" in detail["error"]
        assert detail["traceback"].startswith("Traceback")
        assert detail["manifest"] == []

        events = []
        with client.stream("GET", f"/api/jobs/{job['id']}/events") as response:
            for line in response.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[len("data: ") :]))
        assert events[-1] == {
            "seq": events[-1]["seq"],
            "at": events[-1]["at"],
            "event": "job_status",
            "status": "failed",
        }

        manager = client.app.state.job_manager
        remembered = manager.history.get(job["id"])
        assert remembered["status"] == "failed"
        assert "CUDA out of memory" in remembered["error"]
        # the manager is idle again - a failure must not wedge the queue
        assert not manager.is_busy()


def test_a_failed_job_keeps_the_phase_it_died_in(server):
    """A failed job's `progress` used to go null the moment the job left
    RUNNING, hiding which phase it died in behind the traceback (#269).
    It should keep the last-known phase, frozen at the failure."""
    with server(failing_mid_phase_script) as client:
        job = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        detail = wait_for_status(client, job["id"], TERMINAL_STATES)
        assert detail["status"] == "failed"
        assert detail["progress"] is not None
        assert detail["progress"]["phase"] == "generating"
        assert detail["progress"]["step"] == "gen"


def test_a_worker_crash_fails_the_job_and_the_next_one_still_runs(server):
    """A crashed worker is marked so the next job respawns it rather than
    waiting forever on a dead process."""
    with server(crashing_script) as client:
        manager = client.app.state.job_manager
        job = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        detail = wait_for_status(client, job["id"], TERMINAL_STATES)
        assert detail["status"] == "failed"
        assert detail["error"].startswith("Worker crashed")
        assert manager.worker_manager.crashed is True

        # the runner recovers: ensure_worker brings the (scripted) worker
        # back and the next submission runs to a terminal state
        manager.worker_manager.script = success_script
        again = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        assert wait_for_status(client, again["id"], TERMINAL_STATES)["status"] == (
            "succeeded"
        )


def test_job_detail_carries_its_queue_position_while_waiting(server):
    """The per-job detail says where a waiting job stands - the job page
    and the enhancer show it - and drops the field once it runs."""
    with server(hanging_script) as client:
        running = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        wait_for_status(client, running["id"], ["running"])
        first = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        second = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()

        # the submission response already says so
        assert first["queue_position"] == 0
        assert second["queue_position"] == 1
        assert "queue_position" not in client.get(f"/api/jobs/{running['id']}").json()
        assert client.get(f"/api/jobs/{second['id']}").json()["queue_position"] == 1

        client.post(f"/api/jobs/{first['id']}/cancel")
        assert client.get(f"/api/jobs/{second['id']}").json()["queue_position"] == 0
        client.post(f"/api/jobs/{running['id']}/cancel")
        client.post(f"/api/jobs/{second['id']}/cancel")


def test_sse_stream_and_replay(server):
    with server(success_script) as client:
        job = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        wait_for_status(client, job["id"], ["succeeded"])

        def read_events(url):
            events = []
            with client.stream("GET", url) as response:
                assert response.headers["content-type"].startswith("text/event-stream")
                for line in response.iter_lines():
                    if line.startswith("data: "):
                        events.append(json.loads(line[len("data: ") :]))
            return events

        events = read_events(f"/api/jobs/{job['id']}/events")
        assert [e["seq"] for e in events] == list(range(len(events)))
        names = [e["event"] for e in events]
        assert "pipeline_step" in names
        assert names[-1] == "job_status" and events[-1]["status"] == "succeeded"

        # reconnecting after seq N replays only what followed
        replay = read_events(f"/api/jobs/{job['id']}/events?after={events[2]['seq']}")
        assert [e["seq"] for e in replay] == [e["seq"] for e in events[3:]]


def test_cancel_running_and_queued(server):
    with server(hanging_script) as client:
        running = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        wait_for_status(client, running["id"], ["running"])
        queued = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()

        # queued job cancels immediately, without ever running
        response = client.post(f"/api/jobs/{queued['id']}/cancel")
        assert response.json()["status"] == "cancelled"

        # running job cancels through the worker
        client.post(f"/api/jobs/{running['id']}/cancel")
        detail = wait_for_status(client, running["id"], ["cancelled"])
        assert detail["status"] == "cancelled"

        manager = client.app.state.job_manager
        executes = [
            c for c in manager.worker_manager.commands if c["type"] == "execute"
        ]
        assert len(executes) == 1, "the cancelled queued job must never execute"


def test_submit_validation(server):
    with server(success_script) as client:
        # neither and both workflow sources
        assert client.post("/api/jobs", json={}).status_code == 400
        assert (
            client.post(
                "/api/jobs",
                json={"workflow": valid_workflow(), "workflow_path": "x.json"},
            ).status_code
            == 400
        )
        # schema-invalid inline workflow
        assert (
            client.post("/api/jobs", json={"workflow": {"steps": "nope"}}).status_code
            == 400
        )
        # nothing reached the worker
        assert client.app.state.job_manager.worker_manager.commands == []


def test_submit_refuses_a_content_type_that_only_resolves_active_via_arguments(server):
    # #414: a literal "text/html" is refused before queueing (#410); the same
    # value reached through "variable:ct" and the caller's own arguments used
    # to slip past submit_job's schema-only validate() and queue a job that
    # then failed at save time - the same call POST /api/validate already
    # refused
    workflow = {
        "id": "se-f035",
        "variables": {"ct": "text/plain"},
        "steps": [
            {
                "name": "t",
                "task": {"command": "compose_text", "arguments": {"parts": ["x"]}},
                "result": {"content_type": "variable:ct"},
            }
        ],
    }
    with server(success_script) as client:
        validated = client.post(
            "/api/validate",
            json={"workflow": workflow, "arguments": {"ct": "text/html"}},
        ).json()
        assert validated["valid"] is False

        response = client.post(
            "/api/jobs",
            json={"workflow": workflow, "arguments": {"ct": "text/html"}},
        )
        assert response.status_code == 400
        assert "text/html" in response.json()["detail"]
        # nothing reached the worker
        assert client.app.state.job_manager.worker_manager.commands == []


def test_submit_accepts_a_stored_workflow_name(server, tmp_path):
    """The names /api/workflows hands out are what an agent has in hand, so
    they must be submittable as-is - with or without .json, nested included."""
    with server(success_script) as client:
        nested = tmp_path / "workflows" / "nested"
        nested.mkdir()
        (nested / "Deep.json").write_text(json.dumps(valid_workflow("deep")))

        for name, expected in [
            ("Basic", "basic"),
            ("Basic.json", "basic"),
            ("nested/Deep", "deep"),
        ]:
            response = client.post("/api/jobs", json={"workflow_path": name})
            assert response.status_code == 201, (name, response.json())
            assert response.json()["workflow"] == expected

        # the worker gets the resolved file, not the catalog name
        manager = client.app.state.job_manager
        executes = [
            c for c in manager.worker_manager.commands if c["type"] == "execute"
        ]
        assert executes[0]["source"] == "path"
        assert executes[0]["file_spec"].endswith("Basic.json")
        assert executes[0]["definition"]["id"] == "basic"


def test_job_workflow_returns_an_inline_definition(server):
    """The job page draws the flow graph from the definition the job ran -
    an inline one comes straight back from the job's spec."""
    with server(success_script) as client:
        job = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        body = client.get(f"/api/jobs/{job['id']}/workflow").json()
        assert body["id"] == job["id"]
        assert body["definition"] == valid_workflow()

        # and still after it finishes and history is the only record of it
        wait_for_status(client, job["id"], TERMINAL_STATES)
        manager = client.app.state.job_manager
        manager.jobs.pop(job["id"])
        historical = client.get(f"/api/jobs/{job['id']}/workflow").json()
        assert historical["definition"] == valid_workflow()


def test_job_workflow_of_a_deleted_workspace_folds_the_arguments(server):
    """#944: a job id still resolves once its workspace is deleted - the
    definition comes back unrealized with the recorded arguments folded in."""
    workflow = valid_workflow("fold")
    workflow["variables"] = {**workflow.get("variables", {}), "n": 1, "label": "x"}
    with server(success_script) as client:
        response = client.post(
            "/api/jobs",
            json={"workflow": workflow, "arguments": {"n": "30", "label": "coerced"}},
        )
        assert response.status_code == 201, response.json()
        job = response.json()
        wait_for_status(client, job["id"], TERMINAL_STATES)
        manager = client.app.state.job_manager
        manager.forget_workspace(manager.get(job["id"]).spec["workspace"])
        manager.jobs.pop(job["id"], None)

        assert client.get(f"/api/jobs/{job['id']}").status_code == 200
        body = client.get(f"/api/jobs/{job['id']}/workflow").json()
        assert body["realized"] is False
        variables = body["definition"]["variables"]
        assert (variables["n"], variables["label"]) == (30, "coerced")
        assert "n, label" in body["note"] or "label, n" in body["note"]


def test_job_workflow_reads_back_a_job_launched_from_a_file(server):
    """A job submitted by path names no definition - the file it ran is
    re-read from the root the job was confined to."""
    with server(success_script) as client:
        job = client.post("/api/jobs", json={"workflow_path": "Basic"}).json()
        body = client.get(f"/api/jobs/{job['id']}/workflow").json()
        assert body["definition"] == valid_workflow("basic")


def test_job_workflow_404s_for_an_unknown_job(server):
    with server(success_script) as client:
        assert client.get("/api/jobs/nosuchjob/workflow").status_code == 404


def test_job_workflow_of_a_live_job_survives_its_file_going(server, tmp_path):
    """A live job answers from the snapshot it was admitted with, so a file
    deleted since submit changes nothing about the graph."""
    with server(success_script) as client:
        job = client.post("/api/jobs", json={"workflow_path": "Basic"}).json()
        os.remove(str(tmp_path / "workflows" / "Basic.json"))
        response = client.get(f"/api/jobs/{job['id']}/workflow")
        assert response.status_code == 200
        assert response.json()["definition"]["id"] == "basic"
        assert client.get(f"/api/jobs/{job['id']}").status_code == 200


def test_job_workflow_reports_whether_it_is_realized(server):
    """A job with no run record falls back to the submitted definition and
    says so - the flag is what tells a client which it is looking at."""
    with server(success_script) as client:
        submitted = client.post(
            "/api/jobs", json={"workflow": valid_workflow(), "arguments": {}}
        ).json()
        wait_for_status(client, submitted["id"], TERMINAL_STATES)
        body = client.get(f"/api/jobs/{submitted['id']}/workflow").json()

    assert body["realized"] is False
    assert body["definition"]["id"] == "server_test"


def test_unrealized_job_workflow_folds_recorded_arguments_and_says_why(server):
    """A job whose run copy is gone (workspace deleted) still comes back with
    the caller's arguments in its variables and a note, not the declared
    defaults under a "predates run tracking" reading."""
    with server(success_script) as client:
        submitted = client.post(
            "/api/jobs",
            json={"workflow": valid_workflow(), "arguments": {"prompt": "a cat"}},
        ).json()
        wait_for_status(client, submitted["id"], TERMINAL_STATES)
        manager = client.app.state.job_manager
        manager.jobs.pop(submitted["id"])
        body = client.get(f"/api/jobs/{submitted['id']}/workflow").json()

    assert body["realized"] is False
    assert body["definition"]["variables"]["prompt"] == "a cat"
    assert "prompt" in body["note"] and "deleted" in body["note"]


def test_unrealized_job_workflow_folds_arguments_coerced_like_the_run(server):
    """The fold goes through set_variables, so a numeric variable passed as
    a string comes back as the number the run used."""
    workflow = valid_workflow()
    workflow["variables"]["steps"] = 20
    with server(success_script) as client:
        submitted = client.post(
            "/api/jobs",
            json={"workflow": workflow, "arguments": {"steps": "30"}},
        ).json()
        wait_for_status(client, submitted["id"], TERMINAL_STATES)
        client.app.state.job_manager.jobs.pop(submitted["id"])
        body = client.get(f"/api/jobs/{submitted['id']}/workflow").json()

    assert body["realized"] is False
    assert body["definition"]["variables"]["steps"] == 30


def test_submit_rejects_a_real_path_outside_the_workflow_dir(server, tmp_path):
    """workflow_path is confined to --workflow-dir, the same as the
    /api/workflows CRUD routes - a real, existing file elsewhere on disk
    must not be openable just by naming it."""
    with server(success_script) as client:
        path = tmp_path / "loose.json"
        path.write_text(json.dumps(valid_workflow("loose")))

        response = client.post("/api/jobs", json={"workflow_path": str(path)})

        assert response.status_code == 400
        assert client.app.state.job_manager.worker_manager.commands == []


def test_submit_accepts_an_absolute_path_inside_the_workflow_dir(server, tmp_path):
    """An absolute path is fine as long as it still resolves under
    workflow_dir - only escaping the directory is refused."""
    with server(success_script) as client:
        path = tmp_path / "workflows" / "loose.json"
        path.write_text(json.dumps(valid_workflow("loose")))

        response = client.post("/api/jobs", json={"workflow_path": str(path)})

        assert response.status_code == 201
        assert response.json()["workflow"] == "loose"


def test_validate_rejects_a_real_path_outside_the_workflow_dir(server, tmp_path):
    with server(success_script) as client:
        path = tmp_path / "loose.json"
        path.write_text(json.dumps(valid_workflow("loose")))

        response = client.post("/api/validate", json={"workflow_path": str(path)})

        assert response.status_code == 400


def test_submit_rejects_a_traversal_shaped_name(server):
    with server(success_script) as client:
        assert (
            client.post("/api/jobs", json={"workflow_path": "../secret"}).status_code
            == 400
        )
        assert (
            client.post("/api/jobs", json={"workflow_path": "nope"}).status_code == 400
        )
        assert client.app.state.job_manager.worker_manager.commands == []


def test_submit_names_a_suggestion_for_a_short_workflow_path(server):
    """#397: a workflow_path that's a catalog entry's trailing segment (the
    name a skill or earlier turn is likely to say) points at the entry
    rather than a bare 400."""
    with server(success_script) as client:
        response = client.post("/api/jobs", json={"workflow_path": "asic"})
        assert response.status_code == 400
        assert "did you mean Basic?" in response.json()["detail"]


def test_validate_accepts_a_stored_workflow_name(server, tmp_path):
    with server(success_script) as client:
        result = client.post("/api/validate", json={"workflow_path": "Basic"}).json()
        assert result["valid"] is True and result["error"] is None

        # the stored file is what gets checked, warnings and all
        typo = valid_workflow("typo")
        typo["steps"][0]["pipeline"]["configuration"]["component_type"] = (
            "ZImagePipeline"
        )
        typo["steps"][0]["pipeline"]["arguments"]["guidance_scael"] = 3
        (tmp_path / "workflows" / "Typo.json").write_text(json.dumps(typo))

        result = client.post("/api/validate", json={"workflow_path": "Typo"}).json()

        assert result["valid"] is True
        assert any("guidance_scael" in w for w in result["warnings"])


def test_the_listing_says_what_a_cost_is(server):
    """`cost: null` covered both "nobody measured it" and "not measured for
    your device"; the listing now says which kind of figure a cost is
    (#91)."""
    with server(success_script) as client:
        answer = client.get("/api/workflows").json()

        assert answer["cost_basis"] == "curated"


def test_validate_reports_a_sub_workflow_path_that_resolves_nowhere(server):
    """The pre-flight is documented as "this will run", and a composed step
    naming a workflow the server cannot reach used to come back valid and
    fail 0.6 s into the job (#89)."""
    with server(success_script) as client:
        workflow = {
            "id": "QaSubPathProbe",
            "steps": [
                {
                    "name": "sub",
                    "workflow": {
                        "path": "templates/does-not-exist-at-all",
                        "arguments": {},
                    },
                    "result": {"content_type": "image/jpeg"},
                }
            ],
        }

        result = client.post("/api/validate", json={"workflow": workflow}).json()

        assert result["valid"] is False
        assert [e["path"] for e in result["errors"]] == ["steps[0].workflow.path"]
        assert "does-not-exist-at-all" in result["errors"][0]["message"]


def test_validate_accepts_a_sub_workflow_step_naming_a_stored_workflow(server):
    with server(success_script) as client:
        workflow = {
            "id": "QaSubPathProbe",
            "steps": [
                {
                    "name": "sub",
                    "workflow": {"path": "Basic", "arguments": {}},
                    "result": {"content_type": "image/jpeg"},
                }
            ],
        }

        result = client.post("/api/validate", json={"workflow": workflow}).json()

        assert result["valid"] is True, result


def test_validate_requires_exactly_one_workflow_source(server):
    with server(success_script) as client:
        assert client.post("/api/validate", json={}).status_code == 400
        assert (
            client.post(
                "/api/validate",
                json={"workflow": valid_workflow(), "workflow_path": "Basic"},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/validate", json={"workflow_path": "../secret"}
            ).status_code
            == 400
        )


def test_validate_endpoint_lists_every_schema_error(server):
    with server(success_script) as client:
        workflow = valid_workflow()
        workflow["variables"] = "not-an-object"
        workflow["steps"][0]["seed"] = "not-a-number"

        result = client.post("/api/validate", json={"workflow": workflow}).json()

        assert result["valid"] is False
        paths = [e["path"] for e in result["errors"]]
        assert "variables" in paths and "steps[0].seed" in paths
        # The joined string is what older clients read
        assert result["error"].startswith("Validation errors (")

        result = client.post(
            "/api/validate", json={"workflow": valid_workflow()}
        ).json()
        assert result["valid"] is True and result["errors"] == []


def test_validate_endpoint_reports_non_schema_exception(server, monkeypatch, caplog):
    """A validator that fails, rather than reporting a verdict, is still an
    invalid answer to the client - but the exception's own message stays in
    the log, since it is internal detail and not the schema's complaint."""
    import dw.workflow

    def raise_boom(self):
        raise RuntimeError("boom")

    monkeypatch.setattr(dw.workflow.Workflow, "validation_errors", raise_boom)

    with server(success_script) as client:
        with caplog.at_level(logging.ERROR):
            result = client.post("/api/validate", json={"workflow": valid_workflow()})

        assert result.status_code == 200
        body = result.json()
        assert body["valid"] is False
        assert "could not be validated" in body["error"]
        assert body["errors"] == [{"path": None, "message": body["error"]}]
        assert "boom" not in json.dumps(body)
        assert "boom" in caplog.text


def test_workflow_browsing_and_confinement(server):
    with server(success_script) as client:
        listing = client.get("/api/workflows").json()
        assert listing["workflows"] == ["Basic"]

        workflow = client.get("/api/workflows/Basic").json()
        assert workflow["id"] == "basic"

        assert client.get("/api/workflows/../secret").status_code == 404
        assert client.get("/api/workflows/nope").status_code == 404

        # #397: a name that is a catalog entry's trailing segment points at
        # the entry it's short for, rather than a bare 404
        client.put("/api/workflows/sub/Basic", json={"workflow": valid_workflow()})
        missed = client.get("/api/workflows/nope2")
        assert missed.status_code == 404
        assert "did you mean" not in missed.json()["detail"]

        short = client.get("/api/workflows/Basic")
        assert (
            short.status_code == 200
        )  # the top-level name still shadows the nested one

        suggested = client.get("/api/workflows/sub%2FBasik")
        assert suggested.status_code == 404
        assert "sub/Basic" in suggested.json()["detail"]


def test_configures_resolves_against_the_listing(server):
    with server(success_script) as client:
        client.put(
            "/api/workflows/templates/tti", json={"workflow": valid_workflow("tti")}
        )

        good = valid_workflow("good")
        good["configures"] = "templates/tti"
        client.put("/api/workflows/models/good", json={"workflow": good})

        typo = valid_workflow("typo")
        typo["configures"] = "templates/nope"
        client.put("/api/workflows/models/typo", json={"workflow": typo})

        details = client.get("/api/workflows").json()["details"]

        assert details["models/good"]["configures"] == "templates/tti"
        assert details["models/typo"]["configures"] == ""
        assert details["models/typo"]["configures_missing"] == "templates/nope"


def test_the_listing_carries_derived_metadata(server):
    with server(success_script) as client:
        client.put(
            "/api/workflows/templates/clip",
            json={"workflow": video_workflow("clip", with_cost=True)},
        )
        tuned = video_workflow("tuned")
        tuned["configures"] = "templates/clip"
        tuned["description"] = "The same clip on a bigger checkpoint."
        client.put("/api/workflows/models/tuned", json={"workflow": tuned})

        details = client.get("/api/workflows").json()["details"]

        clip = details["templates/clip"]
        assert clip["shape"] == "shot"
        assert clip["traits"] == ["has-audio"]
        assert clip["summary"] == "One clip from a prompt."
        assert clip["cost"] == [
            {"device": "cuda", "name": "RTX 4090", "vram_gb": 20, "minutes": 2}
        ]

        tuned = details["models/tuned"]
        assert tuned["shape"] == "shot" and tuned["traits"] == ["has-audio"]
        assert tuned["summary"] == "The same clip on a bigger checkpoint."
        assert tuned["cost"] is None

        basic = details["Basic"]
        assert basic["shape"] == "utility"  # no result block, so no kind
        assert basic["summary"] == "" and basic["cost"] is None
        # nothing the UI reads went away
        assert {
            "kinds",
            "steps",
            "variables",
            "variable_names",
            "description",
            "configures",
            "prompt_refs",
            "origin",
            "writable",
        } <= set(basic)


def test_a_silently_killed_worker_reports_its_exit_and_frees_the_manager(tmp_path):
    """The OOM killer leaves no traceback, so the exit code is the whole
    diagnosis - and the manager must stop believing the dead process is
    alive, or every later call that talks to it fails against a queue
    nobody reads."""
    workflow_dir = tmp_path / "workflows"
    workflow_dir.mkdir()
    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=DyingWorkerManager(),
        history_path=str(tmp_path / "jobs.sqlite"),
    )
    app = create_app(
        workflow_dir=str(workflow_dir),
        output_dir=str(tmp_path / "outputs"),
        job_manager=manager,
    )
    with TestClient(app, base_url="http://localhost") as client:
        # the last reading taken while the worker was still alive
        manager.slots[0].last_memory = {"gpu_available": True, "used": 42}

        job = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        detail = wait_for_status(client, job["id"], TERMINAL_STATES)
        assert detail["status"] == "failed"
        assert "SIGKILL" in detail["error"]
        assert "out-of-memory" in detail["error"]
        assert detail["traceback"] is None

        assert manager.worker_manager.crashed is True
        assert client.get("/api/health").json()["current_job"] is None

        # the one moment the last reading is worth the most is the one that
        # used to answer 503
        response = client.get("/api/memory")
        assert response.status_code == 200
        body = response.json()
        assert body["live"] is False
        assert body["info"] == {"gpu_available": True, "used": 42}
        # and it says the figure is not this moment's, so a caller does not
        # compare it against a live one
        assert body["stale"] is True
        assert body["reason"] == "worker_stopped"


def test_a_slow_worker_is_not_declared_dead(tmp_path):
    """A memory poll that times out against a live worker must fall back to
    the cached reading without marking the process crashed."""

    class SilentWorkerManager(ScriptedWorkerManager):
        def get_result(self, timeout=None):
            raise queue.Empty()

        def crash_details(self):
            return None  # the process is alive, just slow

    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=SilentWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
    )
    manager.worker_manager.worker_active = True
    manager.slots[0].last_memory = {"gpu_available": True}

    status = manager.memory_status(timeout=0.01)
    assert status["live"] is False
    assert status["info"] == {"gpu_available": True}
    assert status["stale"] is True
    assert status["reason"] == "worker_unreachable"
    assert manager.worker_manager.worker_active is True
    assert getattr(manager.worker_manager, "crashed", False) is False


def test_memory_says_why_a_reading_is_not_the_worker_s(tmp_path):
    """The three states a caller has to tell apart: no reading at all, a
    cached one taken while the worker is busy, and a live one. Only the last
    is the worker's memory now, and only those are comparable with each
    other - a reading cached mid-load understates what is resident."""
    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
    )

    # (a) nothing has ever been measured, which means nothing is resident
    stopped = manager.memory_status()
    reading = {
        "live": False,
        "info": None,
        "stale": False,
        "reason": "worker_stopped",
        "age_seconds": None,
    }
    # The first card's reading at the top level, and one entry per card
    card = manager.slots[0].ordinal()
    assert stopped == {**reading, "workers": [{"device": card, **reading}]}

    # (b) a job is running, so the reading on file predates it
    manager._record_memory({"gpu_memory_allocated_mb": 8.125})
    manager.slots[0].last_memory_at -= 60
    manager.slots[0].current_job_id = "abc"
    busy = manager.memory_status()
    assert busy["live"] is False
    assert busy["stale"] is True
    assert busy["reason"] == "job_running"
    assert busy["age_seconds"] >= 60
    assert busy["info"] == {"gpu_memory_allocated_mb": 8.125}


def test_health_names_the_running_job(server):
    """The web UI header's running job: /api/health's `current_job` names
    the job a worker is running (JobManager.running_job_id, #776), and
    clears once it finishes."""
    import threading

    started = threading.Event()
    release = threading.Event()

    def held_script(command):
        started.set()
        release.wait(timeout=5)
        yield from success_script(command)

    with server(held_script) as client:
        assert client.get("/api/health").json()["current_job"] is None
        job = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        assert started.wait(timeout=5)

        health = client.get("/api/health").json()
        assert health["current_job"] == job["id"]
        assert health["workers"][0]["current_job"] == job["id"]

        release.set()
        wait_for_status(client, job["id"], TERMINAL_STATES)
        assert client.get("/api/health").json()["current_job"] is None


def test_clearing_memory_with_no_worker_resident_is_a_no_op_not_a_fault(server):
    """The worker is on-demand, so `worker_alive: false` is the ordinary idle
    state of a server that has not run a job yet (#206) - and both the loaded
    pipelines and the step cache live in that process, so its absence means
    there is nothing left to clear. This used to raise into a 503 saying the
    worker was unavailable, contradicting the health route beside it."""
    with server(success_script) as client:
        assert client.get("/api/health").json()["worker_alive"] is False

        response = client.post("/api/memory/clear")

        assert response.status_code == 200
        body = response.json()
        assert body["cleared"] is True
        # nothing was measured, because there was nothing to measure
        assert body["info"] is None


def test_health_and_memory(server):
    import socket

    with server(success_script) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        # a remote client uses these to confirm which machine answered
        assert health["hostname"] == socket.gethostname()
        assert health["device"] in {"cuda", "mps", "cpu", "xpu"}
        assert health["mcp"] is False

        job = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        wait_for_status(client, job["id"], ["succeeded"])
        memory = client.get("/api/memory").json()
        assert memory["live"] is True
        assert memory["info"]["gpu_available"] is True
        # a live reading is nobody's cache
        assert memory["stale"] is False
        assert memory["reason"] is None


def test_introspection_endpoints(server):
    with server(success_script) as client:
        pipelines = client.get("/api/pipelines").json()["pipelines"]
        assert "ZImagePipeline" in pipelines

        description = client.get("/api/pipelines/ZImagePipeline").json()
        names = [p["name"] for p in description["parameters"]]
        assert "prompt" in names and "num_inference_steps" in names

        assert client.get("/api/pipelines/NoSuchPipeline").status_code == 404
        assert client.get("/api/pipelines/..%2Fetc").status_code == 404

        tasks = client.get("/api/tasks").json()
        assert tasks["commands"] and tasks["image_processors"]


def test_validate_endpoint_flags_signature_typos(server):
    with server(success_script) as client:
        workflow = valid_workflow()
        workflow["steps"][0]["pipeline"]["configuration"]["component_type"] = (
            "ZImagePipeline"
        )
        workflow["steps"][0]["pipeline"]["arguments"]["guidance_scael"] = 3

        result = client.post("/api/validate", json={"workflow": workflow}).json()
        assert result["valid"] is True
        assert any("guidance_scael" in w for w in result["warnings"])

        # schema failure reports invalid, not a warning
        result = client.post(
            "/api/validate", json={"workflow": {"steps": "nope"}}
        ).json()
        assert result["valid"] is False and result["error"]


def test_validate_explains_why_an_unseeded_workflow_caches_nothing(server):
    """`cached_steps: 0` on an unseeded workflow means the cache is off, not
    that it was probed and missed - which is not readable from the number
    alone (#107)."""
    with server(success_script) as client:
        workflow = valid_workflow()
        result = client.post("/api/validate", json={"workflow": workflow}).json()
        assert result["valid"] is True
        assert any("seed" in w and "cached_steps" in w for w in result["warnings"])

        workflow["seed"] = 1
        result = client.post("/api/validate", json={"workflow": workflow}).json()
        assert not any("cached_steps" in w for w in result["warnings"])


def _shots_workspace_with_short_dissolve_assets(
    tmp_path, monkeypatch, shots_frames=124, default_frames=None
):
    """A server whose default workspace's DW_ASSET_DIR is pinned (mirroring
    dw.serve's real startup, dw/serve.py:145) and whose named 'shots'
    workspace holds two mp4 assets too short for a dissolve_frames=130
    dissolve - so a dissolve_videos check against 'shots' must be answered
    from its own library, not the pinned default's.

    Returns (client, workflow): client is a TestClient already inside its
    lifespan context (the caller uses it directly, no further `with`), and
    workflow is the dissolve_videos definition referencing the two assets.
    """
    from dw.workspace import Workspace

    from .test_dissolve_frame_errors import dissolve_workflow, write_mp4

    root = Workspace(tmp_path / "studio", "flag").ensure()
    # Mirrors dw.serve's own startup behavior: DW_ASSET_DIR pinned globally
    # to the default workspace's library, for the CLI/REPL and any worker
    # that inherits the environment rather than being told which workspace's
    # assets to use for this particular job
    monkeypatch.setenv("DW_ASSET_DIR", root.assets)

    manager = JobManager(
        root.outputs,
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
        workflow_dir=root.workflows,
    )
    app = create_app(
        workflow_dir=root.workflows,
        output_dir=root.outputs,
        job_manager=manager,
        prompt_dir=root.prompts,
        asset_dir=root.assets,
        workspace=root.root,
    )
    client = TestClient(app, base_url="http://localhost")
    client.__enter__()
    assert client.post("/api/workspaces", json={"name": "shots"}).status_code == 201

    shots_assets = os.path.join(root.root, "shots", "assets")
    # Too short for the dissolve declared below - the same fixture shape
    # test_dissolve_frame_errors.py uses for the un-scoped version of
    # this check
    write_mp4(os.path.join(shots_assets, "a.mp4"), frames=shots_frames)
    write_mp4(os.path.join(shots_assets, "b.mp4"), frames=shots_frames)
    if default_frames is None:
        # Nothing of the same name in the default workspace - if validation
        # resolves against the pinned default library instead of the named
        # one, it finds no file at all and dissolve_frame_errors silently
        # reports nothing, rather than correctly flagging the overlap
        assert not os.path.exists(os.path.join(root.assets, "a.mp4"))
    else:
        # The same names in the default library, so a check that looked
        # there instead of at the named workspace reaches a different answer
        write_mp4(os.path.join(root.assets, "a.mp4"), frames=default_frames)
        write_mp4(os.path.join(root.assets, "b.mp4"), frames=default_frames)

    workflow = dissolve_workflow(["asset:a.mp4", "asset:b.mp4"], dissolve_frames=130)
    return client, workflow


def test_validate_checks_a_dissolve_asset_against_the_named_workspace(
    tmp_path, monkeypatch
):
    """B8: /api/validate's candidate.validation_errors() runs dissolve_frame_errors,
    which resolves an 'asset:' input through fetch_asset() with no explicit
    asset_dir - so it falls back to dw.assets.get_asset_dir()'s discovery. In
    a real deployment dw.serve pins DW_ASSET_DIR to the *default* workspace's
    own library at startup (dw/serve.py), and that explicit env var wins
    outright over any base_dir-relative walk - so unless the server process
    activates the named workspace's own library first (the ContextVar
    dw/worker.py's execute path already uses), a dissolve check against a
    non-default workspace silently looks at the default workspace's assets
    instead and never sees a too-short input that exists only in its own
    library."""
    client, workflow = _shots_workspace_with_short_dissolve_assets(
        tmp_path, monkeypatch
    )
    with client:
        result = client.post(
            "/api/validate",
            json={"workflow": workflow, "workspace": "shots"},
        ).json()

    assert result["valid"] is False
    assert "124 frames" in result["error"]


def test_submit_job_checks_a_dissolve_asset_against_the_named_workspace(
    tmp_path, monkeypatch
):
    """The same gap as /api/validate, in the pre-queue check admission
    runs for POST /api/jobs (and /rerun) - a bad dissolve must be refused
    with a 400 naming the workspace's own asset, not queued because the
    check looked at the pinned default workspace instead."""
    client, workflow = _shots_workspace_with_short_dissolve_assets(
        tmp_path, monkeypatch
    )
    with client:
        response = client.post(
            "/api/jobs",
            json={"workflow": workflow, "workspace": "shots"},
        )

    assert response.status_code == 400
    assert "124 frames" in response.json()["detail"]


def test_a_named_workspace_asset_shadowing_a_default_one_is_checked_in_its_own_library(
    tmp_path, monkeypatch
):
    """The job manager's own pre-queue check, not only the route's, resolves
    'asset:' against the job's workspace. With the same names in the pinned
    default library at a length too short for the dissolve, a check that
    looked there would refuse a submission (and its rerun) that validate
    accepts."""
    client, workflow = _shots_workspace_with_short_dissolve_assets(
        tmp_path, monkeypatch, shots_frames=400, default_frames=124
    )
    with client:
        verdict = client.post(
            "/api/validate",
            json={"workflow": workflow, "workspace": "shots"},
        ).json()
        assert verdict["valid"] is True, verdict

        submitted = client.post(
            "/api/jobs",
            json={"workflow": workflow, "workspace": "shots"},
        )
        assert submitted.status_code == 201, submitted.json()
        job_id = submitted.json()["id"]
        assert wait_for_status(client, job_id, ["succeeded"])

        rerun = client.post(f"/api/jobs/{job_id}/rerun")
        assert rerun.status_code == 201, rerun.json()


def test_submission_carries_argument_warnings(server):
    with server(success_script) as client:
        workflow = valid_workflow()
        workflow["steps"][0]["pipeline"]["configuration"]["component_type"] = (
            "ZImagePipeline"
        )
        workflow["steps"][0]["pipeline"]["arguments"]["guidance_scael"] = 3
        job = client.post("/api/jobs", json={"workflow": workflow}).json()
        assert any("guidance_scael" in w for w in job["warnings"])
        # a warning does not block the run
        assert wait_for_status(client, job["id"], ["succeeded"])


def test_foreign_origin_requests_are_rejected(server):
    with server(success_script) as client:
        response = client.post(
            "/api/jobs",
            json={"workflow": valid_workflow()},
            headers={"Origin": "https://evil.example"},
        )
        assert response.status_code == 403

        # local origins and origin-less requests (curl, scripts) pass
        assert (
            client.get(
                "/api/health", headers={"Origin": "http://localhost:8765"}
            ).status_code
            == 200
        )
        assert client.get("/api/health").status_code == 200


def _app_bound_to(tmp_path, host):
    """A create_app bound to `host`, with a scripted worker - the shape the
    Host/Origin tests share."""
    workflow_dir = tmp_path / "workflows"
    workflow_dir.mkdir(exist_ok=True)
    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
    )
    return create_app(
        workflow_dir=str(workflow_dir),
        output_dir=str(tmp_path / "outputs"),
        job_manager=manager,
        prompt_dir=str(tmp_path / "prompts"),
        host=host,
    )


def test_origin_matching_the_request_host_is_accepted_on_a_wildcard_bind(tmp_path):
    """A browser on another machine reaches `--host 0.0.0.0` by LAN IP or
    hostname and sends that as its Origin. Same-origin must pass, or the UI
    cannot make a single POST off-loopback."""
    app = _app_bound_to(tmp_path, "0.0.0.0")
    for base in ("http://192.168.1.50:8765", "http://gpu-box.local:8765"):
        with TestClient(app, base_url=base) as client:
            response = client.post(
                "/api/jobs",
                json={"workflow": valid_workflow()},
                headers={"Origin": base},
            )
            assert response.status_code == 201, base


def test_origin_that_differs_from_the_request_host_is_still_rejected(tmp_path):
    """DNS rebinding: the attacker's page has its own Origin while Host is
    whatever their DNS name resolved to. The two differ, so it is refused -
    the same-origin allowance does not weaken the check."""
    app = _app_bound_to(tmp_path, "0.0.0.0")
    with TestClient(app, base_url="http://192.168.1.50:8765") as client:
        response = client.post(
            "/api/jobs",
            json={"workflow": valid_workflow()},
            headers={"Origin": "http://evil.example"},
        )
        assert response.status_code == 403


def test_origin_comparison_ignores_scheme_and_port(tmp_path):
    """A TLS-terminating proxy forwards Host as-is while the browser's Origin
    is https and may carry a different port; only the hostname matters."""
    app = _app_bound_to(tmp_path, "0.0.0.0")
    with TestClient(app, base_url="http://gpu-box.local:8765") as client:
        response = client.get(
            "/api/health", headers={"Origin": "https://gpu-box.local"}
        )
        assert response.status_code == 200


def test_origin_naming_the_configured_bind_host_is_accepted(tmp_path):
    """`--host my-server.local` accepts that Origin regardless of Host, the
    same allowance the Host check already makes for the bind address."""
    app = _app_bound_to(tmp_path, "my-server.local")
    with TestClient(app, base_url="http://my-server.local") as client:
        response = client.get(
            "/api/health", headers={"Origin": "http://my-server.local:9999"}
        )
        assert response.status_code == 200


def test_opaque_origin_is_rejected(tmp_path):
    """A sandboxed iframe or a file:// page sends `Origin: null`, which has
    no hostname. It must not slip through the same-origin clause against a
    request whose Host carries no hostname either."""
    app = _app_bound_to(tmp_path, "0.0.0.0")
    # driven at the ASGI level: an httpx/TestClient request always carries a
    # Host header, and it is a request with no hostname at all that the
    # same-origin clause used to let an opaque Origin match
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "path": "/api/health",
        "raw_path": b"/api/health",
        "root_path": "",
        "query_string": b"",
        "scheme": "http",
        "server": None,
        "client": ("192.168.1.50", 5000),
        "headers": [(b"origin", b"null")],
    }
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    assert sent[0]["status"] == 403


def test_loopback_origin_is_accepted_for_any_host(tmp_path):
    """An SSH tunnel's browser sends a loopback Origin; that keeps working."""
    app = _app_bound_to(tmp_path, "0.0.0.0")
    with TestClient(app, base_url="http://192.168.1.50:8765") as client:
        response = client.get(
            "/api/health", headers={"Origin": "http://127.0.0.1:8765"}
        )
        assert response.status_code == 200


def test_foreign_host_header_requests_are_rejected(tmp_path):
    """Defense-in-depth for clients that never send Origin (curl, scripts,
    the MCP client): a Host header naming an unrelated public domain is
    rejected even though the Origin check above never sees it."""
    workflow_dir = tmp_path / "workflows"
    workflow_dir.mkdir()
    (workflow_dir / "Basic.json").write_text(json.dumps(valid_workflow("basic")))
    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
    )
    app = create_app(
        workflow_dir=str(workflow_dir),
        output_dir=str(tmp_path / "outputs"),
        job_manager=manager,
        prompt_dir=str(tmp_path / "prompts"),
    )
    with TestClient(app, base_url="http://localhost") as client:
        # a genuinely local Host passes
        assert client.get("/api/health").status_code == 200
        assert (
            client.get("/api/health", headers={"Host": "127.0.0.1"}).status_code == 200
        )
        # a Host claiming to be some unrelated public domain does not
        response = client.get("/api/health", headers={"Host": "evil.example"})
        assert response.status_code == 400


def test_configured_bind_host_is_allowed(tmp_path):
    """A deployment bound to one specific non-loopback address still
    accepts requests addressed to that host."""
    workflow_dir = tmp_path / "workflows"
    workflow_dir.mkdir()
    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
    )
    app = create_app(
        workflow_dir=str(workflow_dir),
        output_dir=str(tmp_path / "outputs"),
        job_manager=manager,
        prompt_dir=str(tmp_path / "prompts"),
        host="my-server.local",
    )
    with TestClient(app, base_url="http://my-server.local") as client:
        assert client.get("/api/health").status_code == 200
    with TestClient(app, base_url="http://other.example") as client:
        assert client.get("/api/health").status_code == 400


def test_bearer_token_gates_the_api_when_configured(tmp_path):
    """A static token, when configured, is required on /api/* but not on
    static assets - EventSource also accepts it as a query parameter since
    it cannot set custom headers."""
    workflow_dir = tmp_path / "workflows"
    workflow_dir.mkdir()
    (workflow_dir / "Basic.json").write_text(json.dumps(valid_workflow("basic")))
    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
    )
    app = create_app(
        workflow_dir=str(workflow_dir),
        output_dir=str(tmp_path / "outputs"),
        job_manager=manager,
        prompt_dir=str(tmp_path / "prompts"),
        token="s3cr3t",
    )
    with TestClient(app, base_url="http://localhost") as client:
        # missing token
        assert client.get("/api/health").status_code == 401
        # wrong token
        assert (
            client.get(
                "/api/health", headers={"Authorization": "Bearer nope"}
            ).status_code
            == 401
        )
        # correct token
        assert (
            client.get(
                "/api/health", headers={"Authorization": "Bearer s3cr3t"}
            ).status_code
            == 200
        )

        job = client.post(
            "/api/jobs",
            json={"workflow": valid_workflow()},
            headers={"Authorization": "Bearer s3cr3t"},
        ).json()

        # the SSE route accepts the token as a query param too, since
        # EventSource cannot set custom headers
        assert (
            client.get(f"/api/jobs/{job['id']}/events?token=s3cr3t").status_code == 200
        )
        assert client.get(f"/api/jobs/{job['id']}/events").status_code == 401


def test_save_workflow_roundtrip_and_confinement(server, tmp_path):
    with server(success_script) as client:
        workflow = valid_workflow("saved")
        response = client.put("/api/workflows/sub/Saved", json={"workflow": workflow})
        assert response.status_code == 200
        assert client.get("/api/workflows/sub/Saved").json()["id"] == "saved"
        assert "sub/Saved" in client.get("/api/workflows").json()["workflows"]

        # schema-invalid definitions never reach disk
        response = client.put(
            "/api/workflows/Broken", json={"workflow": {"steps": "nope"}}
        )
        assert response.status_code == 400
        assert client.get("/api/workflows/Broken").status_code == 404

        # delete: removes exactly the named workflow, confined the same way
        assert client.delete("/api/workflows/sub/Saved").status_code == 200
        assert client.get("/api/workflows/sub/Saved").status_code == 404
        assert client.delete("/api/workflows/sub/Saved").status_code == 404
        assert client.delete("/api/workflows/..%2Fconftest").status_code == 404

        # writes stay confined to the workflow directory: a literal ../ is
        # normalized away before routing; an encoded one reaches the route
        # and must be refused by path validation
        for evasion in ("/api/workflows/../escape", "/api/workflows/..%2Fescape"):
            response = client.put(evasion, json={"workflow": valid_workflow()})
            assert response.status_code in (400, 404, 405), evasion
        assert not (tmp_path / "escape.json").exists()


def test_gallery_lists_media_and_reads_metadata(server, tmp_path):
    from PIL import Image
    from dw.writers import embed_image_metadata, read_embedded_metadata

    with server(success_script) as client:
        outputs = tmp_path / "outputs"

        # a plain image, a video stand-in, and a text deliverable (#238)
        Image.new("RGB", (4, 4)).save(outputs / "plain-gen.0-0.0.png")
        (outputs / "clip-gen.0-0.0.mp4").write_bytes(b"\x00" * 10)
        (outputs / "notes.txt").write_text("not media")

        # an image saved the way the engine saves it, metadata embedded
        metadata = {"step_name": "gen", "workflow": valid_workflow("from_image")}
        embed_image_metadata(
            Image.new("RGB", (4, 4)),
            str(outputs / "meta-gen.0-0.0.png"),
            "image/png",
            metadata,
        )

        listing = client.get("/api/gallery").json()
        names = {f["name"] for f in listing["files"]}
        assert names == {
            "plain-gen.0-0.0.png",
            "clip-gen.0-0.0.mp4",
            "meta-gen.0-0.0.png",
            "notes.txt",
        }
        kinds = {f["name"]: f["kind"] for f in listing["files"]}
        assert kinds["clip-gen.0-0.0.mp4"] == "video"
        assert kinds["notes.txt"] == "text"

        # metadata endpoint: full workflow comes back for the editor
        response = client.get("/api/gallery/meta-gen.0-0.0.png/metadata").json()
        assert response["metadata"]["workflow"]["id"] == "from_image"
        # an image without metadata answers null, not an error
        assert (
            client.get("/api/gallery/plain-gen.0-0.0.png/metadata").json()["metadata"]
            is None
        )

        # an .otioz reports its timeline in `media` (#1254)
        import json as _json
        import zipfile as _zip

        clip = {
            "OTIO_SCHEMA": "Clip.1",
            "name": "shot 0",
            "source_range": {
                "duration": {"rate": 24.0, "value": 48},
                "start_time": {"rate": 24.0, "value": 0},
            },
            "media_reference": {"target_url": "media/a.mp4"},
        }
        doc = {
            "name": "cut",
            "tracks": {
                "children": [{"kind": "Video", "name": "Video", "children": [clip]}]
            },
        }
        with _zip.ZipFile(outputs / "cut.otioz", "w") as z:
            z.writestr("content.otio", _json.dumps(doc))
            z.writestr("media/a.mp4", b"x")
        timeline = client.get("/api/gallery/cut.otioz/metadata").json()["media"]
        assert timeline["kind"] == "timeline"
        assert timeline["members"] == ["content.otio", "media/a.mp4"]
        assert timeline["tracks"][0]["items"][0]["seconds"] == 2.0

        # confinement
        assert client.get("/api/gallery/..%2Fsecret.png/metadata").status_code == 404

        # the read-side mirror also handles EXIF (jpeg) round trips
        embed_image_metadata(
            Image.new("RGB", (4, 4)), str(outputs / "meta.jpg"), "image/jpeg", metadata
        )
        assert read_embedded_metadata(str(outputs / "meta.jpg"))["step_name"] == "gen"


def test_gallery_metadata_measures_an_image_and_can_omit_the_workflow(server, tmp_path):
    """#922: an image's `media` was null, so its size was only in the
    arguments the pipeline was asked for; `include_workflow=false` drops
    the embedded definition."""
    from PIL import Image
    from dw.writers import embed_image_metadata

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        metadata = {"step_name": "gen", "workflow": valid_workflow("from_image")}
        embed_image_metadata(
            Image.new("RGB", (6, 4)),
            str(outputs / "m.0-0.0.jpg"),
            "image/jpeg",
            metadata,
        )
        full = client.get("/api/gallery/m.0-0.0.jpg/metadata").json()
        assert full["media"] == {
            "kind": "image",
            "width": 6,
            "height": 4,
            "mode": "RGB",
        }
        assert full["findings"] == []
        assert full["metadata"]["workflow"]["id"] == "from_image"

        lean = client.get(
            "/api/gallery/m.0-0.0.jpg/metadata?include_workflow=false"
        ).json()
        assert "workflow" not in lean["metadata"]
        assert lean["metadata"]["workflow_omitted"] is True
        assert lean["metadata"]["step_name"] == "gen"
        assert lean["media"]["width"] == 6


def test_gallery_metadata_reports_alpha_coverage(server, tmp_path):
    """#1735: `mode: RGBA` only says the channel exists; a transparent
    ground and a painted white one must read differently."""
    from PIL import Image

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        cutout = Image.new("RGBA", (4, 4), (255, 255, 255, 0))
        cutout.paste((200, 0, 0, 255), (0, 0, 2, 2))
        cutout.putpixel((3, 3), (200, 0, 0, 128))
        cutout.save(outputs / "cutout.0-0.0.png")
        Image.new("RGBA", (4, 4), "white").save(outputs / "white.0-0.0.png")
        palette = Image.new("P", (4, 4), 0)
        palette.save(outputs / "key.0-0.0.png", transparency=0)

        def metadata(name):
            return client.get(f"/api/gallery/{name}/metadata").json()

        body = metadata("cutout.0-0.0.png")
        assert body["media"]["alpha"] == {
            "min": 0,
            "max": 255,
            "transparent_fraction": 0.6875,
            "partial_fraction": 0.0625,
            "opaque_fraction": 0.25,
        }
        assert body["findings"] == []

        opaque = metadata("white.0-0.0.png")
        assert opaque["media"]["alpha"]["opaque_fraction"] == 1.0
        assert opaque["media"]["alpha"]["min"] == 255
        assert [f["rule"] for f in opaque["findings"]] == ["alpha_opaque"]
        assert opaque["findings"][0]["severity"] == "info"

        assert metadata("key.0-0.0.png")["media"]["alpha"]["max"] == 0


def test_gallery_metadata_describes_audio_and_video(server, tmp_path):
    """A generated mp3 answered metadata: null and nothing else, so every
    duration and level check was ffprobe by hand. The route now says what
    the server knows."""
    from PIL import Image
    from tests.test_media_info import write_mp4, write_wav

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_wav(outputs / "score-gen.0-0.0.wav", seconds=2.0)
        write_mp4(outputs / "shot-gen.0-0.0.mp4", frames=12, fps=6)
        Image.new("RGB", (4, 4)).save(outputs / "still-gen.0-0.0.png")

        score = client.get("/api/gallery/score-gen.0-0.0.wav/metadata").json()
        assert score["metadata"] is None
        assert score["media"]["kind"] == "audio"
        assert score["media"]["duration_seconds"] == pytest.approx(2.0, abs=0.01)
        assert score["media"]["channels"] == 2

        shot = client.get("/api/gallery/shot-gen.0-0.0.mp4/metadata").json()
        assert shot["media"]["kind"] == "video"
        assert shot["media"]["frame_count"] == 12

        still = client.get("/api/gallery/still-gen.0-0.0.png/metadata").json()
        assert still["media"] == {
            "kind": "image",
            "width": 4,
            "height": 4,
            "mode": "RGB",
        }


def test_gallery_metadata_probe_false_reads_the_tag_without_decoding(server, tmp_path):
    """#1899: the job page asks every video output for its seed line, and
    the route decoded and hashed each soundtrack to answer. `probe=false`
    leaves `media` null - no probe, so no `pcm_sha256` - and still returns
    the embedded record, without its workflow when that is declined too."""
    from dw import media, writers
    from tests.test_media_info import write_mp4, write_wav

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        shot = outputs / "shot-gen.0-0.0.mp4"
        write_mp4(shot, frames=12, fps=6)
        recipe = {
            "step_name": "gen",
            "arguments": {"seed": 7},
            "workflow": valid_workflow("from_video"),
        }
        media.faststart(str(shot), tags=writers.video_metadata_tags(recipe))
        write_wav(outputs / "score-gen.0-0.0.wav", seconds=2.0)
        url = "/api/gallery/shot-gen.0-0.0.mp4/metadata"

        full = client.get(url).json()
        assert len(full["media"]["pcm_sha256"]) == 64
        assert full["metadata"]["workflow"]["id"] == "from_video"

        cheap = client.get(f"{url}?probe=false&include_workflow=false").json()
        assert cheap["media"] is None
        assert cheap["findings"] == []
        assert cheap["metadata"] == {
            "step_name": "gen",
            "arguments": {"seed": 7},
            "workflow_omitted": True,
        }
        assert cheap["name"] == full["name"] and cheap["source"] == "output"

        score = client.get("/api/gallery/score-gen.0-0.0.wav/metadata?probe=false")
        assert score.json()["media"] is None
        assert client.get(f"{url}?probe=maybe").status_code == 422


def test_gallery_metadata_accepts_an_output_reference(server, tmp_path):
    """A name copied from an 'output:' reference used to 404 with "path does
    not exist" instead of resolving - the prefix was joined straight into the
    path rather than stripped first (#356)."""
    from tests.test_media_info import write_wav

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_wav(outputs / "score-gen.0-0.0.wav", seconds=2.0)

        plain = client.get("/api/gallery/score-gen.0-0.0.wav/metadata")
        prefixed = client.get("/api/gallery/output:score-gen.0-0.0.wav/metadata")

        assert prefixed.status_code == plain.status_code == 200
        assert prefixed.json()["media"]["duration_seconds"] == pytest.approx(
            2.0, abs=0.01
        )


def test_gallery_output_reference_traversal_is_still_refused(server, tmp_path):
    """Stripping the 'output:' prefix must not open a new escape - the
    stripped remainder still goes through validate_path (#356)."""
    with server(success_script) as client:
        response = client.get("/api/gallery/output:../jobs.sqlite/metadata")
        assert response.status_code == 404
        assert (tmp_path / "jobs.sqlite").exists()


def test_gallery_lists_media_duration_when_asked(server, tmp_path):
    """size and mtime are misleading proxies for a take's length - a
    bitrate difference can make a shorter file the bigger one - so
    ?media=true adds duration_seconds per entry, bounded by the page
    returned rather than the whole library (#356)."""
    from tests.test_media_info import write_mp4, write_wav

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_wav(outputs / "score-gen.0-0.0.wav", seconds=2.0)
        write_mp4(outputs / "shot-gen.0-0.0.mp4", frames=12, fps=6)

        default = client.get("/api/gallery").json()
        assert all("duration_seconds" not in e for e in default["files"])

        with_media = client.get("/api/gallery", params={"media": "true"}).json()
        by_name = {e["name"]: e for e in with_media["files"]}
        assert by_name["score-gen.0-0.0.wav"]["duration_seconds"] == pytest.approx(
            2.0, abs=0.01
        )
        assert by_name["shot-gen.0-0.0.mp4"]["duration_seconds"] == pytest.approx(
            2.0, abs=0.1
        )


def test_gallery_audio_extracts_a_videos_soundtrack(server, tmp_path):
    """get_output_audio refused video/mp4 outright, so a generated clip's
    soundtrack could only be heard by fetching the file and demuxing it by
    hand (#193). The route hands the track back as WAV."""
    import io
    import wave
    from tests.test_media_info import write_mp4

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_mp4(outputs / "shot-gen.0-0.0.mp4", frames=12, fps=6)

        response = client.get("/api/gallery/shot-gen.0-0.0.mp4/audio")

        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/wav"
        assert float(response.headers["x-dw-duration"]) == pytest.approx(2.0, abs=0.1)
        assert "x-dw-excerpt-start" not in response.headers
        with wave.open(io.BytesIO(response.content)) as handle:
            assert handle.getframerate() == 8000
            assert handle.getnchannels() == 2


def test_gallery_spectrogram_draws_the_track_and_says_what_it_shows(server, tmp_path):
    """#2215: a picture for a client that cannot play audio. A name with a
    folder must reach this route too, not the greedy file route."""
    from tests.test_media_info import write_mp4, write_wav

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        (outputs / "run").mkdir(parents=True)
        write_wav(outputs / "run" / "score.wav", seconds=2.0)
        write_mp4(outputs / "mute.mp4", with_audio=False)

        url = "/api/gallery/run/score.wav/spectrogram"
        whole = client.get(url)
        part = client.get(url, params={"start": 0.5, "duration": 1})

        assert whole.status_code == 200
        assert whole.headers["content-type"] == "image/png"
        assert whole.content.startswith(b"\x89PNG")
        assert float(whole.headers["x-dw-excerpt-start"]) == 0
        assert float(whole.headers["x-dw-excerpt-duration"]) == pytest.approx(2.0)
        assert whole.headers["x-dw-frequency-hz"] == "30,4000"
        assert whole.headers["x-dw-level-db"] == "-90,-10"
        assert whole.headers["x-dw-channels"] == "2"
        assert whole.headers["x-dw-silent"] == "false"
        assert float(part.headers["x-dw-excerpt-start"]) == 0.5
        assert float(part.headers["x-dw-excerpt-duration"]) == 1.0
        assert float(part.headers["x-dw-duration"]) == pytest.approx(2.0)

        refused = client.get(url, params={"start": -1})
        assert refused.status_code == 400 and "`start`" in refused.json()["detail"]
        mute = client.get("/api/gallery/mute.mp4/spectrogram")
        assert mute.status_code == 404 and "no soundtrack" in mute.json()["detail"]
        missing = client.get("/api/gallery/none.wav/spectrogram")
        assert missing.status_code == 404


def test_gallery_audio_serves_an_audio_file_as_itself_when_asked_whole(
    server, tmp_path
):
    from tests.test_media_info import write_wav

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_wav(outputs / "score-gen.0-0.0.wav", seconds=1.0)
        raw = (outputs / "score-gen.0-0.0.wav").read_bytes()

        response = client.get("/api/gallery/score-gen.0-0.0.wav/audio")

        assert response.status_code == 200
        assert response.content == raw
        assert float(response.headers["x-dw-duration"]) == pytest.approx(1.0, abs=0.05)
        # mimetypes says audio/x-wav on macOS and audio/wav elsewhere; an
        # extract says audio/wav, and the whole file must say the same
        assert response.headers["content-type"] == "audio/wav"


def test_gallery_audio_serving_a_whole_file_does_not_decode_it(server, tmp_path):
    """The "nothing to extract" fast path used to call probe_media for one
    header, which decodes the whole track to measure its level (#193 review).
    A four-minute mp3 must not pay for that decode just to answer duration."""
    import av
    from tests.test_media_info import write_wav
    from unittest import mock

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_wav(outputs / "score-gen.0-0.0.wav", seconds=1.0)

        # probe_media catches a decode failure and returns the fields already
        # gathered (duration included), so a decode call must be *counted*
        # here rather than made to raise - a raise inside the decode loop is
        # swallowed by probe_media's own except-and-degrade path and would
        # never surface as a test failure.
        called = []
        original_decode = av.container.InputContainer.decode

        def counting_decode(self, *args, **kwargs):
            called.append(True)
            yield from original_decode(self, *args, **kwargs)

        with mock.patch.object(av.container.InputContainer, "decode", counting_decode):
            response = client.get("/api/gallery/score-gen.0-0.0.wav/audio")

        assert response.status_code == 200
        assert float(response.headers["x-dw-duration"]) == pytest.approx(1.0, abs=0.05)
        assert called == [], "serving a whole audio file decoded it"


def test_gallery_audio_refuses_to_extract_a_whole_track_over_the_inline_cap(
    server, tmp_path
):
    """A whole-track request on a long video used to decode and ship the
    entire WAV before the MCP side refused it. The route projects the WAV
    size from the container's headers first and answers 413 - naming
    `start`/`duration` - without decoding a frame (#193 review)."""
    import av
    from unittest import mock
    from tests.test_media_info import write_mp4

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        # 100 s at 8 kHz stereo 16-bit is 3.2 MB of PCM, 4.27 MB as base64
        write_mp4(outputs / "long-gen.0-0.0.mp4", frames=100, fps=1)

        called = []
        original_decode = av.container.InputContainer.decode

        def counting_decode(self, *args, **kwargs):
            called.append(True)
            yield from original_decode(self, *args, **kwargs)

        with mock.patch.object(av.container.InputContainer, "decode", counting_decode):
            response = client.get("/api/gallery/long-gen.0-0.0.mp4/audio")

        assert response.status_code == 413
        detail = response.json()["detail"]
        assert "start" in detail and "duration" in detail
        assert called == [], "a refused whole-track request decoded the file"

        # an excerpt of the same file is still served
        with mock.patch.object(av.container.InputContainer, "decode", counting_decode):
            excerpt = client.get(
                "/api/gallery/long-gen.0-0.0.mp4/audio",
                params={"start": 10, "duration": 1},
            )
        assert excerpt.status_code == 200


def test_gallery_audio_cuts_an_excerpt_and_names_it(server, tmp_path):
    import io
    import wave
    from tests.test_media_info import write_wav

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_wav(outputs / "score-gen.0-0.0.wav", seconds=4.0)

        response = client.get(
            "/api/gallery/score-gen.0-0.0.wav/audio",
            params={"start": 1.0, "duration": 0.5},
        )

        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/wav"
        assert response.headers["x-dw-excerpt-start"] == "1.0"
        assert float(response.headers["x-dw-excerpt-duration"]) == pytest.approx(
            0.5, abs=0.02
        )
        assert float(response.headers["x-dw-duration"]) == pytest.approx(4.0, abs=0.05)
        with wave.open(io.BytesIO(response.content)) as handle:
            assert handle.getnframes() == pytest.approx(4000, abs=100)


def test_gallery_audio_refuses_a_bad_excerpt_and_a_mute_file(server, tmp_path):
    from tests.test_media_info import write_mp4, write_wav

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_wav(outputs / "score-gen.0-0.0.wav", seconds=2.0)
        write_mp4(outputs / "mute-gen.0-0.0.mp4", frames=6, fps=6, with_audio=False)

        past = client.get(
            "/api/gallery/score-gen.0-0.0.wav/audio",
            params={"start": 5.0, "duration": 1.0},
        )
        assert past.status_code == 400
        assert "past the end" in past.json()["detail"]

        mute = client.get("/api/gallery/mute-gen.0-0.0.mp4/audio")
        assert mute.status_code == 404
        assert "soundtrack" in mute.json()["detail"]

        still = client.get("/api/gallery/missing.png/audio")
        assert still.status_code == 404


def test_gallery_audio_reads_an_asset_reference(asset_server, tmp_path):
    from tests.test_media_info import write_wav

    with asset_server(success_script) as client:
        write_wav(tmp_path / "assets" / "bed.wav", seconds=1.0)

        response = client.get(
            "/api/gallery/asset:bed.wav/audio", params={"start": 0.0, "duration": 0.25}
        )

        assert response.status_code == 200
        assert float(response.headers["x-dw-excerpt-duration"]) == pytest.approx(
            0.25, abs=0.02
        )


def _png_of(tile):
    import base64
    import io
    from PIL import Image

    return Image.open(io.BytesIO(base64.b64decode(tile["data"])))


def test_gallery_frames_returns_the_moments_asked_for(server, tmp_path):
    """No tool returned a frame of a video, so judging a clip meant handing
    the user the file (#193, #245). The route seeks out the moments named."""
    from tests.test_media_frames import write_ramp_mp4

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_ramp_mp4(
            outputs / "shot-gen.0-0.0.mp4", frames=24, fps=6, width=64, height=32
        )

        response = client.get(
            "/api/gallery/shot-gen.0-0.0.mp4/frames",
            params={"at": "0.0,frame:12", "max_dimension": "32"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["frame_count"] == 24 and body["fps"] == 6.0
        assert [t["frame"] for t in body["tiles"]] == [0, 12]
        assert body["tiles"][0]["mime_type"] == "image/png"
        assert body["tiles"][0]["width"] == 32  # downscaled to max_dimension
        assert _png_of(body["tiles"][0]).size == (32, 16)


def test_gallery_frames_shrinks_tiles_together_under_max_total_bytes(server, tmp_path):
    """A caller with a byte budget gets every tile, shrunk to one shared
    size, rather than a client decoding and re-encoding the answer."""
    from tests.test_media_frames import write_ramp_mp4

    with server(success_script) as client:
        write_ramp_mp4(
            tmp_path / "outputs" / "wide.mp4", frames=24, fps=6, width=512, height=256
        )
        params = {"at": "0.0,1.0,2.0", "max_dimension": "512"}
        whole = client.get("/api/gallery/wide.mp4/frames", params=params).json()
        total = sum(len(t["data"]) for t in whole["tiles"])
        budget = total // 3
        fitted = client.get(
            "/api/gallery/wide.mp4/frames",
            params={**params, "max_total_bytes": str(budget)},
        ).json()

        assert len(fitted["tiles"]) == 3
        assert fitted["downscaled_to"] is not None and fitted["downscaled_to"] < 512
        assert len({t["width"] for t in fitted["tiles"]}) == 1
        assert sum(len(t["data"]) for t in fitted["tiles"]) <= budget


def test_gallery_frames_without_a_budget_is_unchanged(server, tmp_path):
    from tests.test_media_frames import write_ramp_mp4

    with server(success_script) as client:
        write_ramp_mp4(
            tmp_path / "outputs" / "wide.mp4", frames=24, fps=6, width=512, height=256
        )
        body = client.get(
            "/api/gallery/wide.mp4/frames", params={"at": "0.0", "max_dimension": "512"}
        ).json()
        assert body["downscaled_to"] is None
        assert body["tiles"][0]["width"] == 512


def test_gallery_frames_seams_read_a_joined_outputs_recorded_shots(server, tmp_path):
    """#385: `seams` without `boundaries` was a 400 - the file carried no
    seams of its own. An output whose run recorded shots for it now answers
    from the manifest, named as recorded; `media.shots` in the metadata is
    the same list. A file whose run recorded none still needs `boundaries`."""
    import json

    from tests.test_media_frames import write_ramp_mp4

    with server(success_script) as client:
        run = tmp_path / "outputs" / "cut" / "20260924-000000-0123abcd"
        run.mkdir(parents=True)
        write_ramp_mp4(run / "cut.mp4", frames=24, fps=6, width=64, height=32)
        write_ramp_mp4(run / "other.mp4", frames=24, fps=6, width=64, height=32)
        shots = [
            {
                "name": "shot@wide",
                "start_frame": 0,
                "num_frames": 10,
                "start_sample": None,
                "num_samples": None,
            },
            {
                "name": "shot@close",
                "start_frame": 10,
                "num_frames": 14,
                "start_sample": None,
                "num_samples": None,
            },
        ]
        (run / "manifest.json").write_text(
            json.dumps(
                {
                    "steps": [
                        {"step": "cut", "files": ["cut.mp4"], "shots": shots},
                        {"step": "other", "files": ["other.mp4"]},
                    ]
                }
            )
        )
        name = "cut/20260924-000000-0123abcd/cut.mp4"

        response = client.get(f"/api/gallery/{name}/frames", params={"seams": "true"})
        assert response.status_code == 200, response.text
        (tile,) = response.json()["tiles"]
        assert tile["label"] == "seam 1: shot@wide | shot@close"

        metadata = client.get(f"/api/gallery/{name}/metadata").json()
        assert metadata["media"]["shots"] == shots

        refused = client.get(
            "/api/gallery/cut/20260924-000000-0123abcd/other.mp4/frames",
            params={"seams": "true"},
        )
        assert refused.status_code == 400
        assert "boundaries" in refused.json()["detail"]


def test_gallery_frames_seams_read_a_linked_assets_recorded_shots(
    asset_server, tmp_path
):
    """#430: `seams` without `boundaries` on a linked asset (`keep_output`'s
    sidecar manifest, `record_kept_shots`) was refused with "this file's run
    recorded no shots for it" even though `get_gallery_metadata`'s
    `media.shots` had them - the route only ever checked the *output*
    manifest (`recorded_shots`), never the asset sidecar (`shots_beside`)
    that `get_gallery_metadata`/`assess_output` already read."""
    import json

    from tests.test_media_frames import write_ramp_mp4

    with asset_server(success_script) as client:
        assets = tmp_path / "assets"
        assets.mkdir(parents=True, exist_ok=True)
        write_ramp_mp4(assets / "cast.mp4", frames=24, fps=6, width=64, height=32)
        shots = [
            {
                "name": "shot@wide",
                "start_frame": 0,
                "num_frames": 10,
                "start_sample": None,
                "num_samples": None,
            },
            {
                "name": "shot@close",
                "start_frame": 10,
                "num_frames": 14,
                "start_sample": None,
                "num_samples": None,
            },
        ]
        (assets / "manifest.json").write_text(
            json.dumps(
                {
                    "steps": [
                        {"step": "keep_output", "files": ["cast.mp4"], "shots": shots}
                    ]
                }
            )
        )

        response = client.get(
            "/api/gallery/asset:cast.mp4/frames", params={"seams": "true"}
        )
        assert response.status_code == 200, response.text
        (tile,) = response.json()["tiles"]
        assert tile["label"] == "seam 1: shot@wide | shot@close"

        metadata = client.get("/api/gallery/asset:cast.mp4/metadata").json()
        assert metadata["media"]["shots"] == shots


def test_gallery_frames_crop_names_the_same_source_region_at_any_max_dimension(
    server, tmp_path
):
    """#303: a crop box used to be resolved (and applied) against the
    already-downscaled tiles, so the same crop query named a different
    region at different max_dimension - and, for a contact sheet, could be
    refused as outside the image even when it was inside the source frame.
    Crop is now resolved once against the clip's real width/height and cut
    from each source frame before any downscale, so the same box names the
    same region regardless of max_dimension."""
    from tests.test_media_frames import write_split_mp4

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_split_mp4(
            outputs / "shot-gen.0-0.0.mp4", width=64, height=32, left=50, right=200
        )

        small = client.get(
            "/api/gallery/shot-gen.0-0.0.mp4/frames",
            params={"at": "0.0", "crop": "32,0,32,32", "max_dimension": "16"},
        )
        large = client.get(
            "/api/gallery/shot-gen.0-0.0.mp4/frames",
            params={"at": "0.0", "crop": "32,0,32,32", "max_dimension": "512"},
        )

        assert small.status_code == 200 and large.status_code == 200
        assert small.json()["crop"] == [32, 0, 32, 32]
        assert large.json()["crop"] == [32, 0, 32, 32]
        # both name the right half - grey 200 - at whatever max_dimension
        import numpy

        for response in (small, large):
            image = _png_of(response.json()["tiles"][0]).convert("L")
            assert int(numpy.asarray(image).mean().round()) == pytest.approx(200, abs=6)


def test_gallery_frames_crop_is_cut_from_the_source_frame_in_count_mode(
    server, tmp_path
):
    """The tester's exact repro: an in-bounds source-pixel crop box was
    wrongly refused as outside the image in `count` mode, because it was
    checked against the tiny assembled contact sheet rather than the source
    frame. A source-pixel crop box must be accepted and applied per frame."""
    from tests.test_media_frames import write_split_mp4

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_split_mp4(
            outputs / "shot-gen.0-0.0.mp4", width=64, height=32, left=50, right=200
        )

        response = client.get(
            "/api/gallery/shot-gen.0-0.0.mp4/frames",
            params={"count": 4, "crop": "32,0,32,32", "max_dimension": "16"},
        )

        assert response.status_code == 200
        assert response.json()["crop"] == [32, 0, 32, 32]


def test_gallery_frames_makes_a_contact_sheet(server, tmp_path):
    from tests.test_media_frames import write_ramp_mp4

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_ramp_mp4(outputs / "shot-gen.0-0.0.mp4", frames=24, fps=6)

        response = client.get(
            "/api/gallery/shot-gen.0-0.0.mp4/frames", params={"count": 4}
        )

        assert response.status_code == 200
        tiles = response.json()["tiles"]
        assert len(tiles) == 1
        assert tiles[0]["label"] == "contact sheet, 4 frames"
        assert tiles[0]["frames"] == [0, 8, 15, 23]


def test_gallery_frames_pairs_the_frames_at_each_seam(server, tmp_path):
    from tests.test_media_frames import write_ramp_mp4

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_ramp_mp4(outputs / "cut-gen.0-0.0.mp4", frames=24, fps=6)

        response = client.get(
            "/api/gallery/cut-gen.0-0.0.mp4/frames",
            params={"seams": "true", "boundaries": "8,16", "names": "a,b,c"},
        )

        assert response.status_code == 200
        tiles = response.json()["tiles"]
        assert [t["label"] for t in tiles] == ["seam 1: a | b", "seam 2: b | c"]

        second = client.get(
            "/api/gallery/cut-gen.0-0.0.mp4/frames",
            params={"seams": "2", "boundaries": "8,16"},
        )
        assert [t["label"] for t in second.json()["tiles"]] == [
            "seam 2: shot 2 | shot 3"
        ]


def test_gallery_frames_refuses_bad_selectors(server, tmp_path):
    from tests.test_media_frames import write_ramp_mp4
    from tests.test_media_info import write_wav

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_ramp_mp4(outputs / "shot-gen.0-0.0.mp4", frames=6, fps=6)
        write_wav(outputs / "score-gen.0-0.0.wav")

        none = client.get("/api/gallery/shot-gen.0-0.0.mp4/frames")
        assert none.status_code == 400 and "one of" in none.json()["detail"]

        two = client.get(
            "/api/gallery/shot-gen.0-0.0.mp4/frames", params={"count": 2, "at": "0"}
        )
        assert two.status_code == 400

        no_boundaries = client.get(
            "/api/gallery/shot-gen.0-0.0.mp4/frames", params={"seams": "true"}
        )
        assert no_boundaries.status_code == 400
        assert "boundaries" in no_boundaries.json()["detail"]

        past = client.get(
            "/api/gallery/shot-gen.0-0.0.mp4/frames", params={"at": "9.0"}
        )
        assert past.status_code == 400 and "past the end" in past.json()["detail"]

        audio = client.get(
            "/api/gallery/score-gen.0-0.0.wav/frames", params={"count": 1}
        )
        assert audio.status_code == 404


def test_gallery_frames_refuses_an_empty_seam_list(server, tmp_path):
    from tests.test_media_frames import write_ramp_mp4

    with server(success_script) as client:
        write_ramp_mp4(tmp_path / "outputs" / "cut.mp4", frames=24, fps=6)

        response = client.get(
            "/api/gallery/cut.mp4/frames", params={"seams": ",", "boundaries": "8"}
        )

        assert response.status_code == 400
        assert "seams" in response.json()["detail"]


def test_gallery_frames_caps_the_number_of_moments(server, tmp_path):
    """`at` had no cap: a comma list of hundreds of moments decoded and
    encoded hundreds of tiles in the server process. More than
    MAX_FRAME_MOMENTS is a 400 that says the cap."""
    from tests.test_media_frames import write_ramp_mp4

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_ramp_mp4(outputs / "shot-gen.0-0.0.mp4", frames=6, fps=6)
        cap = 32  # MAX_FRAME_MOMENTS, declared beside FRAME_MIN_DIMENSION in the app

        too_many = client.get(
            "/api/gallery/shot-gen.0-0.0.mp4/frames",
            params={"at": ",".join(["0"] * (cap + 1))},
        )
        assert too_many.status_code == 400
        assert str(cap) in too_many.json()["detail"]

        at_cap = client.get(
            "/api/gallery/shot-gen.0-0.0.mp4/frames",
            params={"at": ",".join(["0"] * cap)},
        )
        assert at_cap.status_code == 200
        assert len(at_cap.json()["tiles"]) == cap


def test_gallery_frames_caps_the_contact_sheet(server, tmp_path):
    from dw.media_frames import MAX_CONTACT_SHEET_FRAMES
    from tests.test_media_frames import write_ramp_mp4

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_ramp_mp4(outputs / "long.mp4", frames=MAX_CONTACT_SHEET_FRAMES + 2, fps=6)

        response = client.get(
            "/api/gallery/long.mp4/frames",
            params={"count": MAX_CONTACT_SHEET_FRAMES + 1},
        )

        assert response.status_code == 400
        assert str(MAX_CONTACT_SHEET_FRAMES) in response.json()["detail"]


def test_gallery_frames_refuses_a_non_finite_moment_and_a_seam_off_the_cut(
    server, tmp_path
):
    from tests.test_media_frames import write_ramp_mp4

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_ramp_mp4(outputs / "cut-gen.0-0.0.mp4", frames=24, fps=6)

        infinite = client.get(
            "/api/gallery/cut-gen.0-0.0.mp4/frames", params={"at": "inf"}
        )
        assert infinite.status_code == 400

        off = client.get(
            "/api/gallery/cut-gen.0-0.0.mp4/frames",
            params={"seams": "3", "boundaries": "8,16"},
        )
        assert off.status_code == 400 and "1..2" in off.json()["detail"]


def test_gallery_frames_reads_an_asset_reference(asset_server, tmp_path):
    from tests.test_media_frames import write_ramp_mp4

    with asset_server(success_script) as client:
        write_ramp_mp4(tmp_path / "assets" / "ref.mp4", frames=6, fps=6)

        response = client.get("/api/gallery/asset:ref.mp4/frames", params={"count": 2})

        assert response.status_code == 200
        assert response.json()["tiles"][0]["frames"] == [0, 5]


def test_gallery_frames_computes_video_shape_only_once(server, tmp_path, monkeypatch):
    """The route answers frame_count/fps/width/height itself and hands the
    same shape to the selector function - it must not call video_shape a
    second time just to build the answer (#193 follow-up)."""
    from tests.test_media_frames import write_ramp_mp4
    import dw.server.routes.media as media_routes

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_ramp_mp4(outputs / "shot-gen.0-0.0.mp4", frames=24, fps=6)

        calls = [0]
        original = media_routes.video_shape

        def counting_shape(path):
            calls[0] += 1
            return original(path)

        monkeypatch.setattr(media_routes, "video_shape", counting_shape)

        response = client.get(
            "/api/gallery/shot-gen.0-0.0.mp4/frames", params={"count": 2}
        )

        assert response.status_code == 200
        assert calls[0] == 1


def test_workflow_variables_answer_without_the_whole_definition(server, tmp_path):
    """Confirming what a variable defaults to meant fetching the entire
    workflow - quantization blocks and all - to read one integer."""
    workflow = {
        "id": "Variables",
        "variables": {
            "audio_bleed_ms": 1800,
            "seam_fade_ms": None,
            "prompt": "x" * 500,
        },
        "seed": 42,
        "steps": [],
    }
    (tmp_path / "workflows" / "cut.json").write_text(json.dumps(workflow))

    with server(success_script) as client:
        body = client.get("/api/workflows/cut/variables").json()

        assert body["variables"]["audio_bleed_ms"] == 1800
        assert body["variables"]["seam_fade_ms"] is None
        assert body["seed"] == 42
        # a kilobyte of prompt is not what the question was about
        assert body["truncated"] == ["prompt"]
        assert len(body["variables"]["prompt"]) == 200

        whole = client.get("/api/workflows/cut/variables?full=true").json()
        assert whole["truncated"] == []
        assert len(whole["variables"]["prompt"]) == 500

        assert client.get("/api/workflows/ghost/variables").status_code == 404


def test_workflow_variables_preview_inside_list_entries(server, tmp_path):
    """A list-driven workflow's default holds several shots, each with its
    own kilobyte-long prompt - the preview has to reach inside the list,
    not just the top-level variables."""
    long = "x" * 500
    workflow = {
        "id": "Cut",
        "variables": {
            "shots": [{"name": "a", "prompt": long}],
            "n": 1,
        },
        "steps": [],
    }
    (tmp_path / "workflows" / "cut.json").write_text(json.dumps(workflow))

    with server(success_script) as client:
        body = client.get("/api/workflows/cut/variables").json()

        assert body["variables"]["shots"][0]["prompt"] == "x" * 200
        assert body["variables"]["shots"][0]["name"] == "a"
        assert body["truncated"] == ["shots[0].prompt"]

        full = client.get("/api/workflows/cut/variables?full=true").json()
        assert full["variables"]["shots"][0]["prompt"] == long
        assert full["truncated"] == []


def test_gallery_metadata_reports_a_level_envelope_on_request(server, tmp_path):
    """Per-second level is opt-in: the default answer stays small, and
    `envelope=true` says where in the track the level sits."""
    from tests.test_media_info import write_wav

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_wav(outputs / "score-gen.0-0.0.wav", seconds=3.0)

        plain = client.get("/api/gallery/score-gen.0-0.0.wav/metadata").json()
        assert "envelope" not in plain["media"]

        detailed = client.get(
            "/api/gallery/score-gen.0-0.0.wav/metadata", params={"envelope": "true"}
        ).json()
        envelope = detailed["media"]["envelope"]
        assert envelope["interval_seconds"] == 1.0
        assert len(envelope["rms_dbfs"]) == 3
        assert max(envelope["peak_dbfs"]) == pytest.approx(
            detailed["media"]["peak_dbfs"], abs=0.01
        )


def test_gallery_metadata_envelope_takes_an_interval_and_refuses_a_bad_one(
    server, tmp_path
):
    from tests.test_media_info import write_wav

    with server(success_script) as client:
        write_wav(tmp_path / "outputs" / "score-gen.0-0.0.wav", seconds=3.0)
        url = "/api/gallery/score-gen.0-0.0.wav/metadata"

        fine = client.get(url, params={"envelope": "true", "interval_seconds": 0.1})
        assert fine.json()["media"]["envelope"]["interval_seconds"] == pytest.approx(
            0.1
        )
        assert len(fine.json()["media"]["envelope"]["rms_dbfs"]) == 30

        too_fine = client.get(
            url, params={"envelope": "true", "interval_seconds": 0.01}
        )
        assert too_fine.status_code == 422
        assert "at least 0.05" in too_fine.json()["detail"]

        # pydantic reads "inf" as a float; it must be a 422, not an
        # OverflowError 500 in the binning
        infinite = client.get(
            url, params={"envelope": "true", "interval_seconds": "inf"}
        )
        assert infinite.status_code == 422
        assert "at most 3600" in infinite.json()["detail"]


def test_gallery_metadata_survives_a_damaged_track(server, tmp_path):
    """A track that opens fine but fails partway through decode (damage
    past the header) must not 500 the metadata route - it should fall back
    to the header-level fields probe_media could still gather."""
    from tests.test_media_info import write_mp4

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        path = outputs / "broken-gen.0-0.0.mkv"
        write_mp4(path, frames=12, fps=6)

        raw = bytearray(path.read_bytes())
        mid = len(raw) // 2
        for i in range(mid, len(raw), 64):
            raw[i] = (raw[i] + 137) % 256
        path.write_bytes(bytes(raw))

        response = client.get("/api/gallery/broken-gen.0-0.0.mkv/metadata")
        assert response.status_code == 200
        body = response.json()
        assert "job" in body
        assert body["media"]["kind"] == "video"
        assert "peak_dbfs" not in body["media"]
        for key in ("pcm_sha256", "sample_format", "frames"):
            assert key not in body["media"]


def test_gallery_metadata_hashes_the_decoded_audio(server, tmp_path):
    """get_gallery_metadata's media carries pcm_sha256 and its descriptors
    for anything with a soundtrack - an audio output, a video's track, the
    same file kept as an asset - and none of them for a mute video (#1139)."""
    from tests.test_media_info import write_mp4, write_wav

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_wav(outputs / "score-gen.0-0.0.wav", seconds=2.0)
        write_mp4(outputs / "shot-gen.0-0.0.mp4", frames=12, fps=6)
        write_mp4(outputs / "mute-gen.0-0.0.mp4", frames=12, fps=6, with_audio=False)

        score = client.get("/api/gallery/score-gen.0-0.0.wav/metadata").json()["media"]
        assert len(score["pcm_sha256"]) == 64
        assert score["sample_format"] == "int16"
        assert score["frames"] == 16000
        assert score["sample_rate"] == 8000 and score["channels"] == 2
        again = client.get("/api/gallery/score-gen.0-0.0.wav/metadata").json()
        assert again["media"]["pcm_sha256"] == score["pcm_sha256"]

        shot = client.get("/api/gallery/shot-gen.0-0.0.mp4/metadata").json()["media"]
        assert len(shot["pcm_sha256"]) == 64
        assert shot["pcm_sha256"] != score["pcm_sha256"]

        mute = client.get("/api/gallery/mute-gen.0-0.0.mp4/metadata").json()["media"]
        for key in ("pcm_sha256", "sample_format", "frames", "sample_rate", "channels"):
            assert key not in mute


def test_gallery_listing_never_computes_the_pcm_hash(server, tmp_path, monkeypatch):
    """list_gallery media=true reads every file on the page: it must not
    pay for the hash only get_gallery_metadata reports (#1139) - nor for
    any decode, since its length is the container header's."""
    import av

    from dw.server import outputs as outputs_module
    from tests.test_media_info import write_wav

    calls = []
    real_decode = av.container.InputContainer.decode

    def counting_decode(self, *args, **kwargs):
        calls.append(True)
        yield from real_decode(self, *args, **kwargs)

    outputs_module._duration_at.cache_clear()
    monkeypatch.setattr(av.container.InputContainer, "decode", counting_decode)
    with server(success_script) as client:
        write_wav(tmp_path / "outputs" / "score-gen.0-0.0.wav", seconds=1.0)

        listing = client.get("/api/gallery", params={"media": "true"}).json()

        assert calls == []
        assert listing["files"][0]["duration_seconds"] == pytest.approx(1.0)
        for entry in listing["files"]:
            assert "pcm_sha256" not in entry


def test_gallery_paginates_and_groups_by_workflow_folder(server, tmp_path):
    """Outputs nested under a workflow subfolder (dw/workflow.py's
    effective_output_dir) still show up in the gallery, tagged with their
    folder, and a limit/offset page returns exactly that page plus an
    accurate total - so an output directory with more files than any single
    page still has every file reachable."""
    from PIL import Image

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        (outputs / "ltx").mkdir()

        # five files at the root, two nested under 'ltx'
        for i in range(5):
            Image.new("RGB", (2, 2)).save(outputs / f"root-{i}.png")
        for i in range(2):
            Image.new("RGB", (2, 2)).save(outputs / "ltx" / f"nested-{i}.png")

        full = client.get("/api/gallery").json()
        assert full["total"] == 7
        assert set(full["folders"]) == {"", "ltx"}
        names = {f["name"] for f in full["files"]}
        assert "ltx/nested-0.png" in names
        assert "root-0.png" in names
        nested_entry = next(f for f in full["files"] if f["name"] == "ltx/nested-0.png")
        assert nested_entry["folder"] == "ltx"

        # a page smaller than the total returns exactly that many, and the
        # next page picks up where it left off with no overlap
        first_page = client.get("/api/gallery?limit=3&offset=0").json()
        assert len(first_page["files"]) == 3
        assert first_page["total"] == 7
        second_page = client.get("/api/gallery?limit=3&offset=3").json()
        assert len(second_page["files"]) == 3
        first_names = {f["name"] for f in first_page["files"]}
        second_names = {f["name"] for f in second_page["files"]}
        assert first_names.isdisjoint(second_names)

        # filtering by folder narrows both the listing and its total
        ltx_only = client.get("/api/gallery?folder=ltx").json()
        assert ltx_only["total"] == 2
        assert all(f["folder"] == "ltx" for f in ltx_only["files"])

        root_only = client.get("/api/gallery?folder=").json()
        assert root_only["total"] == 5
        assert all(f["folder"] == "" for f in root_only["files"])

        # the nested file's own routes (metadata, delete) work through the
        # slash in its name
        meta = client.get("/api/gallery/ltx/nested-0.png/metadata").json()
        assert meta["name"] == "ltx/nested-0.png"
        assert client.delete("/api/gallery/ltx/nested-0.png").status_code == 200
        assert not (outputs / "ltx" / "nested-0.png").exists()


def test_gallery_reports_and_filters_by_subfolder(server, tmp_path):
    """A step's `result.subfolder` puts its files under
    '<identity>/<run id>/<subfolder>/'. The gallery keeps `folder` meaning
    the workflow identity - a workflow run fifty times is still one folder
    - and carries the in-run subfolder as its own axis, so 'which workflow'
    and 'which part of the run' never multiply into one filter list."""
    from PIL import Image

    from dw.runs import new_run_id

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        run_id = new_run_id({"id": "dialogue"})
        run = outputs / "dialogue" / run_id
        (run / "final").mkdir(parents=True)
        (run / "intermediate" / "shots").mkdir(parents=True)
        Image.new("RGB", (2, 2)).save(run / "final" / "dialogue-assemble.0-0.0.png")
        Image.new("RGB", (2, 2)).save(run / "intermediate" / "dialogue-shot.0-0.0.png")
        Image.new("RGB", (2, 2)).save(
            run / "intermediate" / "shots" / "dialogue-slice.0-0.0.png"
        )
        Image.new("RGB", (2, 2)).save(run / "dialogue-still.0-0.0.png")
        # a flat-layout file: no run id, so nothing to hang a subfolder on
        (outputs / "ltx").mkdir()
        Image.new("RGB", (2, 2)).save(outputs / "ltx" / "flat.png")

        full = client.get("/api/gallery").json()
        by_name = {f["name"]: f for f in full["files"]}

        # folder is the identity, subfolder is what followed the run id
        final = by_name[f"dialogue/{run_id}/final/dialogue-assemble.0-0.0.png"]
        assert final["folder"] == "dialogue"
        assert final["subfolder"] == "final"
        nested = by_name[
            f"dialogue/{run_id}/intermediate/shots/dialogue-slice.0-0.0.png"
        ]
        assert nested["subfolder"] == "intermediate/shots"
        assert by_name[f"dialogue/{run_id}/dialogue-still.0-0.0.png"]["subfolder"] == ""
        assert by_name["ltx/flat.png"]["folder"] == "ltx"
        assert by_name["ltx/flat.png"]["subfolder"] == ""

        # the two axes stay separate
        assert set(full["folders"]) == {"", "dialogue", "ltx"}
        assert full["subfolders"] == ["", "final", "intermediate", "intermediate/shots"]

        # the filter narrows listing and total; combined with folder it intersects
        finals = client.get("/api/gallery?subfolder=final").json()
        assert finals["total"] == 1
        assert finals["files"][0]["subfolder"] == "final"
        both = client.get("/api/gallery?folder=dialogue&subfolder=").json()
        assert {f["name"] for f in both["files"]} == {
            f"dialogue/{run_id}/dialogue-still.0-0.0.png"
        }
        # subfolders is over the whole tree, not the filtered page
        assert finals["subfolders"] == full["subfolders"]


def test_gallery_reports_each_run_version(server, tmp_path):
    """Four runs of one workflow write the same basename, so the gallery
    label alone cannot tell them apart. Every entry carries the run it came
    from and that run's ordinal - 'v4' - which is the handle an agent quotes
    and a person finds in the grid."""
    import json as _json

    from PIL import Image

    def _run(identity, run_id, version=None):
        run = tmp_path / "outputs" / identity / run_id
        (run / "final").mkdir(parents=True)
        Image.new("RGB", (2, 2)).save(run / "final" / "film.7-0.0.png")
        manifest = {"run_id": run_id}
        if version is not None:
            manifest["version"] = version
        (run / "manifest.json").write_text(_json.dumps(manifest))
        return run

    with server(success_script) as client:
        _run("acorn/cut", "20260901-120000-aaaaaaaa", version=1)
        # v2 was deleted; v3 keeps its number rather than sliding down
        _run("acorn/cut", "20260903-120000-cccccccc", version=3)
        # a run from before the field existed is ranked, not dropped
        _run("acorn/score", "20260902-120000-bbbbbbbb")
        # the flat layout has no runs at all
        (tmp_path / "outputs" / "ltx").mkdir()
        Image.new("RGB", (2, 2)).save(tmp_path / "outputs" / "ltx" / "flat.png")

        by_name = {f["name"]: f for f in client.get("/api/gallery").json()["files"]}

        first = by_name["acorn/cut/20260901-120000-aaaaaaaa/final/film.7-0.0.png"]
        assert first["version"] == 1
        assert first["run_id"] == "20260901-120000-aaaaaaaa"
        third = by_name["acorn/cut/20260903-120000-cccccccc/final/film.7-0.0.png"]
        assert third["version"] == 3
        # the two runs are indistinguishable by label alone - which is the
        # whole reason the version is here
        assert first["label"] == third["label"] == "film.7-0.0.png"
        # numbering is per workflow identity, so another workflow's first
        # run is its own v1
        assert (
            by_name["acorn/score/20260902-120000-bbbbbbbb/final/film.7-0.0.png"][
                "version"
            ]
            == 1
        )
        assert by_name["ltx/flat.png"]["version"] is None
        assert by_name["ltx/flat.png"]["run_id"] == ""

        # "show me v3": folder and version together list exactly that run
        names = [
            f["name"]
            for f in client.get(
                "/api/gallery", params={"folder": "acorn/cut", "version": 3}
            ).json()["files"]
        ]
        assert names == ["acorn/cut/20260903-120000-cccccccc/final/film.7-0.0.png"]
        # version alone spans workflows: each one's v1
        v1 = client.get("/api/gallery", params={"version": 1}).json()["files"]
        assert {f["folder"] for f in v1} == {"acorn/cut", "acorn/score"}


def test_gallery_metadata_names_the_run_and_its_version(server, tmp_path):
    """After "look at version 3", the next call is usually this one - so it
    answers with the run and the ordinal rather than making the caller go
    back to the listing to confirm it read the right file."""
    import json as _json

    from PIL import Image

    with server(success_script) as client:
        run = tmp_path / "outputs" / "acorn/cut" / "20260903-120000-cccccccc"
        (run / "final").mkdir(parents=True)
        Image.new("RGB", (2, 2)).save(run / "final" / "film.7-0.0.png")
        (run / "manifest.json").write_text(_json.dumps({"version": 3}))

        body = client.get(
            "/api/gallery/acorn/cut/20260903-120000-cccccccc"
            "/final/film.7-0.0.png/metadata"
        ).json()
        assert body["run_id"] == "20260903-120000-cccccccc"
        assert body["version"] == 3


def test_deleting_an_older_run_renumbers_none_of_its_siblings(server, tmp_path):
    """Runs from before versions existed are ranked, so removing the oldest
    would slide every later one down a number. The delete pins the
    siblings' numbers into their manifests first - both for a whole run
    directory and for the last file of a run, which sweeps the directory."""
    import json as _json

    from PIL import Image

    identity = tmp_path / "outputs" / "acorn" / "cut"
    run_ids = [f"2026090{day}-120000-aaaaaaaa" for day in (1, 2, 3, 4)]
    with server(success_script) as client:
        for run_id in run_ids:
            (identity / run_id).mkdir(parents=True)
            Image.new("RGB", (2, 2)).save(identity / run_id / "film.png")
            (identity / run_id / "manifest.json").write_text(
                _json.dumps({"run_id": run_id})
            )

        def versions():
            return {
                f["run_id"]: f["version"]
                for f in client.get("/api/gallery").json()["files"]
            }

        assert versions() == dict(zip(run_ids, (1, 2, 3, 4)))
        # the whole run directory
        assert client.delete(f"/api/gallery/acorn/cut/{run_ids[0]}").status_code == 200
        assert versions() == dict(zip(run_ids[1:], (2, 3, 4)))
        # the last file of a run, which takes its directory with it
        assert (
            client.delete(f"/api/gallery/acorn/cut/{run_ids[1]}/film.png").status_code
            == 200
        )
        assert not (identity / run_ids[1]).exists()
        assert versions() == dict(zip(run_ids[2:], (3, 4)))


def test_gallery_only_orphans_lists_media_less_run_directories(server, tmp_path):
    """#170: a run whose output was deleted before `delete_output` could
    remove it by name, or one that failed before writing anything, has no
    file the ordinary gallery listing can show - `only_orphans=true` finds
    it by walking for run directories with no media anywhere beneath them,
    and hands back a `name` that `DELETE /api/gallery/{name}` accepts."""
    from PIL import Image

    from dw.runs import new_run_id

    with server(success_script) as client:
        outputs = tmp_path / "outputs"

        # a normal run: has media, so it is not an orphan
        media_run_id = new_run_id({"id": "ltx", "seed": 1})
        media_run = outputs / "ltx" / media_run_id
        media_run.mkdir(parents=True)
        Image.new("RGB", (2, 2)).save(media_run / "ltx-still.0-0.0.png")

        # an orphaned run: only its manifest survives, no media anywhere
        orphan_run_id = new_run_id({"id": "ltx", "seed": 2})
        orphan_run = outputs / "ltx" / orphan_run_id
        orphan_run.mkdir(parents=True)
        (orphan_run / "manifest.json").write_text("{}")

        normal = client.get("/api/gallery").json()
        assert normal["total"] == 1
        assert "runs" not in normal

        orphans = client.get("/api/gallery?only_orphans=true").json()
        assert orphans["total"] == 1
        names = {r["name"] for r in orphans["runs"]}
        assert names == {f"ltx/{orphan_run_id}"}
        assert "files" not in orphans

        # the name it reports is exactly what delete_output accepts
        assert client.delete(f"/api/gallery/ltx/{orphan_run_id}").status_code == 200
        assert not orphan_run.exists()


def test_the_mcp_list_gallery_tool_pages_orphans_with_offset(server, tmp_path):
    """#1922: the route paged, but the tool had no `offset`, so an argument
    naming one was dropped and the first page came back again."""
    import asyncio
    import json

    import httpx

    from dw.runs import new_run_id
    from dw_mcp.client import DwClient
    from dw_mcp.server import build_server

    with server(success_script) as client:
        for seed in range(4):
            run = tmp_path / "outputs" / "ltx" / new_run_id({"id": "ltx", "seed": seed})
            run.mkdir(parents=True)
            (run / "manifest.json").write_text("{}")

        def forward(request):
            # TestClient's own transport is not an httpx one: relay to the app
            answer = client.get(request.url.path, params=request.url.params)
            return httpx.Response(answer.status_code, json=answer.json())

        tools = build_server(DwClient(transport=httpx.MockTransport(forward)))

        def page(offset):
            result = asyncio.run(
                tools.call_tool(
                    "list_gallery",
                    {"only_orphans": True, "limit": 3, "offset": offset},
                )
            )
            return json.loads(result.content[0].text)

        first, second = page(0), page(3)

    assert (first["offset"], second["offset"]) == (0, 3)
    assert len(first["runs"]) == 3 and len(second["runs"]) == 1
    assert len({r["name"] for r in first["runs"] + second["runs"]}) == 4


def test_a_text_shape_run_is_not_an_orphan(server, tmp_path):
    """#170 defined an orphan by 'no image/video/audio file', which made every
    text-shape run (enhance-prompt writes .txt) an orphan - and the MCP
    docstring tells the agent to list then delete. A run is orphaned when it
    holds nothing but its own bookkeeping."""
    from dw.runs import new_run_id

    with server(success_script) as client:
        outputs = tmp_path / "outputs"

        text_run_id = new_run_id({"id": "enhance", "seed": 1})
        text_run = outputs / "enhance" / text_run_id
        (text_run / "final").mkdir(parents=True)
        (text_run / "manifest.json").write_text("{}")
        (text_run / "workflow.json").write_text("{}")
        (text_run / "final" / "enhance-prompt.0-0.0.txt").write_text("a prompt")

        empty_run_id = new_run_id({"id": "enhance", "seed": 2})
        empty_run = outputs / "enhance" / empty_run_id
        empty_run.mkdir(parents=True)
        (empty_run / "manifest.json").write_text("{}")
        (empty_run / "job.json").write_text("{}")
        # Finder's droppings are not output: a dotfile must not make the
        # run permanently non-orphan
        (empty_run / ".DS_Store").write_bytes(b"\x00")

        orphans = client.get("/api/gallery?only_orphans=true").json()

    assert {r["name"] for r in orphans["runs"]} == {f"enhance/{empty_run_id}"}


def test_gallery_thumbnail_is_smaller_than_the_original(server, tmp_path):
    from PIL import Image

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        Image.new("RGB", (1200, 1200), "red").save(outputs / "big.png")

        original = client.get("/outputs/big.png")
        thumbnail = client.get("/api/gallery/big.png/thumbnail")

        assert thumbnail.status_code == 200
        assert thumbnail.headers["content-type"] == "image/jpeg"
        assert len(thumbnail.content) < len(original.content)

        import io
        from PIL import Image as PILImage

        thumb_image = PILImage.open(io.BytesIO(thumbnail.content))
        assert max(thumb_image.size) <= 320

        # audio and text have no thumbnail rendition
        (outputs / "track.wav").write_bytes(b"\x00" * 10)
        assert client.get("/api/gallery/track.wav/thumbnail").status_code == 404


def test_the_builtin_workflows_are_listed_for_the_editor(server):
    """The packaged fragments a 'builtin:' step names are off every search
    path, so the editor learns their names from a route of their own."""
    from dw.library import builtin_root, workflow_names

    with server(success_script) as client:
        listed = client.get("/api/builtin-workflows").json()["workflows"]
        assert "h3_context_ir.json" in listed
        assert listed == [f"{n}.json" for n in workflow_names(builtin_root())]
        # and the workflow listing still leaves them out
        names = client.get("/api/workflows").json()["workflows"]
        assert "h3_context_ir" not in names


def test_an_asset_has_a_thumbnail_too(asset_server, tmp_path):
    """The editors' asset pickers show a grid of the library: a thumbnail
    per asset rather than the full file."""
    import io

    from PIL import Image

    with asset_server(success_script) as client:
        assets = tmp_path / "assets"
        (assets / "cast").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1200, 800), "green").save(assets / "cast" / "priya.png")

        thumbnail = client.get("/api/gallery/asset:cast/priya.png/thumbnail")
        assert thumbnail.status_code == 200
        assert thumbnail.headers["content-type"] == "image/jpeg"
        assert max(Image.open(io.BytesIO(thumbnail.content)).size) <= 320
        assert client.get("/api/gallery/asset:missing.png/thumbnail").status_code == 404


def test_gallery_thumbnail_of_a_video_is_its_first_frame(server, tmp_path):
    """The grid shows a clip as an <img> of its first frame rather than a
    <video> - hundreds of <video> tiles each held a connection open and
    hung the page."""
    import io

    from diffusers.utils.export_utils import encode_video
    from PIL import Image

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        frames = [Image.new("RGB", (640, 360), "blue") for _ in range(4)]
        encode_video(frames, fps=4, output_path=str(outputs / "clip.mp4"))

        thumbnail = client.get("/api/gallery/clip.mp4/thumbnail")

        assert thumbnail.status_code == 200
        assert thumbnail.headers["content-type"] == "image/jpeg"
        image = Image.open(io.BytesIO(thumbnail.content))
        assert image.size == (320, 180)

        # the same validator as an image's: a revisit is a 304
        again = client.get(
            "/api/gallery/clip.mp4/thumbnail",
            headers={"if-none-match": thumbnail.headers["etag"]},
        )
        assert again.status_code == 304

        (outputs / "broken.mp4").write_bytes(b"\x00" * 10)
        assert client.get("/api/gallery/broken.mp4/thumbnail").status_code == 500


def test_output_file_route_resolves_an_asset_reference(asset_server, tmp_path):
    """#445: get_output_image/get_output_text hit '/outputs/<name>' directly,
    and an 'asset:' name there used to 404 with no hint - every sibling
    gallery route (metadata, /frames, /audio, /assess) already resolves one."""
    from PIL import Image

    with asset_server(success_script) as client:
        Image.new("RGB", (4, 4), "red").save(tmp_path / "assets" / "portrait.png")

        response = client.get("/outputs/asset:portrait.png")

        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"

        missing = client.get("/outputs/asset:nothing.png")
        assert missing.status_code == 404
        # /outputs is outside the token gate: the miss still says what went
        # wrong, but never names a server path
        detail = missing.json()["detail"]
        assert "nothing.png" in detail
        assert str(tmp_path) not in detail


def test_gallery_urls_change_when_a_file_is_rewritten(server, tmp_path):
    """A rerun overwrites the same name - the URL must move or the browser
    keeps showing the image it already cached."""
    import os
    from PIL import Image

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        path = outputs / "test_image-gen.0-0.0.png"
        Image.new("RGB", (4, 4), "red").save(path)

        first = client.get("/api/gallery").json()["files"][0]["url"]
        assert first.startswith("/outputs/test_image-gen.0-0.0.png?")
        assert client.get(first).status_code == 200

        # the same file, rewritten - as a second run of the workflow does
        Image.new("RGB", (4, 4), "blue").save(path)
        os.utime(path, (0, os.stat(path).st_mtime + 10))

        second = client.get("/api/gallery").json()["files"][0]["url"]
        assert second != first
        assert client.get(second).status_code == 200


def test_embed_metadata_carries_the_workflow_definition(tmp_path):
    """A run with embed_metadata writes an image the gallery can reopen."""
    from unittest.mock import patch
    from dw.workflow import Workflow
    from dw.pipeline_processors.pipeline import Pipeline
    from dw.writers import read_embedded_metadata
    from tests.test_events import FakePipeline

    workflow_def = valid_workflow("reopenable")
    workflow_def["steps"][0]["result"] = {
        "content_type": "image/png",
        "embed_metadata": True,
    }

    def mock_load(self, shared_components):
        self.pipeline = FakePipeline()

    workflow = Workflow(workflow_def, str(tmp_path), "test.json")
    with patch.object(Pipeline, "load", mock_load):
        with patch("dw.pipeline_ownership.empty_device_cache"):
            workflow.run({}, previous_pipelines={})

    saved = workflow.manifest[0]["files"][0]
    metadata = read_embedded_metadata(saved)
    assert metadata["workflow"]["id"] == "reopenable"
    assert metadata["step_name"] == "gen"
    # the seed travels with the recipe, so reopening reproduces this image
    assert isinstance(metadata["seed"], int)


def test_job_history_survives_restart_and_reruns(tmp_path):
    """Finished jobs persist; a new manager lists them and can rerun them."""
    from dw.server.jobs import JobManager

    history = str(tmp_path / "jobs.sqlite")

    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=history,
    )
    job = manager.submit(
        admitted=admitted_for(manager, valid_workflow()),
        workflow=valid_workflow(),
        arguments={"prompt": "hi"},
    )
    deadline = time.time() + 5
    while job.status not in ("succeeded", "failed") and time.time() < deadline:
        time.sleep(0.02)
    assert job.status == "succeeded"
    manager.shutdown()

    # a fresh manager - the restarted server - sees the finished job
    revived = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=history,
    )
    summaries = revived.list()
    assert [s["id"] for s in summaries] == [job.id]
    assert summaries[0]["historical"] is True

    detail = revived.get(job.id)
    assert detail["status"] == "succeeded"
    assert detail["manifest"] == [{"step": "gen", "files": ["/out/a.png"]}]
    assert detail["arguments"] == {"prompt": "hi"}

    # and can run it again from the stored spec
    rerun = revived.rerun(job.id, admitted=admitted_for(revived, valid_workflow()))
    assert rerun is not None and rerun.id != job.id
    assert rerun.spec["arguments"] == {"prompt": "hi"}
    revived.shutdown()

    assert (
        revived.rerun("nonexistent", admitted=admitted_for(revived, valid_workflow()))
        is None
    )


def test_gallery_delete_and_job_linkage(server, tmp_path):
    from PIL import Image

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        Image.new("RGB", (4, 4)).save(outputs / "victim.png")

        # a finished job whose manifest names an output file links back to it
        job = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        wait_for_status(client, job["id"], ["succeeded"])
        Image.new("RGB", (4, 4)).save(outputs / "a.png")  # matches /out/a.png name
        linked = client.get("/api/gallery/a.png/metadata").json()
        assert linked["job"]["id"] == job["id"]

        # delete removes exactly the named file, confined to outputs
        assert client.delete("/api/gallery/victim.png").status_code == 200
        assert not (outputs / "victim.png").exists()
        assert client.delete("/api/gallery/victim.png").status_code == 404
        # encoded traversal: refused by routing (405) or validation (404)
        assert client.delete("/api/gallery/..%2Fjobs.sqlite").status_code in (404, 405)
        assert (tmp_path / "jobs.sqlite").exists()


def test_gallery_delete_accepts_an_output_reference(server, tmp_path):
    """The same 'output:' prefix delete_output rejected before #356."""
    from PIL import Image

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        Image.new("RGB", (4, 4)).save(outputs / "victim.png")

        response = client.delete("/api/gallery/output:victim.png")

        assert response.status_code == 200
        assert not (outputs / "victim.png").exists()


def test_upload_media_saves_file_and_returns_no_server_path(asset_server, tmp_path):
    with asset_server(success_script) as client:
        response = client.post(
            "/api/uploads",
            params={"filename": "source-image.png"},
            content=b"not-really-png-bytes",
        )
        assert response.status_code == 201
        body = response.json()

        saved = tmp_path / "assets" / "uploads"
        assert saved.is_dir()
        files = list(saved.iterdir())
        assert len(files) == 1
        assert files[0].read_bytes() == b"not-really-png-bytes"
        assert "path" not in body
        assert body["url"] == f"/inputs/uploads/{files[0].name}"

        # served back through the same static mount the gallery uses
        fetched = client.get(body["url"])
        assert fetched.status_code == 200
        assert fetched.content == b"not-really-png-bytes"


def test_upload_media_adds_an_absolute_url_when_a_public_url_is_configured(
    asset_server, monkeypatch
):
    # #353: a client with no way to learn this server's origin otherwise -
    # an MCP-only agent - gets an absolute_url only when an operator
    # configured one; nothing derives an origin from request headers.
    monkeypatch.setenv("DW_PUBLIC_URL", "https://dw.example.com")
    with asset_server(success_script) as client:
        body = client.post(
            "/api/uploads",
            params={"filename": "source-image.png"},
            content=b"not-really-png-bytes",
        ).json()

    assert body["absolute_url"] == f"https://dw.example.com{body['url']}"


@pytest.fixture
def asset_server(tmp_path):
    """A server with an asset library configured, which is where uploads go."""
    workflow_dir = tmp_path / "workflows"
    workflow_dir.mkdir()
    assets = tmp_path / "assets"
    assets.mkdir()

    def make(script):
        manager = JobManager(
            str(tmp_path / "outputs"),
            worker_manager=ScriptedWorkerManager(script),
            history_path=str(tmp_path / "jobs.sqlite"),
        )
        app = create_app(
            workflow_dir=str(workflow_dir),
            output_dir=str(tmp_path / "outputs"),
            job_manager=manager,
            asset_dir=str(assets),
        )
        return TestClient(app, base_url="http://localhost")

    return make


def test_upload_media_lands_in_the_asset_library(asset_server, tmp_path):
    """An upload is input, so it belongs in the asset library rather than
    among generated output - and comes back as the reference a saved workflow
    can carry, not as a path that only means something on this machine."""
    with asset_server(success_script) as client:
        response = client.post(
            "/api/uploads",
            params={"filename": "source-image.png"},
            content=b"not-really-png-bytes",
        )
        assert response.status_code == 201
        body = response.json()

        saved = tmp_path / "assets" / "uploads"
        files = list(saved.iterdir())
        assert len(files) == 1
        assert files[0].read_bytes() == b"not-really-png-bytes"
        assert body["reference"] == f"asset:uploads/{files[0].name}"
        assert body["url"] == f"/inputs/uploads/{files[0].name}"
        assert not (tmp_path / "outputs" / "uploads").exists()

        # served back for the editor's preview, through its own static mount
        fetched = client.get(body["url"])
        assert fetched.status_code == 200
        assert fetched.content == b"not-really-png-bytes"


def test_a_cube_lut_uploads_and_its_reference_resolves(asset_server, tmp_path):
    """A .cube is the one non-media kind the library takes: apply_lut reads
    it through an asset: reference (#603)."""
    from dw.assets import resolve_asset_reference

    cube = b"LUT_3D_SIZE 2\n" + b"0 0 0\n" * 8
    with asset_server(success_script) as client:
        response = client.post(
            "/api/uploads",
            params={"filename": "teal.cube", "asset_name": "looks/teal"},
            content=cube,
        )
        assert response.status_code == 201
        reference = response.json()["reference"]
    assert reference == "asset:uploads/looks/teal.cube"
    resolved = resolve_asset_reference(reference, asset_dir=str(tmp_path / "assets"))
    with open(resolved, "rb") as handle:
        assert handle.read() == cube


@pytest.mark.parametrize("extension", [".ttf", ".otf"])
def test_a_font_uploads_and_its_reference_resolves(asset_server, tmp_path, extension):
    """A .ttf/.otf is the font text_card draws with, taken through an asset:
    reference (#2054); parsed only when a step reads it, as a .cube is."""
    from dw.assets import resolve_asset_reference

    with asset_server(success_script) as client:
        response = client.post(
            "/api/uploads",
            params={"filename": f"title{extension}", "asset_name": "fonts/title"},
            content=b"not-really-a-font",
        )
        assert response.status_code == 201
        reference = response.json()["reference"]
    assert reference == f"asset:uploads/fonts/title{extension}"
    resolved = resolve_asset_reference(reference, asset_dir=str(tmp_path / "assets"))
    with open(resolved, "rb") as handle:
        assert handle.read() == b"not-really-a-font"


@pytest.mark.parametrize("filename", ["title.woff", "title.woff2", "title.fon"])
def test_a_font_format_text_card_cannot_read_is_refused(asset_server, filename):
    with asset_server(success_script) as client:
        response = client.post(
            "/api/uploads", params={"filename": filename}, content=b"font-bytes"
        )
    assert response.status_code == 400


def test_an_upload_can_be_given_a_readable_name(asset_server, tmp_path):
    """A recurring cast stored as 'uploads/084eaecc....wav' cannot be told
    apart in the workflows that carry it - asset_name is what makes the
    reference say who it is."""
    with asset_server(success_script) as client:
        response = client.post(
            "/api/uploads",
            params={"filename": "clip-01.wav", "asset_name": "cast/priya-voice"},
            content=b"not-really-wav-bytes",
        )
        assert response.status_code == 201
        assert response.json()["reference"] == "asset:uploads/cast/priya-voice.wav"
        stored = tmp_path / "assets" / "uploads" / "cast" / "priya-voice.wav"
        assert stored.read_bytes() == b"not-really-wav-bytes"

        # the extension may be spelled out, and must match what was uploaded
        named = client.post(
            "/api/uploads",
            params={"filename": "clip-02.wav", "asset_name": "cast/hal-voice.wav"},
            content=b"more-bytes",
        )
        assert named.json()["reference"] == "asset:uploads/cast/hal-voice.wav"

        mismatched = client.post(
            "/api/uploads",
            params={"filename": "clip-03.wav", "asset_name": "cast/hal.png"},
            content=b"more-bytes",
        )
        assert mismatched.status_code == 400


def test_an_upload_name_cannot_climb_out_of_the_library(asset_server, tmp_path):
    with asset_server(success_script) as client:
        response = client.post(
            "/api/uploads",
            params={"filename": "clip.wav", "asset_name": "../../escaped.wav"},
            content=b"bytes",
        )
        assert response.status_code == 400
        assert not (tmp_path / "escaped.wav").exists()


def test_the_asset_library_does_not_shadow_the_spa(tmp_path):
    """The SPA's own bundles live under /assets/ - Vite's default. An asset
    library mounted there would serve the library instead, and the page
    would load and then render nothing, which is exactly what happened
    before the library moved to /inputs."""
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    assets = tmp_path / "assets"
    (assets / "uploads").mkdir(parents=True)
    (assets / "uploads" / "decoy.js").write_text("the asset library")
    ui = tmp_path / "ui"
    (ui / "assets").mkdir(parents=True)
    (ui / "index.html").write_text("<!doctype html><title>dw</title>")
    (ui / "assets" / "index-abc123.js").write_text("the app bundle")

    app = create_app(
        workflow_dir=str(workflows),
        output_dir=str(tmp_path / "outputs"),
        job_manager=JobManager(
            str(tmp_path / "outputs"),
            worker_manager=ScriptedWorkerManager(success_script),
            history_path=str(tmp_path / "jobs.sqlite"),
        ),
        asset_dir=str(assets),
        ui_dir=str(ui),
    )
    with TestClient(app, base_url="http://localhost") as client:
        bundle = client.get("/assets/index-abc123.js")
        assert bundle.status_code == 200
        assert bundle.text == "the app bundle"
        # and the library is still reachable, under its own prefix
        served = client.get("/inputs/uploads/decoy.js")
        assert served.status_code == 200
        assert served.text == "the asset library"


def test_the_asset_library_lists_what_it_holds(asset_server, tmp_path):
    """Listed by reference, not by path: 'asset:uploads/x.png' is what a
    workflow argument carries, and a path means nothing to a client that is
    not on this machine."""
    library = tmp_path / "assets"
    (library / "gyre").mkdir(parents=True)
    (library / "iris.png").write_bytes(b"png")
    (library / "gyre" / "voice.wav").write_bytes(b"riff")
    (library / "notes.txt").write_text("a caption, a script - a real asset (#238)")

    with asset_server(success_script) as client:
        body = client.get("/api/assets").json()

    names = {entry["name"]: entry for entry in body["assets"]}
    assert set(names) == {"iris.png", "gyre/voice.wav", "notes.txt"}
    assert names["iris.png"]["reference"] == "asset:iris.png"
    assert names["gyre/voice.wav"]["kind"] == "audio"
    assert names["notes.txt"]["kind"] == "text"
    assert body["folders"] == ["", "gyre"]


def test_the_asset_listing_adds_durations_only_when_asked(
    asset_server, tmp_path, monkeypatch
):
    """`media=true` probes the audio and video assets through the gallery's
    memo; without it the payload is key for key what it was, so the MCP
    tools that list assets see nothing new."""
    from dw.server import outputs as outputs_module

    library = tmp_path / "assets"
    (library / "iris.png").write_bytes(b"png")
    (library / "voice.wav").write_bytes(b"riff")
    (library / "clip.mp4").write_bytes(b"mp4")
    calls = []

    def probe(path):
        calls.append(os.path.basename(path))
        return 2.5

    outputs_module._duration_at.cache_clear()
    monkeypatch.setattr(outputs_module, "media_duration", probe)

    with asset_server(success_script) as client:
        plain = client.get("/api/assets").json()
        media = client.get("/api/assets", params={"media": "true"}).json()
        client.get("/api/assets", params={"media": "true"})

    assert set(plain) == {
        "workspace",
        "libraries",
        "assets",
        "folders",
        "shadowed",
        "total",
        "shadowed_total",
    }
    for entry in plain["assets"]:
        assert set(entry) == {
            "name",
            "reference",
            "folder",
            "kind",
            "size",
            "mtime",
            "origin",
            "writable",
            "url",
        }
    durations = {e["name"]: e.get("duration_seconds") for e in media["assets"]}
    assert durations == {"iris.png": None, "voice.wav": 2.5, "clip.mp4": 2.5}
    assert "duration_seconds" not in next(
        e for e in media["assets"] if e["name"] == "iris.png"
    )
    # The memo answers the second media listing; the plain one probed nothing
    assert sorted(calls) == ["clip.mp4", "voice.wav"]


def test_the_asset_listing_names_its_libraries(tmp_path):
    """'libraries' is the search path with the origin and writability a client
    needs to explain why one entry can be deleted and another can't - the
    workspace's own root first, an examples root writable: false."""
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    assets = tmp_path / "assets"
    assets.mkdir()
    examples = tmp_path / "examples"
    (examples / "assets").mkdir(parents=True)

    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
        workflow_dir=str(workflows),
    )
    app = create_app(
        workflow_dir=str(workflows),
        output_dir=str(tmp_path / "outputs"),
        job_manager=manager,
        asset_dir=str(assets),
        examples_dirs=[str(examples)],
    )
    with TestClient(app, base_url="http://localhost") as client:
        body = client.get("/api/assets").json()

    libraries = body["libraries"]
    assert libraries[0] == {
        "origin": "workspace",
        "root": str(assets),
        "writable": True,
    }
    assert libraries[1] == {
        "origin": "examples",
        "root": str(examples / "assets"),
        "writable": False,
    }
    assert len(libraries) == 2


def test_a_shadowed_asset_is_reported_without_a_url(tmp_path):
    """A name present in both the workspace and an examples library resolves
    to the workspace's copy - 'assets' still lists only that one file - but
    the hidden examples copy is worth knowing about, so it is reported
    separately, with no 'url' since /inputs/<name> would serve the file that
    shadows it rather than the one this entry describes."""
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "iris.png").write_bytes(b"workspace png")
    examples = tmp_path / "examples"
    (examples / "assets").mkdir(parents=True)
    (examples / "assets" / "iris.png").write_bytes(b"examples png")

    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
        workflow_dir=str(workflows),
    )
    app = create_app(
        workflow_dir=str(workflows),
        output_dir=str(tmp_path / "outputs"),
        job_manager=manager,
        asset_dir=str(assets),
        examples_dirs=[str(examples)],
    )
    with TestClient(app, base_url="http://localhost") as client:
        body = client.get("/api/assets").json()

    names = {entry["name"]: entry for entry in body["assets"]}
    assert names["iris.png"]["origin"] == "workspace"
    assert len(body["assets"]) == 1

    shadowed = {entry["name"]: entry for entry in body["shadowed"]}
    assert shadowed["iris.png"]["shadowed_by"] == "workspace"
    assert "url" not in shadowed["iris.png"]
    assert shadowed["iris.png"]["origin"] == "examples"


def test_listing_assets_without_a_library_is_empty_not_an_error(server):
    with server(success_script) as client:
        body = client.get("/api/assets").json()
    assert body["assets"] == []
    assert body["libraries"] == []
    assert body["shadowed"] == []


def test_the_asset_library_is_reported(asset_server, tmp_path):
    with asset_server(success_script) as client:
        directories = client.get("/api/server").json()["directories"]
        assert directories["assets"] == str(tmp_path / "assets")


def test_upload_media_rejects_disallowed_extension(server):
    with server(success_script) as client:
        response = client.post(
            "/api/uploads",
            params={"filename": "script.py"},
            content=b"print(1)",
        )
        assert response.status_code == 400


def test_upload_media_rejects_empty_body(server):
    with server(success_script) as client:
        response = client.post(
            "/api/uploads",
            params={"filename": "empty.png"},
            content=b"",
        )
        assert response.status_code == 400


def test_upload_media_ignores_path_parts_in_filename(asset_server, tmp_path):
    """A crafted filename with directory components must not escape the
    uploads folder - only the extension is used, the name is generated."""
    with asset_server(success_script) as client:
        response = client.post(
            "/api/uploads",
            params={"filename": "../../evil.png"},
            content=b"data",
        )
        assert response.status_code == 201
        saved = tmp_path / "assets" / "uploads"
        files = list(saved.iterdir())
        assert len(files) == 1
        assert files[0].parent == saved


def test_workflow_listing_carries_details(server):
    with server(success_script) as client:
        workflow = valid_workflow("detailed")
        workflow["steps"][0]["result"] = {"content_type": "image/png"}
        workflow["description"] = "Renders a small test image."
        client.put("/api/workflows/Detailed", json={"workflow": workflow})

        listing = client.get("/api/workflows").json()
        assert listing["details"]["Detailed"] == {
            "kinds": ["image"],
            "steps": 1,
            "variables": 1,
            "variable_names": ["prompt"],
            "description": "Renders a small test image.",
            "configures": "",
            "prompt_refs": [],
            "shape": "image",
            "traits": [],
            "summary": "Renders a small test image.",
            "lists": {},
            "constraints": {},
            "cost_drivers": {},
            "cost": None,
            # where it came from, and whether a client should offer save and
            # delete for it or only save-a-copy
            "origin": "workspace",
            "writable": True,
        }
        assert listing["details"]["Basic"]["kinds"] == []


def test_the_listing_filters_and_compacts(server):
    with server(success_script) as client:
        client.put(
            "/api/workflows/templates/clip", json={"workflow": video_workflow("clip")}
        )
        tuned = video_workflow("tuned")
        tuned["configures"] = "templates/clip"
        client.put("/api/workflows/models/tuned", json={"workflow": tuned})

        full = client.get("/api/workflows").json()
        assert set(full["details"]) == {"Basic", "templates/clip", "models/tuned"}

        by_shape = client.get("/api/workflows", params={"shape": "shot"}).json()
        assert set(by_shape["details"]) == {"templates/clip", "models/tuned"}
        assert by_shape["workflows"] == sorted(by_shape["details"])

        compact = client.get("/api/workflows", params={"view": "compact"}).json()
        assert set(compact["details"]) == {"Basic", "templates/clip"}
        assert "description" not in compact["details"]["templates/clip"]
        assert "steps" not in compact["details"]["templates/clip"]
        assert (
            compact["details"]["templates/clip"]["summary"] == "One clip from a prompt."
        )

        with_models = client.get(
            "/api/workflows", params={"view": "compact", "include_models": "true"}
        ).json()
        assert "models/tuned" in with_models["details"]

        configs = client.get(
            "/api/workflows", params={"configures": "templates/clip"}
        ).json()
        assert set(configs["details"]) == {"models/tuned"}

        by_trait = client.get("/api/workflows", params={"traits": "has-audio"}).json()
        assert "Basic" not in by_trait["details"]

        # a hand-written list is spaced; the spaces are not part of the trait
        spaced = client.get("/api/workflows", params={"traits": "has-audio, chained"})
        assert spaced.status_code == 200

        bad = client.get("/api/workflows", params={"shape": "cinematic"})
        assert bad.status_code == 400 and "sequence" in bad.json()["detail"]
        bad = client.get("/api/workflows", params={"traits": "has-audio,fast"})
        assert bad.status_code == 400 and "fast" in bad.json()["detail"]


@pytest.fixture
def examples_server(tmp_path):
    """A server whose workspace library is empty and whose examples come
    from a second, read-only directory."""
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    examples = tmp_path / "examples"
    (examples / "ltx2").mkdir(parents=True)
    (examples / "ltx2" / "Gyre.json").write_text(json.dumps(valid_workflow("gyre")))

    def make(script):
        manager = JobManager(
            str(tmp_path / "outputs"),
            worker_manager=ScriptedWorkerManager(script),
            history_path=str(tmp_path / "jobs.sqlite"),
            workflow_dir=str(workflows),
        )
        app = create_app(
            workflow_dir=str(workflows),
            output_dir=str(tmp_path / "outputs"),
            job_manager=manager,
            examples_dirs=[str(examples)],
        )
        return TestClient(app, base_url="http://localhost")

    return make


def test_examples_are_listed_read_only(examples_server):
    with examples_server(success_script) as client:
        listing = client.get("/api/workflows").json()
        assert listing["workflows"] == ["ltx2/Gyre"]
        assert listing["details"]["ltx2/Gyre"]["origin"] == "examples"
        assert listing["details"]["ltx2/Gyre"]["writable"] is False
        # the writable root is still what a save targets, and is named first
        assert listing["libraries"][0]["writable"] is True
        assert listing["libraries"][1]["origin"] == "examples"

        # a second listing is answered from the detail cache, which holds no
        # placement of its own - the origin and writability must be merged
        # back in every time or a warm cache silently drops them
        again = client.get("/api/workflows").json()
        assert again["details"]["ltx2/Gyre"]["origin"] == "examples"
        assert again["details"]["ltx2/Gyre"]["writable"] is False

        # and it reads like any other workflow
        assert client.get("/api/workflows/ltx2/Gyre").status_code == 200


def test_get_workflow_reports_origin_headers(examples_server, tmp_path):
    """The editor reads these to offer save-in-place only for a writable
    source, save-a-copy otherwise."""
    with examples_server(success_script) as client:
        example = client.get("/api/workflows/ltx2/Gyre")
        assert example.headers["x-workflow-origin"] == "examples"
        assert example.headers["x-workflow-writable"] == "false"

        client.put("/api/workflows/Mine", json={"workflow": valid_workflow("mine")})
        mine = client.get("/api/workflows/Mine")
        assert mine.headers["x-workflow-origin"] == "workspace"
        assert mine.headers["x-workflow-writable"] == "true"


def test_saving_an_example_copies_it_into_the_writable_library(
    examples_server, tmp_path
):
    """Open an example, change it, save: the copy lands in the user's own
    library and shadows the example from then on - the example itself is
    untouched."""
    with examples_server(success_script) as client:
        original = json.loads(
            (tmp_path / "examples" / "ltx2" / "Gyre.json").read_text()
        )
        edited = json.loads(json.dumps(original))
        edited["description"] = "my version"

        response = client.put("/api/workflows/ltx2/Gyre", json={"workflow": edited})
        assert response.status_code == 200
        assert response.json()["origin"] == "workspace"
        # the example on disk did not move or change
        assert (
            json.loads((tmp_path / "examples" / "ltx2" / "Gyre.json").read_text())
            == original
        )

        listing = client.get("/api/workflows").json()
        assert listing["details"]["ltx2/Gyre"]["origin"] == "workspace"
        assert client.get("/api/workflows/ltx2/Gyre").json()["description"] == (
            "my version"
        )


def test_an_example_cannot_be_deleted(examples_server, tmp_path):
    with examples_server(success_script) as client:
        response = client.delete("/api/workflows/ltx2/Gyre")
        assert response.status_code == 403
        assert "read-only" in response.json()["detail"]
        assert (tmp_path / "examples" / "ltx2" / "Gyre.json").exists()


def test_an_example_can_be_validated_and_run(examples_server):
    with examples_server(success_script) as client:
        assert client.post("/api/validate", json={"workflow_path": "ltx2/Gyre"}).json()[
            "valid"
        ]

        response = client.post("/api/jobs", json={"workflow_path": "ltx2/Gyre"})
        assert response.status_code == 201
        detail = wait_for_status(client, response.json()["id"], {"succeeded", "failed"})
        assert detail["status"] == "succeeded"


def test_a_workflow_outside_every_source_is_refused(examples_server, tmp_path):
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(valid_workflow("outside")))
    with examples_server(success_script) as client:
        assert (
            client.post("/api/jobs", json={"workflow_path": str(outside)}).status_code
            == 400
        )
        assert client.get("/api/workflows/outside").status_code == 404


def test_workflow_details_name_their_prompt_references(server):
    """The listing says which stored prompts a workflow leans on - deleting
    a prompt warns from exactly this."""
    with server(success_script) as client:
        workflow = valid_workflow("leaning")
        workflow["variables"] = {"prompt": "prompt:minimax/fox"}
        workflow["steps"][0]["pipeline"]["arguments"]["negative"] = "prompt:scenic"
        client.put("/api/workflows/Leaning", json={"workflow": workflow})

        details = client.get("/api/workflows").json()["details"]
        assert details["Leaning"]["prompt_refs"] == ["minimax/fox", "scenic"]
        assert details["Basic"]["prompt_refs"] == []


def test_sse_resumes_from_last_event_id_header(server):
    """EventSource reconnects send Last-Event-ID; the stream must resume
    after it, not replay from the start."""
    with server(success_script) as client:
        job = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        wait_for_status(client, job["id"], ["succeeded"])

        with client.stream(
            "GET",
            f"/api/jobs/{job['id']}/events",
            headers={"Last-Event-ID": "2"},
        ) as response:
            seqs = [
                json.loads(line[len("data: ") :])["seq"]
                for line in response.iter_lines()
                if line.startswith("data: ")
            ]
        assert seqs and seqs[0] == 3

        # an explicit ?after further along wins over a smaller header
        with client.stream(
            "GET",
            f"/api/jobs/{job['id']}/events?after=4",
            headers={"Last-Event-ID": "2"},
        ) as response:
            seqs = [
                json.loads(line[len("data: ") :])["seq"]
                for line in response.iter_lines()
                if line.startswith("data: ")
            ]
        assert seqs and seqs[0] == 5


def test_sse_after_below_the_start_replays_the_whole_log(server):
    """events[after+1:] with after < -1 slices from the END of the log - a
    client asking for everything from before the beginning must not be
    handed only the tail."""
    with server(success_script) as client:
        job = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        wait_for_status(client, job["id"], ["succeeded"])

        def read_events(url):
            events = []
            with client.stream("GET", url) as response:
                for line in response.iter_lines():
                    if line.startswith("data: "):
                        events.append(json.loads(line[len("data: ") :]))
            return events

        full = read_events(f"/api/jobs/{job['id']}/events?after=-1")
        assert full[0]["seq"] == 0
        assert len(full) > 1
        # -2 is the value that exposes the slice: events[-1:] on the old
        # code is the last event alone. (A large negative like -99 slices
        # events[-98:], which on a short log is everything - and proves nothing.)
        clamped = read_events(f"/api/jobs/{job['id']}/events?after=-2")
        assert [e["seq"] for e in clamped] == [e["seq"] for e in full]


def test_rerun_endpoint_and_historical_job_surface(tmp_path):
    """The HTTP surface over history: historical detail, empty event
    stream, and rerun by id - including after a restart."""
    from dw.server.jobs import JobManager

    history = str(tmp_path / "jobs.sqlite")

    def make_client():
        manager = JobManager(
            str(tmp_path / "outputs"),
            worker_manager=ScriptedWorkerManager(success_script),
            history_path=history,
        )
        app = create_app(
            workflow_dir=str(tmp_path),
            output_dir=str(tmp_path / "outputs"),
            job_manager=manager,
        )
        return TestClient(app, base_url="http://localhost")

    with make_client() as client:
        job = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        wait_for_status(client, job["id"], ["succeeded"])

    with make_client() as client:  # restarted server
        detail = client.get(f"/api/jobs/{job['id']}").json()
        assert detail["historical"] is True and detail["status"] == "succeeded"
        # The row's spec holds the server's absolute directories
        # (GHSA-f233-wqrv-46r8) - kept on the row, never served
        assert "spec" not in detail
        assert str(tmp_path) not in json.dumps(detail)

        # a historical job has no event log - the stream closes immediately
        with client.stream("GET", f"/api/jobs/{job['id']}/events") as response:
            assert response.headers["content-type"].startswith("text/event-stream")
            assert list(response.iter_lines()) == []

        rerun = client.post(f"/api/jobs/{job['id']}/rerun")
        assert rerun.status_code == 201
        assert rerun.json()["id"] != job["id"]
        wait_for_status(client, rerun.json()["id"], ["succeeded"])

        assert client.post("/api/jobs/nonexistent/rerun").status_code == 404


def test_inline_base_dir_is_validated(server, tmp_path):
    """base_dir is HTTP-supplied path input - traversal and non-directories
    are refused at submission and validation, per the security rules."""
    with server(success_script) as client:
        for bad in ("../../etc", str(tmp_path / "missing"), "/etc/passwd"):
            response = client.post(
                "/api/jobs", json={"workflow": valid_workflow(), "base_dir": bad}
            )
            assert response.status_code == 400, bad
            response = client.post(
                "/api/validate", json={"workflow": valid_workflow(), "base_dir": bad}
            )
            assert response.status_code == 400, bad
        # nothing reached the worker
        assert client.app.state.job_manager.worker_manager.commands == []

        # a real directory under workflow_dir is accepted (tmp_path itself is
        # its parent, outside the confinement)
        good = client.post(
            "/api/jobs",
            json={
                "workflow": valid_workflow(),
                "base_dir": str(tmp_path / "workflows"),
            },
        )
        assert good.status_code == 201
        wait_for_status(client, good.json()["id"], ["succeeded"])


def test_job_for_file_escapes_like_wildcards(tmp_path):
    """'_' in a file name must not act as a single-character wildcard and
    attribute the file to a similarly named later job."""
    from dw.server.job_history import JobHistory
    from dw.server.job_record import Job

    history = JobHistory(str(tmp_path / "jobs.sqlite"))

    def finished(job_id, file_name):
        job = Job({"workflow_name": "w", "arguments": {}})
        job.id = job_id
        job.manifest = [{"step": "s", "files": [f"/out/{file_name}"]}]
        job.status = "succeeded"
        job.finished_at = 1.0 if job_id == "older" else 2.0
        history.record(job)

    finished("older", "test_image-0.0.png")
    finished("newer", "testXimage-0.0.png")

    assert history.job_for_file("test_image-0.0.png")["id"] == "older"
    assert history.job_for_file("testXimage-0.0.png")["id"] == "newer"


def test_terminal_jobs_are_trimmed_from_memory(tmp_path):
    """Finished jobs beyond the replay-grace window leave memory; history
    still serves them."""
    from dw.server.jobs import JobManager, TERMINAL_JOBS_KEPT

    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
    )
    ids = []
    for _ in range(TERMINAL_JOBS_KEPT + 5):
        job = manager.submit(
            admitted=admitted_for(manager, valid_workflow()), workflow=valid_workflow()
        )
        deadline = time.time() + 5
        while job.status != "succeeded" and time.time() < deadline:
            time.sleep(0.01)
        ids.append(job.id)
    manager.shutdown()

    assert len(manager.jobs) == TERMINAL_JOBS_KEPT
    # the oldest are gone from memory but fully served from history
    evicted = manager.get(ids[0])
    assert evicted["historical"] is True and evicted["status"] == "succeeded"


class TestModelManager:
    """The hub cache endpoints: inventory, deletion, and the busy guard."""

    def fake_cache(self, tmp_path, monkeypatch):
        cache = tmp_path / "hub"
        snapshot = cache / "models--acme--tiny" / "snapshots" / "aaaa1111"
        snapshot.mkdir(parents=True)
        (snapshot / "model.bin").write_bytes(b"x" * 256)
        monkeypatch.setattr("dw.hub_cache.constants.HF_HUB_CACHE", str(cache))

    def test_models_are_listed_and_deleted(self, server, tmp_path, monkeypatch):
        self.fake_cache(tmp_path, monkeypatch)
        with server(success_script) as client:
            listed = client.get("/api/models").json()
            assert [r["repo_id"] for r in listed["repos"]] == ["acme/tiny"]
            deleted = client.delete("/api/models", params={"repo": "acme/tiny"})
            assert deleted.status_code == 200
            assert deleted.json()["freed"] >= 256
            assert client.get("/api/models").json()["repos"] == []

    def test_deleting_an_unknown_repo_is_404(self, server, tmp_path, monkeypatch):
        self.fake_cache(tmp_path, monkeypatch)
        with server(success_script) as client:
            response = client.delete("/api/models", params={"repo": "acme/other"})
            assert response.status_code == 404

    def test_delete_is_refused_while_a_job_is_active(
        self, server, tmp_path, monkeypatch
    ):
        self.fake_cache(tmp_path, monkeypatch)
        with server(hanging_script) as client:
            job = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
            wait_for_status(client, job["id"], ["running"])

            response = client.delete("/api/models", params={"repo": "acme/tiny"})
            assert response.status_code == 409
            # Nothing was deleted out from under the run
            assert len(client.get("/api/models").json()["repos"]) == 1

            client.post(f"/api/jobs/{job['id']}/cancel")
            wait_for_status(client, job["id"], ["cancelled"])


def first_hangs_then_succeeds():
    """A script whose first execute never finishes (until cancelled) and
    whose later executes succeed - lets a test hold the runner busy while
    it rearranges the waiting queue."""
    count = {"n": 0}

    def script(command):
        count["n"] += 1
        if count["n"] == 1:
            yield from hanging_script(command)
        else:
            yield from success_script(command)

    return script


class TestQueueManagement:
    """The waiting queue is visible and reorderable; the running job is not."""

    def submit(self, client):
        return client.post("/api/jobs", json={"workflow": valid_workflow()}).json()

    def test_moved_job_runs_first(self, server):
        with server(first_hangs_then_succeeds()) as client:
            blocker = self.submit(client)
            wait_for_status(client, blocker["id"], ["running"])
            second = self.submit(client)
            third = self.submit(client)

            # Positions are reported while jobs wait
            jobs = {j["id"]: j for j in client.get("/api/jobs").json()["jobs"]}
            assert jobs[second["id"]]["queue_position"] == 0
            assert jobs[third["id"]]["queue_position"] == 1

            response = client.post(
                f"/api/jobs/{third['id']}/move", json={"direction": "front"}
            )
            assert response.json()["queue"] == [third["id"], second["id"]]

            client.post(f"/api/jobs/{blocker['id']}/cancel")
            wait_for_status(client, third["id"], ["succeeded"])
            wait_for_status(client, second["id"], ["succeeded"])

            # The promoted job genuinely ran first
            third_started = client.get(f"/api/jobs/{third['id']}").json()["started_at"]
            second_started = client.get(f"/api/jobs/{second['id']}").json()[
                "started_at"
            ]
            assert third_started < second_started

    def test_running_and_unknown_jobs_do_not_move(self, server):
        with server(first_hangs_then_succeeds()) as client:
            blocker = self.submit(client)
            wait_for_status(client, blocker["id"], ["running"])

            running = client.post(
                f"/api/jobs/{blocker['id']}/move", json={"direction": "up"}
            )
            assert running.status_code == 409
            unknown = client.post("/api/jobs/nope/move", json={"direction": "up"})
            assert unknown.status_code == 404
            bad = client.post(
                f"/api/jobs/{blocker['id']}/move", json={"direction": "sideways"}
            )
            assert bad.status_code == 400

            client.post(f"/api/jobs/{blocker['id']}/cancel")
            wait_for_status(client, blocker["id"], ["cancelled"])

    def test_cancelled_queued_job_leaves_the_queue_order(self, server):
        with server(first_hangs_then_succeeds()) as client:
            blocker = self.submit(client)
            wait_for_status(client, blocker["id"], ["running"])
            second = self.submit(client)
            third = self.submit(client)

            client.post(f"/api/jobs/{second['id']}/cancel")
            jobs = {j["id"]: j for j in client.get("/api/jobs").json()["jobs"]}
            assert jobs[third["id"]]["queue_position"] == 0
            assert "queue_position" not in jobs[second["id"]]

            client.post(f"/api/jobs/{blocker['id']}/cancel")
            wait_for_status(client, third["id"], ["succeeded"])


class TestModelDownloads:
    """The download endpoints wire the DownloadManager to HTTP."""

    def make_manager(self):
        from dw.hub_downloads import DownloadManager

        def instant(repo_id, tqdm_class=None):
            tracker = tqdm_class(total=50)
            tracker.update(50)

        class Info:
            siblings = []

        return DownloadManager(download_fn=instant, info_fn=lambda repo_id: Info())

    def test_download_lifecycle_over_http(self, server, tmp_path):
        from dw.server.jobs import JobManager
        from dw.server.app import create_app

        manager = JobManager(
            str(tmp_path / "outputs"),
            worker_manager=ScriptedWorkerManager(success_script),
            history_path=str(tmp_path / "jobs.sqlite"),
        )
        app = create_app(
            workflow_dir=str(tmp_path),
            output_dir=str(tmp_path / "outputs"),
            job_manager=manager,
            download_manager=self.make_manager(),
        )
        with TestClient(app, base_url="http://localhost") as client:
            started = client.post("/api/models/download", json={"repo_id": "acme/tiny"})
            assert started.status_code == 202
            download_id = started.json()["id"]

            deadline = time.time() + 5
            while time.time() < deadline:
                listed = client.get("/api/models/downloads").json()["downloads"]
                entry = next(d for d in listed if d["id"] == download_id)
                if entry["status"] == "completed":
                    break
                time.sleep(0.02)
            assert entry["status"] == "completed"
            assert entry["downloaded"] == 50

            bad = client.post("/api/models/download", json={"repo_id": "no//pe"})
            assert bad.status_code == 400
            unknown = client.post("/api/models/downloads/nope/cancel")
            assert unknown.status_code == 404

    def test_delete_and_update_are_refused_while_a_download_runs(self, tmp_path):
        """A download writing into the hub cache is the same hazard a running
        job is: deleting those files, or letting pip replace package files
        underneath it, corrupts what the download is producing."""
        import threading
        from types import SimpleNamespace
        from dw.hub_downloads import DownloadManager
        from dw.server.updater import DiffusersUpdater

        release = threading.Event()
        started = threading.Event()

        def slow_download(repo_id, tqdm_class=None):
            tracker = tqdm_class(total=10)
            tracker.update(1)
            started.set()
            release.wait(timeout=5)

        class Info:
            siblings = []

        downloads = DownloadManager(
            download_fn=slow_download, info_fn=lambda repo_id: Info()
        )
        manager = JobManager(
            str(tmp_path / "outputs"),
            worker_manager=ScriptedWorkerManager(success_script),
            history_path=str(tmp_path / "jobs.sqlite"),
        )
        pip = SimpleNamespace(returncode=0, stdout="", stderr="")
        app = create_app(
            workflow_dir=str(tmp_path),
            output_dir=str(tmp_path / "outputs"),
            job_manager=manager,
            download_manager=downloads,
            diffusers_updater=DiffusersUpdater(run_fn=lambda **kwargs: pip),
        )
        with TestClient(app, base_url="http://localhost") as client:
            assert (
                client.post(
                    "/api/models/download", json={"repo_id": "acme/tiny"}
                ).status_code
                == 202
            )
            assert started.wait(timeout=5)

            # #2312: a second start is refused naming the running download
            running = client.get("/api/models/downloads").json()["downloads"][0]
            again = client.post("/api/models/download", json={"repo_id": "acme/tiny"})
            assert again.status_code == 400
            assert f"(download {running['id']})" in again.json()["detail"]

            refused_delete = client.delete("/api/models?repo=acme/other")
            assert refused_delete.status_code == 409
            assert "download is in progress" in refused_delete.json()["detail"]

            refused_update = client.post("/api/system/diffusers/update")
            assert refused_update.status_code == 409
            assert "download is in progress" in refused_update.json()["detail"]

            release.set()

    def test_a_download_is_cancellable_from_the_moment_it_is_listed(self, monkeypatch):
        """The entry used to be published under the lock and given its cancel
        event afterwards; a cancel from another thread in between raised
        KeyError. The gap held exactly one call - threading.Event() - so a
        hook on it stands in for that other thread deterministically."""
        import threading
        from dw.hub_downloads import DownloadManager

        class Info:
            siblings = []

        downloads = DownloadManager(
            download_fn=lambda repo_id, tqdm_class=None: None,
            info_fn=lambda repo_id: Info(),
        )

        real_event = threading.Event

        def event_that_cancels_whatever_is_listed():
            for entry in downloads.status_list():
                if entry["status"] == "downloading":
                    downloads.cancel(entry["id"])
            return real_event()

        monkeypatch.setattr(threading, "Event", event_that_cancels_whatever_is_listed)

        # On the old ordering this raised KeyError('_cancel') out of start()
        started = downloads.start("acme/tiny")

        deadline = time.time() + 5
        while time.time() < deadline:
            if downloads.status(started["id"])["status"] != "downloading":
                break
            time.sleep(0.02)
        assert downloads.status(started["id"])["status"] == "completed"


class TestModelPrefetch:
    """POST /api/models/prefetch starts what the plan says a run would fetch."""

    PLAN_ENTRIES = [
        {
            "repo": None,
            "url": "https://x/y.safetensors",
            "gb": 1,
            "gated": None,
            "access_blocked": None,
        },
        {"repo": "acme/gated", "gb": 1, "gated": "manual", "access_blocked": True},
        {
            "repo": "acme/missing",
            "gb": None,
            "gated": None,
            "access_blocked": None,
            "not_found": True,
        },
        {
            "repo": "acme/f",
            "filename": "m.safetensors",
            "revision": None,
            "gb": 1,
            "gated": False,
            "access_blocked": False,
        },
        {
            "repo": "acme/w",
            "gb": 2,
            "gated": False,
            "access_blocked": False,
            "variant": "fp16",
        },
    ]

    def make_manager(self, gate=None, sizes=(5,)):
        """A DownloadManager that records the specs `start` saw; its fetch
        blocks on `gate` when given."""
        from dw.hub_downloads import DownloadManager

        class Spy(DownloadManager):
            def __init__(spy, **kwargs):
                super().__init__(**kwargs)
                spy.specs = []

            def start(spy, spec):
                spy.specs.append(spec)
                return super().start(spec)

        def select_fn(spec):
            return ["a"] * len(sizes), list(sizes), "0" * 40, "main"

        def fetch_fn(repo_id, names, commit, ref, tracker):
            if gate is not None:
                gate.wait(timeout=5)

        return Spy(
            download_fn=lambda repo_id, tqdm_class=None: None,
            info_fn=lambda repo_id: None,
            select_fn=select_fn,
            fetch_fn=fetch_fn,
        )

    def app_for(self, tmp_path, downloads, **kwargs):
        manager = JobManager(
            str(tmp_path / "outputs"),
            worker_manager=ScriptedWorkerManager(success_script),
            history_path=str(tmp_path / "jobs.sqlite"),
        )
        return create_app(
            workflow_dir=str(tmp_path),
            output_dir=str(tmp_path / "outputs"),
            job_manager=manager,
            download_manager=downloads,
            **kwargs,
        )

    def plan_with(self, monkeypatch, entries):
        from dw.server import admission

        monkeypatch.setattr(
            admission,
            "validation_plan",
            lambda *args, **kwargs: {"downloads_required": list(entries)},
        )

    def test_an_invalid_workflow_is_a_400_and_starts_nothing(self, tmp_path):
        downloads = self.make_manager()
        with TestClient(
            self.app_for(tmp_path, downloads), base_url="http://localhost"
        ) as client:
            response = client.post(
                "/api/models/prefetch", json={"workflow": {"id": "bad", "steps": "no"}}
            )
        assert response.status_code == 400
        assert downloads.specs == []

    def test_a_request_naming_neither_or_both_workflows_is_a_400(self, tmp_path):
        downloads = self.make_manager()
        with TestClient(
            self.app_for(tmp_path, downloads), base_url="http://localhost"
        ) as client:
            assert client.post("/api/models/prefetch", json={}).status_code == 400
            both = client.post(
                "/api/models/prefetch",
                json={"workflow": valid_workflow(), "workflow_path": "Basic"},
            )
            assert both.status_code == 400
        assert downloads.specs == []

    def test_a_tier_outside_the_three_is_a_422(self, tmp_path, monkeypatch):
        self.plan_with(monkeypatch, [])
        downloads = self.make_manager()
        with TestClient(
            self.app_for(tmp_path, downloads), base_url="http://localhost"
        ) as client:
            response = client.post(
                "/api/models/prefetch",
                json={"workflow": valid_workflow(), "tier": "ultra"},
            )
            assert response.status_code == 422
            ok = client.post(
                "/api/models/prefetch",
                json={"workflow": valid_workflow(), "tier": "best"},
            )
            assert ok.status_code == 202
        assert downloads.specs == []

    def test_the_plan_is_split_into_started_and_skipped(self, tmp_path, monkeypatch):
        self.plan_with(monkeypatch, self.PLAN_ENTRIES)
        downloads = self.make_manager()
        with TestClient(
            self.app_for(tmp_path, downloads), base_url="http://localhost"
        ) as client:
            response = client.post(
                "/api/models/prefetch", json={"workflow": valid_workflow()}
            )
        assert response.status_code == 202, response.text
        body = response.json()
        skipped = body["skipped"]
        assert [s["reason"] for s in skipped] == [
            "fetched on first run",
            "gated, no access",
            "not_found",
        ]
        assert "license_url" not in skipped[0]
        assert skipped[1]["license_url"] == "https://huggingface.co/acme/gated"
        assert skipped[1]["entry"]["repo"] == "acme/gated"
        assert [d["kind"] for d in body["started"]] == ["file", "repo"]
        assert [d["repo_id"] for d in body["started"]] == ["acme/f", "acme/w"]
        assert body["started"][0]["filename"] == "m.safetensors"
        file_spec, whole_spec = downloads.specs
        assert file_spec["repo_id"] == "acme/f"
        assert file_spec["filename"] == "m.safetensors"
        assert whole_spec["repo_id"] == "acme/w"
        assert whole_spec["selection"] == "diffusers"
        assert whole_spec["variant"] == "fp16"

    def test_components_and_skips_reach_the_spec(self, tmp_path, monkeypatch):
        self.plan_with(
            monkeypatch,
            [
                {"repo": "acme/c", "components": ["vae"], "gb": 1},
                {"repo": "acme/s", "gb": 1, "skip": ["safety_checker"]},
            ],
        )
        downloads = self.make_manager()
        with TestClient(
            self.app_for(tmp_path, downloads), base_url="http://localhost"
        ) as client:
            body = client.post(
                "/api/models/prefetch", json={"workflow": valid_workflow()}
            ).json()
        assert [d["kind"] for d in body["started"]] == ["components", "repo"]
        assert downloads.specs[0]["components"] == ["vae"]
        assert downloads.specs[1]["skip"] == ["safety_checker"]

    def test_nothing_missing_starts_nothing(self, tmp_path, monkeypatch):
        self.plan_with(monkeypatch, [])
        downloads = self.make_manager()
        with TestClient(
            self.app_for(tmp_path, downloads), base_url="http://localhost"
        ) as client:
            response = client.post(
                "/api/models/prefetch", json={"workflow": valid_workflow()}
            )
        assert response.status_code == 202
        assert response.json() == {"started": [], "skipped": []}
        assert downloads.specs == []

    def test_an_entry_in_flight_is_reported_as_that_download(
        self, tmp_path, monkeypatch
    ):
        import threading

        gate = threading.Event()
        self.plan_with(monkeypatch, self.PLAN_ENTRIES[3:4])
        downloads = self.make_manager(gate=gate)
        try:
            with TestClient(
                self.app_for(tmp_path, downloads), base_url="http://localhost"
            ) as client:
                first = client.post(
                    "/api/models/prefetch", json={"workflow": valid_workflow()}
                ).json()
                second = client.post(
                    "/api/models/prefetch", json={"workflow": valid_workflow()}
                )
                assert second.status_code == 202
                assert second.json()["skipped"] == []
                assert [d["id"] for d in second.json()["started"]] == [
                    first["started"][0]["id"]
                ]
                assert len(downloads.status_list()) == 1
        finally:
            gate.set()

    def test_delete_and_update_are_refused_while_a_prefetch_runs(
        self, tmp_path, monkeypatch
    ):
        """The is_active guards see a file or components download as they do a
        whole-repo one."""
        import threading
        from types import SimpleNamespace
        from dw.server.updater import DiffusersUpdater

        gate = threading.Event()
        self.plan_with(monkeypatch, self.PLAN_ENTRIES[3:4])
        downloads = self.make_manager(gate=gate)
        pip = SimpleNamespace(returncode=0, stdout="", stderr="")
        app = self.app_for(
            tmp_path,
            downloads,
            diffusers_updater=DiffusersUpdater(run_fn=lambda **kwargs: pip),
        )
        try:
            with TestClient(app, base_url="http://localhost") as client:
                started = client.post(
                    "/api/models/prefetch", json={"workflow": valid_workflow()}
                )
                assert started.status_code == 202
                assert downloads.is_active()

                refused_delete = client.delete("/api/models?repo=acme/other")
                assert refused_delete.status_code == 409
                assert "download is in progress" in refused_delete.json()["detail"]
                refused_update = client.post("/api/system/diffusers/update")
                assert refused_update.status_code == 409
                assert "download is in progress" in refused_update.json()["detail"]
        finally:
            gate.set()

    @pytest.mark.parametrize("update", ["diffusers", "dw", "dw_restart_pending"])
    def test_no_download_starts_while_an_update_runs(
        self, tmp_path, monkeypatch, update
    ):
        """#1899: the update routes refuse while a download is active; the
        two download routes refuse while an update runs, or dw waits for its
        restart - pip is replacing package files, and the restart would cut
        the download off."""
        self.plan_with(monkeypatch, self.PLAN_ENTRIES[3:4])
        downloads = self.make_manager()
        app = self.app_for(tmp_path, downloads)
        with TestClient(app, base_url="http://localhost") as client:
            state = client.app.state
            if update == "diffusers":
                state.updater.status = lambda: {"status": "running"}
            elif update == "dw":
                monkeypatch.setitem(state.dw_updater._state, "status", "running")
            else:
                state.dw_updater.submission_refusal = lambda: "restart dw-serve"
            for path, body in (
                ("/api/models/download", {"repo_id": "acme/tiny"}),
                ("/api/models/prefetch", {"workflow": valid_workflow()}),
            ):
                refused = client.post(path, json=body)
                assert refused.status_code == 409, path
                assert "update" in refused.json()["detail"]
                assert "download" in refused.json()["detail"]
            assert downloads.specs == []


class TestTaskDescription:
    """The task schema endpoint the editor's forms consume."""

    def test_describe_task_over_http(self, server):
        with server(success_script) as client:
            description = client.get("/api/tasks/qr_code").json()
            names = [p["name"] for p in description["parameters"]]
            assert "qr_code_contents" in names
            assert client.get("/api/tasks/not_a_task").status_code == 404
            # A declared domain carries its range in words, and a string
            # argument its choices; both are part of the response shape
            grade = client.get("/api/tasks/grade")
            assert grade.status_code == 200
            exposure = {p["name"]: p for p in grade.json()["parameters"]}["exposure"]
            assert exposure["domain"] == "finite"
            assert exposure["range"] == "a finite number"
            fit = client.get("/api/tasks/fit_to_model")
            assert fit.status_code == 200
            mode = {p["name"]: p for p in fit.json()["parameters"]}["mode"]
            assert mode["choices"]

    def test_task_typos_surface_in_validation(self, server):
        workflow = {
            "id": "task_typo",
            "steps": [
                {
                    "name": "join",
                    "task": {
                        "command": "concat_videos",
                        "arguments": {"videos": [], "trim_framse": 1},
                    },
                }
            ],
        }
        with server(success_script) as client:
            result = client.post("/api/validate", json={"workflow": workflow}).json()
            # An argument the command does not take reaches Python as an
            # unexpected keyword, so it refuses the workflow rather than
            # warning beside a `valid: true` (#141)
            assert not result["valid"]
            assert any("trim_framse" in error["message"] for error in result["errors"])


class TestDiffusersUpdate:
    """The diffusers update endpoints run pip in the background and guard
    the busy worker."""

    def make_client(self, tmp_path, run_fn, manager=None):
        from dw.server.updater import DiffusersUpdater

        manager = manager or JobManager(
            str(tmp_path / "outputs"),
            worker_manager=ScriptedWorkerManager(success_script),
            history_path=str(tmp_path / "jobs.sqlite"),
        )
        app = create_app(
            workflow_dir=str(tmp_path),
            output_dir=str(tmp_path / "outputs"),
            job_manager=manager,
            diffusers_updater=DiffusersUpdater(run_fn=run_fn),
        )
        return TestClient(app, base_url="http://localhost")

    @staticmethod
    def wait_for_update(client, statuses, timeout=5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            state = client.get("/api/system/diffusers").json()
            if state["status"] in statuses:
                return state
            time.sleep(0.02)
        raise AssertionError(f"update never reached {statuses}: {state}")

    def test_update_lifecycle(self, tmp_path):
        from types import SimpleNamespace

        pip = SimpleNamespace(returncode=0, stdout="Successfully installed", stderr="")
        with self.make_client(tmp_path, lambda **kwargs: pip) as client:
            state = client.get("/api/system/diffusers").json()
            assert state["status"] == "idle"
            assert "version" in state and "commit" in state

            started = client.post("/api/system/diffusers/update")
            assert started.status_code == 202
            done = self.wait_for_update(client, ["succeeded", "failed"])
            assert done["status"] == "succeeded"
            assert "Successfully installed" in done["log"]

    def test_failed_update_reports_pip_output(self, tmp_path):
        from types import SimpleNamespace

        pip = SimpleNamespace(returncode=1, stdout="", stderr="No space left")
        with self.make_client(tmp_path, lambda **kwargs: pip) as client:
            client.post("/api/system/diffusers/update")
            done = self.wait_for_update(client, ["succeeded", "failed"])
            assert done["status"] == "failed"
            assert "exited with code 1" in done["error"]
            assert "No space left" in done["log"]

    def test_second_update_refused_while_running(self, tmp_path):
        import threading
        from types import SimpleNamespace

        release = threading.Event()

        def slow_pip(**kwargs):
            release.wait(timeout=5)
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with self.make_client(tmp_path, slow_pip) as client:
            assert client.post("/api/system/diffusers/update").status_code == 202
            refused = client.post("/api/system/diffusers/update")
            assert refused.status_code == 409
            release.set()
            self.wait_for_update(client, ["succeeded"])

    def test_update_refused_while_a_job_runs(self, tmp_path):
        from types import SimpleNamespace

        manager = JobManager(
            str(tmp_path / "outputs"),
            worker_manager=ScriptedWorkerManager(success_script),
            history_path=str(tmp_path / "jobs.sqlite"),
        )
        manager.is_busy = lambda: True
        pip = SimpleNamespace(returncode=0, stdout="", stderr="")
        with self.make_client(
            tmp_path, lambda **kwargs: pip, manager=manager
        ) as client:
            refused = client.post("/api/system/diffusers/update")
            assert refused.status_code == 409
            assert "running or queued" in refused.json()["detail"]

    def test_update_with_commit_passes_it_through_and_reports_before_state(
        self, tmp_path
    ):
        from types import SimpleNamespace

        calls = []

        def run_fn(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")

        with self.make_client(tmp_path, run_fn) as client:
            started = client.post(
                "/api/system/diffusers/update", json={"commit": "abc1234"}
            )
            assert started.status_code == 202
            body = started.json()
            assert body["requested_commit"] == "abc1234"
            assert body["revert"] is False
            assert "before" in body
            self.wait_for_update(client, ["succeeded", "failed"])
        assert calls == [{"commit": "abc1234", "revert": False}]

    def test_update_with_invalid_commit_is_rejected_before_pip_runs(self, tmp_path):
        calls = []

        def run_fn(**kwargs):
            calls.append(kwargs)
            from types import SimpleNamespace

            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with self.make_client(tmp_path, run_fn) as client:
            rejected = client.post(
                "/api/system/diffusers/update", json={"commit": "not-hex!"}
            )
            assert rejected.status_code == 400
        assert calls == []

    @staticmethod
    def without_git(monkeypatch):
        """Overrides tests/conftest.py, which says git works everywhere."""
        import dw.server.updater

        monkeypatch.setattr(
            dw.server.updater, "git_usable", lambda platform=None: False
        )

    @staticmethod
    def recording_pip(calls):
        from types import SimpleNamespace

        def run_fn(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")

        return run_fn

    def test_a_short_commit_without_git_is_400_and_starts_nothing(
        self, tmp_path, monkeypatch
    ):
        """Without git diffusers installs from an archive, which names a full
        hash (#1771, Q5): refused up front, not 202 then failed in the thread."""
        self.without_git(monkeypatch)
        calls = []
        with self.make_client(tmp_path, self.recording_pip(calls)) as client:
            rejected = client.post(
                "/api/system/diffusers/update", json={"commit": "abc1234"}
            )
            assert rejected.status_code == 400
            assert "40-character" in rejected.json()["detail"]
            assert client.get("/api/system/diffusers").json()["status"] != "running"
        assert calls == []

    def test_a_full_commit_without_git_is_202(self, tmp_path, monkeypatch):
        self.without_git(monkeypatch)
        calls = []
        full = "abcdef0123456789abcdef0123456789abcdef01"
        with self.make_client(tmp_path, self.recording_pip(calls)) as client:
            started = client.post("/api/system/diffusers/update", json={"commit": full})
            assert started.status_code == 202, started.text
            self.wait_for_update(client, ["succeeded", "failed"])
        assert calls == [{"commit": full, "revert": False}]

    def test_an_uppercase_full_commit_reaches_the_updater_lowercase(
        self, tmp_path, monkeypatch
    ):
        """The archive path matches lowercase only (#1771, Q10)."""
        self.without_git(monkeypatch)
        calls = []
        full = "ABCDEF0123456789ABCDEF0123456789ABCDEF01"
        with self.make_client(tmp_path, self.recording_pip(calls)) as client:
            started = client.post("/api/system/diffusers/update", json={"commit": full})
            assert started.status_code == 202, started.text
            assert started.json()["requested_commit"] == full.lower()
            self.wait_for_update(client, ["succeeded", "failed"])
        assert calls == [{"commit": full.lower(), "revert": False}]

    def test_commit_and_revert_together_is_rejected(self, tmp_path):
        from types import SimpleNamespace

        pip = SimpleNamespace(returncode=0, stdout="", stderr="")
        with self.make_client(tmp_path, lambda **kwargs: pip) as client:
            rejected = client.post(
                "/api/system/diffusers/update",
                json={"commit": "abc1234", "revert": True},
            )
            assert rejected.status_code == 400
            assert "mutually exclusive" in rejected.json()["detail"]

    def test_revert_pins_to_release_and_reports_it(self, tmp_path):
        from types import SimpleNamespace

        calls = []

        def run_fn(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(returncode=0, stdout="reverted", stderr="")

        with self.make_client(tmp_path, run_fn) as client:
            started = client.post("/api/system/diffusers/update", json={"revert": True})
            assert started.status_code == 202
            body = started.json()
            assert body["revert"] is True
            assert body["requested_commit"] is None
            self.wait_for_update(client, ["succeeded", "failed"])
        assert calls == [{"commit": None, "revert": True}]


class TestDwLatestLookup:
    """#1743: GET /api/system/dw through the real latest_version, with only
    the PyPI fetch stubbed. A slow upstream never makes a second read wait."""

    @staticmethod
    def make_client(tmp_path):
        from dw.server.self_update import DwUpdater

        app = create_app(
            workflow_dir=str(tmp_path),
            output_dir=str(tmp_path / "outputs"),
            job_manager=JobManager(
                str(tmp_path / "outputs"),
                worker_manager=ScriptedWorkerManager(success_script),
                history_path=str(tmp_path / "jobs.sqlite"),
            ),
            dw_updater=DwUpdater(run_fn=lambda: None, exit_fn=lambda c: None, delay=0),
            managed=True,
        )
        return TestClient(app, base_url="http://localhost")

    @pytest.fixture(autouse=True)
    def fresh_cache(self):
        from dw.server import self_update

        self_update.forget_latest()
        yield
        self_update.forget_latest()

    def test_a_second_read_does_not_wait_on_a_blocked_fetch(
        self, tmp_path, monkeypatch
    ):
        import threading
        import time

        from dw.server import self_update

        entered, release = threading.Event(), threading.Event()
        calls = []

        def fetch(url, timeout):
            calls.append(url)
            if len(calls) == 1:
                entered.set()
                release.wait(10)
            return {"info": {"version": "7.0.0"}}

        monkeypatch.setattr(self_update, "_fetch_pypi", fetch)
        responses = {}
        with self.make_client(tmp_path) as client:
            first = threading.Thread(
                target=lambda: responses.update(first=client.get("/api/system/dw"))
            )
            first.start()
            try:
                assert entered.wait(5)
                started = time.monotonic()
                second = client.get("/api/system/dw")
                elapsed = time.monotonic() - started
            finally:
                release.set()
                first.join(5)
        assert second.status_code == 200 and elapsed < 1
        assert second.json()["latest"] == "7.0.0"
        assert responses["first"].status_code == 200
        assert responses["first"].json()["latest"] == "7.0.0"

    def test_offline_answers_latest_null(self, tmp_path, monkeypatch):
        from dw.server import self_update

        def offline(url, timeout):
            raise OSError("offline")

        monkeypatch.setattr(self_update, "_fetch_pypi", offline)
        with self.make_client(tmp_path) as client:
            r = client.get("/api/system/dw")
        assert r.status_code == 200
        body = r.json()
        assert body["latest"] is None and body["version"]
        assert body["newer"] is None
        assert body["status"] == "idle"

    def test_an_unparseable_latest_answers_newer_null(self, tmp_path, monkeypatch):
        from dw.server import self_update

        monkeypatch.setattr(
            self_update,
            "_fetch_pypi",
            lambda url, timeout: {"info": {"version": "not a version"}},
        )
        with self.make_client(tmp_path) as client:
            body = client.get("/api/system/dw").json()
        assert body["latest"] == "not a version"
        assert body["newer"] is None


class TestDwNewer:
    """#1770: `newer` is a PEP 440 compare of latest against the installed
    version, not a string compare."""

    @pytest.mark.parametrize(
        "latest, installed, expected",
        [
            ("0.10.0", "0.9.0", True),
            ("0.9.0", "0.10.0", False),
            ("1.0.0", "1.0.0", False),
            ("1.0.0rc1", "1.0.0", False),
            ("1.0.0", "1.0.0rc1", True),
            (None, "1.0.0", None),
            ("garbage!", "1.0.0", None),
            ("1.0.0", "garbage!", None),
        ],
    )
    def test_is_newer(self, latest, installed, expected):
        from dw.server.routes.system import _is_newer

        assert _is_newer(latest, installed) is expected

    def test_the_route_compares_against_the_installed_version(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr("dw.server.routes.system.__version__", "0.10.0")
        monkeypatch.setattr("dw.server.routes.system.latest_version", lambda: "0.9.0")
        with TestDwLatestLookup.make_client(tmp_path) as client:
            body = client.get("/api/system/dw").json()
        assert body["version"] == "0.10.0" and body["latest"] == "0.9.0"
        assert body["newer"] is False


class TestDwUpdate:
    """The Update dw routes: managed servers update themselves, an unmanaged
    one is told the install command. The exit is injected, so nothing stops."""

    @pytest.fixture(autouse=True)
    def offline(self, monkeypatch):
        # No route test reaches pypi.org
        monkeypatch.setattr("dw.server.routes.system.latest_version", lambda: "9.9.9")

    def make_client(self, tmp_path, managed, busy=False, run_fn=lambda: None):
        from dw.server.self_update import DwUpdater

        manager = JobManager(
            str(tmp_path / "outputs"),
            worker_manager=ScriptedWorkerManager(success_script),
            history_path=str(tmp_path / "jobs.sqlite"),
        )
        manager.is_busy = lambda: busy
        self.exit_codes = []
        app = create_app(
            workflow_dir=str(tmp_path),
            output_dir=str(tmp_path / "outputs"),
            job_manager=manager,
            dw_updater=DwUpdater(
                run_fn=run_fn, exit_fn=self.exit_codes.append, delay=0
            ),
            managed=managed,
        )
        return TestClient(app, base_url="http://localhost")

    def test_state_reports_version_command_and_managed(self, tmp_path, monkeypatch):
        with self.make_client(tmp_path, managed=True) as client:
            state = client.get("/api/system/dw").json()
        assert state["latest"] == "9.9.9" and state["managed"] is True
        assert state["newer"] is True
        assert state["status"] == "idle" and "bootstrap" in state["command"]
        assert state["version"]

    def test_an_unmanaged_server_refuses_and_returns_the_command(self, tmp_path):
        with self.make_client(tmp_path, managed=False) as client:
            r = client.post("/api/system/dw/update")
        assert r.status_code == 409
        assert "bootstrap" in r.json()["detail"]
        assert self.exit_codes == []

    def test_a_queued_job_refuses_the_update(self, tmp_path):
        with self.make_client(tmp_path, managed=True, busy=True) as client:
            r = client.post("/api/system/dw/update")
        assert r.status_code == 409
        assert "running or queued" in r.json()["detail"]

    def test_a_managed_update_runs_then_asks_for_a_restart(self, tmp_path):
        with self.make_client(tmp_path, managed=True) as client:
            r = client.post("/api/system/dw/update")
            assert r.status_code == 202
            assert r.json()["newer"] is True
            deadline = time.time() + 5
            while not self.exit_codes and time.time() < deadline:
                time.sleep(0.02)
            state = client.get("/api/system/dw").json()
        assert self.exit_codes == [75]
        assert state["status"] == "succeeded"

    def test_a_job_submitted_during_the_update_is_refused(self, tmp_path):
        import threading

        gate = threading.Event()
        with self.make_client(
            tmp_path, managed=True, run_fn=lambda: gate.wait(5)
        ) as client:
            assert client.post("/api/system/dw/update").status_code == 202
            r = client.post("/api/jobs", json={"workflow": valid_workflow()})
            gate.set()
        assert r.status_code == 409
        assert "updating" in r.json()["detail"]

    def test_the_restart_is_withheld_when_a_job_is_running(self, tmp_path):
        with self.make_client(tmp_path, managed=True) as client:
            app_busy = {"v": True}
            client.app.state.dw_updater.is_busy = lambda: app_busy["v"]
            assert client.post("/api/system/dw/update").status_code == 202
            deadline = time.time() + 5
            state = {}
            while time.time() < deadline:
                state = client.get("/api/system/dw").json()
                if state["status"] != "running":
                    break
                time.sleep(0.02)
        assert self.exit_codes == []
        assert state["status"] == "failed"
        assert state["error"] == "a job is running; restart dw-serve when it finishes"

    def test_the_two_updaters_refuse_each_other(self, tmp_path):
        import threading

        gate = threading.Event()
        with self.make_client(
            tmp_path, managed=True, run_fn=lambda: gate.wait(5)
        ) as client:
            assert client.post("/api/system/dw/update").status_code == 202
            r = client.post("/api/system/diffusers/update")
            gate.set()
        assert r.status_code == 409 and "dw update" in r.json()["detail"]

        class Running:
            def status(self):
                return {"status": "running"}

        with self.make_client(tmp_path, managed=True) as client:
            client.app.state.updater = Running()
            r = client.post("/api/system/dw/update")
        assert r.status_code == 409 and "diffusers update" in r.json()["detail"]


class TestPromptLibrary:
    """CRUD over the prompt directory, mirroring workflow browsing:
    subfolder round trips, schema validation before disk, confinement."""

    def test_save_prompt_roundtrip_and_confinement(self, server, tmp_path):
        with server(success_script) as client:
            prompt = {
                "text": "a red fox at dawn",
                "description": "test prompt",
                "intended_model": "minimax-h3",
                "tags": ["wildlife"],
            }
            response = client.put("/api/prompts/minimax/Fox", json={"prompt": prompt})
            assert response.status_code == 200
            assert (
                client.get("/api/prompts/minimax/Fox").json()["text"]
                == "a red fox at dawn"
            )

            listing = client.get("/api/prompts").json()
            assert "minimax/Fox" in listing["prompts"]
            detail = listing["details"]["minimax/Fox"]
            assert detail["description"] == "test prompt"
            assert detail["intended_model"] == "minimax-h3"
            assert detail["tags"] == ["wildlife"]
            # the text rides along - the editors show it as the tooltip
            # wherever a prompt: reference stands in for it
            assert detail["text"] == "a red fox at dawn"

            # schema-invalid definitions never reach disk
            response = client.put(
                "/api/prompts/Broken", json={"prompt": {"description": "no text"}}
            )
            assert response.status_code == 400
            assert client.get("/api/prompts/Broken").status_code == 404

            # text that is itself a reference is refused - it would be
            # resolved again at run time
            response = client.put(
                "/api/prompts/Sneaky",
                json={"prompt": {"text": "previous_result:gen"}},
            )
            assert response.status_code == 400

            # delete: removes exactly the named prompt, confined the same way
            assert client.delete("/api/prompts/minimax/Fox").status_code == 200
            assert client.get("/api/prompts/minimax/Fox").status_code == 404
            assert client.delete("/api/prompts/minimax/Fox").status_code == 404

            # writes stay confined to the prompt directory
            for evasion in ("/api/prompts/../escape", "/api/prompts/..%2Fescape"):
                response = client.put(evasion, json={"prompt": {"text": "t"}})
                assert response.status_code in (400, 404, 405), evasion
            assert not (tmp_path / "escape.json").exists()

    def _store(self, client, name, prompt):
        assert (
            client.put(f"/api/prompts/{name}", json={"prompt": prompt}).status_code
            == 200
        )

    def test_the_listing_narrows_by_tag_and_model_and_can_omit_the_text(
        self, server, tmp_path
    ):
        with server(success_script) as client:
            self._store(
                client,
                "minimax/Song",
                {
                    "text": "Global Metadata\nbpm is 58.",
                    "description": "a song",
                    "intended_model": "minimax-music3",
                    "tags": ["music", "score"],
                },
            )
            self._store(
                client,
                "minimax/Fox",
                {
                    "text": "a red fox at dawn",
                    "description": "a fox",
                    "intended_model": "minimax-h3",
                    "tags": ["wildlife"],
                },
            )

            # A caller that passes nothing gets what it always got
            plain = client.get("/api/prompts").json()
            assert "minimax/Song" in plain["prompts"]
            assert plain["details"]["minimax/Fox"]["text"] == "a red fox at dawn"
            assert "text_chars" not in plain["details"]["minimax/Fox"]

            # include_text=false swaps the payload for its size
            slim = client.get("/api/prompts?include_text=false").json()
            entry = slim["details"]["minimax/Fox"]
            assert "text" not in entry
            assert entry["text_chars"] == len("a red fox at dawn")
            assert entry["description"] == "a fox"

            # A filter narrows the names and the details together
            by_model = client.get("/api/prompts?intended_model=MINIMAX-MUSIC3").json()
            assert by_model["prompts"] == ["minimax/Song"]
            assert list(by_model["details"]) == ["minimax/Song"]
            assert by_model["details"]["minimax/Song"]["origin"] == "workspace"

            by_tag = client.get("/api/prompts?tag=Wildlife").json()
            assert by_tag["prompts"] == ["minimax/Fox"]

            # Both at once, and a miss is an empty listing rather than a 404
            assert (
                client.get("/api/prompts?tag=music&intended_model=minimax-h3").json()[
                    "prompts"
                ]
                == []
            )

            # The search path is reported whatever the filter
            assert client.get("/api/prompts?tag=music").json()["libraries"]

    def test_unreferenceable_names_are_refused(self, server, tmp_path):
        # A save the API accepted but no 'prompt:' reference could ever
        # load would be a trap - the name rule is enforced here too
        with server(success_script) as client:
            for name in ("a/b/c", "My%20Prompt", ".hidden"):
                response = client.put(
                    f"/api/prompts/{name}", json={"prompt": {"text": "t"}}
                )
                assert response.status_code == 400, name
                assert "prompt" in response.json()["detail"].lower()

            # a stray file already on disk that breaks the rule is not listed
            deep = tmp_path / "prompts" / "a" / "b"
            deep.mkdir(parents=True)
            (deep / "c.json").write_text(json.dumps({"text": "orphan"}))
            assert "a/b/c" not in client.get("/api/prompts").json()["prompts"]

    def test_prompt_schema_is_served(self, server):
        with server(success_script) as client:
            schema = client.get("/api/prompt-schema").json()
            assert "text" in schema["properties"]
            assert schema["required"] == ["text"]


class TestEnhance:
    """The enhance endpoint queues an ordinary job whose single saved text
    file is the return channel."""

    def test_presets_are_listed(self, server):
        with server(success_script) as client:
            presets = client.get("/api/enhancers").json()["presets"]
            keys = {p["key"] for p in presets}
            assert "h3" in keys
            for preset in presets:
                assert preset["label"]
                assert preset["default_model"]
                assert isinstance(preset["models"], list)

    def test_enhance_queues_a_job_that_delegates_to_the_builtin(self, server):
        with server(success_script) as client:
            response = client.post(
                "/api/enhance", json={"idea": "a cat in the rain", "preset": "h3"}
            )
            assert response.status_code == 201
            job = response.json()
            assert wait_for_status(client, job["id"], ["succeeded"])

            spec = client.get(f"/api/jobs/{job['id']}").json()
            assert spec["workflow"].startswith("enhance_")

    def test_enhance_workflows_save_their_text(self):
        from dw.server.enhancers import build_enhance_workflow

        for preset in ("h3", "t2i"):
            definition = build_enhance_workflow(preset, "an idea")
            step = definition["steps"][0]
            assert step["result"] == {"content_type": "text/plain", "save": True}

        # ids are unique so output files never collide
        first = build_enhance_workflow("h3", "an idea")["id"]
        second = build_enhance_workflow("h3", "an idea")["id"]
        assert first != second

        # the h3 preset delegates to the builtin enhancer workflow
        step = build_enhance_workflow("h3", "an idea")["steps"][0]
        assert step["workflow"]["path"] == "builtin:h3_context_ir.json"
        assert step["workflow"]["arguments"]["prompt"] == "an idea"

    def test_enhance_workflows_are_schema_valid(self):
        from dw.schema import load_schema, validate_data
        from dw.server.enhancers import build_enhance_workflow

        for preset in ("h3", "t2i"):
            definition = build_enhance_workflow(
                preset, "an idea", model_name="Qwen/Qwen2.5-1.5B-Instruct"
            )
            status, message = validate_data(definition, load_schema("workflow"))
            assert status, message

    def test_an_unknown_preset_is_a_client_error(self, server):
        with server(success_script) as client:
            response = client.post(
                "/api/enhance", json={"idea": "an idea", "preset": "nope"}
            )
            assert response.status_code == 400
            assert "Unknown enhancer preset" in response.json()["detail"]

    def test_an_empty_idea_is_a_client_error(self, server):
        with server(success_script) as client:
            response = client.post("/api/enhance", json={"idea": "  ", "preset": "h3"})
            assert response.status_code == 400


def test_history_persists_a_finished_jobs_event_tail(tmp_path):
    from dw.server.job_history import JobHistory

    history = JobHistory(tmp_path / "jobs.sqlite")
    job = _finished_job_with_events(
        "job-1", [{"seq": 0, "event": "phase", "phase": "loading"}]
    )

    history.record(job)

    assert history.events_for("job-1") == [
        {"seq": 0, "event": "phase", "phase": "loading"}
    ]


def test_history_keeps_only_the_last_events(tmp_path):
    """A long run emits thousands of progress events. The tail is what
    explains an outcome; the head is step-by-step noise."""
    from dw.server.job_history import JobHistory
    from dw.server.job_record import MAX_PERSISTED_EVENTS

    history = JobHistory(tmp_path / "jobs.sqlite")
    events = [{"seq": i, "event": "log", "message": f"line {i}"} for i in range(500)]
    history.record(_finished_job_with_events("job-1", events))

    stored = history.events_for("job-1")

    assert len(stored) == MAX_PERSISTED_EVENTS
    assert stored[-1]["seq"] == 499, "the tail, not the head, is what is kept"


def test_get_reports_event_count_matching_events_for(tmp_path):
    """A historical job's event_count used to be hardcoded to 0 even though
    get_job_events (events_for) still serves the persisted tail in full -
    the mismatch read as 'events lost with the process' when they were not
    (#289). event_count must equal what events_for actually returns."""
    from dw.server.job_history import JobHistory

    history = JobHistory(tmp_path / "jobs.sqlite")
    events = [{"seq": i, "event": "log"} for i in range(5)]
    history.record(_finished_job_with_events("job-1", events))

    detail = history.get("job-1")

    assert detail["event_count"] == len(history.events_for("job-1")) == 5


def test_get_reports_event_count_for_a_truncated_tail(tmp_path):
    """When a run's events were capped at MAX_PERSISTED_EVENTS, event_count
    must match the capped tail events_for serves - not the run's true,
    larger total (#289)."""
    from dw.server.job_history import JobHistory
    from dw.server.job_record import MAX_PERSISTED_EVENTS

    history = JobHistory(tmp_path / "jobs.sqlite")
    events = [{"seq": i, "event": "log"} for i in range(500)]
    history.record(_finished_job_with_events("job-1", events))

    detail = history.get("job-1")

    assert detail["event_count"] == MAX_PERSISTED_EVENTS
    assert detail["event_count"] == len(history.events_for("job-1"))


def test_events_for_is_empty_for_a_job_recorded_before_this_change(tmp_path):
    """An existing install's sqlite file has rows with no events column
    value. They must read as 'nothing stored', not crash."""
    import sqlite3

    from dw.server.job_history import JobHistory

    db = tmp_path / "jobs.sqlite"
    history = JobHistory(db)
    history.record(_finished_job_with_events("job-1", [{"seq": 0}]))
    with sqlite3.connect(db) as connection:
        connection.execute("UPDATE jobs SET events = NULL WHERE id = 'job-1'")

    assert history.events_for("job-1") == []


def test_events_for_is_none_for_an_unknown_job(tmp_path):
    from dw.server.job_history import JobHistory

    assert JobHistory(tmp_path / "jobs.sqlite").events_for("ghost") is None


def test_an_existing_database_without_the_events_column_migrates(tmp_path):
    """Opening a pre-change database must add the column, not fail and not
    lose the rows already in it."""
    import sqlite3

    from dw.server.job_history import JobHistory

    db = tmp_path / "jobs.sqlite"
    with sqlite3.connect(db) as connection:
        connection.execute("""CREATE TABLE jobs (
                id TEXT PRIMARY KEY, workflow TEXT, status TEXT,
                created_at REAL, started_at REAL, finished_at REAL,
                arguments TEXT, spec TEXT, manifest TEXT, warnings TEXT,
                error TEXT
            )""")
        connection.execute(
            "INSERT INTO jobs VALUES ('old',?,?,?,?,?,?,?,?,?,?)",
            ("w", "complete", 1.0, 1.0, 2.0, "{}", "{}", "[]", "[]", None),
        )

    history = JobHistory(db)

    assert history.get("old")["status"] == "complete"
    assert history.events_for("old") == []


def test_recording_still_writes_every_other_column(tmp_path):
    """The insert names its columns, so widening the table cannot shift a
    value into the wrong one. This pins the columns that would have moved."""
    from dw.server.job_history import JobHistory

    history = JobHistory(tmp_path / "jobs.sqlite")
    history.record(_finished_job_with_events("job-1", [{"seq": 0}]))

    detail = history.get("job-1")

    assert detail["id"] == "job-1"
    assert detail["status"] == "complete"
    assert detail["workflow"] == "w"
    assert detail["error"] is None


def _finished_job_with_events(job_id, events):
    """A minimal stand-in for a finished Job: JobHistory.record reads plain
    attributes, so a real worker run is not needed to test persistence."""

    class FinishedJob:
        id = job_id
        workflow_name = "w"
        catalog_name = None
        status = "complete"
        created_at = 1.0
        started_at = 1.0
        finished_at = 2.0
        manifest = []
        warnings = []
        error = None
        run_id = None
        run_dir = None
        acknowledged = "none"
        spec = {"arguments": {}, "workflow_path": "w.json"}

    job = FinishedJob()
    job.events = events
    return job


def test_event_log_returns_events_for_a_live_job(server):
    with server(success_script) as client:
        job_id = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()[
            "id"
        ]
        wait_for_status(client, job_id, TERMINAL_STATES)

        body = client.get(f"/api/jobs/{job_id}/event-log").json()

        assert body["id"] == job_id
        assert body["events"], "a completed job should have recorded events"
        assert [event["seq"] for event in body["events"]] == list(
            range(len(body["events"]))
        )
        assert body["last_seq"] == body["events"][-1]["seq"]
        assert body["truncated"] is False
        assert body["note"] is None


def test_event_log_pages_with_after_and_limit(server):
    with server(success_script) as client:
        job_id = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()[
            "id"
        ]
        wait_for_status(client, job_id, TERMINAL_STATES)
        total = client.get(f"/api/jobs/{job_id}/event-log").json()["events"]
        assert len(total) >= 3, "test needs a job with at least three events"

        first = client.get(f"/api/jobs/{job_id}/event-log?limit=2").json()
        assert len(first["events"]) == 2
        assert first["truncated"] is True
        assert first["last_seq"] == 1

        rest = client.get(
            f"/api/jobs/{job_id}/event-log?after={first['last_seq']}"
        ).json()
        assert rest["events"][0]["seq"] == 2
        assert rest["truncated"] is False


def test_event_log_reads_the_same_as_journal(server):
    """The web UI's name for the read, which content blockers let by (#1731)"""
    with server(success_script) as client:
        job_id = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()[
            "id"
        ]
        wait_for_status(client, job_id, TERMINAL_STATES)
        query = "?after=0&limit=2"
        journal = client.get(f"/api/jobs/{job_id}/journal{query}")
        assert journal.status_code == 200
        assert (
            journal.json() == client.get(f"/api/jobs/{job_id}/event-log{query}").json()
        )
        assert client.get("/api/jobs/nope/journal").status_code == 404


def test_event_log_filters_by_kinds(server):
    with server(success_script) as client:
        job_id = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()[
            "id"
        ]
        wait_for_status(client, job_id, TERMINAL_STATES)
        unfiltered = client.get(f"/api/jobs/{job_id}/event-log").json()["events"]
        assert {event["event"] for event in unfiltered} >= {
            "step_start",
            "pipeline_step",
        }, "test needs a job with more than one kind of event"

        body = client.get(f"/api/jobs/{job_id}/event-log?kinds=step_start").json()

        assert body["events"], "the requested kind should still be present"
        assert {event["event"] for event in body["events"]} == {"step_start"}
        assert len(body["events"]) < len(unfiltered)


def test_event_log_filters_by_multiple_kinds(server):
    with server(success_script) as client:
        job_id = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()[
            "id"
        ]
        wait_for_status(client, job_id, TERMINAL_STATES)

        body = client.get(
            f"/api/jobs/{job_id}/event-log?kinds=step_start&kinds=step_end"
        ).json()

        assert body["events"]
        assert {event["event"] for event in body["events"]} <= {
            "step_start",
            "step_end",
        }


def test_event_log_clamps_a_negative_after(server):
    with server(success_script) as client:
        job_id = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()[
            "id"
        ]
        wait_for_status(client, job_id, TERMINAL_STATES)

        body = client.get(f"/api/jobs/{job_id}/event-log?after=-99").json()

        assert body["events"][0]["seq"] == 0


def test_event_log_pages_a_historical_jobs_events(server):
    with server(success_script) as client:
        manager = client.app.state.job_manager
        manager.get = lambda job_id: {"id": job_id, "status": "complete"}
        manager.history.events_for = lambda job_id: [
            {"seq": index} for index in range(5)
        ]

        body = client.get("/api/jobs/historical/event-log?after=1&limit=2").json()

        assert [event["seq"] for event in body["events"]] == [2, 3]
        assert body["truncated"] is True


def test_event_log_says_so_when_a_historical_job_kept_no_events(server):
    """A job recorded before events were persisted. Say that, rather than
    returning an empty list that reads as 'nothing happened'."""
    with server(success_script) as client:
        manager = client.app.state.job_manager
        manager.get = lambda job_id: {"id": job_id, "status": "complete"}
        manager.history.events_for = lambda job_id: []

        body = client.get("/api/jobs/historical/event-log").json()

        assert body["events"] == []
        assert "not retained" in body["note"]


def test_event_log_404s_for_an_unknown_job(server):
    with server(success_script) as client:
        response = client.get("/api/jobs/nope/event-log")

        assert response.status_code == 404


def test_event_log_says_so_when_a_historical_jobs_log_was_truncated(server):
    """History keeps only the last MAX_PERSISTED_EVENTS. A tail that fits one
    page would otherwise answer `after=-1` with `truncated: false` and no
    note - reading as the whole log of a job that emitted thousands."""
    with server(success_script) as client:
        manager = client.app.state.job_manager
        manager.get = lambda job_id: {"id": job_id, "status": "failed"}
        manager.history.events_for = lambda job_id: [
            {"seq": index} for index in range(2800, 3000)
        ]

        body = client.get("/api/jobs/historical/event-log").json()

        assert body["events"][0]["seq"] == 2800
        assert body["truncated"] is False, "this page is not itself cut short"
        assert "last 200" in body["note"]
        assert "not retained" not in body["note"], "distinct from the no-log note"


def test_event_log_does_not_claim_truncation_for_a_complete_historical_log(server):
    """A job that genuinely emitted exactly MAX_PERSISTED_EVENTS lost nothing.
    The signal is the first stored seq, not the length of the tail."""
    from dw.server.job_record import MAX_PERSISTED_EVENTS

    with server(success_script) as client:
        manager = client.app.state.job_manager
        manager.get = lambda job_id: {"id": job_id, "status": "complete"}
        manager.history.events_for = lambda job_id: [
            {"seq": index} for index in range(MAX_PERSISTED_EVENTS)
        ]

        body = client.get(
            f"/api/jobs/historical/event-log?limit={MAX_PERSISTED_EVENTS}"
        ).json()

        assert body["note"] is None


def test_a_recorded_job_reads_back_through_the_event_log_route(server):
    """The whole persistence seam end to end: JobHistory.record writes the
    tail, the route reads it back. Both halves are tested in isolation
    elsewhere; this is the join, which is where a lossy tail hides."""
    with server(success_script) as client:
        manager = client.app.state.job_manager
        manager.history.record(
            _finished_job_with_events(
                "recorded",
                [
                    {"seq": 0, "event": "phase", "phase": "loading"},
                    {"seq": 1, "event": "job_status", "status": "failed"},
                ],
            )
        )

        body = client.get("/api/jobs/recorded/event-log").json()

        assert [event["seq"] for event in body["events"]] == [0, 1]
        assert body["last_seq"] == 1
        assert body["events"][0]["phase"] == "loading"
        assert body["status"] == "complete"
        assert body["truncated"] is False
        assert body["note"] is None


def test_a_recorded_job_whose_log_was_dropped_says_so_through_the_route(server):
    """The Finding-4 case with no stand-ins: a long run really recorded, read
    back through the route. The head is gone and the answer has to admit it."""
    from dw.server.job_record import MAX_PERSISTED_EVENTS

    with server(success_script) as client:
        manager = client.app.state.job_manager
        manager.history.record(
            _finished_job_with_events("long", [{"seq": index} for index in range(3000)])
        )

        body = client.get("/api/jobs/long/event-log?limit=1000").json()

        assert len(body["events"]) == MAX_PERSISTED_EVENTS
        assert body["events"][0]["seq"] == 3000 - MAX_PERSISTED_EVENTS
        assert body["truncated"] is False
        assert f"last {MAX_PERSISTED_EVENTS}" in body["note"]


def test_workflow_details_describe_their_lists(server):
    """A list-driven workflow's listing says what an entry carries, so an
    agent can write the list without opening the definition."""
    with server(success_script) as client:
        workflow = {
            "id": "cut",
            "variables": {
                "shots": [{"name": "a", "prompt": "p"}, {"name": "b", "prompt": "q"}]
            },
            "steps": [
                {
                    "name": "shot",
                    "for_each": "variable:shots",
                    "pipeline": {
                        "configuration": {
                            "component_type": "{Fake}",
                            "no_generator": True,
                        },
                        "from_pretrained_arguments": {"model_name": "m"},
                        "arguments": {"prompt": "item:prompt"},
                    },
                }
            ],
        }
        client.put("/api/workflows/cut", json={"workflow": workflow})

        details = client.get("/api/workflows").json()["details"]
        assert details["cut"]["lists"] == {
            "shots": {"fields": ["name", "prompt"], "steps": ["shot"], "entries": 2}
        }
        compact = client.get("/api/workflows", params={"view": "compact"}).json()
        assert compact["details"]["cut"]["lists"]["shots"]["entries"] == 2


def test_submit_accepts_a_cwd_relative_path_with_a_relative_workflow_dir(
    tmp_path, monkeypatch
):
    """dw.serve's default --workflow-dir is the relative './workflows', and
    the Workflow page submits '<workflow_dir>/<name>.json' verbatim - so
    the two joined must still resolve to the file, not a doubled path."""
    monkeypatch.chdir(tmp_path)
    workflow_dir = tmp_path / "workflows"
    workflow_dir.mkdir()
    (workflow_dir / "Basic.json").write_text(json.dumps(valid_workflow("basic")))
    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
    )
    app = create_app(
        workflow_dir="./workflows",
        output_dir=str(tmp_path / "outputs"),
        job_manager=manager,
        prompt_dir=str(tmp_path / "prompts"),
    )
    with TestClient(app, base_url="http://localhost") as client:
        response = client.post(
            "/api/jobs", json={"workflow_path": "./workflows/Basic.json"}
        )
        assert response.status_code == 201, response.text
        validated = client.post(
            "/api/validate", json={"workflow_path": "./workflows/Basic.json"}
        )
        assert validated.status_code == 200, validated.text


def test_wildcard_bind_accepts_requests_addressed_to_any_host(tmp_path):
    """--host 0.0.0.0 means 'reachable from other machines'; those machines
    address the server by its LAN IP or hostname, never by 0.0.0.0, so a
    wildcard bind cannot use the bind string as a Host allowlist."""
    workflow_dir = tmp_path / "workflows"
    workflow_dir.mkdir()
    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
    )
    for wildcard in ("0.0.0.0", "::"):
        app = create_app(
            workflow_dir=str(workflow_dir),
            output_dir=str(tmp_path / "outputs"),
            job_manager=manager,
            prompt_dir=str(tmp_path / "prompts"),
            host=wildcard,
        )
        with TestClient(app, base_url="http://192.168.1.5:8765") as client:
            assert client.get("/api/health").status_code == 200, wildcard
        with TestClient(app, base_url="http://gpu-box.local") as client:
            assert client.get("/api/health").status_code == 200, wildcard


def test_gallery_thumbnail_accepts_the_token_as_a_query_param(tmp_path):
    """The gallery grid loads thumbnails through <img src>, which cannot
    carry an Authorization header - so like the SSE route, the thumbnail
    route takes the token as a query parameter."""
    from PIL import Image

    workflow_dir = tmp_path / "workflows"
    workflow_dir.mkdir()
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    Image.new("RGB", (64, 64), "red").save(outputs / "big.png")
    manager = JobManager(
        str(outputs),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
    )
    app = create_app(
        workflow_dir=str(workflow_dir),
        output_dir=str(outputs),
        job_manager=manager,
        prompt_dir=str(tmp_path / "prompts"),
        token="s3cr3t",
    )
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/api/gallery/big.png/thumbnail").status_code == 401
        assert (
            client.get("/api/gallery/big.png/thumbnail?token=s3cr3t").status_code == 200
        )
        # the query form is for header-less media loads only, not a
        # general alternative for the rest of the API
        assert client.get("/api/health?token=s3cr3t").status_code == 401


def test_download_routes_accept_the_token_as_a_query_param(tmp_path):
    """Download buttons are plain `<a href download>` navigations, which
    cannot carry an Authorization header - so like the thumbnail route, the
    download routes take the token as a query parameter."""
    from PIL import Image

    workflow_dir = tmp_path / "workflows"
    workflow_dir.mkdir()
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    Image.new("RGB", (64, 64), "red").save(outputs / "big.png")
    manager = JobManager(
        str(outputs),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
    )
    app = create_app(
        workflow_dir=str(workflow_dir),
        output_dir=str(outputs),
        job_manager=manager,
        prompt_dir=str(tmp_path / "prompts"),
        token="s3cr3t",
    )
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/api/gallery/big.png/download").status_code == 401
        assert (
            client.get("/api/gallery/big.png/download?token=s3cr3t").status_code == 200
        )
        assert (
            client.get("/api/gallery/big.png/download?token=wrong").status_code == 401
        )


def test_query_token_is_matched_per_route_not_by_path_suffix(tmp_path):
    """A resource literally named 'download' must not borrow the query-token
    allowance meant for the /download route - only the five routes marked
    query_token_ok accept ?token=, matched by the actual route, not by
    whether the path happens to end in a magic suffix."""
    from PIL import Image

    workflow_dir = tmp_path / "workflows"
    workflow_dir.mkdir()
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    Image.new("RGB", (64, 64), "red").save(outputs / "big.png")
    manager = JobManager(
        str(outputs),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
    )
    app = create_app(
        workflow_dir=str(workflow_dir),
        output_dir=str(outputs),
        job_manager=manager,
        prompt_dir=str(tmp_path / "prompts"),
        token="s3cr3t",
    )
    with TestClient(app, base_url="http://localhost") as client:
        # a prompt literally named "download" must not inherit the
        # /api/prompts/{name}/download route's query-token allowance
        prompt = {"text": "a red fox at dawn"}
        put = client.put(
            "/api/prompts/download",
            json={"prompt": prompt},
            headers={"Authorization": "Bearer s3cr3t"},
        )
        assert put.status_code == 200
        assert client.get("/api/prompts/download?token=s3cr3t").status_code == 401

        # the real thumbnail route still works with a query token
        assert (
            client.get("/api/gallery/big.png/thumbnail?token=s3cr3t").status_code == 200
        )
        # ...including on HEAD: FastAPI's APIRoute registers GET only (it
        # does not add HEAD), so the request never reaches the handler -
        # depending on the Starlette version that is a 404 (no route matched)
        # or a 405 (path matched, method did not). Either way it is not a
        # 200; the middleware's GET-or-HEAD branch is forward-looking for if
        # that ever changes.
        head = client.head("/api/gallery/big.png/thumbnail?token=s3cr3t")
        assert head.status_code in (404, 405)

        # a state-changing POST route never accepts the query form, even
        # though its path ends in /download
        assert client.post("/api/models/download?token=s3cr3t").status_code == 401


def test_a_non_ascii_token_still_rejects_a_wrong_token_with_401(tmp_path):
    """secrets.compare_digest refuses non-ASCII str; the comparison must
    happen on bytes so an unusual token yields 401, not a 500."""
    workflow_dir = tmp_path / "workflows"
    workflow_dir.mkdir()
    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
    )
    app = create_app(
        workflow_dir=str(workflow_dir),
        output_dir=str(tmp_path / "outputs"),
        job_manager=manager,
        prompt_dir=str(tmp_path / "prompts"),
        token="tokén",
    )
    with TestClient(
        app, base_url="http://localhost", raise_server_exceptions=False
    ) as client:
        response = client.get("/api/health", headers={"Authorization": "Bearer nope"})
        assert response.status_code == 401


def test_job_files_are_reported_relative_to_the_output_dir(server, tmp_path):
    """Workflows under a subfolder write to '<output_dir>/<sub>/'. The job
    page and the MCP media tools build '/outputs/<name>' URLs from what the
    job reports, so files must arrive as output-dir-relative names (with
    forward slashes), never as the worker's absolute paths."""
    outputs = tmp_path / "outputs"
    nested = str(outputs / "flux" / "FluxDev-gen.0.png")
    flat = str(outputs / "sd15-gen.0.png")

    def nested_script(command):
        yield {
            "type": "progress",
            "event": "step_end",
            "step": "gen",
            "index": 0,
            "total_steps": 1,
            "files": [nested, flat],
        }
        yield {
            "type": "success",
            "message": "ok",
            "run_count": 1,
            "manifest": [{"step": "gen", "files": [nested, flat]}],
        }

    with server(nested_script) as client:
        job = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        detail = wait_for_status(client, job["id"], TERMINAL_STATES)
        assert detail["manifest"] == [
            {"step": "gen", "files": ["flux/FluxDev-gen.0.png", "sd15-gen.0.png"]}
        ]
        events = client.get(f"/api/jobs/{job['id']}/event-log").json()
        step_end = next(e for e in events["events"] if e["event"] == "step_end")
        assert step_end["files"] == ["flux/FluxDev-gen.0.png", "sd15-gen.0.png"]


def test_a_job_reports_each_output_files_media_kind(server, tmp_path):
    """The job page renders by kind, so the kind comes from MEDIA_KINDS
    rather than an extension list in the browser."""
    outputs = tmp_path / "outputs"
    files = [str(outputs / name) for name in ("a.bmp", "b.mov", "c.flac", "d.bin")]

    def script(command):
        yield {
            "type": "success",
            "message": "ok",
            "run_count": 1,
            "manifest": [{"step": "gen", "files": files}],
        }

    with server(script) as client:
        job = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        detail = wait_for_status(client, job["id"], TERMINAL_STATES)
        assert detail["output_kinds"] == {
            "a.bmp": "image",
            "b.mov": "video",
            "c.flac": "audio",
            "d.bin": None,
        }


def test_a_step_end_event_carries_its_files_media_kinds(server, tmp_path):
    """A running job's page renders each output as its step ends, before
    the manifest exists, so the event carries the kinds itself."""
    outputs = tmp_path / "outputs"

    def script(command):
        yield {
            "type": "progress",
            "event": "step_end",
            "step": "gen",
            "index": 0,
            "total_steps": 1,
            "files": [str(outputs / "a.png"), str(outputs / "b.flac")],
        }
        yield {"type": "success", "message": "ok", "run_count": 1, "manifest": []}

    with server(script) as client:
        job = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        wait_for_status(client, job["id"], TERMINAL_STATES)
        events = client.get(f"/api/jobs/{job['id']}/event-log").json()["events"]
        step_end = next(e for e in events if e["event"] == "step_end")
        assert step_end["output_kinds"] == {"a.png": "image", "b.flac": "audio"}


def test_a_historical_job_with_no_manifest_reports_no_output_kinds(server, tmp_path):
    """A row recorded before manifests, or by a run that wrote none, stores
    null; the job detail still answers, with nothing to classify."""
    from dw.server.job_history import JobHistory

    class Row:
        id = "old"
        workflow_name = "w"
        catalog_name = None
        status = "succeeded"
        created_at = 1.0
        started_at = 1.0
        finished_at = 2.0
        manifest = None
        warnings = []
        error = None
        events = []
        run_id = None
        run_dir = None
        acknowledged = "none"
        spec = {"workspace": "default"}

    JobHistory(str(tmp_path / "jobs.sqlite")).record(Row())
    with server(success_script) as client:
        detail = client.get("/api/jobs/old")
        assert detail.status_code == 200, detail.text
        assert detail.json()["output_kinds"] == {}


def test_a_historical_job_serves_its_committed_peak(server, tmp_path):
    """#1214: the gate's recorded per-job committed peak reaches job detail."""
    from dw.server.job_history import JobHistory

    class Row:
        id = "peaked"
        workflow_name = "w"
        catalog_name = None
        status = "succeeded"
        created_at = 1.0
        started_at = 1.0
        finished_at = 2.0
        manifest = None
        warnings = []
        error = None
        events = []
        run_id = None
        run_dir = None
        acknowledged = "none"
        spec = {"workspace": "default"}
        host_memory_job_peak_committed_mb = 45324.0

    JobHistory(str(tmp_path / "jobs.sqlite")).record(Row())
    with server(success_script) as client:
        detail = client.get("/api/jobs/peaked")
        assert detail.status_code == 200, detail.text
        assert detail.json()["host_memory_job_peak_committed_mb"] == 45324.0


def test_slim_job_keeps_the_committed_peak():
    from dw_mcp.diagnose import slim_job

    slim = slim_job({"id": "j", "host_memory_job_peak_committed_mb": 1234.5})
    assert slim["host_memory_job_peak_committed_mb"] == 1234.5


def test_output_kinds_tolerates_a_job_with_no_manifest():
    from dw.server.outputs import output_kinds

    assert output_kinds(None) == {}
    assert output_kinds([{"step": "s"}, "not an entry"]) == {}


def test_gallery_thumbnails_are_cacheable(server, tmp_path):
    """The grid re-requests every visible thumbnail on each visit; a
    validator lets the browser skip the decode/resize/encode round-trip
    when the file has not changed, and a rerun that overwrites the file
    changes the validator."""
    from PIL import Image

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        Image.new("RGB", (64, 64), "red").save(outputs / "a.png")

        first = client.get("/api/gallery/a.png/thumbnail")
        assert first.status_code == 200
        etag = first.headers.get("etag")
        assert etag
        # always revalidate: a rerun overwriting the file must show at once
        assert "no-cache" in first.headers.get("cache-control", "")

        again = client.get(
            "/api/gallery/a.png/thumbnail", headers={"If-None-Match": etag}
        )
        assert again.status_code == 304

        Image.new("RGB", (64, 64), "blue").save(outputs / "a.png")
        os.utime(outputs / "a.png", (time.time() + 5, time.time() + 5))
        changed = client.get(
            "/api/gallery/a.png/thumbnail", headers={"If-None-Match": etag}
        )
        assert changed.status_code == 200
        assert changed.headers.get("etag") != etag


class TestInlineJobConfinement:
    """The worker confines an inline job's file_spec to workflow_dir again,
    so what submit accepts must be what the worker accepts."""

    def test_inline_job_without_base_dir_is_accepted_by_the_worker(
        self, server, tmp_path
    ):
        from dw.workflow import workflow_from_snapshot

        with server(success_script) as client:
            job = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
            wait_for_status(client, job["id"], TERMINAL_STATES)
            manager = client.app.state.job_manager
            command = manager.worker_manager.commands[0]

        assert command["workflow_dir"] == str(tmp_path / "workflows")
        # The worker's own load must agree with submit-time validation
        workflow_from_snapshot(
            command["definition"],
            str(tmp_path / "outputs"),
            command["file_spec"],
            command["workflow_dir"],
        )

    def test_inline_job_base_dir_outside_workflow_dir_is_rejected(
        self, server, tmp_path
    ):
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        with server(success_script) as client:
            response = client.post(
                "/api/jobs",
                json={"workflow": valid_workflow(), "base_dir": str(elsewhere)},
            )
        assert response.status_code == 400


def test_saving_reports_how_the_workflow_will_be_matched(server):
    with server(success_script) as client:
        saved = client.put(
            "/api/workflows/clip", json={"workflow": video_workflow("clip")}
        ).json()
        assert saved["shape"] == "shot"
        assert saved["traits"] == ["has-audio"]
        assert saved["summary"] == "One clip from a prompt."
        assert not any("summary" in w for w in saved["warnings"])

        bare = valid_workflow("bare")
        saved = client.put("/api/workflows/bare", json={"workflow": bare}).json()
        assert saved["summary"] == ""
        assert any("summary" in w and "description" in w for w in saved["warnings"])


def test_a_job_remembers_the_catalog_name_it_ran_from(server, tmp_path):
    with server(success_script) as client:
        job = client.post("/api/jobs", json={"workflow_path": "Basic"}).json()
        assert job["workflow"] == "basic"  # the definition's id, as before
        assert job["workflow_name"] == "Basic"  # the catalog name
        wait_for_status(client, job["id"], TERMINAL_STATES)

        # the name is the listing name, whatever spelling the request used
        with_suffix = client.post(
            "/api/jobs", json={"workflow_path": "Basic.json"}
        ).json()
        assert with_suffix["workflow_name"] == "Basic"
        wait_for_status(client, with_suffix["id"], TERMINAL_STATES)

        listed = {j["id"]: j for j in client.get("/api/jobs").json()["jobs"]}
        assert listed[job["id"]]["workflow_name"] == "Basic"

        inline = client.post(
            "/api/jobs", json={"workflow": valid_workflow("inline")}
        ).json()
        assert inline["workflow_name"] is None
        wait_for_status(client, inline["id"], TERMINAL_STATES)

    # history, read back by a fresh manager over the same database
    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
    )
    detail = manager.get(job["id"])
    assert detail["workflow_name"] == "Basic"
    assert manager.get(inline["id"])["workflow_name"] is None


def test_an_old_history_database_gains_the_column(tmp_path):
    import sqlite3

    db = tmp_path / "old.sqlite"
    with sqlite3.connect(db) as connection:
        connection.execute(
            "CREATE TABLE jobs (id TEXT PRIMARY KEY, workflow TEXT, status TEXT, created_at REAL,"
            " started_at REAL, finished_at REAL, arguments TEXT, spec TEXT, manifest TEXT,"
            " warnings TEXT, error TEXT)"
        )
        connection.execute(
            "INSERT INTO jobs (id, workflow, status) VALUES ('old1', 'sd', 'finished')"
        )
    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(db),
    )
    assert manager.get("old1")["workflow_name"] is None


EMPTY_PLAN = {
    "fingerprint": "sha256:0",
    "steps": 0,
    "list_entries": {},
    "cached_steps": None,
    "elided_steps": [],
    "downloads_required": [],
    # The shape estimate() returns for a workflow with no cost block
    "estimate": {
        "minutes": None,
        "basis": "unknown",
        "device": "cpu",
        "measured_on": None,
        "partial": False,
        "unpriced": [],
        "runs": None,
        "cached_minutes": None,
    },
}
# The route adds these to whatever build_plan() returns - the workspace the
# plan (and any cache probe inside it) actually ran against (#184)
PLAN_ROUTE_KEYS = {"workspace"}


class TestValidatePlan:
    """A valid pre-flight answers with the run's plan (#85): what these
    arguments will execute, fingerprinted, priced and with the weights the
    box lacks named. Best effort - the verdict is never the planner's."""

    def test_a_valid_answer_carries_a_plan(self, server, monkeypatch):
        import dw.plan_downloads

        monkeypatch.setattr(
            dw.plan_downloads, "scan_models", lambda cache_dir=None: {"repos": []}
        )
        with server(success_script) as client:
            result = client.post(
                "/api/validate?sizes=false",
                json={"workflow": video_workflow("planned", with_cost=True)},
            ).json()
        assert result["valid"] is True
        plan = result["plan"]
        assert set(plan) == set(EMPTY_PLAN) | PLAN_ROUTE_KEYS
        assert plan["workspace"] == "default"
        # Named, not located: no output_dir under the server's home
        # (GHSA-9wg7-95xv-qqcr)
        assert "output_dir" not in plan
        assert plan["steps"] == 1
        assert plan["estimate"]["basis"] in {"catalog", "other_device"}
        assert plan["estimate"]["minutes"] == 2.0
        assert plan["downloads_required"] == [
            {"repo": "m", "gb": None, "gated": None, "access_blocked": None}
        ]

    def test_a_blocked_gate_surfaces_as_a_warning(self, server, monkeypatch):
        """#186: a repo this box's token cannot access is a 403 partway into
        a run unless the pre-flight says so first."""
        import httpx
        import dw.plan_downloads
        from huggingface_hub.utils import GatedRepoError

        monkeypatch.setattr(
            dw.plan_downloads, "scan_models", lambda cache_dir=None: {"repos": []}
        )

        response = httpx.Response(403, request=httpx.Request("GET", "https://hf.co/x"))

        def boom(*a, **k):
            raise GatedRepoError("no access", response=response)

        monkeypatch.setattr(dw.plan_downloads, "model_info", boom)
        with server(success_script) as client:
            result = client.post(
                "/api/validate",
                json={"workflow": video_workflow("gated", with_cost=True)},
            ).json()
        assert result["plan"]["downloads_required"] == [
            {"repo": "m", "gb": None, "gated": True, "access_blocked": True}
        ]
        gate_warnings = [w for w in result["warnings"] if "huggingface.co/m" in w]
        assert len(gate_warnings) == 1

    def test_a_model_the_hub_does_not_have_fails_validation(self, server, monkeypatch):
        """A misspelled model_name (surface-normals named a repo that never
        existed) failed mid-run after validate_workflow had passed."""
        import httpx
        import dw.plan_downloads
        from huggingface_hub.utils import RepositoryNotFoundError

        monkeypatch.setattr(
            dw.plan_downloads, "scan_models", lambda cache_dir=None: {"repos": []}
        )
        response = httpx.Response(401, request=httpx.Request("GET", "https://hf.co/x"))

        def boom(*a, **k):
            raise RepositoryNotFoundError("no such repo", response=response)

        monkeypatch.setattr(dw.plan_downloads, "model_info", boom)
        with server(success_script) as client:
            result = client.post(
                "/api/validate",
                json={"workflow": video_workflow("missing", with_cost=True)},
            ).json()
        assert result["valid"] is False
        assert result["plan"]["downloads_required"][0]["not_found"] is True
        assert [e["path"] for e in result["errors"]] == [
            "steps[0].pipeline.from_pretrained_arguments.model_name"
        ]
        assert "'m'" in result["error"]

    def test_the_estimate_quotes_this_box_s_own_history(self, server, monkeypatch):
        """#154: `basis: unknown` has to mean nobody has a number. A stored
        workflow this server has finished eleven times is priced from those
        runs, and the aggregate is asked with the caller's arguments."""
        import dw.plan_downloads

        monkeypatch.setattr(
            dw.plan_downloads, "scan_models", lambda cache_dir=None: {"repos": []}
        )
        from dw import get_device, get_device_type

        serving = get_device_type(get_device())
        asked = []

        class History:
            def observed(
                self, name, definition, arguments=None, *, workspace=None, card=None
            ):
                asked.append((name, arguments))
                return {
                    "device": serving,
                    "name": "RTX 3090",
                    "runs": 11,
                    "cold_minutes": 8.04,
                    "cold_runs": 11,
                }

        with server(success_script) as client:
            client.app.state.observed_costs = History()
            result = client.post(
                "/api/validate?sizes=false",
                json={"workflow_path": "Basic", "arguments": {"prompt": "x"}},
            ).json()
            card = client.app.state.job_manager.slots[0]
            priced_for = card.label() or card.ordinal()

        assert result["plan"]["estimate"] == {
            "minutes": 8.0,
            "basis": "observed",
            "device": serving,
            "measured_on": "RTX 3090",
            "partial": False,
            "unpriced": [],
            "runs": 11,
            "cached_minutes": 8.0,
            "priced_for": priced_for,
        }
        assert asked == [("Basic", {"prompt": "x"})]

    def test_an_inline_workflow_has_no_history_to_quote(self, server, monkeypatch):
        """It has no catalog name, so nothing joins it to a job row."""
        import dw.plan_downloads

        monkeypatch.setattr(
            dw.plan_downloads, "scan_models", lambda cache_dir=None: {"repos": []}
        )

        class History:
            def observed(
                self, name, definition, arguments=None, *, workspace=None, card=None
            ):
                raise AssertionError("an inline definition has no history")

        with server(success_script) as client:
            client.app.state.observed_costs = History()
            result = client.post(
                "/api/validate?sizes=false",
                json={"workflow": video_workflow("planned", with_cost=True)},
            ).json()

        assert result["plan"]["estimate"]["basis"] in {"catalog", "other_device"}

    def test_an_invalid_answer_carries_no_plan(self, server):
        with server(success_script) as client:
            result = client.post(
                "/api/validate", json={"workflow": {"id": "broken", "steps": "no"}}
            ).json()
        assert result["valid"] is False
        assert "plan" not in result

    def test_a_planner_failure_is_a_null_plan_not_a_verdict(self, server, monkeypatch):
        from dw.server import admission_plan

        def boom(*a, **k):
            raise RuntimeError("planner broke")

        monkeypatch.setattr(admission_plan, "build_plan", boom)
        with server(success_script) as client:
            result = client.post(
                "/api/validate", json={"workflow": valid_workflow("v")}
            ).json()
        assert result["valid"] is True
        assert result["plan"] is None

    def test_sizes_reaches_the_planner(self, server, monkeypatch):
        from dw.server import admission_plan

        seen = []

        def spy(candidate, arguments, **kwargs):
            seen.append(kwargs["lookup_sizes"])
            return dict(EMPTY_PLAN)

        monkeypatch.setattr(admission_plan, "build_plan", spy)
        with server(success_script) as client:
            client.post("/api/validate", json={"workflow": valid_workflow("v")})
            client.post(
                "/api/validate?sizes=false", json={"workflow": valid_workflow("v")}
            )
        assert seen == [True, False]

    def test_cached_steps_comes_from_the_worker(self, server, monkeypatch):
        import dw.plan_downloads

        monkeypatch.setattr(
            dw.plan_downloads, "scan_models", lambda cache_dir=None: {"repos": []}
        )
        with server(success_script) as client:
            manager = client.app.state.job_manager
            manager.worker_manager.ensure_worker()
            manager.worker_manager.cached_steps = ["gen"]
            seeded = valid_workflow("seeded")
            seeded["seed"] = 7
            result = client.post(
                "/api/validate?sizes=false",
                json={"workflow": seeded, "arguments": {"prompt": "x"}},
            ).json()
        assert result["plan"]["cached_steps"] == 1
        probe = [
            c for c in manager.worker_manager.commands if c["type"] == "probe_cache"
        ]
        assert len(probe) == 1
        assert probe[0]["arguments"] == {"prompt": "x"}
        assert probe[0]["definition"] == seeded
        assert probe[0]["source"] == "inline"
        assert probe[0]["output_dir"] == manager.output_dir

    def test_an_unseeded_workflow_does_not_probe(self, server, monkeypatch):
        import dw.plan_downloads

        monkeypatch.setattr(
            dw.plan_downloads, "scan_models", lambda cache_dir=None: {"repos": []}
        )
        with server(success_script) as client:
            manager = client.app.state.job_manager
            manager.worker_manager.ensure_worker()
            result = client.post(
                "/api/validate?sizes=false", json={"workflow": valid_workflow("v")}
            ).json()
        assert result["plan"]["cached_steps"] == 0
        assert all(c["type"] != "probe_cache" for c in manager.worker_manager.commands)

    def test_the_plan_sees_the_callers_arguments(self, server, monkeypatch):
        import dw.plan_downloads

        monkeypatch.setattr(
            dw.plan_downloads, "scan_models", lambda cache_dir=None: {"repos": []}
        )
        with server(success_script) as client:
            body = {"workflow": valid_workflow("v")}
            one = client.post("/api/validate?sizes=false", json=body).json()["plan"]
            body["arguments"] = {"prompt": "something else"}
            two = client.post("/api/validate?sizes=false", json=body).json()["plan"]
        assert one["fingerprint"] != two["fingerprint"]


PROBE = {
    "definition": {"id": "x", "steps": []},
    "file_spec": "/w/x.json",
    "source": "path",
    "arguments": {},
    "output_dir": "/tmp",
}


class TestProbeCache:
    def test_asks_the_worker_and_returns_its_answer(self, server):
        with server(success_script) as client:
            manager = client.app.state.job_manager
            manager.worker_manager.ensure_worker()
            manager.worker_manager.cached_steps = ["gen"]
            assert manager.probe_cache(PROBE) == ["gen"]
            sent = manager.worker_manager.commands[-1]
            assert sent["type"] == "probe_cache"
            assert sent["file_spec"] == "/w/x.json"

    def test_no_worker_means_an_empty_cache(self, server):
        with server(success_script) as client:
            manager = client.app.state.job_manager
            assert manager.worker_manager.worker_active is False
            assert manager.probe_cache(PROBE) == []
            assert manager.worker_manager.commands == []

    def test_a_running_job_means_unknown(self, server):
        with server(hanging_script) as client:
            response = client.post("/api/jobs", json={"workflow": valid_workflow()})
            job_id = response.json()["id"]
            wait_for_status(client, job_id, ("running",))
            manager = client.app.state.job_manager
            assert manager.probe_cache(PROBE) is None
            client.post(f"/api/jobs/{job_id}/cancel")

    def test_a_late_reply_is_not_attributed_to_the_next_probe(self, server):
        """A probe that timed out still answers eventually; the next probe
        must not read that stale hit list as its own."""
        with server(success_script) as client:
            manager = client.app.state.job_manager
            worker = manager.worker_manager
            worker.ensure_worker()
            held = []
            real_send = worker.send_command

            def hold_then_answer(command):
                # The first probe never answers in time; its reply lands
                # just before the second probe is sent
                if command["type"] == "probe_cache" and not held:
                    held.append(command)
                    return None
                if held:
                    late = held.pop()
                    worker._results.put(
                        {
                            "type": "probe_cache",
                            "request_id": late["request_id"],
                            "cached": ["stale"],
                        }
                    )
                worker.cached_steps = ["fresh"]
                return real_send(command)

            worker.send_command = hold_then_answer
            assert manager.probe_cache(PROBE, timeout=0.05) is None
            assert manager.probe_cache(PROBE) == ["fresh"]

    def test_an_unanswered_probe_is_unknown(self, server):
        with server(success_script) as client:
            manager = client.app.state.job_manager
            manager.worker_manager.ensure_worker()
            manager.worker_manager.send_command = lambda command: None
            assert manager.probe_cache(PROBE, timeout=0.05) is None


class TestAcknowledgementRecord:
    """Every job says which form of cost acknowledgement queued it (#85), so
    'was this run consented to at its actual size' is answerable later."""

    def test_a_submit_records_none_by_default(self, server):
        with server(success_script) as client:
            manager = client.app.state.job_manager
            job = manager.submit(
                admitted=admitted_for(manager, valid_workflow()),
                workflow=valid_workflow(),
                arguments={},
            )
            assert job.acknowledged == "none"
            assert manager.describe(job)["acknowledged"] == "none"
            assert manager.describe(job)["acknowledged_cost"] is None

    def test_a_bound_submit_records_the_object(self, server):
        with server(success_script) as client:
            manager = client.app.state.job_manager
            bound = {"fingerprint": "sha256:abc", "minutes": 3.0, "downloads": []}
            job = manager.submit(
                admitted=admitted_for(manager, valid_workflow()),
                workflow=valid_workflow(),
                arguments={},
                acknowledged="bound",
                acknowledged_cost=bound,
            )
            detail = manager.describe(job)
            assert detail["acknowledged"] == "bound"
            assert detail["acknowledged_cost"] == bound
            assert job.summary()["acknowledged"] == "bound"

    def test_history_keeps_the_form_and_the_object(self, server):
        with server(success_script) as client:
            manager = client.app.state.job_manager
            bound = {
                "fingerprint": "sha256:abc",
                "minutes": 3.0,
                "downloads": ["org/x"],
            }
            job = manager.submit(
                admitted=admitted_for(manager, valid_workflow()),
                workflow=valid_workflow(),
                arguments={},
                acknowledged="bound",
                acknowledged_cost=bound,
            )
            wait_for_status(client, job.id, TERMINAL_STATES)
            row = manager.history.get(job.id)
            assert row["acknowledged"] == "bound"
            assert row["acknowledged_cost"] == bound
            assert row["spec"]["acknowledged_cost"] == bound
            listed = [
                s for s in manager.history.recent_summaries() if s["id"] == job.id
            ]
            assert listed[0]["acknowledged"] == "bound"

    def test_a_database_without_the_column_is_migrated(self, tmp_path):
        import sqlite3

        from dw.server.job_history import JobHistory

        path = tmp_path / "old.sqlite"
        with sqlite3.connect(path) as connection:
            connection.execute(
                "CREATE TABLE jobs (id TEXT PRIMARY KEY, workflow TEXT, status TEXT,"
                " created_at REAL, started_at REAL, finished_at REAL, arguments TEXT,"
                " spec TEXT, manifest TEXT, warnings TEXT, error TEXT)"
            )
            connection.execute(
                "INSERT INTO jobs (id, workflow, status, created_at, spec) VALUES"
                " ('old1', 'w', 'succeeded', 1.0, '{}')"
            )
        history = JobHistory(str(path))
        assert history.get("old1")["acknowledged"] == "none"
        assert history.get("old1")["acknowledged_cost"] is None

    def test_a_rerun_carries_the_original_object_for_the_record(self, server):
        with server(success_script) as client:
            manager = client.app.state.job_manager
            bound = {"fingerprint": "sha256:abc", "minutes": 3.0, "downloads": []}
            job = manager.submit(
                admitted=admitted_for(manager, valid_workflow()),
                workflow=valid_workflow(),
                arguments={},
                acknowledged="bound",
                acknowledged_cost=bound,
            )
            wait_for_status(client, job.id, TERMINAL_STATES)
            rerun = manager.rerun(
                job.id, admitted=admitted_for(manager, valid_workflow())
            )
            assert rerun.acknowledged == "none"
            assert rerun.spec["acknowledged_cost"] == bound


def plan_for(client, workflow, arguments=None):
    body = {"workflow": workflow}
    if arguments:
        body["arguments"] = arguments
    answer = client.post("/api/validate?sizes=false", json=body).json()
    assert answer["valid"], answer
    return answer["plan"]


def bound(plan):
    return {
        "fingerprint": plan["fingerprint"],
        "minutes": plan["estimate"]["minutes"],
        "downloads": [d["repo"] for d in plan["downloads_required"] if d["repo"]],
    }


@pytest.fixture
def no_hub(monkeypatch):
    import dw.plan_downloads

    monkeypatch.setattr(
        dw.plan_downloads, "scan_models", lambda cache_dir=None: {"repos": []}
    )


def list_workflow(job_id="listed"):
    return {
        "id": job_id,
        "seed": "variable:seed",
        "variables": {"seed": 1, "shots": [{"name": "a", "prompt": "a"}]},
        "steps": [
            {
                "name": "shot",
                "for_each": "variable:shots",
                "pipeline": {
                    "configuration": {"component_type": "{Fake}", "no_generator": True},
                    "from_pretrained_arguments": {"model_name": "m"},
                    "arguments": {"prompt": "item:prompt"},
                },
            }
        ],
    }


class TestBoundAcknowledgement:
    """A bound acknowledgement is checked against the run's current plan
    before anything is queued (#85); true and absent are untouched."""

    def test_a_matching_fingerprint_queues(self, server, no_hub):
        with server(success_script) as client:
            plan = plan_for(client, list_workflow())
            response = client.post(
                "/api/jobs",
                json={"workflow": list_workflow(), "acknowledged_cost": bound(plan)},
            )
            assert response.status_code == 201, response.json()
            assert response.json()["acknowledged"] == "bound"
            assert response.json()["acknowledged_cost"] == bound(plan)

    def test_a_longer_list_than_acknowledged_is_refused(self, server, no_hub):
        with server(success_script) as client:
            plan = plan_for(client, list_workflow())
            longer = {"shots": [{"name": n, "prompt": n} for n in "abc"]}
            response = client.post(
                "/api/jobs",
                json={
                    "workflow": list_workflow(),
                    "arguments": longer,
                    "acknowledged_cost": bound(plan),
                },
            )
            assert response.status_code == 409
            detail = response.json()["detail"]
            assert detail["reason"] == "fingerprint"
            assert detail["acknowledged"]["fingerprint"] == plan["fingerprint"]
            assert detail["plan"]["list_entries"] == {"shots": 3}
            assert detail["plan"]["fingerprint"] != plan["fingerprint"]
            assert "differ" in detail["message"]
            assert client.app.state.job_manager.worker_manager.commands == []

    def test_a_null_download_entry_is_tolerated(self, server, no_hub):
        """A from_single_file URL sits in downloads_required with repo null;
        an acknowledgement copied from the plan verbatim carries that null
        and must not be a 422."""
        with server(success_script) as client:
            plan = plan_for(client, list_workflow())
            acknowledgement = {
                **bound(plan),
                "downloads": [None, *bound(plan)["downloads"]],
            }
            response = client.post(
                "/api/jobs",
                json={
                    "workflow": list_workflow(),
                    "acknowledged_cost": acknowledgement,
                },
            )
            assert response.status_code == 201, response.json()

    def test_the_409_carries_a_ready_acknowledgement(self, server, no_hub):
        """The refusal says exactly what to resend, so a client re-quotes
        and resubmits without rebuilding the body from the plan."""
        with server(success_script) as client:
            plan = plan_for(client, list_workflow())
            longer = {"shots": [{"name": n, "prompt": n} for n in "abc"]}
            request = {"workflow": list_workflow(), "arguments": longer}
            refused = client.post(
                "/api/jobs", json={**request, "acknowledged_cost": bound(plan)}
            )
            assert refused.status_code == 409
            acknowledge = refused.json()["detail"]["acknowledge"]
            resent = client.post(
                "/api/jobs", json={**request, "acknowledged_cost": acknowledge}
            )
            assert resent.status_code == 201, resent.json()

    def test_a_new_seed_is_the_same_work(self, server, no_hub):
        with server(success_script) as client:
            plan = plan_for(client, list_workflow())
            response = client.post(
                "/api/jobs",
                json={
                    "workflow": list_workflow(),
                    "arguments": {"seed": 99},
                    "acknowledged_cost": bound(plan),
                },
            )
            assert response.status_code == 201

    def test_a_download_not_acknowledged_is_refused(self, server, no_hub):
        with server(success_script) as client:
            plan = plan_for(client, list_workflow())
            acknowledgement = bound(plan)
            acknowledgement["downloads"] = []  # the caller left the repo out
            response = client.post(
                "/api/jobs",
                json={
                    "workflow": list_workflow(),
                    "acknowledged_cost": acknowledgement,
                },
            )
            assert response.status_code == 409
            detail = response.json()["detail"]
            assert detail["reason"] == "downloads"
            assert "m" in detail["message"]

    def test_a_download_that_vanished_is_not_a_refusal(
        self, server, no_hub, monkeypatch
    ):
        with server(success_script) as client:
            plan = plan_for(client, list_workflow())
            assert bound(plan)["downloads"] == ["m"]
            import dw.plan_downloads

            monkeypatch.setattr(
                dw.plan_downloads,
                "scan_models",
                lambda cache_dir=None: {"repos": [{"repo_id": "m"}]},
            )
            response = client.post(
                "/api/jobs",
                json={"workflow": list_workflow(), "acknowledged_cost": bound(plan)},
            )
            assert response.status_code == 201

    def test_an_unplannable_run_is_refused_not_passed(
        self, server, no_hub, monkeypatch
    ):
        from dw.server import admission_plan

        with server(success_script) as client:
            plan = plan_for(client, list_workflow())

            def boom(*a, **k):
                raise RuntimeError("no plan")

            monkeypatch.setattr(admission_plan, "build_plan", boom)
            response = client.post(
                "/api/jobs",
                json={"workflow": list_workflow(), "acknowledged_cost": bound(plan)},
            )
            assert response.status_code == 409
            assert response.json()["detail"]["reason"] == "unplannable"
            assert response.json()["detail"]["plan"] is None

    def test_the_409_quotes_the_observed_estimate_validate_does(
        self, server, no_hub, monkeypatch
    ):
        """#1038: the rebind a 409 offers carries the same observed figure
        a re-validate of the same run quotes, not `basis: unknown`."""
        import dw.plan_downloads
        from dw import get_device, get_device_type

        monkeypatch.setattr(
            dw.plan_downloads, "scan_models", lambda cache_dir=None: {"repos": []}
        )
        serving = get_device_type(get_device())

        class History:
            def observed(
                self, name, definition, arguments=None, *, workspace=None, card=None
            ):
                return {
                    "device": serving,
                    "name": "RTX 3090",
                    "runs": 11,
                    "cold_minutes": 8.04,
                    "cold_runs": 11,
                }

        with server(success_script) as client:
            client.app.state.observed_costs = History()
            body = {"workflow_path": "Basic", "arguments": {"prompt": "x"}}
            validated = client.post("/api/validate?sizes=false", json=body).json()
            response = client.post(
                "/api/jobs",
                json={
                    **body,
                    "acknowledged_cost": {
                        "fingerprint": "sha256:stale",
                        "minutes": 1,
                        "downloads": [],
                    },
                },
            )
        assert response.status_code == 409
        detail = response.json()["detail"]
        assert detail["reason"] == "fingerprint"
        assert detail["plan"]["estimate"]["basis"] == "observed"
        assert detail["acknowledge"]["minutes"] == 8.0
        assert detail["acknowledge"] == bound(validated["plan"])

    def test_true_and_absent_queue_without_planning(self, server, no_hub, monkeypatch):
        from dw.server import admission_plan

        def boom(*a, **k):
            raise AssertionError("the boolean path must not plan")

        monkeypatch.setattr(admission_plan, "build_plan", boom)
        with server(success_script) as client:
            plain = client.post("/api/jobs", json={"workflow": valid_workflow("p")})
            flagged = client.post(
                "/api/jobs",
                json={"workflow": valid_workflow("f"), "acknowledged_cost": True},
            )
            off = client.post(
                "/api/jobs",
                json={"workflow": valid_workflow("o"), "acknowledged_cost": False},
            )
        assert plain.json()["acknowledged"] == "none"
        assert flagged.json()["acknowledged"] == "boolean"
        assert off.json()["acknowledged"] == "none"

    def test_a_bad_argument_is_still_a_400_under_a_bound_acknowledgement(
        self, server, no_hub
    ):
        """The argument and schema checks come first, as they do on the
        boolean path - a typo in an argument name is the caller's 400, not
        a 409 telling them to acknowledge with true and try again."""
        with server(success_script) as client:
            plan = plan_for(client, list_workflow())
            response = client.post(
                "/api/jobs",
                json={
                    "workflow": list_workflow(),
                    "arguments": {"shotz": []},
                    "acknowledged_cost": bound(plan),
                },
            )
            assert response.status_code == 400
            assert "shotz" in response.json()["detail"]

    def test_an_invalid_workflow_is_still_a_400_under_a_bound_acknowledgement(
        self, server, no_hub
    ):
        with server(success_script) as client:
            broken = {"id": "broken", "steps": "no"}
            response = client.post(
                "/api/jobs",
                json={
                    "workflow": broken,
                    "acknowledged_cost": {"fingerprint": "sha256:0", "downloads": []},
                },
            )
            assert response.status_code == 400

    def test_a_bound_form_without_a_fingerprint_is_a_422(self, server):
        with server(success_script) as client:
            response = client.post(
                "/api/jobs",
                json={
                    "workflow": valid_workflow(),
                    "acknowledged_cost": {"minutes": 3},
                },
            )
            assert response.status_code == 422

    def test_a_stored_prompt_edited_after_validation_is_refused(
        self, server, no_hub, tmp_path
    ):
        (tmp_path / "prompts" / "p.json").write_text(json.dumps({"text": "before"}))
        workflow = valid_workflow("prompted")
        workflow["variables"]["prompt"] = "prompt:p"
        with server(success_script) as client:
            plan = plan_for(client, workflow)
            (tmp_path / "prompts" / "p.json").write_text(json.dumps({"text": "after"}))
            response = client.post(
                "/api/jobs",
                json={"workflow": workflow, "acknowledged_cost": bound(plan)},
            )
            assert response.status_code == 409
            assert response.json()["detail"]["reason"] == "fingerprint"


def overridable_workflow(seeded=False):
    workflow = valid_workflow("overridable")
    workflow["variables"]["num_images_per_prompt"] = 1
    workflow["steps"][0]["pipeline"]["arguments"]["num_images_per_prompt"] = (
        "variable:num_images_per_prompt"
    )
    if seeded:
        workflow["seed"] = "variable:seed"
        workflow["variables"]["seed"] = 1
    return workflow


def test_rerun_overrides_merge_onto_the_stored_arguments(server, no_hub):
    with server(success_script) as client:
        first = client.post(
            "/api/jobs",
            json={
                "workflow": overridable_workflow(),
                "arguments": {"prompt": "a", "num_images_per_prompt": 1},
            },
        ).json()
        wait_for_status(client, first["id"], TERMINAL_STATES)
        response = client.post(
            f"/api/jobs/{first['id']}/rerun",
            json={"arguments": {"num_images_per_prompt": 2}},
        )
        assert response.status_code == 201, response.json()
        body = response.json()
        assert body["arguments"]["num_images_per_prompt"] == 2
        assert body["arguments"]["prompt"] == "a"
        assert body["overrides"] == {"num_images_per_prompt": 2}
        assert "overrides" not in client.get(f"/api/jobs/{first['id']}").json()


def test_rerun_override_of_an_undeclared_variable_is_refused(server, no_hub):
    with server(success_script) as client:
        first = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        wait_for_status(client, first["id"], TERMINAL_STATES)
        response = client.post(
            f"/api/jobs/{first['id']}/rerun", json={"arguments": {"nope": 1}}
        )
        assert response.status_code == 400
        assert "Unknown variable 'nope'" in response.json()["detail"]


def test_rerun_override_of_the_seed_with_new_seed_is_refused(server, no_hub):
    with server(success_script) as client:
        first = client.post(
            "/api/jobs", json={"workflow": overridable_workflow(seeded=True)}
        ).json()
        wait_for_status(client, first["id"], TERMINAL_STATES)
        response = client.post(
            f"/api/jobs/{first['id']}/rerun",
            json={"new_seed": True, "arguments": {"seed": 7}},
        )
        assert response.status_code == 400
        detail = response.json()["detail"]
        assert detail == (
            "'new_seed' and an override of the seed variable 'seed' "
            "cannot both be given"
        )


def drawn_seed_workflow():
    """A template that draws its seed: `variable:seed` with a null default."""
    workflow = overridable_workflow(seeded=True)
    workflow["variables"]["seed"] = None
    return workflow


def realizing_script(output_dir, seed):
    """A worker that reports a run directory holding a realized workflow
    whose seed is pinned to `seed`, the way Workflow.run writes it."""

    def script(command):
        relative = (
            f"drawn/{len(os.listdir(output_dir)) if os.path.isdir(output_dir) else 0}"
        )
        run_dir = os.path.join(output_dir, *relative.split("/"))
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "workflow.json"), "w") as handle:
            json.dump({**command.get("workflow", {}), "seed": seed}, handle)
        yield {
            "type": "progress",
            "event": "run_start",
            "run_id": relative,
            "identity": "drawn",
            "run_dir": relative,
            "version": 1,
        }
        yield {"type": "success", "message": "ok", "run_count": 1, "manifest": []}

    return script


def test_a_null_seed_override_draws_fresh_instead_of_keeping_the_parent_s(
    server, no_hub, tmp_path
):
    with server(realizing_script(str(tmp_path / "outputs"), 424242)) as client:
        first = client.post(
            "/api/jobs",
            json={"workflow": drawn_seed_workflow(), "arguments": {"prompt": "a"}},
        ).json()
        wait_for_status(client, first["id"], TERMINAL_STATES)
        response = client.post(
            f"/api/jobs/{first['id']}/rerun", json={"arguments": {"seed": None}}
        )
        assert response.status_code == 201, response.json()
        assert response.json()["arguments"].get("seed") is None


def test_a_rerun_with_overrides_keeps_the_parent_s_drawn_seed(server, no_hub, tmp_path):
    with server(realizing_script(str(tmp_path / "outputs"), 424242)) as client:
        first = client.post(
            "/api/jobs",
            json={"workflow": drawn_seed_workflow(), "arguments": {"prompt": "a"}},
        ).json()
        wait_for_status(client, first["id"], TERMINAL_STATES)
        assert "seed" not in first["arguments"]
        response = client.post(
            f"/api/jobs/{first['id']}/rerun",
            json={"arguments": {"num_images_per_prompt": 2}},
        )
        assert response.status_code == 201, response.json()
        body = response.json()
        assert body["arguments"]["seed"] == 424242
        assert body["arguments"]["num_images_per_prompt"] == 2
        assert not any("rerun_seed_unknown" in w for w in body["warnings"])


def test_a_rerun_with_overrides_and_new_seed_draws_a_different_seed(
    server, no_hub, tmp_path
):
    with server(realizing_script(str(tmp_path / "outputs"), 424242)) as client:
        first = client.post(
            "/api/jobs", json={"workflow": drawn_seed_workflow()}
        ).json()
        wait_for_status(client, first["id"], TERMINAL_STATES)
        response = client.post(
            f"/api/jobs/{first['id']}/rerun",
            json={"new_seed": True, "arguments": {"num_images_per_prompt": 2}},
        )
        assert response.status_code == 201, response.json()
        seed = response.json()["arguments"]["seed"]
        assert isinstance(seed, int) and seed != 424242


def test_a_rerun_with_overrides_leaves_an_explicit_seed_alone(server, no_hub, tmp_path):
    with server(realizing_script(str(tmp_path / "outputs"), 424242)) as client:
        first = client.post(
            "/api/jobs",
            json={"workflow": drawn_seed_workflow(), "arguments": {"seed": 5}},
        ).json()
        wait_for_status(client, first["id"], TERMINAL_STATES)
        response = client.post(
            f"/api/jobs/{first['id']}/rerun",
            json={"arguments": {"num_images_per_prompt": 2}},
        )
        assert response.status_code == 201, response.json()
        assert response.json()["arguments"]["seed"] == 5


def test_a_rerun_with_overrides_says_so_when_the_drawn_seed_is_unknown(server, no_hub):
    # success_script reports no run directory, so no realized workflow
    with server(success_script) as client:
        first = client.post(
            "/api/jobs", json={"workflow": drawn_seed_workflow()}
        ).json()
        wait_for_status(client, first["id"], TERMINAL_STATES)
        response = client.post(
            f"/api/jobs/{first['id']}/rerun",
            json={"arguments": {"num_images_per_prompt": 2}},
        )
        assert response.status_code == 201, response.json()
        body = response.json()
        assert "seed" not in body["arguments"]
        unknown = [w for w in body["warnings"] if "rerun_seed_unknown" in w]
        assert len(unknown) == 1 and "fresh seed" in unknown[0]


class TestBoundRerun:
    def test_a_rerun_with_the_original_plan_queues_even_with_a_new_seed(
        self, server, no_hub
    ):
        with server(success_script) as client:
            plan = plan_for(client, list_workflow())
            first = client.post(
                "/api/jobs",
                json={"workflow": list_workflow(), "acknowledged_cost": bound(plan)},
            ).json()
            wait_for_status(client, first["id"], TERMINAL_STATES)
            response = client.post(
                f"/api/jobs/{first['id']}/rerun",
                json={"new_seed": True, "acknowledged_cost": bound(plan)},
            )
            assert response.status_code == 201
            assert response.json()["acknowledged"] == "bound"

    def test_a_rerun_bound_to_a_stale_plan_is_refused(self, server, no_hub):
        with server(success_script) as client:
            first = client.post("/api/jobs", json={"workflow": list_workflow()}).json()
            wait_for_status(client, first["id"], TERMINAL_STATES)
            other = plan_for(client, valid_workflow("other"))
            response = client.post(
                f"/api/jobs/{first['id']}/rerun",
                json={"acknowledged_cost": bound(other)},
            )
            assert response.status_code == 409
            assert response.json()["detail"]["reason"] == "fingerprint"

    def test_overrides_that_change_the_plan_refuse_the_original_acknowledgement(
        self, server, no_hub
    ):
        changed = {
            "shots": [{"name": "a", "prompt": "a"}, {"name": "b", "prompt": "b"}]
        }
        with server(success_script) as client:
            plan = plan_for(client, list_workflow())
            first = client.post(
                "/api/jobs",
                json={"workflow": list_workflow(), "acknowledged_cost": bound(plan)},
            ).json()
            wait_for_status(client, first["id"], TERMINAL_STATES)
            response = client.post(
                f"/api/jobs/{first['id']}/rerun",
                json={"arguments": changed, "acknowledged_cost": bound(plan)},
            )
            assert response.status_code == 409
            assert response.json()["detail"]["reason"] == "fingerprint"

    def test_an_acknowledgement_of_the_merged_arguments_queues(self, server, no_hub):
        changed = {
            "shots": [{"name": "a", "prompt": "a"}, {"name": "b", "prompt": "b"}]
        }
        with server(success_script) as client:
            first = client.post("/api/jobs", json={"workflow": list_workflow()}).json()
            wait_for_status(client, first["id"], TERMINAL_STATES)
            merged = plan_for(client, list_workflow(), changed)
            response = client.post(
                f"/api/jobs/{first['id']}/rerun",
                json={"arguments": changed, "acknowledged_cost": bound(merged)},
            )
            assert response.status_code == 201, response.json()
            assert response.json()["acknowledged"] == "bound"

    def test_a_rerun_with_true_is_unchanged(self, server, no_hub):
        with server(success_script) as client:
            first = client.post("/api/jobs", json={"workflow": list_workflow()}).json()
            wait_for_status(client, first["id"], TERMINAL_STATES)
            response = client.post(
                f"/api/jobs/{first['id']}/rerun", json={"acknowledged_cost": True}
            )
            assert response.status_code == 201
            assert response.json()["acknowledged"] == "boolean"

    def test_an_unknown_job_is_still_404(self, server):
        with server(success_script) as client:
            response = client.post(
                "/api/jobs/nope/rerun",
                json={"acknowledged_cost": {"fingerprint": "sha256:0"}},
            )
            assert response.status_code == 404


def test_gallery_metadata_reads_an_asset_reference(asset_server, tmp_path):
    """#127: an input asset's duration, fps, sample rate and channel count
    were unreadable over the API - the one tool that reports them resolved
    its name against the outputs root only, so the numbers that decide
    whether a call will work were obtainable for a file the caller had
    already generated and not for one it was about to consume. Reading them
    took a job that copied the asset into outputs."""
    from PIL import Image
    from tests.test_media_info import write_mp4, write_wav

    with asset_server(success_script) as client:
        assets = tmp_path / "assets"
        (assets / "uploads" / "qa-cast").mkdir(parents=True)
        write_wav(assets / "uploads" / "qa-cast" / "room-bed.wav", seconds=3.3)
        write_mp4(assets / "shot.mp4", frames=12, fps=6)
        Image.new("RGB", (4, 4)).save(assets / "still.png")

        # percent-encoded exactly as the MCP client sends it (api_path
        # quotes every segment, slashes included), which is the form the
        # tester's calls arrive in
        bed = client.get(
            "/api/gallery/asset%3Auploads%2Fqa-cast%2Froom-bed.wav/metadata"
        ).json()
        assert bed["source"] == "asset"
        assert bed["name"] == "asset:uploads/qa-cast/room-bed.wav"
        assert bed["media"]["kind"] == "audio"
        assert bed["media"]["duration_seconds"] == pytest.approx(3.3, abs=0.02)
        # an asset was not produced by a job of this server's, and saying so
        # is honest rather than an error
        assert bed["job"] is None

        shot = client.get("/api/gallery/asset:shot.mp4/metadata").json()
        assert shot["media"]["frame_count"] == 12
        assert shot["media"]["fps"] == pytest.approx(6.0, abs=0.01)

        # an image asset carries no media block, the same as an image output
        still = client.get("/api/gallery/asset:still.png/metadata").json()
        assert still["source"] == "asset"
        assert still["media"] == {
            "kind": "image",
            "width": 4,
            "height": 4,
            "mode": "RGB",
        }

        # and an output is unchanged - it still says where it came from
        write_wav(tmp_path / "outputs" / "score-gen.0-0.0.wav", seconds=1.0)
        output = client.get("/api/gallery/score-gen.0-0.0.wav/metadata").json()
        assert output["source"] == "output"
        assert output["media"]["duration_seconds"] == pytest.approx(1.0, abs=0.02)


def test_gallery_metadata_takes_an_envelope_of_an_asset(asset_server, tmp_path):
    with asset_server(success_script) as client:
        from tests.test_media_info import write_wav

        write_wav(tmp_path / "assets" / "bed.wav", seconds=3.0)

        body = client.get(
            "/api/gallery/asset:bed.wav/metadata", params={"envelope": "true"}
        ).json()
        assert len(body["media"]["envelope"]["rms_dbfs"]) == 3


def test_gallery_metadata_refuses_an_asset_that_escapes_the_library(
    asset_server, tmp_path
):
    (tmp_path / "secret.wav").write_bytes(b"x")

    with asset_server(success_script) as client:
        assert (
            client.get("/api/gallery/asset:..%2Fsecret.wav/metadata").status_code == 404
        )
        missing = client.get("/api/gallery/asset:nothing.wav/metadata")
        assert missing.status_code == 404
        detail = missing.json()["detail"]
        assert "not found in" in detail
        # the library is named, never the server directory it lives in
        assert str(tmp_path) not in detail


def test_gallery_metadata_finds_an_asset_an_examples_tree_brought(tmp_path):
    """Assets are looked for down the same search path 'asset:' resolves in,
    so an example's own media is readable too."""
    from tests.test_media_info import write_wav

    workflows = tmp_path / "workflows"
    workflows.mkdir()
    examples = tmp_path / "examples"
    (examples / "assets").mkdir(parents=True)
    write_wav(examples / "assets" / "example-bed.wav", seconds=1.5)

    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
        workflow_dir=str(workflows),
    )
    app = create_app(
        workflow_dir=str(workflows),
        output_dir=str(tmp_path / "outputs"),
        job_manager=manager,
        asset_dir=str(tmp_path / "assets"),
        examples_dirs=[str(examples)],
    )
    with TestClient(app, base_url="http://localhost") as client:
        body = client.get("/api/gallery/asset:example-bed.wav/metadata").json()
        assert body["media"]["duration_seconds"] == pytest.approx(1.5, abs=0.02)


def test_deleting_the_last_output_of_a_run_sweeps_its_run_directory(server, tmp_path):
    """A run's manifest.json/workflow.json have no gallery name of their own,
    so deleting every output of a run used to leave the directory behind for
    good - a consumer that removed everything it made still could not put the
    workspace back the way it found it (#134)."""
    from PIL import Image

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        run = outputs / "t2i" / "20260913-120000-aabbccdd"
        (run / "final").mkdir(parents=True)
        Image.new("RGB", (2, 2)).save(run / "final" / "still-0.png")
        Image.new("RGB", (2, 2)).save(run / "final" / "still-1.png")
        (run / "manifest.json").write_text("{}")
        (run / "workflow.json").write_text("{}")

        first = client.delete(
            "/api/gallery/t2i/20260913-120000-aabbccdd/final/still-0.png"
        ).json()
        # one file left, so the run still describes something
        assert first["run_swept"] is None
        assert (run / "manifest.json").exists()

        last = client.delete(
            "/api/gallery/t2i/20260913-120000-aabbccdd/final/still-1.png"
        ).json()
        assert last["run_swept"] == "20260913-120000-aabbccdd"
        assert not run.exists()
        # and the workflow folder above it, now that it holds no runs
        assert not (outputs / "t2i").exists()
        assert outputs.exists()


def test_deleting_a_run_opened_through_open_run_still_sweeps_the_identity_folder(
    server, tmp_path
):
    """open_run (dw/runs.py) used to leave a permanent '.run.lock' file
    inside the identity directory, which meant the sweep above could never
    finish: os.rmdir only succeeds on a truly empty directory, and a run
    opened for real - not hand-built the way the test above builds one -
    would leave that lock file behind forever. The lock now lives outside
    the output tree entirely, so a run opened through open_run sweeps clean
    exactly like a hand-built one."""
    from PIL import Image

    from dw.runs import open_run

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        run_dir, _version = open_run(
            str(outputs), None, "t2i", "20260913-120000-aabbccdd"
        )
        final = os.path.join(run_dir, "final")
        os.makedirs(final)
        Image.new("RGB", (2, 2)).save(os.path.join(final, "still-0.png"))

        result = client.delete(
            "/api/gallery/t2i/20260913-120000-aabbccdd/final/still-0.png"
        ).json()
        assert result["run_swept"] == "20260913-120000-aabbccdd"
        assert not os.path.exists(run_dir)
        # nothing - not even open_run's lock - is left for the identity
        # folder above it to hold
        assert not (outputs / "t2i").exists()


@pytest.mark.parametrize(
    "target",
    [
        "t2i/20260913-120000-aabbccdd/still-0.png",
        "t2i/20260913-120000-aabbccdd",
    ],
    ids=["last-output", "whole-run"],
)
def test_the_sweep_waits_for_a_run_opening_before_removing_the_identity_folder(
    server, tmp_path, target
):
    """open_run creates the identity folder and then claims a run inside it
    under a lock; a sweep that removed the emptied folder in between would
    fail that run with FileNotFoundError. So the sweep takes the same lock
    around the folder's removal."""
    import threading

    from filelock import FileLock
    from PIL import Image

    from dw.runs import run_lock_path

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        identity = outputs / "t2i"
        run = identity / "20260913-120000-aabbccdd"
        run.mkdir(parents=True)
        Image.new("RGB", (2, 2)).save(run / "still-0.png")
        (run / "manifest.json").write_text("{}")

        responses = []
        with FileLock(run_lock_path(str(identity))):
            deleting = threading.Thread(
                target=lambda: responses.append(client.delete(f"/api/gallery/{target}"))
            )
            deleting.start()
            deleting.join(0.5)
            # a run opening holds the lock: the folder must still be there
            assert deleting.is_alive()
            assert identity.is_dir()
        deleting.join(5)

        assert not deleting.is_alive()
        assert responses[0].status_code == 200
        assert not identity.exists()


def test_a_run_with_other_files_left_is_not_swept(server, tmp_path):
    """Only the sidecars may remain: anything else is still something the
    manifest describes, so the directory stays."""
    from PIL import Image

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        run = outputs / "t2i" / "20260913-120000-aabbccdd"
        run.mkdir(parents=True)
        Image.new("RGB", (2, 2)).save(run / "still-0.png")
        (run / "manifest.json").write_text("{}")
        (run / "notes.txt").write_text("kept")

        body = client.delete(
            "/api/gallery/t2i/20260913-120000-aabbccdd/still-0.png"
        ).json()
        assert body["run_swept"] is None
        assert (run / "notes.txt").exists()


def test_deleting_a_run_directory_clears_a_run_that_wrote_no_media(server, tmp_path):
    """A run that failed before writing anything has a manifest and no gallery
    name at all - the directory's own name is the only handle (#134)."""
    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        run = outputs / "t2i" / "20260913-120000-deadbeef"
        run.mkdir(parents=True)
        (run / "manifest.json").write_text("{}")

        body = client.delete("/api/gallery/t2i/20260913-120000-deadbeef").json()
        assert body["deleted"] is True
        assert body["run_swept"] == "20260913-120000-deadbeef"
        assert not run.exists()

        # a directory that is not a run is still a 404, not a recursive delete
        (outputs / "keepme").mkdir()
        assert client.delete("/api/gallery/keepme").status_code == 404
        assert (outputs / "keepme").exists()


def test_deleting_a_run_directory_stays_inside_the_output_root(server, tmp_path):
    """The run-directory form takes the same containment as every other
    gallery path: it cannot name a directory outside the workspace."""
    outside = tmp_path / "20260913-120000-cafebabe"
    outside.mkdir()

    with server(success_script) as client:
        response = client.delete("/api/gallery/..%2F20260913-120000-cafebabe")
        assert response.status_code == 404
        assert outside.exists()


def test_an_examples_library_is_read_only_even_when_it_is_the_only_root(tmp_path):
    """A workspace whose own library does not exist yet drops out of the
    search path, which made the examples tree root 0 - and root 0 was
    labelled 'workspace', writable, deletable. With the Assets page's
    select-all + Delete on top of that label, example files could be
    removed through the UI. The label follows which directory a root is,
    never its position."""
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    examples = tmp_path / "examples"
    (examples / "assets").mkdir(parents=True)
    example_file = examples / "assets" / "cast.png"
    example_file.write_bytes(b"png")

    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
        workflow_dir=str(workflows),
    )
    app = create_app(
        workflow_dir=str(workflows),
        output_dir=str(tmp_path / "outputs"),
        job_manager=manager,
        # declared but never created - the shape a fresh install has
        asset_dir=str(tmp_path / "assets"),
        examples_dirs=[str(examples)],
    )
    with TestClient(app, base_url="http://localhost") as client:
        body = client.get("/api/assets").json()
        assert body["libraries"] == [
            {"origin": "examples", "root": str(examples / "assets"), "writable": False}
        ]
        (asset,) = body["assets"]
        assert asset["origin"] == "examples"

        response = client.delete("/api/assets/cast.png")

    assert response.status_code == 403
    assert example_file.exists()


def test_an_asset_lookup_with_no_library_configured_is_a_404(server):
    """No asset_dir, no examples: the search path is empty. That is a 404
    naming the absence, not a TypeError from joining None (the fallback
    handed _asset_in a [None] root)."""
    with server(success_script) as client:
        response = client.get("/inputs/iris.png")
        assert response.status_code == 404
        assert "no asset library" in response.json()["detail"]

        metadata = client.get("/api/gallery/asset:iris.png/metadata")
        assert metadata.status_code == 404


def test_a_validate_miss_with_no_library_configured_says_so(server):
    """The same empty search path, reached through POST /api/validate's
    argument check: the miss is a validation error naming the absence, not
    a TypeError from re-raising a `None` "first error" (the message the
    caller got was "exceptions must derive from BaseException")."""
    workflow = valid_workflow()
    workflow["variables"]["image"] = "asset:iris.png"
    workflow["steps"][0]["pipeline"]["arguments"]["image"] = "variable:image"
    with server(success_script) as client:
        result = client.post(
            "/api/validate",
            json={"workflow": workflow, "arguments": {"image": "asset:iris.png"}},
        ).json()
        assert result["valid"] is False
        [error] = [e for e in result["errors"] if e["path"] == "arguments.image"]
        assert "no asset library" in error["message"]
        assert "BaseException" not in error["message"]


def test_gallery_frames_seam_tiles_carry_their_difference(server, tmp_path):
    from tests.test_media_frames import write_ramp_mp4

    with server(success_script) as client:
        write_ramp_mp4(tmp_path / "outputs" / "cut.mp4", frames=24, fps=6)

        response = client.get(
            "/api/gallery/cut.mp4/frames", params={"seams": "true", "boundaries": "8"}
        )

        assert response.status_code == 200
        assert response.json()["tiles"][0]["difference"] == pytest.approx(10.0, abs=6)


def test_gallery_audio_refuses_an_excerpt_over_the_inline_cap_before_decoding(
    server, tmp_path
):
    """The whole-track 413 gate projects the WAV size from the headers; an
    excerpt whose own length projects over the cap has to be refused the
    same way, not decoded and encoded server-side for the client to refuse
    on content-length (#193 review)."""
    import av
    from unittest import mock
    from tests.test_media_info import write_mp4

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        # 100 s at 8 kHz stereo 16-bit is 3.2 MB of PCM, 4.27 MB as base64
        write_mp4(outputs / "long-gen.0-0.0.mp4", frames=100, fps=1)

        called = []
        original_decode = av.container.InputContainer.decode

        def counting_decode(self, *args, **kwargs):
            called.append(True)
            yield from original_decode(self, *args, **kwargs)

        with mock.patch.object(av.container.InputContainer, "decode", counting_decode):
            response = client.get(
                "/api/gallery/long-gen.0-0.0.mp4/audio",
                params={"start": 0, "duration": 100},
            )

        assert response.status_code == 413
        assert "duration" in response.json()["detail"]
        assert called == [], "a refused excerpt decoded the file"


def test_gallery_audio_serves_a_whole_wav_as_audio_wav_whatever_mimetypes_says(
    server, tmp_path, monkeypatch
):
    """Python 3.14's builtin table says audio/vnd.wave for .wav, and a box
    with no system mime table falls through to it; the route rewrote only
    audio/x-wav, so there a whole WAV reached the MCP AudioContent under a
    type nothing else uses (#193 review)."""
    import mimetypes
    from tests.test_media_info import write_wav

    with server(success_script) as client:
        outputs = tmp_path / "outputs"
        write_wav(outputs / "score-gen.0-0.0.wav", seconds=1.0)
        monkeypatch.setattr(
            mimetypes, "guess_type", lambda path, strict=True: ("audio/vnd.wave", None)
        )

        response = client.get("/api/gallery/score-gen.0-0.0.wav/audio")

        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/wav"


class TestDetailCachePruning:
    """Request threads share the module-level detail caches."""

    def test_an_insert_during_the_scan_does_not_raise(self):
        from unittest.mock import patch

        from dw.server import catalog as catalog_module

        cache = {"/gone/a.json": 1, "/gone/b.json": 2}

        def exists_while_another_thread_inserts(path):
            cache[f"/new/{len(cache)}.json"] = 0
            return False

        with patch.object(
            catalog_module.os.path, "exists", exists_while_another_thread_inserts
        ):
            catalog_module._prune_missing(cache)
        assert "/gone/a.json" not in cache and "/gone/b.json" not in cache

    def test_an_entry_another_thread_already_pruned_is_not_an_error(self):
        from unittest.mock import patch

        from dw.server import catalog as catalog_module

        cache = {"/gone/a.json": 1, "/gone/b.json": 2}

        def exists_while_another_thread_prunes(path):
            cache.pop("/gone/b.json", None)
            return False

        with patch.object(
            catalog_module.os.path, "exists", exists_while_another_thread_prunes
        ):
            catalog_module._prune_missing(cache)
        assert cache == {}


INTERNAL_ERROR = "internal error - the server log has the detail"


def test_a_refusal_during_admission_stays_a_400_for_submit_and_rerun(
    server, monkeypatch
):
    """Everything up to and including admission is the client's request being
    refused - B10 only moves what comes after it."""
    from dw.security import SecurityError
    from dw.server.routes import jobs as jobs_routes

    with server(success_script) as client:
        first = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        wait_for_status(client, first["id"], TERMINAL_STATES)

        def refuse(*args, **kwargs):
            raise SecurityError("path escapes the workspace")

        monkeypatch.setattr(jobs_routes, "admit_for", refuse)

        submitted = client.post("/api/jobs", json={"workflow": valid_workflow()})
        rerun = client.post(f"/api/jobs/{first['id']}/rerun")

    assert submitted.status_code == 400
    assert submitted.json()["detail"] == "path escapes the workspace"
    assert rerun.status_code == 400
    assert rerun.json()["detail"] == "path escapes the workspace"


def test_a_failure_after_admission_is_a_500_that_logs_its_traceback(
    server, monkeypatch, caplog
):
    with server(success_script) as client:
        manager = client.app.state.job_manager

        def explode(*args, **kwargs):
            raise RuntimeError("queue exploded")

        monkeypatch.setattr(manager, "submit", explode)
        with caplog.at_level(logging.ERROR):
            response = client.post("/api/jobs", json={"workflow": valid_workflow()})

    assert response.status_code == 500
    assert response.json()["detail"] == INTERNAL_ERROR
    assert "queue exploded" not in response.text
    assert "queue exploded" in caplog.text
    assert "Traceback" in caplog.text


def test_a_rerun_failing_after_admission_is_a_500_that_logs_its_traceback(
    server, monkeypatch, caplog
):
    with server(success_script) as client:
        first = client.post("/api/jobs", json={"workflow": valid_workflow()}).json()
        wait_for_status(client, first["id"], TERMINAL_STATES)
        manager = client.app.state.job_manager

        def explode(*args, **kwargs):
            raise RuntimeError("rerun exploded")

        monkeypatch.setattr(manager, "rerun", explode)
        with caplog.at_level(logging.ERROR):
            response = client.post(f"/api/jobs/{first['id']}/rerun")

    assert response.status_code == 500
    assert response.json()["detail"] == INTERNAL_ERROR
    assert "rerun exploded" not in response.text
    assert "rerun exploded" in caplog.text
    assert "Traceback" in caplog.text


def test_a_path_job_definition_is_the_file_the_route_admitted(server, tmp_path):
    """definition() answers from the snapshot admission built, which has to be
    the JSON of the file it was built from."""
    with server(success_script) as client:
        job = client.post("/api/jobs", json={"workflow_path": "Basic"}).json()
        wait_for_status(client, job["id"], TERMINAL_STATES)
        definition = client.app.state.job_manager.definition(job["id"])

    assert definition == json.loads((tmp_path / "workflows" / "Basic.json").read_text())


def test_a_validator_failure_is_logged_once_by_the_validate_route(
    server, monkeypatch, caplog
):
    """admit() logs the failure with its traceback; the route only answers."""
    import dw.workflow

    def raise_boom(self):
        raise RuntimeError("boom")

    monkeypatch.setattr(dw.workflow.Workflow, "validation_errors", raise_boom)

    with server(success_script) as client:
        with caplog.at_level(logging.ERROR):
            response = client.post("/api/validate", json={"workflow": valid_workflow()})

    assert response.status_code == 200
    records = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(records) == 1, [r.getMessage() for r in records]


def test_unrealized_job_workflow_folds_the_chosen_preset(server):
    """The fallback fold applies the bundle the recorded selector chose, as
    the run did (presets)."""
    workflow = valid_workflow()
    workflow["variables"].update({"tier": "standard", "steps": 20})
    workflow["presets"] = {"tier": {"draft": {"steps": 4}, "standard": {"steps": 12}}}
    with server(success_script) as client:
        submitted = client.post(
            "/api/jobs", json={"workflow": workflow, "arguments": {"tier": "draft"}}
        ).json()
        wait_for_status(client, submitted["id"], TERMINAL_STATES)
        client.app.state.job_manager.jobs.pop(submitted["id"])
        body = client.get(f"/api/jobs/{submitted['id']}/workflow").json()

    assert body["realized"] is False
    assert body["definition"]["variables"]["steps"] == 4


def test_an_unknown_workspace_is_a_named_404(server, tmp_path):
    from dw.workspace import Workspace

    with server(success_script) as client:
        (tmp_path / "ws").mkdir()
        client.app.state.workspace_root = Workspace(str(tmp_path / "ws"), "flag")
        response = client.get("/api/jobs", params={"workspace": "ghost"})

        assert response.status_code == 404
        assert response.json()["detail"] == {
            "code": "no_workspace",
            "message": "No such workspace: ghost",
        }


@pytest.mark.parametrize("shots", [["a"] * 33, []])
def test_validate_names_the_list_argument_and_adds_no_warnings(server, shots):
    """A for_each list the caller's argument can't expand is refused at
    `arguments.<name>`, and no warning source runs over the failed
    expansion (#2178)."""
    with server(success_script) as client:
        inline = valid_workflow("listed")
        inline["variables"]["shots"] = ["a"]
        inline["steps"][0]["for_each"] = "variable:shots"

        result = client.post(
            "/api/validate",
            json={"workflow": inline, "arguments": {"shots": shots}},
        ).json()

        assert result["valid"] is False
        assert [e["path"] for e in result["errors"]] == ["arguments.shots"]
        assert result["warnings"] == []
