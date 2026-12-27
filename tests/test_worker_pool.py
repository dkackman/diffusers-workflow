"""#676: JobManager runs a pool of workers, one per card - concurrency, crash
isolation, cancel routing, VRAM-aware dispatch with backfill, the fit check at
submit, the OOM ranking, and what /api/health reports."""

import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from dw.host_memory import HostClaims
from dw.server.host_ram_need import projected_peak
from dw.server.job_history import JobHistory
from dw.server.job_record import Job
from dw.server.jobs import JobManager, WorkerBusy
from dw.vram_estimate import _entries_for, required_vram_gb
from tests.test_server import (  # noqa: F401
    ScriptedWorkerManager,
    admitted_for,
    crashing_script,
    no_hub,
    server,
    success_script,
    valid_workflow,
)


class Gate:
    """A script that holds its job running until released, then plays `then`."""

    def __init__(self, then=success_script):
        self.started = threading.Event()
        self.release = threading.Event()
        self.then = then

    def __call__(self, command):
        self.started.set()
        self.release.wait(timeout=10)
        yield from self.then(command)

    def wait_started(self):
        assert self.started.wait(timeout=5), "the job never reached its worker"


def card(script, device, capacity_gb, name="Test GPU"):
    manager = ScriptedWorkerManager(script)
    manager.device = device
    manager._capacity_read = True
    manager._capacity_gb = capacity_gb
    manager._device_fields = (device, name)
    return manager


@pytest.fixture
def pool(tmp_path):
    """Builds a JobManager over the given managers, shut down afterwards."""
    built = []

    def make(*managers):
        manager = JobManager(
            str(tmp_path / "outputs"),
            worker_managers=list(managers),
            history_path=str(tmp_path / "jobs.sqlite"),
        )
        built.append((manager, managers))
        return manager

    yield make
    for manager, managers in built:
        # Let any held script go so shutdown does not wait on one
        for worker in managers:
            if isinstance(worker.script, Gate):
                worker.script.release.set()
        manager.shutdown()


def submit(manager, name, vram_need=None):
    return manager.submit(
        admitted=admitted_for(manager, valid_workflow(name)),
        workflow=valid_workflow(name),
        vram_need=vram_need,
    )


def wait_until(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def wait_for(job, statuses, timeout=5.0):
    assert wait_until(lambda: job.status in statuses, timeout), (
        f"job {job.id} is {job.status}, not {statuses}"
    )


class TestConcurrency:
    def test_two_workers_run_two_jobs_at_once(self, pool):
        gate_a, gate_b = Gate(), Gate()
        a = card(gate_a, "cuda:0", 24)
        b = card(gate_b, "cuda:1", 24)
        manager = pool(a, b)

        first = submit(manager, "first")
        second = submit(manager, "second")
        gate_a.wait_started()
        gate_b.wait_started()

        wait_for(first, {"running"})
        wait_for(second, {"running"})
        assert first.status == second.status == "running"
        assert {first.device, second.device} == {"cuda:0 Test GPU", "cuda:1 Test GPU"}
        assert all(manager.is_worker_busy(slot) for slot in manager.slots)

        gate_a.release.set()
        gate_b.release.set()
        wait_for(first, {"succeeded"})
        wait_for(second, {"succeeded"})


class TestCrashIsolation:
    def test_a_crashed_worker_fails_only_its_own_job(self, pool):
        crash = Gate(then=crashing_script)
        survivor = Gate()
        manager = pool(card(crash, "cuda:0", 24), card(survivor, "cuda:1", 24))

        doomed = submit(manager, "doomed")
        fine = submit(manager, "fine")
        crash.wait_started()
        survivor.wait_started()

        crash.release.set()
        wait_for(doomed, {"failed"})
        assert "Worker crashed" in doomed.error
        # The other card's job is untouched, and still running
        assert fine.status == "running"

        survivor.release.set()
        wait_for(fine, {"succeeded"})


class TestCancel:
    def test_cancel_reaches_the_worker_running_the_job(self, pool):
        gate_a, gate_b = Gate(), Gate()
        a = card(gate_a, "cuda:0", 24)
        b = card(gate_b, "cuda:1", 24)
        cancels = {"a": 0, "b": 0}
        for key, worker, gate in (("a", a, gate_a), ("b", b, gate_b)):
            original = worker.cancel

            def counted(key=key, original=original, gate=gate):
                cancels[key] += 1
                original()
                gate.release.set()

            worker.cancel = counted
        manager = pool(a, b)

        first = submit(manager, "first")
        gate_a.wait_started()
        second = submit(manager, "second")
        gate_b.wait_started()
        wait_for(first, {"running"})
        wait_for(second, {"running"})

        manager.cancel(second.id)
        wait_for(second, {"cancelled"})

        # Exactly two: the scripted worker runs the job inside send_command,
        # so this cancel lands before Execute "returns" and the job's thread
        # follows it with the second cancel a pre-Execute request gets (the
        # harness answers each with a `cancelled` reply; the real worker
        # ignores an idle cancel, dw/worker.py)
        assert cancels["a"] == 0
        assert cancels["b"] == 2
        assert first.status == "running"
        gate_a.release.set()
        wait_for(first, {"succeeded"})

    def test_a_cancel_before_the_execute_is_sent_still_lands(self, pool):
        """The dispatcher marks RUNNING before the job's thread takes the
        slot; a cancel in that window used to reach an idle worker, which
        ignores it, and the job ran anyway."""
        gate = Gate()
        manager = pool(card(gate, "cuda:0", 24))
        slot = manager.slots[0]
        with slot.lock:  # a cache probe holds the card between dispatch and Execute
            job = submit(manager, "late-cancel")
            assert wait_until(lambda: job.status == "running")
            assert manager.cancel(job.id) == "running"
        wait_for(job, {"cancelled"})
        assert not gate.started.is_set(), "the worker was still sent the job"

    def test_a_cancel_after_the_job_finished_is_a_no_op(self, pool):
        manager = pool(card(success_script, "cuda:0", 24))
        job = submit(manager, "done")
        wait_for(job, {"succeeded"})
        assert manager.cancel(job.id) == "succeeded"
        assert job.status == "succeeded"

    def test_cancelling_a_queued_job_drops_its_dispatch_bookkeeping(self, pool):
        gate = Gate()
        manager = pool(card(gate, "cuda:0", 24))
        first = submit(manager, "first")
        gate.wait_started()
        second = submit(manager, "second", vram_need=(8, True))
        assert second.id in manager._needs
        assert manager.cancel(second.id) == "cancelled"
        assert second.id not in manager._needs
        assert second.id not in manager._preferred
        gate.release.set()
        wait_for(first, {"succeeded"})


class TestBackfill:
    def test_a_job_too_big_for_the_free_card_waits_while_a_smaller_one_takes_it(
        self, pool
    ):
        small_gate, big_gate = Gate(), Gate()
        small = card(small_gate, "cuda:0", 24)
        big = card(big_gate, "cuda:1", 48)
        manager = pool(small, big)

        # Occupy the 48 GB card: a job needing 30 GB cannot go on the 24
        holder = submit(manager, "holder", vram_need=(30, True))
        big_gate.wait_started()
        wait_for(holder, {"running"})
        assert holder.device == "cuda:1 Test GPU"

        wide = submit(manager, "wide", vram_need=(40, True))
        narrow = submit(manager, "narrow", vram_need=(10, True))
        small_gate.wait_started()
        wait_for(narrow, {"running"})
        assert narrow.device == "cuda:0 Test GPU"
        assert wide.status == "queued"

        # The 24 GB card frees but cannot take the 40 GB job
        small_gate.release.set()
        wait_for(narrow, {"succeeded"})
        assert wide.status == "queued"

        big_gate.release.set()
        wait_for(holder, {"succeeded"})
        wait_for(wide, {"succeeded"})
        assert wide.device == "cuda:1 Test GPU"

    def test_a_soft_need_no_card_meets_runs_anyway(self, pool):
        manager = pool(
            card(success_script, "cuda:0", 24), card(success_script, "cuda:1", 24)
        )
        job = submit(manager, "soft", vram_need=(80, False))
        wait_for(job, {"succeeded"})


class TestFitAtSubmit:
    class Admission:
        ok = True

        def __init__(self, vram_need):
            self.vram_need = vram_need

    def test_a_job_too_big_for_every_card_is_refused_naming_the_largest(self, pool):
        manager = pool(
            card(success_script, "cuda:0", 24, name="Small GPU"),
            card(success_script, "cuda:1", 48, name="Large GPU"),
        )
        with pytest.raises(ValueError) as refusal:
            manager.check_fits(self.Admission((60, True)))
        message = str(refusal.value)
        assert "48" in message
        assert "cuda:1 Large GPU" in message
        assert "more than any card here has" in message

        # What the largest card holds, or a soft figure, is let through
        manager.check_fits(self.Admission((48, True)))
        manager.check_fits(self.Admission((60, False)))

    def test_a_declared_need_is_held_to_the_ceiling_admission_uses(
        self, pool, monkeypatch
    ):
        # A 3090 reads 23.57 GiB: the catalog calls it 24, but admission
        # holds a declared vram_estimate to 23.6 on a card no cost entry
        # describes. The fit check has to agree with it at the boundary.
        monkeypatch.setattr(
            "dw.worker_manager.device_capacity_gb", lambda device=None: 23.57
        )
        worker = ScriptedWorkerManager(success_script)
        worker.device = "cuda:0"
        worker._device_fields = ("cuda:0", "NVIDIA GeForce RTX 3090")
        manager = pool(worker)

        admission_ceiling = _entries_for([], "cuda", 23.57)[0]["vram_gb"]
        assert worker.ceiling_gb() == admission_ceiling == 23.6
        assert worker.capacity_gb() == 24

        with pytest.raises(ValueError) as refusal:
            manager.check_fits(self.Admission((24, True)))
        assert "the largest is cuda:0 NVIDIA GeForce RTX 3090 (23.6 GB usable)" in str(
            refusal.value
        )
        manager.check_fits(self.Admission((23.6, True)))

        # A catalog cost figure of 24 is what a 3090 was measured at
        job = submit(manager, "soft", vram_need=(24, False))
        wait_for(job, {"succeeded"})

    def test_the_route_answers_400(self, server, monkeypatch):  # noqa: F811
        monkeypatch.setattr(
            "dw.server.admission.required_vram_gb",
            lambda *args, **kwargs: (10_000, True),
        )
        with server(success_script) as client:
            worker = client.app.state.job_manager.worker_manager
            worker._capacity_read = True
            worker._capacity_gb = 24
            worker._device_fields = ("cuda:0", "Test GPU")

            response = client.post("/api/jobs", json={"workflow": valid_workflow()})

            assert response.status_code == 400
            assert "more than any card here has" in str(response.json())
            assert worker.commands == []

    @staticmethod
    def _pool_client(pool, tmp_path, *capacities):
        from fastapi.testclient import TestClient

        from dw.server.app import create_app

        manager = pool(
            *(
                card(success_script, f"cuda:{index}", capacity)
                for index, capacity in enumerate(capacities)
            )
        )
        workflows = tmp_path / "workflows"
        workflows.mkdir()
        prompts = tmp_path / "prompts"
        prompts.mkdir()
        app = create_app(
            workflow_dir=str(workflows),
            output_dir=str(tmp_path / "outputs"),
            job_manager=manager,
            prompt_dir=str(prompts),
        )
        return TestClient(app, base_url="http://localhost")

    @staticmethod
    def _needs_18_gb():
        # No `cost` entry, so admission holds the projection to the capacity
        # it is handed (dw/vram_estimate.py `_entries_for`): n=18 at 1 GiB each
        workflow = valid_workflow("needs_18")
        workflow["variables"]["n"] = 18
        workflow["vram_estimate"] = {
            "voxel_variables": ["n"],
            "base_gb": 0,
            "bytes_per_voxel": 1024**3,
        }
        return workflow

    def test_a_job_only_the_larger_card_holds_is_admitted(
        self, pool, tmp_path, monkeypatch
    ):
        # The process device is card 0 under --devices: 12 GB here
        monkeypatch.setattr("dw.validation.device_capacity_gb", lambda: 12.0)
        with self._pool_client(pool, tmp_path, 12, 24) as client:
            response = client.post("/api/jobs", json={"workflow": self._needs_18_gb()})
            assert response.status_code == 201, response.json()

    def test_a_job_no_card_holds_is_still_refused(self, pool, tmp_path, monkeypatch):
        monkeypatch.setattr("dw.validation.device_capacity_gb", lambda: 12.0)
        with self._pool_client(pool, tmp_path, 12, 12) as client:
            response = client.post("/api/jobs", json={"workflow": self._needs_18_gb()})
            assert response.status_code == 400
            assert "the largest card here (" in response.text
            assert "this cuda device" not in response.text

    def test_both_refusal_sentences_name_the_card_the_same_way(self, pool):
        manager = pool(
            card(success_script, "cuda:0", 12, name="Small GPU"),
            card(success_script, "cuda:1", 24, name="Large GPU"),
        )
        _, label = manager.largest_ceiling()
        name = label.removeprefix("the largest card here (").removesuffix(")")
        assert name
        assert name in manager._unfit_message((99.0, True))

    def test_the_largest_card_is_the_ceiling_admission_checks(self, pool):
        manager = pool(
            card(success_script, "cuda:0", 12, name="Small GPU"),
            card(success_script, "cuda:1", 24, name="Large GPU"),
        )
        assert manager.largest_ceiling_gb() == 24

    def test_no_ceiling_when_no_cards_size_could_be_read(self, pool, monkeypatch):
        monkeypatch.setattr(
            "dw.worker_manager.device_capacity_gb", lambda device=None: None
        )
        worker = ScriptedWorkerManager(success_script)
        worker.device = "cuda:0"
        manager = pool(worker)
        assert manager.largest_ceiling_gb() is None


class FakeProcess:
    def __init__(self, pid):
        self.pid = pid

    def is_alive(self):
        return True


class FakeKernelAdj:
    """A worker's /proc/<pid>/oom_score_adj as an unprivileged writer meets
    it: a write below `minimum` (the oom_score_adj_min a privileged parent
    left - 100 under lem's systemd user manager) is refused."""

    def __init__(self, minimum):
        self.minimum = minimum
        self.value = minimum

    def write(self, value):
        if value < self.minimum:
            return False
        self.value = value
        return True


class TestOomRanking:
    def _pair(self, pool, minimum=0):
        a = card(success_script, "cuda:0", 24)
        b = card(success_script, "cuda:1", 24)
        written = []
        for worker, pid in ((a, 101), (b, 102)):
            kernel = FakeKernelAdj(minimum)
            worker.kernel = kernel
            worker.oom_score_floor = minimum
            worker.pid = lambda pid=pid: pid
            worker.worker_active = True
            worker.worker_process = FakeProcess(pid)

            def set_adj(value, worker=worker, kernel=kernel):
                took = kernel.write(value)
                if took:
                    written.append((worker.device, value))
                return took

            worker.set_oom_score_adj = set_adj
        return pool(a, b), written

    def test_health_reports_pid_and_kernel_oom_score_adj(self, pool, monkeypatch):
        manager, _ = self._pair(pool)
        values = {101: 1000, 102: 0}
        monkeypatch.setattr(
            "dw.server.worker_memory.read_oom_score_adj", lambda pid: values.get(pid)
        )

        workers = manager.workers()

        assert [w["pid"] for w in workers] == [101, 102]
        assert [w["oom_score_adj"] for w in workers] == [1000, 0]

    def test_health_omits_oom_fields_for_a_stopped_worker(self, pool):
        manager, _ = self._pair(pool)
        manager.slots[1].manager.worker_active = False
        manager.slots[1].manager.worker_process = None
        manager.slots[1].manager.pid = lambda: None

        second = manager.workers()[1]

        assert "pid" not in second and "oom_score_adj" not in second

    def test_each_dispatch_scores_its_worker_highest(self, pool):
        manager, written = self._pair(pool)
        first, second = manager.slots

        manager._rank_for_oom(first)
        assert written == [("cuda:0", 1000), ("cuda:1", 0)]

        written.clear()
        manager._rank_for_oom(second)
        assert written == [("cuda:1", 1000), ("cuda:0", 0)]

    def test_a_dispatch_back_onto_an_unchanged_worker_flips_the_scores(self, pool):
        manager, written = self._pair(pool)
        first, second = manager.slots
        manager._rank_for_oom(first)
        manager._rank_for_oom(second)

        written.clear()
        manager._rank_for_oom(first)  # same pid as the first dispatch
        assert written == [("cuda:0", 1000), ("cuda:1", 0)]

    def test_the_only_live_worker_is_left_alone(self, pool):
        manager, written = self._pair(pool)
        first, second = manager.slots
        second.manager.worker_active = False
        second.manager.worker_process = None

        manager._rank_for_oom(first)
        assert written == []

    def test_a_privileged_floor_is_where_the_others_go_back_to(self, pool):
        # Under lem's systemd user manager writing 0 is refused, so a worker
        # raised to 1000 stayed there and tied with the next (#881 verify)
        manager, written = self._pair(pool, minimum=200)
        first, second = manager.slots
        manager._rank_for_oom(first)
        manager._rank_for_oom(second)
        assert written[-2:] == [("cuda:1", 1000), ("cuda:0", 200)]

        manager._rank_for_oom(first)
        assert [w.manager.kernel.value for w in manager.slots] == [1000, 200]

    def test_a_refused_write_is_a_warning_on_the_job(self, pool):
        manager, _ = self._pair(pool, minimum=200)
        first, second = manager.slots
        second.manager.oom_score_floor = 0  # a floor the kernel won't take
        events = []

        class Job:
            def add_event(self, event):
                events.append(event)

        manager._rank_for_oom(first, Job())

        assert [e["event"] for e in events] == ["warning"]
        assert "cuda:1" in events[0]["message"] and "0" in events[0]["message"]

    def test_a_clean_ranking_warns_nothing(self, pool):
        manager, _ = self._pair(pool, minimum=200)
        events = []

        class Job:
            def add_event(self, event):
                events.append(event)

        manager._rank_for_oom(manager.slots[0], Job())
        assert events == []


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /proc")
class TestOomScoreAdjOnLinux:
    """The real write through /proc, against a real child process. Run under
    `systemd-run --user --pipe` on lem the child starts at 200 with a
    minimum of 100 (user@.service's), so a reset to 0 would be refused and
    this shows the reset to the spawn value lands."""

    def test_raise_then_reset_returns_to_the_spawn_value(self):
        from dw.host_memory import read_oom_score_adj
        from dw.worker_manager import WorkerManager

        child = subprocess.Popen(["sleep", "30"])
        try:
            manager = WorkerManager("cuda:0")
            manager.worker_process = FakeProcess(child.pid)
            manager.oom_score_floor = read_oom_score_adj(child.pid)
            floor = manager.oom_score_floor

            assert manager.set_oom_score_adj(1000) is True
            assert read_oom_score_adj(child.pid) == 1000
            assert manager.reset_oom_score_adj() is True
            assert read_oom_score_adj(child.pid) == floor
        finally:
            child.kill()
            child.wait()


class TestHealth:
    def test_one_device_reports_one_worker(self, server):  # noqa: F811
        with server(success_script) as client:
            health = client.get("/api/health").json()

        assert len(health["workers"]) == 1
        assert {"device", "name", "vram_gb", "current_job", "alive"} <= set(
            health["workers"][0]
        )
        assert health["workers"][0]["current_job"] is None
        assert health["worker_alive"] is False

    def test_health_does_not_walk_the_job_history(self, server):  # noqa: F811
        """#1434: health counts the queue from memory; list() reads history
        and every run's note from disk and stalled health during a load."""
        with server(success_script) as client:
            manager = client.app.state.job_manager

            def boom(*args, **kwargs):
                raise AssertionError("health must not call list()")

            manager.list = boom
            health = client.get("/api/health").json()

        assert health["queued"] == 0

    def test_two_workers_are_each_reported(self, pool):
        gate_a = Gate()
        a = card(gate_a, "cuda:0", 24)
        b = card(success_script, "cuda:1", 48)
        manager = pool(a, b)
        # Hold card 1 out of the dispatcher's reach so the job lands on card 0
        job = submit(manager, "running", vram_need=(10, True))
        gate_a.wait_started()
        wait_for(job, {"running"})

        workers = manager.workers()

        assert [entry["device"] for entry in workers] == ["cuda:0", "cuda:1"]
        # name is the GPU's own name; the job's device is ordinal then name
        assert [entry["name"] for entry in workers] == ["Test GPU", "Test GPU"]
        assert job.device == f"{workers[0]['device']} {workers[0]['name']}"
        assert [entry["vram_gb"] for entry in workers] == [24, 48]
        assert workers[0]["current_job"] == job.id
        assert workers[1]["current_job"] is None


class TestRequiredVram:
    ESTIMATE = {
        "voxel_variables": ["width", "height"],
        "base_gb": 10,
        "bytes_per_voxel": 1024**3,
    }

    def definition(self, **extra):
        return {
            "variables": {"width": 2, "height": 3},
            "steps": [
                {
                    "name": "gen",
                    "pipeline": {
                        "configuration": {"component_type": "{Fake}"},
                        "from_pretrained_arguments": {"model_name": "m"},
                        "arguments": {"prompt": "p"},
                    },
                }
            ],
            **extra,
        }

    def test_a_declared_estimate_is_hard_and_is_the_largest_projection(self):
        definition = self.definition(vram_estimate=self.ESTIMATE)
        assert required_vram_gb(definition, None, "cuda") == (16, True)
        # The caller's arguments change the projection
        assert required_vram_gb(definition, {"width": 4}, "cuda") == (22, True)

    def test_only_cost_entries_give_the_smallest_matching_card_softly(self):
        definition = self.definition(
            cost=[
                {"device": "cuda", "name": "A100", "vram_gb": 80},
                {"device": "cuda", "name": "RTX 4090", "vram_gb": 24},
                {"device": "mps", "name": "M3 Max", "vram_gb": 8},
            ]
        )
        assert required_vram_gb(definition, None, "cuda") == (24, False)
        assert required_vram_gb(definition, None, "mps") == (8, False)
        assert required_vram_gb(definition, None, "cpu") is None

    def test_neither_is_none(self):
        assert required_vram_gb(self.definition(), None, "cuda") is None
        assert required_vram_gb("not a definition") is None


def submit_on(manager, name, device):
    """A job preferring `device`, as a rerun prefers its original's card."""
    return manager.submit(
        admitted=admitted_for(manager, valid_workflow(name)),
        workflow=valid_workflow(name),
        preferred_device=device,
    )


def finish(manager, *jobs):
    """Wait for every job to succeed and its card to be free again."""
    for job in jobs:
        wait_for(job, {"succeeded"})
    assert wait_until(lambda: all(s.current_job_id is None for s in manager.slots))


def rearm(gate):
    gate.started.clear()
    gate.release.clear()


def answering(worker):
    """Makes the scripted worker answer clear_memory (it answers
    memory_status already) and name its own card in every reading."""
    original = worker.send_command

    def send(command):
        if command["type"] == "memory_status":
            worker._results.put(
                {
                    "type": "memory_status",
                    "request_id": command["request_id"],
                    "info": {"card": worker.device},
                }
            )
            worker.commands.append(command)
        elif command["type"] == "clear_memory":
            worker.commands.append(command)
            worker._results.put(
                {
                    "type": "memory_cleared",
                    "request_id": command["request_id"],
                    "info": {"card": worker.device, "cleared": True},
                }
            )
        else:
            original(command)

    worker.send_command = send
    return worker


def types(worker):
    return [command["type"] for command in worker.commands]


class TestIdentityAffinity:
    def test_a_second_run_lands_on_the_card_that_ran_the_workflow_first(self, pool):
        gate_a = Gate()
        a = card(gate_a, "cuda:0", 24)
        b = card(success_script, "cuda:1", 24)
        manager = pool(a, b)

        # Card 0 is busy with Y, so X's first run goes to card 1
        holder = submit(manager, "y")
        gate_a.wait_started()
        wait_for(holder, {"running"})
        first = submit(manager, "x")
        wait_for(first, {"succeeded"})
        assert first.device == "cuda:1 Test GPU"
        gate_a.release.set()
        finish(manager, holder, first)

        # Both free and both warm: without affinity the first card is taken
        second = submit(manager, "x")
        wait_for(second, {"succeeded"})

        assert second.device == "cuda:1 Test GPU"

    def test_another_workflow_is_not_pulled_to_the_warm_card(self, pool):
        manager = pool(
            card(success_script, "cuda:0", 24), card(success_script, "cuda:1", 24)
        )
        warm = submit(manager, "x")
        finish(manager, warm)
        assert warm.device == "cuda:0 Test GPU"

        # Card 0 holds x warm; card 1 has no worker running, so y goes there
        other = submit(manager, "y")
        wait_for(other, {"succeeded"})

        assert other.device == "cuda:1 Test GPU"

    def test_a_cleared_card_holds_nothing_warm(self, pool):
        gate_a = Gate()
        a = answering(card(gate_a, "cuda:0", 24))
        b = answering(card(success_script, "cuda:1", 24))
        manager = pool(a, b)
        holder = submit(manager, "y")
        gate_a.wait_started()
        first = submit(manager, "x")
        wait_for(first, {"succeeded"})
        gate_a.release.set()
        finish(manager, holder, first)
        assert manager.slots[1].warm_identity() is not None

        manager.clear_memory(device="cuda:1")

        assert manager.slots[1].warm_identity() is None
        again = submit(manager, "x")
        wait_for(again, {"succeeded"})
        assert again.device == "cuda:0 Test GPU"


class TestRerunAffinity:
    def original_on_second_card(self, pool, gate_a):
        a = card(gate_a, "cuda:0", 24)
        b = card(success_script, "cuda:1", 24)
        manager = pool(a, b)
        holder = submit(manager, "y")
        gate_a.wait_started()
        original = submit(manager, "x")
        wait_for(original, {"succeeded"})
        assert original.device == "cuda:1 Test GPU"
        gate_a.release.set()
        finish(manager, holder, original)
        # Nothing warm anywhere: only the rerun's own preference can decide
        for slot in manager.slots:
            slot.last_identity = None
        return manager, original

    def test_a_rerun_lands_on_the_original_card_when_it_is_free(self, pool):
        manager, original = self.original_on_second_card(pool, Gate())

        rerun = manager.rerun(
            original.id, admitted=admitted_for(manager, valid_workflow("x"))
        )
        wait_for(rerun, {"succeeded"})

        assert rerun.device == "cuda:1 Test GPU"

    def test_a_rerun_takes_the_other_free_card_when_the_original_is_busy(self, pool):
        gate_a = Gate()
        manager, original = self.original_on_second_card(pool, gate_a)
        # Hold the original's card
        gate_b = Gate()
        manager.slots[1].manager.script = gate_b
        holder = submit_on(manager, "z", "cuda:1")
        gate_b.wait_started()
        wait_for(holder, {"running"})
        assert holder.device == "cuda:1 Test GPU"

        rerun = manager.rerun(
            original.id, admitted=admitted_for(manager, valid_workflow("x"))
        )
        wait_for(rerun, {"succeeded"})

        assert rerun.device == "cuda:0 Test GPU"
        assert holder.status == "running"
        gate_b.release.set()
        finish(manager, holder)

    def test_a_rerun_of_a_job_only_history_remembers_prefers_its_card(self, pool):
        manager, original = self.original_on_second_card(pool, Gate())
        # Dropped from memory, as a long-running server drops old jobs
        del manager.jobs[original.id]

        assert manager._original_device(original.id) == "cuda:1"
        assert manager._original_device("nonexistent") is None

    def test_a_rerun_of_a_job_recorded_before_the_fields_prefers_its_card(self, pool):
        import sqlite3

        from dw.server.job_history import JobHistory

        manager, original = self.original_on_second_card(pool, Gate())
        del manager.jobs[original.id]
        # The row as a server before #693 left it - the label alone - and the
        # history reopened, as the upgraded server's first start does
        path = manager.history.db_path
        with sqlite3.connect(path) as connection:
            connection.execute("ALTER TABLE jobs DROP COLUMN device_ordinal")
            connection.execute("ALTER TABLE jobs DROP COLUMN device_card")
        manager.history = JobHistory(path)

        assert manager._original_device(original.id) == "cuda:1"
        rerun = manager.rerun(
            original.id, admitted=admitted_for(manager, valid_workflow("x"))
        )
        wait_for(rerun, {"succeeded"})
        assert rerun.device == "cuda:1 Test GPU"


class TestProbeRouting:
    COMMAND = {
        "definition": valid_workflow("x"),
        "file_spec": "x",
        "source": "inline",
        "arguments": {},
        "output_dir": "/tmp",
    }

    def test_the_probe_goes_to_the_worker_the_job_would_be_routed_to(self, pool):
        gate_a = Gate()
        a = card(gate_a, "cuda:0", 24)
        b = card(success_script, "cuda:1", 24)
        manager = pool(a, b)
        holder = submit(manager, "y")
        gate_a.wait_started()
        first = submit(manager, "x")
        wait_for(first, {"succeeded"})
        gate_a.release.set()
        finish(manager, holder, first)
        identity = manager.identity_of("inline", "x", valid_workflow("x"))
        assert manager.route(identity) is manager.slots[1]
        b.cached_steps = ["gen"]
        a.commands.clear()
        b.commands.clear()

        assert manager.probe_cache(self.COMMAND) == ["gen"]

        assert "probe_cache" in types(b)
        assert "probe_cache" not in types(a)

    def test_a_named_slot_overrides_the_route(self, pool):
        a = card(success_script, "cuda:0", 24)
        b = card(success_script, "cuda:1", 24)
        manager = pool(a, b)
        a.ensure_worker()
        b.ensure_worker()
        a.cached_steps = ["from-a"]
        b.cached_steps = ["from-b"]

        assert manager.probe_cache(self.COMMAND, slot=manager.slots[1]) == ["from-b"]
        assert manager.probe_cache(self.COMMAND, slot=manager.slots[0]) == ["from-a"]


class TestMemoryPerCard:
    def two(self, pool, script_a=success_script, script_b=success_script):
        a = answering(card(script_a, "cuda:0", 24))
        b = answering(card(script_b, "cuda:1", 24))
        manager = pool(a, b)
        a.ensure_worker()
        b.ensure_worker()
        return manager, a, b

    def test_without_a_device_there_is_one_entry_per_card(self, pool):
        manager, _, _ = self.two(pool)

        status = manager.memory_status()

        assert [entry["device"] for entry in status["workers"]] == ["cuda:0", "cuda:1"]
        assert [entry["info"] for entry in status["workers"]] == [
            {"card": "cuda:0"},
            {"card": "cuda:1"},
        ]
        assert all(entry["live"] for entry in status["workers"])
        # The top level is the first card's reading, as ever
        assert status["info"] == {"card": "cuda:0"}

    def test_a_device_answers_for_that_card_alone(self, pool):
        manager, a, b = self.two(pool)

        status = manager.memory_status(device="cuda:1")

        assert status["device"] == "cuda:1"
        assert status["info"] == {"card": "cuda:1"}
        assert "workers" not in status
        assert types(a) == []

    def test_an_unknown_device_is_a_value_error(self, pool):
        manager, _, _ = self.two(pool)

        with pytest.raises(ValueError, match="cuda:9"):
            manager.memory_status(device="cuda:9")
        with pytest.raises(ValueError, match="cuda:9"):
            manager.clear_memory(device="cuda:9")

    def test_last_memory_is_kept_per_card(self, pool):
        manager, _, _ = self.two(pool)

        manager.memory_status()

        first, second = manager.slots
        assert first.last_memory == {"card": "cuda:0"}
        assert second.last_memory == {"card": "cuda:1"}
        assert manager.slots[0].last_memory == {"card": "cuda:0"}

        manager.clear_memory(device="cuda:1")
        assert first.last_memory == {"card": "cuda:0"}
        assert second.last_memory == {"card": "cuda:1", "cleared": True}

    def test_clearing_one_card_leaves_the_other_alone(self, pool):
        manager, a, b = self.two(pool)

        result = manager.clear_memory(device="cuda:1")

        assert result["cleared"] is True
        assert result["device"] == "cuda:1"
        assert types(b) == ["clear_memory"]
        assert types(a) == []

    def test_clearing_every_card_clears_each_idle_one(self, pool):
        manager, a, b = self.two(pool)

        result = manager.clear_memory()

        assert [entry["device"] for entry in result["workers"]] == ["cuda:0", "cuda:1"]
        assert all(entry["cleared"] for entry in result["workers"])
        assert types(a) == types(b) == ["clear_memory"]

    def test_a_named_card_running_a_job_is_refused_though_the_other_is_idle(self, pool):
        gate_b = Gate()
        manager, a, b = self.two(pool, script_b=gate_b)
        job = submit_on(manager, "busy", "cuda:1")
        gate_b.wait_started()
        wait_for(job, {"running"})
        assert job.device == "cuda:1 Test GPU"
        a.commands.clear()

        with pytest.raises(WorkerBusy, match="cuda:1"):
            manager.clear_memory(device="cuda:1")

        assert types(a) == []
        assert "clear_memory" not in types(b)
        gate_b.release.set()
        finish(manager, job)

    def test_clearing_every_card_reports_the_busy_one_and_clears_the_rest(self, pool):
        gate_b = Gate()
        manager, a, b = self.two(pool, script_b=gate_b)
        job = submit_on(manager, "busy", "cuda:1")
        gate_b.wait_started()
        wait_for(job, {"running"})

        result = manager.clear_memory()

        first, second = result["workers"]
        assert first["device"] == "cuda:0" and first["cleared"] is True
        assert second == {
            "device": "cuda:1",
            "cleared": False,
            "reason": "job_running",
            "job": job.id,
        }
        assert types(a) == ["clear_memory"]
        assert "clear_memory" not in types(b)
        gate_b.release.set()
        finish(manager, job)

    def test_every_card_busy_refuses_the_clear(self, pool):
        gate_a, gate_b = Gate(), Gate()
        manager, _, _ = self.two(pool, gate_a, gate_b)
        jobs = [submit_on(manager, "a", "cuda:0"), submit_on(manager, "b", "cuda:1")]
        gate_a.wait_started()
        gate_b.wait_started()

        with pytest.raises(WorkerBusy) as refused:
            manager.clear_memory()
        for job in jobs:
            assert job.id in str(refused.value)
        assert "cuda:0" in str(refused.value) and "cuda:1" in str(refused.value)

        gate_a.release.set()
        gate_b.release.set()
        finish(manager, *jobs)


class TestMemoryRoutes:
    @pytest.fixture
    def pooled(self, pool, tmp_path):
        from fastapi.testclient import TestClient

        from dw.server.app import create_app

        gate_b = Gate()
        a = answering(card(success_script, "cuda:0", 24))
        b = answering(card(gate_b, "cuda:1", 24))
        manager = pool(a, b)
        a.ensure_worker()
        b.ensure_worker()
        workflows = tmp_path / "workflows"
        workflows.mkdir()
        prompts = tmp_path / "prompts"
        prompts.mkdir()
        app = create_app(
            workflow_dir=str(workflows),
            output_dir=str(tmp_path / "outputs"),
            job_manager=manager,
            prompt_dir=str(prompts),
        )
        client = TestClient(app, base_url="http://localhost")
        yield client, manager, gate_b
        gate_b.release.set()

    def test_an_unknown_device_is_a_400(self, pooled):
        client, _, _ = pooled

        assert client.get("/api/memory", params={"device": "cuda:9"}).status_code == 400
        assert (
            client.post("/api/memory/clear", params={"device": "cuda:9"}).status_code
            == 400
        )

    def test_a_device_reads_that_card(self, pooled):
        client, _, _ = pooled

        body = client.get("/api/memory", params={"device": "cuda:1"}).json()
        everything = client.get("/api/memory").json()

        assert body["device"] == "cuda:1"
        assert [w["device"] for w in everything["workers"]] == ["cuda:0", "cuda:1"]

    def test_clearing_a_busy_card_is_a_409_though_the_other_is_idle(self, pooled):
        client, manager, gate_b = pooled
        job = submit_on(manager, "busy", "cuda:1")
        gate_b.wait_started()
        wait_for(job, {"running"})

        busy = client.post("/api/memory/clear", params={"device": "cuda:1"})
        idle = client.post("/api/memory/clear", params={"device": "cuda:0"})

        assert busy.status_code == 409
        assert idle.status_code == 200
        assert idle.json()["device"] == "cuda:0"


@pytest.mark.usefixtures("no_hub")
class TestPricedFor:
    def test_the_estimate_names_the_card_the_job_is_routed_to(self, pool, tmp_path):
        from fastapi.testclient import TestClient

        from dw.server.app import create_app

        a = card(success_script, "cuda:0", 24, name="First GPU")
        b = card(success_script, "cuda:1", 24, name="Second GPU")
        manager = pool(a, b)
        a.ensure_worker()
        b.ensure_worker()
        workflows = tmp_path / "workflows"
        workflows.mkdir()
        prompts = tmp_path / "prompts"
        prompts.mkdir()
        client = TestClient(
            create_app(
                workflow_dir=str(workflows),
                output_dir=str(tmp_path / "outputs"),
                job_manager=manager,
                prompt_dir=str(prompts),
            ),
            base_url="http://localhost",
        )

        def priced(name):
            answer = client.post(
                "/api/validate?sizes=false", json={"workflow": valid_workflow(name)}
            ).json()
            assert answer["valid"], answer
            return answer["plan"]["estimate"]["priced_for"]

        # Both warm with something else: the first card
        manager.slots[0].last_identity = ("inline", "other")
        manager.slots[1].last_identity = ("inline", "x")
        assert priced("unrelated") == "cuda:0 First GPU"
        # The card that last ran this workflow
        assert priced("x") == "cuda:1 Second GPU"

    def test_the_route_is_asked_with_the_need_admission_computed(
        self, pool, tmp_path, monkeypatch
    ):
        # One need for routing and dispatch: admission's, over the definition
        # the run executes - validate does not compute its own
        from fastapi.testclient import TestClient

        from dw.server import admission
        from dw.server.app import create_app

        manager = pool(card(success_script, "cuda:0", 24))
        workflows = tmp_path / "workflows"
        workflows.mkdir()
        prompts = tmp_path / "prompts"
        prompts.mkdir()
        client = TestClient(
            create_app(
                workflow_dir=str(workflows),
                output_dir=str(tmp_path / "outputs"),
                job_manager=manager,
                prompt_dir=str(prompts),
            ),
            base_url="http://localhost",
        )
        need = (12.5, "sentinel")
        monkeypatch.setattr(admission, "_vram_need", lambda *args: need)
        asked = []
        route = manager.route
        monkeypatch.setattr(
            manager,
            "route",
            lambda identity, n, device=None: asked.append(n) or route(identity, None),
        )

        answer = client.post(
            "/api/validate?sizes=false", json={"workflow": valid_workflow("x")}
        ).json()

        assert answer["valid"], answer
        assert asked == [need]


class TestLabelAndIdentityRules:
    def test_a_job_stores_its_ordinal_and_card_and_shows_them_as_one_label(self):
        from dw.server.job_record import Job

        job = Job({"workflow_name": "w"})
        assert (job.device_ordinal, job.device_card, job.device) == (None, None, None)

        job.device_ordinal, job.device_card = "cuda:1", "NVIDIA GeForce RTX 3090"
        assert job.device == "cuda:1 NVIDIA GeForce RTX 3090"

        job.device_ordinal, job.device_card = "cpu", None
        assert job.device == "cpu"

    def test_a_dispatched_job_takes_its_cards_fields(self, pool):
        manager = pool(card(success_script, "cuda:1", 24))

        job = submit(manager, "x")
        wait_for(job, {"succeeded"})

        assert (job.device_ordinal, job.device_card) == ("cuda:1", "Test GPU")

    def test_the_server_routes_by_the_identity_the_worker_caches_by(self):
        from dw.worker_protocol import workflow_identity

        assert (
            JobManager.identity_of("path", "/w/x.json", {"id": "x"})
            == (workflow_identity("path", "/w/x.json", {"id": "x"}))
            == ("path", "/w/x.json")
        )
        assert JobManager.identity_of("inline", None, {"id": "x"}) == (
            "inline",
            "x",
        )
        assert JobManager.identity_of("inline", None, None) == ("inline", None)


class TestCancelDuringLoading:
    def test_a_cancel_in_a_load_terminates_the_worker_and_cancels(
        self, pool, monkeypatch
    ):
        from dw.server import jobs as jobs_module

        monkeypatch.setattr(jobs_module, "CANCEL_GRACE_SECONDS", 0.1)
        gate = Gate()
        worker = card(gate, "cuda:0", 24)
        terminated = []
        worker.terminate_worker = lambda: (terminated.append(1), gate.release.set())
        manager = pool(worker)
        job = submit(manager, "loading")
        gate.wait_started()
        job.add_event({"event": "phase", "phase": "loading", "detail": "pipeline"})
        manager.cancel(job.id)
        assert job.summary()["cancel_requested"] is True
        wait_for(job, {"cancelled"})
        assert terminated

    def test_an_interruptible_phase_outlasts_the_load_grace(self, pool, monkeypatch):
        from dw.server import jobs as jobs_module

        monkeypatch.setattr(jobs_module, "CANCEL_GRACE_SECONDS", 0.1)
        gate = Gate()
        worker = card(gate, "cuda:0", 24)
        terminated = []
        worker.terminate_worker = lambda: terminated.append(1)
        manager = pool(worker)
        job = submit(manager, "denoising")
        gate.wait_started()
        job.add_event({"event": "phase", "phase": "generating"})
        manager.cancel(job.id)
        time.sleep(0.4)
        assert not terminated
        gate.release.set()
        wait_for(job, {"cancelled"})

    def test_a_step_that_never_ends_terminates_the_worker(self, pool, monkeypatch):
        """#1746: no checkpoint comes, so the longer grace frees the card."""
        from dw.server import jobs as jobs_module

        monkeypatch.setattr(jobs_module, "CANCEL_GRACE_SECONDS", 0.1)
        monkeypatch.setattr(jobs_module, "CANCEL_STEP_GRACE_SECONDS", 0.3)
        gate = Gate()
        worker = card(gate, "cuda:0", 24)
        terminated = []
        worker.terminate_worker = lambda: (terminated.append(1), gate.release.set())
        manager = pool(worker)
        job = submit(manager, "stuck")
        gate.wait_started()
        job.add_event({"event": "phase", "phase": "generating"})
        manager.cancel(job.id)
        wait_for(job, {"cancelled"})
        assert terminated == [1]
        assert any(
            "phase 'generating' after 0.3s" in e.get("message", "") for e in job.events
        )


def _ignore_sigterm_and_hang(ready):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    ready.set()
    while True:
        time.sleep(1)


def test_terminate_worker_kills_a_real_process_that_ignores_sigterm(monkeypatch):
    from dw import worker_manager

    monkeypatch.setattr(worker_manager, "WORKER_TERMINATE_TIMEOUT_SECONDS", 0.5)
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    process = context.Process(target=_ignore_sigterm_and_hang, args=(ready,))
    process.start()
    try:
        assert ready.wait(60)
        manager = worker_manager.WorkerManager()
        manager.worker_process = process
        manager.terminate_worker()
        process.join(timeout=10)
        assert not process.is_alive()
    finally:
        if process.is_alive():
            process.kill()


def test_a_worker_that_dies_under_a_requested_cancel_reads_as_cancelled(tmp_path):
    from dw.server import job_results
    from dw.server.job_record import Job

    class Dead:
        def get_result(self):
            raise RuntimeError("Worker process died while waiting for results")

        def crash_details(self):
            return "terminated"

        def mark_crashed(self):
            pass

    job = Job({"workflow_name": "w"})
    job.cancel_requested = True
    outcome = job_results.consume_results(job, Dead(), None, str(tmp_path), None)
    assert outcome == ("cancelled", None, None)


# ---------------------------------------------------------------- host RAM


GB = 1024


class TestHostRamGate:
    """#869: a job that fits a free card waits while the host's RAM can't hold
    it beside the running jobs, with the readings faked."""

    @pytest.fixture
    def host(self, monkeypatch):
        """The host's MemAvailable and each worker's RSS, as a test sets them."""
        readings = {"available_mb": 64 * GB, "rss": {}}
        monkeypatch.setattr(
            "dw.server.dispatch.host_memory_stats",
            lambda: (
                None
                if readings["available_mb"] is None
                else {"available_mb": readings["available_mb"]}
            ),
        )
        monkeypatch.setattr(
            "dw.server.dispatch._worker_rss_mb",
            lambda slot: readings["rss"].get(slot.device),
        )
        return readings

    @staticmethod
    def submit(manager, name, host_gb=None, vram_need=None):
        return manager.submit(
            admitted=admitted_for(manager, valid_workflow(name)),
            workflow=valid_workflow(name),
            vram_need=vram_need,
            host_ram_need=None if host_gb is None else (host_gb * GB, "observed", 1),
        )

    def _two_cards(self, pool):
        first, second = Gate(), Gate()
        manager = pool(card(first, "cuda:0", 24), card(second, "cuda:1", 24))
        return manager, first, second

    @staticmethod
    def queue_waits(job):
        return [e for e in job.events if e.get("event") == "queue_wait"]

    def test_a_job_the_host_cannot_hold_beside_the_running_one_is_held(
        self, pool, host
    ):
        manager, first_gate, second_gate = self._two_cards(pool)
        host["available_mb"] = 40 * GB
        running = self.submit(manager, "running", host_gb=30)
        first_gate.wait_started()
        host["rss"]["cuda:0"] = 30 * GB
        host["available_mb"] = 10 * GB

        held = self.submit(manager, "held", host_gb=30)
        assert wait_until(lambda: held.waiting_for is not None)
        assert held.status == "queued"
        assert held.waiting_for == (
            "waiting for host RAM: needs ~33 GB with its margin, ~7 GB free"
        )
        assert not second_gate.started.is_set()
        assert manager.get(held.id).summary()["waiting_for"] == held.waiting_for

        # The running job finishing is what frees the RAM and wakes dispatch
        host["available_mb"] = 40 * GB
        first_gate.release.set()
        wait_for(running, {"succeeded"})
        wait_for(held, {"running", "succeeded"})
        assert held.waiting_for is None
        assert "waiting_for" not in held.summary()
        second_gate.release.set()
        wait_for(held, {"succeeded"})

    def test_a_task_only_job_known_to_need_most_of_the_host_holds_the_next(
        self, pool, host, tmp_path
    ):
        # #2235: a task-only job's history gives it a figure like any other
        definition = {
            "id": "join",
            "steps": [{"name": "n", "task": {"command": "dissolve_videos"}}],
        }
        history = JobHistory(str(tmp_path / "history.sqlite"))
        earlier = Job({"workflow_name": "w", "arguments": {}, "definition": definition})
        earlier.id, earlier.status = "earlier", "succeeded"
        earlier.started_at, earlier.finished_at = 1.0, 2.0
        earlier.host_memory_job_peak_committed_mb = 50 * GB
        history.record(earlier)
        need = projected_peak(definition, {}, history)

        manager, first_gate, second_gate = self._two_cards(pool)
        host["available_mb"] = 64 * GB
        manager.submit(
            admitted=admitted_for(manager, valid_workflow("join")),
            workflow=valid_workflow("join"),
            host_ram_need=need,
        )
        first_gate.wait_started()
        host["rss"]["cuda:0"] = 2 * GB
        host["available_mb"] = 62 * GB

        held = self.submit(manager, "held", host_gb=30)
        assert wait_until(lambda: held.waiting_for is not None)
        assert held.status == "queued"
        assert not second_gate.started.is_set()
        first_gate.release.set()
        second_gate.release.set()
        wait_for(held, {"succeeded"})

    def test_a_running_job_with_no_projection_is_charged_its_own_peak(self, pool, host):
        # #2235: no history, but the run has reached 50 GB and may again
        manager, first_gate, second_gate = self._two_cards(pool)
        host["available_mb"] = 64 * GB
        running = self.submit(manager, "running")
        first_gate.wait_started()
        running.host_memory_job_peak_committed_mb = 50 * GB
        host["rss"]["cuda:0"] = 2 * GB
        host["available_mb"] = 62 * GB

        held = self.submit(manager, "held", host_gb=30)
        assert wait_until(lambda: held.waiting_for is not None)
        assert held.status == "queued"
        first_gate.release.set()
        second_gate.release.set()
        wait_for(held, {"succeeded"})

    def test_memory_freed_outside_dw_starts_the_held_job_on_the_recheck(
        self, pool, host, monkeypatch
    ):
        monkeypatch.setattr("dw.server.dispatch.HOST_RAM_RECHECK_SECONDS", 0.05)
        manager, first_gate, second_gate = self._two_cards(pool)
        self.submit(manager, "running", host_gb=10)
        first_gate.wait_started()
        host["rss"]["cuda:0"] = 10 * GB
        host["available_mb"] = 5 * GB
        held = self.submit(manager, "held", host_gb=20)
        assert wait_until(lambda: held.waiting_for is not None)

        # Nothing in dw wakes the dispatcher: only the timer sees this
        host["available_mb"] = 40 * GB
        second_gate.wait_started()
        wait_for(held, {"running"})

    def test_another_servers_running_job_holds_a_job_on_an_idle_pool(
        self, pool, host, monkeypatch
    ):
        # #1227: no job of this server's is running, but another dw.serve on
        # the host has claimed a heavy one it has yet to finish loading
        monkeypatch.setattr("dw.server.dispatch.HOST_RAM_RECHECK_SECONDS", 0.05)
        manager, first_gate, second_gate = self._two_cards(pool)
        other = HostClaims(directory=manager._host_claims().directory, pid=os.getppid())
        other.publish([(999999, 60 * GB)])
        host["available_mb"] = 40 * GB

        held = self.submit(manager, "held", host_gb=30)
        assert wait_until(lambda: held.waiting_for is not None)
        assert held.status == "queued"
        assert not first_gate.started.is_set()
        assert "waiting for host RAM" in held.waiting_for

        # The other server's job finishing withdraws its claim
        other.withdraw()
        first_gate.wait_started()
        wait_for(held, {"running"})

    def test_a_started_job_is_claimed_for_the_other_servers(self, pool, host):
        manager, first_gate, second_gate = self._two_cards(pool)
        for slot in manager.slots:
            slot.manager.pid = lambda: os.getpid()
        self.submit(manager, "running", host_gb=30)
        first_gate.wait_started()
        other = HostClaims(directory=manager._host_claims().directory, pid=os.getppid())
        assert [peak for peak, _ in other.foreign()] == [30 * GB]
        first_gate.release.set()

    def test_a_job_on_a_cold_worker_is_claimed_once_it_is_up(self, pool, host):
        # A cold card's worker is spawned in the job thread, after dispatch,
        # so the dispatch pass has no pid to claim it under; the claim is
        # published once ensure_worker returns, or the job runs unseen
        manager, first_gate, second_gate = self._two_cards(pool)
        for slot in manager.slots:
            up = {"pid": None}
            spawn = slot.manager.ensure_worker

            def ensure_worker(*args, _spawn=spawn, _up=up, **kwargs):
                _up["pid"] = os.getpid()
                return _spawn(*args, **kwargs)

            slot.manager.ensure_worker = ensure_worker
            slot.manager.pid = lambda _up=up: _up["pid"]
        self.submit(manager, "running", host_gb=30)
        first_gate.wait_started()
        other = HostClaims(directory=manager._host_claims().directory, pid=os.getppid())
        assert [peak for peak, _ in other.foreign()] == [30 * GB]
        first_gate.release.set()

    def test_a_smaller_job_starts_past_a_held_one(self, pool, host):
        gates = [Gate(), Gate(), Gate()]
        manager = pool(*(card(g, f"cuda:{i}", 24) for i, g in enumerate(gates)))
        self.submit(manager, "running", host_gb=10)
        gates[0].wait_started()
        host["rss"]["cuda:0"] = 10 * GB
        host["available_mb"] = 12 * GB

        big = self.submit(manager, "big", host_gb=30)
        small = self.submit(manager, "small", host_gb=4)
        wait_for(small, {"running"})
        assert big.status == "queued"
        assert big.waiting_for is not None
        assert small.waiting_for is None

    def test_a_job_queued_behind_busy_cards_says_so(self, pool, host):
        """#1355: every card busy -> waiting_for and one queue_wait event
        (gpu_busy), cleared when the job starts."""
        manager, first_gate, second_gate = self._two_cards(pool)
        self.submit(manager, "one")
        self.submit(manager, "two")
        first_gate.wait_started()
        second_gate.wait_started()
        queued = self.submit(manager, "behind")
        behind = self.submit(manager, "behind2")
        wait_for(queued, {"queued"})
        deadline = time.time() + 5
        while queued.waiting_for is None and time.time() < deadline:
            time.sleep(0.05)
        assert "behind 2 running jobs on every card" in queued.waiting_for
        assert "cuda:0" in queued.waiting_for and "cuda:1" in queued.waiting_for
        assert "0 queued job(s) ahead" in queued.waiting_for
        assert "cuda:0, 0 min in" in queued.waiting_for
        deadline = time.time() + 5
        while behind.waiting_for is None and time.time() < deadline:
            time.sleep(0.05)
        assert "1 queued job(s) ahead" in behind.waiting_for
        waits = self.queue_waits(queued)
        assert [w["reason"] for w in waits] == ["gpu_busy"]
        first_gate.release.set()
        second_gate.release.set()
        wait_for(queued, {"succeeded"})
        assert queued.waiting_for is None

    def test_a_job_alone_is_never_held(self, pool, host):
        host["available_mb"] = 1 * GB
        manager = pool(card(success_script, "cuda:0", 24))
        job = self.submit(manager, "alone", host_gb=200)
        wait_for(job, {"succeeded"})
        assert not self.queue_waits(job)

    def test_a_job_with_no_figure_is_never_held(self, pool, host):
        manager, first_gate, second_gate = self._two_cards(pool)
        self.submit(manager, "running", host_gb=30)
        first_gate.wait_started()
        host["available_mb"] = 0
        unknown = self.submit(manager, "unknown")
        second_gate.wait_started()
        wait_for(unknown, {"running"})
        assert not self.queue_waits(unknown)

    def test_no_host_reading_means_no_gate(self, pool, host):
        manager, first_gate, second_gate = self._two_cards(pool)
        self.submit(manager, "running", host_gb=30)
        first_gate.wait_started()
        host["available_mb"] = None
        job = self.submit(manager, "unread", host_gb=30)
        second_gate.wait_started()
        wait_for(job, {"running"})
        assert not self.queue_waits(job)

    def test_the_growth_a_still_loading_job_has_left_is_charged(self, pool, host):
        manager, first_gate, second_gate = self._two_cards(pool)
        self.submit(manager, "loading", host_gb=30)
        first_gate.wait_started()
        # 40 GB free now, but the loading job will take 25 GB more of it,
        # 28 GB with its margin
        host["rss"]["cuda:0"] = 5 * GB
        host["available_mb"] = 40 * GB
        held = self.submit(manager, "next", host_gb=20)
        assert wait_until(lambda: held.waiting_for is not None)
        assert held.waiting_for == (
            "waiting for host RAM: needs ~22 GB with its margin, ~12 GB free"
        )
        assert not second_gate.started.is_set()

    def test_the_idle_worker_it_would_reuse_counts_as_free(self, pool, host):
        manager, first_gate, second_gate = self._two_cards(pool)
        self.submit(manager, "running", host_gb=10)
        first_gate.wait_started()
        host["rss"] = {"cuda:0": 10 * GB, "cuda:1": 15 * GB}
        host["available_mb"] = 10 * GB
        job = self.submit(manager, "reuses", host_gb=20)
        second_gate.wait_started()
        wait_for(job, {"running"})

    def test_a_warm_idle_worker_on_another_card_is_released(
        self, pool, host, monkeypatch
    ):
        """#1407: nothing is running, but the other card's idle worker holds
        the RAM; the job is held, that worker is cleared, and the job starts."""
        monkeypatch.setattr("dw.server.dispatch.HOST_RAM_RECHECK_SECONDS", 0.02)
        manager, first_gate, second_gate = self._two_cards(pool)
        warm = self.submit(manager, "warm", host_gb=10)
        first_gate.wait_started()
        first_gate.release.set()
        wait_for(warm, {"succeeded"})
        host["rss"] = {"cuda:0": 60 * GB}
        host["available_mb"] = 20 * GB
        cleared = []

        def clear(slot, lock, timeout):
            cleared.append(slot.device)
            host["rss"] = {}
            host["available_mb"] = 80 * GB
            return {"device": slot.device, "cleared": True, "info": None}

        monkeypatch.setattr("dw.server.jobs.worker_memory.clear_slot", clear)
        job = self.submit(manager, "big", host_gb=69)
        second_gate.wait_started()
        wait_for(job, {"running"})
        assert cleared == ["cuda:0"]
        messages = [e["message"] for e in self.queue_waits(job)]
        assert any("releasing the warm idle worker on cuda:0" in m for m in messages)
        assert any("released the warm models on cuda:0" in m for m in messages)

    def test_a_released_worker_that_keeps_some_rss_no_longer_holds_the_job(
        self, pool, host, monkeypatch
    ):
        """#2246: clearing a worker empties it without ending it, so it keeps
        some RSS; with every idle worker released and nothing running, the job
        starts, since waiting longer cannot free more."""
        monkeypatch.setattr("dw.server.dispatch.HOST_RAM_RECHECK_SECONDS", 0.02)
        manager, first_gate, second_gate = self._two_cards(pool)
        warm = self.submit(manager, "warm", host_gb=10)
        first_gate.wait_started()
        first_gate.release.set()
        wait_for(warm, {"succeeded"})
        # The real clear_slot runs; the scripted worker only has to answer it
        idle = manager.slots[0].manager
        send = idle.send_command

        def answer(command):
            send(command)
            if command["type"] == "clear_memory":
                idle._results.put(
                    {
                        "type": "memory_cleared",
                        "request_id": command["request_id"],
                        "info": {},
                    }
                )

        idle.send_command = answer
        # The same before and after the clear, and never enough
        host["rss"] = {"cuda:0": 2 * GB}
        host["available_mb"] = 118 * GB

        job = self.submit(manager, "big", host_gb=110)
        second_gate.wait_started()
        wait_for(job, {"running"})

        messages = [e["message"] for e in self.queue_waits(job)]
        assert sum("released the warm models on cuda:0" in m for m in messages) == 1

    def test_the_event_fires_once_per_hold(self, pool, host, monkeypatch):
        monkeypatch.setattr("dw.server.dispatch.HOST_RAM_RECHECK_SECONDS", 0.02)
        manager, first_gate, second_gate = self._two_cards(pool)
        self.submit(manager, "running", host_gb=10)
        first_gate.wait_started()
        host["rss"]["cuda:0"] = 10 * GB
        host["available_mb"] = 5 * GB
        held = self.submit(manager, "held", host_gb=20)
        assert wait_until(lambda: held.waiting_for is not None)
        time.sleep(0.2)  # several rechecks, each still held
        waits = self.queue_waits(held)
        assert len(waits) == 1
        assert waits[0]["reason"] == "host_ram"
        assert waits[0]["message"] == held.waiting_for
        assert not held.warnings

    def test_cancel_clears_waiting_for_and_the_bookkeeping(self, pool, host):
        manager, first_gate, _ = self._two_cards(pool)
        self.submit(manager, "running", host_gb=10)
        first_gate.wait_started()
        host["rss"]["cuda:0"] = 10 * GB
        host["available_mb"] = 5 * GB
        held = self.submit(manager, "held", host_gb=20)
        assert wait_until(lambda: held.waiting_for is not None)
        assert manager.cancel(held.id) == "cancelled"
        assert held.waiting_for is None
        assert "waiting_for" not in held.summary()
        assert held.id not in manager._host_needs
