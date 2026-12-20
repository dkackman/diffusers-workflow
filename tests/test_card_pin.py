"""#2062: a job pinned to one card waits for that card, is fit-checked against
it, survives a rerun, and reports `requested_device`."""

import pytest
from fastapi.testclient import TestClient

from dw.server import pool as pool_module
from dw.server.app import create_app
from dw.server.jobs import JobManager
from tests.test_server import admitted_for, success_script, valid_workflow
from tests import test_worker_pool
from tests.test_worker_pool import (
    Gate,
    answering,
    card,
    finish,
    wait_for,
    wait_until,
)

# The multi-card JobManager fixture of the pool tests
pool = test_worker_pool.pool


def submit_pinned(manager, name, device, vram_need=None, **extra):
    return manager.submit(
        admitted=admitted_for(manager, valid_workflow(name)),
        workflow=valid_workflow(name),
        vram_need=vram_need,
        device=manager.pin_for(device),
        **extra,
    )


def submit_plain(manager, name):
    return manager.submit(
        admitted=admitted_for(manager, valid_workflow(name)),
        workflow=valid_workflow(name),
    )


def queue_waits(job):
    return [e for e in job.events if e.get("event") == "queue_wait"]


class Admission:
    ok = True

    def __init__(self, vram_need):
        self.vram_need = vram_need


class TestPinnedDispatch:
    def two_cards(self, pool):
        gate_a, gate_b = Gate(), Gate()
        a = answering(card(gate_a, "cuda:0", 24))
        b = answering(card(gate_b, "cuda:1", 24))
        return pool(a, b), gate_a, gate_b

    def test_a_pinned_job_waits_for_its_card_while_the_other_is_free(self, pool):
        manager, gate_a, gate_b = self.two_cards(pool)
        holder = submit_plain(manager, "holder")
        gate_a.wait_started()
        wait_for(holder, {"running"})
        assert holder.device == "cuda:0 Test GPU"

        pinned = submit_pinned(manager, "pinned", "cuda:0")
        assert wait_until(lambda: pinned.wait_kind == "card_busy")
        assert pinned.waiting_for.startswith("waiting for cuda:0 (pinned)")
        assert holder.id in pinned.waiting_for
        # cuda:1 is free all the while, and the pinned job leaves it alone
        assert manager.slots[1].current_job_id is None
        assert pinned.status == "queued"
        assert not gate_b.started.is_set()

        gate_a.release.set()
        finish(manager, holder, pinned)
        assert pinned.device == "cuda:0 Test GPU"
        assert pinned.waiting_for is None and pinned.wait_kind is None

    def test_an_unpinned_job_behind_it_takes_the_free_card(self, pool):
        manager, gate_a, gate_b = self.two_cards(pool)
        holder = submit_plain(manager, "holder")
        gate_a.wait_started()
        pinned = submit_pinned(manager, "pinned", "cuda:0")
        behind = submit_plain(manager, "behind")

        gate_b.wait_started()
        wait_for(behind, {"running"})
        assert behind.device == "cuda:1 Test GPU"
        assert pinned.status == "queued"
        assert pinned.wait_kind == "card_busy"

        gate_a.release.set()
        gate_b.release.set()
        finish(manager, holder, pinned, behind)

    def test_one_queue_wait_event_per_hold(self, pool):
        manager, gate_a, gate_b = self.two_cards(pool)
        holder = submit_plain(manager, "holder")
        gate_a.wait_started()
        pinned = submit_pinned(manager, "pinned", "cuda:0")
        assert wait_until(lambda: pinned.wait_kind == "card_busy")
        # More dispatch passes while it waits: another job comes and goes
        other = submit_plain(manager, "other")
        gate_b.wait_started()
        gate_b.release.set()
        wait_for(other, {"succeeded"})
        waits = queue_waits(pinned)
        assert [w["reason"] for w in waits] == ["card_busy"]
        gate_a.release.set()
        finish(manager, holder, pinned)

    def test_a_pin_to_the_cold_card_beats_the_warm_one(self, pool):
        manager, gate_a, gate_b = self.two_cards(pool)
        holder = submit_plain(manager, "y")
        gate_a.wait_started()
        gate_b.release.set()
        warmer = submit_plain(manager, "x")
        wait_for(warmer, {"succeeded"})
        assert warmer.device == "cuda:1 Test GPU"
        gate_a.release.set()
        finish(manager, holder, warmer)
        assert manager.slots[1].warm_identity() is not None

        # Same workflow again: warm identity says cuda:1, the pin says cuda:0
        pinned = submit_pinned(manager, "x", "cuda:0")
        wait_for(pinned, {"succeeded"})
        assert pinned.device == "cuda:0 Test GPU"

    def test_a_pin_beats_the_preferred_card_of_a_rerun(self, pool):
        manager, gate_a, gate_b = self.two_cards(pool)
        gate_a.release.set()
        gate_b.release.set()
        pinned = submit_pinned(manager, "x", "cuda:0", preferred_device="cuda:1")
        wait_for(pinned, {"succeeded"})
        assert pinned.device == "cuda:0 Test GPU"

    def test_a_pin_is_forgotten_once_the_job_has_started(self, pool):
        manager, gate_a, gate_b = self.two_cards(pool)
        job = submit_pinned(manager, "x", "cuda:1")
        gate_b.wait_started()
        gate_b.release.set()
        finish(manager, job)
        assert job.id not in manager._pinned


class TestPinFit:
    def cards(self, pool):
        return pool(
            card(success_script, "cuda:0", 12, name="Small GPU"),
            card(success_script, "cuda:1", 48, name="Large GPU"),
        )

    def test_pool_check_fits_tests_the_pinned_card(self, pool):
        manager = self.cards(pool)
        need = Admission((20, True))
        # Fits the large card, so unpinned and pinned-large pass
        pool_module.check_fits(manager.slots, need)
        pool_module.check_fits(manager.slots, need, device="cuda:1")
        with pytest.raises(ValueError) as refusal:
            pool_module.check_fits(manager.slots, need, device="cuda:0")
        message = str(refusal.value)
        assert "pinned" in message
        assert "cuda:0 Small GPU" in message
        assert "more than any card here has" not in message

    def test_a_soft_need_is_let_through_a_small_pinned_card(self, pool):
        manager = self.cards(pool)
        manager.check_fits(Admission((20, False)), device="cuda:0")
        assert pool_module.pinned_unfit_message(manager.slots[0], None) is None
        assert pool_module.pinned_unfit_message(manager.slots[0], (20, False)) is None
        assert pool_module.pinned_unfit_message(manager.slots[0], (10, True)) is None
        assert pool_module.pinned_unfit_message(manager.slots[0], (20, True))

    def test_manager_check_fits_takes_the_pin(self, pool):
        manager = self.cards(pool)
        manager.check_fits(Admission((20, True)))
        with pytest.raises(ValueError, match="cuda:0 Small GPU"):
            manager.check_fits(Admission((20, True)), device="cuda:0")

    def test_an_inadmissible_request_still_names_what_admission_refused(self, pool):
        manager = self.cards(pool)

        class Refused(Admission):
            ok = False

            def message(self):
                return "not admissible"

        with pytest.raises(ValueError) as refusal:
            manager.check_fits(Refused((20, True)), device="cuda:0")
        assert str(refusal.value).startswith("not admissible; ")
        assert "cuda:0 Small GPU" in str(refusal.value)

    def test_pin_for(self, pool):
        manager = self.cards(pool)
        assert manager.pin_for(None) is None
        assert manager.pin_for("  ") is None
        assert manager.pin_for(" cuda:1 ") == "cuda:1"
        with pytest.raises(ValueError, match="its cards are cuda:0, cuda:1"):
            manager.pin_for("cuda:7")
        with pytest.raises(ValueError):
            manager.pin_for("banana")


def make_client(pool, tmp_path, *capacities):
    manager = pool(
        *(
            card(success_script, f"cuda:{i}", capacity, name=f"GPU {i}")
            for i, capacity in enumerate(capacities)
        )
    )
    return client_for(manager, tmp_path), manager


def client_for(manager, tmp_path):
    (tmp_path / "workflows").mkdir(exist_ok=True)
    app = create_app(
        workflow_dir=str(tmp_path / "workflows"),
        output_dir=str(tmp_path / "outputs"),
        job_manager=manager,
    )
    return TestClient(app, base_url="http://localhost")


def needs_18_gb():
    workflow = valid_workflow("needs_18")
    workflow["variables"]["n"] = 18
    workflow["vram_estimate"] = {
        "voxel_variables": ["n"],
        "base_gb": 0,
        "bytes_per_voxel": 1024**3,
    }
    return workflow


class TestPinRoute:
    @pytest.mark.parametrize("device", ["cuda:5", "banana"])
    def test_an_unknown_card_is_a_400_naming_the_cards(self, pool, tmp_path, device):
        client, manager = make_client(pool, tmp_path, 24, 24)
        with client:
            response = client.post(
                "/api/jobs", json={"workflow": valid_workflow(), "device": device}
            )
            assert response.status_code == 400
            assert "cuda:0, cuda:1" in response.text
            assert manager.jobs == {}
            assert client.get("/api/jobs").json()["jobs"] == []

    def test_a_pinned_job_is_queued_with_its_card(self, pool, tmp_path):
        client, manager = make_client(pool, tmp_path, 24, 24)
        with client:
            response = client.post(
                "/api/jobs", json={"workflow": valid_workflow(), "device": " cuda:1 "}
            )
            assert response.status_code == 201, response.text
            body = response.json()
            assert body["requested_device"] == "cuda:1"
            job = manager.jobs[body["id"]]
            assert job.spec["device"] == "cuda:1"
            wait_for(job, {"succeeded"})
            assert job.device == "cuda:1 GPU 1"

    def test_a_blank_pin_is_no_pin(self, pool, tmp_path):
        client, manager = make_client(pool, tmp_path, 24)
        with client:
            body = client.post(
                "/api/jobs", json={"workflow": valid_workflow(), "device": "  "}
            ).json()
            assert body["requested_device"] is None
            assert "device" not in manager.jobs[body["id"]].spec

    def test_a_job_too_big_for_the_pinned_card_is_a_400(
        self, pool, tmp_path, monkeypatch
    ):
        monkeypatch.setattr("dw.validation.device_capacity_gb", lambda: 12.0)
        client, manager = make_client(pool, tmp_path, 12, 24)
        with client:
            ok = client.post("/api/jobs", json={"workflow": needs_18_gb()})
            assert ok.status_code == 201, ok.text
            before = len(manager.jobs)

            pinned = client.post(
                "/api/jobs", json={"workflow": needs_18_gb(), "device": "cuda:0"}
            )
            assert pinned.status_code == 400
            assert "cuda:0 GPU 0" in pinned.text and "pinned" in pinned.text
            assert len(manager.jobs) == before

            big = client.post(
                "/api/jobs", json={"workflow": needs_18_gb(), "device": "cuda:1"}
            )
            assert big.status_code == 201, big.text


class TestPinRerun:
    def test_a_rerun_copies_the_pin(self, pool, tmp_path):
        client, manager = make_client(pool, tmp_path, 24, 24)
        with client:
            original = client.post(
                "/api/jobs", json={"workflow": valid_workflow("r"), "device": "cuda:1"}
            ).json()["id"]
            wait_for(manager.jobs[original], {"succeeded"})
            response = client.post(f"/api/jobs/{original}/rerun")
            assert response.status_code == 201, response.text
            rerun = manager.jobs[response.json()["id"]]
            assert rerun.spec["device"] == "cuda:1"
            assert response.json()["requested_device"] == "cuda:1"
            wait_for(rerun, {"succeeded"})
            assert rerun.device == "cuda:1 GPU 1"

    def test_a_rerun_of_an_unpinned_job_stays_unpinned(self, pool, tmp_path):
        client, manager = make_client(pool, tmp_path, 24, 24)
        with client:
            original = client.post(
                "/api/jobs", json={"workflow": valid_workflow("r")}
            ).json()["id"]
            wait_for(manager.jobs[original], {"succeeded"})
            rerun = client.post(f"/api/jobs/{original}/rerun").json()
            assert rerun["requested_device"] is None
            assert "device" not in manager.jobs[rerun["id"]].spec

    def test_a_rerun_whose_card_is_gone_is_refused(self, pool, tmp_path):
        client, manager = make_client(pool, tmp_path, 24, 24)
        with client:
            original = client.post(
                "/api/jobs", json={"workflow": valid_workflow("r"), "device": "cuda:1"}
            ).json()["id"]
            wait_for(manager.jobs[original], {"succeeded"})
            history_path = manager.history.db_path

        # The server restarts with one card: the original is only in history
        smaller = JobManager(
            str(tmp_path / "outputs"),
            worker_managers=[card(success_script, "cuda:0", 24)],
            history_path=str(history_path),
        )
        try:
            with client_for(smaller, tmp_path) as client:
                response = client.post(f"/api/jobs/{original}/rerun")
                assert response.status_code == 400
                assert "no worker on cuda:1" in response.text
                assert "cuda:0" in response.text
                assert len(smaller.jobs) == 0
                with pytest.raises(ValueError, match="no worker on cuda:1"):
                    smaller.rerun(original, admitted=None)
        finally:
            smaller.shutdown()


class TestRequestedDevice:
    def test_summary_names_the_pin_or_null(self, pool):
        manager = pool(
            card(success_script, "cuda:0", 24), card(success_script, "cuda:1", 24)
        )
        pinned = submit_pinned(manager, "p", "cuda:1")
        plain = submit_plain(manager, "q")
        assert pinned.summary()["requested_device"] == "cuda:1"
        assert plain.summary()["requested_device"] is None
        finish(manager, pinned, plain)
        assert pinned.summary()["requested_device"] == "cuda:1"

    def test_history_list_and_detail_carry_it(self, pool, tmp_path):
        client, manager = make_client(pool, tmp_path, 24, 24)
        with client:
            pinned = client.post(
                "/api/jobs", json={"workflow": valid_workflow("p"), "device": "cuda:1"}
            ).json()["id"]
            plain = client.post(
                "/api/jobs", json={"workflow": valid_workflow("q")}
            ).json()["id"]
            wait_for(manager.jobs[pinned], {"succeeded"})
            wait_for(manager.jobs[plain], {"succeeded"})
            history_path = manager.history.db_path

        # A restart: neither job is in memory, only history
        fresh = JobManager(
            str(tmp_path / "outputs"),
            worker_managers=[
                card(success_script, "cuda:0", 24),
                card(success_script, "cuda:1", 24),
            ],
            history_path=str(history_path),
        )
        try:
            with client_for(fresh, tmp_path) as client:
                listed = {j["id"]: j for j in client.get("/api/jobs").json()["jobs"]}
                assert listed[pinned]["historical"] is True
                assert listed[pinned]["requested_device"] == "cuda:1"
                assert listed[plain]["requested_device"] is None
                assert (
                    client.get(f"/api/jobs/{pinned}").json()["requested_device"]
                    == "cuda:1"
                )
                assert (
                    client.get(f"/api/jobs/{plain}").json()["requested_device"] is None
                )
        finally:
            fresh.shutdown()
