"""`plan.host_memory.concurrent`: how many runs like this one a multi-card
host's total RAM holds at once with the host-RAM gate's margin (#1909).

The gate (`dw/server/pool.py` host_ram_wait) holds a queued job whose need plus
margin is more than what is free, so on a host whose RAM holds one such run, a
second card does not shorten a batch. Validate says so before approval, from
the same figure and margin, and never refuses for it.
"""

import json
import os

import pytest
from fastapi.testclient import TestClient

from dw import host_memory
from dw.server.app import create_app
from dw.server.host_ram_need import concurrent_runs, concurrent_warning
from dw.server.jobs import JobManager
from dw.workspace import Workspace

from .test_host_ram_need import recorded_job
from .test_server import ScriptedWorkerManager, success_script, valid_workflow

GB = 1024
HOST_MB = 128 * GB


def block(need_gb):
    return {"projected_mb": need_gb * GB, "basis": "observed", "runs": 1}


class TestConcurrentRuns:
    def test_a_63_gb_need_on_two_cards_and_128_gb_runs_one_at_a_time(self):
        # 63 GB + 10% margin = ~69 GB; two of them are ~139 GB
        assert concurrent_runs(block(63), HOST_MB, 2) == 1

    def test_a_45_gb_need_fits_two(self):
        assert concurrent_runs(block(45), HOST_MB, 2) == 2

    def test_never_more_than_the_cards(self):
        assert concurrent_runs(block(10), HOST_MB, 2) == 2

    def test_never_below_one(self):
        # the gate never holds a job with nothing else running
        assert concurrent_runs(block(200), HOST_MB, 2) == 1

    def test_a_single_card_host_has_no_figure(self):
        assert concurrent_runs(block(63), HOST_MB, 1) is None

    def test_no_host_memory_has_no_figure(self):
        assert concurrent_runs(None, HOST_MB, 2) is None

    def test_an_unread_host_has_no_figure(self):
        assert concurrent_runs(block(63), None, 2) is None


class TestConcurrentWarning:
    def test_one_at_a_time_is_worded_from_figures(self):
        need = block(63) | {"concurrent": 1}
        warning = concurrent_warning(need, HOST_MB, 2)
        assert warning.startswith("runs one at a time on this host")
        assert "~69 GB of 128 GB host RAM with its margin" in warning
        assert "second card won't shorten a batch" in warning

    def test_no_warning_when_every_card_runs_one(self):
        assert concurrent_warning(block(45) | {"concurrent": 2}, HOST_MB, 2) is None

    def test_fewer_than_the_cards_but_more_than_one(self):
        warning = concurrent_warning(block(45) | {"concurrent": 2}, HOST_MB, 4)
        assert warning.startswith("runs at most 2 at a time")


@pytest.fixture
def server_with(tmp_path, monkeypatch):
    monkeypatch.setattr(
        host_memory, "host_memory_stats", lambda: {"total_mb": float(HOST_MB)}
    )

    def build(cards):
        root = Workspace(tmp_path / "studio", "flag").ensure()
        with open(os.path.join(root.workflows, "Heavy.json"), "w") as file:
            json.dump(valid_workflow("heavy"), file)
        manager = JobManager(
            root.outputs,
            worker_managers=[
                ScriptedWorkerManager(success_script) for _ in range(cards)
            ],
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
        return manager, TestClient(app, base_url="http://localhost")

    return build


def validate(manager, client, peak_mb=None):
    if peak_mb is not None:
        manager.history.record(recorded_job("a", valid_workflow("heavy"), peak_mb))
    with client:
        response = client.post("/api/validate", json={"workflow_path": "Heavy"})
    assert response.status_code == 200
    return response.json()


def one_at_a_time(result):
    return [w for w in result["warnings"] if w.startswith("runs one at a time")]


class TestValidate:
    def test_two_cards_and_a_63_gb_need_quote_one_at_a_time(self, server_with):
        result = validate(*server_with(2), peak_mb=63 * GB)
        assert result["valid"] is True
        assert result["plan"]["host_memory"]["concurrent"] == 1
        assert len(one_at_a_time(result)) == 1

    def test_two_cards_and_a_45_gb_need_quote_two_and_no_warning(self, server_with):
        result = validate(*server_with(2), peak_mb=45 * GB)
        assert result["plan"]["host_memory"]["concurrent"] == 2
        assert not one_at_a_time(result)

    def test_a_single_card_host_has_no_field(self, server_with):
        result = validate(*server_with(1), peak_mb=63 * GB)
        assert "concurrent" not in result["plan"]["host_memory"]
        assert not one_at_a_time(result)

    def test_no_host_memory_has_no_field(self, server_with):
        result = validate(*server_with(2))
        assert result["valid"] is True
        assert "host_memory" not in result["plan"]
        assert not one_at_a_time(result)
