"""The host-RAM need a run is projected to hold (#869, #909).

`memory_key` names what decides a run's footprint (pipelines, quantization,
offload, arguments resolved); `JobHistory` stores it per run; `projected_peak`
prefers the observed peak of this machine's successful runs with that key over
the fit from the workflow's own history; validate reports it as
`plan.host_memory`.
"""

import copy
import json
import os
import sqlite3
import struct
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from dw import plan_children, quantized_cache
from dw.arguments import realize_args
from dw.component_load import names_to_load
from dw.host_ram_declared import _quantized_loads, composed_too_small
from dw.pipeline_processors.config_objects import (
    create_quantization_config,
    get_load_components_arguments,
)
from dw.preferences import skip_reason
from dw.presets import effective_variables
from dw.variables import replace_variables
from dw.workflow import Workflow

from dw.host_memory_projection import host_memory_warnings, projected_mb
from dw.server.admission import _refuse_for_small_host
from dw.server.app import create_app
from dw import host_memory
from dw.host_memory import HostClaims
from dw.server.host_ram_need import (
    declared_mb,
    host_memory_block,
    host_too_small,
    memory_key,
    projected_peak,
)
from dw.server.job_history import JobHistory
from dw.server.job_record import SUCCEEDED, Job
from dw.server.jobs import JobManager
from dw.workspace import Workspace

from .test_server import ScriptedWorkerManager, success_script, valid_workflow

TEMPLATE = "workflows/templates/minimax/reference-to-video.json"
WORKFLOWS = os.path.abspath("workflows")


def template():
    with open(TEMPLATE) as file:
        return json.load(file)


def pipeline_step(definition):
    return next(step for step in definition["steps"] if "pipeline" in step)


def recorded_job(job_id, definition, peak, status=SUCCEEDED, arguments=None):
    job = Job(
        {
            "workflow_name": "w",
            "catalog_name": "w",
            "arguments": arguments or {},
            "definition": definition,
        }
    )
    job.id = job_id
    job.status = status
    job.started_at = 10.0
    job.finished_at = 70.0
    job.host_memory_job_peak_rss_mb = peak
    return job


def task_only(command, **arguments):
    return {
        "id": "tasks",
        "steps": [{"name": "n", "task": {"command": command, "arguments": arguments}}],
    }


def fit_rows(*peaks):
    return [{"host_memory_job_peak_rss_mb": peak, "arguments": "{}"} for peak in peaks]


class TestMemoryKey:
    def test_the_template_has_a_key(self):
        assert memory_key(template()) is not None

    def test_a_renamed_copy_has_the_same_key(self):
        definition = template()
        renamed = copy.deepcopy(definition)
        renamed["id"] = "SomethingElse"
        renamed["name"] = "something-else"

        assert memory_key(renamed) == memory_key(definition)

    def test_an_inline_copy_without_its_metadata_has_the_same_key(self):
        definition = template()
        inline = copy.deepcopy(definition)
        for field in ("id", "name", "description", "summary", "cost", "cost_drivers"):
            inline.pop(field, None)

        assert memory_key(inline) == memory_key(definition)

    def test_a_different_weights_dtype_is_a_different_key(self):
        definition = template()
        assert "weights_dtype" in definition["variables"]

        int4 = memory_key(definition, {"weights_dtype": "{int4}"})
        int8 = memory_key(definition, {"weights_dtype": "{int8}"})

        assert int4 is not None and int8 is not None
        assert int4 != int8

    def test_a_different_offload_is_a_different_key(self):
        definition = valid_workflow("offload")
        offloaded = copy.deepcopy(definition)
        pipeline_step(offloaded)["pipeline"]["configuration"]["offload"] = "model"

        assert memory_key(offloaded) != memory_key(definition)

    def test_a_different_group_offload_setting_changes_the_template_key(self):
        definition = template()
        changed = copy.deepcopy(definition)
        text = json.dumps(changed).replace("block_level", "leaf_level")
        assert text != json.dumps(changed)

        assert memory_key(json.loads(text)) != memory_key(definition)

    def test_a_task_only_definition_is_keyed_by_its_commands(self):
        key = memory_key(task_only("dissolve_videos", videos=["a", "b"]))

        assert key is not None
        # inputs and the workflow's name are not in the key
        renamed = task_only("dissolve_videos", videos=["c"])
        renamed["id"] = "other"
        assert memory_key(renamed) == key
        assert memory_key(task_only("normalize_audio")) != key
        assert memory_key(task_only("dissolve_videos", model_name="m")) != key

    def test_a_definition_composing_a_child_or_doing_nothing_has_no_key(self):
        composed = task_only("dissolve_videos")
        composed["steps"].append({"name": "c", "workflow": {"path": "builtin:x.json"}})

        assert memory_key(composed) is None
        assert memory_key({"id": "empty", "steps": []}) is None

    def test_a_task_only_run_is_projected_from_its_committed_peak(self, tmp_path):
        definition = task_only("dissolve_videos")
        history = JobHistory(str(tmp_path / "jobs.sqlite"))
        # A warm worker that never raised its RSS high-water mark records the
        # sampled committed peak alone (#2235)
        job = recorded_job("a", definition, None)
        job.host_memory_job_peak_committed_mb = 120000
        history.record(job)

        assert projected_peak(definition, {}, history) == (120000, "observed", 1)

    def test_an_undeclared_variable_has_no_key(self):
        definition = template()
        definition["variables"].pop("weights_dtype")

        assert memory_key(definition) is None


class TestProjectedPeak:
    def test_an_observed_peak_beats_the_fit(self, tmp_path):
        definition = template()
        history = JobHistory(str(tmp_path / "jobs.sqlite"))
        history.record(recorded_job("a", definition, 50000))
        history.record(recorded_job("b", definition, 60000))
        rows = fit_rows(1000, 2000)
        entries = {"references": 2}
        assert projected_mb(definition, entries, rows) is not None

        need = projected_peak(definition, {}, history, rows=rows, list_entries=entries)

        assert need == (60000, "observed", 2)

    def test_a_renamed_run_shares_the_templates_observed_history(self, tmp_path):
        definition = template()
        renamed = copy.deepcopy(definition)
        renamed["id"] = "Renamed"
        history = JobHistory(str(tmp_path / "jobs.sqlite"))
        history.record(recorded_job("a", renamed, 42000))

        assert projected_peak(definition, {}, history) == (42000, "observed", 1)

    def test_the_fit_answers_when_nothing_was_observed(self, tmp_path):
        history = JobHistory(str(tmp_path / "jobs.sqlite"))
        rows = fit_rows(30000, 40000) + [
            {"host_memory_job_peak_rss_mb": None, "arguments": "{}"}
        ]

        need = projected_peak(
            template(), {}, history, rows=rows, list_entries={"references": 3}
        )

        assert need == (40000, "fit", 2)

    def test_no_figure_without_history_or_rows(self, tmp_path):
        history = JobHistory(str(tmp_path / "jobs.sqlite"))

        assert projected_peak(template(), {}, history) is None
        assert projected_peak(template(), {}, None) is None

    def test_a_failed_run_is_not_observed(self, tmp_path):
        definition = template()
        history = JobHistory(str(tmp_path / "jobs.sqlite"))
        history.record(recorded_job("a", definition, 99000, status="failed"))

        assert history.peaks_for_key(memory_key(definition)) == []
        assert projected_peak(definition, {}, history) is None

    def test_a_run_without_a_peak_is_not_observed(self, tmp_path):
        definition = template()
        history = JobHistory(str(tmp_path / "jobs.sqlite"))
        history.record(recorded_job("a", definition, None))

        assert history.peaks_for_key(memory_key(definition)) == []

    def test_another_key_is_not_observed(self, tmp_path):
        definition = template()
        history = JobHistory(str(tmp_path / "jobs.sqlite"))
        history.record(recorded_job("a", definition, 50000))

        other = projected_peak(definition, {"weights_dtype": "{int8}"}, history)

        assert other is None


def shots_definition(released=False):
    """A for_each over a shot list, holding its pipeline resident across the
    list (the accumulating shape) unless `released`."""
    step = {
        "name": "shot",
        "for_each": "variable:shots",
        "pipeline": {
            "configuration": {"component_type": "ModularPipeline"},
            "from_pretrained_arguments": {"model_name": "acme/video"},
        },
        "run": {"prompt": "item:prompt"},
    }
    if released:
        step["release_pipeline"] = True
    return {
        "id": "shots",
        "variables": {"shots": [{"prompt": "a"}]},
        "steps": [step],
    }


def shot_rows(*runs):
    """Fit rows of (shot count, peak MB)."""
    return [
        {
            "host_memory_job_peak_rss_mb": peak,
            "arguments": json.dumps({"shots": [{"prompt": "p"}] * count}),
        }
        for count, peak in runs
    ]


class TestALongerListThanObserved:
    """#910: the memory key leaves list length out, so for an accumulating
    shape the observed max (from shorter lists) under-projects a longer one;
    the fit's growth is taken when it is the larger, so dispatch, the plan's
    host_memory and validate's warning agree."""

    def _history(self, tmp_path, definition):
        history = JobHistory(str(tmp_path / "jobs.sqlite"))
        for job_id, count, peak in (("a", 2, 20000), ("b", 4, 30000)):
            history.record(
                recorded_job(
                    job_id,
                    definition,
                    peak,
                    arguments={"shots": [{"prompt": "p"}] * count},
                )
            )
        return history

    def test_an_accumulating_list_takes_the_larger_fit(self, tmp_path):
        definition = shots_definition()
        history = self._history(tmp_path, definition)
        rows = shot_rows((2, 20000), (4, 30000))

        need = projected_peak(
            definition,
            {"shots": [{"prompt": "p"}] * 8},
            history,
            rows=rows,
            list_entries={"shots": 8},
        )

        assert need == (50000, "fit", 2)
        warnings = host_memory_warnings(definition, {"shots": 8}, rows, 40000)
        assert warnings and "~50000 MB" in warnings[0]

    def test_a_list_inside_the_observed_range_keeps_the_observed_max(self, tmp_path):
        definition = shots_definition()
        history = self._history(tmp_path, definition)

        need = projected_peak(
            definition,
            {"shots": [{"prompt": "p"}] * 3},
            history,
            rows=shot_rows((2, 20000), (4, 30000)),
            list_entries={"shots": 3},
        )

        assert need == (30000, "observed", 2)

    def test_a_released_list_keeps_the_observed_max(self, tmp_path):
        definition = shots_definition(released=True)
        history = self._history(tmp_path, definition)

        need = projected_peak(
            definition,
            {"shots": [{"prompt": "p"}] * 8},
            history,
            rows=shot_rows((2, 20000), (4, 30000)),
            list_entries={"shots": 8},
        )

        assert need == (30000, "observed", 2)


def old_shape_database(path):
    """A jobs.sqlite from before the memory_key column, holding one successful
    run with a peak."""
    with sqlite3.connect(path) as connection:
        connection.execute("""CREATE TABLE jobs (
                id TEXT PRIMARY KEY, workflow TEXT, status TEXT,
                created_at REAL, started_at REAL, finished_at REAL,
                arguments TEXT, spec TEXT, manifest TEXT, warnings TEXT,
                error TEXT, events TEXT, host_memory_job_peak_rss_mb REAL
            )""")
        connection.execute(
            "INSERT INTO jobs (id, workflow, status, arguments, spec, manifest,"
            " events, host_memory_job_peak_rss_mb) VALUES (?,?,?,?,?,?,?,?)",
            ("old", "w", SUCCEEDED, "{}", "{}", "[]", "[]", 77000.0),
        )


class TestMigration:
    def test_a_row_from_before_the_column_counts_as_no_data(self, tmp_path):
        path = str(tmp_path / "jobs.sqlite")
        old_shape_database(path)

        history = JobHistory(path)

        with sqlite3.connect(path) as connection:
            columns = [row[1] for row in connection.execute("PRAGMA table_info(jobs)")]
            (key,) = connection.execute("SELECT memory_key FROM jobs").fetchone()
        assert "memory_key" in columns
        assert key is None
        assert history.peaks_for_key(memory_key(template())) == []
        assert projected_peak(template(), {}, history) is None

    def test_opening_a_migrated_database_again_is_harmless(self, tmp_path):
        path = str(tmp_path / "jobs.sqlite")
        old_shape_database(path)
        JobHistory(path)

        JobHistory(path)

        with sqlite3.connect(path) as connection:
            columns = [row[1] for row in connection.execute("PRAGMA table_info(jobs)")]
        assert columns.count("memory_key") == 1


class TestHostMemoryBlock:
    def test_no_need_is_no_block(self):
        assert host_memory_block(None) is None

    def test_the_figure_is_rounded(self):
        assert host_memory_block((61234.6, "observed", 2)) == {
            "projected_mb": 61235,
            "basis": "observed",
            "runs": 2,
        }


@pytest.fixture
def server(tmp_path):
    root = Workspace(tmp_path / "studio", "flag").ensure()
    with open(os.path.join(root.workflows, "Heavy.json"), "w") as file:
        json.dump(valid_workflow("heavy"), file)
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
    return manager, TestClient(app, base_url="http://localhost")


def validate(client):
    response = client.post("/api/validate", json={"workflow_path": "Heavy"})
    assert response.status_code == 200
    return response.json()


class TestValidateRoute:
    def test_no_history_has_no_host_memory_in_the_plan(self, server):
        manager, client = server
        with client:
            result = validate(client)

        assert result["valid"] is True
        assert "host_memory" not in result["plan"]

    def test_an_observed_run_is_the_plans_host_memory(self, server):
        manager, client = server
        manager.history.record(recorded_job("a", valid_workflow("heavy"), 51234.4))
        with client:
            result = validate(client)

        assert result["plan"]["host_memory"] == {
            "projected_mb": 51234,
            "basis": "observed",
            "runs": 1,
        }


class TestCommittedPeak:
    """A worker's RSS counts the checkpoint pages it maps (RssFile) - page
    cache the kernel can drop and a second worker mapping the same weights
    shares, which MemAvailable already counts as free. An H3 chain peaked at
    ~122 GB RSS with ~43 GB of it committed (RssAnon), so the gate held every
    queued H3 job for a figure three times what it would take."""

    def test_the_committed_peak_is_the_need(self, tmp_path):
        definition = template()
        history = JobHistory(str(tmp_path / "jobs.sqlite"))
        job = recorded_job("a", definition, 122000)
        job.host_memory_job_peak_committed_mb = 43000
        history.record(job)

        assert projected_peak(definition, {}, history) == (43000, "observed", 1)

    def test_runs_that_measured_it_supersede_rss_only_rows(self, tmp_path):
        definition = template()
        history = JobHistory(str(tmp_path / "jobs.sqlite"))
        history.record(recorded_job("old", definition, 122000))
        job = recorded_job("new", definition, 120000)
        job.host_memory_job_peak_committed_mb = 44000
        history.record(job)

        assert history.peaks_for_key(memory_key(definition)) == [44000]

    def test_rss_only_history_still_answers(self, tmp_path):
        definition = template()
        history = JobHistory(str(tmp_path / "jobs.sqlite"))
        history.record(recorded_job("old", definition, 122000))

        assert history.peaks_for_key(memory_key(definition)) == [122000]


class TestRecordRunMemory:
    def test_the_committed_peak_is_the_largest_committed_reading(self):
        from dw.server.job_results import record_run_memory

        class Slot:
            last_memory = None

        job = recorded_job("a", template(), None)
        for committed in (5000, 43000, 30000):
            record_run_memory(
                job,
                # RssAnon alone is not the committed figure: shmem and the
                # driver's pinned pages are in host_memory_committed_mb
                {"host_memory_committed_mb": committed, "host_memory_rss_anon_mb": 1},
                Slot(),
                lambda info, slot: None,
            )

        assert job.host_memory_job_peak_committed_mb == 43000


class TestWorkerCommittedRss:
    def test_a_workers_committed_rss_leaves_out_its_mapped_files(self, tmp_path):
        from dw.host_memory import committed_rss_mb

        status = tmp_path / "status"
        status.write_text(
            "VmRSS:\t108026044 kB\nRssAnon:\t42561384 kB\nRssFile:\t64928348 kB\n"
        )

        assert committed_rss_mb(None, status_path=str(status)) == pytest.approx(
            42561384 / 1024
        )


class TestTheFitOnCommittedHistory:
    """The fit is a list run's projection from the workflow's own rows, and
    those rows carried only RSS: an accumulating list's fit on ~122 GB-RSS
    runs beat the ~43 GB committed observed max and became the need again,
    a comparison of two bases. Once a row has the committed peak, the fit
    reads committed rows."""

    def _history(self, tmp_path, definition):
        history = JobHistory(str(tmp_path / "jobs.sqlite"))
        for job_id, count, rss, committed in (
            ("a", 2, 100000, 20000),
            ("b", 4, 120000, 30000),
        ):
            job = recorded_job(
                job_id, definition, rss, arguments={"shots": [{"prompt": "p"}] * count}
            )
            job.host_memory_job_peak_committed_mb = committed
            history.record(job)
        return history

    def test_a_list_runs_fit_reads_committed_rows(self, tmp_path):
        definition = shots_definition()
        history = self._history(tmp_path, definition)
        rows = [
            {**row, "host_memory_job_peak_committed_mb": committed}
            for row, committed in zip(
                shot_rows((2, 100000), (4, 120000)), (20000, 30000)
            )
        ]

        need = projected_peak(
            definition,
            {"shots": [{"prompt": "p"}] * 8},
            history,
            rows=rows,
            list_entries={"shots": 8},
        )

        # committed: 20000 at 2, 30000 at 4 -> 50000 at 8 (RSS would be 160000)
        assert need == (50000, "fit", 2)

    def test_the_history_rows_carry_the_committed_peak(self, tmp_path):
        definition = shots_definition()
        history = self._history(tmp_path, definition)

        rows = next(iter(history.finished_runs().values()))

        assert sorted(r["host_memory_job_peak_committed_mb"] for r in rows) == [
            20000,
            30000,
        ]

    def test_rss_only_rows_still_fit_on_rss(self):
        definition = shots_definition()
        fit = projected_mb(
            definition, {"shots": 8}, shot_rows((2, 100000), (4, 120000))
        )
        assert fit == {
            "projected_mb": 160000,
            "runs": 2,
            "field": "host_memory_job_peak_rss_mb",
        }

    def test_a_fit_on_another_basis_than_the_keys_peaks_does_not_win(self, tmp_path):
        # The workflow's rows read RSS (160000 at 8 shots); the key's own
        # runs read committed (30000). An RSS fit over a committed max would
        # over-project by the page cache - the observed figure answers
        definition = shots_definition()
        history = self._history(tmp_path, definition)
        need = projected_peak(
            definition,
            {"shots": [{"prompt": "p"}] * 8},
            history,
            rows=shot_rows((2, 100000), (4, 120000)),
            list_entries={"shots": 8},
        )
        assert need == (30000, "observed", 2)


class TestHostRamMargin:
    """The stored peak is the largest of readings taken at phase boundaries,
    a lower bound on the true peak, so the gate keeps a margin above it."""

    def test_a_need_that_only_just_fits_waits_for_its_margin(self):
        from dw.server.pool import host_ram_wait

        # 40 GB need, 42 GB free: inside the 10% margin
        assert host_ram_wait(40 * 1024, 42 * 1024, [(None, None)]) is not None
        assert host_ram_wait(40 * 1024, 45 * 1024, [(None, None)]) is None

    def test_a_small_need_keeps_the_minimum_margin(self):
        from dw.server.pool import HOST_RAM_MARGIN_MIN_MB, host_ram_wait

        need = 4 * 1024
        free = need + HOST_RAM_MARGIN_MIN_MB - 1
        assert host_ram_wait(need, free, [(None, None)]) is not None
        assert host_ram_wait(need, free + 2, [(None, None)]) is None

    def test_a_running_jobs_peak_is_charged_with_its_margin(self):
        from dw.server.pool import host_ram_wait

        # The running job sits at its recorded 30 GB peak, which is a lower
        # bound: 3 GB more of growth is charged, so 46 GB available is 43 GB
        # free against the 44 GB the 40 GB need takes with its own margin
        need = 40 * 1024
        assert host_ram_wait(need, 46 * 1024, [(30 * 1024, 30 * 1024)]) is not None
        assert host_ram_wait(need, 48 * 1024, [(30 * 1024, 30 * 1024)]) is None

    def test_the_margin(self):
        from dw.server.pool import with_margin

        assert with_margin(100 * 1024) == 110 * 1024
        assert with_margin(1024) == 1024 + 2048


class TestDispatchWorkerReading:
    def test_a_slots_worker_is_read_as_committed_memory(self, monkeypatch):
        from dw.server import dispatch

        asked = []
        monkeypatch.setattr(
            dispatch,
            "committed_rss_mb",
            lambda pid, device=True: asked.append((pid, device)) or 43000.0,
        )

        class Manager:
            def pid(self):
                return 4242

        class Slot:
            manager = Manager()

        assert dispatch._worker_rss_mb(Slot()) == 43000.0
        assert asked == [(4242, False)]

    def test_a_slot_without_a_worker_is_no_reading(self, monkeypatch):
        from dw.server import dispatch

        monkeypatch.setattr(
            dispatch, "committed_rss_mb", lambda pid, device=True: 1 / 0
        )

        class Manager:
            def pid(self):
                return None

        class Slot:
            manager = Manager()

        class NoPid:
            manager = object()

        assert dispatch._worker_rss_mb(Slot()) is None
        assert dispatch._worker_rss_mb(NoPid()) is None


class TestDispatchNeverReadsSmaps:
    def _proc(self, tmp_path, monkeypatch):
        from dw import host_memory

        status = tmp_path / "status"
        status.write_text("RssAnon:\t2048 kB\nRssFile:\t999 kB\nRssShmem:\t1024 kB\n")
        monkeypatch.setattr(host_memory, "_has_proc", lambda: True)
        monkeypatch.setattr(
            host_memory,
            "_proc_path",
            lambda pid, name: str(status) if name == "status" else 1 / 0,
        )
        monkeypatch.setattr(host_memory, "device_mapped_mb", lambda *a, **k: 1 / 0)

    def _slot(self, last_memory):
        class Manager:
            def pid(self):
                return 4242

        class Slot:
            manager = Manager()

        slot = Slot()
        slot.last_memory = last_memory
        return slot

    def test_adds_the_last_reported_device_figure(self, tmp_path, monkeypatch):
        from dw.server import dispatch

        self._proc(tmp_path, monkeypatch)
        report = {
            "host_memory_committed_mb": 10.0,
            "host_memory_rss_anon_mb": 4.0,
            "host_memory_rss_shmem_mb": 1.0,
        }
        assert dispatch._worker_rss_mb(self._slot(report)) == 3.0 + 5.0

    def test_no_report_falls_back_to_status_only(self, tmp_path, monkeypatch):
        from dw.server import dispatch

        self._proc(tmp_path, monkeypatch)
        assert dispatch._worker_rss_mb(self._slot(None)) == 3.0
        assert dispatch._worker_rss_mb(self._slot({})) == 3.0


H3_TEMPLATE = "workflows/templates/minimax/chained-segments.json"


def h3():
    with open(H3_TEMPLATE) as file:
        return json.load(file)


class TestDeclaredHostRam:
    """#1227: the tier rows declare their host RAM; int8 is the heavy one."""

    def test_each_tier_declares_its_figure(self):
        definition = h3()
        assert declared_mb(definition, {"tier": "draft"}) == 51 * 1024
        assert declared_mb(definition, {"tier": "standard"}) == 51 * 1024
        assert declared_mb(definition, {"tier": "best"}) == 69 * 1024
        assert declared_mb(definition, None) == 51 * 1024

    def test_an_explicit_argument_beats_the_bundle(self):
        assert declared_mb(h3(), {"tier": "best", "host_ram_gb": 80}) == 80 * 1024

    def test_a_definition_without_a_declaration_has_none(self):
        assert declared_mb(template(), {}) is None
        assert declared_mb({"host_ram_gb": 0}, {}) is None
        assert declared_mb({"host_ram_gb": "variable:nope"}, {}) is None

    def test_the_declaration_is_a_floor_under_an_observed_peak(self):
        definition = h3()
        assert projected_peak(definition, {"tier": "best"}, None) == (
            69 * 1024,
            "declared",
            0,
        )

    def test_a_larger_observed_peak_wins(self, tmp_path):
        history = JobHistory(str(tmp_path / "jobs.sqlite"))
        definition = h3()
        arguments = {"tier": "best"}
        history.record(recorded_job("a", definition, 80000.0, arguments=arguments))
        mb, basis, _ = projected_peak(definition, arguments, history)
        assert (mb, basis) == (80000.0, "observed")

    def test_a_host_too_small_for_the_declaration_is_refused(self):
        best = host_too_small(h3(), {"tier": "best"}, 64 * 1024)
        assert best is not None and "64 GB" in best and "69 GB" in best
        # int4 on the same 64 GB host: 51 GB plus margin fits
        assert host_too_small(h3(), {"tier": "standard"}, 64 * 1024) is None
        # a 128 GB host holds either, one at a time
        assert host_too_small(h3(), {"tier": "best"}, 125 * 1024) is None
        # no reading of the host, no refusal
        assert host_too_small(h3(), {"tier": "best"}, None) is None


class TestSmallHostIsRefusedUpFront:
    def test_validate_refuses_the_best_tier_on_a_64_gb_host(self, server, monkeypatch):
        monkeypatch.setattr(
            "dw.server.admission.host_memory_stats",
            lambda: {"total_mb": 64 * 1024},
        )
        manager, client = server
        with client:
            response = client.post(
                "/api/validate", json={"workflow_path": "Heavy", "arguments": {}}
            )
            assert response.status_code == 200
            assert response.json()["valid"] is True

    def test_admission_adds_the_error(self, monkeypatch):
        from dw.server import admission

        monkeypatch.setattr(
            admission, "host_memory_stats", lambda: {"total_mb": 64 * 1024}
        )

        class Candidate:
            workflow_definition = h3()

        class Fake:
            workflow = Candidate()
            arguments = {"tier": "best"}
            errors = []

        fake = Fake()
        admission._refuse_for_small_host(fake)
        assert fake.errors[0]["path"] == "host_ram_gb"
        assert "64 GB" in fake.errors[0]["message"]


class TestHostClaims:
    def test_another_live_servers_claim_is_seen_and_ones_own_is_not(self, tmp_path):
        mine = HostClaims(directory=str(tmp_path), pid=os.getpid())
        theirs = HostClaims(directory=str(tmp_path), pid=os.getppid())
        mine.publish([(999999, 1000.0)])
        theirs.publish([(999998, 2000.0)])
        assert mine.foreign() == [(2000.0, None)]
        assert theirs.foreign() == [(1000.0, None)]

    def test_a_dead_servers_claim_is_dropped(self, tmp_path):
        dead = HostClaims(directory=str(tmp_path), pid=2**22 + 12345)
        dead.publish([(999999, 1000.0)])
        reader = HostClaims(directory=str(tmp_path), pid=os.getpid())
        assert reader.foreign() == []
        assert not os.path.exists(os.path.join(str(tmp_path), f"{dead.pid}.json"))

    def test_withdrawing_removes_the_claim(self, tmp_path):
        theirs = HostClaims(directory=str(tmp_path), pid=os.getppid())
        theirs.publish([(999999, 1000.0)])
        theirs.withdraw()
        assert HostClaims(directory=str(tmp_path)).foreign() == []


class TestHostClaimsFolderSafety:
    """The default claims folder sits at a predictable path in the shared
    temp dir; another local user must not be able to plant it."""

    def _default(self, tmp_path, monkeypatch):
        monkeypatch.delenv("DW_HOST_CLAIMS_DIR", raising=False)
        monkeypatch.setattr(host_memory.tempfile, "gettempdir", lambda: str(tmp_path))
        return host_memory.claims_dir()

    def test_a_default_folder_others_can_write_is_refused(self, tmp_path, monkeypatch):
        folder = self._default(tmp_path, monkeypatch)
        os.makedirs(folder)
        os.chmod(folder, 0o777)
        HostClaims(pid=os.getppid()).publish([(999999, 1000.0)])
        assert os.listdir(folder) == []
        # and a claim planted there is not read
        with open(os.path.join(folder, f"{os.getppid()}.json"), "w") as f:
            f.write("[[999999, 50000.0]]")
        assert HostClaims(pid=os.getpid()).foreign() == []

    def test_a_symlinked_default_folder_is_refused(self, tmp_path, monkeypatch):
        folder = self._default(tmp_path, monkeypatch)
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir(mode=0o700)
        os.symlink(elsewhere, folder)
        HostClaims(pid=os.getppid()).publish([(999999, 1000.0)])
        assert os.listdir(elsewhere) == []

    def test_a_private_default_folder_is_used(self, tmp_path, monkeypatch):
        self._default(tmp_path, monkeypatch)
        HostClaims(pid=os.getppid()).publish([(999999, 1000.0)])
        assert HostClaims(pid=os.getpid()).foreign() == [(1000.0, None)]

    def test_a_planted_temp_symlink_is_not_followed(self, tmp_path):
        target = tmp_path / "victim.txt"
        target.write_text("keep me")
        folder = tmp_path / "claims"
        folder.mkdir()
        mine = HostClaims(directory=str(folder), pid=os.getpid())
        os.symlink(target, folder / f"{mine.pid}.json.tmp")
        mine.publish([(999999, 1000.0)])
        assert target.read_text() == "keep me"
        assert HostClaims(directory=str(folder), pid=os.getppid()).foreign() == [
            (1000.0, None)
        ]


class TestHostClaimsPinnedTerm:
    def test_a_foreign_claim_is_read_with_its_pinned_memory(
        self, tmp_path, monkeypatch
    ):
        # The publisher's driver-pinned pages are left out of a status read;
        # without them the job would be charged them again as growth to come
        monkeypatch.setattr(
            host_memory, "committed_rss_mb", lambda pid, device=True: 40000.0
        )
        theirs = HostClaims(directory=str(tmp_path), pid=os.getppid())
        theirs.publish([(999999, 60000.0, 15000.0)])
        mine = HostClaims(directory=str(tmp_path), pid=os.getpid())
        assert mine.foreign() == [(60000.0, 55000.0)]

    def test_a_two_field_claim_still_reads(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            host_memory, "committed_rss_mb", lambda pid, device=True: 40000.0
        )
        with open(tmp_path / f"{os.getppid()}.json", "w") as f:
            f.write("[[999999, 60000.0]]")
        mine = HostClaims(directory=str(tmp_path), pid=os.getpid())
        assert mine.foreign() == [(60000.0, 40000.0)]


class TestDeclaredBasisReachesTheApi:
    def test_a_declared_figure_is_a_valid_plan_host_memory(self):
        # projected_peak answers "declared" for a template's host_ram_gb that
        # beats its history; the response model must accept it, or
        # /api/validate fails its own response validation with a 500
        from dw.server.api_models import PlanHostMemory

        block = host_memory_block((51 * 1024, "declared", 0))
        assert PlanHostMemory(**block).basis == "declared"

    def test_validate_answers_for_a_template_that_declares_host_ram(
        self, tmp_path, monkeypatch
    ):
        # A host big enough that the small-host refusal stays out of it
        monkeypatch.setattr(
            "dw.server.admission.host_memory_stats",
            lambda: {"total_mb": 1024 * 1024},
        )
        root = Workspace(tmp_path / "studio", "flag").ensure()
        definition = {**valid_workflow("declares"), "host_ram_gb": 40}
        with open(os.path.join(root.workflows, "H3.json"), "w") as file:
            json.dump(definition, file)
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
        with TestClient(app, base_url="http://localhost") as client:
            response = client.post("/api/validate", json={"workflow_path": "H3"})
        assert response.status_code == 200
        assert response.json()["plan"]["host_memory"] == {
            "projected_mb": 40 * 1024,
            "basis": "declared",
            "runs": 0,
        }


class TestSettledJobIsNotChargedGrowth:
    """#1357: an hours-long running job is charged no more growth, so a queued
    job isn't held on its stale projection while a card idles."""

    def _slot(self, started_ago):
        import time

        class Slot:
            started_at = time.time() - started_ago

        return Slot()

    def _job(self):
        class Job:
            host_ram_need = (180 * 1024, False)

        return Job()

    def test_loading_job_is_charged_its_peak(self):
        from dw.server.dispatch import Dispatcher

        assert Dispatcher._growth_peak(self._slot(30), self._job()) == 180 * 1024

    def test_settled_job_is_charged_nothing(self):
        from dw.server.dispatch import Dispatcher

        assert Dispatcher._growth_peak(self._slot(3600), self._job()) is None

    def test_gate_admits_beside_settled_job_but_not_loading_one(self):
        from dw.server.dispatch import Dispatcher
        from dw.server.pool import host_ram_wait

        avail, need = 86 * 1024, 40 * 1024
        for ago, held in ((30, True), (3600, False)):
            peak = Dispatcher._growth_peak(self._slot(ago), self._job())
            reason = host_ram_wait(need, avail, [(peak, 98 * 1024)], 19 * 1024)
            assert (reason is not None) is held


class TestInheritedHostRam:
    """An inline workflow with no run under its own memory key reads the
    catalog template of the same pipeline identity (#1436)."""

    def inline_with_other_offload(self):
        inline = template()
        inline.pop("id", None)
        step = pipeline_step(inline)
        step["pipeline"]["offload"] = {"mode": "sequential"}
        return inline

    def test_an_inline_copy_with_other_settings_inherits_the_templates_peak(
        self, tmp_path, monkeypatch
    ):
        from dw.server import deps

        catalog = template()
        inline = self.inline_with_other_offload()
        assert memory_key(inline) != memory_key(catalog)
        history = JobHistory(str(tmp_path / "jobs.sqlite"))
        history.record(recorded_job("a", catalog, 41000))
        history.record(recorded_job("b", catalog, 47000))
        monkeypatch.setattr(
            deps, "_catalog_listing", lambda state, ws: [("t", catalog, True)]
        )

        assert projected_peak(inline, {}, history) is None
        assert deps.inherited_host_ram(None, None, inline, history) == (
            47000,
            "inherited",
            2,
            "t",
        )

    def test_a_template_with_no_runs_gives_no_figure(self, tmp_path, monkeypatch):
        from dw.server import deps

        catalog = template()
        history = JobHistory(str(tmp_path / "jobs.sqlite"))
        monkeypatch.setattr(
            deps, "_catalog_listing", lambda state, ws: [("t", catalog, True)]
        )

        assert (
            deps.inherited_host_ram(
                None, None, self.inline_with_other_offload(), history
            )
            is None
        )


def test_inherited_host_memory_names_its_example():
    assert host_memory_block((47000, "inherited", 2, "H3-template")) == {
        "projected_mb": 47000,
        "basis": "inherited",
        "runs": 2,
        "inherited_from": "H3-template",
    }


GB = 1024**3
COMMIT = "a" * 40


def cached_component(hub, repo, subfolder, gigabytes, dtype="BF16"):
    """One component in a hub cache whose safetensors header declares
    `gigabytes` of weights (the header is what gets sized, so no data)."""
    root = hub / ("models--" + repo.replace("/", "--"))
    (root / "refs").mkdir(parents=True, exist_ok=True)
    (root / "refs" / "main").write_text(COMMIT)
    folder = root / "snapshots" / COMMIT / subfolder
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    header = json.dumps(
        {"w": {"dtype": dtype, "shape": [1], "data_offsets": [0, gigabytes * GB]}}
    ).encode()
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)


def catalog(name):
    with open(os.path.join("workflows", "templates", name)) as f:
        return json.load(f)


def sdnq():
    return {
        "configuration": {"config_type": "sdnq.SDNQConfig"},
        "arguments": {"weights_dtype": "{int4}"},
    }


def modular(quantization, **load):
    return {
        "steps": [
            {
                "pipeline": {
                    "configuration": {
                        "load_components": {
                            **load,
                            "quantization_config": quantization,
                        }
                    },
                    "from_pretrained_arguments": {"model_name": "org/base"},
                }
            }
        ]
    }


def index(hub, repo, **components):
    """The repo's `modular_model_index.json`, each component in the subfolder
    of its own name."""
    folder = hub / ("models--" + repo.replace("/", "--")) / "snapshots" / COMMIT
    entries = {
        name: [
            "diffusers",
            "Model",
            {"pretrained_model_name_or_path": repo, "subfolder": name, **spec},
        ]
        for name, spec in components.items()
    }
    (folder / "modular_model_index.json").write_text(json.dumps(entries))


def realized(values):
    values = copy.deepcopy(values)
    realize_args(values)
    return values


def cache_entry(candidate):
    root = quantized_cache.cache_root()
    key = quantized_cache.cache_key(candidate.inputs(COMMIT))
    os.makedirs(quantized_cache.entry_path(root, key))


def cache_what_the_load_keys(definition, arguments):
    """Entries under the keys the loader itself computes for this run."""
    variables = effective_variables(definition, arguments)
    pipeline = definition["steps"][-1]["pipeline"]
    load = replace_variables(
        {"load": pipeline["configuration"]["load_components"]}, variables
    )["load"]
    load = get_load_components_arguments({"load_components": realized(load)})
    repo = pipeline["from_pretrained_arguments"]["model_name"]
    specs = {
        name: SimpleNamespace(
            pretrained_model_name_or_path=repo,
            subfolder=name,
            revision=None,
            variant=None,
            type_hint=object,
            default_creation_method="from_pretrained",
        )
        for name in load["quantization_config"]
    }
    stub = SimpleNamespace(_component_specs=specs, **dict.fromkeys(specs))
    for candidate in quantized_cache._candidates(stub, load):
        cache_entry(candidate)


@pytest.fixture
def mps_hub(tmp_path, monkeypatch):
    """An Apple silicon host with its own, empty hub and quantized caches."""
    hub = tmp_path / "hub"
    hub.mkdir()
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(hub))
    monkeypatch.setattr("dw.host_ram_declared.get_device_type", lambda: "mps")
    monkeypatch.delenv("DW_QUANTIZED_CACHE", raising=False)
    monkeypatch.setenv("DW_QUANTIZED_CACHE_DIR", str(tmp_path / "quantized"))
    return hub


class TestColdQuantizeOnAppleSilicon:
    """#1905: a tier within its declared host RAM still took a 64 GB Mac down
    quantizing the full snapshot's text encoder as it loaded."""

    RUN = {"tier": "standard", "shot": "dialogue_unanchored"}

    def h3_snapshot(self, hub):
        for name, size in (("text_encoder", 62), ("transformer", 62), ("vae", 10)):
            cached_component(hub, "MiniMaxAI/MiniMax-H3", name, size)

    def refusal(self, total_gb=64):
        definition = catalog("minimax/narrated-take.json")
        return host_too_small(definition, self.RUN, total_gb * 1024)

    def test_an_h3_template_is_refused_on_a_64_gb_mac(self, mps_hub):
        self.h3_snapshot(mps_hub)
        message = self.refusal()
        assert message is not None
        assert "MiniMaxAI/MiniMax-H3" in message and "62 GB" in message
        assert "int4" in message and "64 GB" in message

    def test_a_template_that_declares_nothing_is_refused_too(self, mps_hub):
        self.h3_snapshot(mps_hub)
        definition = catalog("minimax/video-with-audio.json")
        assert "host_ram_gb" not in definition
        assert host_too_small(definition, {}, 64 * 1024) is not None

    def test_a_larger_mac_and_a_cuda_host_are_admitted(self, mps_hub, monkeypatch):
        self.h3_snapshot(mps_hub)
        assert self.refusal(128) is None
        monkeypatch.setattr("dw.host_ram_declared.get_device_type", lambda: "cuda")
        assert self.refusal() is None

    def test_weights_not_downloaded_refuse_nothing(self, mps_hub):
        assert self.refusal() is None

    def test_a_cached_quantization_is_admitted(self, mps_hub, monkeypatch):
        self.h3_snapshot(mps_hub)
        monkeypatch.setenv("DW_QUANTIZED_CACHE", "1")
        definition = catalog("minimax/narrated-take.json")
        assert self.refusal() is not None
        cache_what_the_load_keys(definition, self.RUN)
        assert self.refusal() is None

    @pytest.mark.parametrize(
        "change",
        [
            lambda load: load.update(dtype="torch.float16"),
            lambda load: load["quantization_config"]["transformer"]["arguments"].update(
                modules_to_not_convert=["proj_out"]
            ),
        ],
        ids=["load-dtype", "quantizer-argument"],
    )
    def test_an_entry_the_load_would_miss_does_not_admit(
        self, mps_hub, monkeypatch, change
    ):
        self.h3_snapshot(mps_hub)
        monkeypatch.setenv("DW_QUANTIZED_CACHE", "1")
        other = catalog("minimax/narrated-take.json")
        change(other["steps"][-1]["pipeline"]["configuration"]["load_components"])
        cache_what_the_load_keys(other, self.RUN)
        message = self.refusal()
        assert message is not None and "transformer" in message

    def test_a_default_entry_quantizes_every_indexed_component(self, mps_hub):
        cached_component(mps_hub, "org/base", "unet", 62)
        index(mps_hub, "org/base", unet={})
        definition = modular({"default": sdnq()})
        message = host_too_small(definition, {}, 64 * 1024)
        assert message is not None and "the unet of org/base" in message

    def test_a_component_moved_to_another_repo_is_sized_there(self, mps_hub):
        cached_component(mps_hub, "org/base", "unet", 1)
        cached_component(mps_hub, "org/other", "heavy", 62)
        index(mps_hub, "org/base", unet={})
        definition = modular(
            {"unet": sdnq()},
            pretrained_model_name_or_path={"unet": "org/other"},
            subfolder={"unet": "heavy"},
        )
        message = host_too_small(definition, {}, 64 * 1024)
        assert message is not None and "the unet of org/other" in message

    def test_a_per_component_dtype_sizes_the_load(self, mps_hub):
        cached_component(mps_hub, "org/base", "unet", 96, dtype="F32")
        definition = modular(
            {"unet": sdnq()},
            names=["unet"],
            torch_dtype={"default": "torch.float32", "unet": "torch.bfloat16"},
        )
        assert host_too_small(definition, {}, 64 * 1024) is None
        message = host_too_small(definition, {}, 48 * 1024)
        assert message is not None and "48 GB" in message

    def test_a_name_the_index_lacks_is_not_sized(self, mps_hub):
        # load_components() drops a requested name the pipeline has no spec for
        cached_component(mps_hub, "org/base", "unet", 1)
        cached_component(mps_hub, "org/base", "heavy", 62)
        index(mps_hub, "org/base", unet={})
        assert (
            host_too_small(modular({"default": sdnq()}, names=["heavy"]), {}, 64 * 1024)
            is None
        )
        message = host_too_small(
            modular({"default": sdnq()}, names=["unet", "heavy"]), {}, 1
        )
        assert message is not None and "the unet of org/base" in message

    def test_an_index_entry_with_no_source_is_not_chosen(self, mps_hub):
        cached_component(mps_hub, "org/base", "unet", 62)
        index(mps_hub, "org/base", unet={"pretrained_model_name_or_path": None})
        assert host_too_small(modular({"default": sdnq()}), {}, 64 * 1024) is None

    def test_an_attached_component_is_chosen_only_when_named(self, mps_hub):
        cached_component(mps_hub, "org/base", "unet", 62)
        index(mps_hub, "org/base", unet={})
        definition = modular({"default": sdnq()})
        definition["steps"][0]["pipeline"]["reused_components"] = ["unet"]
        assert host_too_small(definition, {}, 64 * 1024) is None
        load = definition["steps"][0]["pipeline"]["configuration"]["load_components"]
        load["names"] = ["unet"]
        assert host_too_small(definition, {}, 64 * 1024) is not None

    @pytest.mark.parametrize("names", [None, ["unet", "vae", "nope"], "vae"])
    def test_the_gate_and_the_load_choose_the_same_components(self, mps_hub, names):
        """The gate chooses through load_components()'s own rule
        (`choose_names`): the live path over the same specs, with the reused
        component attached, picks the same names."""
        for name in ("unet", "vae", "text_encoder"):
            cached_component(mps_hub, "org/base", name, 62)
        index(mps_hub, "org/base", unet={}, vae={}, text_encoder={})
        load = {} if names is None else {"names": names}
        definition = modular({"default": sdnq()}, **load)
        definition["steps"][0]["pipeline"]["reused_components"] = ["text_encoder"]
        gated = [
            candidate.name
            for candidate, _, _ in _quantized_loads(
                definition, effective_variables(definition, {})
            )
        ]
        specs = {
            name: SimpleNamespace(
                pretrained_model_name_or_path="org/base",
                default_creation_method="from_pretrained",
            )
            for name in ("unet", "vae", "text_encoder")
        }
        stub = SimpleNamespace(
            _component_specs=specs, unet=None, vae=None, text_encoder=object()
        )
        assert gated == names_to_load(stub, load)
        assert gated == (["vae"] if names == "vae" else ["unet", "vae"])

    def test_a_component_block_is_refused_until_cached(self, mps_hub, monkeypatch):
        cached_component(mps_hub, "org/base", "transformer", 62)
        monkeypatch.setenv("DW_QUANTIZED_CACHE", "1")
        block = {
            "from_pretrained_arguments": {
                "model_name": "org/base",
                "subfolder": "transformer",
                "torch_dtype": "torch.bfloat16",
            },
            "quantization_config": sdnq(),
        }
        definition = {"steps": [{"pipeline": {"transformer": block}}]}
        assert host_too_small(definition, {}, 64 * 1024) is not None
        arguments = {
            "subfolder": "transformer",
            "torch_dtype": torch.bfloat16,
            "quantization_config": create_quantization_config(realized(sdnq())),
        }
        candidate, cacheable = quantized_cache.component_candidate(
            "transformer", object, "org/base", arguments
        )
        assert cacheable
        cache_entry(candidate)
        assert host_too_small(definition, {}, 64 * 1024) is None

    def test_pre_quantized_local_folders_are_admitted(self, mps_hub, tmp_path):
        self.h3_snapshot(mps_hub)
        definition = catalog("minimax/video-with-audio.json")
        source = definition["steps"][-1]["pipeline"]["from_pretrained_arguments"]
        source["model_name"] = str(tmp_path)
        assert host_too_small(definition, {}, 64 * 1024) is None

    def test_a_component_is_sized_at_the_dtype_it_loads_as(self, mps_hub):
        # LTX-2.5 quantizes per component: 96 GB of fp32 on disk is 48 as bf16
        definition = catalog("ltx2/text-to-video.json")
        repo = "Lightricks/LTX-2.5-Diffusers"
        cached_component(mps_hub, repo, "transformer", 96, dtype="F32")
        assert host_too_small(definition, {}, 64 * 1024) is None
        message = host_too_small(definition, {}, 48 * 1024)
        assert message is not None and "48 GB" in message

    def test_validate_refuses_it(self, server, monkeypatch, mps_hub):
        self.h3_snapshot(mps_hub)
        monkeypatch.setattr(
            "dw.server.admission.host_memory_stats",
            lambda: {"total_mb": 64 * 1024},
        )
        _, client = server
        with client:
            response = client.post(
                "/api/validate",
                json={
                    "workflow": catalog("minimax/video-with-audio.json"),
                    "arguments": {
                        "width": 640,
                        "height": 384,
                        "num_frames": 124,
                        "prompt": "a fox",
                    },
                },
            )
            body = response.json()
            assert body["valid"] is False, body
            assert any(e["path"] == "host_ram_gb" for e in body["errors"]), body


def composed(*steps):
    return Workflow(
        {"id": "composed", "steps": list(steps)},
        "outputs",
        os.path.join(WORKFLOWS, "composed.json"),
        WORKFLOWS,
    )


def refusal_for(workflow, total_gb):
    return composed_too_small(
        workflow.workflow_definition, workflow, {}, total_gb * 1024
    )


def shot(path="templates/minimax/video-with-audio", **more):
    return {
        "name": "shot",
        "workflow": {"path": path, "arguments": {"prompt": "x"}},
        **more,
    }


class TestComposedChildren:
    """#2148: a child loads what it loads however it is reached."""

    h3_snapshot = TestColdQuantizeOnAppleSilicon.h3_snapshot

    @pytest.mark.parametrize(
        "step",
        [
            shot(),
            shot(for_each=[{"n": 1}, {"n": 2}]),
        ],
        ids=["one", "for_each"],
    )
    def test_a_composed_h3_template_is_refused(self, mps_hub, step):
        self.h3_snapshot(mps_hub)
        message = refusal_for(composed(step), 64)
        assert message is not None and "runs templates/minimax" in message
        assert "62 GB" in message
        assert refusal_for(composed(step), 128) is None

    def test_admission_refuses_the_composed_form(self, mps_hub, monkeypatch):
        self.h3_snapshot(mps_hub)
        monkeypatch.setattr(
            "dw.server.admission.host_memory_stats", lambda: {"total_mb": 64 * 1024}
        )
        admission = SimpleNamespace(workflow=composed(shot()), arguments={}, errors=[])
        _refuse_for_small_host(admission)
        assert [e["path"] for e in admission.errors] == ["host_ram_gb"]

    def test_a_preference_target_that_composes_is_skipped(self, mps_hub):
        self.h3_snapshot(mps_hub)
        child = composed(shot())
        host = SimpleNamespace(device_type="mps", host_ram_gb=64, smallest_card_gb=None)
        reason = skip_reason(child.workflow_definition, {}, None, host, child)
        assert reason is not None and reason.startswith("host RAM: step 'shot'")


def test_composing_steps_names_builtin_children_only_on_request():
    """The host-RAM check walks `builtin:` children too; the plan does not."""
    expanded = {
        "steps": [{"name": "a", "workflow": {"path": "builtin:x.json"}}, shot()]
    }
    local = [
        name for name, _path, _arguments in plan_children.composing_steps(expanded)
    ]
    every = plan_children.composing_steps(expanded, include_builtin=True)
    assert local == [shot()["name"]]
    assert [name for name, _path, _arguments in every] == ["a", shot()["name"]]
