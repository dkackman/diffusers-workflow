"""What this box's own job history says a workflow costs.

`cost` is a maintainer's claim, defined in the schema as never derived. This
is the sibling that is nothing but derivation: finished runs of one workflow,
bucketed so a 141-frame run never informs a 124-frame figure, split cold from
warm, with step-cache hits thrown out (#93, from #91).

Each rule here is a way the naive median would lie, so each has a test that
fails if the rule is dropped.
"""

import glob
import json
import os
from types import SimpleNamespace

import pytest

from dw.server.job_history import JobHistory
from dw.server.job_record import Job
from dw.server.observed_cost import (
    ObservedCosts,
    cold_bucket_arguments,
    declared_drivers,
    observed_for,
)
from tests.test_examples import REPO_ROOT

MINUTE = 60.0


def run(
    duration,
    arguments=None,
    had_load=True,
    manifest=None,
    at_cap=False,
    finished_at=1_700_000_000.0,
):
    return {
        "started_at": finished_at - duration,
        "finished_at": finished_at,
        "duration": duration,
        "arguments": json.dumps(arguments or {}),
        "manifest": json.dumps(manifest if manifest is not None else [{"step": "a"}]),
        "had_load": had_load,
        "events_at_cap": at_cap,
    }


def workflow(drivers=None, **variables):
    definition = {"id": "w", "variables": variables or {"num_frames": 124}}
    if drivers is not None:
        definition["cost_drivers"] = drivers
    return definition


class TestTheListingAgreesWithTheVariablesView:
    """#1789: the listing aggregated over a stand-in definition with no
    `steps`, so a task-only workflow's runs all read as warm and its
    `observed_minutes` went missing, or counted only the runs that logged a
    load, while `get_workflow` and the plan reported them all."""

    @pytest.mark.parametrize(
        "name",
        [
            "templates/generate-speech",
            "templates/voice-clone",
            "templates/text-to-sound-effect",
        ],
    )
    def test_a_task_only_template_reports_every_run(self, tmp_path, name, monkeypatch):
        # The rows name no card, so they count for the detected one: an
        # override naming another device would drop them all (#1819)
        monkeypatch.delenv("DW_DEVICE", raising=False)
        from dw.library import library_path
        from dw.server.catalog import (
            attach_observed,
            listed_definitions,
            workflow_details,
        )
        from dw.server.catalog_shape import project_listing

        history = JobHistory(tmp_path / "jobs.sqlite")
        loading = json.dumps([{"type": "log", "message": "loading"}])
        with history._connect() as connection:
            for job_id, seconds, events in (
                ("a", 6.0, "[]"),
                ("b", 18.0, "[]"),
                ("c", 30.0, loading),
            ):
                connection.execute(
                    "INSERT INTO jobs (id, status, started_at, finished_at,"
                    " arguments, manifest, events, workflow_name)"
                    " VALUES (?,?,?,?,?,?,?,?)",
                    (job_id, "succeeded", 100.0, 100.0 + seconds, "{}", "[]")
                    + (events, name),
                )
        costs = ObservedCosts(history)
        found, _shadowed = library_path(
            "workflows", None, primary=os.path.join(REPO_ROOT, "workflows")
        ).entries()
        details = workflow_details(found)
        attach_observed(details, costs, definitions=listed_definitions(found))
        with open(os.path.join(REPO_ROOT, "workflows", f"{name}.json")) as file:
            whole = costs.observed(name, json.load(file))

        assert whole["cold_runs"] == 3
        assert details[name]["observed"] == whole
        entry = project_listing(details, view="compact", shape="audio")[name]
        assert entry["observed_runs"] == 3
        assert entry["observed_minutes"] == whole["cold_minutes"]


class TestResumedChainRows:
    def test_a_resumed_chain_run_is_not_a_full_run_s_basis(self):
        definition = workflow(["num_frames"], num_frames=124, resume=None)
        definition["steps"] = [
            {
                "chain": {"resume_from": "variable:resume"},
                "arguments": {},
            }
        ]
        observed = observed_for(
            definition,
            [
                run(10 * MINUTE, {"resume": "output:r/a"}),
                run(30 * MINUTE, {}),
            ],
        )

        assert observed["runs"] == 1
        assert observed["cold_minutes"] == 30.0


class TestComparability:
    def test_runs_at_the_same_driver_values_are_one_bucket(self):
        """Different prompts and seeds, same frame count: one figure."""
        definition = workflow(["num_frames"], num_frames=124, prompt="a")

        observed = observed_for(
            definition,
            [
                run(8 * MINUTE, {"prompt": "one", "seed": 1}),
                run(9 * MINUTE, {"prompt": "two", "seed": 2}),
            ],
        )

        assert observed["runs"] == 2
        assert observed["cold_runs"] == 2
        assert observed["cold_minutes"] == 8.5
        assert observed["comparable"] == "drivers"
        assert observed["drivers"] == {"num_frames": 124}

    def test_a_run_at_a_different_driver_value_is_a_different_bucket(self):
        """The reported bucket is the one a caller gets by default, so a
        resized run never lands in it - the figure stays comparable to the
        curated `cost`, which was measured at the defaults."""
        definition = workflow(["num_frames"], num_frames=124)

        observed = observed_for(
            definition,
            [
                run(8 * MINUTE, {}),
                run(8 * MINUTE, {}),
                run(30 * MINUTE, {"num_frames": 345}),
            ],
        )

        assert observed["runs"] == 2
        assert observed["cold_minutes"] == 8.0

    def test_a_supplied_value_equal_to_the_default_is_the_same_bucket(self):
        definition = workflow(["num_frames"], num_frames=124)

        observed = observed_for(
            definition, [run(8 * MINUTE, {}), run(8 * MINUTE, {"num_frames": 124})]
        )

        assert observed["runs"] == 2

    def test_a_numeric_string_argument_is_the_same_bucket(self):
        """The CLI and REPL hand every argument over as a string."""
        definition = workflow(["num_frames"], num_frames=124)

        observed = observed_for(
            definition, [run(8 * MINUTE, {}), run(8 * MINUTE, {"num_frames": "124"})]
        )

        assert observed["runs"] == 2

    def test_a_list_driver_buckets_on_its_length(self):
        """A `shots` list costs what its number of entries costs. Bucketing
        on contents would give every run its own bucket, which reports
        nothing at all."""
        definition = workflow(["shots"], shots=[{"name": "a"}, {"name": "b"}])

        observed = observed_for(
            definition,
            [
                run(10 * MINUTE, {"shots": [{"name": "x"}, {"name": "y"}]}),
                run(12 * MINUTE, {"shots": [{"name": "p"}, {"name": "q"}]}),
                run(30 * MINUTE, {"shots": [{"name": "a"}] * 5}),
            ],
        )

        assert observed["runs"] == 2
        assert observed["cold_minutes"] == 11.0
        assert observed["drivers"] == {"shots": 2}

    def test_without_drivers_only_a_run_that_overrode_nothing_counts(self):
        """Thin, but never wrong - the fallback degrades to honesty rather
        than to a number describing runs of different sizes."""
        definition = workflow(None, num_frames=124)

        observed = observed_for(
            definition,
            [run(8 * MINUTE, {}), run(30 * MINUTE, {"num_frames": 345})],
        )

        assert observed["runs"] == 1
        assert observed["comparable"] == "default-arguments"
        assert "drivers" not in observed

    def test_an_argument_the_workflow_declares_no_variable_for_is_ignored(self):
        """A stale argument name cannot make a comparable run incomparable."""
        definition = workflow(None, num_frames=124)

        observed = observed_for(definition, [run(8 * MINUTE, {"gone": 1})])

        assert observed["runs"] == 1

    def test_a_driver_naming_no_variable_is_dropped(self):
        """Its effective value would be None for every run - one bucket
        wearing the look of a partition."""
        definition = workflow(["absent"], num_frames=124)

        assert declared_drivers(definition) == []
        observed = observed_for(
            definition, [run(8 * MINUTE, {}), run(30 * MINUTE, {"num_frames": 345})]
        )
        assert observed["comparable"] == "default-arguments"
        assert observed["runs"] == 1


class TestColdIsNotWarm:
    def test_the_two_are_reported_separately_each_with_its_runs(self):
        """Averaging 13.6 s and 6.3 s gives a number describing neither."""
        definition = workflow(["num_frames"], num_frames=124)

        observed = observed_for(
            definition,
            [
                run(10 * MINUTE, had_load=True),
                run(12 * MINUTE, had_load=True),
                run(2 * MINUTE, had_load=False),
            ],
        )

        assert observed["cold_minutes"] == 11.0 and observed["cold_runs"] == 2
        assert observed["warm_minutes"] == 2.0 and observed["warm_runs"] == 1
        assert observed["runs"] == 3

    def test_a_side_with_no_runs_is_absent_rather_than_null(self):
        observed = observed_for(
            workflow(["num_frames"], num_frames=124), [run(10 * MINUTE, had_load=True)]
        )

        assert "warm_minutes" not in observed and "warm_runs" not in observed

    def test_a_run_whose_events_were_trimmed_counts_as_neither(self):
        """Persisted events stop at 200, so a long run's `loading` phase can
        be gone. Calling it warm because the evidence was trimmed is the one
        answer that would be wrong."""
        definition = workflow(["num_frames"], num_frames=124)

        observed = observed_for(
            definition,
            [
                run(10 * MINUTE, had_load=True),
                run(40 * MINUTE, had_load=False, at_cap=True),
            ],
        )

        assert observed["cold_runs"] == 1
        assert "warm_minutes" not in observed
        assert observed["unclassified_runs"] == 1
        assert observed["runs"] == 2

    def test_there_is_no_unqualified_minutes_figure(self):
        """Curated `cost.minutes` includes model load. A number not saying
        which of the two it is would be read as comparable to it."""
        observed = observed_for(
            workflow(["num_frames"], num_frames=124),
            [run(10 * MINUTE), run(2 * MINUTE, had_load=False)],
        )

        assert "minutes" not in observed and "median_minutes" not in observed


class TestTaskOnlyHasNoWarmState:
    def test_a_task_only_workflow_reports_cold_even_though_had_load_is_false(self):
        """No pipeline step ever logs a 'loading' phase, so every run of a
        task-only workflow arrives with had_load=False - and _observed
        (dw/plan_pricing.py) only ever quotes cold_minutes, so a workflow like
        templates/dissolve-between-shots could never earn basis: 'observed'
        no matter how much history it had (#439)."""
        definition = workflow(["shots"], shots=[1, 2, 3])
        definition["steps"] = [
            {"name": "world", "task": "loop_audio"},
            {"name": "film", "task": "concat_videos"},
        ]

        observed = observed_for(
            definition,
            [run(12 * MINUTE, had_load=False) for _ in range(24)],
        )

        assert observed["cold_minutes"] == 12.0 and observed["cold_runs"] == 24
        assert "warm_minutes" not in observed

    def test_a_task_only_workflow_without_drivers_counts_runs_with_overrides(self):
        """#921: templates/check-script is called with its own audio and
        lines every time; none of that makes runs incomparable."""
        definition = workflow(None, input_audio="asset:take.wav", lines=None)
        definition["steps"] = [{"name": "check", "task": "check_script"}]
        args = {"input_audio": "asset:other.mp4", "lines": ["a", "b"]}

        observed = observed_for(
            definition,
            [run(5, args), run(6, {"lines": ["x"]}), run(5, {})],
            arguments=args,
        )

        assert observed["runs"] == 3 and observed["cold_runs"] == 3

    def test_a_pipeline_step_keeps_the_ordinary_had_load_split(self):
        """A workflow that does load a model is unaffected - the split still
        comes from what the run actually logged."""
        definition = workflow(["num_frames"], num_frames=124)
        definition["steps"] = [{"name": "gen", "pipeline": {"class": "FluxPipeline"}}]

        observed = observed_for(
            definition,
            [run(10 * MINUTE, had_load=True), run(2 * MINUTE, had_load=False)],
        )

        assert observed["cold_minutes"] == 10.0 and observed["cold_runs"] == 1
        assert observed["warm_minutes"] == 2.0 and observed["warm_runs"] == 1

    def test_a_composed_workflow_step_also_keeps_the_ordinary_split(self):
        definition = workflow(["num_frames"], num_frames=124)
        definition["steps"] = [
            {"name": "shot", "workflow": {"path": "child.json"}},
        ]

        observed = observed_for(
            definition,
            [run(10 * MINUTE, had_load=True), run(2 * MINUTE, had_load=False)],
        )

        assert observed["cold_minutes"] == 10.0 and observed["cold_runs"] == 1
        assert observed["warm_minutes"] == 2.0 and observed["warm_runs"] == 1

    def test_missing_or_empty_steps_is_not_evidence_of_task_only(self):
        """An inline or otherwise step-less definition (every test above this
        class) must keep behaving exactly as it did before #439."""
        definition = workflow(["num_frames"], num_frames=124)

        observed = observed_for(
            definition,
            [run(10 * MINUTE, had_load=True), run(2 * MINUTE, had_load=False)],
        )

        assert observed["cold_minutes"] == 10.0 and observed["cold_runs"] == 1
        assert observed["warm_minutes"] == 2.0 and observed["warm_runs"] == 1


class TestACachedRunIsNotARun:
    def test_a_fully_reused_run_is_excluded(self):
        """It finished in seconds and wrote nothing; counting it collapses
        the figure for exactly the templates that get re-run most."""
        definition = workflow(["num_frames"], num_frames=124)

        observed = observed_for(
            definition,
            [
                run(10 * MINUTE),
                run(0.05 * MINUTE, manifest=[{"reused": True}, {"reused": True}]),
            ],
        )

        assert observed["runs"] == 1
        assert observed["cold_minutes"] == 10.0

    def test_a_partly_reused_run_still_counts(self):
        definition = workflow(["num_frames"], num_frames=124)

        observed = observed_for(
            definition,
            [run(10 * MINUTE, manifest=[{"reused": True}, {"step": "b"}])],
        )

        assert observed["runs"] == 1


class TestWhatItReports:
    def test_nothing_comparable_is_none_rather_than_an_empty_block(self):
        assert observed_for(workflow(["num_frames"], num_frames=124), []) is None

    def test_the_range_says_how_much_is_behind_the_median(self):
        observed = observed_for(
            workflow(["num_frames"], num_frames=124),
            [run(8 * MINUTE), run(9 * MINUTE), run(20 * MINUTE)],
        )

        assert observed["cold_minutes"] == 9.0
        assert observed["cold_range_minutes"] == [8.0, 20.0]

    def test_since_says_how_old_the_oldest_run_is(self):
        observed = observed_for(
            workflow(["num_frames"], num_frames=124),
            [
                run(8 * MINUTE, finished_at=1_700_000_000.0),
                run(8 * MINUTE, finished_at=1_600_000_000.0),
            ],
        )

        assert observed["since"] == "2020-09-13T12:26:40Z"

    def test_the_device_is_this_boxs(self):
        observed = observed_for(
            workflow(["num_frames"], num_frames=124),
            [run(8 * MINUTE)],
            device="cuda",
            device_name="NVIDIA GeForce RTX 3090",
        )

        assert observed["device"] == "cuda"
        assert observed["name"] == "NVIDIA GeForce RTX 3090"

    def test_a_zero_length_run_is_not_a_measurement(self):
        assert observed_for(workflow(None), [run(0)]) is None


class TestOffTheJobRow:
    """Condition 2 of the approval: bucket from the job row, not the run
    directory - one query, and figures that survive a pruned run dir."""

    def test_the_history_groups_finished_runs_by_workflow_name(self, tmp_path):
        history = JobHistory(tmp_path / "jobs.sqlite")
        with history._connect() as connection:
            connection.execute(
                "INSERT INTO jobs (id, status, started_at, finished_at, arguments,"
                " manifest, events, workflow_name) VALUES (?,?,?,?,?,?,?,?)",
                (
                    "a",
                    "succeeded",
                    100.0,
                    700.0,
                    "{}",
                    "[]",
                    json.dumps([{"type": "phase", "phase": "loading"}]),
                    "templates/x",
                ),
            )
            connection.execute(
                "INSERT INTO jobs (id, status, started_at, finished_at, arguments,"
                " manifest, events, workflow_name) VALUES (?,?,?,?,?,?,?,?)",
                (
                    "b",
                    "succeeded",
                    100.0,
                    220.0,
                    "{}",
                    "[]",
                    json.dumps([{"type": "phase", "phase": "generating"}]),
                    "templates/x",
                ),
            )

        rows = history.finished_runs()

        assert set(rows) == {("default", "templates/x")}
        assert [row["duration"] for row in rows[("default", "templates/x")]] == [
            600.0,
            120.0,
        ]
        assert [row["had_load"] for row in rows[("default", "templates/x")]] == [
            True,
            False,
        ]
        assert not any(row["events_at_cap"] for row in rows[("default", "templates/x")])

    def test_a_failed_or_unnamed_run_is_not_history(self, tmp_path):
        history = JobHistory(tmp_path / "jobs.sqlite")
        with history._connect() as connection:
            connection.executemany(
                "INSERT INTO jobs (id, status, started_at, finished_at, arguments,"
                " manifest, events, workflow_name) VALUES (?,?,?,?,?,?,?,?)",
                [
                    ("a", "failed", 1.0, 2.0, "{}", "[]", "[]", "templates/x"),
                    ("b", "cancelled", 1.0, 2.0, "{}", "[]", "[]", "templates/x"),
                    # No name: recorded before the column, or run inline
                    ("c", "succeeded", 1.0, 2.0, "{}", "[]", "[]", None),
                    # Never finished
                    ("d", "succeeded", 1.0, None, "{}", "[]", "[]", "templates/x"),
                ],
            )

        assert history.finished_runs() == {}

    def test_the_watermark_moves_when_a_row_lands(self, tmp_path):
        history = JobHistory(tmp_path / "jobs.sqlite")
        before = history.watermark()

        with history._connect() as connection:
            connection.execute(
                "INSERT INTO jobs (id, status, finished_at, workflow_name)"
                " VALUES (?,?,?,?)",
                ("a", "succeeded", 5.0, "templates/x"),
            )

        assert history.watermark() != before

    def test_the_watermark_moves_when_a_row_is_orphaned(self, tmp_path):
        """`orphan_workflow_history` (#274) detaches a row by clearing
        `workflow_name` rather than deleting it - an ordinary `COUNT(*)`
        would not see that, and `ObservedCosts` would keep serving the
        purged figure until an unrelated job happened to land."""
        history = JobHistory(tmp_path / "jobs.sqlite")
        with history._connect() as connection:
            connection.execute(
                "INSERT INTO jobs (id, status, started_at, finished_at,"
                " workspace, workflow_name) VALUES (?,?,?,?,?,?)",
                ("a", "succeeded", 1.0, 5.0, "default", "templates/x"),
            )
        before = history.watermark()
        assert ("default", "templates/x") in history.finished_runs()

        history.orphan_workflow_history("default", "templates/x")

        assert history.watermark() != before
        assert history.finished_runs() == {}

    def test_the_aggregate_recomputes_only_when_the_table_moves(self, tmp_path):
        history = JobHistory(tmp_path / "jobs.sqlite")
        costs = ObservedCosts(history)
        with history._connect() as connection:
            connection.execute(
                "INSERT INTO jobs (id, status, started_at, finished_at, arguments,"
                " manifest, events, workflow_name) VALUES (?,?,?,?,?,?,?,?)",
                ("a", "succeeded", 0.0, 600.0, "{}", "[]", "[]", "templates/x"),
            )

        assert costs.rows_for("templates/x")
        reads = []
        original = history.finished_runs
        history.finished_runs = lambda: (reads.append(1), original())[1]

        costs.rows_for("templates/x")
        costs.rows_for("templates/x")

        assert reads == [], "a warm cache re-queried the job table"

    def test_a_listing_reads_the_watermark_once(self, tmp_path):
        """list_workflows attaches a figure to every catalog entry; the
        watermark is a COUNT(*) under the history lock the worker also
        needs, so a listing takes it once, not once per workflow."""
        from dw.server.catalog import attach_observed

        history = JobHistory(tmp_path / "jobs.sqlite")
        with history._connect() as connection:
            connection.execute(
                "INSERT INTO jobs (id, status, started_at, finished_at, arguments,"
                " manifest, events, workflow_name) VALUES (?,?,?,?,?,?,?,?)",
                ("a", "succeeded", 0.0, 600.0, "{}", "[]", "[]", "templates/x"),
            )
        costs = ObservedCosts(history)
        reads = []
        original = history.watermark
        history.watermark = lambda: (reads.append(1), original())[1]

        details = {
            name: {"cost_drivers": {}, "variable_names": []}
            for name in ("templates/x", "templates/y", "templates/z")
        }
        definitions = {name: {"steps": []} for name in details}
        attach_observed(details, costs, definitions=definitions)

        assert len(reads) == 1

    def test_the_device_is_read_from_symbols_that_exist(self):
        """Caught in deployment: the lookup imported `get_memory_stats`,
        which is spelled `device_memory_stats`, and one try around both
        calls turned the ImportError into `device: null` on a box plainly
        running on CUDA - the silent null this field exists to replace. This
        asserts the symbols resolve rather than that any particular card is
        present, since the suite runs on CUDA, MPS and CPU."""
        from dw import get_device, get_device_type
        from dw.devices import card_name

        assert callable(get_device) and callable(get_device_type)
        assert callable(card_name)

        kind, _card = ObservedCosts(None).device()
        assert kind == get_device_type(get_device())

    def test_the_device_is_looked_up_once(self):
        costs = ObservedCosts(None)
        first = costs.device()

        costs._device = ("sentinel", "sentinel")

        assert costs.device() == ("sentinel", "sentinel") and first is not None

    def test_no_history_is_no_figure_rather_than_an_error(self):
        costs = ObservedCosts(None)

        assert costs.rows_for("templates/x") == []
        assert costs.observed("templates/x", workflow(None)) is None


class TestWorkspaceScoping:
    """#274: two workspaces that each save a workflow called the same name
    are different workflows, so a workspace-writable save's history must not
    leak into the other's. A shared, read-only catalog source keeps pooling
    across every workspace that ran it (#154) - that is what omitting
    `workspace` still means."""

    def _seeded_history(self, tmp_path):
        history = JobHistory(tmp_path / "jobs.sqlite")
        with history._connect() as connection:
            connection.executemany(
                "INSERT INTO jobs (id, status, started_at, finished_at,"
                " arguments, manifest, events, workspace, workflow_name)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                [
                    ("a", "succeeded", 0.0, 600.0, "{}", "[]", "[]", "ws-one", "shots"),
                    ("b", "succeeded", 0.0, 300.0, "{}", "[]", "[]", "ws-two", "shots"),
                    (
                        "c",
                        "succeeded",
                        0.0,
                        60.0,
                        "{}",
                        "[]",
                        "[]",
                        "ws-one",
                        "templates/catalog",
                    ),
                    (
                        "d",
                        "succeeded",
                        0.0,
                        90.0,
                        "{}",
                        "[]",
                        "[]",
                        "ws-two",
                        "templates/catalog",
                    ),
                ],
            )
        return history

    def test_a_workspace_writable_names_history_is_scoped_to_its_own_workspace(
        self, tmp_path
    ):
        history = self._seeded_history(tmp_path)
        costs = ObservedCosts(history)

        assert [
            row["duration"] for row in costs.rows_for("shots", workspace="ws-one")
        ] == [600.0]
        assert [
            row["duration"] for row in costs.rows_for("shots", workspace="ws-two")
        ] == [300.0]

    def test_a_shared_catalog_name_pools_across_every_workspace(self, tmp_path):
        history = self._seeded_history(tmp_path)
        costs = ObservedCosts(history)

        durations = sorted(
            row["duration"] for row in costs.rows_for("templates/catalog")
        )

        assert durations == [60.0, 90.0]

    def test_a_workspace_with_no_rows_of_its_own_sees_none(self, tmp_path):
        history = self._seeded_history(tmp_path)
        costs = ObservedCosts(history)

        assert costs.rows_for("shots", workspace="ws-three") == []


class TestDeleteWorkflowPurgesHistory:
    """#274: deleting a workflow must purge its (workspace, name) history so
    a name reused afterwards - in this workspace or a fresh copy of it - does
    not inherit the deleted copy's figures."""

    def test_orphaning_removes_only_that_workspace_and_name(self, tmp_path):
        history = JobHistory(tmp_path / "jobs.sqlite")
        with history._connect() as connection:
            connection.executemany(
                "INSERT INTO jobs (id, status, started_at, finished_at,"
                " arguments, manifest, events, workspace, workflow_name)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                [
                    ("a", "succeeded", 0.0, 60.0, "{}", "[]", "[]", "ws-one", "shots"),
                    ("b", "succeeded", 0.0, 90.0, "{}", "[]", "[]", "ws-two", "shots"),
                ],
            )

        history.orphan_workflow_history("ws-one", "shots")
        rows = history.finished_runs()

        assert ("ws-one", "shots") not in rows
        assert [row["duration"] for row in rows[("ws-two", "shots")]] == [90.0]


# Workflows that carry a curated `cost` and deliberately declare no drivers,
# with why. Listed rather than inferred, so adding a measured workflow is a
# decision about what moves its cost rather than a silent omission.
NO_DRIVERS = {
    # What it costs is the size of the image handed to it, which is an
    # asset rather than a variable - the accepted limit of static drivers.
    # `tile_size` only trades memory against passes over that same image.
    "workflows/templates/upscale-spandrel.json": "cost follows the input image",
    # Three prompt edits over one image: nothing numeric moves the run.
    "workflows/templates/consistent-set.json": "no variable moves the cost",
    # One LaMa pass (after one segment pass) over the image handed to it:
    # `dilate` grows the mask, not the work, so nothing moves the run (#974).
    "workflows/templates/remove-object.json": "cost follows the input image",
    "workflows/templates/segment-and-remove.json": "cost follows the input image",
    # What moves these is the length and size of the clip handed over, and a
    # driver may not be text; `shrink` and `feather` do not move them (#2269).
    "workflows/templates/composite-video.json": "cost follows the input clip",
    "workflows/templates/matte-video.json": "cost follows the input clip",
    # Size, steps and batch are fixed in the step; only prompt and seed are
    # variables, and neither moves the run (#1711).
    "workflows/models/krea2.json": "no variable moves the cost",
}


# Text-valued cost drivers, per template: a choice drawn from a short list. The
# exemption is keyed on the template so that one template's choice cannot hide
# a text driver appearing in another (#1243).
H3_KNOBS = {"weights_dtype", "lora_model_name", "attention_backend"}
TEXT_DRIVER_EXTRAS = {
    "workflows/templates/minimax/chained-segments.json": {
        "continuity",
        "shot",
        "anchor",
        "tier",
    },
    "workflows/templates/minimax/chain-matched-and-aligned.json": {
        "tier",
        "transformer_build",
    },
    "workflows/templates/minimax/chain-matched-to-audio.json": {
        "tier",
        "transformer_build",
    },
    "workflows/templates/minimax/chain-video-continuity.json": {
        "tier",
        "transformer_build",
    },
    "workflows/templates/minimax/dialogue-short.json": {"tier", "transformer_build"},
    "workflows/templates/minimax/music-video.json": {"tier", "transformer_build"},
    "workflows/templates/minimax/reference-to-video.json": {"transformer_build"},
    "workflows/templates/minimax/composable-references.json": {"transformer_build"},
    "workflows/templates/minimax/narrated-take.json": {
        "continuity",
        "shot",
        "anchor",
        "tier",
    },
    "workflows/templates/minimax/repair-segment.json": {"tier"},
}


def _composed_path_variables(steps):
    """The variables a composed step's `workflow.path` names, at any depth
    (a `for_each` or chain block nests its steps)."""
    names = set()
    for step in steps if isinstance(steps, list) else []:
        if not isinstance(step, dict):
            continue
        composed = step.get("workflow")
        path = composed.get("path") if isinstance(composed, dict) else None
        if isinstance(path, str) and path.startswith("variable:"):
            names.add(path[len("variable:") :])
        for value in step.values():
            if isinstance(value, dict) and isinstance(value.get("steps"), list):
                names |= _composed_path_variables(value["steps"])
        if isinstance(step.get("steps"), list):
            names |= _composed_path_variables(step["steps"])
    return names


def _text_drivers_allowed(relative, definition=None):
    allowed = set(TEXT_DRIVER_EXTRAS.get(relative, ()))
    # Which workflow a step composes is a choice of model, and moves the wall
    # clock like one: `portrait_workflow=models/qwen-image-2.1` (#1722)
    allowed |= _composed_path_variables((definition or {}).get("steps"))
    # Pika H3 Flex runs MiniMax-H3's weights, so H3's knobs move it alike (#1316)
    if relative.startswith(
        ("workflows/templates/minimax/", "workflows/templates/pika-h3/")
    ):
        allowed |= H3_KNOBS
    return allowed


class TestTheCatalogsDriversAreReal:
    """The sweep: a driver naming no variable checks nothing, which is the
    failure this whole module exists to avoid."""

    def test_every_declared_driver_is_a_variable_of_its_workflow(self):
        for path in sorted(
            glob.glob(
                os.path.join(REPO_ROOT, "workflows", "**", "*.json"), recursive=True
            )
        ):
            with open(path, encoding="utf-8") as handle:
                definition = json.load(handle)
            declared = definition.get("cost_drivers")
            if declared is None:
                continue
            variables = definition.get("variables") or {}
            for name in declared:
                assert name in variables, (
                    f"{os.path.relpath(path, REPO_ROOT)} declares cost driver "
                    f"'{name}', which it does not declare as a variable"
                )

    def test_a_driver_is_a_size_not_a_piece_of_text(self):
        """A prompt, a seed or a URL moves the output, not the wall clock,
        and bucketing on one gives every run its own bucket and so a
        permanent `runs: 1`. `num_images_per_prompt` is a count and is
        fine - the rule is the value's *type*, not the name's spelling.

        The exception is a configuration choice drawn from a short list:
        H3's weights dtype and LoRA move the wall clock and are text, and
        bucket by exact value (#866, Q5). So is the attention backend, which
        changes the wall clock by 2-4x (#931). The chained-segments template's
        continuity, shot and anchor are likewise short-list choices: a guide
        chain measured 13.5 min against last_frame's 9.6. The long-form
        templates' `tier` (draft, standard, best) is one too: it selects a
        bundle of canvas, steps and weights (bench/records/tiers.md). So is
        `transformer_build`, which picks whose int8 or int4 weights run
        (#2340, bench/records/h3-comfy-int8.md)."""
        never = {"seed", "prompt", "negative_prompt"}
        for path in sorted(
            glob.glob(
                os.path.join(REPO_ROOT, "workflows", "**", "*.json"), recursive=True
            )
        ):
            with open(path, encoding="utf-8") as handle:
                definition = json.load(handle)
            variables = definition.get("variables") or {}
            where = os.path.relpath(path, REPO_ROOT)
            for name in definition.get("cost_drivers") or []:
                assert name not in never, f"{where} buckets on '{name}'"
                allowed = _text_drivers_allowed(where.replace(os.sep, "/"), definition)
                assert name in allowed or not isinstance(variables.get(name), str), (
                    f"{where} buckets on '{name}', whose default is text"
                )

    def test_every_workflow_carrying_a_curated_cost_declares_its_drivers(self):
        """With no drivers the fallback is default-arguments-only, and real
        runs pass arguments - so an undeclared catalog keeps answering null
        for exactly the templates somebody bothered to measure."""
        missing = []
        for path in sorted(
            glob.glob(
                os.path.join(REPO_ROOT, "workflows", "**", "*.json"), recursive=True
            )
        ):
            with open(path, encoding="utf-8") as handle:
                definition = json.load(handle)
            if not definition.get("cost"):
                continue
            if definition.get("cost_drivers"):
                continue
            relative = os.path.relpath(path, REPO_ROOT)
            if relative in NO_DRIVERS:
                continue
            missing.append(relative)
        assert missing == []

    def test_a_per_entry_list_is_a_driver(self):
        """#763: a `per_entry` rate prices the run by its list's length, so
        the observed bucket must key on that length too - otherwise runs at
        one length shadow the estimate for every other."""
        missing = []
        for path in sorted(
            glob.glob(
                os.path.join(REPO_ROOT, "workflows", "**", "*.json"), recursive=True
            )
        ):
            with open(path, encoding="utf-8") as handle:
                definition = json.load(handle)
            drivers = definition.get("cost_drivers") or []
            for entry in definition.get("cost") or []:
                per = entry.get("per_entry") if isinstance(entry, dict) else None
                if per and per.get("variable") not in drivers:
                    missing.append(os.path.relpath(path, REPO_ROOT))
        assert missing == []

    def test_observed_figure_is_bucketed_by_list_length(self):
        from dw.server.observed_cost import observed_for

        definition = {
            "variables": {"windows": [{}, {}, {}]},
            "cost_drivers": ["windows"],
        }
        rows = [
            {
                "manifest": "[]",
                "arguments": json.dumps({"windows": [{}, {}, {}]}),
                "duration": 600,
                "had_load": True,
                "events_at_cap": False,
                "finished_at": 1,
            }
        ]
        assert observed_for(definition, rows, arguments={"windows": [{}] * 3})
        assert observed_for(definition, rows, arguments={"windows": [{}] * 5}) is None

    def test_a_composed_workflow_variable_is_a_driver(self):
        """#1722's bounce: `portrait_workflow=models/qwen-image-2.1` bucketed
        with the z-image runs, so the plan quoted their observed minutes for
        another model and named no Qwen. A workflow that declares drivers
        and lets a variable choose a composed child must bucket on it; one
        with no drivers already treats any override as not comparable."""
        missing = []
        for path in sorted(
            glob.glob(
                os.path.join(REPO_ROOT, "workflows", "**", "*.json"), recursive=True
            )
        ):
            with open(path, encoding="utf-8") as handle:
                definition = json.load(handle)
            drivers = definition.get("cost_drivers")
            if not drivers:
                continue
            for name in _composed_path_variables(definition.get("steps")):
                if name not in drivers:
                    missing.append(f"{os.path.relpath(path, REPO_ROOT)}: {name}")
        assert missing == []

    def test_an_overridden_portrait_workflow_is_not_the_default_bucket(self):
        from dw.server.observed_cost import observed_for

        path = os.path.join(
            REPO_ROOT, "workflows", "templates", "minimax", "dialogue-short.json"
        )
        with open(path, encoding="utf-8") as handle:
            definition = json.load(handle)
        rows = [
            {
                "manifest": "[]",
                "arguments": "{}",
                "duration": 2316,
                "had_load": True,
                "events_at_cap": False,
                "finished_at": 1,
            }
        ]
        assert observed_for(definition, rows, arguments={})
        assert (
            observed_for(
                definition,
                rows,
                arguments={"portrait_workflow": "models/qwen-image-2.1"},
            )
            is None
        )

    def test_the_minimax_templates_declare_drivers(self):
        """#91's report was about these specifically."""
        found = glob.glob(
            os.path.join(REPO_ROOT, "workflows", "templates", "minimax", "*.json")
        )
        assert found
        for path in found:
            with open(path, encoding="utf-8") as handle:
                definition = json.load(handle)
            assert definition.get("cost_drivers"), os.path.relpath(path, REPO_ROOT)


class TestH3KnobsSplitTheBucket:
    """#866 stage B: a run that overrode a knob with no rule to scale by no
    longer pools with the runs at the default."""

    @staticmethod
    def h3():
        return workflow(
            ["num_frames", "weights_dtype", "lora_model_name", "attention_backend"],
            num_frames=124,
            weights_dtype="{int4}",
            lora_model_name="lightx2v/Minimax-h3-Turbo",
            attention_backend=None,
        )

    def test_an_int8_run_does_not_pool_with_int4_runs(self):
        rows = [
            run(8 * MINUTE, {}),
            run(8 * MINUTE, {"weights_dtype": "{int4}"}),
            run(20 * MINUTE, {"weights_dtype": "{int8}"}),
        ]
        default = observed_for(self.h3(), rows)
        assert (default["runs"], default["cold_minutes"]) == (2, 8.0)
        int8 = observed_for(self.h3(), rows, arguments={"weights_dtype": "{int8}"})
        assert (int8["runs"], int8["cold_minutes"]) == (1, 20.0)

    def test_a_lora_buckets_by_its_exact_name(self):
        rows = [
            run(8 * MINUTE, {}),
            run(12 * MINUTE, {"lora_model_name": None}),
            run(9 * MINUTE, {"lora_model_name": "someone/other-lora"}),
        ]
        assert observed_for(self.h3(), rows)["runs"] == 1
        none = observed_for(self.h3(), rows, arguments={"lora_model_name": None})
        assert none["cold_minutes"] == 12.0
        other = observed_for(
            self.h3(), rows, arguments={"lora_model_name": "someone/other-lora"}
        )
        assert other["cold_minutes"] == 9.0

    def test_a_native_attention_run_leaves_the_default_bucket(self):
        rows = [run(8 * MINUTE, {}), run(11 * MINUTE, {"attention_backend": "native"})]
        assert observed_for(self.h3(), rows)["runs"] == 1
        native = observed_for(
            self.h3(), rows, arguments={"attention_backend": "native"}
        )
        assert native["cold_minutes"] == 11.0


@pytest.mark.parametrize("value", [None, "", "[]", "not json"])
def test_a_manifest_that_will_not_parse_is_not_a_cached_run(value):
    from dw.server.observed_cost import _every_step_was_reused

    assert _every_step_was_reused(value) is False


class TestTheBucketAPlanAsksFor:
    """#154: the listing asks with no arguments and gets the defaults'
    bucket; a plan asks with the caller's own values and gets the figure for
    the run it is about to quote."""

    def test_the_callers_values_choose_the_bucket(self):
        definition = workflow(["num_frames"], num_frames=124)

        observed = observed_for(
            definition,
            [
                run(8 * MINUTE, {"num_frames": 124}),
                run(16 * MINUTE, {"num_frames": 248}),
            ],
            arguments={"num_frames": 248},
        )

        assert observed["cold_minutes"] == 16.0
        assert observed["cold_runs"] == 1
        # And says which run it is a figure for, not what the defaults are
        assert observed["drivers"] == {"num_frames": 248}

    def test_a_shape_this_box_has_never_run_reports_nothing(self):
        definition = workflow(["num_frames"], num_frames=124)

        assert (
            observed_for(
                definition,
                [run(8 * MINUTE, {"num_frames": 124})],
                arguments={"num_frames": 500},
            )
            is None
        )

    def test_without_declared_drivers_an_override_is_not_comparable(self):
        """Nothing is declared to matter, so a run that changed something
        cannot be said to be comparable to one that did not."""
        definition = workflow(num_frames=124)

        assert (
            observed_for(
                definition,
                [run(8 * MINUTE)],
                arguments={"num_frames": 124},
            )
            is None
        )

    def test_a_list_driver_buckets_on_the_callers_length(self):
        definition = workflow(["shots"], shots=[{"name": "a"}, {"name": "b"}])

        observed = observed_for(
            definition,
            [
                run(10 * MINUTE, {"shots": [{"name": "a"}, {"name": "b"}]}),
                run(20 * MINUTE, {"shots": [{"name": n} for n in "abcd"]}),
            ],
            arguments={"shots": [{"name": n} for n in "wxyz"]},
        )

        assert observed["cold_minutes"] == 20.0
        assert observed["drivers"] == {"shots": 4}


class TestByCard:
    """#462: a row names the card it ran on, and a figure counts only the
    rows from the card this server runs on - a 3090 run says nothing about a
    4090 estimate, whichever index either had."""

    CARD = "NVIDIA GeForce RTX 3090"

    @staticmethod
    def _history(tmp_path, devices):
        """Rows as a server before #693 wrote them - the `device` label
        alone - then the history reopened, so every row reaches the reader
        through the migration's backfill."""
        history = JobHistory(tmp_path / "jobs.sqlite")
        with history._connect() as connection:
            connection.execute("ALTER TABLE jobs DROP COLUMN device_ordinal")
            connection.execute("ALTER TABLE jobs DROP COLUMN device_card")
            for index, device in enumerate(devices):
                connection.execute(
                    "INSERT INTO jobs (id, status, started_at, finished_at,"
                    " arguments, manifest, events, workflow_name, device)"
                    " VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        f"job-{index}",
                        "succeeded",
                        0.0,
                        60.0,
                        "{}",
                        "[]",
                        "[]",
                        "templates/x",
                        device,
                    ),
                )
        return JobHistory(tmp_path / "jobs.sqlite")

    def _costs(self, history, monkeypatch, default):
        # The default card is this card's model when `default`, else another
        monkeypatch.setattr(
            "dw.devices.card_name",
            lambda device=None: self.CARD if default else "Some Other Card",
        )
        costs = ObservedCosts(history)
        # What device() would have read from torch on a 3090 box
        costs._device = ("cuda", self.CARD)
        costs._card = self.CARD
        return costs

    def test_only_rows_from_this_card_count_whichever_index_they_had(
        self, tmp_path, monkeypatch
    ):
        history = self._history(
            tmp_path,
            [
                "cuda:0 NVIDIA GeForce RTX 4090",
                "cuda:0 NVIDIA GeForce RTX 4090",
                "cuda:1 NVIDIA GeForce RTX 3090",
            ],
        )
        costs = self._costs(history, monkeypatch, default=True)

        observed = costs.observed("templates/x", workflow())

        assert observed["runs"] == 1

    def test_a_card_with_no_rows_of_its_own_has_no_figure(self, tmp_path, monkeypatch):
        history = self._history(
            tmp_path,
            ["cuda:0 NVIDIA GeForce RTX 4090", "cuda:0 NVIDIA GeForce RTX 4090"],
        )
        costs = self._costs(history, monkeypatch, default=True)

        assert costs.observed("templates/x", workflow()) is None

    def test_rows_from_before_jobs_carried_a_device_count_on_the_default_card(
        self, tmp_path, monkeypatch
    ):
        history = self._history(
            tmp_path, [None, None, "cuda:0 NVIDIA GeForce RTX 4090"]
        )
        costs = self._costs(history, monkeypatch, default=True)

        assert costs.observed("templates/x", workflow())["runs"] == 2

    def test_rows_from_before_jobs_carried_a_device_do_not_count_for_another_model(
        self, tmp_path, monkeypatch
    ):
        history = self._history(tmp_path, [None, None, "cuda:1 " + self.CARD])
        costs = self._costs(history, monkeypatch, default=False)

        assert costs.observed("templates/x", workflow())["runs"] == 1

    def test_old_rows_count_for_the_non_default_card_of_the_same_model(
        self, tmp_path, monkeypatch
    ):
        """#1278: two identical cards, only pre-device rows, plan routed to
        cuda:1 - the rows ran on the default card, a card of the same name."""
        monkeypatch.setattr(
            "dw.devices.card_name", lambda device=None: "NVIDIA GeForce RTX 3090"
        )
        monkeypatch.setattr("dw.devices.detect_device", lambda: "cuda:0")
        costs = ObservedCosts(self._history(tmp_path, [None] * 7))
        costs._device = ("cuda", "NVIDIA GeForce RTX 3090")
        costs._card = "NVIDIA GeForce RTX 3090"

        observed = costs.observed("templates/x", workflow(), card="cuda:1")

        assert observed is not None
        assert observed["runs"] == 7

    def _two_card_costs(self, tmp_path, monkeypatch, devices):
        names = {
            "cuda:0": "NVIDIA GeForce RTX 3090",
            "cuda:1": "NVIDIA GeForce RTX 4090",
        }
        monkeypatch.setattr("dw.devices.card_name", lambda device=None: names[device])
        monkeypatch.setattr(
            "dw.devices.is_default_device", lambda device=None: device == "cuda:0"
        )
        monkeypatch.setattr("dw.devices.detect_device", lambda: "cuda:0")
        costs = ObservedCosts(self._history(tmp_path, devices))
        costs._device = ("cuda", names["cuda:0"])
        costs._card = names["cuda:0"]
        return costs

    def test_a_named_card_quotes_only_its_own_runs(self, tmp_path, monkeypatch):
        costs = self._two_card_costs(
            tmp_path,
            monkeypatch,
            [
                "cuda:0 NVIDIA GeForce RTX 3090",
                "cuda:0 NVIDIA GeForce RTX 3090",
                "cuda:0 NVIDIA GeForce RTX 3090",
                "cuda:1 NVIDIA GeForce RTX 4090",
            ],
        )

        on_second = costs.observed("templates/x", workflow(), card="cuda:1")
        on_first = costs.observed("templates/x", workflow(), card="cuda:0")
        default = costs.observed("templates/x", workflow())

        assert on_second["runs"] == 1
        assert on_second["device"] == "cuda"
        assert on_second["name"] == "NVIDIA GeForce RTX 4090"
        assert on_first["runs"] == 3
        assert on_first["name"] == "NVIDIA GeForce RTX 3090"
        # No card named: the server's own, as before
        assert default["runs"] == 3

    def test_a_named_card_with_no_runs_of_its_own_has_no_figure(
        self, tmp_path, monkeypatch
    ):
        costs = self._two_card_costs(
            tmp_path, monkeypatch, ["cuda:0 NVIDIA GeForce RTX 3090"]
        )

        assert costs.observed("templates/x", workflow(), card="cuda:1") is None
        assert costs.observed("templates/x", workflow(), card="cuda:0")["runs"] == 1

    def test_a_row_recorded_with_the_fields_counts_by_its_card(
        self, tmp_path, monkeypatch
    ):
        history = JobHistory(tmp_path / "jobs.sqlite")
        for job_id, ordinal, card in [
            ("a", "cuda:1", self.CARD),
            ("b", "cuda:0", "NVIDIA GeForce RTX 4090"),
        ]:
            job = Job({"workflow_name": "x", "catalog_name": "templates/x"})
            job.id = job_id
            job.status = "succeeded"
            job.started_at, job.finished_at = 0.0, 60.0
            job.device_ordinal, job.device_card = ordinal, card
            history.record(job)
        costs = self._costs(history, monkeypatch, default=True)

        assert costs.observed("templates/x", workflow())["runs"] == 1


class TestRecentRuns:
    def test_the_median_follows_the_newest_runs_not_the_whole_history(self):
        """A box that got faster stops quoting its old speed (#1037)."""
        definition = workflow(["num_frames"], num_frames=124)
        old = [run(8 * MINUTE, finished_at=1_700_000_000.0 + day) for day in range(20)]
        new = [run(4 * MINUTE, finished_at=1_800_000_000.0 + day) for day in range(5)]
        # Handed over oldest-last on purpose: the order must not matter
        observed = observed_for(definition, new + old, arguments={})
        assert observed["cold_minutes"] == 4.0
        assert observed["cold_runs"] == 25
        assert observed["cold_range_minutes"] == [4.0, 8.0]
        shuffled = observed_for(definition, old + new, arguments={})
        assert shuffled["cold_minutes"] == 4.0


def shots(*frames):
    return [{"prompt": "p", "num_frames": value} for value in frames]


class TestEntryFrames:
    """A bucket reports the frames its cold figure was measured at (#1696).

    A list driver buckets on its length, so a run whose entries ran longer
    lands in the same bucket; the plan rescales by these frames rather than
    discarding the history (#796).
    """

    def test_the_block_carries_the_median_of_its_cold_runs_summed_frames(self):
        definition = workflow(["shots"], shots=shots(124, 124))
        rows = [
            run(
                8 * MINUTE,
                arguments={"shots": shots(124, 124)},
                finished_at=1_700_000_001.0,
            ),
            run(
                9 * MINUTE,
                arguments={"shots": shots(124, 345)},
                finished_at=1_700_000_002.0,
            ),
            run(
                10 * MINUTE,
                arguments={"shots": shots(345, 345)},
                finished_at=1_700_000_003.0,
            ),
        ]
        observed = observed_for(definition, rows, arguments={})
        assert observed["cold_runs"] == 3
        assert observed["entry_frames"] == 469.0

    def test_a_run_s_defaults_count_toward_its_frames(self):
        definition = workflow(["shots"], shots=shots(124, 124))
        observed = observed_for(definition, [run(8 * MINUTE)], arguments={})
        assert observed["entry_frames"] == 248.0

    def test_warm_runs_do_not_move_the_cold_frames(self):
        definition = workflow(["shots"], shots=shots(124, 124))
        rows = [
            run(8 * MINUTE, finished_at=1_700_000_001.0),
            run(
                2 * MINUTE,
                arguments={"shots": shots(345, 345)},
                had_load=False,
                finished_at=1_700_000_002.0,
            ),
        ]
        observed = observed_for(definition, rows, arguments={})
        assert observed["entry_frames"] == 248.0

    def test_entries_without_frames_report_none(self):
        definition = workflow(["shots"], shots=[{"prompt": "a"}, {"prompt": "b"}])
        observed = observed_for(definition, [run(8 * MINUTE)], arguments={})
        assert "entry_frames" not in observed

    def test_a_scalar_driver_reports_none(self):
        definition = workflow(["num_frames"], num_frames=124)
        observed = observed_for(definition, [run(8 * MINUTE)], arguments={})
        assert "entry_frames" not in observed


def test_the_plan_lookup_offers_this_cards_cold_runs_to_borrow(monkeypatch):
    """#2207: the lookup `validate_workflow` plans with carries the cold runs
    of the workflow, newest per bucket, warm ones left out."""
    from dw.server.admission_plan import _observed_lookup
    from dw.server.observed_cost import ObservedCosts

    def row(arguments, had_load, finished_at):
        return {
            "arguments": json.dumps(arguments),
            "manifest": None,
            "duration": 100.0,
            "finished_at": finished_at,
            "had_load": had_load,
        }

    rows = [
        row({"num_frames": 241, "seed": 1}, True, 1),
        row({"num_frames": 241, "seed": 2}, True, 2),
        row({"num_frames": 121}, False, 3),
    ]
    costs = ObservedCosts.__new__(ObservedCosts)
    monkeypatch.setattr(costs, "rows_on_card", lambda name, **kwargs: rows)
    state = SimpleNamespace(observed_costs=costs)
    definition = {
        "cost_drivers": ["num_frames"],
        "variables": {"num_frames": 401, "seed": 0},
        "steps": [{"name": "video", "pipeline": {}}],
    }

    lookup = _observed_lookup(
        state,
        None,
        SimpleNamespace(writable=False),
        "Basic",
        definition,
        None,
    )

    assert lookup.cold_arguments() == [{"num_frames": 241, "seed": 2}]


class TestConditioningSplitsTheBucket:
    """#2217: `motion` and `guides` are not cost drivers, but `cost` prices
    them, so a run's history counts only for a run that lays in as many
    guides and video references of the same length. Real clips, real probe."""

    H3 = "diffusers.modular_pipelines.minimax_h3."

    @pytest.fixture
    def clips(self, tmp_path, monkeypatch):
        pytest.importorskip("diffusers.modular_pipelines.minimax_h3")
        from tests.test_h3_mask import write_video

        monkeypatch.setenv("DW_ASSET_DIR", str(tmp_path))
        write_video(tmp_path / "motion.mp4", frames=48)
        write_video(tmp_path / "short.mp4", frames=24)
        return {"motion": "asset:motion.mp4", "short": "asset:short.mp4"}

    def definition(self):
        template = json.loads(
            open(
                os.path.join(
                    REPO_ROOT, "workflows/templates/minimax/reference-to-video.json"
                )
            ).read()
        )
        template["variables"].update(motion="asset:motion.mp4", guides=[])
        arguments = template["steps"][0]["pipeline"]["arguments"]
        arguments["references"].append(
            {
                "reference_type": self.H3 + "MiniMaxH3VideoReference",
                "from_file": "variable:motion",
            }
        )
        arguments["guides"] = "variable:guides"
        template["cost"] = [
            {
                "device": "cuda",
                "name": "RTX 3090",
                "minutes": 19.5,
                "video_reference_exponent": 2.0,
                "guide_factor": 2.0,
            }
        ]
        return template

    def guided(self, clips, count=1):
        guide = {"video": clips["motion"], "frame": 0}
        return {"motion": None, "guides": [guide] * count}

    def rows(self, clips):
        return [
            run(14 * MINUTE, {}),
            run(7 * MINUTE, self.guided(clips)),
            run(3 * MINUTE, {"motion": None}),
        ]

    def test_each_arm_is_quoted_from_its_own_runs(self, clips):
        definition, rows = self.definition(), self.rows(clips)

        for arguments, minutes in (
            ({}, 14.0),
            (self.guided(clips), 7.0),
            ({"motion": None}, 3.0),
        ):
            observed = observed_for(definition, rows, arguments=arguments)
            assert (observed["runs"], observed["cold_minutes"]) == (1, minutes)

    def test_another_length_or_guide_count_is_not_comparable(self, clips):
        definition, rows = self.definition(), self.rows(clips)

        assert observed_for(definition, rows, arguments={"motion": clips["short"]}) is (
            None
        )
        assert observed_for(definition, rows, arguments=self.guided(clips, 2)) is None

    def test_a_clip_of_the_same_length_is_comparable(self, clips, tmp_path):
        (tmp_path / "twin.mp4").write_bytes((tmp_path / "motion.mp4").read_bytes())

        observed = observed_for(
            self.definition(), self.rows(clips), arguments={"motion": "asset:twin.mp4"}
        )

        assert observed["cold_minutes"] == 14.0

    def test_each_arm_has_its_own_run_to_borrow(self, clips):
        assert len(cold_bucket_arguments(self.definition(), self.rows(clips))) == 3


class TestAStalledRunIsLeftOut:
    """#2220: a run that sat in a host memory stall says what the host was
    doing, not what the workflow costs."""

    @staticmethod
    def stalled(seconds):
        return [
            {"step": "a", "timing": {"host_stall_s": seconds / 2}},
            {"step": "b", "timing": {"host_stall_s": seconds / 2}},
        ]

    def test_a_stalled_run_does_not_reach_the_median(self):
        rows = [run(3 * MINUTE), run(9 * MINUTE, manifest=self.stalled(300))]
        observed = observed_for(workflow(), rows)
        assert observed["runs"] == 1
        assert observed["cold_minutes"] == 3.0

    def test_history_of_stalled_runs_only_reports_nothing(self):
        rows = [run(7 * MINUTE, manifest=self.stalled(200))]
        assert observed_for(workflow(), rows) is None
        assert cold_bucket_arguments(workflow(), rows) == []

    @pytest.mark.parametrize("duration, stall", [(20 * MINUTE, 60), (30, 8)])
    def test_an_immaterial_stall_still_counts(self, duration, stall):
        rows = [run(duration, manifest=self.stalled(stall))]
        assert observed_for(workflow(), rows)["runs"] == 1
