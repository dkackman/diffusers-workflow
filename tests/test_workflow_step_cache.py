"""Integration tests: Workflow.run consults the step cache to skip
re-executing a step whose resolved definition, seed, and upstream results
are unchanged since the last run in this process.
"""

import copy
import os
from unittest.mock import MagicMock, patch

import pytest
import torch
from diffusers.utils.export_utils import encode_video
from PIL import Image

from dw.events import RunContext
from dw.media_types import AudioVideo
from dw.step_cache import deep_equal, step_cache
from dw.step import Step
from dw.pipeline_processors import adapters
from dw.pipeline_processors.config_objects import get_group_offload_configuration
from dw.pipeline_processors.pipeline import Pipeline
from dw import workflow_probes
from dw import workflow_run as workflow_run_module
from dw.workflow import Workflow


@pytest.fixture(autouse=True)
def _scales_through_the_mock():
    """The warm path sets LoRA scales layer by layer (set_adapter_scales);
    the mocked models here have no peft layers, so route it to the mock's
    set_adapters, which is what these tests read back."""
    with patch.object(
        adapters,
        "set_adapter_scales",
        lambda model, names, weights: model.set_adapters(names, weights),
    ):
        yield


def _mock_pipeline_load(self, shared_components):
    self.pipeline = MagicMock()


class FakeResult:
    """Minimal stand-in for dw.result.Result - just enough surface for the
    workflow loop: .save() records saved_files, .result_list is returned
    from a run(), and a cache hit reads .saved_files without calling save()
    again."""

    def __init__(self):
        self.result_list = []
        self.saved_files = []
        self.selected = None

    def save(self, output_dir, base_name):
        # Files are really written: a cache hit only counts when every file
        # the cached entry names still exists on disk
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f"{base_name}.png")
        with open(path, "wb") as handle:
            handle.write(b"")
        self.saved_files = [path]
        return self.saved_files


def _workflow_def():
    return {
        "id": "test_step_cache",
        # Fixed so step_seed is identical across runs - Workflow.run draws a
        # fresh random seed per run when none is set, which would make the
        # cache key differ every time and defeat these tests' whole point.
        "seed": 42,
        "variables": {"prompt": "a cat"},
        "steps": [
            {
                "name": "generate",
                "pipeline": {
                    "configuration": {"component_type": "{MockPipeline}"},
                    "from_pretrained_arguments": {"model_name": "model-generate"},
                    "arguments": {"prompt": "variable:prompt"},
                },
            }
        ],
    }


def build_test_workflow_and_call_count_spy(output_dir):
    """Returns (workflow, call_count) where call_count() reports how many
    times the step's body (Step.run) actually executed."""
    workflow = Workflow(_workflow_def(), output_dir, "test.json")

    calls = {"n": 0}

    def fake_step_run(self, previous_results, previous_pipelines, step_action):
        calls["n"] += 1
        return FakeResult()

    patchers = [
        patch.object(Step, "run", fake_step_run),
        patch.object(Pipeline, "load", _mock_pipeline_load),
    ]
    for p in patchers:
        p.start()
    workflow._test_patcher = patchers

    def call_count():
        return calls["n"]

    return workflow, call_count


def test_second_run_with_unchanged_step_reuses_cached_result(tmp_path):
    step_cache.clear()
    workflow, call_count = build_test_workflow_and_call_count_spy(str(tmp_path))

    try:
        workflow.run({})
        workflow.run({})

        assert call_count() == 1
    finally:
        for p in workflow._test_patcher:
            p.stop()


def test_a_fully_cached_rerun_loads_no_pipeline(tmp_path):
    """Two runs that share no pipelines dict are the released-pipeline case:
    the second run's hit must not load a model nothing will call."""
    step_cache.clear()
    workflow, call_count = build_test_workflow_and_call_count_spy(str(tmp_path))

    try:
        with patch.object(Pipeline, "load") as load:
            workflow.run({})
            loads_first_run = load.call_count
            workflow.run({})
        assert call_count() == 1
        assert load.call_count == loads_first_run
        # release_pipeline and the worker's prior-key map still address it
        assert "generate" in workflow.pipeline_ownership.keys_by_step
    finally:
        for p in workflow._test_patcher:
            p.stop()


def test_second_run_with_changed_variable_recomputes_that_step(tmp_path):
    step_cache.clear()
    workflow, call_count = build_test_workflow_and_call_count_spy(str(tmp_path))

    try:
        workflow.run({"prompt": "a cat"})
        workflow.run({"prompt": "a dog"})

        assert call_count() == 2
    finally:
        for p in workflow._test_patcher:
            p.stop()


def test_uncopyable_step_argument_degrades_to_no_caching_rather_than_crashing(
    tmp_path,
):
    """A realized argument that copy.deepcopy chokes on makes the step
    uncacheable - the run must continue normally, not abort."""

    class NotCopyable:
        def __deepcopy__(self, memo):
            raise TypeError("this object cannot be copied")

    original_realize_args = workflow_run_module.realize_args

    def realize_and_poison(target, base_dir, apply_key_conventions=True):
        original_realize_args(
            target, base_dir, apply_key_conventions=apply_key_conventions
        )
        if isinstance(target, list):  # the steps list, not the variables dict
            target[0]["pipeline"]["arguments"]["image"] = NotCopyable()

    step_cache.clear()
    workflow, call_count = build_test_workflow_and_call_count_spy(str(tmp_path))

    try:
        with patch.object(workflow_run_module, "realize_args", realize_and_poison):
            workflow.run({})
            workflow.run({})

        # Neither run raised, and neither was served from cache
        assert call_count() == 2
    finally:
        for p in workflow._test_patcher:
            p.stop()


def _pipeline_reference_workflow_def():
    return {
        "id": "test_step_cache_pipeline_reference",
        "seed": 42,
        "variables": {"prompt_b": "x"},
        "steps": [
            {
                "name": "A",
                "pipeline": {
                    "configuration": {"component_type": "{MockPipeline}"},
                    "from_pretrained_arguments": {"model_name": "model-a"},
                    # Constant - never changes across runs, so A alone would
                    # otherwise be eligible for a cache hit.
                    "arguments": {"prompt": "a fixed prompt"},
                },
            },
            {
                "name": "B",
                "pipeline_reference": {
                    "reference_name": "A",
                    "arguments": {"prompt": "variable:prompt_b"},
                },
            },
        ],
    }


def build_pipeline_reference_workflow_and_call_count_spy(output_dir):
    workflow = Workflow(_pipeline_reference_workflow_def(), output_dir, "test.json")

    calls = {"n": 0}

    def fake_step_run(self, previous_results, previous_pipelines, step_action):
        calls["n"] += 1
        return FakeResult()

    patchers = [
        patch.object(Step, "run", fake_step_run),
        patch.object(Pipeline, "load", _mock_pipeline_load),
    ]
    for p in patchers:
        p.start()
    workflow._test_patcher = patchers

    def call_count():
        return calls["n"]

    return workflow, call_count


def test_pipeline_reference_still_resolves_when_referenced_step_is_cache_eligible(
    tmp_path,
):
    """A step reached by a later step's pipeline_reference may be served
    from cache - create_step_action runs on a hit too, so
    pipeline_ownership.keys_by_step still records the referenced step's pipeline and
    the referencing step's lookup resolves.

    Here A's inputs never change (so A hits on run 2) while B's inputs
    change every run (so B always re-executes and always needs to resolve
    its pipeline_reference to 'A' this run)."""
    step_cache.clear()
    workflow, call_count = build_pipeline_reference_workflow_and_call_count_spy(
        str(tmp_path)
    )

    try:
        workflow.run({"prompt_b": "first"})
        workflow.run({"prompt_b": "second"})

        # A executed once (run 2 was a cache hit), B executed both runs.
        assert call_count() == 3
    finally:
        for p in workflow._test_patcher:
            p.stop()


def test_cache_hit_still_touches_the_steps_pipeline(tmp_path):
    """A hit must run create_step_action's bookkeeping - it is the only
    caller of touch_pipeline, and the worker evicts every pipeline a run
    did not touch."""
    step_cache.clear()
    workflow, call_count = build_test_workflow_and_call_count_spy(str(tmp_path))
    pipelines = {}

    try:
        cold = RunContext()
        workflow.run({}, previous_pipelines=pipelines, context=cold)
        warm = RunContext()
        workflow.run({}, previous_pipelines=pipelines, context=warm)

        assert call_count() == 1  # the second run was a cache hit
        assert cold.touched_pipelines
        assert warm.touched_pipelines == cold.touched_pipelines
    finally:
        for p in workflow._test_patcher:
            p.stop()


def _shared_components_workflow_def():
    return {
        "id": "test_step_cache_shared_components",
        "seed": 42,
        "variables": {"prompt_b": "x"},
        "steps": [
            {
                "name": "A",
                "pipeline": {
                    "configuration": {"component_type": "{MockPipeline}"},
                    "from_pretrained_arguments": {"model_name": "model-a"},
                    "shared_components": ["text_encoder"],
                    # Constant across runs, so A is cache-eligible from run 2
                    "arguments": {"prompt": "a fixed prompt"},
                },
            },
            {
                "name": "B",
                "pipeline": {
                    "configuration": {"component_type": "{MockPipeline}"},
                    "from_pretrained_arguments": {"model_name": "model-b"},
                    "reused_components": ["text_encoder"],
                    "arguments": {"prompt": "variable:prompt_b"},
                },
            },
        ],
    }


def _run_twice_recording_order(tmp_path, definition, argument_sets):
    step_cache.clear()
    workflow = Workflow(definition, str(tmp_path), "test.json")
    order = []

    def fake_step_run(self, previous_results, previous_pipelines, step_action):
        order.append(self.name)
        return FakeResult()

    patchers = [
        patch.object(Step, "run", fake_step_run),
        patch.object(Pipeline, "load", _mock_pipeline_load),
    ]
    for p in patchers:
        p.start()
    try:
        for arguments in argument_sets:
            workflow.run(arguments)
    finally:
        for p in patchers:
            p.stop()
    return order


def test_a_step_borrowing_a_pipeline_misses_when_the_source_model_changes(tmp_path):
    definition = _pipeline_reference_workflow_def()
    definition["variables"]["model_a"] = "m1"
    definition["steps"][0]["pipeline"]["from_pretrained_arguments"]["model_name"] = (
        "variable:model_a"
    )
    order = _run_twice_recording_order(
        tmp_path,
        definition,
        [{"model_a": "m1", "prompt_b": "x"}, {"model_a": "m2", "prompt_b": "x"}],
    )
    assert order == ["A", "B", "A", "B"]


def test_a_step_reusing_components_misses_when_the_sharing_model_changes(tmp_path):
    definition = _shared_components_workflow_def()
    definition["variables"]["model_a"] = "m1"
    definition["steps"][0]["pipeline"]["from_pretrained_arguments"]["model_name"] = (
        "variable:model_a"
    )
    order = _run_twice_recording_order(
        tmp_path,
        definition,
        [{"model_a": "m1", "prompt_b": "x"}, {"model_a": "m2", "prompt_b": "x"}],
    )
    assert order[len(order) // 2 :] == order[: len(order) // 2]


def _mock_pipeline_load_with_sharing(self, shared_components):
    """Stand-in for Pipeline.load that keeps the sharing contract: a fresh
    load resolves what it reuses and publishes what it shares."""
    self.resolve_reused_components(shared_components)
    self.pipeline = MagicMock()
    self.publish_shared_components(shared_components)


def test_cache_hit_republishes_shared_components_for_a_later_cold_step(tmp_path):
    """A hit on the sharing step must still republish into this run's
    shared_components dict, or a later step that has to load fresh raises
    'Cannot reuse component ... Shared so far: nothing'."""
    step_cache.clear()
    workflow = Workflow(_shared_components_workflow_def(), str(tmp_path), "test.json")
    pipelines = {}

    def fake_step_run(self, previous_results, previous_pipelines, step_action):
        return FakeResult()

    patchers = [
        patch.object(Step, "run", fake_step_run),
        patch.object(Pipeline, "load", _mock_pipeline_load_with_sharing),
    ]
    for p in patchers:
        p.start()
    try:
        workflow.run({"prompt_b": "first"}, previous_pipelines=pipelines)
        workflow.run({"prompt_b": "first"}, previous_pipelines=pipelines)

        # B's pipeline is gone (released, or evicted by the worker), so run
        # three must load it fresh while A is served from cache
        b_key = workflow.pipeline_ownership.keys_by_step["B"]
        pipelines.pop(b_key, None)

        seen = []
        original_resolve = Pipeline.resolve_reused_components

        def recording_resolve(self, shared_components):
            seen.append(sorted(shared_components))
            return original_resolve(self, shared_components)

        with patch.object(Pipeline, "resolve_reused_components", recording_resolve):
            workflow.run({"prompt_b": "second"}, previous_pipelines=pipelines)

        # Only B loaded on run three, and A's cache hit had republished the
        # component B reuses before that load resolved it
        assert seen == [["text_encoder"]]
    finally:
        for p in patchers:
            p.stop()


def test_release_pipeline_on_a_cache_hit_step_releases_its_pipeline(tmp_path):
    """release_pipeline is not a no-op on a hit - create_step_action ran,
    so the step's key is recorded and the pop finds it."""
    step_cache.clear()
    definition = _workflow_def()
    definition["steps"][0]["release_pipeline"] = True
    workflow = Workflow(definition, str(tmp_path), "test.json")

    def fake_step_run(self, previous_results, previous_pipelines, step_action):
        return FakeResult()

    patchers = [
        patch.object(Step, "run", fake_step_run),
        patch.object(Pipeline, "load", _mock_pipeline_load),
    ]
    for p in patchers:
        p.start()
    pipelines = {}
    try:
        workflow.run({}, previous_pipelines=pipelines)
        assert pipelines == {}
        # Put it back so the hit run has something to release
        pipelines[workflow.pipeline_ownership.keys_by_step["generate"]] = MagicMock()

        workflow.run({}, previous_pipelines=pipelines)

        assert pipelines == {}
    finally:
        for p in patchers:
            p.stop()


def test_release_pipeline_on_a_hit_that_loaded_nothing_emits_no_release(tmp_path):
    """A hit whose pipeline was never loaded this run has nothing to release,
    so it must not announce a pipeline_released on the event stream."""
    step_cache.clear()
    definition = _workflow_def()
    definition["steps"][0]["release_pipeline"] = True
    workflow = Workflow(definition, str(tmp_path), "test.json")

    def fake_step_run(self, previous_results, previous_pipelines, step_action):
        return FakeResult()

    patchers = [
        patch.object(Step, "run", fake_step_run),
        patch.object(Pipeline, "load", _mock_pipeline_load),
    ]
    for p in patchers:
        p.start()
    try:
        cold_events = []
        workflow.run({}, context=RunContext(on_event=cold_events.append))
        warm_events = []
        workflow.run({}, context=RunContext(on_event=warm_events.append))

        def released(events):
            return [e for e in events if e["event"] == "pipeline_released"]

        assert released(cold_events)
        assert released(warm_events) == []
    finally:
        for p in patchers:
            p.stop()


def _loading_recorder(names):
    """A Pipeline.load stand-in that keeps the sharing contract and records
    which pipeline loaded, by its model name, in order."""

    def load(self, shared_components):
        names.append(
            self.pipeline_definition.get("from_pretrained_arguments", {}).get(
                "model_name"
            )
        )
        _mock_pipeline_load_with_sharing(self, shared_components)

    return load


def _run_recording_loads(tmp_path, definition, argument_sets):
    """Runs the definition once per argument set with no pipelines carried
    between runs, and returns (loads per run, executed steps per run)."""
    step_cache.clear()
    workflow = Workflow(definition, str(tmp_path), "test.json")
    loads, executed = [], []

    def fake_step_run(self, previous_results, previous_pipelines, step_action):
        executed[-1].append(self.name)
        return FakeResult()

    with patch.object(Step, "run", fake_step_run):
        for arguments in argument_sets:
            loads.append([])
            executed.append([])
            with patch.object(Pipeline, "load", _loading_recorder(loads[-1])):
                workflow.run(arguments)
    return loads, executed


def test_a_hit_whose_components_only_a_later_hit_reuses_loads_nothing(tmp_path):
    """B reuses A's component, but B is itself a hit - nothing this run calls
    either pipeline, so neither loads."""
    loads, executed = _run_recording_loads(
        tmp_path,
        _shared_components_workflow_def(),
        [{"prompt_b": "first"}, {"prompt_b": "first"}],
    )
    assert executed[1] == []
    assert loads[1] == []


def test_a_deferred_hit_loads_before_a_cold_step_that_reuses_its_components(
    tmp_path,
):
    """A hits and B misses: A's pipeline loads once, ahead of B, so B's load
    finds the component A shares."""
    loads, executed = _run_recording_loads(
        tmp_path,
        _shared_components_workflow_def(),
        [{"prompt_b": "first"}, {"prompt_b": "second"}],
    )
    assert executed[1] == ["B"]
    assert loads[1] == ["model-a", "model-b"]


def test_a_deferred_hit_loads_before_a_cold_step_that_references_its_pipeline(
    tmp_path,
):
    loads, executed = _run_recording_loads(
        tmp_path,
        _pipeline_reference_workflow_def(),
        [{"prompt_b": "first"}, {"prompt_b": "second"}],
    )
    assert executed[1] == ["B"]
    assert loads[1] == ["model-a"]


def test_a_fully_cached_pipeline_reference_rerun_loads_nothing(tmp_path):
    """A hit on the referencing step must not demand the referenced pipeline
    when that pipeline was deferred - nothing will call it."""
    loads, executed = _run_recording_loads(
        tmp_path,
        _pipeline_reference_workflow_def(),
        [{"prompt_b": "first"}, {"prompt_b": "first"}],
    )
    assert executed[1] == []
    assert loads[1] == []


def test_a_cold_step_loads_a_deferred_chain_of_borrowed_components(tmp_path):
    """C reuses B's component and B reuses A's: loading B for C needs A's
    component published first, even though C names only B."""
    definition = _shared_components_workflow_def()
    definition["variables"]["prompt_c"] = "x"
    definition["steps"][1]["pipeline"]["shared_components"] = ["vae"]
    definition["steps"][1]["pipeline"]["arguments"]["prompt"] = "fixed b"
    definition["steps"].append(
        {
            "name": "C",
            "pipeline": {
                "configuration": {"component_type": "{MockPipeline}"},
                "from_pretrained_arguments": {"model_name": "model-c"},
                "reused_components": ["vae"],
                "arguments": {"prompt": "variable:prompt_c"},
            },
        }
    )
    loads, executed = _run_recording_loads(
        tmp_path,
        definition,
        [{"prompt_c": "first"}, {"prompt_c": "second"}],
    )
    assert executed[1] == ["C"]
    assert loads[1] == ["model-a", "model-b", "model-c"]


def _shared_components_def_with_group_offload():
    """A (which shares) declares a group-offloaded component, the way
    templates/ltx2/two-stage's base step does."""
    definition = _shared_components_workflow_def()
    definition["steps"][0]["pipeline"]["configuration"]["components"] = {
        "text_encoder": {
            "group_offload": {"offload_type": "leaf_level", "use_stream": True}
        }
    }
    return definition


def _editing_loader(names):
    """A Pipeline.load stand-in that edits its own definition as the real
    load does: placement resolves each component's group_offload block in
    place, through the same helper, on the dict the step definition holds."""
    record = _loading_recorder(names)

    def load(self, shared_components):
        for component in self.configuration.get("components", {}).values():
            get_group_offload_configuration(component, self.device)
        record(self, shared_components)

    return load


def test_a_rerun_after_a_load_that_edits_its_definition_is_fully_cached(tmp_path):
    """B's entry is keyed on A's pipeline. The cold run looks B up after A
    has loaded and edited its definition; the rerun looks it up with A a
    deferred hit that never loaded - the key must be the same both times."""
    step_cache.clear()
    workflow = Workflow(
        _shared_components_def_with_group_offload(), str(tmp_path), "test.json"
    )
    loads, executed = [], []

    def fake_step_run(self, previous_results, previous_pipelines, step_action):
        executed[-1].append(self.name)
        return FakeResult()

    with patch.object(Step, "run", fake_step_run):
        for _ in range(2):
            loads.append([])
            executed.append([])
            with patch.object(Pipeline, "load", _editing_loader(loads[-1])):
                workflow.run({"prompt_b": "first"})

    assert loads[0] == ["model-a", "model-b"], "the cold run loaded both"
    assert executed[1] == []
    assert loads[1] == []


def test_the_probe_after_a_load_that_edits_its_definition_names_every_step(
    tmp_path,
):
    """cache_hits never loads, so it must key B on the definition as written
    - the same key the run stored - or it reports a miss the run would not
    have."""
    step_cache.clear()
    workflow = Workflow(
        _shared_components_def_with_group_offload(), str(tmp_path), "test.json"
    )

    def fake_step_run(self, previous_results, previous_pipelines, step_action):
        return FakeResult()

    with (
        patch.object(Step, "run", fake_step_run),
        patch.object(Pipeline, "load", _editing_loader([])),
    ):
        workflow.run({"prompt_b": "first"})
        assert workflow_probes.cache_hits(workflow, {"prompt_b": "first"}) == [
            "A",
            "B",
        ]


def test_a_released_deferred_hit_still_shares_its_components(tmp_path):
    """release_pipeline frees a pipeline but keeps what it published: a cold
    reuser after a released, deferred source loads the source, finds its
    component, and the source does not stay resident."""
    definition = _shared_components_workflow_def()
    definition["steps"][0]["release_pipeline"] = True
    step_cache.clear()
    workflow = Workflow(definition, str(tmp_path), "test.json")
    pipelines = {}
    loads = []

    def fake_step_run(self, previous_results, previous_pipelines, step_action):
        return FakeResult()

    with (
        patch.object(Step, "run", fake_step_run),
        patch.object(Pipeline, "load", _loading_recorder(loads)),
    ):
        workflow.run({"prompt_b": "first"}, previous_pipelines=pipelines)
        pipelines.clear()
        loads.clear()
        events = []
        workflow.run(
            {"prompt_b": "second"},
            previous_pipelines=pipelines,
            context=RunContext(on_event=events.append),
        )

    assert loads == ["model-a", "model-b"]
    assert workflow.pipeline_ownership.keys_by_step["A"] not in pipelines
    # The release A asked for happened, later - and says so, once
    released = [e for e in events if e["event"] == "pipeline_released"]
    assert [(e["step"], e["index"]) for e in released] == [("A", 0)]
    assert "reason" not in released[0]


def test_a_reference_to_a_released_deferred_hit_still_says_it_was_released(
    tmp_path,
):
    definition = _pipeline_reference_workflow_def()
    definition["steps"][0]["release_pipeline"] = True
    step_cache.clear()
    workflow = Workflow(definition, str(tmp_path), "test.json")

    def fake_step_run(self, previous_results, previous_pipelines, step_action):
        return FakeResult()

    with (
        patch.object(Step, "run", fake_step_run),
        patch.object(Pipeline, "load", _mock_pipeline_load),
    ):
        with pytest.raises(ValueError, match="released"):
            workflow.run({"prompt_b": "first"})
        with pytest.raises(ValueError, match="released"):
            workflow.run({"prompt_b": "second"})


def test_a_cold_step_whose_pipeline_is_resident_loads_no_component_source(
    tmp_path,
):
    """B's reused components are only resolved when B loads; a resident B
    does not need A's weights for them."""
    step_cache.clear()
    workflow = Workflow(_shared_components_workflow_def(), str(tmp_path), "test.json")
    pipelines = {}
    loads = []

    def fake_step_run(self, previous_results, previous_pipelines, step_action):
        return FakeResult()

    with (
        patch.object(Step, "run", fake_step_run),
        patch.object(Pipeline, "load", _loading_recorder(loads)),
    ):
        workflow.run({"prompt_b": "first"}, previous_pipelines=pipelines)
        pipelines.pop(workflow.pipeline_ownership.keys_by_step["A"])
        loads.clear()
        workflow.run({"prompt_b": "second"}, previous_pipelines=pipelines)

    assert loads == []


def test_workflow_without_a_seed_skips_the_step_cache_entirely(tmp_path):
    """A workflow that names no seed draws a fresh one every run, so no
    step can ever hit - it must not pay the deepcopy or pin a Result."""
    step_cache.clear()
    definition = _workflow_def()
    del definition["seed"]
    workflow = Workflow(definition, str(tmp_path), "test.json")

    copied = []
    real_deepcopy = copy.deepcopy

    def recording_deepcopy(value, *args, **kwargs):
        copied.append(value)
        return real_deepcopy(value, *args, **kwargs)

    def fake_step_run(self, previous_results, previous_pipelines, step_action):
        return FakeResult()

    patchers = [
        patch.object(Step, "run", fake_step_run),
        patch.object(Pipeline, "load", _mock_pipeline_load),
        patch.object(step_cache, "put"),
        patch.object(copy, "deepcopy", recording_deepcopy),
    ]
    started = [p.start() for p in patchers]
    put_mock = started[2]
    try:
        workflow.run({})
        workflow.run({})

        put_mock.assert_not_called()
        assert not [
            value
            for value in copied
            if isinstance(value, dict) and value.get("name") == "generate"
        ]
    finally:
        for p in patchers:
            p.stop()


def test_cache_hit_marks_its_manifest_entry_and_event_reused(tmp_path):
    """A hit republishes an earlier run's files - both the manifest entry
    and the step_end event say so, so nothing downstream credits this run
    with writing them."""
    step_cache.clear()
    workflow, call_count = build_test_workflow_and_call_count_spy(str(tmp_path))

    try:
        workflow.run({})
        assert not any("reused" in entry for entry in workflow.manifest)

        events = []
        workflow.run({}, context=RunContext(on_event=events.append))

        assert call_count() == 1
        assert workflow.manifest == [
            {
                "step": "generate",
                "files": workflow.manifest[0]["files"],
                "subfolder": "",
                "reused": True,
            }
        ]
        step_end = [e for e in events if e["event"] == "step_end"]
        assert len(step_end) == 1
        assert step_end[0]["reused"] is True
    finally:
        for p in workflow._test_patcher:
            p.stop()


def test_sub_workflow_of_a_seedless_parent_does_not_cache(tmp_path):
    """A parent that names no seed injects its randomly drawn one into the
    child, so the child would look seeded - and cacheable - while nothing it
    does can ever hit."""
    import json

    child = {
        "id": "child",
        "seed": 7,
        "variables": {"prompt": "a cat"},
        "steps": [
            {
                "name": "gen",
                "pipeline": {
                    "configuration": {"component_type": "{MockPipeline}"},
                    "from_pretrained_arguments": {"model_name": "model-child"},
                    "arguments": {"prompt": "variable:prompt"},
                },
            }
        ],
    }
    (tmp_path / "child.json").write_text(json.dumps(child))
    parent = {
        "id": "parent",
        # No seed - drawn fresh every run
        "steps": [
            {
                "name": "delegate",
                "workflow": {"path": "child.json", "arguments": {"prompt": "a cat"}},
            }
        ],
    }

    step_cache.clear()
    workflow = Workflow(parent, str(tmp_path), str(tmp_path / "parent.json"))

    def fake_step_run(self, previous_results, previous_pipelines, step_action):
        # Stand in for Step.run, but still delegate to a sub-workflow the way
        # the real one does - the child's own step loop is what is under test
        if isinstance(step_action, Workflow):
            step_action.run(step_action.argument_template, previous_pipelines)
        return FakeResult()

    patchers = [
        patch.object(Step, "run", fake_step_run),
        patch.object(Pipeline, "load", _mock_pipeline_load),
        patch.object(step_cache, "put"),
    ]
    started = [p.start() for p in patchers]
    put_mock = started[2]
    try:
        workflow.run({})
        put_mock.assert_not_called()
    finally:
        for p in patchers:
            p.stop()


def _two_step_def(second_reads_first, workflow_id="test_step_cache_two"):
    """A then B, where B either reads A's result or is independent of it."""
    b_arguments = {"prompt": "b fixed"}
    if second_reads_first:
        b_arguments["image"] = "previous_result:A"
    return {
        "id": workflow_id,
        "seed": 42,
        "variables": {"a_prompt": "one"},
        "steps": [
            {
                "name": "A",
                "pipeline": {
                    "configuration": {"component_type": "{MockPipeline}"},
                    "from_pretrained_arguments": {"model_name": "model-a"},
                    "arguments": {"prompt": "variable:a_prompt"},
                },
                # A saves, so it runs whether or not B reads it - a step
                # that saves nothing and which nothing reads is elided now
                # (#122), and these are cache tests rather than elision ones
                "result": {"content_type": "image/png"},
            },
            {
                "name": "B",
                "pipeline": {
                    "configuration": {"component_type": "{MockPipeline}"},
                    "from_pretrained_arguments": {"model_name": "model-b"},
                    "arguments": b_arguments,
                },
                "result": {"content_type": "image/png"},
            },
        ],
    }


def _run_with_per_step_counts(workflow, arguments, fail_on=None):
    """Run `workflow`, counting Step.run per step name; optionally abort the
    run by raising before the named step's body executes (a cancel landing
    between two steps' puts)."""
    counts = {}

    def fake_step_run(self, previous_results, previous_pipelines, step_action):
        if fail_on is not None and self.name == fail_on:
            raise RuntimeError("cancelled")
        counts[self.name] = counts.get(self.name, 0) + 1
        result = FakeResult()
        result.result_list = [f"{self.name} artifact"]
        return result

    patchers = [
        patch.object(Step, "run", fake_step_run),
        patch.object(Pipeline, "load", _mock_pipeline_load),
    ]
    for p in patchers:
        p.start()
    try:
        try:
            workflow.run(arguments)
        except RuntimeError as ex:
            if fail_on is None or "cancelled" not in str(ex):
                raise
    finally:
        for p in patchers:
            p.stop()
    return counts


def test_renaming_the_workflow_id_does_not_reuse_the_old_ids_entry(tmp_path):
    """Saved files carry the workflow id, so an entry keyed by the bare step
    name would republish the previous id's paths and write none of its own."""
    step_cache.clear()
    first = Workflow(_workflow_def(), str(tmp_path), "test.json")
    assert _run_with_per_step_counts(first, {}) == {"generate": 1}

    renamed_def = _workflow_def()
    renamed_def["id"] = "test_step_cache_renamed"
    renamed = Workflow(renamed_def, str(tmp_path), "test.json")

    assert _run_with_per_step_counts(renamed, {}) == {"generate": 1}


def test_step_whose_upstream_was_recomputed_by_a_cancelled_run_misses(tmp_path):
    """A -> B, fixed seed. Change A, run, cancel after A's put but before
    B's: the next unchanged run must not serve B computed from the old A."""
    step_cache.clear()
    workflow = Workflow(_two_step_def(True), str(tmp_path), "test.json")

    assert _run_with_per_step_counts(workflow, {"a_prompt": "one"}) == {"A": 1, "B": 1}
    # A changes and is re-put; the run dies before B's put
    assert _run_with_per_step_counts(workflow, {"a_prompt": "two"}, fail_on="B") == {
        "A": 1
    }

    # Same inputs as the cancelled run: A hits, but B's cached result was
    # computed from the *old* A and must not be served
    assert _run_with_per_step_counts(workflow, {"a_prompt": "two"}) == {"B": 1}


def test_unreferenced_non_final_step_is_cached_without_its_result_list(tmp_path):
    """B does not read A and A is not the workflow's return value, so A's
    entry keeps its saved_files but drops the realized media."""
    step_cache.clear()
    workflow = Workflow(_two_step_def(False), str(tmp_path), "test.json")

    _run_with_per_step_counts(workflow, {})

    a_entry = step_cache._entries[("test_step_cache_two", "A")]
    b_entry = step_cache._entries[("test_step_cache_two", "B")]
    assert a_entry["result"].result_list == []
    assert a_entry["result"].saved_files
    # B is the last step - its result is the workflow's return value
    assert b_entry["result"].result_list == ["B artifact"]


def test_adding_a_downstream_reference_misses_on_a_result_that_was_not_retained(
    tmp_path,
):
    """A ran unreferenced (so its entry holds no result); a later run whose
    B reads A needs the real thing and must re-run A."""
    step_cache.clear()
    without = Workflow(_two_step_def(False), str(tmp_path), "test.json")
    assert _run_with_per_step_counts(without, {}) == {"A": 1, "B": 1}

    with_reference = Workflow(_two_step_def(True), str(tmp_path), "test.json")

    counts = _run_with_per_step_counts(with_reference, {})

    assert counts.get("A") == 1


class TestCacheHits:
    """cache_hits() answers the plan's cached_steps (#85): what the next
    run would reuse, by the run's own preparation, executing nothing."""

    def test_a_cold_cache_reports_no_hits(self, tmp_path):
        step_cache.clear()
        workflow, _ = build_test_workflow_and_call_count_spy(str(tmp_path))
        try:
            assert workflow_probes.cache_hits(workflow, {}) == []
        finally:
            for p in workflow._test_patcher:
                p.stop()

    def test_after_a_run_the_probe_names_what_the_next_run_reuses(self, tmp_path):
        step_cache.clear()
        workflow, call_count = build_test_workflow_and_call_count_spy(str(tmp_path))
        try:
            workflow.run({})
            probe = workflow_probes.cache_hits(workflow, {})
            workflow.run({})
            reused = [
                entry["step"] for entry in workflow.manifest if entry.get("reused")
            ]
            assert probe == ["generate"]
            assert probe == reused
            assert call_count() == 1, "the probe executed nothing"
        finally:
            for p in workflow._test_patcher:
                p.stop()

    def test_a_changed_argument_is_a_miss(self, tmp_path):
        step_cache.clear()
        workflow, _ = build_test_workflow_and_call_count_spy(str(tmp_path))
        try:
            workflow.run({"prompt": "a cat"})
            assert workflow_probes.cache_hits(workflow, {"prompt": "a dog"}) == []
        finally:
            for p in workflow._test_patcher:
                p.stop()

    def test_an_unseeded_workflow_has_no_hits(self, tmp_path):
        step_cache.clear()
        workflow, _ = build_test_workflow_and_call_count_spy(str(tmp_path))
        del workflow.workflow_definition["seed"]
        try:
            workflow.run({})
            assert workflow_probes.cache_hits(workflow, {}) == []
        finally:
            for p in workflow._test_patcher:
                p.stop()

    def test_the_probe_writes_nothing(self, tmp_path):
        step_cache.clear()
        workflow, _ = build_test_workflow_and_call_count_spy(str(tmp_path))
        try:
            workflow_probes.cache_hits(workflow, {})
            assert list(tmp_path.iterdir()) == []
        finally:
            for p in workflow._test_patcher:
                p.stop()


def _borrow_chain_workflow_def():
    """A shares its vae, B reuses it on its own pipeline, C references B's
    pipeline. Only A names the model the vae comes from."""
    return {
        "id": "test_step_cache_borrow_chain",
        "seed": 42,
        "variables": {"model_a": "m1"},
        "steps": [
            {
                "name": "A",
                "pipeline": {
                    "configuration": {"component_type": "{MockPipeline}"},
                    "from_pretrained_arguments": {"model_name": "variable:model_a"},
                    "shared_components": ["vae"],
                    "arguments": {"prompt": "fixed a"},
                },
            },
            {
                "name": "B",
                "pipeline": {
                    "configuration": {"component_type": "{MockPipeline}"},
                    "from_pretrained_arguments": {"model_name": "model-b"},
                    "reused_components": ["vae"],
                    "arguments": {"prompt": "fixed b"},
                },
            },
            {
                "name": "C",
                "pipeline_reference": {
                    "reference_name": "B",
                    "arguments": {"prompt": "fixed c"},
                },
            },
        ],
    }


def test_a_change_up_a_borrow_chain_misses_every_step_below_it(tmp_path):
    """C's own definition and B's never name A's model, so a snapshot that
    folded in only B's own key served C a stale hit - output made with the
    old vae - after A's model changed."""
    loads, executed = _run_recording_loads(
        tmp_path,
        _borrow_chain_workflow_def(),
        [{"model_a": "m1"}, {"model_a": "m2"}],
    )
    assert executed[1] == ["A", "B", "C"]


def _multi_hop_step_cache_def():
    """A shares vae, B reuses it and shares it on, D reuses B's."""
    definition = _borrow_chain_workflow_def()
    definition["id"] = "test_step_cache_multi_hop"
    definition["variables"]["model_b"] = "model-b"
    b_pipeline = definition["steps"][1]["pipeline"]
    b_pipeline["from_pretrained_arguments"]["model_name"] = "variable:model_b"
    b_pipeline["shared_components"] = ["vae"]
    definition["steps"][2] = {
        "name": "D",
        "pipeline": {
            "configuration": {"component_type": "{MockPipeline}"},
            "from_pretrained_arguments": {"model_name": "model-d"},
            "reused_components": ["vae"],
            "arguments": {"prompt": "fixed d"},
        },
    }
    return definition


def test_a_change_at_the_origin_of_a_multi_hop_borrow_misses_every_borrower(
    tmp_path,
):
    _, executed = _run_recording_loads(
        tmp_path,
        _multi_hop_step_cache_def(),
        [{"model_a": "m1"}, {"model_a": "m2"}],
    )
    assert executed[1] == ["A", "B", "D"]


def test_a_change_to_an_intermediate_borrower_misses_every_step_below_it(
    tmp_path,
):
    _, executed = _run_recording_loads(
        tmp_path,
        _multi_hop_step_cache_def(),
        [{"model_b": "model-b"}, {"model_b": "model-b2"}],
    )
    assert executed[1] == ["B", "D"]


def _pipeline_reference_with_runtime_settings():
    definition = _pipeline_reference_workflow_def()
    definition["variables"].update({"lora_scale": 1.0, "shift": 6.0})
    source = definition["steps"][0]["pipeline"]
    source["loras"] = [{"model_name": "a/b", "scale": "variable:lora_scale"}]
    source["scheduler"] = {"shift": "variable:shift"}
    return definition


@pytest.mark.parametrize(
    "changed", [{"lora_scale": 0.5}, {"shift": 9.0}], ids=["lora_scale", "shift"]
)
def test_a_step_borrowing_a_pipeline_misses_when_the_source_runtime_setting_changes(
    tmp_path, changed
):
    """The source keeps its warm pipeline - its scale or shift is applied in
    place - but what the borrower produces changes, so its entry must miss."""
    first = {"lora_scale": 1.0, "shift": 6.0, "prompt_b": "x"}
    order = _run_twice_recording_order(
        tmp_path,
        _pipeline_reference_with_runtime_settings(),
        [first, {**first, **changed}],
    )
    assert order == ["A", "B", "A", "B"]


def test_a_step_borrowing_a_pipeline_hits_when_the_source_runtime_settings_hold(
    tmp_path,
):
    arguments = {"lora_scale": 0.5, "shift": 9.0, "prompt_b": "x"}
    order = _run_twice_recording_order(
        tmp_path, _pipeline_reference_with_runtime_settings(), [arguments, arguments]
    )
    assert order == ["A", "B"]


def test_a_pipeline_reference_runs_with_the_referenced_steps_runtime_settings(
    tmp_path,
):
    """A and B differ only in scale and shift, so they share one warm model;
    B's hit applies its own values to it. C references A and must run at
    A's values, not at whatever B left on the shared model."""
    step_cache.clear()

    def pipeline(scale, shift):
        return {
            "configuration": {"component_type": "{MockPipeline}"},
            "from_pretrained_arguments": {"model_name": "model-a"},
            "loras": [{"model_name": "a/b", "scale": scale}],
            "scheduler": {"shift": shift},
            "arguments": {"prompt": "p"},
        }

    definition = {
        "id": "test_pipeline_reference_runtime_settings",
        "seed": 42,
        "steps": [
            {"name": "A", "pipeline": pipeline(1.0, 6.0)},
            # Saves, so elision keeps it though nothing reads its result
            {
                "name": "B",
                "pipeline": pipeline(0.5, 9.0),
                "result": {"content_type": "image/jpeg"},
            },
            {
                "name": "C",
                "pipeline_reference": {
                    "reference_name": "A",
                    "arguments": {"prompt": "q"},
                },
            },
        ],
    }
    workflow = Workflow(definition, str(tmp_path), "test.json")
    seen = {}

    def fake_step_run(self, previous_results, previous_pipelines, step_action):
        model = step_action.pipeline
        seen[self.name] = (
            model.set_adapters.call_args,
            model.scheduler.set_shift.call_args,
        )
        return FakeResult()

    patchers = [
        patch.object(Step, "run", fake_step_run),
        patch.object(Pipeline, "load", _mock_pipeline_load),
    ]
    for p in patchers:
        p.start()
    try:
        workflow.run({})
    finally:
        for p in patchers:
            p.stop()

    assert workflow.pipeline_ownership.key_for(
        "A"
    ) == workflow.pipeline_ownership.key_for("B")
    adapters, shift = seen["B"]
    assert adapters.args == (["0"], [0.5]) and shift.args == (9.0,)
    adapters, shift = seen["C"]
    assert adapters.args == (["0"], [1.0])
    assert shift.args == (6.0,)


def _runs_of(tmp_path, first, second):
    """How many times the step body ran across one run of each definition,
    two separate Workflows sharing an id and an output dir - the rerun of an
    edited copy of the same workflow."""
    step_cache.clear()
    calls = {"n": 0}

    def fake_step_run(self, previous_results, previous_pipelines, step_action):
        calls["n"] += 1
        return FakeResult()

    with (
        patch.object(Step, "run", fake_step_run),
        patch.object(Pipeline, "load", _mock_pipeline_load),
    ):
        Workflow(first, str(tmp_path), "test.json").run({})
        Workflow(second, str(tmp_path), "test.json").run({})
    return calls["n"]


def _with_output_settings():
    """The fixture's step with an attention backend, a cache config, a
    dtype and a LoRA set, so a test can move each one."""
    spec = _workflow_def()
    pipeline = spec["steps"][0]["pipeline"]
    pipeline["configuration"]["attention_backend"] = "flash"
    pipeline["configuration"]["cache"] = {"type": "mag", "threshold": 0.1}
    pipeline["from_pretrained_arguments"]["torch_dtype"] = "torch.bfloat16"
    pipeline["loras"] = [{"model_name": "org/lora-a", "scale": 1.0}]
    spec["steps"][0]["result"] = {"content_type": "image"}
    return spec


class TestOutputKeys:
    """#905: a step's cache key is what can change its output. Workflow
    metadata never reaches it; a result's role is a label. Its subfolder and
    file_base_name stay: a hit republishes the cached files' paths."""

    def test_the_exclusion_list_is_pinned(self):
        from dw.step_cache import NON_OUTPUT_RESULT_KEYS

        assert NON_OUTPUT_RESULT_KEYS == ("role",)

    @pytest.mark.parametrize(
        "edit",
        [
            lambda d: d.update(cost_drivers=["prompt"]),
            lambda d: d.update(
                vram_estimate={"base_gb": 4, "voxel_variables": ["prompt"]}
            ),
            lambda d: d.update(description="reworded", summary="reworded"),
            lambda d: d.update(shape="image", traits=["chained"]),
            lambda d: d["steps"][0]["result"].update(role="final"),
        ],
        ids=["cost_drivers", "vram_estimate", "description", "catalog", "role"],
    )
    def test_metadata_alone_is_a_hit(self, tmp_path, edit):
        spec = _with_output_settings()
        other = copy.deepcopy(spec)
        edit(other)
        assert _runs_of(tmp_path, spec, other) == 1

    def test_cost_drivers_alone_name_the_step_in_cache_hits(self, tmp_path):
        spec = _with_output_settings()
        other = copy.deepcopy(spec)
        other["cost_drivers"] = ["prompt"]
        assert _runs_of(tmp_path, spec, spec) == 1
        workflow = Workflow(other, str(tmp_path), "test.json")
        assert "generate" in workflow_probes.cache_hits(workflow, {})

    @pytest.mark.parametrize(
        "move",
        [
            lambda p: p["configuration"].update(attention_backend="native"),
            lambda p: p["configuration"]["cache"].update(threshold=0.2),
            lambda p: p["from_pretrained_arguments"].update(
                torch_dtype="torch.float16"
            ),
            lambda p: p["loras"][0].update(model_name="org/lora-b"),
            lambda p: p["loras"][0].update(scale=0.5),
        ],
        ids=["attention_backend", "cache", "dtype", "lora", "lora_scale"],
    )
    def test_an_output_setting_is_a_miss(self, tmp_path, move):
        spec = _with_output_settings()
        other = copy.deepcopy(spec)
        move(other["steps"][0]["pipeline"])
        assert _runs_of(tmp_path, spec, other) == 2

    def test_a_subfolder_is_a_miss(self, tmp_path):
        spec = _with_output_settings()
        other = copy.deepcopy(spec)
        other["steps"][0]["result"]["subfolder"] = "elsewhere"
        assert _runs_of(tmp_path, spec, other) == 2

    def test_a_file_base_name_is_a_miss(self, tmp_path):
        spec = _with_output_settings()
        other = copy.deepcopy(spec)
        other["steps"][0]["result"]["file_base_name"] = "renamed"
        assert _runs_of(tmp_path, spec, other) == 2

    def test_a_seed_is_a_miss(self, tmp_path):
        # The fingerprint leaves the seed out (#85); the cache never does
        spec = _with_output_settings()
        other = copy.deepcopy(spec)
        other["seed"] = 43
        assert _runs_of(tmp_path, spec, other) == 2


def test_a_reused_step_keeps_its_role_on_the_job_manifest(tmp_path):
    """#2272: a rerun's reused entry names an earlier run's file, which the
    run manifest records absolute; the job detail must still find its role."""
    from dw.server.outputs import with_run_state

    step_cache.clear()
    root = str(tmp_path)
    served = []
    with (
        patch.object(Pipeline, "load", _mock_pipeline_load),
        patch.object(Step, "run", lambda self, *args, **kwargs: FakeResult()),
    ):
        workflow = Workflow(_workflow_def(), root, "test.json")
        for _ in range(2):
            workflow.run({})
            entries = copy.deepcopy(workflow.manifest)
            run_dir = os.path.relpath(workflow._run_dir, root)
            served.append(
                with_run_state({"manifest": entries}, root, run_dir)["manifest"][0]
            )

    first, second = served
    assert second["reused"] is True
    assert second["files"] == first["files"]
    assert second["role"] == first["role"] == "final"


def _frame_of_a_file_def(video_path):
    """A task step reading a video file, and a task step reading its frame -
    #2353's `get_last_frame` over an asset, run for real."""
    return {
        "id": "test_step_cache_video_file",
        "seed": 42,
        "steps": [
            {
                "name": "frame",
                "task": {
                    "command": "get_last_frame",
                    "arguments": {"video": str(video_path)},
                },
                "result": {"content_type": "image/png", "save": False},
            },
            {
                "name": "again",
                "task": {
                    "command": "get_frame",
                    "arguments": {"video": str(video_path), "frame_index": 0},
                },
                "result": {"content_type": "image/png"},
            },
            {
                "name": "downstream",
                "task": {
                    "command": "resize_center_crop",
                    "arguments": {
                        "image": "previous_result:frame",
                        "width": 8,
                        "height": 8,
                    },
                },
                "result": {"content_type": "image/png"},
            },
        ],
    }


def _write_clip(path, level):
    frames = [Image.new("RGB", (16, 16), (level, 0, 0)) for _ in range(4)]
    encode_video(frames, fps=4, output_path=str(path))


def test_an_unchanged_video_file_argument_hits_and_a_replaced_one_misses(tmp_path):
    step_cache.clear()
    clip = tmp_path / "clip.mp4"
    _write_clip(clip, 200)
    outputs = str(tmp_path / "outputs")
    workflow = Workflow(_frame_of_a_file_def(clip), outputs, "test.json")

    workflow.run({})
    assert workflow_probes.cache_hits(workflow, {}) == [
        "frame",
        "again",
        "downstream",
    ]

    # Same name, different file: the path alone must not make it a hit
    _write_clip(clip, 40)
    os.utime(clip, ns=(1, 1))
    assert workflow_probes.cache_hits(workflow, {}) == []


@pytest.mark.parametrize("level,equal", [(0.25, True), (0.5, False)])
def test_a_clip_loaded_with_its_soundtrack_compares_by_value(level, equal):
    def clip(audio_level):
        return AudioVideo(
            [Image.new("RGB", (4, 4))],
            torch.full((1, 16), audio_level),
            8000,
            fps=4,
        )

    assert deep_equal(clip(0.25), clip(level)) is equal
