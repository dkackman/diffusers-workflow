"""Per-step timing (#867): the StepTimer's arithmetic on a fake clock, its
ambient marks, and what a step's manifest entry and `step_end` carry."""

import pytest
import torch
from PIL import Image
from unittest.mock import patch

from dw.pipeline_processors import timing as timing_module
from dw.pipeline_processors.pipeline import Pipeline
from dw.host_memory import memory_stall
from dw.pipeline_processors.timing import (
    StepTimer,
    denoise_start_hook,
    is_compiled,
    mark,
    timed_step,
)
from dw.server.api_models import ManifestEntry
from dw.step_cache import step_cache
from dw.workflow import Workflow
from dw import workflow_run as workflow_run_module

PLAN_KEYS = {
    "load_s",
    "load_cached",
    "encode_s",
    "denoise_s",
    "passes",
    "first_pass_s",
    "pass_s",
    "compiled",
    "decode_s",
    "save_s",
    "segments",
}


class FakeClock:
    """A monotonic clock the test advances by hand."""

    def __init__(self):
        self.now = 0.0

    def at(self, seconds):
        self.now = seconds
        return self.now

    def __call__(self):
        return self.now


def marked(clock, timer, *events):
    """Apply (time, mark name[, args]) events to the timer in order."""
    for time_, name, *args in events:
        clock.at(time_)
        getattr(timer, name)(*args)


def new_timer():
    clock = FakeClock()
    return clock, StepTimer(clock=clock)


def test_a_full_step_reports_every_span():
    clock, timer = new_timer()
    marked(
        clock,
        timer,
        (1.0, "load_started"),
        (1.0, "load_cached", True),
        (3.04, "load_ended"),
        (3.04, "call_started", False),
        (5.0, "denoise_started"),
        (6.0, "pass_ended"),
        (7.0, "pass_ended"),
        (8.0, "pass_ended"),
        (9.5, "call_ended"),
        (9.5, "save_started"),
        (10.0, "save_ended"),
    )

    assert timer.timing() == {
        "load_s": 2.0,
        "load_cached": True,
        "encode_s": 2.0,
        "denoise_s": 3.0,
        "passes": 3,
        "first_pass_s": 1.0,
        "pass_s": 1.0,
        "compiled": False,
        "decode_s": 1.5,
        "save_s": 0.5,
        "segments": 1,
    }


def test_every_seconds_field_is_rounded_to_a_tenth():
    clock, timer = new_timer()
    marked(
        clock,
        timer,
        (0.0, "load_started"),
        (0.26, "load_ended"),
        (0.26, "call_started"),
        (0.57, "denoise_started"),
        (1.0, "pass_ended"),
        (1.5, "pass_ended"),
        (1.84, "call_ended"),
        (1.84, "save_started"),
        (1.9, "save_ended"),
    )

    result = timer.timing()

    assert result["load_s"] == 0.3
    assert result["encode_s"] == 0.3
    assert result["first_pass_s"] == 0.4
    assert result["pass_s"] == 0.5
    assert result["decode_s"] == 0.3
    assert result["save_s"] == 0.1


def test_a_missing_denoise_start_nulls_encode_and_first_pass():
    clock, timer = new_timer()
    marked(
        clock,
        timer,
        (0.0, "call_started"),
        (2.0, "pass_ended"),
        (3.0, "pass_ended"),
        (4.0, "call_ended"),
    )

    result = timer.timing()

    assert result["encode_s"] is None
    assert result["first_pass_s"] is None
    assert result["denoise_s"] is None
    assert result["passes"] == 2
    assert result["decode_s"] == 1.0


def test_missing_load_and_save_marks_are_null_not_guessed():
    clock, timer = new_timer()
    marked(clock, timer, (0.0, "call_started"), (1.0, "call_ended"))
    result = timer.timing()

    assert result["load_s"] is None
    assert result["load_cached"] is None
    assert result["save_s"] is None
    assert result["compiled"] is None

    marked(clock, timer, (2.0, "save_started"))
    assert timer.timing()["save_s"] is None


def test_a_timer_with_no_call_has_no_segments_and_no_spans():
    _, timer = new_timer()

    result = timer.timing()

    assert result["segments"] == 0
    assert result["passes"] is None
    assert result["encode_s"] is None
    assert result["denoise_s"] is None
    assert result["pass_s"] is None


def test_pass_s_is_the_median_of_the_intervals_not_the_mean():
    clock, timer = new_timer()
    # Pass ends at 1, 2, 3, 13: intervals 1, 1, 10 - median 1, mean 4
    marked(
        clock,
        timer,
        (0.0, "call_started"),
        (0.0, "denoise_started"),
        (1.0, "pass_ended"),
        (2.0, "pass_ended"),
        (3.0, "pass_ended"),
        (13.0, "pass_ended"),
        (14.0, "call_ended"),
    )

    assert timer.timing()["pass_s"] == 1.0


def test_pass_s_is_null_with_fewer_than_two_passes():
    clock, timer = new_timer()
    marked(
        clock,
        timer,
        (0.0, "call_started"),
        (0.0, "denoise_started"),
        (1.0, "pass_ended"),
        (2.0, "call_ended"),
    )

    result = timer.timing()

    assert result["passes"] == 1
    assert result["pass_s"] is None
    assert result["first_pass_s"] == 1.0


def test_a_chain_sums_its_segments_and_takes_one_median_over_both():
    clock, timer = new_timer()
    marked(
        clock,
        timer,
        # Segment 1: encode 1, passes end 3 and 4 and 9 (intervals 1, 5), decode 1
        (0.0, "call_started"),
        (1.0, "denoise_started"),
        (3.0, "pass_ended"),
        (4.0, "pass_ended"),
        (9.0, "pass_ended"),
        (10.0, "call_ended"),
        # Segment 2: encode 2, passes end 14 and 15 (interval 1), decode 3
        (20.0, "call_started"),
        (22.0, "denoise_started"),
        (24.0, "pass_ended"),
        (25.0, "pass_ended"),
        (28.0, "call_ended"),
    )

    result = timer.timing()

    assert result["segments"] == 2
    assert result["encode_s"] == 3.0
    assert result["denoise_s"] == 8.0 + 3.0
    assert result["decode_s"] == 4.0
    assert result["first_pass_s"] == 2.0 + 2.0
    assert result["passes"] == 5
    # Intervals 1, 5 and 1; the gap between the segments is no interval
    assert result["pass_s"] == 1.0


def test_a_segment_with_no_denoise_start_and_no_passes_is_all_denoise():
    clock, timer = new_timer()
    marked(clock, timer, (2.0, "call_started"), (7.0, "call_ended"))

    result = timer.timing()

    assert result["denoise_s"] == 5.0
    assert result["encode_s"] is None
    assert result["decode_s"] is None
    assert result["passes"] is None


def test_load_cached_stays_false_once_any_load_was_fresh():
    _, timer = new_timer()

    timer.load_cached(False)
    timer.load_cached(True)

    assert timer.timing()["load_cached"] is False


def test_load_cached_true_holds_when_every_load_was_cached():
    _, timer = new_timer()

    timer.load_cached(True)
    timer.load_cached(True)

    assert timer.timing()["load_cached"] is True


def test_mark_with_no_timer_open_does_nothing():
    mark("call_started")
    mark("pass_ended")


def test_mark_reaches_the_open_timer():
    clock, timer = new_timer()

    with timed_step(timer):
        mark("call_started", compiled=True)

    assert timer.timing()["segments"] == 1
    assert timer.timing()["compiled"] is True


def test_a_step_with_no_timer_hides_the_outer_one_and_restores_it():
    clock, outer = new_timer()

    with timed_step(outer):
        with timed_step(None):
            mark("call_started")
            assert timing_module.current_timer() is None
        assert timing_module.current_timer() is outer
        mark("call_started")

    assert outer.timing()["segments"] == 1
    assert timing_module.current_timer() is None


def test_the_denoise_hook_marks_the_first_forward_once_and_removes_itself():
    module = torch.nn.Linear(2, 2)
    timer = StepTimer()

    with timed_step(timer):
        timer.call_started()
        with denoise_start_hook(module):
            module(torch.zeros(1, 2))
            assert not module._forward_pre_hooks
            segment = timer._segments[0]
            first = segment.denoise_started
            module(torch.zeros(1, 2))

    assert first is not None
    assert segment.denoise_started == first


def test_the_denoise_hook_is_removed_when_forward_never_ran():
    module = torch.nn.Linear(2, 2)

    with denoise_start_hook(module):
        assert len(module._forward_pre_hooks) == 1

    assert not module._forward_pre_hooks


def _compiled_linear(**options):
    """A tiny Linear compiled in place the way `apply_compile` does it, or a
    skip where torch.compile cannot run on this platform."""
    module = torch.nn.Linear(2, 2)
    try:
        module.compile(**options)
        module(torch.zeros(1, 2))
    except Exception as error:  # pragma: no cover - platform dependent
        pytest.skip(f"torch.compile is unavailable here: {error}")
    return module


def test_a_fullgraph_compiled_denoiser_runs_and_still_gets_the_start_mark():
    # A forward pre-hook runs inside the compiled `_call_impl`, where its
    # clock read is untraceable and fullgraph=True fails the first step
    module = _compiled_linear(fullgraph=True)
    original = module._compiled_call_impl
    timer = StepTimer()

    with timed_step(timer):
        timer.call_started()
        with denoise_start_hook(module):
            module(torch.zeros(1, 2))
            first = timer._segments[0].denoise_started
            module(torch.zeros(1, 2))

    assert first is not None
    assert timer._segments[0].denoise_started == first
    assert module._compiled_call_impl is original


def test_a_compiled_denoiser_is_restored_when_forward_never_ran():
    module = torch.nn.Linear(2, 2)
    original = lambda *args, **kwargs: None  # noqa: E731
    module._compiled_call_impl = original

    with denoise_start_hook(module):
        assert module._compiled_call_impl is not original

    assert module._compiled_call_impl is original


def test_repeated_blocks_compiled_keeps_the_pre_hook_on_the_eager_parent():
    child = _compiled_linear(fullgraph=True)
    parent = torch.nn.Sequential(child)
    timer = StepTimer()

    with timed_step(timer):
        timer.call_started()
        with denoise_start_hook(parent):
            assert len(parent._forward_pre_hooks) == 1
            parent(torch.zeros(1, 2))
            assert not parent._forward_pre_hooks

    assert timer._segments[0].denoise_started is not None


def test_a_plain_module_is_not_compiled():
    assert is_compiled(torch.nn.Sequential(torch.nn.Linear(2, 2))) is False


def test_a_module_with_a_compiled_child_is_compiled():
    child = torch.nn.Linear(2, 2)
    child._compiled_call_impl = lambda *args, **kwargs: None
    parent = torch.nn.Sequential(child)

    assert is_compiled(parent) is True


def test_no_module_means_compiled_is_unknown():
    assert is_compiled(None) is None


# --- the manifest entry and step_end -------------------------------------


class RecordingContext:
    def __init__(self):
        self.events = []

    def emit(self, event, **fields):
        self.events.append((event, fields))


class FakeLoop:
    def __init__(self):
        self.steps = [None]
        self.workflow_id = "wf"
        self.run_context = RecordingContext()
        self.file_named = frozenset()


class FakeStepResult:
    selected = None
    saved_shots = None


class FakeWorkflow:
    def __init__(self):
        self.manifest = []

    def _parent_progress_fields(self):
        return {}


def record(timing, reused):
    workflow, loop = FakeWorkflow(), FakeLoop()
    workflow_run_module.record_step(
        workflow,
        loop,
        0,
        {"name": "generate"},
        (FakeStepResult(), ["generate.png"], reused, False),
        [],
        timing=timing,
    )
    end = [fields for event, fields in loop.run_context.events if event == "step_end"]
    return workflow.manifest[0], end[0]


def full_timing(**overrides):
    return dict.fromkeys(PLAN_KEYS) | {"segments": 1} | overrides


def test_a_step_that_ran_carries_its_timing_in_entry_and_step_end():
    timing = full_timing(load_s=1.5)

    entry, step_end = record(timing, reused=False)

    assert entry["timing"] == timing
    assert step_end["timing"] == timing


def test_a_reused_step_carries_no_timing_even_when_one_is_passed():
    entry, step_end = record(full_timing(), reused=True)

    assert entry["reused"] is True
    assert "timing" not in entry
    assert "timing" not in step_end


def test_a_step_nothing_timed_carries_no_timing():
    entry, step_end = record(None, reused=False)

    assert "timing" not in entry
    assert "timing" not in step_end


class FakeDiffusionPipeline:
    """Called like a diffusers pipeline: no step callback, so the call is all
    there is to time."""

    def __call__(self, **kwargs):
        return type("Output", (), {"images": [Image.new("RGB", (8, 8))]})()


def _load_fake_pipeline(self, shared_components):
    self.pipeline = FakeDiffusionPipeline()


def run_workflow(tmp_path, step):
    step_cache.clear()
    workflow = Workflow(
        {"id": "timing_test", "seed": 1, "steps": [step]}, str(tmp_path), "test.json"
    )
    with patch.object(Pipeline, "load", _load_fake_pipeline):
        workflow.run({})
    return workflow


def test_a_pipeline_step_run_through_the_step_loop_records_its_timing(tmp_path):
    workflow = run_workflow(
        tmp_path,
        {
            "name": "generate",
            "pipeline": {
                "configuration": {"component_type": "{MockPipeline}"},
                "from_pretrained_arguments": {"model_name": "model-generate"},
                "arguments": {"prompt": "a cat"},
            },
        },
    )

    timing = workflow.manifest[0]["timing"]

    assert set(timing) == PLAN_KEYS
    assert timing["segments"] >= 1
    assert timing["save_s"] is not None
    assert timing["load_s"] is not None
    ManifestEntry.model_validate(workflow.manifest[0])


def test_a_task_step_run_through_the_step_loop_has_no_timing(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGB", (8, 8)).save(source)

    workflow = run_workflow(
        tmp_path / "out",
        {
            "name": "grade",
            "task": {
                "command": "grade",
                "arguments": {"media": str(source), "contrast": 0.1},
            },
            "result": {"content_type": "image/png"},
        },
    )

    assert workflow.manifest[0]["step"] == "grade"
    assert "timing" not in workflow.manifest[0]


# --- the response model ---------------------------------------------------


def test_a_manifest_entry_without_timing_serializes_without_the_key():
    entry = ManifestEntry.model_validate(
        {"step": "generate", "files": ["a.png"], "subfolder": ""}
    )

    assert "timing" not in entry.model_dump(exclude_unset=True)
    assert "timing" not in entry.model_dump(exclude_none=True)


def test_a_manifest_entry_with_timing_validates_and_round_trips():
    timing = full_timing(
        load_s=1.2,
        load_cached=False,
        encode_s=0.5,
        denoise_s=10.0,
        passes=20,
        first_pass_s=1.0,
        pass_s=0.4,
        compiled=True,
        decode_s=0.7,
        save_s=0.1,
    )
    payload = {
        "step": "generate",
        "files": ["a.png"],
        "subfolder": "",
        "timing": timing,
    }

    entry = ManifestEntry.model_validate(payload)

    assert entry.model_dump(exclude_unset=True) == payload
    assert ManifestEntry.model_validate(entry.model_dump(exclude_unset=True)) == entry


def test_a_timing_with_a_mistyped_field_is_refused():
    with pytest.raises(ValueError):
        ManifestEntry.model_validate(
            {"step": "s", "files": [], "subfolder": "", "timing": {"segments": "x"}}
        )


def test_default_clock_syncs_the_device_before_reading(monkeypatch):
    """#896: on an async backend a mark must wait for queued work."""
    calls = []
    monkeypatch.setattr(timing_module, "get_device_type", lambda: "mps")
    monkeypatch.setattr(torch.mps, "synchronize", lambda: calls.append("sync"))
    timer = StepTimer()
    timer.call_started()
    timer.pass_ended()
    timer.call_ended()
    assert calls == ["sync"] * 3


def test_default_clock_does_not_sync_on_cpu(monkeypatch):
    monkeypatch.setattr(timing_module, "get_device_type", lambda: "cpu")
    monkeypatch.setattr(torch.mps, "synchronize", lambda: pytest.fail("synced on cpu"))
    StepTimer().load_started()


def _passes(clock, timer, cached, first, steady):
    timer.load_cached(cached)
    marked(
        clock,
        timer,
        (0.0, "call_started"),
        (1.0, "denoise_started"),
        (1.0 + first, "pass_ended"),
        (1.0 + first + steady, "pass_ended"),
        (1.0 + first + 2 * steady, "pass_ended"),
        (2.0 + first + 2 * steady, "call_ended"),
    )


def test_a_cached_pipeline_whose_first_pass_dwarfs_the_rest_warns_once(monkeypatch):
    """#924: 202 s then 37 s/pass on a loaded pipeline is said, not silent."""
    warnings = []
    monkeypatch.setattr(
        timing_module, "emit_warning", lambda message, **data: warnings.append(data)
    )
    clock, timer = new_timer()
    _passes(clock, timer, True, 202.0, 37.0)
    assert len(warnings) == 1
    assert warnings[0]["kind"] == "first_pass_slow"
    assert warnings[0]["first_pass_s"] == 202.0
    assert warnings[0]["pass_s"] == 37.0


def test_the_slow_first_pass_warning_names_no_cause(monkeypatch):
    """#1119: it fired on an equal-shape entry, so the message must not
    claim a larger shape as the cause."""
    messages = []
    monkeypatch.setattr(
        timing_module, "emit_warning", lambda message, **data: messages.append(message)
    )
    clock, timer = new_timer()
    _passes(clock, timer, True, 164.0, 22.0)
    assert len(messages) == 1
    assert "cause is not identified" in messages[0]
    assert "typically" not in messages[0]
    assert "reordering entries by size is not a known remedy" in messages[0]


def test_the_slow_first_pass_warning_names_autotune_as_a_possible_cause(
    monkeypatch,
):
    """#1615: a first pass at a shape the box hasn't run can be Triton's
    autotune, which the estimate quotes when the template declares it."""
    messages = []
    monkeypatch.setattr(
        timing_module, "emit_warning", lambda message, **data: messages.append(message)
    )
    clock, timer = new_timer()
    _passes(clock, timer, True, 351.0, 22.0)
    assert len(messages) == 1
    assert "can be Triton autotuning" in messages[0]
    assert "first_at_shape" in messages[0]


@pytest.mark.parametrize(
    "cached, first, steady",
    [(True, 29.0, 28.4), (True, 60.0, 37.0), (False, 202.0, 37.0)],
)
def test_no_warning_for_a_normal_first_pass_or_a_fresh_load(
    monkeypatch, cached, first, steady
):
    warnings = []
    monkeypatch.setattr(
        timing_module, "emit_warning", lambda message, **data: warnings.append(data)
    )
    clock, timer = new_timer()
    _passes(clock, timer, cached, first, steady)
    assert warnings == []


def _decode(clock, timer, cached, decode_s):
    timer.load_cached(cached)
    marked(
        clock,
        timer,
        (0.0, "call_started"),
        (1.0, "denoise_started"),
        (2.0, "pass_ended"),
        (2.0 + decode_s, "call_ended"),
    )


def test_a_cached_pipeline_with_a_minutes_long_decode_warns(monkeypatch):
    """#1116: a 255 s decode on a loaded pipeline is said, not silent."""
    warnings = []
    monkeypatch.setattr(
        timing_module, "emit_warning", lambda message, **data: warnings.append(data)
    )
    clock, timer = new_timer()
    _decode(clock, timer, True, 254.8)
    assert len(warnings) == 1
    assert warnings[0]["kind"] == "decode_slow"
    assert warnings[0]["decode_s"] == 254.8


def test_a_slow_decode_warns_after_a_fresh_load_with_device_memory(monkeypatch):
    """#1417: a 140 s decode after a 4.5 s fresh load is said, with memory."""
    warnings = []
    monkeypatch.setattr(
        timing_module,
        "emit_warning",
        lambda message, **data: warnings.append((message, data)),
    )
    monkeypatch.setattr(timing_module, "_device_memory_mb", lambda: (512, 24000))
    clock, timer = new_timer()
    _decode(clock, timer, False, 139.8)
    assert len(warnings) == 1
    message, data = warnings[0]
    assert data["kind"] == "decode_slow"
    assert data["device_free_mb"] == 512
    assert "512 MB free of 24000 MB" in message


@pytest.mark.parametrize("cached, decode_s", [(True, 19.0), (False, 19.0)])
def test_a_normal_decode_does_not_warn(monkeypatch, cached, decode_s):
    warnings = []
    monkeypatch.setattr(
        timing_module, "emit_warning", lambda message, **data: warnings.append(data)
    )
    clock, timer = new_timer()
    _decode(clock, timer, cached, decode_s)
    assert warnings == []


# ------------------------------------------------- host memory stalls (#2220)


def stalled_host(tmp_path, clock, stalled_us):
    """A real `memory_stall` over stub /proc files whose `full` total and
    compact_stall advance with the fake clock's `stalled_us(now)`."""
    pressure, vmstat = tmp_path / "pressure", tmp_path / "vmstat"

    def read():
        total = stalled_us(clock.now)
        pressure.write_text(
            "some avg10=0.00 avg60=0.00 avg300=0.00 total=999999999\n"
            f"full avg10=0.00 avg60=0.00 avg300=0.00 total={total}\n"
        )
        vmstat.write_text(f"compact_fail 3\ncompact_stall {total // 1000000}\n")
        return memory_stall(str(pressure), str(vmstat))

    return read


def _decode_and_save(clock, timer):
    timer.load_cached(True)
    marked(
        clock,
        timer,
        (0.0, "call_started"),
        (1.0, "denoise_started"),
        (2.0, "pass_ended"),
        (102.0, "call_ended"),
        (102.0, "save_started"),
        (302.0, "save_ended"),
    )


def captured_warnings(monkeypatch):
    warnings = []
    monkeypatch.setattr(
        timing_module,
        "emit_warning",
        lambda message, **data: warnings.append((message, data)),
    )
    monkeypatch.setattr(timing_module, "_device_memory_mb", lambda: None)
    return warnings


def test_a_slow_decode_and_save_name_the_host_memory_stall(monkeypatch, tmp_path):
    warnings = captured_warnings(monkeypatch)
    clock = FakeClock()
    # Stalled half of every second
    stall = stalled_host(tmp_path, clock, lambda now: int(now * 500000))
    timer = StepTimer(clock=clock, stall=stall)
    _decode_and_save(clock, timer)

    (decode, decode_data), (save, save_data) = warnings
    assert decode_data["kind"] == "decode_slow"
    assert decode_data["host_stall_s"] == 50.0
    assert decode_data["compact_stalls"] == 50
    assert "The host was stalled on memory for 50s" in decode
    assert "The the" not in decode
    assert "not identified" not in decode
    assert save_data["kind"] == "save_slow"
    assert save_data["host_stall_s"] == 100.0
    assert "The host was stalled on memory for 100s" in save
    assert "The the" not in save
    assert "not identified" not in save
    assert timer.timing()["host_stall_s"] == 150.0


def test_a_small_stall_is_said_without_being_called_the_cause(monkeypatch, tmp_path):
    warnings = captured_warnings(monkeypatch)
    clock = FakeClock()
    stall = stalled_host(tmp_path, clock, lambda now: int(now * 20000))
    _decode_and_save(clock, StepTimer(clock=clock, stall=stall))
    decode = warnings[0][0]
    assert "not identified" in decode
    assert "Also, the host was stalled on memory for 2s" in decode
    assert "does not account for it" in decode


@pytest.mark.parametrize("reading", ["absent", "zero"])
def test_no_stall_is_mentioned_without_a_reading_or_a_stall(
    monkeypatch, tmp_path, reading
):
    warnings = captured_warnings(monkeypatch)
    clock = FakeClock()
    if reading == "absent":
        missing = str(tmp_path / "no-such-file")
        stall = lambda: memory_stall(missing, missing)  # noqa: E731
    else:
        stall = stalled_host(tmp_path, clock, lambda now: 7000000)
    timer = StepTimer(clock=clock, stall=stall)
    _decode_and_save(clock, timer)
    assert [data["kind"] for _, data in warnings] == ["decode_slow", "save_slow"]
    for message, data in warnings:
        assert "stalled" not in message
        assert "not identified" in message
        assert "host_stall_s" not in data
    assert "host_stall_s" not in timer.timing()


def test_a_quick_save_does_not_warn(monkeypatch):
    warnings = captured_warnings(monkeypatch)
    clock, timer = new_timer()
    marked(clock, timer, (0.0, "save_started"), (3.0, "save_ended"))
    assert warnings == []
