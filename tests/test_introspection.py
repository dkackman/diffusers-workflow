"""The introspection contracts a UI and the submission warnings rely on."""

from dw.introspection import (
    describe_pipeline,
    describe_task,
    unknown_call_arguments,
    load_pipeline_class,
)
from dw.argument_warnings import workflow_argument_warnings

import subprocess
import sys
from pathlib import Path

import pytest


def test_describe_merges_signature_and_docstring():
    description = describe_pipeline("ZImagePipeline")
    parameters = {p["name"]: p for p in description["parameters"]}
    assert parameters["num_inference_steps"]["default"] == 50
    assert parameters["num_inference_steps"]["required"] is False
    # docstring detail rides along when present
    assert "description" in parameters["prompt"]
    # self and *args/**kwargs never appear as parameters
    assert "self" not in parameters


def test_describe_task_reports_an_image_processors_real_parameters():
    # #350 - recenter_crop has real keyword arguments, not the generic
    # (image, device) shape every other image processor used to report.
    description = describe_task("recenter_crop")
    parameters = {p["name"]: p for p in description["parameters"]}
    assert description["accepts_kwargs"] is False
    assert "image" in parameters
    assert "device" in parameters
    for name in ("center_x", "center_y", "crop", "width", "height", "fill"):
        assert name in parameters, name
    assert description["summary"]


def test_describe_task_falls_back_for_a_detector_backed_processor():
    # canny has no plain backing function to introspect (controlnet_aux) -
    # it keeps the old generic (image, device) shape.
    description = describe_task("canny")
    assert description["accepts_kwargs"] is True
    names = {p["name"] for p in description["parameters"]}
    assert names == {"image", "device"}


def test_describe_task_gives_get_first_and_last_frame_their_own_summary():
    # #366 - get_first_frame/get_last_frame share get_frame's implementation
    # and used to share its generic docstring summary too.
    first = describe_task("get_first_frame")
    last = describe_task("get_last_frame")
    frame = describe_task("get_frame")
    assert first["summary"] != frame["summary"]
    assert last["summary"] != frame["summary"]
    assert first["summary"] != last["summary"]
    assert "first" in first["summary"].lower()
    assert "last" in last["summary"].lower()
    # frame_index is pinned by these two, not a caller-supplied argument
    assert "frame_index" not in {p["name"] for p in first["parameters"]}
    assert "frame_index" not in {p["name"] for p in last["parameters"]}


def test_load_pipeline_class_rejects_non_bare_names():
    for bad in ("os.path", "../etc", "", "diffusers.ZImagePipeline", "no_such_thing"):
        with pytest.raises(ValueError):
            load_pipeline_class(bad)


def test_warnings_are_never_wrong():
    """The pre-load check only flags what is provably unaccepted."""
    # a class that cannot be resolved yields no warnings, not an error
    assert unknown_call_arguments("NoSuchPipeline", ["whatever"]) == []

    # escaped and dotted component types are left alone
    workflow = {
        "id": "w",
        "steps": [
            {
                "name": "escaped",
                "pipeline": {
                    "configuration": {"component_type": "{MockPipeline}"},
                    "arguments": {"bogus": 1},
                },
            },
            {
                "name": "dotted",
                "pipeline": {
                    "configuration": {"component_type": "some.module.Pipeline"},
                    "arguments": {"bogus": 1},
                },
            },
            {
                "name": "real",
                "pipeline": {
                    "configuration": {"component_type": "ZImagePipeline"},
                    "arguments": {"prompt": "p", "guidance_scael": 3},
                },
            },
        ],
    }
    warnings = workflow_argument_warnings(workflow)
    assert len(warnings) == 1
    assert "guidance_scael" in warnings[0] and "real" in warnings[0]


def test_a_reference_naming_no_variable_is_warned_about_before_anything_loads():
    """An agent wrote `variable:base_prompt, clear sky` expecting
    interpolation; validation passed and the run failed at resolution. The
    warning names where it sits, what it asked for, and what is declared."""
    workflow = {
        "variables": {"base_prompt": "a lighthouse", "steps": 4},
        "seed": "variable:seed",
        "steps": [
            {
                "name": "clear",
                "pipeline": {
                    "configuration": {"component_type": "ZImagePipeline"},
                    "arguments": {
                        "prompt": "variable:base_prompt, clear sky",
                        "num_inference_steps": "variable:steps",
                    },
                },
            }
        ],
    }
    warnings = workflow_argument_warnings(workflow)
    assert len(warnings) == 2
    assert warnings[0] == (
        "seed: 'variable:seed' names no declared variable; declared: base_prompt, steps"
    )
    assert warnings[1].startswith(
        "steps[0].pipeline.arguments.prompt: 'variable:base_prompt, clear sky' "
        "names no declared variable - a reference is the whole value"
    )


def test_a_declared_reference_anywhere_in_the_definition_is_not_warned_about():
    workflow = {
        "variables": {"p": "x", "n": 1},
        "steps": [
            {
                "name": "s",
                "task": {
                    "command": "nonexistent",
                    "arguments": {"a": ["variable:p", {"b": "variable:n"}]},
                },
            }
        ],
    }
    assert not any(
        "names no declared variable" in w for w in workflow_argument_warnings(workflow)
    )


def test_describe_class_init_target_reads_constructors():
    from dw.introspection import describe_class

    description = describe_class("BitsAndBytesConfig", target="init")
    names = [p["name"] for p in description["parameters"]]
    assert "load_in_4bit" in names and "bnb_4bit_quant_type" in names


def test_describe_class_load_target_merges_curated_knobs():
    from dw.introspection import describe_class

    description = describe_class("AutoencoderKL", target="load")
    names = [p["name"] for p in description["parameters"]]
    for knob in ("torch_dtype", "variant", "subfolder", "revision"):
        assert knob in names
    # the model path is the editor's own field, never a discovered argument
    assert "pretrained_model_name_or_path" not in names
    # **kwargs loading means nothing is provably wrong - no warnings possible
    assert description["accepts_kwargs"] is True


def test_class_enumeration_by_kind():
    from dw.introspection import list_classes

    assert "AutoencoderKL" in list_classes("models")
    assert "FlowMatchEulerDiscreteScheduler" in list_classes("schedulers")
    assert "BitsAndBytesConfig" in list_classes("quantization")
    with pytest.raises(ValueError):
        list_classes("nonsense")


def test_allowlist_admits_sdnq_and_nothing_else():
    from dw.introspection import load_allowed_class

    pytest.importorskip("sdnq")
    assert load_allowed_class("sdnq.SDNQConfig").__name__ == "SDNQConfig"
    for blocked in ("os.path", "subprocess.Popen", "dw.security.validate_path"):
        with pytest.raises(ValueError):
            load_allowed_class(blocked)


def test_scheduler_compatibles_reported_when_present():
    from dw.introspection import describe_class

    description = describe_class("EulerDiscreteScheduler", target="init")
    assert "DDIMScheduler" in description.get("compatibles", [])


def _concat_step(**arguments):
    return {
        "variables": {"trim": 0},
        "steps": [
            {
                "name": "cut",
                "task": {
                    "command": "concat_videos",
                    "arguments": {"videos": ["a.mp4", "b.mp4"], **arguments},
                },
            }
        ],
    }


def test_a_crossfade_with_nothing_trimmed_is_warned_about():
    """concat_videos draws its crossfade from the trimmed-off material, so at
    `trim_frames: 0` a `crossfade_ms` reads as active and does nothing - the
    cut-based templates all sit there. Only a value the author wrote is
    warned about; the argument's own default is not their mistake."""
    warnings = workflow_argument_warnings(_concat_step(crossfade_ms=200))
    assert len(warnings) == 1
    assert "crossfade_ms" in warnings[0] and "trim_frames" in warnings[0]
    assert "audio_bleed_ms" in warnings[0]

    warnings = workflow_argument_warnings(_concat_step(crossfade_ms=200, trim_frames=0))
    assert len(warnings) == 1


def test_a_crossfade_over_a_trim_is_not_warned_about():
    assert (
        workflow_argument_warnings(_concat_step(crossfade_ms=200, trim_frames=1)) == []
    )
    assert workflow_argument_warnings(_concat_step(trim_frames=0)) == []
    assert workflow_argument_warnings(_concat_step(crossfade_ms=0)) == []
    # A referenced trim is unknown until the run - do not guess
    assert (
        workflow_argument_warnings(
            _concat_step(crossfade_ms=200, trim_frames="variable:trim")
        )
        == []
    )


def _bleed_step(variables=None, **arguments):
    return {
        "variables": {
            "audio_bleed_ms": 1800,
            "seam_fade_ms": None,
            **(variables or {}),
        },
        "steps": [
            {
                "name": "episode",
                "task": {
                    "command": "concat_videos",
                    "arguments": {
                        "videos": ["a.mp4", "b.mp4"],
                        "trim_frames": 0,
                        "audio_bleed_ms": "variable:audio_bleed_ms",
                        "seam_fade_ms": "variable:seam_fade_ms",
                        **arguments,
                    },
                },
            }
        ],
    }


def test_a_seam_fade_while_bleed_is_non_zero_is_warned_about():
    """concat_videos takes the bleed path, not the fade path, at a hard cut
    while audio_bleed_ms is non-zero, so a seam_fade_ms the caller passed
    alongside the template's own default bleed does nothing (#288)."""
    definition = _bleed_step()
    warnings = workflow_argument_warnings(definition, {"seam_fade_ms": 80})
    assert len(warnings) == 1
    assert "seam_fade_ms" in warnings[0] and "audio_bleed_ms" in warnings[0]

    # No caller arguments at all: seam_fade_ms resolves to its own null
    # default and is not "set", so this is silent
    assert workflow_argument_warnings(definition, None) == []

    # Caller zeroes the bleed alongside the fade: seam_fade_ms is live
    assert (
        workflow_argument_warnings(
            definition, {"seam_fade_ms": 80, "audio_bleed_ms": 0}
        )
        == []
    )


def test_a_bleed_gain_without_bleed_is_warned_about():
    """concat_videos applies audio_bleed_gain_db to the bled tail, so an
    audio_bleed_gain_db the caller passed with audio_bleed_ms at 0 - whether
    zeroed explicitly or just never set - does nothing (#290)."""
    definition = _concat_step(audio_bleed_ms=0, audio_bleed_gain_db=-6)
    warnings = workflow_argument_warnings(definition)
    assert len(warnings) == 1
    assert "audio_bleed_gain_db" in warnings[0] and "audio_bleed_ms" in warnings[0]

    # audio_bleed_ms simply omitted - the task's own default of 0 applies
    definition = _concat_step(audio_bleed_gain_db=-6)
    warnings = workflow_argument_warnings(definition)
    assert len(warnings) == 1
    assert "audio_bleed_gain_db" in warnings[0]

    # A non-zero bleed: the gain is live
    assert (
        workflow_argument_warnings(
            _concat_step(audio_bleed_ms=800, audio_bleed_gain_db=-6)
        )
        == []
    )

    # No gain passed at all: silent
    assert workflow_argument_warnings(_concat_step(audio_bleed_ms=0)) == []


def _dissolve_step(**arguments):
    return {
        "steps": [
            {
                "name": "cut",
                "task": {
                    "command": "dissolve_videos",
                    "arguments": {
                        "videos": ["a.mp4", "b.mp4"],
                        "dissolve_frames": 0,
                        **arguments,
                    },
                },
            }
        ],
    }


def test_a_match_levels_dbfs_without_match_levels_is_warned_about():
    """concat_videos and dissolve_videos only read match_levels_dbfs as the
    target inside match_levels() - called only when match_levels itself is
    truthy - so a caller who passes only the target dBFS and leaves
    match_levels unset (off by default) has the value silently dropped
    (#291)."""
    for step in (_concat_step, _dissolve_step):
        warnings = workflow_argument_warnings(step(match_levels_dbfs=-24))
        assert len(warnings) == 1
        assert "match_levels_dbfs" in warnings[0] and "match_levels" in warnings[0]

        # match_levels set: the target is live
        assert (
            workflow_argument_warnings(step(match_levels_dbfs=-24, match_levels="rms"))
            == []
        )

        # No target passed at all: silent
        assert workflow_argument_warnings(step(match_levels="rms")) == []


def test_a_match_levels_lufs_without_lufs_mode_is_warned_about():
    for step in (_concat_step, _dissolve_step):
        unset = workflow_argument_warnings(step(match_levels_lufs=-16))
        assert len(unset) == 1 and "match_levels_lufs" in unset[0]
        refused = workflow_argument_warnings(
            step(match_levels_lufs=-16, match_levels="rms")
        )
        assert len(refused) == 1 and "refused" in refused[0]
        assert (
            workflow_argument_warnings(step(match_levels_lufs=-16, match_levels="lufs"))
            == []
        )
        both = workflow_argument_warnings(
            step(match_levels_dbfs=-20, match_levels="lufs")
        )
        assert (
            len(both) == 1 and "refused" in both[0] and "match_levels_dbfs" in both[0]
        )


def test_a_bleed_over_one_input_is_warned_about():
    """One input has no seam for audio_bleed_ms to act on (#565), whether
    `videos` is a literal list or a variable holding one."""
    definition = _concat_step(audio_bleed_ms=100, videos=["a.mp4"])
    warnings = workflow_argument_warnings(definition)
    assert len(warnings) == 1 and "one input" in warnings[0]

    definition = _concat_step(audio_bleed_ms="variable:bleed", videos="variable:shots")
    definition["variables"].update(bleed=100, shots=["a.mp4"])
    assert len(workflow_argument_warnings(definition)) == 1
    arguments = {"shots": ["a.mp4", "b.mp4"]}
    assert workflow_argument_warnings(definition, arguments) == []
    assert workflow_argument_warnings(_concat_step(audio_bleed_ms=100)) == []


def test_match_levels_pairing_warnings_resolve_variable_references():
    """#1303: match_levels, _dbfs and _lufs sourced from variables are
    checked against the values the run will see, not the raw reference."""
    for step in (_concat_step, _dissolve_step):
        definition = step(
            match_levels="variable:meas", match_levels_lufs="variable:target"
        )
        definition["variables"] = {"meas": "lufs", "target": -18}
        assert workflow_argument_warnings(definition, {}) == []
        refused = workflow_argument_warnings(definition, {"meas": "rms"})
        assert len(refused) == 1 and "refused" in refused[0]
        assert "only applies to 'match_levels'" in refused[0]
        unset = workflow_argument_warnings(definition, {"meas": None})
        assert len(unset) == 1 and "has no effect" in unset[0]

        dbfs = step(match_levels="variable:meas", match_levels_dbfs="variable:db")
        dbfs["variables"] = {"meas": "lufs", "db": -20}
        refused = workflow_argument_warnings(dbfs, {})
        assert len(refused) == 1 and "refused" in refused[0]
        dbfs["variables"]["meas"] = None
        unset = workflow_argument_warnings(dbfs, {})
        assert len(unset) == 1 and "has no effect" in unset[0]


# Describe and validate as the server's request threads run them: at once, in a
# process that has imported no pipeline yet (#1640)
CONCURRENT_FIRST_IMPORTS = """
import sys, threading
import dw
from dw.introspection import describe_class, load_allowed_class
from dw.workflow import workflow_from_file

def validate():
    workflow_from_file("workflows/models/flux-dev.json", sys.argv[1]).validate()

calls = [
    lambda: describe_class("FluxPipeline", "init"),
    lambda: describe_class("FluxPipeline", "call"),
    validate,
] + [
    lambda name=name: load_allowed_class(name)
    for name in ("ZImagePipeline", "LTX2Pipeline", "StableDiffusionXLPipeline")
]
failures = []
start = threading.Barrier(len(calls))

def run(call):
    start.wait()
    try:
        call()
    except Exception as error:
        failures.append(f"{type(error).__name__}: {error}")

threads = [threading.Thread(target=run, args=(call,), daemon=True) for call in calls]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join(90)
if any(thread.is_alive() for thread in threads):
    failures.append("a thread never finished")
sys.exit("\\n".join(failures) or 0)
"""


def test_concurrent_first_imports_finish(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", CONCURRENT_FIRST_IMPORTS, str(tmp_path)],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-3000:]


def test_describe_task_imports_under_the_import_lock(monkeypatch):
    # #2195 - GET /api/tasks/{command} calls this on a server thread, so its
    # first import of an implementation must hold the one lock (#1640)
    import importlib
    import threading

    from dw.type_helpers import IMPORT_LOCK

    held = []
    real_import = importlib.import_module

    def checking_import(name, *args, **kwargs):
        def probe():
            free = IMPORT_LOCK.acquire(blocking=False)
            if free:
                IMPORT_LOCK.release()
            held.append(not free)

        thread = threading.Thread(target=probe)
        thread.start()
        thread.join()
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", checking_import)
    describe_task("analyze_beats")

    assert held and all(held)
