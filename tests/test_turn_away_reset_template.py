"""templates/minimax/turn-away-reset (#1645 S7, #1888): S6's measured hidden
reset as a catalog workflow. It validates with its three inputs given,
refuses each by name when missing and a still where the chain's last segment
goes, lists as a shot, composes S6's measured prompts at its defaults, and
levels its two halves apart before joining them with levelling off."""

import copy
import json
from pathlib import Path

import pytest

from dw.plan import build_plan
from dw.presets import effective_variables
from dw.server.catalog_shape import derive_catalog_metadata
from dw.tasks.compose_text import compose_text
from dw.validation import workflow_errors
from dw.workflow import workflow_from_definition

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "workflows/templates/minimax/turn-away-reset.json"
BENCH = ROOT / "bench/workflows/turn-away-walk-v11.json"
REQUIRED = ("segment", "landing_still", "reference")
ARGUMENTS = {
    "segment": "output:BenchNarratedTake/20261130-003648-afb691a3/final/take.0.segment-003.mp4",
    "landing_still": "asset:bench/reset-still.png",
    "reference": "asset:bench/constitution-speaker.jpg",
}


def load():
    return json.loads(TEMPLATE.read_text())


def steps_by_name(definition):
    return {step["name"]: step for step in definition["steps"]}


def _errors(tmp_path, arguments):
    workflow = workflow_from_definition(load(), str(tmp_path))
    return workflow_errors(workflow, copy.deepcopy(arguments))


def _prompt(step_name, arguments=None):
    """The prompt the compose_text step writes for `arguments`, run through
    the task itself with the run's variables (presets applied)."""
    definition = load()
    variables = effective_variables(definition, arguments or {})
    parts = steps_by_name(definition)[step_name]["task"]["arguments"]["parts"]
    resolved = [
        variables[part.removeprefix("variable:")]
        if isinstance(part, str) and part.startswith("variable:")
        else part
        for part in parts
    ]
    arguments = steps_by_name(definition)[step_name]["task"]["arguments"]
    return compose_text(
        resolved,
        separator=arguments["separator"],
        skip_empty=arguments["skip_empty"],
    )


@pytest.fixture
def plan(tmp_path, monkeypatch):
    """build_plan with the hub cache empty and the hub unreachable."""
    import dw.plan_downloads

    def offline(*a, **k):
        raise RuntimeError("offline")

    monkeypatch.setattr(
        dw.plan_downloads, "scan_models", lambda cache_dir=None: {"repos": []}
    )
    monkeypatch.setattr(dw.plan_downloads, "model_info", offline)

    def make(arguments):
        candidate = workflow_from_definition(
            load(), str(tmp_path / "outputs"), str(tmp_path), str(tmp_path)
        )
        return build_plan(
            candidate, copy.deepcopy(arguments), device="cuda", lookup_sizes=False
        )

    return make


class TestValidation:
    def test_validates_with_its_inputs(self, tmp_path):
        assert _errors(tmp_path, ARGUMENTS) == []

    def test_it_declares_the_fl2va_vram_ceiling(self):
        """#1899: the fl2va identity's numbers, as its sibling on the same
        pipeline setup declares them (narrated-take; tests/test_vram_inheritance.py
        holds every template of one identity to one formula), over the canvas
        and the fixed 124 frames each half renders. Neither half lays a guide,
        so the guide rate adds nothing."""
        estimate = load()["vram_estimate"]
        sibling = json.loads((TEMPLATE.parent / "narrated-take.json").read_text())[
            "vram_estimate"
        ]
        for key in (
            "base_gb",
            "bytes_per_voxel",
            "bytes_per_guide_voxel",
            "voxel_variables",
        ):
            assert estimate[key] == sibling[key], key
        assert not any("guides" in step.get("pipeline", {}) for step in load()["steps"])
        frames = {
            step["pipeline"]["arguments"]["num_frames"]
            for step in load()["steps"]
            if "pipeline" in step
        }
        assert frames == {124}

    def test_a_canvas_past_the_measured_card_is_refused(self, tmp_path):
        # 16.3 GB + 28.71 B x 1344 x 768 x 124 is 19.7 GB, inside the 24 GB
        # card (the clean validate above); 2240x1280 is 25.8 GB, past it
        errors = _errors(tmp_path, dict(ARGUMENTS, width=2240, height=1280))
        assert any("GB VRAM" in error["message"] for error in errors), errors

    def test_a_small_card_is_refused_at_the_defaults(self, tmp_path):
        """The gate the template lacked: its defaults on a 17.8 GB device.
        The device is passed, never read, so this is the same on every host."""
        from dw.vram_estimate import vram_estimate_errors

        workflow = workflow_from_definition(load(), str(tmp_path))
        expanded = workflow.expanded_definition(copy.deepcopy(ARGUMENTS))
        errors = vram_estimate_errors(expanded, device_type="mps", capacity_gb=17.8)
        assert any(
            "projects to 19.72 GB VRAM" in error["message"] for error in errors
        ), errors
        assert vram_estimate_errors(expanded, device_type="cuda", capacity_gb=24) == []

    def test_the_plan_quotes_the_catalog_estimate(self, plan):
        estimate = plan(ARGUMENTS)["estimate"]
        assert estimate["minutes"] == 25.0
        assert estimate["basis"] == "catalog"

    @pytest.mark.parametrize("name", REQUIRED)
    def test_a_missing_input_is_refused_by_name(self, tmp_path, name):
        arguments = {k: v for k, v in ARGUMENTS.items() if k != name}
        errors = _errors(tmp_path, arguments)
        assert any(
            error["path"] == f"variables.{name}" and "required" in error["message"]
            for error in errors
        ), errors

    def test_a_still_where_the_segment_goes_is_refused(self, tmp_path):
        errors = _errors(tmp_path, dict(ARGUMENTS, segment=ARGUMENTS["landing_still"]))
        assert errors, "a still in the segment slot validated clean"
        assert all("still image" in error["message"] for error in errors), errors

    def test_an_unknown_turn_direction_is_refused(self, tmp_path):
        errors = _errors(tmp_path, dict(ARGUMENTS, turn_direction="up"))
        assert [error["path"] for error in errors] == ["arguments.turn_direction"]


class TestCatalog:
    def test_lists_as_a_shot(self):
        meta = derive_catalog_metadata(load())
        assert meta["shape"] == "shot"

    def test_the_description_names_its_inputs(self):
        description = load()["description"]
        assert "the chain's last segment" in description
        assert "the landing still" in description
        assert "concat_videos" in description and "match_levels null" in description

    def test_its_defaults(self):
        variables = load()["variables"]
        assert variables["turn_direction"] == "left"
        assert variables["reset_lufs"] == -31.0
        assert variables["seed"] == 1166
        for name in REQUIRED:
            assert variables[name] is None, name

    def test_it_runs_s6s_measured_tier(self):
        definition = load()
        variables = definition["variables"]
        assert (variables["width"], variables["height"]) == (1344, 768)
        assert variables["num_inference_steps"] == 20
        assert variables["weights_dtype"] == "{int8}"
        assert variables["lora_model_name"] is None
        assert variables["video_shift"] == 12.0
        steps = steps_by_name(definition)
        for name in ("turn_away", "bridge"):
            assert steps[name]["pipeline"]["arguments"]["num_frames"] == 124

    def test_its_outputs_are_the_reset_and_the_landing_check(self):
        saved = {
            step["name"]: step["result"]["content_type"]
            for step in load()["steps"]
            if step["result"].get("save", True)
        }
        assert saved == {
            "reset": "video/mp4",
            "landing_identity": "application/json",
        }


class TestPrompts:
    def test_the_defaults_compose_s6s_measured_prompts(self):
        """Byte for byte, bar the silent music field: S6 wrote "none.", and
        the catalog writes the guides' literal, N/A (test_h3_context_ir)."""
        measured = json.loads(BENCH.read_text())["variables"]
        for step, name in (
            ("turn_away_prompt", "turn_prompt"),
            ("bridge_prompt", "bridge_prompt"),
        ):
            assert measured[name].endswith("non_diegetic_music: none.")
            expected = measured[name].replace(
                "non_diegetic_music: none.", "non_diegetic_music: N/A"
            )
            assert _prompt(step) == expected

    def test_turning_right_returns_left(self):
        arguments = {"turn_direction": "right"}
        away = _prompt("turn_away_prompt", arguments)
        back = _prompt("bridge_prompt", arguments)
        assert "away from the camera to her right," in away
        assert "turns back once, to her left," in back

    def test_the_soundscape_reaches_both_halves(self):
        arguments = {"soundscape": "Rain on a tin roof."}
        for step in ("turn_away_prompt", "bridge_prompt"):
            assert "overall_soundscape: Rain on a tin roof.\n\n" in _prompt(
                step, arguments
            )


class TestWiring:
    def test_the_turn_away_opens_on_the_segments_last_frame(self):
        steps = steps_by_name(load())
        assert steps["segment_last"]["task"] == {
            "command": "get_last_frame",
            "arguments": {"video": "variable:segment"},
        }
        assert (
            steps["turn_away"]["pipeline"]["arguments"]["image"]
            == "previous_result:segment_last"
        )

    def test_the_bridge_lands_on_the_still(self):
        steps = steps_by_name(load())
        arguments = steps["bridge"]["pipeline"]["arguments"]
        assert arguments["image"] == "previous_result:turn_away_last"
        assert arguments["last_image"] == "previous_result:landing"
        assert (
            steps["landing"]["task"]["arguments"]["image"] == "variable:landing_still"
        )

    def test_the_first_2_8_seconds_are_muted_then_faded_in(self):
        steps = steps_by_name(load())
        mute = steps["turn_away_mute"]["task"]["arguments"]
        assert mute == {
            "audio": "previous_result:turn_away",
            "gain_db": -120,
            "start_seconds": 0.0,
            "duration_seconds": 2.8,
        }
        previous, end = "turn_away_mute", 2.8
        for index, gain in enumerate((-30, -20, -12, -6, -2), 1):
            fade = steps[f"turn_away_fade_{index}"]["task"]["arguments"]
            assert fade["audio"] == f"previous_result:{previous}"
            assert fade["gain_db"] == gain
            assert fade["start_seconds"] == pytest.approx(end)
            previous, end = f"turn_away_fade_{index}", end + fade["duration_seconds"]
        assert end == pytest.approx(3.8)
        paired = steps["turn_away_paired"]["task"]["arguments"]
        assert paired["audio"] == "previous_result:turn_away_fade_5"

    def test_the_halves_are_levelled_apart_and_joined_unlevelled(self):
        steps = steps_by_name(load())
        for name, source in (
            ("turn_away_bed", "turn_away_paired"),
            ("bridge_bed", "bridge"),
        ):
            arguments = steps[name]["task"]["arguments"]
            assert arguments["videos"] == [f"previous_result:{source}"]
            assert arguments["match_levels"] == "lufs"
            assert arguments["match_levels_lufs"] == "variable:reset_lufs"
        reset = steps["reset"]["task"]["arguments"]
        assert reset["videos"] == [
            "previous_result:turn_away_bed",
            "previous_result:bridge_bed",
        ]
        assert reset["match_levels"] is None

    def test_the_landing_check_scores_the_bridge_against_the_reference(self):
        arguments = steps_by_name(load())["landing_identity"]["task"]["arguments"]
        assert arguments["video"] == "previous_result:bridge_bed"
        assert arguments["reference"] == "variable:reference"
