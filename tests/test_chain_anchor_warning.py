"""The validate warning for `anchor_strength: null` + `anchor_mode: null`
without `anchor: "none"` (#1901), and its silence on every documented use of
`anchor: "segment_1"`."""

import json
from pathlib import Path

import pytest

from dw.validation import run_warning_check, workflow_errors
from dw.workflow import workflow_from_definition

ROOT = Path(__file__).resolve().parent.parent
NARRATED = "workflows/templates/minimax/narrated-take.json"
CHAINED = "workflows/templates/minimax/chained-segments.json"
ARGUMENTS = {
    "image": "asset:speaker.png",
    "narration": "asset:narration.wav",
    "script": "We the People of the United States.",
    "scene": "a medium close-up of a woman on a gravel path.",
    "speaker": "a woman with a low, warm alto voice",
}
NULLS = {"anchor_strength": None, "anchor_mode": None}


def load(path):
    return json.loads((ROOT / path).read_text())


def anchor_warnings(tmp_path, definition, arguments):
    """Through the validate path: the warnings list validate replies with."""
    workflow = workflow_from_definition(definition, str(tmp_path))
    return run_warning_check(workflow, "chain_anchor_warnings", arguments)


@pytest.mark.parametrize("extra", [{}, {"shot": "dialogue"}])
def test_two_nulls_over_the_preset_anchor_warn(tmp_path, extra):
    arguments = {**ARGUMENTS, **NULLS, **extra}
    [warning] = anchor_warnings(tmp_path, load(NARRATED), arguments)
    assert warning.startswith("steps[")
    assert ".pipeline.chain.anchor: " in warning
    assert 'anchor: "none"' in warning
    assert "shot: dialogue_unanchored" in warning
    # a warning, never a refusal
    workflow = workflow_from_definition(load(NARRATED), str(tmp_path))
    assert not [e for e in workflow_errors(workflow, arguments) if "anchor" in str(e)]


def test_literal_nulls_in_a_chain_block_warn(tmp_path):
    definition = load(NARRATED)
    for step in definition["steps"]:
        chain = step.get("pipeline", {}).get("chain")
        if chain:
            chain.update(anchor="segment_1", **NULLS)
    [warning] = anchor_warnings(tmp_path, definition, ARGUMENTS)
    assert 'anchor: "none"' in warning


@pytest.mark.parametrize(
    "arguments",
    [
        {},  # the default shot, dialogue
        {"shot": "dialogue"},
        {"shot": "dialogue_unanchored"},
        {"shot": "standing"},
        {"shot": "walk_keyframed"},
        {"anchor": "none", **NULLS},  # the three-key off-switch
        {"shot": "standing", **NULLS},  # no anchor to switch off
        {"shot": "standing", "anchor": "segment_1"},  # the full match, asked for
        {"anchor": "segment_1", **NULLS},
        {"anchor_strength": None},  # contrast at its default strength
        {"anchor_mode": None},  # the full match at the preset's 0.7
        {"anchor_mode": "full"},
    ],
)
def test_narrated_take_documented_uses_stay_silent(tmp_path, arguments):
    merged = {**ARGUMENTS, **arguments}
    assert anchor_warnings(tmp_path, load(NARRATED), merged) == []


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"shot": "static"},
        {"anchor": "segment_1"},  # the documented full match at strength 1
        {"anchor": "segment_1", "continuity": "guide"},
        {"shot": "static", "anchor_strength": None},
        {"shot": "static", "anchor": "none", "anchor_strength": None},
    ],
)
def test_chained_segments_documented_uses_stay_silent(tmp_path, arguments):
    assert anchor_warnings(tmp_path, load(CHAINED), arguments) == []


def test_a_hand_written_segment_1_with_nothing_else_stays_silent(tmp_path):
    definition = load(CHAINED)
    for step in definition["steps"]:
        chain = step.get("pipeline", {}).get("chain")
        if chain:
            chain["anchor"] = "segment_1"
            chain.pop("anchor_strength", None)
    assert anchor_warnings(tmp_path, definition, {}) == []


@pytest.mark.parametrize(
    "path",
    sorted(
        str(p.relative_to(ROOT))
        for folder in ("workflows", "bench/workflows", "dw/workflows")
        for p in (ROOT / folder).rglob("*.json")
        if '"anchor"' in p.read_text()
    ),
)
def test_no_shipped_workflow_warns_at_its_defaults(tmp_path, path):
    assert anchor_warnings(tmp_path, load(path), {}) == []
