"""A caller's argument for a variable nothing reads is warned about (#1839)."""

import json
from pathlib import Path

import pytest

from dw.argument_warnings import _read_variable_names, workflow_argument_warnings

TEMPLATE = (
    Path(__file__).parent.parent / "workflows" / "templates" / "text-to-image.json"
)
MESSAGE = (
    "arguments.seed: argument 'seed' sets variable 'seed', which nothing in "
    "this workflow reads - its value has no effect"
)


def _saved_run():
    """The template as a run records it: the seed pinned to a literal, the
    variable still declared."""
    definition = json.loads(TEMPLATE.read_text())
    assert definition["seed"] == "variable:seed"
    definition["seed"] = 1166
    definition["variables"]["seed"] = 1166
    return definition


def test_a_literal_seed_warns_for_the_seed_argument_only():
    warnings = workflow_argument_warnings(_saved_run(), {"seed": 2, "prompt": "a cat"})
    assert warnings == [MESSAGE]


def test_a_read_seed_and_no_arguments_say_nothing():
    definition = json.loads(TEMPLATE.read_text())
    assert workflow_argument_warnings(definition, {"seed": 2}) == []
    assert workflow_argument_warnings(_saved_run()) == []


@pytest.mark.parametrize(
    "definition, values",
    [
        # through a list variable that is itself read
        (
            {"steps": [{"for_each": "variable:shots"}]},
            {"shots": [{"from_file": "variable:x"}], "x": "a"},
        ),
        # a preset selector is read by name
        ({"presets": {"x": {}}, "steps": []}, {"x": "draft"}),
    ],
)
def test_indirect_reads_count(definition, values):
    assert "x" in _read_variable_names(definition, values)


def test_a_reference_inside_an_unread_variable_does_not_count():
    read = _read_variable_names(
        {"steps": []}, {"shots": [{"from_file": "variable:x"}], "x": "a"}
    )
    assert "x" not in read


def test_tier_is_read_by_a_composing_step():
    composing = {"steps": [{"workflow": {"path": "preference:text_to_image"}}]}
    assert "tier" in _read_variable_names(composing, {"tier": "best"})
    assert "tier" not in _read_variable_names({"steps": []}, {"tier": "best"})
