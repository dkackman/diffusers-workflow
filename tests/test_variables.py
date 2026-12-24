import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from dw.pipeline_processors import chain_rules  # noqa: F401 - registers its switch
from dw.pipeline_processors.chain_check import segment_check
from dw.variables import (
    argument_errors,
    replace_variables,
    resolve_variable_values,
    set_variables,
    undeclared_variable_references,
    VariableNotFoundError,
)


def test_replace_variables_in_dict():
    data = {"key1": "variable:test", "key2": "static_value"}
    variables = {"test": "replaced_value"}

    result = replace_variables(data, variables)
    assert result["key1"] == "replaced_value"
    assert result["key2"] == "static_value"


def test_replace_variables_in_list():
    data = ["variable:test", "static_value"]
    variables = {"test": "replaced_value"}

    result = replace_variables(data, variables)
    assert result[0] == "replaced_value"
    assert result[1] == "static_value"


def test_replace_variables_missing():
    data = {"key": "variable:missing"}
    variables = {"other": 1}

    with pytest.raises(VariableNotFoundError) as exc_info:
        replace_variables(data, variables)
    message = str(exc_info.value)
    assert "Variable <missing> not found" in message
    assert "other" in message


def test_replace_variables_drops_a_top_level_argument_that_resolves_to_null():
    # An optional argument (select's threshold/index) left at its unset
    # default via a variable should vanish, not survive as a literal None -
    # a None entry would read as "present" to a downstream `in arguments` check.
    data = {"arguments": {"rule": "argmax", "threshold": "variable:threshold"}}
    variables = {"threshold": None}

    result = replace_variables(data, variables)
    assert "threshold" not in result["arguments"]
    assert result["arguments"]["rule"] == "argmax"


def test_replace_variables_drops_a_null_variable_inside_a_for_each_entry():
    # The same drop applies however deeply nested the dict is - a for_each
    # step's entries are dicts sitting inside a list, walked recursively.
    data = {
        "for_each": [
            {"name": "a", "threshold": "variable:threshold"},
            {"name": "b", "threshold": 0.5},
        ]
    }
    variables = {"threshold": None}

    result = replace_variables(data, variables)
    assert "threshold" not in result["for_each"][0]
    assert result["for_each"][1]["threshold"] == 0.5


def test_replace_variables_leaves_a_literal_null_untouched():
    # A literal null written directly in the workflow JSON never goes through
    # the variable-reference branch, so it keeps its existing meaning.
    data = {"arguments": {"rule": "argmax", "threshold": None}}
    variables = {}

    result = replace_variables(data, variables)
    assert "threshold" in result["arguments"]
    assert result["arguments"]["threshold"] is None


def test_replace_variables_keeps_a_null_media_source_key_present():
    # The one place a null has to survive as a null: realize_object reads a
    # present-and-null 'from_file' on a dict that names a type as OMITTED - an
    # optional reference this run was given nothing for. Dropping the key
    # would turn that into a media-less stub that reaches the pipeline.
    data = {
        "arguments": {
            "reference": {
                "reference_type": "some.module.AudioReference",
                "from_file": "variable:voice",
            }
        }
    }

    result = replace_variables(data, {"voice": None})
    reference = result["arguments"]["reference"]
    assert "from_file" in reference
    assert reference["from_file"] is None


def test_a_null_media_source_key_realizes_as_omitted():
    # The consumer end of the same rule, so a change to either side fails here
    # rather than reaching a pipeline as a reference holding no media.
    from dw.arguments import OMITTED, realize_object

    data = {
        "reference_type": "some.module.AudioReference",
        "from_file": "variable:voice",
    }

    resolved = replace_variables(data, {"voice": None})
    assert realize_object(resolved) is OMITTED


def test_replace_variables_does_not_mutate_input():
    data = {"key1": "variable:test", "key2": ["variable:test", "static"]}
    original = {"key1": "variable:test", "key2": ["variable:test", "static"]}
    variables = {"test": "replaced_value"}

    result = replace_variables(data, variables)

    # The input structure is left exactly as passed in
    assert data == original
    # ...while the returned structure has the substitution applied
    assert result["key1"] == "replaced_value"
    assert result["key2"][0] == "replaced_value"


def test_set_variables():
    variables = {"int_var": 1, "str_var": "test", "bool_var": True}
    values = {"int_var": "2", "str_var": "new_test", "bool_var": "false"}

    set_variables(values, variables)
    assert variables["int_var"] == 2
    assert variables["str_var"] == "new_test"
    assert variables["bool_var"] is False


def test_set_variables_boolean_true():
    variables = {"flag": False}
    values = {"flag": "true"}

    set_variables(values, variables)
    assert variables["flag"] is True


def test_set_variables_type_conversion():
    variables = {"count": 0, "ratio": 0.0}
    values = {"count": "42", "ratio": "3.14"}

    set_variables(values, variables)
    assert variables["count"] == 42
    assert abs(variables["ratio"] - 3.14) < 0.01


def test_replace_variables_nested():
    data = {"outer": {"inner": {"value": "variable:nested_var"}}}
    variables = {"nested_var": "replaced"}

    result = replace_variables(data, variables)
    assert result["outer"]["inner"]["value"] == "replaced"


def test_replace_variables_in_nested_list():
    data = {"items": [{"name": "variable:item1"}, {"name": "variable:item2"}]}
    variables = {"item1": "first", "item2": "second"}

    result = replace_variables(data, variables)
    assert result["items"][0]["name"] == "first"
    assert result["items"][1]["name"] == "second"


def test_set_variables_invalid_name():
    from dw.security import SecurityError

    variables = {"valid_name": "value"}
    values = {"invalid!name": "value"}

    with pytest.raises(SecurityError):
        set_variables(values, variables)


@pytest.mark.parametrize("value", ["0", "no", "off", "No", "OFF"])
def test_set_variables_boolean_false_aliases(value):
    variables = {"flag": True}
    values = {"flag": value}

    set_variables(values, variables)
    assert variables["flag"] is False


@pytest.mark.parametrize("value", ["1", "yes", "on", "Yes", "ON"])
def test_set_variables_boolean_true_aliases(value):
    variables = {"flag": False}
    values = {"flag": value}

    set_variables(values, variables)
    assert variables["flag"] is True


def test_set_variables_boolean_invalid_raises():
    variables = {"upscale": False}
    values = {"upscale": "maybe"}

    with pytest.raises(ValueError) as exc_info:
        set_variables(values, variables)
    assert "upscale" in str(exc_info.value)


def test_set_variables_list_default_splits_on_comma():
    variables = {"items": ["default"]}
    values = {"items": "a,b"}

    set_variables(values, variables)
    assert variables["items"] == ["a", "b"]


def test_set_variables_list_default_single_value():
    variables = {"items": ["default"]}
    values = {"items": "single"}

    set_variables(values, variables)
    assert variables["items"] == ["single"]


def test_set_variables_numeric_conversion_failure_raises():
    variables = {"num_inference_steps": 25}
    values = {"num_inference_steps": "abc"}

    with pytest.raises(ValueError) as exc_info:
        set_variables(values, variables)
    message = str(exc_info.value)
    assert "num_inference_steps" in message
    assert "abc" in message
    assert "int" in message
    # The unconvertible value must never silently pass through unconverted -
    # the variable is left at its prior value once the error is raised.
    assert variables["num_inference_steps"] == 25


def test_set_variables_unknown_name_raises():
    variables = {"prompt": "a cat", "steps": 25}
    values = {"promt": "a dog"}

    with pytest.raises(ValueError) as exc_info:
        set_variables(values, variables)
    message = str(exc_info.value)
    assert "promt" in message
    assert "prompt" in message
    assert "steps" in message


def test_set_variables_string_override_of_a_dict_default_passes_through():
    """Media variables are commonly declared as {'location': ...}; a user
    overriding one with a plain path string (dw-run image=/tmp/cat.png)
    must not be coerced with dict('/tmp/cat.png') and refused."""
    variables = {"image": {"location": "https://example/x.png"}}
    set_variables({"image": "/tmp/cat.png"}, variables)
    assert variables["image"] == "/tmp/cat.png"


def test_set_variables_string_override_of_a_null_default_passes_through():
    variables = {"mask": None}
    set_variables({"mask": "masks/a.png"}, variables)
    assert variables["mask"] == "masks/a.png"


def test_set_variables_string_too_long_raises():
    from dw.security import InvalidInputError, MAX_VARIABLE_VALUE_LENGTH

    variables = {"prompt": "a cat"}
    values = {"prompt": "a" * (MAX_VARIABLE_VALUE_LENGTH + 1)}

    with pytest.raises(InvalidInputError, match="too long"):
        set_variables(values, variables)


def test_set_variables_dict_override_of_a_string_default_raises():
    """A media variable that used to be declared as {'location': ...} and is
    now a plain string (templates/ltx2/keyframes' first_image/last_image,
    #433) must refuse a caller still passing the old dict shape rather than
    silently stringifying it - str({'location': 'x'}) never raises, so the
    dict's repr would otherwise reach the workflow as a bogus path."""
    variables = {"first_image": "https://example/x.png"}

    with pytest.raises(ValueError, match="takes a plain string"):
        set_variables({"first_image": {"location": "asset:x.png"}}, variables)


def test_set_variables_list_override_of_a_string_default_raises():
    variables = {"prompt": "a cat"}

    with pytest.raises(ValueError, match="takes a plain string"):
        set_variables({"prompt": ["a", "b"]}, variables)


def test_set_variables_list_entry_too_long_raises_the_same_error():
    """A string nested inside a list-valued argument (a for_each entry's
    prompt, say) is exactly as reachable as a top-level one, and must be
    checked the same way - not skipped because `isinstance(v, str)` alone
    would miss it."""
    from dw.security import InvalidInputError, MAX_VARIABLE_VALUE_LENGTH

    variables = {"shots": [{"name": "a", "prompt": "short"}]}
    values = {"shots": [{"name": "a", "prompt": "a" * (MAX_VARIABLE_VALUE_LENGTH + 1)}]}

    with pytest.raises(InvalidInputError, match="too long"):
        set_variables(values, variables)


def test_set_variables_list_with_ordinary_strings_passes_unchanged():
    variables = {"shots": [{"name": "default"}]}
    values = {"shots": [{"name": "a", "prompt": "a cat"}, {"name": "b"}]}

    set_variables(values, variables)


def test_set_variables_already_realized_object_passes_through_a_string_default():
    """A sub-workflow argument built from 'previous_result:<step>' is already
    a live object (an AudioTrack, here) by the time it reaches set_variables -
    coercing it through the declared variable's own type (a string
    'asset:...' default) called str() on the object and produced its Python
    repr, which a downstream task then tried to read as a file path (#404)."""
    from dw.media_types import AudioTrack

    track = AudioTrack(audio=[0.0, 0.1, 0.2], sample_rate=44100)
    variables = {"score": "asset:score.wav"}

    set_variables({"score": track}, variables)

    assert variables["score"] is track


def test_argument_errors_reports_a_too_long_entry_under_the_list_argument():
    """argument_errors wraps set_variables, so a string too deep inside a
    list argument to check field-by-field is still reported at the
    argument's own name, the same as any other bad `shots` value."""
    from dw.security import MAX_VARIABLE_VALUE_LENGTH

    definition = {"variables": {"shots": [{"name": "default"}]}}
    arguments = {
        "shots": [{"name": "a", "prompt": "a" * (MAX_VARIABLE_VALUE_LENGTH + 1)}]
    }

    errors = argument_errors(definition, arguments)

    assert [error["path"] for error in errors] == ["arguments.shots"]
    assert "too long" in errors[0]["message"]


def test_argument_errors_reports_a_dict_passed_for_a_string_variable():
    """The #433 shape: validate_workflow must flag a dict passed for a
    variable whose default is a plain string, the same class of error as
    a too-long string or a fractional int override - not pass it through
    to fail at run time with a path built from the dict's repr."""
    definition = {
        "variables": {"first_image": "https://example/x.png"},
    }
    arguments = {"first_image": {"location": "asset:qa-cast/priya-portrait.jpg"}}

    errors = argument_errors(definition, arguments)

    assert [error["path"] for error in errors] == ["arguments.first_image"]
    assert "takes a plain string" in errors[0]["message"]


def test_argument_errors_refuses_a_boolean_for_a_float_variable():
    """float(True) is 1.0: a JSON boolean for a float default was accepted
    silently (#1354). A number, and a numeric string, still pass."""
    definition = {"variables": {"comma_seconds": 0.3}}

    errors = argument_errors(definition, {"comma_seconds": True})
    assert [error["path"] for error in errors] == ["arguments.comma_seconds"]
    assert "to type float" in errors[0]["message"]
    assert argument_errors(definition, {"comma_seconds": False})
    assert argument_errors(definition, {"comma_seconds": 0.5}) == []
    assert argument_errors(definition, {"comma_seconds": "0.5"}) == []


class TestResolveVariableValues:
    """A list-valued variable's entries may name other variables - a shot
    entry says "from_file": "variable:character_a_voice" and one variable
    sets the voice in every shot it speaks in."""

    def test_a_reference_inside_a_list_value_is_replaced(self):
        variables = {
            "voice": "cast/priya.wav",
            "shots": [{"name": "a", "references": [{"from_file": "variable:voice"}]}],
        }
        resolved = resolve_variable_values(variables)
        assert resolved["shots"][0]["references"][0]["from_file"] == "cast/priya.wav"

    def test_a_reference_inside_a_dict_value_is_replaced(self):
        variables = {"n": 124, "shape": {"num_frames": "variable:n"}}
        assert resolve_variable_values(variables)["shape"] == {"num_frames": 124}

    def test_a_null_variable_resolves_to_null(self):
        variables = {
            "voice": None,
            "shots": [{"references": [{"from_file": "variable:voice"}]}],
        }
        resolved = resolve_variable_values(variables)
        assert resolved["shots"][0]["references"][0]["from_file"] is None

    def test_a_scalar_value_that_looks_like_a_reference_is_left_alone(self):
        variables = {"x": "variable:y", "y": 1}
        assert resolve_variable_values(variables)["x"] == "variable:y"

    def test_a_chain_resolves_through_a_referenced_list(self):
        variables = {
            "voice": "a.wav",
            "refs": [{"from_file": "variable:voice"}],
            "shots": [{"references": "variable:refs"}],
        }
        resolved = resolve_variable_values(variables)
        assert resolved["shots"][0]["references"] == [{"from_file": "a.wav"}]

    def test_the_input_is_not_mutated(self):
        variables = {"voice": "a.wav", "shots": [{"from_file": "variable:voice"}]}
        before = copy.deepcopy(variables)
        resolve_variable_values(variables)
        assert variables == before

    def test_an_undeclared_name_is_the_usual_error(self):
        with pytest.raises(VariableNotFoundError, match="nope"):
            resolve_variable_values({"shots": [{"x": "variable:nope"}]})

    def test_a_cycle_is_an_error_that_names_the_loop(self):
        variables = {"a": [{"x": "variable:b"}], "b": [{"y": "variable:a"}]}
        with pytest.raises(ValueError, match="a -> b -> a"):
            resolve_variable_values(variables)

    def test_a_self_reference_is_a_cycle(self):
        with pytest.raises(ValueError, match="a -> a"):
            resolve_variable_values({"a": [{"x": "variable:a"}]})


class TestUndeclaredReferencesInsideVariableValues:
    def test_a_reference_inside_a_list_value_is_found_with_its_path(self):
        definition = {
            "variables": {
                "shots": [{"references": [{}, {"from_file": "variable:nope"}]}]
            },
            "steps": [],
        }
        assert undeclared_variable_references(definition) == [
            ("variables.shots[0].references[1].from_file", "nope")
        ]

    def test_a_declared_reference_inside_a_value_is_not_reported(self):
        definition = {
            "variables": {"voice": None, "shots": [{"from_file": "variable:voice"}]},
            "steps": [],
        }
        assert undeclared_variable_references(definition) == []

    def test_a_scalar_value_beginning_with_the_prefix_is_not_a_reference(self):
        definition = {"variables": {"x": "variable:nope"}, "steps": []}
        assert undeclared_variable_references(definition) == []


def test_escaped_string_survives_set_variables_1228():
    """A braced *_dtype value keeps its escape marker through a composed
    child's variables, so the child's realize pass leaves it a string."""
    from dw.arguments import EscapedString, realize_args
    from dw.variables import set_variables

    parent = {"step": {"weights_dtype": "{int8}"}}
    realize_args(parent, None)
    value = parent["step"]["weights_dtype"]
    assert isinstance(value, EscapedString)

    variables = {"weights_dtype": "{nf4}"}
    set_variables({"weights_dtype": value}, variables)
    assert isinstance(variables["weights_dtype"], EscapedString)

    step = {"weights_dtype": variables["weights_dtype"]}
    realize_args(step, None)
    assert step["weights_dtype"] == "int8"


ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize(
    "value, expected", [(False, False), (True, True), ("false", False)]
)
def test_a_check_object_variable_takes_true_or_false(value, expected):
    """narrated-take's `check` defaults to an object, and `chain.check` takes a
    bool: false turns it off instead of failing dict(False) (#2142)."""
    path = ROOT / "workflows/templates/minimax/narrated-take.json"
    definition = json.loads(path.read_text())
    assert argument_errors(definition, {"check": value}) == []
    variables = copy.deepcopy(definition["variables"])
    set_variables({"check": value}, variables)
    assert variables["check"] is expected
    assert bool(segment_check(variables["check"])) is expected


@pytest.mark.parametrize("module", ["dw.validation", "dw.workflow"])
def test_the_entry_points_register_the_check_switch(module):
    """`variables` cannot import the rule (it closes a cycle), so whatever
    validates or runs a workflow has to have registered it (#2142)."""
    code = (
        f"import {module}\n"
        "from dw.variables import argument_errors\n"
        "definition = {'variables': {'check': {'jump_ratio_max': 6.5}}}\n"
        "assert argument_errors(definition, {'check': False}) == []\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_an_object_variable_that_is_not_a_check_still_refuses_a_bool():
    errors = argument_errors(
        {"variables": {"media": {"location": "asset:a.png"}}}, {"media": False}
    )
    assert [error["path"] for error in errors] == ["arguments.media"]


@pytest.mark.parametrize("value", [0, 1.5, [1]])
def test_a_wrong_value_for_a_check_variable_names_what_it_takes(value):
    """Not dict(0)'s "'int' object is not iterable" (#2188)."""
    path = ROOT / "workflows/templates/minimax/narrated-take.json"
    definition = json.loads(path.read_text())
    (error,) = argument_errors(definition, {"check": value})
    assert error["path"] == "arguments.check"
    assert "takes an object, true, false or null" in error["message"]
    assert "iterable" not in error["message"]


@pytest.mark.parametrize(
    "default, takes",
    [
        ({"location": "asset:a.png"}, "takes an object, a string"),
        (["a"], "takes a list, a comma-separated string or null"),
    ],
)
def test_a_wrong_value_for_a_container_variable_names_what_it_takes(default, takes):
    (error,) = argument_errors({"variables": {"media": default}}, {"media": 0})
    assert takes in error["message"]
    assert "iterable" not in error["message"]
