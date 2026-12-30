"""`enabled` on a declared component (dw/component_switch.py, #2340): off is the
definition without the block, on is the block without the key, and anything
that isn't a boolean is refused rather than guessed."""

import copy
import json

import pytest

from dw import plan_downloads
from dw.component_switch import settle_component_switches
from dw.host_ram_declared import _quantized_loads
from dw.pipeline_processors.pipeline import Pipeline
from dw.plan import build_plan
from dw.server.host_ram_need import memory_key
from dw.workflow import Workflow

BLOCK = {
    "configuration": {"component_type": "FluxTransformer2DModel"},
    "quantization_config": {
        "configuration": {"config_type": "SDNQConfig"},
        "arguments": {"weights_dtype": "{int8}"},
    },
    "from_pretrained_arguments": {
        "model_name": "org/other",
        "subfolder": "transformer",
    },
}
MISSING = object()


def workflow_with(enabled=MISSING, block=True, **variables):
    pipeline = {
        "configuration": {"component_type": "FluxPipeline"},
        "from_pretrained_arguments": {"model_name": "org/base"},
        "arguments": {"prompt": "a cat"},
    }
    if block:
        pipeline["transformer"] = copy.deepcopy(BLOCK)
        if enabled is not MISSING:
            pipeline["transformer"] = {"enabled": enabled, **pipeline["transformer"]}
    definition = {
        "id": "switch",
        "steps": [
            {
                "name": "draw",
                "pipeline": pipeline,
                "result": {"content_type": "image/png"},
            }
        ],
    }
    if variables:
        definition["variables"] = variables
    return definition


def expanded(definition, arguments=None):
    return Workflow(definition, ".", "switch.json").expanded_definition(arguments or {})


def switch_errors(definition, arguments=None):
    found = Workflow(definition, ".", "switch.json").validation_errors(arguments or {})
    return [e for e in found if "enabled" in e["path"] or "enabled" in e["message"]]


OFF = [
    (workflow_with(False), {}),
    (workflow_with("variable:use", use=False), {}),
    (workflow_with("variable:use", use=True), {"use": False}),
    # what a command line passes
    (workflow_with("variable:use", use=True), {"use": "false"}),
]
ON = [
    (workflow_with(True), {}),
    (workflow_with("variable:use", use=True), {}),
    (workflow_with("variable:use", use=False), {"use": True}),
]


@pytest.mark.parametrize("definition, arguments", OFF)
def test_off_expands_to_the_definition_without_the_block(definition, arguments):
    assert (
        expanded(definition, arguments)["steps"] == workflow_with(block=False)["steps"]
    )
    assert switch_errors(definition, arguments) == []


@pytest.mark.parametrize("definition, arguments", ON)
def test_on_expands_to_the_block_without_the_key(definition, arguments):
    assert expanded(definition, arguments)["steps"] == workflow_with()["steps"]
    assert switch_errors(definition, arguments) == []


def test_the_written_definition_is_left_alone():
    definition = workflow_with("variable:use", use=False)
    before = copy.deepcopy(definition)
    expanded(definition)
    assert definition == before


@pytest.mark.parametrize(
    "definition, reader",
    [
        (d, reader)
        for d in (workflow_with(False), workflow_with("variable:use", use=False))
        for reader in ("downloads", "memory", "loads")
    ],
)
def test_off_reads_as_no_block_to_every_reader(definition, reader):
    def read(definition):
        if reader == "downloads":
            return plan_downloads._walk(expanded(definition), None, None)
        if reader == "memory":
            return memory_key(definition, {})
        return list(_quantized_loads(definition, definition.get("variables") or {}))

    without = read(workflow_with(block=False))
    assert read(definition) == without
    # and the block does change what this reader sees
    assert read(workflow_with()) != without


def test_the_two_builds_have_their_own_memory_history():
    definition = workflow_with("variable:use", use=False)
    assert memory_key(definition, {}) != memory_key(definition, {"use": True})
    assert memory_key(definition, {"use": True}) == memory_key(workflow_with(), {})


def test_the_two_builds_have_their_own_fingerprint():
    def fingerprint(arguments):
        candidate = Workflow(
            workflow_with("variable:use", use=False), ".", "switch.json"
        )
        plan = build_plan(candidate, arguments, device="cpu", lookup_sizes=False)
        return plan["fingerprint"]

    assert fingerprint({}) != fingerprint({"use": True})


def test_a_composed_childs_disabled_component_is_no_download(tmp_path):
    child = workflow_with("variable:use", use=False)
    (tmp_path / "child.json").write_text(json.dumps(child), encoding="utf-8")

    def names(**arguments):
        parent = {
            "id": "parent",
            "steps": [
                {
                    "name": "child",
                    "workflow": {"path": "child.json", "arguments": arguments},
                }
            ],
        }
        return plan_downloads._walk(parent, str(tmp_path), str(tmp_path))[0]

    assert "org/base" in names() and "org/other" not in names()
    assert "org/other" in names(use=True)


@pytest.mark.parametrize(
    "definition, arguments",
    [
        (workflow_with("variable:use", use=None), {}),
        (workflow_with("variable:use", use="yes please"), {}),
        (workflow_with("variable:use", use=1), {}),
    ],
)
def test_a_variable_holding_no_boolean_is_refused(definition, arguments):
    (error,) = switch_errors(definition, arguments)
    assert error["path"] == "steps[0].pipeline.transformer.enabled"
    assert "must be true or false" in error["message"]


@pytest.mark.parametrize("value", ["yes", "false", "", 0, 1, None, [], {}])
def test_a_literal_that_is_no_boolean_is_refused(value):
    (error,) = Workflow(workflow_with(value), ".", "switch.json").validation_errors({})
    assert error["path"] == "steps[0].pipeline.transformer.enabled"
    assert (
        "'enabled' of component 'transformer' must be true or false"
        in (error["message"])
    )
    assert error["message"].endswith(f"not {value!r}")


def test_the_loader_refuses_a_switch_nothing_settled():
    definition = workflow_with("maybe")["steps"][0]["pipeline"]
    pipeline = Pipeline(definition, 1, "cpu")
    with pytest.raises(ValueError, match="'enabled' of component 'transformer'"):
        pipeline.load_optional_component("transformer", {}, "cpu")


def test_an_enabled_key_elsewhere_is_not_a_switch():
    node = {
        "arguments": {"options": {"enabled": False}},
        "pipeline": {"enabled": False, "from_pretrained_arguments": {}},
    }
    assert settle_component_switches(node) == node
