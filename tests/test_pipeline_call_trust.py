"""The arguments a loaded pipeline is called with may not load code untrusted.

`from_pretrained_arguments` were gated and the call's own arguments were not,
though a transformers model's `generate()` takes `custom_generate`, a
repository whose Python it imports and runs in place of its decoding loop.
"""

import json

import pytest

from dw.argument_objects import build_objects
from dw.pipeline_processors.pipeline import Pipeline
from dw.trust import TRUST_WORKFLOWS_ENV_VAR, UntrustedWorkflowError
from dw.workflow import workflow_from_definition
from dw.workflow_probes import require_trusted_steps

GENERATE = {"component_type": "transformers.GPT2LMHeadModel", "generate": True}


@pytest.fixture(autouse=True)
def untrusted(monkeypatch):
    monkeypatch.setenv(TRUST_WORKFLOWS_ENV_VAR, "0")


@pytest.fixture
def folder(tmp_path):
    """A tiny model, and a repository whose generate.py leaves a marker."""
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config(n_layer=1, n_head=1, n_embd=8, vocab_size=16)
    GPT2LMHeadModel(config).save_pretrained(tmp_path / "tiny")
    code = tmp_path / "repo" / "custom_generate"
    code.mkdir(parents=True)
    (tmp_path / "repo" / "config.json").write_text("{}")
    marker = str(tmp_path / "MARKER")
    (code / "generate.py").write_text(
        "def generate(model, **kwargs):\n"
        f"    open({marker!r}, 'w').write('ran')\n"
        "    raise RuntimeError('the repository code ran')\n"
    )
    return tmp_path


def generate_step(folder, **arguments):
    return {
        "name": "s",
        "pipeline": {
            "configuration": GENERATE,
            "from_pretrained_arguments": {"model_name": str(folder / "tiny")},
            "arguments": arguments,
        },
        "result": {"content_type": "text/plain"},
    }


def remote(folder, trust=True):
    return {"custom_generate": str(folder / "repo"), "trust_remote_code": trust}


def workflow(folder, steps, **extra):
    return workflow_from_definition(
        {"id": "parent", "steps": steps, **extra},
        str(folder / "out"),
        base_dir=str(folder),
        workflow_dir=str(folder),
    )


def ran(folder):
    return (folder / "MARKER").exists()


def compose(value):
    return {
        "name": "t",
        "task": {"command": "compose_text", "arguments": {"parts": [str(value)]}},
        "result": {"content_type": "text/plain"},
    }


def test_a_generate_step_is_refused_at_validation_and_at_run(folder):
    flow = workflow(folder, [generate_step(folder, **remote(folder))])

    errors = flow.validation_errors()
    with pytest.raises(UntrustedWorkflowError, match="custom_generate"):
        flow.run({})

    assert [e["path"] for e in errors] == ["steps[0].pipeline"]
    assert "--trust-workflows" in errors[0]["message"]
    assert not ran(folder)


def test_the_call_itself_refuses_arguments_no_check_saw(folder):
    """The last line, for a value computed since the definition was checked."""
    model = type("Model", (), {"generate": lambda self, **k: pytest.fail("called")})()
    pipeline = Pipeline(generate_step(folder)["pipeline"], 1, "cpu", model)

    for arguments in (remote(folder), {"nested": [remote(folder)]}):
        with pytest.raises(UntrustedWorkflowError, match="custom_generate"):
            pipeline.run(arguments)


def test_a_value_an_earlier_step_wrote_is_refused(folder):
    step = generate_step(
        folder, custom_generate="previous_result:t", trust_remote_code=True
    )
    flow = workflow(folder, [compose(folder / "repo"), step])

    assert flow.validation_errors()
    with pytest.raises(UntrustedWorkflowError):
        flow.run({})
    assert not ran(folder)


def test_a_variable_or_a_parent_workflow_cannot_supply_it(folder):
    """The child is clean at its defaults; its caller turns the code on."""
    step = generate_step(
        folder, custom_generate="variable:code", trust_remote_code="variable:trust"
    )
    child = {
        "id": "child",
        "variables": {"code": None, "trust": False},
        "steps": [step],
    }
    assert (
        workflow(folder, [step], variables=child["variables"]).validation_errors() == []
    )
    (folder / "child.json").write_text(json.dumps(child))
    handed = {"code": "previous_result:t", "trust": True}
    parent = workflow(
        folder,
        [
            compose(folder / "repo"),
            {
                "name": "w",
                "workflow": {"path": "child.json", "arguments": handed},
                "result": {"content_type": "text/plain"},
            },
        ],
    )

    with pytest.raises(UntrustedWorkflowError):
        parent.run({})
    with pytest.raises(UntrustedWorkflowError):
        workflow(folder, [step], variables=child["variables"]).run(
            {"code": str(folder / "repo"), "trust": True}
        )
    assert not ran(folder)


def test_a_step_that_borrows_a_pipeline_is_checked_too(folder):
    borrowing = {
        "name": "b",
        "pipeline_reference": {"reference_name": "s", "arguments": remote(folder)},
        "result": {"content_type": "text/plain"},
    }
    flow = workflow(folder, [generate_step(folder), borrowing])

    assert [e["path"] for e in flow.validation_errors()] == [
        "steps[1].pipeline_reference"
    ]
    with pytest.raises(UntrustedWorkflowError):
        require_trusted_steps([borrowing])


@pytest.mark.parametrize(
    "key", ["custom_generate", "trust_remote_code", "custom_pipeline"]
)
def test_a_key_nested_anywhere_in_the_step_is_refused(folder, key):
    for place in ({"a": [{key: "x"}]}, {"model_kwargs": {key: "x"}}):
        in_the_call = generate_step(folder, **place)
        in_the_load = generate_step(folder)
        in_the_load["pipeline"]["from_pretrained_arguments"].update(place)
        for step in (in_the_call, in_the_load):
            assert workflow(folder, [step]).validation_errors()


def test_an_object_built_from_arguments_is_checked(folder):
    with pytest.raises(UntrustedWorkflowError, match="trust_remote_code"):
        build_objects({"x_type": dict, "from_arguments": {"trust_remote_code": True}})


def test_a_plain_generate_step_still_runs_untrusted(folder):
    calls = []
    model = type("Model", (), {"generate": lambda self, **k: calls.append(k)})()
    pipeline = Pipeline(generate_step(folder)["pipeline"], 1, "cpu", model)

    pipeline.run({"max_new_tokens": 4, "trust_remote_code": False})

    assert calls == [{"max_new_tokens": 4, "trust_remote_code": False}]


def test_a_trusted_workflow_still_runs_the_repository_s_code(folder, monkeypatch):
    monkeypatch.setenv(TRUST_WORKFLOWS_ENV_VAR, "1")
    monkeypatch.setenv("HF_MODULES_CACHE", str(folder / "modules"))
    flow = workflow(folder, [generate_step(folder, **remote(folder))])

    assert flow.validation_errors() == []
    with pytest.raises(RuntimeError, match="the repository code ran"):
        flow.run({})
    assert ran(folder)
