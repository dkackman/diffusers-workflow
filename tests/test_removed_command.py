"""`zoe_depth` was removed (#2201): every place that refuses it names `zoe`."""

import pytest

from dw.introspection import describe_task, task_signature_errors
from dw.tasks.image_utils import available_processors
from dw.tasks.task import Task

HINT = "'zoe_depth' was removed: use 'zoe' instead."


def test_the_replacement_is_a_processor_and_the_removed_one_is_not():
    assert "zoe" in available_processors()
    assert "zoe_depth" not in available_processors()


def test_validate_names_the_replacement():
    errors = task_signature_errors(
        {
            "steps": [
                {
                    "name": "depth",
                    "task": {
                        "command": "zoe_depth",
                        "arguments": {"image": "https://example.com/a.png"},
                    },
                }
            ]
        }
    )
    assert len(errors) == 1
    assert errors[0]["path"].endswith("command")
    assert HINT in errors[0]["message"]


def test_a_run_names_the_replacement():
    with pytest.raises(ValueError, match=HINT):
        Task({"command": "zoe_depth", "arguments": {}}, "cpu").run({})


def test_get_task_names_the_replacement():
    with pytest.raises(ValueError, match=HINT):
        describe_task("zoe_depth")
