"""#2100 (feature #2089 stage S1): the Ref2VA reference-size probe's arms.

`bench/workflows/motion-transfer-ref-size.json` is #1946's footage arm
(`bench/workflows/motion-transfer.json` with arm A2's prompt and motion) with
the pipeline's `canvas_short_edge` block config bound to a variable. The arms
differ only in that value (768, 384, 160); the control is `motion: null` with
#1946's A3 prompt at 768. Width and height stay explicit, because without them
`canvas_short_edge` shrinks the output canvas too.
"""

import copy
import json
from pathlib import Path

import pytest

from tests.test_bench_motion_transfer import A2_PROMPT, A3_PROMPT, FOOTAGE

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / "bench" / "workflows" / "motion-transfer-ref-size.json"
BASE = ROOT / "bench" / "workflows" / "motion-transfer.json"
RECORD = ROOT / "bench" / "records" / "reference-size-ref2va.md"
SIZES = (768, 384, 160)
SEEDS = (1946, 1947)

ARMS = {
    f"{size}/{seed}": {"canvas_short_edge": size, "seed": seed}
    for size in SIZES
    for seed in SEEDS
}
ARMS.update(
    {
        f"control/{seed}": {
            "canvas_short_edge": 768,
            "seed": seed,
            "motion": None,
            "prompt": A3_PROMPT,
        }
        for seed in SEEDS
    }
)


def _load(path=WORKFLOW):
    return json.loads(path.read_text(encoding="utf-8"))


def _bound(definition, arguments):
    bound = copy.deepcopy(definition)
    bound["variables"].update(arguments)
    return bound


def _configuration(definition):
    (step,) = definition["steps"]
    return step["pipeline"]["configuration"]


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_every_arm_validates_with_its_arguments(arm):
    from dw.workflow import Workflow

    definition = _bound(_load(), ARMS[arm])
    assert Workflow(definition, None, str(WORKFLOW)).validation_errors({}) == []


def test_the_block_config_is_bound_to_the_variable_and_the_output_size_is_explicit():
    definition = _load()
    assert _configuration(definition)["configs"] == {
        "canvas_short_edge": "variable:canvas_short_edge"
    }
    variables = definition["variables"]
    assert variables["canvas_short_edge"] == 768
    assert (variables["width"], variables["height"], variables["num_frames"]) == (
        960,
        544,
        124,
    )
    arguments = definition["steps"][0]["pipeline"]["arguments"]
    assert arguments["width"] == "variable:width"
    assert arguments["height"] == "variable:height"


def test_the_defaults_are_the_footage_arm_at_768():
    variables = _load()["variables"]
    assert variables["prompt"] == A2_PROMPT
    assert variables["motion"] == FOOTAGE
    assert variables["seed"] == 1946


def test_everything_else_is_the_1946_workflow():
    probe, base = _load(), _load(BASE)
    for key in ("id", "description", "summary"):
        probe.pop(key)
        base.pop(key)
    del _configuration(probe)["configs"]
    probe["variables"].pop("canvas_short_edge")
    for name, value in (("prompt", A2_PROMPT), ("motion", FOOTAGE)):
        base["variables"][name] = value
    assert probe == base


def test_the_size_arms_differ_only_in_canvas_short_edge_and_seed():
    definition = _load()
    reference = _bound(definition, ARMS["768/1946"])
    for arm in ARMS:
        if arm.startswith("control/"):
            continue
        bound = _bound(definition, ARMS[arm])
        differing = {
            name
            for name in bound["variables"]
            if bound["variables"][name] != reference["variables"][name]
        }
        assert differing <= {"canvas_short_edge", "seed"}


def test_the_control_drops_the_video_reference_at_768():
    for seed in SEEDS:
        control = ARMS[f"control/{seed}"]
        assert control["motion"] is None
        assert control["canvas_short_edge"] == 768
        assert "<Video 1>" not in control["prompt"]


def test_the_record_states_the_trap_first():
    record = RECORD.read_text(encoding="utf-8")
    paragraphs = [
        block.strip()
        for block in record.split("\n\n")
        if block.strip() and not block.lstrip().startswith("#")
    ]
    first = paragraphs[0]
    assert "canvas_short_edge" in first
    for word in ("width", "height", "Ref2VA", "FL2VA", "T2VA", "get_block_configs"):
        assert word in first


@pytest.mark.parametrize("prompt", [A2_PROMPT, A3_PROMPT], ids=["A2", "A3"])
def test_the_record_holds_each_prompt_verbatim(prompt):
    record = RECORD.read_text(encoding="utf-8")
    assert "```text\n" + prompt + "\n```" in record
