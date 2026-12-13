"""#1947 (feature #1946 stage A): the Ref2VA motion-transfer probe's three arms.

One workflow, `bench/workflows/motion-transfer.json`; the arms differ only in
the `motion` video reference and the `prompt`. A1 passes the openpose skeleton
clip, A2 the performer footage, A3 (control) `motion: null`, which drops the
video reference and leaves the cast still alone. The prompts are pinned here
and must appear verbatim in the record, which wrote them before any arm ran.
"""

import copy
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / "bench" / "workflows" / "motion-transfer.json"
RECORD = ROOT / "bench" / "records" / "motion-transfer-ref2va.md"
VIDEO_REF = "diffusers.modular_pipelines.minimax_h3.MiniMaxH3VideoReference"
IMAGE_REF = "diffusers.modular_pipelines.minimax_h3.MiniMaxH3ImageReference"
SKELETON = "asset:bench/1946/performer-pose.mp4"
FOOTAGE = "asset:bench/1946/performer.mp4"

A1_PROMPT = (
    "subject_definitions:\n"
    "<Picture 1> is Mara Kade, a woman shown in full body, head to feet: dark hair in a single braid, a white hard hat with a head lamp, an orange hi-vis work jacket with silver reflective stripes and a radio on the chest, tan work gloves, navy cargo trousers and black work boots.\n"
    "<Video 1> is a motion reference: a stick-figure pose skeleton of one person, drawn in coloured lines on a black background. It carries movement only.\n"
    "\n"
    "detailed_description:\n"
    "The target video is in realistic photographic style. [Shot 1]\n"
    "CHANGE: <Picture 1> (Mara Kade) performs the movement shown in <Video 1>, beat for beat: every pose of the skeleton in <Video 1> is her pose at the same moment, with the same limb positions, the same timing and the same place in frame. She stands in the centre of the frame, her whole body visible head to feet, on the wet concrete walkway along the top of a dam at overcast midday, a waist-high yellow steel railing behind her and grey water and forested hills beyond it. A static, locked-off wide shot: the camera does not move, pan or zoom.\n"
    "PRESERVE: Mara is exactly the woman in <Picture 1>, with the same face, braid, hard hat, orange hi-vis jacket, gloves, trousers and boots, in every frame. Do not show the skeleton: no coloured lines, no stick figure, no joints drawn on her body and no black background. She is a real woman in a real place.\n"
    "Consistency: one continuous shot with no cut or flicker; her identity and clothing are identical in every frame.\n"
    "\n"
    "overall_soundscape:\n"
    "Wind over the dam, distant rushing water, the scuff of boots on wet concrete at each move.\n"
    "\n"
    "non_diegetic_music:\n"
    "A steady upbeat electronic beat at about 120 BPM, a kick drum on every beat."
)

A2_PROMPT = (
    "subject_definitions:\n"
    "<Picture 1> is Mara Kade, a woman shown in full body, head to feet: dark hair in a single braid, a white hard hat with a head lamp, an orange hi-vis work jacket with silver reflective stripes and a radio on the chest, tan work gloves, navy cargo trousers and black work boots.\n"
    "<Video 1> is a motion reference: footage of a different person, a bald bearded man in a yellow T-shirt and black shorts, dancing in front of a teal studio backdrop. It carries movement only.\n"
    "\n"
    "detailed_description:\n"
    "The target video is in realistic photographic style. [Shot 1]\n"
    "CHANGE: <Picture 1> (Mara Kade) performs the movement shown in <Video 1>, beat for beat: every pose of the man in <Video 1> is her pose at the same moment, with the same limb positions, the same timing and the same place in frame. She stands in the centre of the frame, her whole body visible head to feet, on the wet concrete walkway along the top of a dam at overcast midday, a waist-high yellow steel railing behind her and grey water and forested hills beyond it. A static, locked-off wide shot: the camera does not move, pan or zoom.\n"
    "PRESERVE: Mara is exactly the woman in <Picture 1>, with the same face, braid, hard hat, orange hi-vis jacket, gloves, trousers and boots, in every frame. Her appearance comes only from <Picture 1>: nothing of the man in <Video 1> appears, not his face, his bald head, his beard, his yellow T-shirt, his shorts or his sneakers, and nothing of the teal studio backdrop.\n"
    "Consistency: one continuous shot with no cut or flicker; her identity and clothing are identical in every frame.\n"
    "\n"
    "overall_soundscape:\n"
    "Wind over the dam, distant rushing water, the scuff of boots on wet concrete at each move.\n"
    "\n"
    "non_diegetic_music:\n"
    "A steady upbeat electronic beat at about 120 BPM, a kick drum on every beat."
)

A3_PROMPT = (
    "subject_definitions:\n"
    "<Picture 1> is Mara Kade, a woman shown in full body, head to feet: dark hair in a single braid, a white hard hat with a head lamp, an orange hi-vis work jacket with silver reflective stripes and a radio on the chest, tan work gloves, navy cargo trousers and black work boots.\n"
    "\n"
    "detailed_description:\n"
    "The target video is in realistic photographic style. [Shot 1]\n"
    "CHANGE: <Picture 1> (Mara Kade) performs a simple dance routine with four clear, separate moves, one about every second, each held for a beat before the next: first she throws both arms straight up above her head; then she drops her arms and turns her whole body to face right in profile; then she turns back to face the camera and takes one big step to the left of frame with her arms out wide at shoulder height; then she crouches down low with her hands on her knees, and finally springs back up to standing with her arms at her sides. She stands in the centre of the frame, her whole body visible head to feet, on the wet concrete walkway along the top of a dam at overcast midday, a waist-high yellow steel railing behind her and grey water and forested hills beyond it. A static, locked-off wide shot: the camera does not move, pan or zoom.\n"
    "PRESERVE: Mara is exactly the woman in <Picture 1>, with the same face, braid, hard hat, orange hi-vis jacket, gloves, trousers and boots, in every frame.\n"
    "Consistency: one continuous shot with no cut or flicker; her identity and clothing are identical in every frame.\n"
    "\n"
    "overall_soundscape:\n"
    "Wind over the dam, distant rushing water, the scuff of boots on wet concrete at each move.\n"
    "\n"
    "non_diegetic_music:\n"
    "A steady upbeat electronic beat at about 120 BPM, a kick drum on every beat."
)

ARMS = {
    "A1": {"prompt": A1_PROMPT, "motion": SKELETON},
    "A2": {"prompt": A2_PROMPT, "motion": FOOTAGE},
    "A3": {"prompt": A3_PROMPT, "motion": None},
}


def _load():
    return json.loads(WORKFLOW.read_text(encoding="utf-8"))


def _bound(definition, arguments):
    """The definition with an arm's arguments written over its variable defaults."""
    bound = copy.deepcopy(definition)
    bound["variables"].update(arguments)
    return bound


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_every_arm_validates_with_its_arguments(arm):
    from dw.workflow import Workflow

    definition = _bound(_load(), ARMS[arm])
    assert Workflow(definition, None, str(WORKFLOW)).validation_errors({}) == []


def test_one_image_reference_and_one_motion_video_reference_without_audio():
    definition = _load()
    (step,) = definition["steps"]
    pipeline = step["pipeline"]
    assert pipeline["from_pretrained_arguments"]["workflow"] == "ref2va"
    arguments = pipeline["arguments"]
    image, video = arguments["references"]
    assert image == {"reference_type": IMAGE_REF, "from_file": "variable:subject"}
    assert video == {
        "reference_type": VIDEO_REF,
        "from_file": "variable:motion",
        "fps": 24,
        "audio": None,
    }
    assert "guides" not in arguments and "source_video" not in arguments
    variables = definition["variables"]
    assert variables["subject"] == "asset:cast/mara-body.png"
    assert variables["seed"] == 1946
    assert definition["seed"] == "variable:seed"
    assert (variables["num_frames"], variables["width"], variables["height"]) == (
        124,
        960,
        544,
    )
    assert variables["num_inference_steps"] == 9
    assert variables["weights_dtype"] == "{int4}"
    assert (
        variables["lora_weight_name"]
        == "minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors"
    )


def test_the_workflow_defaults_are_arm_a1():
    variables = _load()["variables"]
    assert variables["prompt"] == A1_PROMPT
    assert variables["motion"] == SKELETON


def test_a1_and_a2_differ_only_in_the_video_reference_and_the_prompt():
    definition = _load()
    a1, a2 = _bound(definition, ARMS["A1"]), _bound(definition, ARMS["A2"])
    differing = {
        name
        for name in a1["variables"]
        if a1["variables"][name] != a2["variables"][name]
    }
    assert differing == {"prompt", "motion"}
    for bound in (a1, a2):
        bound["variables"].pop("prompt")
        bound["variables"].pop("motion")
    assert a1 == a2


def test_a3_names_no_video_reference_and_the_others_do():
    assert ARMS["A3"]["motion"] is None
    assert "<Video 1>" not in A3_PROMPT
    for arm in ("A1", "A2"):
        assert ARMS[arm]["prompt"].count("<Video 1>") >= 2


def test_the_prompts_carry_their_arm_s_instructions():
    for prompt in (A1_PROMPT, A2_PROMPT, A3_PROMPT):
        assert "CHANGE:" in prompt and "PRESERVE:" in prompt
        assert prompt.startswith("subject_definitions:\n<Picture 1> is Mara Kade")
    assert "Do not show the skeleton" in A1_PROMPT
    assert "no black background" in A1_PROMPT
    assert "Her appearance comes only from <Picture 1>" in A2_PROMPT
    assert "teal studio backdrop" in A2_PROMPT


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_the_record_holds_each_prompt_verbatim(arm):
    record = RECORD.read_text(encoding="utf-8")
    assert "```text\n" + ARMS[arm]["prompt"] + "\n```" in record
