"""templates/minimax/narrated-take: a guide chain matched to and holding a
retimed narration, whose per-segment prompts and lines come from a
`narration_lines` step. Validates as a probe (`stop_after`) with its
required variables given, refuses them by name when they are missing, and
plans its length from the narration rather than a segment count."""

import copy
import json
from pathlib import Path

import pytest

from dw.plan import build_plan
from dw.server.observed_cost import observed_for
from dw.validation import workflow_errors
from dw.workflow import workflow_from_definition
from tests.test_observed_cost import MINUTE, run

TEMPLATE = (
    Path(__file__).resolve().parent.parent
    / "workflows/templates/minimax/narrated-take.json"
)
REQUIRED = ("image", "narration", "script", "scene", "speaker")
ARGUMENTS = {
    "image": "asset:speaker.png",
    "narration": "asset:narration-retimed.wav",
    "script": "We the People of the United States, in Order to form a more perfect Union.",
    "scene": "a medium close-up of a woman in a charcoal overcoat on a gravel path.",
    "speaker": "a woman in her sixties with a low, warm alto voice",
    "stop_after": 12,
}


def load():
    return json.loads(TEMPLATE.read_text())


def steps_by_name(definition):
    return {step["name"]: step for step in definition["steps"]}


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

    def make(arguments, **overrides):
        candidate = workflow_from_definition(
            load(), str(tmp_path / "outputs"), str(tmp_path), str(tmp_path)
        )
        kwargs = dict(device="cuda", lookup_sizes=False) | overrides
        return build_plan(candidate, copy.deepcopy(arguments), **kwargs)

    return make


def _errors(tmp_path, arguments):
    workflow = workflow_from_definition(load(), str(tmp_path))
    return workflow_errors(workflow, arguments)


def test_validates_with_a_probe(tmp_path, plan):
    assert _errors(tmp_path, ARGUMENTS) == []

    # The chain's length is the narration's: no count or duration is asked
    # for, the track is matched and held, and the segment prompts are the
    # narration_lines step's
    steps = steps_by_name(load())
    chain = steps["take"]["pipeline"]["chain"]
    assert chain["match_audio"] is True
    assert "segments" not in chain and "duration_seconds" not in chain
    assert steps["take"]["pipeline"]["arguments"]["hold_audio"] == "variable:narration"
    assert chain["prompts"] == "previous_result:lines.prompts"
    # No chain 'lines': only the words check reads it, and a held chain has
    # none, so naming it drew the nothing-reads-'lines' warning on every validate
    assert "lines" not in chain
    lines = steps["lines"]["task"]
    assert lines["command"] == "narration_lines"
    assert lines["arguments"]["audio"] == "variable:narration"

    # ...and the plan says so: a probe of 12 segments, priced per segment,
    # whose full length comes from the track. The history is one full take
    # of 10 segments in 40 minutes, so 4 minutes a segment
    take = [
        {
            "step": "take",
            "shots": [
                {"name": f"segment {i}", "planned_segments": 10} for i in range(10)
            ],
        }
    ]
    rows = [run(40 * MINUTE, manifest=take)]

    def history(arguments):
        return observed_for(
            load(), rows, device="cuda", device_name="RTX 3090", arguments=arguments
        )

    assert history({})["cold_minutes"] == 4.0
    assert history({})["per_segment"] is True

    answer = plan(ARGUMENTS, observed=history)
    assert answer["steps"] == 2
    scaled = answer["estimate"]["scaled"]
    assert "from the observed 4 min" in scaled
    assert "probe: 12 segment(s) at the per-segment figure" in scaled
    assert "comes from the track" in scaled
    # segment 1 unchecked (the track is held), 11 checked with 1 re-roll:
    # 1 + 11 x 2 = 23 renders of the 4-minute segment, not of the 40-minute take
    assert "23 renders" in scaled
    assert answer["estimate"]["minutes"] == pytest.approx(92.0)

    # the full take, whose count only the track knows, is one segment's figure
    full = plan({**ARGUMENTS, "stop_after": None}, observed=history)
    assert full["estimate"]["minutes"] == pytest.approx(4.0)
    assert "per segment; the track sets the count" in full["estimate"]["scaled"]


@pytest.mark.parametrize("missing", REQUIRED)
def test_required_variables_are_refused_when_missing(tmp_path, missing):
    arguments = {k: v for k, v in ARGUMENTS.items() if k != missing}
    messages = [str(e.get("message")) for e in _errors(tmp_path, arguments)]
    assert any(f"'{missing}' is required" in m for m in messages), messages


def test_the_template_checks_the_document_without_its_required_values(tmp_path):
    """Checked as a file (no arguments), the required nulls are not judged -
    the held narration is not reported missing a second time."""
    workflow = workflow_from_definition(load(), str(tmp_path))
    assert workflow_errors(workflow) == []


def test_the_check_holds_no_words_or_lip_sync_measure():
    check = load()["variables"]["check"]
    assert check["words_similarity_min"] is None
    assert check["face_drop_max"] is None
    assert "lip_sync_min" not in check


def test_the_default_prompt_template_has_no_cue_or_breath():
    template = load()["variables"]["prompt_template"]
    for placeholder in ("{scene}", "{speaker}", "{line}", "{soundscape}"):
        assert placeholder in template
    lowered = template.lower()
    assert "breath" not in lowered
    assert "first second" not in lowered
    assert "silent walking" not in lowered
    assert "non_diegetic_music: N/A" in template


def test_the_template_declares_no_cost_yet():
    assert "cost" not in load()


def test_a_held_track_that_is_not_required_is_still_missing(tmp_path):
    """The required-null exemption is the constraint's, not the null's: drop
    the `required` rule and the matched chain's missing track is reported."""
    definition = load()
    del definition["variable_constraints"]["narration"]
    workflow = workflow_from_definition(definition, str(tmp_path))
    messages = [str(e.get("message")) for e in workflow_errors(workflow)]
    assert any("match_audio chain needs a 'hold_audio'" in m for m in messages)


# #1814 S3 (#1886): the default 'dialogue' shot anchors at contrast 0.7, for
# 30 s or less between resets; the three-key off-switch turns it off

ANCHOR_KEYS = ("anchor", "anchor_strength", "anchor_mode")
OFF = {"anchor": "none", "anchor_strength": None, "anchor_mode": None}


def _chain(tmp_path, arguments):
    workflow = workflow_from_definition(load(), str(tmp_path))
    expanded = workflow.expanded_definition(copy.deepcopy(arguments))
    return steps_by_name(expanded)["take"]["pipeline"]["chain"]


def test_the_shot_presets_carry_the_anchor_on_dialogue_only():
    presets = load()["presets"]["shot"]
    assert presets["dialogue"] == {
        "continuity": "guide",
        "anchor": "segment_1",
        "anchor_strength": 0.7,
        "anchor_mode": "contrast",
    }
    assert presets["standing"] == {
        "continuity": "guide",
        "keystone": "segment_1",
        "keystone_slot": "last",
    }
    assert presets["walk_keyframed"] == presets["standing"]
    definition = load()
    assert {k: definition["variables"][k] for k in ANCHOR_KEYS} == OFF
    chain = steps_by_name(definition)["take"]["pipeline"]["chain"]
    for key in ANCHOR_KEYS:
        assert chain[key] == f"variable:{key}"
    assert "anchor" in definition["cost_drivers"]


@pytest.mark.parametrize("shot", [None, "dialogue"])
def test_dialogue_resolves_to_the_contrast_anchor(tmp_path, shot):
    arguments = dict(ARGUMENTS) | ({"shot": shot} if shot else {})
    chain = _chain(tmp_path, arguments)
    assert (chain["anchor"], chain["anchor_strength"], chain["anchor_mode"]) == (
        "segment_1",
        0.7,
        "contrast",
    )
    assert chain["continuity"] == "guide"
    assert _errors(tmp_path, arguments) == []


@pytest.mark.parametrize("shot", ["standing", "walk_keyframed"])
def test_the_keystone_shots_carry_no_anchor(tmp_path, shot):
    chain = _chain(tmp_path, ARGUMENTS | {"shot": shot})
    assert chain["anchor"] == "none"
    assert chain.get("anchor_strength") is None and chain.get("anchor_mode") is None


def test_the_three_key_off_switch_validates_clean(tmp_path):
    arguments = ARGUMENTS | OFF
    assert _errors(tmp_path, arguments) == []
    chain = _chain(tmp_path, arguments)
    assert chain["anchor"] == "none"
    assert chain.get("anchor_strength") is None and chain.get("anchor_mode") is None


def test_anchor_none_alone_is_refused_naming_the_strength(tmp_path):
    messages = [
        str(e.get("message")) for e in _errors(tmp_path, ARGUMENTS | {"anchor": "none"})
    ]
    assert any("anchor_strength" in m for m in messages), messages


def test_a_mode_on_standing_is_refused_naming_the_anchor(tmp_path):
    messages = [
        str(e.get("message"))
        for e in _errors(
            tmp_path, ARGUMENTS | {"shot": "standing", "anchor_mode": "contrast"}
        )
    ]
    assert any("anchor_mode needs anchor 'segment_1'" in m for m in messages), messages


def test_a_passed_variable_beats_the_dialogue_preset(tmp_path):
    chain = _chain(tmp_path, ARGUMENTS | {"anchor_mode": "full"})
    assert (chain["anchor"], chain["anchor_mode"]) == ("segment_1", "full")
    assert chain["anchor_strength"] == 0.7


def test_the_description_states_the_anchor_its_span_and_its_off_switch():
    description = load()["description"]
    for phrase in (
        "anchor 'segment_1', anchor_mode 'contrast', anchor_strength 0.7",
        "30 s or less between resets",
        "grid-like distortion",
        "drains colour saturation",
        "anchor 'none', anchor_strength null and anchor_mode null",
        "'shot' 'standing'",
        "resume it with 'shot' 'dialogue_unanchored'",
    ):
        assert phrase in description, phrase


# #1899: the unanchored dialogue take is a `shot` of its own, so one plain
# string (all `python -m dw.run` can send) turns the anchor off


def test_dialogue_unanchored_is_dialogue_without_the_anchor(tmp_path):
    presets = load()["presets"]["shot"]
    assert presets["dialogue_unanchored"] == {
        "continuity": "guide",
        "anchor": "none",
        "anchor_strength": None,
        "anchor_mode": None,
    }
    # the string is all the CLI sends: no null rides with it
    arguments = ARGUMENTS | {"shot": "dialogue_unanchored"}
    assert _errors(tmp_path, arguments) == []
    chain = _chain(tmp_path, arguments)
    assert chain["continuity"] == "guide"
    assert chain["anchor"] == "none"
    assert chain.get("anchor_strength") is None and chain.get("anchor_mode") is None
    assert chain["keystone"] == "none"
    # ...and it is the three-key form's equal
    assert chain == _chain(tmp_path, ARGUMENTS | OFF)


def test_the_description_names_the_unanchored_shot_as_the_off_switch():
    description = load()["description"]
    for phrase in (
        "'shot' has four presets",
        "To turn it off use 'shot' 'dialogue_unanchored'",
        "The same in JSON is all three of anchor 'none'",
        "the two nulls without 'none' leave the preset's anchor 'segment_1' on",
    ):
        assert phrase in description, phrase


# #1899: the catalog description and the workflow guide agree with the
# long-form skill (#1897): no shot is offered past about 30 s, and the 85 s
# stays as a measurement only

GUIDE = TEMPLATE.parents[3] / "docs" / "WORKFLOW_GUIDE.md"


def _narrated_guide_section():
    text = GUIDE.read_text(encoding="utf-8")
    section = text[text.index("### A narrated long take") :]
    return " ".join(section[: section.index("\n## ")].split())


@pytest.mark.parametrize(
    "text", [lambda: load()["description"], _narrated_guide_section]
)
def test_standing_is_not_offered_past_30_s(text):
    text = text()
    for stale in ("up to 12", "holds face and backdrop to about 85 s"):
        assert stale not in text, stale
    for phrase in ("4 segments or fewer", "a measurement, not a take length to offer"):
        assert phrase in text, phrase


def test_the_guide_describes_the_dialogue_anchor_default():
    section = _narrated_guide_section()
    assert "Good for a take of about 30 s." not in section
    for phrase in (
        "`anchor_mode: contrast`",
        "`anchor_strength` 0.7",
        "30 s or less between resets",
        "`shot: dialogue_unanchored`",
    ):
        assert phrase in section, phrase


def test_guide_and_skill_size_a_standing_passage_alike():
    """#2151: the guide once sized a 'standing' passage at about 175 words
    (85 s) against the skill's 60 words (30 s), and told the reader to sum
    estimates this template does not have."""
    guide = _narrated_guide_section()
    skill = TEMPLATE.parents[3] / "plugins" / "dw" / "skills" / "long-form"
    repair = " ".join((skill / "references" / "run-and-repair.md").read_text().split())
    for text in (guide, repair):
        assert "about 60 words (about 30 s) for either preset" in text
        assert "175 words" not in text
        assert "2.6 GPU-minutes" in text
        assert "gives this template no estimate" in text
