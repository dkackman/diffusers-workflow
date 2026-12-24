"""The replace-performer templates (#1374): per-cut regional edit refusals and
the step-level item seed."""

import copy
import json
import re
from pathlib import Path

import jsonschema
import pytest
from PIL import Image

from dw.events import RunContext, activate_context, deactivate_context
from dw.validation import run_warning_check
from dw.variable_constraints import constraint_warnings
from dw.workflow import workflow_from_definition
from dw.workflow_run import prepare_definition
from tests.test_h3_mask import write_video

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "workflows" / "templates" / "minimax"
REF = "diffusers.modular_pipelines.minimax_h3.MiniMaxH3ImageReference"
GOOD = [
    {"name": "cut-1", "start_frame": 0, "num_frames": 120, "render_frames": 124},
    {"name": "cut-2", "start_frame": 120, "num_frames": 96, "render_frames": 124},
]


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    d = tmp_path_factory.mktemp("replace_performer")
    write_video(d / "src.mp4", frames=216, size=(960, 544), sample_rate=16000)
    Image.new("RGB", (64, 64)).save(d / "face.png")
    write_video(d / "mask.mp4", frames=216, size=(960, 544), value=255)
    write_video(d / "mask_small.mp4", frames=216, size=(480, 272), value=255)
    tpl = json.loads((TEMPLATES / "replace-performer.json").read_text())
    wf = workflow_from_definition(tpl, str(d), base_dir=str(d))

    def run(cuts, **kw):
        args = {
            "source_video": "src.mp4",
            "mask_video": "mask.mp4",
            "references": [{"reference_type": REF, "from_file": "face.png"}],
            "cuts": cuts,
        }
        args.update(kw)
        return wf.validation_errors(args)

    return run


def cut(**kw):
    c = {"name": "c", "start_frame": 0, "num_frames": 120, "render_frames": 124}
    c.update(kw)
    return c


def text(errors):
    return "\n".join(str(e) for e in errors)


def test_two_cuts_validate_clean(harness):
    assert harness(GOOD) == []


def test_cut_with_its_own_seed_validates_clean(harness):
    assert harness([dict(GOOD[0], seed=7), GOOD[1]]) == []


def test_cut_with_its_own_prompt_validates_clean(harness):
    assert harness([dict(GOOD[0], prompt="a close-up"), GOOD[1]]) == []


def test_a_cut_left_out_of_the_middle_validates_clean(harness):
    """A take's untouched cut is left out of `cuts`: replace_cuts keeps its
    frames, so a gap is not an error (0.21.0 review)."""
    first = cut(name="a", num_frames=60)
    last = cut(name="c", start_frame=150, num_frames=60)
    assert harness([first, last]) == []


def test_cuts_out_of_the_takes_order_refused(harness):
    errors = harness([GOOD[1], GOOD[0]])
    assert [e["path"] for e in errors] == ["steps[4].task.arguments.cuts"]
    out = text(errors)
    assert "cuts[1] ('cut-1') starts at frame 0, before cuts[0] ('cut-2')" in out
    assert "list the cuts in the take's order" in out
    assert "left out of the list" in out


def test_overlapping_cuts_refused(harness):
    errors = harness([GOOD[0], dict(GOOD[1], start_frame=100)])
    assert [e["path"] for e in errors] == ["steps[4].task.arguments.cuts"]
    out = text(errors)
    assert "cuts[1] ('cut-2') starts at frame 100, inside cuts[0] ('cut-1')" in out
    assert "Start it at frame 120 or later" in out


def test_swap_prompt_falls_back_to_the_workflow_prompt():
    """A cut's own prompt wins, else the workflow prompt (#1374, ep62)."""
    tpl = json.loads((TEMPLATES / "replace-performer.json").read_text())
    text_ = json.dumps(tpl["steps"])
    assert '{"item": "prompt", "default": "variable:prompt"}' in text_


def test_default_prompt_leaves_identity_to_the_picture(tmp_path):
    """A run without `prompt` renders the referenced person, not a person the
    template wrote into its default (#1790). Read off the expanded swap steps."""
    tpl = json.loads((TEMPLATES / "replace-performer.json").read_text())
    wf = workflow_from_definition(tpl, str(tmp_path), base_dir=str(tmp_path))
    steps = wf.expanded_definition({"cuts": GOOD})["steps"]
    prompts = [
        s["pipeline"]["arguments"]["prompt"]
        for s in steps
        if s["name"].startswith("swap@")
    ]
    assert len(prompts) == 2
    described = {"man", "woman", "his", "her", "beard", "glasses", "grey"}
    described |= {"jacket", "corduroy", "couch", "seated", "standing", "magazine"}
    for prompt in prompts:
        assert prompt.startswith("subject_definitions:")
        assert "<Subject 1> is the person in <Picture 1>" in prompt
        assert not set(re.findall(r"[a-z]+", prompt.lower())) & described
        assert "<d>" not in prompt


def test_render_frames_off_grid_refused(harness):
    out = text(harness([cut(render_frames=125)]))
    assert "arguments.cuts[0].render_frames" in out


def test_render_frames_out_of_range_refused(harness):
    out = text(harness([cut(num_frames=100, render_frames=107)]))
    assert "arguments.cuts[0].render_frames" in out


def test_render_frames_below_num_frames_refused(harness):
    out = text(harness([cut(num_frames=150, render_frames=124)]))
    assert out
    assert "render_frames" in out or "num_frames" in out


def test_empty_cuts_refused(harness):
    assert "steps[0].for_each" in text(harness([]))


def test_too_many_cuts_refused(harness):
    cuts = [cut(name=f"c{i}", num_frames=100) for i in range(33)]
    assert "steps[0].for_each" in text(harness(cuts))


def test_cut_past_source_end_refused(harness):
    out = text(harness([cut(start_frame=200)]))
    assert "source_video" in out
    assert "mask_video" in out


def test_cut_past_source_end_is_the_trim_rule(harness):
    """The static refusal asks trim's span rule, not a copy of it (#1374)."""
    from dw.tasks.trim import span_problem

    assert span_problem(200, 120, 216) in text(harness([cut(start_frame=200)]))


def test_mask_size_is_the_regional_edit_rule(harness):
    """The static refusal asks h3_mask_cells.media_problems, as _with_mask does."""
    from dw.pipeline_processors.h3_mask_cells import media_problems

    expected = media_problems("mask_video", (124, 272, 480), 960, 544)
    assert expected and expected[0] in text(harness(GOOD, mask_video="mask_small.mp4"))


def test_too_many_references_refused(harness):
    """The ref2va class's image limit, asked of reference_limits (plan v3, Q7)."""
    refs = [{"reference_type": REF, "from_file": "face.png"}] * 10
    out = text(harness(GOOD, references=refs))
    assert "at most 9" in out
    assert "got 10" in out


@pytest.mark.parametrize("count", [1, 10])
def test_bare_string_references_refused(harness, count):
    """A bare string never runs on H3 - its setup block takes only reference
    objects - so it is refused at validate, at any count, and cannot slip past
    the image limit either (#1374, C-F915)."""
    errors = harness(GOOD, references=["src.mp4"] * count)
    paths = [e["path"] for e in errors]
    assert paths and all(".pipeline.arguments.references[" in p for p in paths)
    assert len({p for p in paths}) == count
    assert "bare string" in text(errors)
    assert "MiniMaxH3ImageReference" in text(errors)


def test_description_states_the_limits():
    """get_workflow's description names the cut count, the reference limits and
    the seed fallback (plan v3)."""
    tpl = json.loads((TEMPLATES / "replace-performer.json").read_text())
    desc = tpl["description"]
    for needle in ("1 to 32 cuts", "9 images", "12 files", "workflow `seed`"):
        assert needle in desc


@pytest.mark.parametrize("rel", ["SKILL.md", "references/regional-edit.md"])
def test_skill_states_the_limits(rel):
    """Both skill files state the route's limits (plan v3, C-F891)."""
    body = (ROOT / "plugins/dw/skills/minimax-h3" / rel).read_text()
    for needle in (
        "32 cuts",
        "17n+5",
        "124-345",
        "9 images",
        "12 files",
        "workflow `seed`",
    ):
        assert needle in body, needle


def test_mask_of_another_size_refused(harness):
    out = text(harness(GOOD, mask_video="mask_small.mp4"))
    assert "mask_video" in out
    assert "480x272" in out
    assert "960x544" in out


@pytest.fixture(scope="module")
def step_seed_schema():
    schema = json.loads((ROOT / "dw" / "workflow_schema.json").read_text())
    return schema["$defs"]["step"]["properties"]["seed"]


@pytest.mark.parametrize(
    "value",
    [
        3,
        "variable:x",
        "item:seed",
        {"item": "seed", "default": "variable:seed"},
        {"item": "seed", "default": 7},
    ],
)
def test_step_seed_accepts(step_seed_schema, value):
    jsonschema.validate(value, step_seed_schema)


@pytest.mark.parametrize("value", [{"default": 1}, {"item": "seed", "extra": 1}])
def test_step_seed_rejects(step_seed_schema, value):
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(value, step_seed_schema)


def _steps(**trim):
    return [
        {
            "name": "trim",
            "task": {"command": "trim_video", "arguments": trim},
        }
    ]


def test_trimmed_frames_takes_pad_to():
    from dw.hold_audio import _trimmed_frames

    ref = "previous_result:trim"
    assert _trimmed_frames(_steps(num_frames=100, pad_to=124), ref) == 124
    assert _trimmed_frames(_steps(num_frames=150, pad_to=124), ref) == 150
    assert _trimmed_frames(_steps(num_frames=100), ref) == 100


def test_cuts_template_validates(tmp_path):
    tpl = json.loads((TEMPLATES / "replace-performer-cuts.json").read_text())
    wf = workflow_from_definition(tpl, str(tmp_path), base_dir=str(tmp_path))
    assert wf is not None


def _default_prompt_warnings(arguments):
    tpl = json.loads((TEMPLATES / "replace-performer.json").read_text())
    return [
        w
        for w in constraint_warnings(tpl, arguments)
        if w.startswith("'prompt' is left")
    ]


def test_omitted_prompt_warns_and_names_the_cuts():
    """A run without `prompt` may cut the performer along the mask, so say so
    before the GPU is spent (#1810)."""
    (warning,) = _default_prompt_warnings({"cuts": GOOD})
    assert "cuts[0] 'cut-1', cuts[1] 'cut-2'" in warning
    assert "cut along its edge" in warning
    assert _default_prompt_warnings({"cuts": GOOD, "prompt": None})


def test_only_the_cuts_left_on_the_default_are_named():
    own = dict(GOOD[0], prompt="the person stands, full figure")
    (warning,) = _default_prompt_warnings({"cuts": [own, GOOD[1]]})
    assert "cut-2" in warning and "cut-1" not in warning


def test_a_prompt_of_the_callers_own_draws_no_warning():
    assert _default_prompt_warnings({"cuts": GOOD, "prompt": "mine"}) == []
    every = [dict(c, prompt="mine") for c in GOOD]
    assert _default_prompt_warnings({"cuts": every}) == []


def test_checking_the_document_draws_no_default_warning():
    assert _default_prompt_warnings(None) == []


def test_validate_reports_the_omitted_prompt(tmp_path):
    Image.new("RGB", (64, 64)).save(tmp_path / "face.png")
    write_video(tmp_path / "src.mp4", frames=216, size=(960, 544), sample_rate=16000)
    write_video(tmp_path / "mask.mp4", frames=216, size=(960, 544), value=255)
    tpl = json.loads((TEMPLATES / "replace-performer.json").read_text())
    wf = workflow_from_definition(tpl, str(tmp_path), base_dir=str(tmp_path))
    args = {
        "source_video": "src.mp4",
        "mask_video": "mask.mp4",
        "references": [{"reference_type": REF, "from_file": "face.png"}],
        "cuts": GOOD,
    }
    assert wf.validation_errors(args) == []
    warnings = run_warning_check(wf, "constraint_warnings", arguments=args)
    assert any("'prompt' is left" in str(w) for w in warnings)


@pytest.mark.parametrize(
    "arguments,expected", [({}, 1), ({"prompt": "the person stands"}, 0)]
)
def test_the_run_reports_the_omitted_prompt(tmp_path, arguments, expected):
    """The job's `warnings` carry it too, read before the fold writes the
    arguments into the definition."""
    tpl = json.loads((TEMPLATES / "replace-performer.json").read_text())
    wf = workflow_from_definition(tpl, str(tmp_path), base_dir=str(tmp_path))
    events = []
    token = activate_context(RunContext(on_event=events.append))
    try:
        prepare_definition(
            wf,
            copy.deepcopy(tpl),
            {
                "cuts": GOOD,
                "references": [],
                "source_video": "src.mp4",
                "mask_video": "mask.mp4",
                **arguments,
            },
            str(tmp_path),
        )
    finally:
        deactivate_context(token)
    found = [e for e in events if e.get("kind") == "value_left_at_default"]
    assert len(found) == expected
