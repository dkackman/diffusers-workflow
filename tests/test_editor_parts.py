"""The long-form guide's *Separate sounds for an editor* (#2297, stage 2 of
#2291): one WAV per sound from a saved copy of `assemble-and-score`. The
guide's own JSON is applied to the real template, validated, and run on
synthetic clips with nothing stubbed."""

import copy
import json
import re

import numpy
import pytest
import soundfile

from tests.test_layer_sounds import FPS, _clip, _wav

GUIDE = "plugins/dw/skills/long-form/references/run-and-repair.md"
HEADING = "## Separate sounds for an editor"
TEMPLATE = "workflows/templates/assemble-and-score.json"
COPY = "workflows/assemble-and-score-parts.json"
RATE = 44100
FRAMES = 4 * FPS


def _section():
    with open(GUIDE, encoding="utf-8") as handle:
        return handle.read().split(HEADING)[1].split("\n## ")[0]


def _blocks():
    return [json.loads(b) for b in re.findall(r"```json\n(.*?)```", _section(), re.S)]


def _template():
    with open(TEMPLATE, encoding="utf-8") as handle:
        return json.load(handle)


def _step(definition, name):
    (step,) = [s for s in definition["steps"] if s["name"] == name]
    return step


def _parts_copy():
    """The template with the guide's step 2 applied."""
    definition, (recipe, _) = _template(), _blocks()
    definition["id"] = "assemble-and-score-parts"
    assert set(recipe["variables"]) <= set(definition["variables"])
    definition["variables"].update(recipe["variables"])
    definition["steps"] += recipe["steps"]
    return definition


def _narrated_copy():
    """The same copy with the guide's narration bullet applied."""
    definition, (_, extra) = _parts_copy(), _blocks()
    definition["variables"].update(narration="asset:narration.wav", narration_gain=0.9)
    at = [s["name"] for s in definition["steps"]].index("mixed")
    definition["steps"][at:at] = extra
    part = copy.deepcopy(_step(definition, "part_bed"))
    part["name"] = "part_narration"
    definition["steps"].append(part)
    for step in definition["steps"]:
        if step["name"] == "mixed" or step["name"].startswith("part_"):
            arguments = step["task"]["arguments"]
            arguments["audios"].append("previous_result:narration_resampled")
            arguments["gains"].append(
                "variable:narration_gain" if step["name"] == "mixed" else 0
            )
    part["task"]["arguments"]["gains"] = [0, 0, 0, "variable:narration_gain"]
    return definition


def _over_mcp(value):
    """What a client that respells 1.0 as 1 sends to `save_workflow`."""
    from dw.variables import same_number

    return same_number(value)


def _run(tmp_path, definition, **arguments):
    """The files of the run's `final` entries by step, and `gain_db`."""
    from dw.events import RunContext, activate_context, deactivate_context
    from dw.step_cache import step_cache
    from dw.workflow import Workflow

    step_cache.clear()
    workflow = Workflow(definition, str(tmp_path / "out"), COPY)
    workflow.validate(arguments)
    events = []
    token = activate_context(RunContext(on_event=events.append))
    try:
        workflow.run(arguments)
    finally:
        deactivate_context(token)
    files = [f for e in workflow.manifest for f in e["files"]]
    named = {}
    for name in (
        "film",
        *(s["name"] for s in definition["steps"] if "part_" in s["name"]),
    ):
        (named[name],) = [f for f in files if re.search(rf"[-.]{name}[-.]", f)]
    (gain,) = [e["gain_db"] for e in events if e.get("command") == "normalize_audio"]
    return named, gain


def _arguments(tmp_path):
    return {
        "shots": [
            _clip(tmp_path, "one.mp4", 2, sound=440),
            _clip(tmp_path, "two.mp4", 2, sound=440),
        ],
        "score": _wav(tmp_path, "score.wav", 1000, 6.0),
        "fps": FPS,
        "total_frames": FRAMES,
        "score_gain": 0.45,
        "world_gain": 1.8,
        "bed_gain": 0,
        "bed_start_seconds": 0,
        "bed_seconds": 1,
        "audio_bleed_gain_db": 0,
    }


def _tone_level(samples, frequency):
    t = numpy.arange(len(samples)) / RATE
    wave = numpy.exp(-2j * numpy.pi * frequency * t)
    return float(2 * abs(numpy.mean(samples[:, 0] * wave)))


def _rms_db(samples):
    return 20 * numpy.log10(numpy.sqrt(numpy.mean(numpy.square(samples))))


@pytest.mark.parametrize("build", [_parts_copy, _narrated_copy])
def test_each_part_is_the_mix_with_one_gain_left_on(build):
    definition = build()
    mixed = _step(definition, "mixed")["task"]["arguments"]
    parts = [s for s in definition["steps"] if s["name"].startswith("part_")]
    kept = []
    for part in parts:
        arguments = part["task"]["arguments"]
        assert part["task"]["command"] == "mix_audio"
        assert arguments["audios"] == mixed["audios"]
        assert arguments["sample_rate"] == mixed["sample_rate"]
        ((index, gain),) = [(i, g) for i, g in enumerate(arguments["gains"]) if g != 0]
        assert gain == mixed["gains"][index]
        assert part["result"] == {
            "content_type": "audio/wav",
            "subtype": "FLOAT",
            "subfolder": "final",
        }
        kept.append(gain)
    assert kept == mixed["gains"]


@pytest.mark.parametrize("build", [_parts_copy, _narrated_copy])
def test_the_copy_validates(build, tmp_path):
    from dw.workflow import Workflow

    workflow = Workflow(_over_mcp(build()), str(tmp_path), COPY)
    assert workflow.validation_errors() == []


def test_what_get_workflow_answers_saves_once_observed_is_removed(tmp_path):
    """Step 1 over MCP: `get_workflow` adds `observed` to a template this server
    has run, and a save of that is refused until the block is dropped."""
    from dw.workflow import Workflow
    from dw_mcp import catalog
    from tests.test_mcp_catalog import scripted

    route = "/api/workflows/templates/assemble-and-score"
    client, _ = scripted(
        {
            ("GET", route): (200, _template()),
            ("GET", f"{route}/variables"): (200, {"observed": {"runs": 70}}),
        }
    )
    answer = catalog.get_workflow(client, "templates/assemble-and-score")
    added = set(answer) - set(_template())
    assert added == {"observed"}

    recipe = _blocks()[0]
    answer["id"] = "assemble-and-score-parts"
    answer["variables"].update(recipe["variables"])
    answer["steps"] += recipe["steps"]
    (error,) = Workflow(answer, str(tmp_path), COPY).validation_errors()
    assert 'unknown property "observed"' in str(error)

    del answer["observed"]
    assert Workflow(answer, str(tmp_path), COPY).validation_errors() == []


def test_the_cuts_own_bleed_gain_clears_the_inert_warning():
    from dw.argument_warnings import workflow_argument_warnings

    def inert(arguments):
        found = workflow_argument_warnings(_parts_copy(), arguments)
        return [w for w in found if "'audio_bleed_gain_db' has no effect" in w]

    assert len(inert({})) == 1
    assert inert({"audio_bleed_gain_db": 0}) == []


def test_no_default_the_guide_sets_can_turn_into_an_integer():
    """1.0 reaches a saved copy as 1, which refuses 0.45: every float default
    of the template that is a whole number is in the block, as a fraction."""
    recipe = _blocks()[0]["variables"]
    assert not [v for v in recipe.values() if float(v).is_integer()]
    whole = {
        name
        for name, value in _template()["variables"].items()
        if isinstance(value, float) and value.is_integer()
    }
    assert whole <= set(recipe)


def test_the_parts_add_up_to_the_film(tmp_path):
    """No bed, as the guide's bullet has it: its part is silent, full length."""
    from dw.tasks.video_utils import load_audio_video

    files, gain_db = _run(tmp_path, _over_mcp(_parts_copy()), **_arguments(tmp_path))
    parts = {}
    for name in ("score", "world", "bed"):
        info = soundfile.info(files[f"part_{name}"])
        assert (info.subtype, info.samplerate) == ("FLOAT", RATE)
        parts[name], _ = soundfile.read(files[f"part_{name}"], always_2d=True)
        assert abs(len(parts[name]) / RATE - FRAMES / FPS) <= 1 / FPS

    assert _tone_level(parts["score"], 1000) == pytest.approx(0.3 * 0.45, rel=0.03)
    assert _tone_level(parts["score"], 440) < 1e-3
    assert _tone_level(parts["world"], 440) == pytest.approx(0.05 * 1.8, rel=0.05)
    assert _tone_level(parts["world"], 1000) < 1e-3
    assert numpy.abs(parts["bed"]).max() == 0

    film = load_audio_video(files["film"])
    summed = sum(parts.values())
    heard = numpy.asarray(film.audio).T
    assert _rms_db(summed) + gain_db == pytest.approx(_rms_db(heard), abs=0.5)


def test_a_narration_gets_its_own_part(tmp_path):
    arguments = _arguments(tmp_path)
    arguments.update(
        narration=_wav(tmp_path, "narration.wav", 2000, 2.0), narration_gain=1
    )
    files, _ = _run(tmp_path, _over_mcp(_narrated_copy()), **arguments)
    voice, _ = soundfile.read(files["part_narration"], always_2d=True)
    score, _ = soundfile.read(files["part_score"], always_2d=True)
    assert len(voice) == len(score)
    assert _tone_level(voice[:RATE], 2000) == pytest.approx(0.3, rel=0.03)
    assert numpy.abs(voice[3 * RATE :]).max() < 1e-3
    assert _tone_level(score[:RATE], 2000) < 1e-3


def test_a_loud_float_part_is_not_clipped_and_reads_over_full_scale(tmp_path):
    """The guide's check before PCM_24: `peak_dbfs` of the float part."""
    from dw.media import probe_media

    arguments = {**_arguments(tmp_path), "score_gain": 5}
    files, _ = _run(tmp_path, _over_mcp(_parts_copy()), **arguments)
    score, _ = soundfile.read(files["part_score"])
    assert numpy.abs(score).max() == pytest.approx(1.5, rel=0.03)
    # what `get_gallery_metadata` reports
    assert probe_media(files["part_score"])["peak_dbfs"] == pytest.approx(3.5, abs=0.3)
    world, _ = soundfile.read(files["part_world"])
    quiet = probe_media(files["part_world"])["peak_dbfs"]
    assert quiet == pytest.approx(20 * numpy.log10(numpy.abs(world).max()), abs=0.1)
    assert quiet < 0


def test_the_warnings_are_in_the_section():
    section = " ".join(_section().split())
    for claim in (
        "used only to make the parts",
        "remove the top-level `observed` block",
        "`audio_bleed_gain_db` has no effect",
        "a float part is already clipped, ignore it",
        "cut itself still runs from the original template",
        "**unconfirmed**",
        '`"subtype": "PCM_24"`',
        "safe only for a part that peaks below full scale",
        "`1.0` can arrive over MCP as `1`",
        "refuses 0.45",
        "`part_bed` is silent and as long as the others",
        "same arguments as the cut",
        "after mixing",
        "master fader",
        "mute its original soundtrack",
        "starting at the film's first frame",
        "`limit: true` can't be reproduced with one fader",
        "run the cut with `limit` off",
        "`templates/layer-sounds` aren't in the parts",
        "A changed cut needs new parts",
    ):
        assert claim in section, claim


def test_the_export_timeline_guide_points_here():
    with open("docs/TASKS.md", encoding="utf-8") as handle:
        entry = handle.read().split("### export_timeline\n")[1].split("\n### ")[0]
    flat = " ".join(entry.split())
    assert "*Separate sounds for an editor*" in flat
    assert "`references/run-and-repair.md`" in flat
