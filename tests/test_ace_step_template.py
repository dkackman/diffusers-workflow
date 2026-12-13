"""The ACE-Step 1.5 music template (#1933 stage B, #1953).

The rules a caller sees before a run: a duration from 1 s up to the model's
600 s, an empty `lyrics` for an instrumental (where Music 3 refuses one), and
a description that sells it as its own model, not a cheaper Music 3.
"""

import json
import os

import pytest

from dw.variable_constraints import apply_constraints, constraint_errors

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATES = os.path.join(REPO_ROOT, "workflows", "templates")


def _load(*parts):
    with open(os.path.join(TEMPLATES, *parts), encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture
def ace():
    return _load("ace-step", "music.json")


def test_it_carries_the_five_variables(ace):
    assert set(ace["variables"]) == {
        "prompt",
        "lyrics",
        "audio_duration",
        "vocal_language",
        "seed",
    }


def test_the_duration_ceiling_is_600(ace):
    assert ace["variable_constraints"]["audio_duration"]["max_frames"] == 600


@pytest.mark.parametrize("duration", [601, 0, -1])
def test_a_duration_out_of_range_is_refused_before_a_run(ace, duration):
    (problem,) = constraint_errors(
        ace, {"audio_duration": duration}, supplied={"audio_duration"}
    )
    assert problem["path"] == "arguments.audio_duration"
    with pytest.raises(ValueError):
        apply_constraints(ace, {"audio_duration": duration})


@pytest.mark.parametrize("duration", [1, 60, 600])
def test_a_duration_in_range_is_accepted(ace, duration):
    assert (
        constraint_errors(
            ace, {"audio_duration": duration}, supplied={"audio_duration"}
        )
        == []
    )


def test_empty_lyrics_validate(ace):
    assert ace["variables"]["lyrics"] == ""
    assert "lyrics" not in ace.get("variable_constraints", {})
    assert constraint_errors(ace, {"lyrics": ""}, supplied={"lyrics"}) == []


def test_music_3_still_refuses_empty_lyrics():
    music3 = _load("minimax", "music.json")
    errors = constraint_errors(music3, {"lyrics": ""}, supplied={"lyrics"})
    assert [e["path"] for e in errors] == ["arguments.lyrics"]


@pytest.mark.parametrize("word", ["draft", "preview", "music 3"])
def test_the_description_does_not_rank_it_below_music_3(ace, word):
    text = " ".join([ace.get("description", ""), ace.get("summary", "")]).lower()
    assert word not in text


def test_it_writes_no_sample_rate(ace):
    """The pipeline's AudioTrack carries its rate; normalize_audio reads it."""
    assert "sample_rate" not in json.dumps(ace)
