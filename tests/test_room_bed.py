"""The `room-bed` template (#2077, stage 1 of #2064): keep a finished shot's
voice and lay a generated, leveled bed under it. Run end to end through
Workflow.run and every task in it, with only MMAudio stubbed: the loop, the
level, the mix and the mux are the real tasks."""

import json

import numpy
import pytest
import torch

from dw.media_types import AudioTrack

TEMPLATE = "workflows/templates/room-bed.json"
RATE = 16000
BED_RATE = 44100


def _rms_dbfs(audio, rate, start, end):
    part = numpy.asarray(audio)[..., int(start * rate) : int(end * rate)]
    return float(20 * numpy.log10(numpy.sqrt(numpy.mean(part**2)) + 1e-12))


def _clip(tmp_path, audio="voice"):
    """2 s at 8 fps: a 'voice' (a 440 Hz tone in the first second, digital
    silence after, the held voice with no room), or no audio at all."""
    from diffusers.utils.export_utils import encode_video
    from PIL import Image

    fps, seconds = 8, 2
    frames = [Image.new("RGB", (16, 16), (i * 10, 0, 0)) for i in range(16)]
    path = str(tmp_path / "clip.mp4")
    track = None
    if audio == "voice":
        t = numpy.arange(seconds * RATE) / RATE
        line = 0.3 * numpy.sin(2 * numpy.pi * 440 * t) * (t < 1.0)
        track = torch.tensor(numpy.stack([line] * 2), dtype=torch.float32)
    encode_video(
        frames,
        fps=fps,
        output_path=path,
        audio=track,
        audio_sample_rate=RATE if track is not None else None,
    )
    return path


@pytest.fixture
def mmaudio(monkeypatch):
    """A hot bed (noise near -10 dBFS RMS, as MMAudio's 7-25 dB hot output),
    and the arguments the template handed it."""
    from dw.tasks import sound_effects

    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        rng = numpy.random.default_rng(0)
        samples = int(kwargs["duration"] * BED_RATE)
        noise = rng.uniform(-0.5, 0.5, size=(1, samples)).astype(numpy.float32)
        return AudioTrack(audio=noise, sample_rate=BED_RATE)

    monkeypatch.setattr(sound_effects, "generate_sound_effects", fake)
    return seen


def _run(tmp_path, clip, **arguments):
    from dw.step_cache import step_cache
    from dw.tasks.audio_utils import load_audio
    from dw.workflow import Workflow

    with open(TEMPLATE) as handle:
        definition = json.load(handle)
    step_cache.clear()
    workflow = Workflow(definition, str(tmp_path / "out"), TEMPLATE)
    workflow.run({"clip": clip, **arguments})
    final = [e for e in workflow.manifest if e["step"] == "final"][0]
    assert final["subfolder"] == "final"
    assert all(not e["files"] for e in workflow.manifest if e["step"] != "final")
    audio, rate = load_audio(final["files"][0])
    return final["files"][0], numpy.asarray(audio), rate


def test_the_defaults_are_the_plans():
    with open(TEMPLATE) as handle:
        definition = json.load(handle)
    variables = definition["variables"]
    assert variables["bed_dbfs"] == -40
    assert variables["bed_seconds"] == 10
    assert variables["negative_prompt"] == "music, speech"
    assert variables["seed"] is None
    commands = [s["task"]["command"] for s in definition["steps"]]
    assert commands == [
        "generate_sound_effects",
        "loop_audio",
        "mix_audio",
        "pair_audio",
    ]
    mix = definition["steps"][2]["task"]["arguments"]
    # the voice is mixed at unity: never regained
    assert mix["gains"] == [1.0, 1.0]
    assert definition["steps"][3]["task"]["arguments"]["fit"] == "video"


def test_the_description_carries_the_level_guide_and_the_remedies():
    with open(TEMPLATE) as handle:
        description = json.load(handle)["description"]
    for words in (
        "-50",
        "-40",
        "-30",
        "untouched",
        "re-encoded once",
        "video-to-sound-effects",
        "negative_prompt",
        "seed",
    ):
        assert words in description, words


def test_the_bed_sits_at_bed_dbfs_under_the_untouched_voice(tmp_path, mmaudio):
    from dw.tasks.audio_utils import load_audio

    clip = _clip(tmp_path)
    path, audio, rate = _run(
        tmp_path, clip, prompt="rain on a tin roof", bed_seconds=1.0, seed=7
    )

    assert mmaudio["prompt"] == "rain on a tin roof"
    assert mmaudio["negative_prompt"] == "music, speech"
    assert mmaudio["duration"] == 1.0
    assert mmaudio["seed"] == 7

    source, source_rate = load_audio(clip)
    source = numpy.asarray(source)
    # the track keeps the clip's length: the bed is looped to it, not past it
    assert abs(audio.shape[-1] / rate - source.shape[-1] / source_rate) < 0.06
    # the dead second now carries the bed near bed_dbfs (-40)
    assert -43 < _rms_dbfs(audio, rate, 1.2, 1.8) < -37
    # the voice is untouched: within a fraction of a dB of the clip's own
    voice, before = (
        _rms_dbfs(audio, rate, 0.2, 0.8),
        _rms_dbfs(source, source_rate, 0.2, 0.8),
    )
    assert abs(voice - before) < 0.5


def test_bed_dbfs_moves_the_bed(tmp_path, mmaudio):
    clip = _clip(tmp_path)
    _path, audio, rate = _run(tmp_path, clip, bed_seconds=1.0, bed_dbfs=-30)
    assert -33 < _rms_dbfs(audio, rate, 1.2, 1.8) < -27


def test_a_clip_with_no_audio_is_refused(tmp_path, mmaudio):
    clip = _clip(tmp_path, audio=None)
    with pytest.raises(Exception, match="no audio"):
        _run(tmp_path, clip, bed_seconds=1.0)
