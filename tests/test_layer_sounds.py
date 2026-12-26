"""The `layer-sounds` template (#2227, stage 1 of #2223): lay sounds at chosen
seconds over a finished film. Run end to end through Workflow.run on synthetic
clips, with nothing stubbed: every slice, resample, fade, mix and mux here is
the real task."""

import json

import numpy
import pytest
import torch

from dw.events import RunContext, activate_context, deactivate_context

TEMPLATE = "workflows/templates/layer-sounds.json"
FPS = 8
RATE = 48000


def _tone(frequency, seconds, rate=RATE, amplitude=0.3):
    t = numpy.arange(int(round(seconds * rate))) / rate
    return amplitude * numpy.sin(2 * numpy.pi * frequency * t)


def _clip(tmp_path, name="clip.mp4", seconds=4, sound=440, level=0.05, grey=90):
    """A flat grey film with a quiet tone, or no audio stream at all."""
    from diffusers.utils.export_utils import encode_video
    from PIL import Image

    track = None
    if sound:
        tone = _tone(sound, seconds, amplitude=level)
        track = torch.tensor(numpy.stack([tone] * 2), dtype=torch.float32)
    path = str(tmp_path / name)
    encode_video(
        [Image.new("RGB", (32, 16), (grey,) * 3) for _ in range(seconds * FPS)],
        fps=FPS,
        output_path=path,
        audio=track,
        audio_sample_rate=RATE if track is not None else None,
    )
    return path


def _wav(tmp_path, name, frequency, seconds, rate=RATE):
    import soundfile

    path = str(tmp_path / name)
    soundfile.write(path, _tone(frequency, seconds, rate), rate)
    return path


def _run_definition(tmp_path, definition, file_spec, arguments):
    """The run's final file and the warnings it raised."""
    from dw.step_cache import step_cache
    from dw.workflow import Workflow

    step_cache.clear()
    workflow = Workflow(definition, str(tmp_path / "out"), file_spec)
    events = []
    token = activate_context(RunContext(on_event=events.append))
    try:
        workflow.run(arguments)
    finally:
        deactivate_context(token)
    final = [e for e in workflow.manifest if e["subfolder"] == "final"]
    assert len(final) == 1
    return final[0], [e for e in events if e.get("event") == "warning"]


def _run(tmp_path, **arguments):
    from dw.tasks.video_utils import load_audio_video

    with open(TEMPLATE) as handle:
        definition = json.load(handle)
    entry, warnings = _run_definition(tmp_path, definition, TEMPLATE, arguments)
    return load_audio_video(entry["files"][0]), warnings


def _level(film, frequency, start, end):
    """The amplitude of one frequency in a span of the film's sound, as a
    share of full scale."""
    part = numpy.asarray(film.audio)[0]
    part = part[int(start * film.sample_rate) : int(end * film.sample_rate)]
    t = numpy.arange(len(part)) / film.sample_rate
    wave = numpy.exp(-2j * numpy.pi * frequency * t)
    return float(2 * abs(numpy.mean(part * wave)))


def _rms(film, start, end):
    part = numpy.asarray(film.audio)
    part = part[..., int(start * film.sample_rate) : int(end * film.sample_rate)]
    return float(numpy.sqrt(numpy.mean(part**2)))


def _brightness(film, index):
    return float(numpy.asarray(film.frames[index]).mean())


def test_each_sound_is_heard_at_its_time_and_not_before(tmp_path):
    film, warnings = _run(
        tmp_path,
        clip=_clip(tmp_path),
        layers=[
            {"audio": _wav(tmp_path, "a.wav", 1000, 0.5), "at_seconds": 1.0},
            {
                "audio": _wav(tmp_path, "b.wav", 2000, 0.5),
                "at_seconds": 2.5,
                "gain": 0.5,
            },
        ],
    )
    first, second = _level(film, 1000, 1.1, 1.4), _level(film, 2000, 2.6, 2.9)
    assert _level(film, 1000, 0.1, 0.9) < 0.01 * first
    assert _level(film, 1000, 1.7, 3.8) < 0.01 * first
    assert _level(film, 2000, 0.1, 2.4) < 0.01 * second
    # `gain` is a multiplier on the sound's own level
    assert second / first == pytest.approx(0.5, abs=0.03)
    # the film's own sound stays under both, at its own level against them
    assert _level(film, 440, 0.1, 0.9) / first == pytest.approx(0.05 / 0.3, abs=0.02)
    # and the peak is held at -3 dBFS, give or take the AAC encode
    assert numpy.abs(film.audio).max() == pytest.approx(10 ** (-3 / 20), abs=0.06)

    assert len(film.frames) == 4 * FPS
    assert film.fps == FPS
    assert film.frames[0].size == (32, 16)
    # an untouched ending
    assert _brightness(film, -1) == pytest.approx(_brightness(film, 0), abs=3)
    assert [w for w in warnings if w.get("kind") == "mix_offset_past_end"] == []


def test_clip_gain_zero_leaves_only_the_layers(tmp_path):
    film, _ = _run(
        tmp_path,
        clip=_clip(tmp_path),
        clip_gain=0,
        layers=[{"audio": _wav(tmp_path, "a.wav", 1000, 0.5), "at_seconds": 1.0}],
    )
    assert _rms(film, 0.1, 0.9) < 1e-3
    assert _rms(film, 1.1, 1.4) > 0.1


def test_an_entry_of_only_audio_plays_whole_from_the_start(tmp_path):
    film, _ = _run(
        tmp_path,
        clip=_clip(tmp_path),
        layers=[{"audio": _wav(tmp_path, "a.wav", 1000, 1.0)}],
    )
    assert _level(film, 1000, 0.1, 0.9) > 0.3
    assert _level(film, 1000, 1.1, 3.8) < 0.01


def test_a_part_of_a_source_is_taken_and_a_video_gives_its_sound(tmp_path):
    source = numpy.concatenate([_tone(1000, 1.0), _tone(2000, 1.0)])
    import soundfile

    path = str(tmp_path / "two.wav")
    soundfile.write(path, source, RATE)
    film, _ = _run(
        tmp_path,
        clip=_clip(tmp_path),
        layers=[
            {
                "audio": path,
                "at_seconds": 0.5,
                "start_seconds": 1.0,
                "duration_seconds": 0.5,
            },
            {
                "audio": _clip(tmp_path, "line.mp4", 1, sound=3000, level=0.3),
                "at_seconds": 2.0,
            },
        ],
    )
    assert _level(film, 2000, 0.6, 0.9) > 0.2
    assert _level(film, 2000, 1.1, 3.8) < 0.01
    assert _level(film, 1000, 0.0, 3.8) < 0.01
    assert _level(film, 3000, 2.1, 2.9) > 0.2


def test_sources_at_other_rates_keep_their_pitch_and_length(tmp_path):
    film, _ = _run(
        tmp_path,
        clip=_clip(tmp_path),
        layers=[
            {"audio": _wav(tmp_path, "a.wav", 1000, 0.5, 16000), "at_seconds": 0.5},
            {"audio": _wav(tmp_path, "b.wav", 2000, 0.5, 44100), "at_seconds": 2.0},
        ],
    )
    for frequency, start in ((1000, 0.5), (2000, 2.0)):
        heard = _level(film, frequency, start + 0.05, start + 0.45)
        assert heard > 0.2
        assert _level(film, frequency, start + 0.55, start + 1.0) < 0.02 * heard


def test_a_layer_past_the_end_warns_and_the_end_fade_still_lands(tmp_path):
    film, warnings = _run(
        tmp_path,
        clip=_clip(tmp_path),
        layers=[{"audio": _wav(tmp_path, "a.wav", 1000, 3.0), "at_seconds": 3.0}],
        end_fade_ms=500,
    )
    assert [w for w in warnings if w.get("kind") == "mix_offset_past_end"]
    assert len(film.frames) == 4 * FPS
    assert film.audio.shape[-1] / film.sample_rate == pytest.approx(4, abs=0.05)
    assert _rms(film, 3.1, 3.4) > 0.1
    assert _rms(film, 3.98, 4.0) < 0.05 * _rms(film, 3.1, 3.4)


def test_the_picture_sinks_into_the_fade_color(tmp_path):
    film, _ = _run(
        tmp_path,
        clip=_clip(tmp_path),
        layers=[{"audio": _wav(tmp_path, "a.wav", 1000, 0.5)}],
        end_fade_frames=8,
        fade_color=[255, 255, 255],
    )
    assert len(film.frames) == 4 * FPS
    assert _brightness(film, -1) > 225
    assert _brightness(film, -10) == pytest.approx(_brightness(film, 0), abs=3)


def test_a_short_bed_runs_under_the_whole_film_only_when_asked(tmp_path):
    common = {
        "clip": _clip(tmp_path),
        "layers": [{"audio": _wav(tmp_path, "a.wav", 1000, 0.5), "at_seconds": 1.0}],
        "bed_audio": _wav(tmp_path, "bed.wav", 3000, 1.0, 44100),
    }
    film, _ = _run(tmp_path, **common, bed_gain=1.0)
    for start in (0.2, 1.2, 2.2, 3.2):
        assert _level(film, 3000, start, start + 0.5) > 0.1
    film, _ = _run(tmp_path, **common)
    assert _level(film, 3000, 0.1, 3.9) < 0.001


def test_a_bed_is_brought_to_its_own_level(tmp_path):
    film, _ = _run(
        tmp_path,
        clip=_clip(tmp_path),
        clip_gain=0,
        layers=[{"audio": _wav(tmp_path, "a.wav", 1000, 0.5), "at_seconds": 1.0}],
        bed_audio=_wav(tmp_path, "bed.wav", 3000, 1.0),
        bed_gain=1.0,
        bed_dbfs=-40,
    )
    # -40 dBFS RMS against the layer's 0.3 peak, whatever the final level
    bed = _level(film, 3000, 2.2, 3.8) / _level(film, 1000, 1.1, 1.4)
    assert bed == pytest.approx(0.01 * 2**0.5 / 0.3, rel=0.1)


@pytest.mark.parametrize(
    "layers, says",
    [
        ([], ["arguments.layers", "empty list"]),
        ([{"at_seconds": 1.0}], ["item:audio", "entry '0'"]),
        (
            [{"audio": "asset:a.wav", "at_seconds": -0.5}],
            [
                "zero or above, got -0.5",
                "layer_placed@0",
                "field 'at_seconds' of each entry in variable 'layers'",
            ],
        ),
        (
            [{"audio": "asset:a.wav"}, {"audio": "asset:b.wav", "at_seconds": -1}],
            [
                "zero or above, got -1",
                "layer_placed@1",
                "field 'at_seconds' of each entry in variable 'layers'",
            ],
        ),
    ],
    ids=["no layers", "no audio", "negative time", "negative time, second entry"],
)
def test_validation_names_what_is_wrong_with_the_layers(tmp_path, layers, says):
    from dw.workflow import Workflow

    with open(TEMPLATE) as handle:
        workflow = Workflow(json.load(handle), str(tmp_path / "out"), TEMPLATE)
    with pytest.raises(Exception) as refusal:
        workflow.validate({"layers": layers})
    for words in says:
        assert words in str(refusal.value)


def test_a_film_with_no_sound_is_refused(tmp_path):
    with pytest.raises(ValueError, match="needs an audio track - the video"):
        _run(
            tmp_path,
            clip=_clip(tmp_path, sound=None),
            layers=[{"audio": _wav(tmp_path, "a.wav", 1000, 0.5)}],
        )


def test_cut_then_layer_is_one_job_and_keeps_the_shot_map(tmp_path):
    """The skill's two-step example (long-form, run-and-repair.md), run."""
    from dw.workflow import Workflow

    guide = "plugins/dw/skills/long-form/references/run-and-repair.md"
    with open(guide) as handle:
        section = handle.read().split("## Cut, then layer sounds, in one job")[1]
    definition = json.loads(section.split("```json")[1].split("```")[0])
    file_spec = "workflows/templates/cut-then-layer.json"
    arguments = {
        "shots": [
            _clip(tmp_path, "one.mp4", 2, grey=60),
            _clip(tmp_path, "two.mp4", 2, grey=160),
        ],
        "score": _wav(tmp_path, "score.wav", 300, 6.0),
        "fps": FPS,
        "total_frames": 4 * FPS,
        "layers": [{"audio": _wav(tmp_path, "a.wav", 1000, 0.5), "at_seconds": 2.5}],
    }
    Workflow(definition, str(tmp_path / "out"), file_spec).validate(arguments)
    entry, _ = _run_definition(tmp_path, definition, file_spec, arguments)

    from dw.tasks.video_utils import load_audio_video

    film = load_audio_video(entry["files"][0])
    assert len(film.frames) == 4 * FPS
    assert _level(film, 1000, 2.6, 2.9) > 10 * _level(film, 1000, 0.1, 2.4)
    assert [s["start_frame"] for s in entry["shots"]] == [0, 2 * FPS]
    assert [s["name"] for s in entry["shots"]] == ["one.mp4", "two.mp4"]
