"""Tests for bench/parts_timeline.py (#2292): a film with sound and its parts
as real files, written to a real bundle and read back."""

import sys
import zipfile
from pathlib import Path

import av
import numpy
import pytest
import soundfile

from dw.shots import shot_record
from dw.tasks.timeline_export import summarize_bundle

BENCH = Path(__file__).resolve().parent.parent / "bench"
sys.path.insert(0, str(BENCH))
import parts_timeline  # noqa: E402

FPS = 24
FRAMES = 48
RATE = 44100
SAMPLES = RATE * FRAMES // FPS


@pytest.fixture
def film(tmp_path):
    path = tmp_path / "film.mp4"
    with av.open(str(path), "w") as container:
        picture = container.add_stream("mpeg4", rate=FPS)
        picture.codec_context.width = picture.codec_context.height = 64
        picture.codec_context.pix_fmt = "yuv420p"
        sound = container.add_stream("aac", rate=RATE)
        still = numpy.zeros((64, 64, 3), numpy.uint8)
        for _ in range(FRAMES):
            frame = av.VideoFrame.from_ndarray(still, format="rgb24")
            container.mux(picture.encode(frame))
        container.mux(picture.encode())
        silence = numpy.zeros((1, SAMPLES), numpy.float32)
        frame = av.AudioFrame.from_ndarray(silence, format="fltp", layout="mono")
        frame.sample_rate = RATE
        container.mux(sound.encode(frame))
        container.mux(sound.encode())
    return str(path)


def wav(directory, name, samples):
    path = directory / f"{name}.wav"
    soundfile.write(path, numpy.full((samples, 2), 0.1), RATE, subtype="FLOAT")
    return name, str(path), samples, RATE


def test_the_bundle_has_the_picture_and_one_named_track_per_part(film, tmp_path):
    parts = [wav(tmp_path, name, SAMPLES) for name in ("Shots", "Score")]
    shots = [shot_record("a", 0, 20), shot_record("b", 20, 28)]
    out = tmp_path / "cut.otioz"
    parts_timeline.parts_bundle(film, parts, shots=shots, name="cut").save(str(out))

    summary = summarize_bundle(str(out))
    picture, *sound = summary["tracks"]
    assert [item["frames"] for item in picture["items"]] == [20, 28]
    # No track carries the finished mix: the film is the picture's media only
    assert [(t["kind"], t["name"]) for t in sound] == [
        ("Audio", "Shots"),
        ("Audio", "Score"),
    ]
    for track, (_, path, _, _) in zip(sound, parts):
        (clip,) = track["items"]
        assert (clip["start_frame"], clip["frames"]) == (0, FRAMES)
        with zipfile.ZipFile(out) as bundle:
            assert bundle.read(clip["media"]) == Path(path).read_bytes()


def test_a_shorter_part_is_followed_by_a_gap_and_a_longer_one_is_cut(film, tmp_path):
    parts = [wav(tmp_path, "Short", SAMPLES // 2), wav(tmp_path, "Long", SAMPLES * 2)]
    out = tmp_path / "cut.otioz"
    parts_timeline.parts_bundle(film, parts).save(str(out))

    _, short, long = summarize_bundle(str(out))["tracks"]
    assert [(i["type"], i["frames"]) for i in short["items"]] == [
        ("Clip", FRAMES // 2),
        ("Gap", FRAMES - FRAMES // 2),
    ]
    assert [(i["type"], i["frames"]) for i in long["items"]] == [("Clip", FRAMES)]


def test_a_length_rounded_down_keeps_the_films_last_frame():
    # 841 frames at 24 fps are 1545337.5 samples
    assert parts_timeline.whole_frames(1545337, RATE, FPS) == 841


def test_the_match_reads_the_gain_and_what_is_left_over():
    noise = numpy.random.default_rng(0).normal(0, 0.1, (2, 2, 4000))
    film = noise.sum(axis=0) * 10 ** (-3 / 20)
    match = parts_timeline.match_film(list(noise), film, -3.0)
    assert match["best_gain_db"] == pytest.approx(-3.0, abs=0.01)
    assert match["difference"]["peak_dbfs"] is None or (
        match["difference"]["peak_dbfs"] < -200
    )
    assert parts_timeline.match_film(list(noise[:1]), film, -3.0)["correlation"] < 0.9
