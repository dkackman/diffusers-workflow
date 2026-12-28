"""Tests for analyze_face_drift (dw/tasks/face_drift.py, #1146).

YuNet and SFace are replaced by fakes, so no weights are downloaded: a face
is a flat coloured square on a black frame, the detector finds each distinct
colour's bounding box, and the recognizer embeds a crop as its mean colour -
two squares of the same colour are the same person, different colours are
orthogonal (cosine 0).
"""

import numpy as np
import pytest
from PIL import Image

import dw.tasks.face_drift as fd
from dw.media_types import AudioVideo
from dw.shots import shot_record
from dw.tasks.registry import required_weights_hook
from dw.tasks.task import task_command_info

PERSON_A = (255, 0, 0)
PERSON_B = (0, 255, 0)
SIZE = 64


def frame(*faces):
    """A black frame; each face is (colour, x, y, side)."""
    pixels = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    for colour, x, y, side in faces:
        pixels[y : y + side, x : x + side] = colour
    return Image.fromarray(pixels)


def a_face(colour=PERSON_A, side=24):
    return frame((colour, 8, 8, side))


class FakeRecognizer:
    def alignCrop(self, bgr, row):
        x, y, w, h = (int(v) for v in row[:4])
        return bgr[y : y + h, x : x + w]

    def feature(self, crop):
        return crop.reshape(-1, 3).mean(axis=0).astype(np.float32)

    def match(self, first, second, flag):
        assert flag == fd.COSINE
        return float(
            first @ second / (np.linalg.norm(first) * np.linalg.norm(second) + 1e-9)
        )


class Probe:
    """Counts the frames the fake detector was shown."""

    def __init__(self):
        self.calls = 0

    def detect(self, bgr):
        self.calls += 1
        rows = []
        for colour in {tuple(p) for p in bgr.reshape(-1, 3)} - {(0, 0, 0)}:
            ys, xs = np.nonzero((bgr == colour).all(axis=2))
            row = [xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1]
            rows.append(row + [0.0] * 10 + [0.9])
        return rows


@pytest.fixture
def probe(monkeypatch):
    seen = Probe()
    monkeypatch.setattr(
        fd, "_models", lambda device=None: (seen.detect, FakeRecognizer())
    )
    return seen


def clip(frames, shots=None):
    return AudioVideo(frames, None, None, fps=24, shots=shots)


def shots_of(*counts):
    start = 0
    records = []
    for index, count in enumerate(counts):
        records.append(shot_record(f"shot{index}", start, count))
        start += count
    return records


def test_same_face_no_drift_finding(probe):
    answer = fd.analyze_face_drift(
        clip([a_face()] * 6, shots_of(3, 3)), a_face(), samples_per_shot=3
    )
    assert answer["findings"] == []
    assert [m["faces_found"] for m in answer["measurements"]] == [3, 3]
    assert all(m["similarity_median"] > 0.99 for m in answer["measurements"])
    assert answer["shots_source"] == "artifact"
    assert answer["rules_applied"] == ["face_drift", "no_face"]


def test_other_face_drift_on_every_shot(probe):
    answer = fd.analyze_face_drift(
        clip([a_face(PERSON_B)] * 6, shots_of(3, 3)), a_face(), samples_per_shot=3
    )
    drifted = [f for f in answer["findings"] if f["rule"] == "face_drift"]
    assert [f["at"] for f in drifted] == [
        {
            "shot": "shot0",
            "index": 0,
            "start_frame": 0,
            "num_frames": 3,
            "start": 0.0,
            "end": 0.125,
        },
        {
            "shot": "shot1",
            "index": 1,
            "start_frame": 3,
            "num_frames": 3,
            "start": 0.125,
            "end": 0.25,
        },
    ]
    assert drifted[0]["threshold"] == 0.363
    assert drifted[0]["value"] < 0.363


def test_empty_shot_reports_no_face_only_there(probe):
    frames = [frame()] * 3 + [a_face()] * 3
    answer = fd.analyze_face_drift(
        clip(frames, shots_of(3, 3)), a_face(), samples_per_shot=3
    )
    assert [(f["rule"], f["at"]["shot"]) for f in answer["findings"]] == [
        ("no_face", "shot0")
    ]
    assert answer["findings"][0]["at"]["start_frame"] == 0
    first, second = answer["measurements"]
    assert first["faces_found"] == 0 and first["similarity_median"] is None
    assert first["similarity_min"] is None
    assert second["faces_found"] == 3


def test_measurements_carry_each_shots_frames_and_times(probe):
    # two shots share a name: their index, frames and times tell them apart
    records = [shot_record("take", 0, 2), shot_record("take", 2, 4)]
    answer = fd.analyze_face_drift(
        clip([a_face(PERSON_B)] * 6, records), a_face(), samples_per_shot=2
    )
    first, second = answer["measurements"]
    assert (first["index"], first["start_frame"], first["num_frames"]) == (0, 0, 2)
    assert (first["start"], first["end"]) == (0.0, 0.083)
    assert (second["index"], second["start_frame"], second["num_frames"]) == (1, 2, 4)
    assert (second["start"], second["end"]) == (0.083, 0.25)
    places = [(f["at"]["index"], f["at"]["start"]) for f in answer["findings"]]
    assert places == [(0, 0.0), (1, 0.083)]


def test_whole_file_shot_has_times(probe):
    answer = fd.analyze_face_drift(clip([a_face()] * 48), a_face())
    whole = answer["measurements"][0]
    assert whole["shot"] == "whole"
    assert (whole["start_frame"], whole["num_frames"]) == (0, 48)
    assert (whole["start"], whole["end"]) == (0.0, 2.0)


def test_reference_without_face_refused(probe):
    with pytest.raises(ValueError, match="reference"):
        fd.analyze_face_drift(clip([a_face()]), frame())


def test_reference_with_two_faces_uses_largest_and_notes_it(probe):
    # the larger face is person A; a second, smaller person B stands beside it
    reference = frame((PERSON_A, 4, 4, 30), (PERSON_B, 40, 4, 12))
    answer = fd.analyze_face_drift(clip([a_face()] * 2), reference)
    assert answer["findings"] == []
    assert any("reference" in note and "largest" in note for note in answer["notes"])
    swapped = fd.analyze_face_drift(clip([a_face(PERSON_B)] * 2), reference)
    assert [f["rule"] for f in swapped["findings"]] == ["face_drift"]


def test_whole_file_is_one_shot_without_boundaries(probe):
    answer = fd.analyze_face_drift(clip([a_face()] * 4), a_face())
    assert answer["shots_source"] == "none"
    assert len(answer["measurements"]) == 1


@pytest.mark.parametrize("threshold", [-1.01, 1.01])
def test_threshold_bounds(probe, threshold):
    with pytest.raises(ValueError, match="threshold"):
        fd.analyze_face_drift(clip([a_face()]), a_face(), threshold=threshold)


@pytest.mark.parametrize("samples", [0, -2, 1.5])
def test_samples_per_shot_must_be_a_positive_whole_number(probe, samples):
    with pytest.raises(ValueError, match="samples_per_shot"):
        fd.analyze_face_drift(clip([a_face()]), a_face(), samples_per_shot=samples)


def test_samples_per_shot_caps_reads(probe):
    answer = fd.analyze_face_drift(clip([a_face()] * 100), a_face())
    # one detection for the reference, eight for the shot
    assert probe.calls == 1 + 8
    assert answer["measurements"][0]["frames_sampled"] == 8


def test_a_shot_shorter_than_the_cap_reads_each_frame_once(probe):
    answer = fd.analyze_face_drift(clip([a_face()] * 3), a_face())
    assert answer["measurements"][0]["frames_sampled"] == 3


def test_required_weights_lists_sface_and_yunet():
    entries = fd.required_weights({})
    assert {
        "repo": fd.SFACE_REPO,
        "filename": fd.SFACE_FILE,
        "revision": fd.SFACE_REVISION,
    } in entries
    assert any(entry["repo"] == "opencv/face_detection_yunet" for entry in entries)


def test_command_registered():
    import dw.tasks  # noqa: F401  registers the handlers

    info = task_command_info("analyze_face_drift")
    assert info["returns"] == "json"
    assert required_weights_hook("analyze_face_drift") is fd.required_weights


class TestStaticCheck:
    """The settings refused at validate, in the run's words (one rule)."""

    @staticmethod
    def _errors(**arguments):
        from dw.task_problems import face_drift_errors

        return face_drift_errors(arguments)

    @pytest.mark.parametrize(
        "arguments, argument",
        [
            ({"threshold": 1.5}, "threshold"),
            ({"threshold": -1.01}, "threshold"),
            ({"samples_per_shot": 0}, "samples_per_shot"),
            ({"samples_per_shot": 65}, "samples_per_shot"),
            ({"samples_per_shot": 1.5}, "samples_per_shot"),
        ],
    )
    def test_out_of_range_found(self, arguments, argument):
        assert [a for a, _ in self._errors(**arguments)] == [argument]

    def test_clean_and_referenced_values_pass(self):
        assert not self._errors(threshold=0.363, samples_per_shot=64)
        assert not self._errors(threshold=-1, samples_per_shot=1)
        assert not self._errors(
            threshold="variable:t", samples_per_shot="previous_result:x"
        )

    def test_the_run_refuses_in_the_same_words(self, probe):
        (_, message), *_ = self._errors(threshold=1.5)
        with pytest.raises(ValueError) as refused:
            fd.analyze_face_drift(clip([a_face()]), a_face(), threshold=1.5)
        assert str(refused.value) == message


TEMPLATE = "workflows/templates/face-drift-check.json"


class TestTemplateValidation:
    @staticmethod
    def _errors(tmp_path, arguments):
        import os

        from dw.validation import workflow_errors
        from dw.workflow import workflow_from_file
        from tests.test_examples import REPO_ROOT

        workflow = workflow_from_file(os.path.join(REPO_ROOT, TEMPLATE), str(tmp_path))
        return workflow_errors(workflow, arguments)

    @pytest.mark.parametrize(
        "arguments, argument",
        [
            ({"threshold": 1.5}, "threshold"),
            ({"samples_per_shot": 0}, "samples_per_shot"),
            ({"samples_per_shot": 65}, "samples_per_shot"),
        ],
    )
    def test_validate_refuses_out_of_range_settings(
        self, tmp_path, arguments, argument
    ):
        errors = self._errors(tmp_path, arguments)
        assert errors
        assert all(error["path"].endswith(f".{argument}") for error in errors)

    def test_defaults_are_clean(self, tmp_path):
        assert self._errors(tmp_path, {}) == []

    def test_template_declares_and_wires_samples_per_shot(self):
        import json
        import os

        from tests.test_examples import REPO_ROOT

        with open(os.path.join(REPO_ROOT, TEMPLATE), encoding="utf-8") as handle:
            definition = json.load(handle)
        assert definition["variables"]["samples_per_shot"] == fd.DEFAULT_SAMPLES
        arguments = definition["steps"][0]["task"]["arguments"]
        assert arguments["samples_per_shot"] == "variable:samples_per_shot"


def test_sface_cache_key_carries_the_revision(monkeypatch):
    """A revision bump must not be answered by the recognizer cached before it."""
    import dw.tasks.model_cache as model_cache

    keys = []
    monkeypatch.setattr(fd, "face_detector_model", lambda *args: object())
    monkeypatch.setattr(
        model_cache, "cached_model", lambda key, load: keys.append(key) or object()
    )
    fd._models()
    assert keys and fd.SFACE_REVISION in keys[0]


def test_face_similarities_scores_in_memory_frames(probe):
    frames = [a_face()] * 4 + [frame()] * 2 + [a_face(PERSON_B)] * 2
    scores = fd.face_similarities(frames, frames[0], samples=8)
    # The two blank frames have no face; the other person matches at ~0
    assert len(scores) == 6
    assert sum(s > 0.99 for s in scores) == 4 and sum(s < 0.5 for s in scores) == 2
    assert probe.calls == 9  # the reference, then every sampled frame


def test_face_similarities_refuses_a_reference_with_no_face(probe):
    with pytest.raises(ValueError, match="no face"):
        fd.face_similarities([a_face()], frame(), samples=1)


def test_face_similarities_detects_only_the_sampled_frames(probe):
    # 40 frames, 8 samples: YuNet runs on the reference and the 8, not all 40
    frames = [a_face()] * 40
    scores = fd.face_similarities(frames, frames[0], samples=8)
    assert len(scores) == 8
    assert probe.calls == 9


# scored_from (#1418 stage B): which form each half was scored in


def write_face_mp4(path, frames):
    """frames as a near-lossless mp4: the file a stored path or output: names."""
    import av

    container = av.open(str(path), "w")
    stream = container.add_stream("libx264", rate=24)
    (
        stream.codec_context.width,
        stream.codec_context.height,
        stream.codec_context.pix_fmt,
    ) = SIZE, SIZE, "yuv420p"
    stream.codec_context.options = {"crf": "0", "preset": "ultrafast"}
    for picture in frames:
        for packet in stream.encode(av.VideoFrame.from_image(picture)):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    return str(path)


@pytest.fixture
def stored(tmp_path):
    """(mp4 path, png path): a face clip and its reference, both on disk."""
    video = write_face_mp4(tmp_path / "clip.mp4", [a_face()] * 4)
    reference = str(tmp_path / "reference.png")
    a_face().save(reference)
    return video, reference


def _mixed(answer):
    return [note for note in answer["notes"] if "mixes forms" in note]


def test_in_memory_frames_and_picture_score_from_frames_and_picture(probe):
    answer = fd.analyze_face_drift(clip([a_face()] * 4), a_face())
    assert answer["scored_from"] == {"video": "frames", "reference": "picture"}
    assert _mixed(answer) == []


def test_a_stored_file_and_path_score_from_file_and_file(probe, stored):
    from dw.tasks.video_utils import VideoFileReference

    video, reference = stored
    for given in (VideoFileReference(video), video):
        answer = fd.analyze_face_drift(given, reference)
        assert answer["scored_from"] == {"video": "file", "reference": "file"}
        assert _mixed(answer) == []
        assert answer["measurements"][0]["faces_found"] == 4


def test_a_saved_chains_frames_score_from_file(probe, stored):
    from dw.pipeline_processors.chain_spill import ReadFrames, SavedFrames
    from dw.previous_results import _as_frame_lists

    video, _ = stored
    saved = AudioVideo(SavedFrames(video, 4), None, None, fps=24)
    # previous_result: hands the step a list decoded from the file, not the
    # SavedFrames itself - it still reads as the encoded form
    (handed,) = _as_frame_lists([saved])
    assert isinstance(handed.frames, ReadFrames) and handed.frames.path == video
    answer = fd.analyze_face_drift(handed, a_face())
    assert answer["scored_from"] == {"video": "file", "reference": "picture"}
    assert answer["measurements"][0]["faces_found"] == 4


def test_a_mixed_pair_carries_the_floor_note_and_a_same_form_pair_does_not(
    probe, stored
):
    from dw.tasks.video_utils import VideoFileReference

    video, reference = stored
    mixed = [
        fd.analyze_face_drift(clip([a_face()] * 4), reference),
        fd.analyze_face_drift(VideoFileReference(video), a_face()),
    ]
    assert [answer["scored_from"] for answer in mixed] == [
        {"video": "frames", "reference": "file"},
        {"video": "file", "reference": "picture"},
    ]
    for answer in mixed:
        (note,) = _mixed(answer)
        assert "0.016" in note and "0.030" in note
        assert "bench/records/face-encode-floor.md" in note
    same = fd.analyze_face_drift(clip([a_face()] * 4), a_face())
    assert _mixed(same) == []


def test_scored_from_is_additive(probe, stored):
    # one clip, its reference in memory and from a lossless png: the scoring
    # keys are the same, only scored_from and the note tell them apart
    _, reference = stored
    frames = clip([a_face()] * 3 + [a_face(PERSON_B)] * 3, shots_of(3, 3))
    in_memory = fd.analyze_face_drift(frames, a_face(), samples_per_shot=3)
    from_file = fd.analyze_face_drift(frames, reference, samples_per_shot=3)
    for key in ("measurements", "findings", "rules_applied", "shots_source"):
        assert in_memory[key] == from_file[key]
    assert set(in_memory) == {
        "measurements",
        "findings",
        "rules_applied",
        "shots_source",
        "scored_from",
        "notes",
    }
