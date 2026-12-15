"""A shot marked `quiet_by_design: true` is left out of the level rules (#1968).

`shot_level_spread` leaves it out of its loudest/quietest pick,
`seam_level_step` skips every seam touching it, both list what they left out
in `rules_skipped`, and concat_videos' inner_level_step warning (the
join-time twin, sharing the threshold) leaves it out too. Every probe call is
the real function over synthetic media, no mocks.
"""

import copy
import json

import numpy

from dw.events import RunContext, activate_context, deactivate_context
from dw.media_types import AudioVideo
from dw.server.assess import assess
from dw.shots import is_quiet_by_design
from dw.tasks.assess import analyze_seams, analyze_shots
from dw.tasks.concat_videos import concat_videos
from tests.test_assess import cut_shots, make_frames, make_tone
from tests.test_concat_videos import audio_video
from tests.test_server_assess import FRAMES_PER_SHOT, SAMPLES_PER_SHOT, write_cut

FPS = 24
SAMPLE_RATE = 48000
FRAMES = 24
SAMPLES = SAMPLE_RATE * FRAMES // FPS


def _cut(amplitudes):
    """A hard-cut video, one steady tone level per shot, and its records."""
    frames, tracks = [], []
    for index, amplitude in enumerate(amplitudes):
        frames.extend(make_frames(FRAMES, base_grey=120, noise=3.0, seed=index))
        tracks.append(make_tone(SAMPLES, SAMPLE_RATE, amplitude=amplitude))
    shots = cut_shots([f"s{i}" for i in range(len(amplitudes))], FRAMES, SAMPLES)
    video = AudioVideo(
        frames, numpy.concatenate(tracks, axis=1), SAMPLE_RATE, fps=FPS, shots=shots
    )
    return video, shots


def _marked(shots, *indices):
    shots = copy.deepcopy(shots)
    for index in indices:
        shots[index]["quiet_by_design"] = True
    return shots


def _rules(answer, rule):
    return [found for found in answer["findings"] if found["rule"] == rule]


def _skipped(answer, rule):
    return [
        skipped
        for skipped in answer["rules_skipped"]
        if skipped["rule"] == rule and skipped.get("reason") == "quiet_by_design"
    ]


class TestTheFlag:
    def test_only_a_literal_true_marks_a_shot(self):
        assert is_quiet_by_design({"quiet_by_design": True})
        assert not is_quiet_by_design({"quiet_by_design": "true"})
        assert not is_quiet_by_design({"quiet_by_design": 1})
        assert not is_quiet_by_design({})
        assert not is_quiet_by_design(None)


class TestAMarkedQuietShot:
    """Two shots at one level and a closing shot ~20 dB under them."""

    AMPLITUDES = [0.2, 0.2, 0.02]

    def test_unmarked_the_cut_fires_both_rules(self):
        video, shots = _cut(self.AMPLITUDES)

        spread = analyze_shots(video, shots=shots)
        seams = analyze_seams(video, shots=shots)

        assert len(_rules(spread, "shot_level_spread")) == 1
        assert [f["at"]["seam"] for f in _rules(seams, "seam_level_step")] == [2]
        assert not _skipped(spread, "shot_level_spread")
        assert not _skipped(seams, "seam_level_step")

    def test_marked_it_fires_neither_and_says_what_it_left_out(self):
        video, shots = _cut(self.AMPLITUDES)
        marked = _marked(shots, 2)

        spread = analyze_shots(video, shots=marked)
        seams = analyze_seams(video, shots=marked)

        assert not _rules(spread, "shot_level_spread")
        assert not _rules(seams, "seam_level_step")
        assert _skipped(spread, "shot_level_spread") == [
            {
                "rule": "shot_level_spread",
                "reason": "quiet_by_design",
                "shots": [{"index": 2, "name": "s2"}],
            }
        ]
        assert _skipped(seams, "seam_level_step") == [
            {"rule": "seam_level_step", "reason": "quiet_by_design", "seams": [2]}
        ]
        # Both rules still ran on the unmarked shots and seam 1
        assert "shot_level_spread" in spread["rules_applied"]
        assert "seam_level_step" in seams["rules_applied"]
        # The measures are unchanged: the cut's whole spread and seam 2's step
        assert spread["rms_range_db"] >= 6.0
        assert seams["seams"][1]["level_step_db"] > 3.0
        json.dumps(spread)
        json.dumps(seams)

    def test_a_marked_shot_in_the_middle_skips_both_its_seams(self):
        video, shots = _cut([0.2, 0.02, 0.2, 0.2])

        seams = analyze_seams(video, shots=_marked(shots, 1))

        assert not _rules(seams, "seam_level_step")
        assert _skipped(seams, "seam_level_step")[0]["seams"] == [1, 2]
        assert "seam_level_step" in seams["rules_applied"]

    def test_the_mark_does_not_blanket_an_unmarked_loud_quiet_pair(self):
        video, shots = _cut([0.5, 0.1, 0.1, 0.02])
        marked = _marked(shots, 3)

        spread = analyze_shots(video, shots=marked)
        seams = analyze_seams(video, shots=marked)

        found = _rules(spread, "shot_level_spread")
        assert len(found) == 1
        assert found[0]["at"]["indices"] == [0, 1]
        assert 3 not in found[0]["at"]["indices"]
        assert [f["at"]["seam"] for f in _rules(seams, "seam_level_step")] == [1]
        assert _skipped(seams, "seam_level_step")[0]["seams"] == [3]

    def test_the_mark_rides_on_the_video_s_own_shots_too(self):
        video, shots = _cut(self.AMPLITUDES)
        video.shots = _marked(shots, 2)

        spread = analyze_shots(video)
        seams = analyze_seams(video)

        assert spread["shots_source"] == "artifact"
        assert not _rules(spread, "shot_level_spread")
        assert not _rules(seams, "seam_level_step")


class TestTwoShotsOneMarked:
    def test_the_spread_is_skipped_not_passed(self):
        video, shots = _cut([0.2, 0.02])
        marked = _marked(shots, 1)

        spread = analyze_shots(video, shots=marked)
        seams = analyze_seams(video, shots=marked)

        assert "shot_level_spread" not in spread["rules_applied"]
        assert _skipped(spread, "shot_level_spread")[0]["shots"] == [
            {"index": 1, "name": "s1"}
        ]
        assert not _rules(spread, "shot_level_spread")
        # Its only seam touches the marked shot: measured nowhere
        assert "seam_level_step" not in seams["rules_applied"]
        assert _skipped(seams, "seam_level_step")[0]["seams"] == [1]

    def test_unmarked_the_same_pair_fires_both(self):
        video, shots = _cut([0.2, 0.02])

        assert _rules(analyze_shots(video, shots=shots), "shot_level_spread")
        assert _rules(analyze_seams(video, shots=shots), "seam_level_step")


class TestJoinTimeAgrees:
    """concat_videos' inner_level_step and assess's seam_level_step read the
    same mark on the same joined input (#1368's shared threshold)."""

    @staticmethod
    def _join_warnings(inner):
        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            outer = concat_videos([inner, audio_video(4, 0.3)], match_levels="rms")
        finally:
            deactivate_context(token)
        return outer, [e for e in events if e.get("kind") == "inner_level_step"]

    def test_unmarked_both_warn(self):
        inner = concat_videos([audio_video(4, 0.5), audio_video(4, 0.1)])
        inner.fps = 4

        _outer, warnings = self._join_warnings(inner)

        assert warnings
        assert _rules(analyze_seams(inner), "seam_level_step")

    def test_marked_neither_warns_and_the_mark_survives_the_join(self):
        inner = concat_videos([audio_video(4, 0.5), audio_video(4, 0.1)])
        inner.fps = 4
        inner.shots[1]["quiet_by_design"] = True

        outer, warnings = self._join_warnings(inner)

        assert not warnings
        assert not _rules(analyze_seams(inner), "seam_level_step")
        assert [is_quiet_by_design(shot) for shot in outer.shots] == [
            False,
            True,
            False,
        ]


class TestTheServerMergeCarriesIt:
    def test_assess_lists_the_skips_under_their_probe(self, tmp_path):
        path = tmp_path / "cut.mp4"
        write_cut(path, [0.2, 0.2, 0.02])
        shots = cut_shots(["a", "b", "c"], FRAMES_PER_SHOT, SAMPLES_PER_SHOT)

        plain = assess(path, "video", shots)
        marked = assess(path, "video", _marked(shots, 2))

        plain_rules = {found["rule"] for found in plain["findings"]}
        assert {"shot_level_spread", "seam_level_step"} <= plain_rules
        marked_rules = {found["rule"] for found in marked["findings"]}
        assert not {"shot_level_spread", "seam_level_step"} & marked_rules
        skipped = [
            s for s in marked["rules_skipped"] if s.get("reason") == "quiet_by_design"
        ]
        assert {(s["probe"], s["rule"]) for s in skipped} == {
            ("analyze_shots", "shot_level_spread"),
            ("analyze_seams", "seam_level_step"),
        }
