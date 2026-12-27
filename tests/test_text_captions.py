"""`text_overlay`'s `captions`: timed lines and transcripts over a clip (#2282)."""

import json
from unittest.mock import patch

import av
import pytest
from PIL import Image, ImageChops, ImageDraw

from dw.events import RunContext, activate_context, deactivate_context
from dw.media_types import AudioVideo
from dw.script_lines import SUSPECT_LEFT_OUT
from dw.step_cache import step_cache
from dw.task_domains import task_argument_errors
from dw.tasks import text_captions, text_layout
from dw.tasks.text_overlay import _draw_layer, text_overlay
from dw.validation import run_warning_check
from dw.workflow import Workflow
from tests.test_text_overlay import _file_facts, _still, _write_clip

LONG = " ".join(f"the quick brown fox jumps over lazy dog {n} and" for n in "abcdef")


def _line(text, start, end, **more):
    return {"text": text, "start": start, "end": end, **more}


ONE, TWO = _line("Hello there", 0.5, 1), _line("Goodbye now", 1.5, 2)


def _dark(count=24, fps=12, size=(320, 240)):
    return AudioVideo(
        [_still(size, "black") for _ in range(count)], None, None, fps=fps
    )


def _run(captions, media=None, **arguments):
    """(the frames, the warnings, the `_Style` of each layer drawn)."""
    events, drawn = [], []

    def spy(style, size):
        drawn.append(style)
        return _draw_layer(style, size)

    token = activate_context(RunContext(on_event=events.append))
    try:
        with patch("dw.tasks.text_overlay._draw_layer", side_effect=spy):
            result = text_overlay(media or _dark(), captions=captions, **arguments)
    finally:
        deactivate_context(token)
    warnings = [e["message"] for e in events if e.get("event") == "warning"]
    return list(result.frames), warnings, drawn


def _inked(frames):
    return [n for n, frame in enumerate(frames) if frame.convert("L").getbbox()]


def _errors(**arguments):
    step = {
        "name": "titled",
        "task": {
            "command": "text_overlay",
            "arguments": {"media": "clip.mp4", **arguments},
        },
    }
    return task_argument_errors({"id": "captions", "steps": [step]})


def _refused_at_both(words, argument, **arguments):
    (error,) = _errors(**arguments)
    assert words in error["message"]
    assert error["path"].rsplit(".", 1)[-1] == argument
    with pytest.raises(ValueError) as raised:
        text_overlay(_dark(), **arguments)
    assert str(raised.value) in error["message"]


class TestWhenTheyShow:
    def test_each_shows_in_its_own_window_only(self):
        frames, warnings, _ = _run([ONE, TWO])
        assert _inked(frames) == [*range(6, 12), *range(18, 24)]
        assert warnings == []

    def test_two_in_a_row_draw_different_text(self):
        """The drawn layer is kept between frames: at one frame size, the
        second caption must not come out as the first."""
        frames, _, drawn = _run([_line("Hello", 0, 1), _line("Goodbye", 1, 2)])
        assert [style.text for style in drawn] == ["Hello", "Goodbye"]
        assert ImageChops.difference(frames[11], frames[12]).getbbox()
        assert not ImageChops.difference(frames[0], frames[11]).getbbox()
        alone, _, _ = _run([_line("Goodbye", 1, 2)])
        assert not ImageChops.difference(frames[12], alone[12]).getbbox()

    def test_the_order_given_does_not_matter(self):
        _, warnings, drawn = _run([TWO, ONE])
        assert [style.text for style in drawn] == ["Hello there", "Goodbye now"]
        assert warnings == []

    def test_one_that_runs_into_the_next_ends_there(self):
        frames, warnings, _ = _run([_line("First", 0, 2), _line("Second", 1, 2)])
        alone, _, _ = _run([_line("Second", 1, 2)])
        assert not ImageChops.difference(frames[12], alone[12]).getbbox()
        (warning,) = warnings
        assert "ran into the next" in warning and "'First'" in warning

    @pytest.mark.parametrize("missed", [(5, 6), (0.01, 0.02), (1.2, 1.2)])
    def test_one_no_frame_shows_is_dropped_and_said(self, missed):
        frames, warnings, _ = _run([ONE, _line("Unseen", *missed)])
        assert _inked(frames) == list(range(6, 12))
        (warning,) = warnings
        assert "not drawn" in warning and "'Unseen'" in warning

    def test_none_to_show_fails_the_run(self):
        with pytest.raises(ValueError, match="none of the 1 .* 2 s long"):
            _run([_line("Late", 5, 6)])


class TestATranscript:
    @staticmethod
    def _transcript(*chunks):
        return {"text": "all of it", "chunks": list(chunks)}

    def test_it_is_read_like_a_list(self):
        listed, _, _ = _run([ONE, TWO])
        heard, warnings, _ = _run(self._transcript(ONE, TWO))
        assert warnings == []
        for a, b in zip(listed, heard):
            assert not ImageChops.difference(a, b).getbbox()

    @pytest.mark.parametrize("reason", SUSPECT_LEFT_OUT)
    def test_a_suspect_chunk_is_left_out_and_said(self, reason):
        bad = _line("Thank you", 0.5, 1, suspect=reason)
        frames, warnings, _ = _run(self._transcript(bad, TWO))
        assert _inked(frames) == list(range(18, 24))
        (warning,) = warnings
        assert reason in warning and "'Thank you'" in warning

    def test_the_four_reasons_and_not_long(self):
        assert set(SUSPECT_LEFT_OUT) == {
            "no_words",
            "repetition",
            "stock_phrase",
            "silent",
        }
        frames, warnings, _ = _run(
            self._transcript(_line("Slow words", 0.5, 1, suspect="long"))
        )
        assert _inked(frames) == list(range(6, 12))
        assert warnings == []

    def test_a_left_out_chunk_does_not_cut_the_one_before_it(self):
        bad = _line("la la", 0.75, 1, suspect="repetition")
        frames, _, _ = _run(self._transcript(ONE, bad))
        assert _inked(frames) == list(range(6, 12))

    def test_all_suspect_fails_the_run(self):
        with pytest.raises(ValueError, match="1 marked suspect"):
            _run(self._transcript(_line("x", 0, 1, suspect="silent")))

    def test_a_chunk_with_nothing_heard_is_skipped(self):
        frames, warnings, _ = _run(self._transcript(_line("", 0, 0.5), ONE))
        assert _inked(frames) == list(range(6, 12))
        assert warnings == []


class TestSizeAndLines:
    def test_the_size_is_a_twentieth_of_the_shorter_side(self):
        for size in ((320, 240), (240, 320)):
            _, _, drawn = _run([ONE, TWO], _dark(size=size))
            assert {style.font_size for style in drawn} == {12}

    def test_a_long_one_becomes_two_line_captions_that_share_its_time(self):
        frames, warnings, drawn = _run(
            [_line(LONG, 0, 2), _line("Bye", 2, 3)], _dark(36)
        )
        assert warnings == []
        assert _inked(frames) == list(range(36))
        *parts, last = drawn
        assert len(parts) > 1 and last.text == "Bye"
        assert {style.font_size for style in drawn} == {12}
        assert max(len(style.text.split("\n")) for style in parts) == 2
        assert " ".join(style.text for style in parts).split() == LONG.split()

    def test_the_time_is_shared_by_word_length(self):
        """Two pages of 6 and 2 letters over 2 s: the second starts at 1.5 s."""
        captions = [text_captions.Caption("aaa bbb cc", 0, 2)]
        frames = text_captions.caption_frames(
            "text_overlay", captions, lambda text: ["aaa\nbbb", "cc"], 12, 24
        )
        assert frames == {
            **dict.fromkeys(range(18), "aaa\nbbb"),
            **dict.fromkeys(range(18, 24), "cc"),
        }

    @pytest.mark.parametrize("overhang", [0, 7])
    def test_a_line_is_as_wide_as_its_ink(self, overhang):
        """An italic's ink starts left of the origin, where Pillow's wrap does
        not count it: a line may be as wide as the room, never wider."""
        draw = ImageDraw.Draw(Image.new("L", (1, 1)))
        font = text_layout.font_maker("text_overlay", None)(40)
        upright = font.getbbox

        def leaning(*args, **kwargs):
            left, *rest = upright(*args, **kwargs)
            return (left - overhang, *rest)

        font.getbbox = leaning

        def wrapped(width):
            def fits_room(block):
                box, _ = text_layout.layout(draw, block, font, 1.2, "center")
                return text_layout.fits(box, (width, 500))

            return text_layout.wrapped("jj  jj", font, width, fits_room)

        ink = upright("jj jj")[2] + overhang
        assert wrapped(ink) == ["jj jj"]
        assert wrapped(ink - 1) == ["jj\njj"]

    def test_a_region_one_line_high_takes_one_line_at_a_time(self):
        """Only a size that was asked for can leave no room for two."""
        box = {"x": 0, "y": 0.8, "w": 0.5, "h": 0.12}
        _, _, drawn = _run([_line(LONG, 0, 2)], position=box, font_size=20)
        assert len(drawn) > 2
        assert not any("\n" in style.text for style in drawn)

    def test_a_line_too_tall_for_its_region_is_split_not_refused(self):
        """Each word fits the height; the "A" and the "g" on one line do not."""
        box = {"x": 0, "y": 0.5, "w": 1, "h": 32 / 240}
        _, _, drawn = _run([_line("AAA ggg", 0, 2)], position=box, font_size=40)
        assert [style.text for style in drawn] == ["AAA", "ggg"]

    @pytest.mark.parametrize("position", ["top", "center", "bottom", "lower_third"])
    def test_a_long_one_stays_in_its_region(self, position):
        frames, _, _ = _run([_line(LONG, 0, 2)], position=position)
        first = {"top": 0, "center": 80}.get(position, 160)
        for frame in frames:
            left, top, right, bottom = frame.convert("L").getbbox()
            assert left >= 16 and right <= 304
            assert top >= first and bottom <= first + 80

    def test_a_wide_word_makes_every_caption_smaller(self):
        wide = _line("Incomprehensibilities" * 3, 0, 1)
        _, _, drawn = _run([wide, TWO])
        (size,) = {style.font_size for style in drawn}
        assert 1 <= size < 12

    def test_a_short_region_makes_them_smaller(self):
        box = {"x": 0, "y": 0.9, "w": 1, "h": 0.08}
        _, _, drawn = _run([ONE], position=box)
        assert drawn[0].font_size < 12

    def test_a_size_given_is_used_or_refused_by_word(self):
        _, _, drawn = _run([ONE, TWO], font_size=20)
        assert {style.font_size for style in drawn} == {20}
        with pytest.raises(ValueError, match="font_size 60 the word 'Goodbyeeeeeee'"):
            _run([_line("Oh no", 0, 1), _line("Goodbyeeeeeee", 1, 2)], font_size=60)

    def test_a_word_no_size_fits_is_refused(self):
        with pytest.raises(ValueError, match="the word 'x+' does not fit even"):
            _run([_line("x" * 2000, 0, 1)])

    def test_the_other_arguments_apply(self):
        frames, _, _ = _run(
            [ONE], color="#ff0000", band={"width": "frame", "color": "#0000ff"}
        )
        left, _, right, _ = frames[6].getbbox()
        assert (left, right) == (0, 320)
        red, _, blue = frames[6].split()
        assert red.getextrema()[1] > 200 and blue.getextrema()[1] > 100


class TestRefusals:
    @pytest.mark.parametrize(
        "captions, words",
        [
            ([], "at least one entry"),
            ({"text": "", "chunks": []}, "at least one entry"),
            ("just words", "as a list of"),
            ({"text": "words"}, "'timestamps'"),
            ([ONE, "words"], "captions[1]"),
            ([ONE, {"start": 1, "end": 2}], "'text' to draw in captions[1]"),
            ([_line("  ", 0, 1)], "'text' to draw in captions[0]"),
            ([{"text": "x", "end": 1}], "captions[0] to have 'start'"),
            ([{"text": "x", "start": 1}], "captions[0] to have 'end'"),
            ([_line("x", "soon", 1)], "captions[0].start"),
            ([_line("x", -1, 1)], "captions[0].start"),
            ([ONE, _line("x", 2, 1)], "captions[1] ends at 1 s, before it starts"),
            ({"chunks": [_line("x", 2, 1)]}, "captions.chunks[0] ends at 1 s"),
        ],
    )
    def test_bad_captions_are_refused_at_both(self, captions, words):
        _refused_at_both(words, "captions", captions=captions)

    def test_exactly_one_of_text_and_captions(self):
        _refused_at_both("exactly one of", "captions", text="Hi", captions=[ONE])
        _refused_at_both("got neither", "text")
        (error,) = _errors(text="Hi", captions="previous_result:transcribe")
        assert "exactly one of" in error["message"]

    @pytest.mark.parametrize("name", ["start_seconds", "end_seconds", "fade_seconds"])
    def test_the_timing_of_a_text_is_refused(self, name):
        _refused_at_both(f"no '{name}'", name, captions=[ONE], **{name: 0.25})

    def test_no_fade_is_what_captions_have(self):
        assert _errors(captions=[ONE], fade_seconds=0) == []
        assert _inked(_run([ONE], fade_seconds=0)[0]) == list(range(6, 12))

    def test_a_reference_is_left_to_the_run(self):
        assert _errors(captions="previous_result:transcribe") == []
        assert _errors(captions=["previous_result:line", ONE]) == []

    def test_captions_need_a_clip_with_a_rate(self):
        with pytest.raises(ValueError, match="'captions' only over a clip.*still"):
            text_overlay(_still(), captions=[ONE])
        with pytest.raises(ValueError, match="no frame rate"):
            text_overlay(_dark(fps=None), captions=[ONE])


class TestANullVariable:
    """`text` is one of two since #2282, so its command's own check says it is
    missing. A document whose `text` variable has no value yet still saves."""

    DEFINITION = {
        "id": "titles",
        "variables": {"title": None},
        "steps": [
            {
                "name": "titled",
                "task": {
                    "command": "text_overlay",
                    "arguments": {
                        "media": "previous_result:cut",
                        "text": "variable:title",
                    },
                },
                "result": {"content_type": "video/mp4"},
            }
        ],
    }

    def _workflow(self, tmp_path):
        path = tmp_path / "titles.json"
        definition = json.loads(json.dumps(self.DEFINITION))
        definition["steps"].insert(
            0,
            {
                "name": "cut",
                "task": {"command": "load_video", "arguments": {"video": "a.mp4"}},
            },
        )
        return Workflow(definition, str(tmp_path / "out"), str(path))

    @staticmethod
    def _about_text(entries):
        return [entry for entry in entries if "needs 'text'" in str(entry)]

    def test_it_is_a_warning_until_a_run_leaves_it_out(self, tmp_path):
        workflow = self._workflow(tmp_path)
        assert self._about_text(workflow.validation_errors()) == []
        (warning,) = self._about_text(
            run_warning_check(workflow, "null_variable_argument_warnings", None)
        )
        assert "variable 'title'" in warning
        (error,) = self._about_text(workflow.validation_errors({}))
        assert error["variable"] == "title"
        given = workflow.validation_errors({"title": "Home"})
        assert self._about_text(given) == []


class TestThroughAWorkflow:
    """The real path: validate, run and read back what was saved."""

    @pytest.fixture(autouse=True)
    def beside_the_media(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        _write_clip(tmp_path / "clip.mp4")

    def _caption(self, tmp_path, captions, before=()):
        step = {
            "name": "captioned",
            "task": {
                "command": "text_overlay",
                "arguments": {"media": "clip.mp4", "captions": captions},
            },
            "result": {"content_type": "video/mp4"},
        }
        out = tmp_path / "out"
        definition = {"id": "captions", "steps": [*before, step]}
        workflow = Workflow(definition, str(out), str(tmp_path / "captions.json"))
        assert workflow.validation_errors({}) == []
        events = []
        step_cache.clear()
        workflow.run({}, context=RunContext(on_event=events.append))
        (saved,) = out.rglob("*.mp4")
        with av.open(str(saved)) as container:
            peaks = [
                int(frame.to_ndarray(format="rgb24").max())
                for frame in container.decode(video=0)
            ]
        facts, source = _file_facts(saved), _file_facts(tmp_path / "clip.mp4")
        assert facts[:2] == source[:2]
        assert facts[3] == pytest.approx(source[3], abs=0.2)
        warnings = [e["message"] for e in events if e.get("event") == "warning"]
        return [n for n, peak in enumerate(peaks) if peak > 200], warnings

    def test_a_list(self, tmp_path):
        """12 frames at 8 fps."""
        captions = [_line("Hello", 0.25, 0.5), _line("Goodbye", 1, 1.25)]
        assert self._caption(tmp_path, captions) == ([2, 3, 8, 9], [])

    def test_a_whole_transcript_from_an_earlier_step(self, tmp_path):
        heard = {
            "text": "Hello Thank you Goodbye",
            "chunks": [
                _line("Hello", 0.25, 0.5),
                _line("Thank you", 0.5, 0.75, suspect="stock_phrase"),
                _line("Goodbye", 1, 1.25),
            ],
        }
        transcribe = {
            "name": "transcribe",
            "task": {
                "command": "transcribe_audio",
                "arguments": {"audio": "clip.mp4", "timestamps": "segment"},
            },
            "result": {"content_type": "application/json", "save": False},
        }
        with patch(
            "dw.tasks.audio_transcription.transcribe_audio", return_value=heard
        ) as transcribed:
            shown, warnings = self._caption(
                tmp_path, "previous_result:transcribe", [transcribe]
            )
        transcribed.assert_called_once()
        assert shown == [2, 3, 8, 9]
        (warning,) = warnings
        assert "stock_phrase" in warning
