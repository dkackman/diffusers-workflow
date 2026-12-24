"""Tests for transcribe_audio task."""

from dw.script_lines import rewound_copies
from dw.security import SecurityError
import unittest
from unittest.mock import patch, MagicMock

import numpy

from dw.tasks import audio_transcription

from dw.tasks.audio_transcription import (
    transcribe_audio,
    WHISPER_DEFAULT_MODEL,
    _ASR_SAMPLE_RATE,
)


class TestTranscribeAudio(unittest.TestCase):
    """Tests for the transcribe_audio function.

    hf_pipeline is a module-level import in audio_transcription.py (like
    text_generation.py's), so it is patched as that module's attribute.
    """

    def _waveform(self, channels=1, seconds=1.0, sample_rate=16000):
        samples = int(seconds * sample_rate)
        tone = numpy.zeros((channels, samples), dtype=numpy.float32)
        return tone, sample_rate

    def _voiced(self, seconds=1.0, sample_rate=16000):
        """A waveform loud throughout, so no chunk of it is marked silent."""
        tone, rate = self._waveform(seconds=seconds, sample_rate=sample_rate)
        tone[0] = 0.3 * numpy.sin(
            2 * numpy.pi * 220 * numpy.arange(tone.shape[1]) / rate
        )
        return tone, rate

    def _mock_pipe(
        self, mock_pipeline, text="hello world", kind="seq2seq_whisper", chunks=None
    ):
        pipe = MagicMock()
        pipe.type = kind
        result = {"text": text}
        if chunks is not None:
            result["chunks"] = chunks
        pipe.return_value = result
        mock_pipeline.return_value = pipe
        return pipe

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_returns_transcript_string(self, mock_pipeline):
        self._mock_pipe(mock_pipeline, "testing 1 2 3")
        waveform, rate = self._waveform()

        result = transcribe_audio(waveform, device="cpu", sample_rate=rate)

        self.assertEqual(result, "testing 1 2 3")
        mock_pipeline.assert_called_once()

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_builds_an_asr_pipeline_with_default_model(self, mock_pipeline):
        self._mock_pipe(mock_pipeline)
        waveform, rate = self._waveform()

        transcribe_audio(waveform, device="cpu", sample_rate=rate)

        self.assertEqual(mock_pipeline.call_args[0][0], "automatic-speech-recognition")
        self.assertEqual(mock_pipeline.call_args[1]["model"], WHISPER_DEFAULT_MODEL)

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_custom_model_name(self, mock_pipeline):
        self._mock_pipe(mock_pipeline)
        waveform, rate = self._waveform()

        transcribe_audio(
            waveform, device="cpu", sample_rate=rate, model_name="openai/whisper-tiny"
        )

        self.assertEqual(mock_pipeline.call_args[1]["model"], "openai/whisper-tiny")

    @patch.object(audio_transcription, "hf_pipeline")
    @patch.object(audio_transcription, "validate_model_name")
    def test_the_model_name_is_checked_again_at_run_time(self, check, mock_pipeline):
        # A name that arrives by previous_result: is deferred at validate, so
        # the location policy's refusal has to stop the load here
        check.side_effect = SecurityError("outside every root")
        self._mock_pipe(mock_pipeline)
        waveform, rate = self._waveform()

        with self.assertRaises(SecurityError):
            transcribe_audio(
                waveform, device="cpu", sample_rate=rate, model_name="/etc"
            )
        check.assert_called_once_with("/etc")
        mock_pipeline.assert_not_called()

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_downmixes_stereo_to_mono(self, mock_pipeline):
        pipe = self._mock_pipe(mock_pipeline)
        waveform, rate = self._waveform(channels=2)

        transcribe_audio(waveform, device="cpu", sample_rate=rate)

        fed = pipe.call_args[0][0]
        self.assertEqual(fed["raw"].ndim, 1)

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_a_clip_over_thirty_seconds_asks_for_timestamps(self, mock_pipeline):
        # Whisper refuses more than 30 s of audio ("more than 3000 mel input
        # features") unless it predicts timestamps - so a 110 s song failed
        pipe = self._mock_pipe(mock_pipeline)
        waveform, rate = self._waveform(seconds=31.0)

        transcribe_audio(waveform, device="cpu", sample_rate=rate)

        self.assertIs(pipe.call_args.kwargs.get("return_timestamps"), True)

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_a_long_clip_on_a_ctc_model_does_not_ask_for_timestamps(
        self, mock_pipeline
    ):
        # transformers raises for a CTC model unless return_timestamps is
        # "char" or "word"; a CTC model has no 30 s window to stitch anyway
        pipe = self._mock_pipe(mock_pipeline, kind="ctc")
        waveform, rate = self._waveform(seconds=31.0)

        transcribe_audio(waveform, device="cpu", sample_rate=rate)

        self.assertNotIn("return_timestamps", pipe.call_args.kwargs)

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_a_short_clip_on_whisper_still_asks_for_timestamps(self, mock_pipeline):
        # Without return_timestamps, Whisper's decoder can emit an early
        # end-of-text after a pause between lines and truncate a well-under-
        # 30s multi-line clip (#559) - so plain mode asks for timestamps
        # internally too, on every Whisper call regardless of length
        pipe = self._mock_pipe(mock_pipeline)
        waveform, rate = self._waveform(seconds=5.0)

        transcribe_audio(waveform, device="cpu", sample_rate=rate)

        self.assertIs(pipe.call_args.kwargs.get("return_timestamps"), True)

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_a_short_clip_on_a_ctc_model_does_not_ask_for_timestamps(
        self, mock_pipeline
    ):
        pipe = self._mock_pipe(mock_pipeline, kind="ctc")
        waveform, rate = self._waveform(seconds=5.0)

        transcribe_audio(waveform, device="cpu", sample_rate=rate)

        self.assertNotIn("return_timestamps", pipe.call_args.kwargs)

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_plain_mode_returns_full_text_across_a_pause(self, mock_pipeline):
        # The real-world repro (#559): a joined clip with silence between
        # three spoken lines. The timestamped decode path already returns
        # every line in `text`; plain mode must return the same text, not
        # just the first line before the pause.
        self._mock_pipe(
            mock_pipeline,
            "I never touched the pistachio. Spoon was in your sink, Hal. "
            "Pistachio on the handle.",
            chunks=[
                {"text": "I never touched the pistachio.", "timestamp": (0.0, 2.0)},
                {"text": "Spoon was in your sink, Hal.", "timestamp": (2.0, 4.0)},
                {"text": "Pistachio on the handle.", "timestamp": (4.0, 7.0)},
            ],
        )
        waveform, rate = self._waveform(seconds=6.8)

        result = transcribe_audio(waveform, device="cpu", sample_rate=rate)

        self.assertEqual(
            result,
            "I never touched the pistachio. Spoon was in your sink, Hal. "
            "Pistachio on the handle.",
        )

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_resamples_to_16khz(self, mock_pipeline):
        pipe = self._mock_pipe(mock_pipeline)
        waveform, rate = self._waveform(sample_rate=44100)

        transcribe_audio(waveform, device="cpu", sample_rate=rate)

        fed = pipe.call_args[0][0]
        self.assertEqual(fed["sampling_rate"], _ASR_SAMPLE_RATE)

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_strips_whitespace(self, mock_pipeline):
        self._mock_pipe(mock_pipeline, "  spaced out  ")
        waveform, rate = self._waveform()

        result = transcribe_audio(waveform, device="cpu", sample_rate=rate)

        self.assertEqual(result, "spaced out")

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_timestamps_word_requests_word_level_and_returns_chunks(
        self, mock_pipeline
    ):
        pipe = self._mock_pipe(
            mock_pipeline,
            "hello world",
            chunks=[
                {"text": " hello", "timestamp": (0.0, 0.5)},
                {"text": " world", "timestamp": (0.5, 1.0)},
            ],
        )
        waveform, rate = self._voiced()

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="word"
        )

        self.assertEqual(pipe.call_args.kwargs.get("return_timestamps"), "word")
        self.assertEqual(result["text"], "hello world")
        self.assertEqual(
            result["chunks"],
            [
                {"start": 0.0, "end": 0.5, "text": "hello"},
                {"start": 0.5, "end": 1.0, "text": "world"},
            ],
        )

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_word_bounds_exclude_leading_inner_and_trailing_silence(
        self, mock_pipeline
    ):
        # #661: Whisper's word times absorb silence - first word from 0.0,
        # last to the clip end, a word after a pause swallowing the pause.
        # Real waveform: speech at 1.0-1.4 s and 2.4-2.8 s in a 4 s clip.
        waveform, rate = self._waveform(seconds=4.0)
        t = numpy.arange(int(0.4 * rate)) / rate
        burst = (0.3 * numpy.sin(2 * numpy.pi * 220 * t)).astype(numpy.float32)
        waveform[0, 16000 : 16000 + len(burst)] = burst
        waveform[0, 38400 : 38400 + len(burst)] = burst
        self._mock_pipe(
            mock_pipeline,
            "I please",
            chunks=[
                {"text": " I", "timestamp": (0.0, 2.0)},
                {"text": " please", "timestamp": (2.0, 4.0)},
            ],
        )

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="word"
        )

        first, last = result["chunks"]
        self.assertAlmostEqual(first["start"], 1.0, delta=0.05)
        self.assertAlmostEqual(first["end"], 1.4, delta=0.05)
        self.assertAlmostEqual(last["start"], 2.4, delta=0.05)
        self.assertAlmostEqual(last["end"], 2.8, delta=0.05)

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_a_word_span_covering_its_neighbours_onset_shrinks_to_its_own_sound(
        self, mock_pipeline
    ):
        # #661 "please": the span runs from the tail of "so" across a pause
        # and a short sound to the onset of the next word. Speech at 0.5-1.0
        # (so), 1.5-1.7 (please), 2.2-3.0 (next); the word spans 0.8-2.3.
        waveform, rate = self._waveform(seconds=3.0)
        for lo, hi in ((0.5, 1.0), (1.5, 1.7), (2.2, 3.0)):
            t = numpy.arange(int((hi - lo) * rate)) / rate
            tone = (0.3 * numpy.sin(2 * numpy.pi * 220 * t)).astype(numpy.float32)
            waveform[0, int(lo * rate) : int(lo * rate) + len(tone)] = tone
        self._mock_pipe(
            mock_pipeline,
            "so please next",
            chunks=[
                {"text": " so", "timestamp": (0.0, 0.8)},
                {"text": " please", "timestamp": (0.8, 2.3)},
                {"text": " next", "timestamp": (2.3, 3.0)},
            ],
        )

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="word"
        )

        please = result["chunks"][1]
        self.assertAlmostEqual(please["start"], 1.5, delta=0.05)
        self.assertAlmostEqual(please["end"], 1.7, delta=0.05)

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_segment_bounds_are_left_as_whisper_gave_them(self, mock_pipeline):
        waveform, rate = self._waveform(seconds=2.0)
        waveform[0, 16000:20000] = 0.3
        self._mock_pipe(
            mock_pipeline, "x", chunks=[{"text": "x", "timestamp": (0.0, 2.0)}]
        )

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="segment"
        )

        self.assertEqual(result["chunks"], [{"start": 0.0, "end": 2.0, "text": "x"}])

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_timestamps_segment_requests_true_and_returns_chunks(self, mock_pipeline):
        pipe = self._mock_pipe(
            mock_pipeline,
            "hello world",
            chunks=[{"text": "hello world", "timestamp": (0.0, 1.0)}],
        )
        waveform, rate = self._voiced()

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="segment"
        )

        self.assertIs(pipe.call_args.kwargs.get("return_timestamps"), True)
        self.assertEqual(
            result["chunks"], [{"start": 0.0, "end": 1.0, "text": "hello world"}]
        )

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_an_open_ended_last_chunk_ends_at_the_clips_duration(self, mock_pipeline):
        # #488: Whisper leaves the last chunk's end None when the clip stops
        # inside a line, and attribute_voices refused the whole transcript
        # on it - the clip's own duration is where that chunk ends
        self._mock_pipe(
            mock_pipeline,
            "first line cut off",
            chunks=[
                {"text": " first line", "timestamp": (0.0, 2.0)},
                {"text": " cut off", "timestamp": (2.5, None)},
            ],
        )
        waveform, rate = self._voiced(seconds=4.0)

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="segment"
        )

        self.assertEqual(
            result["chunks"],
            [
                {"start": 0.0, "end": 2.0, "text": "first line"},
                {"start": 2.5, "end": 4.0, "text": "cut off"},
            ],
        )

    @patch.object(audio_transcription, "hf_pipeline")
    def test_a_word_over_silence_is_marked_silent_not_dropped(self, mock_pipeline):
        # #822: end credits Whisper invents over a fade. 3 s voiced, 3 s silent
        waveform, rate = self._voiced(seconds=6.0)
        waveform[0, 48000:] = 0.0
        self._mock_pipe(
            mock_pipeline,
            "la credits",
            chunks=[
                {"text": " la", "timestamp": (0.5, 1.0)},
                {"text": " credits", "timestamp": (4.0, 5.0)},
            ],
        )

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="word"
        )

        la, credits = result["chunks"]
        self.assertNotIn("suspect", la)
        self.assertEqual(credits["suspect"], "silent")
        self.assertEqual(credits["text"], "credits")

    @patch.object(audio_transcription, "hf_pipeline")
    def test_a_near_silent_clip_with_bleed_is_marked_silent(self, mock_pipeline):
        # #1135: a voiceless vocals stem - music bleed peaking at -27 dBFS,
        # mean about -46 - and Whisper's stock "Thank you for watching"
        waveform, rate = self._voiced(seconds=5.0)
        waveform = waveform * 0.0
        waveform[0, 1000:1800] = 0.045  # a short -27 dBFS burst, mean far lower
        self._mock_pipe(
            mock_pipeline,
            "Thank you very much for watching.",
            chunks=[
                {"text": " Thank you very much for watching.", "timestamp": (0.0, 5.0)}
            ],
        )

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="segment"
        )

        self.assertEqual(result["chunks"][0]["suspect"], "silent")

    @patch.object(audio_transcription, "hf_pipeline")
    def test_a_stock_outro_over_a_loud_clip_is_marked_stock_phrase(self, mock_pipeline):
        # #1136: music at a normal level, Whisper's stock outro
        waveform, rate = self._voiced(seconds=5.0)
        self._mock_pipe(
            mock_pipeline,
            "Thank you very much for watching.",
            chunks=[
                {"text": " Thank you very much for watching.", "timestamp": (0.0, 5.0)},
            ],
        )

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="segment"
        )

        self.assertEqual(result["chunks"][0]["suspect"], "stock_phrase")

    @patch.object(audio_transcription, "hf_pipeline")
    def test_word_mode_stock_outro_marks_every_word(self, mock_pipeline):
        # #1136: a word chunk is one word; the sentence is the phrase
        waveform, rate = self._voiced(seconds=5.0)
        words = ["Thank", "you", "very", "much", "for", "watching."]
        self._mock_pipe(
            mock_pipeline,
            " ".join(words),
            chunks=[
                {"text": f" {w}", "timestamp": (i * 0.8, i * 0.8 + 0.8)}
                for i, w in enumerate(words)
            ],
        )

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="word"
        )

        self.assertEqual(
            [c.get("suspect") for c in result["chunks"]], ["stock_phrase"] * 6
        )

    @patch.object(audio_transcription, "hf_pipeline")
    def test_word_mode_line_containing_stock_phrase_is_not_marked(self, mock_pipeline):
        waveform, rate = self._voiced(seconds=5.0)
        words = ["He", "said", "thank", "you", "for", "watching", "me."]
        self._mock_pipe(
            mock_pipeline,
            " ".join(words),
            chunks=[
                {"text": f" {w}", "timestamp": (i * 0.8, i * 0.8 + 0.8)}
                for i, w in enumerate(words)
            ],
        )

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="word"
        )

        self.assertTrue(all("suspect" not in c for c in result["chunks"]))

    @patch.object(audio_transcription, "hf_pipeline")
    def test_a_five_word_loop_and_its_duplicate_chunks_are_marked_repetition(
        self, mock_pipeline
    ):
        # #1138: "I love you so much" x N, decoded again over the same span
        waveform, rate = self._voiced(seconds=8.0)
        loop = "I love you so much, " * 20 + "See you in the next video."
        self._mock_pipe(
            mock_pipeline,
            loop,
            chunks=[
                {"text": loop, "timestamp": (0.0, 7.0)},
                {"text": loop, "timestamp": (0.08, 7.08)},
                {"text": "A different line.", "timestamp": (7.1, 7.9)},
            ],
        )

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="segment"
        )

        self.assertEqual(result["chunks"][0]["suspect"], "repetition")
        self.assertEqual(result["chunks"][1]["suspect"], "repetition")

    @patch.object(audio_transcription, "hf_pipeline")
    def test_suspect_and_check_script_agree_on_a_decoded_again_chunk(
        self, mock_pipeline
    ):
        # #2138: one rule. A copy over most of the span is a copy in both, one
        # overlapping by less than half is heard speech in both
        waveform, rate = self._voiced(seconds=4.0)
        chunks = [
            {"text": "Hello there.", "timestamp": (0.0, 2.0)},
            {"text": "Something else.", "timestamp": (2.0, 3.0)},
            {"text": "Hello there.", "timestamp": (0.5, 2.5)},
            {"text": "Something else.", "timestamp": (2.8, 4.0)},
        ]
        self._mock_pipe(mock_pipeline, "Hello there.", chunks=chunks)

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="segment"
        )

        marked = [i for i, c in enumerate(result["chunks"]) if c.get("suspect")]
        self.assertEqual(marked, [2])
        self.assertEqual(rewound_copies(result["chunks"]), {2})

    @patch.object(audio_transcription, "hf_pipeline")
    def test_a_repeat_of_an_earlier_line_over_another_span_is_not_marked(
        self, mock_pipeline
    ):
        waveform, rate = self._voiced(seconds=6.0)
        self._mock_pipe(
            mock_pipeline,
            "Hello there. Hello there.",
            chunks=[
                {"text": "Hello there.", "timestamp": (0.0, 2.0)},
                {"text": "Hello there.", "timestamp": (3.0, 5.0)},
            ],
        )

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="segment"
        )

        self.assertNotIn("suspect", result["chunks"][1])

    @patch.object(audio_transcription, "hf_pipeline")
    def test_a_line_containing_a_stock_phrase_is_not_marked(self, mock_pipeline):
        waveform, rate = self._voiced(seconds=5.0)
        self._mock_pipe(
            mock_pipeline,
            "He said thank you for watching me.",
            chunks=[
                {
                    "text": " He said thank you for watching me.",
                    "timestamp": (0.0, 5.0),
                },
            ],
        )

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="segment"
        )

        self.assertNotIn("suspect", result["chunks"][0])

    @patch.object(audio_transcription, "hf_pipeline")
    def test_a_voiced_word_over_two_seconds_is_marked_long(self, mock_pipeline):
        waveform, rate = self._voiced(seconds=6.0)
        self._mock_pipe(
            mock_pipeline,
            "Union fine",
            chunks=[
                {"text": " Union", "timestamp": (0.0, 4.0)},
                {"text": " fine", "timestamp": (4.0, 5.0)},
            ],
        )

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="word"
        )

        self.assertEqual([c.get("suspect") for c in result["chunks"]], ["long", None])

    @patch.object(audio_transcription, "hf_pipeline")
    def test_a_repetition_loop_is_marked_however_loud(self, mock_pipeline):
        # #822 bounce: Whisper's "I'm sorry, I'm sorry, ..." over a fade on
        # the vocal stem, loud enough to pass the floor
        waveform, rate = self._voiced(seconds=8.0)
        waveform[0, int(5.2 * rate) :] = 0.0  # no tail for a resumed pass
        loop = [
            {"text": f" {word}", "timestamp": (2.0 + i * 0.2, 2.2 + i * 0.2)}
            for i, word in enumerate(["I'm", "sorry,"] * 8)
        ]
        self._mock_pipe(
            mock_pipeline,
            "Union I'm sorry",
            chunks=[{"text": " Union", "timestamp": (0.5, 1.0)}] + loop,
        )

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="word"
        )

        marks = [c.get("suspect") for c in result["chunks"]]
        self.assertEqual(marks, [None] + ["repetition"] * 16)

    @patch.object(audio_transcription, "hf_pipeline")
    def test_a_chunk_with_no_word_is_marked_no_words(self, mock_pipeline):
        # #822 bounce: '—' chunks over the intro, where the vocal stem's
        # leakage keeps the span above the floor
        waveform, rate = self._voiced(seconds=6.0)
        waveform[0, int(3.5 * rate) :] = 0.0  # no tail for a resumed pass
        self._mock_pipe(
            mock_pipeline,
            "— — Union",
            chunks=[
                {"text": " —", "timestamp": (0.0, 0.36)},
                {"text": " —", "timestamp": (1.0, 1.0)},
                {"text": " Union", "timestamp": (3.0, 3.5)},
            ],
        )

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="segment"
        )

        marks = [c.get("suspect") for c in result["chunks"]]
        self.assertEqual(marks, ["no_words", "no_words", None])

    @patch.object(audio_transcription, "hf_pipeline")
    def test_a_long_segment_is_not_marked_long(self, mock_pipeline):
        waveform, rate = self._voiced(seconds=6.0)
        self._mock_pipe(
            mock_pipeline,
            "a line",
            chunks=[{"text": "a line", "timestamp": (0.0, 5.0)}],
        )

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="segment"
        )

        self.assertNotIn("suspect", result["chunks"][0])

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_the_duration_is_the_clips_whatever_its_sample_rate(self, mock_pipeline):
        # The duration comes from the 16 kHz mono array the model heard, so a
        # 44.1 kHz stereo clip of 3 s still ends its open chunk at 3 s
        self._mock_pipe(
            mock_pipeline, "held", chunks=[{"text": "held", "timestamp": (1.0, None)}]
        )
        waveform, rate = self._waveform(channels=2, seconds=3.0, sample_rate=44100)

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="word"
        )

        self.assertAlmostEqual(result["chunks"][0]["end"], 3.0, places=3)

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_a_none_start_takes_the_previous_end_or_zero(self, mock_pipeline):
        self._mock_pipe(
            mock_pipeline,
            "a b c",
            chunks=[
                {"text": "a", "timestamp": (None, 1.0)},
                {"text": "b", "timestamp": (1.0, 1.5)},
                {"text": "c", "timestamp": (None, 2.0)},
            ],
        )
        waveform, rate = self._waveform(seconds=3.0)

        result = transcribe_audio(
            waveform, device="cpu", sample_rate=rate, timestamps="segment"
        )

        self.assertEqual(
            [(c["start"], c["end"]) for c in result["chunks"]],
            [(0.0, 1.0), (1.0, 1.5), (1.5, 2.0)],
        )
        for chunk in result["chunks"]:
            self.assertIsInstance(chunk["start"], float)
            self.assertIsInstance(chunk["end"], float)

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_timestamps_requested_under_thirty_seconds_too(self, mock_pipeline):
        # The 30 s long-form branch is a separate reason to ask for
        # timestamps; an explicit request must not depend on clip length
        pipe = self._mock_pipe(mock_pipeline, chunks=[])
        waveform, rate = self._waveform(seconds=5.0)

        transcribe_audio(waveform, device="cpu", sample_rate=rate, timestamps="word")

        self.assertEqual(pipe.call_args.kwargs.get("return_timestamps"), "word")

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_timestamps_unset_still_returns_plain_text(self, mock_pipeline):
        self._mock_pipe(mock_pipeline, "unchanged")
        waveform, rate = self._waveform()

        result = transcribe_audio(waveform, device="cpu", sample_rate=rate)

        self.assertEqual(result, "unchanged")

    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_invalid_timestamps_value_is_rejected(self, mock_pipeline):
        self._mock_pipe(mock_pipeline)
        waveform, rate = self._waveform()

        with self.assertRaises(ValueError):
            transcribe_audio(
                waveform, device="cpu", sample_rate=rate, timestamps="paragraph"
            )


class TestTranscribeAudioStoppedShort(unittest.TestCase):
    """Whisper stops at a mid-clip silence and drops the later line (#672)."""

    def _two_line_clip(self):
        rate = _ASR_SAMPLE_RATE
        rng = numpy.random.default_rng(0)

        def speech(seconds):
            return (rng.standard_normal(int(seconds * rate)) * 0.3).astype("float32")

        def silence(seconds):
            return numpy.zeros(int(seconds * rate), dtype="float32")

        # line 1: 0.5-3 s, line 2: 4.5-9 s, 10 s clip
        return numpy.concatenate(
            [silence(0.5), speech(2.5), silence(1.5), speech(4.5), silence(1.0)]
        )

    @patch("dw.tasks.audio_transcription.emit_warning")
    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_resumes_after_a_early_stop(self, mock_pipeline, mock_warn):
        pipe = MagicMock()
        pipe.type = "seq2seq_whisper"
        pipe.side_effect = [
            {
                "text": "line one",
                "chunks": [{"timestamp": (0.5, 5.0), "text": "line one"}],
            },
            {
                "text": "line two",
                "chunks": [{"timestamp": (0.0, 4.5), "text": "line two"}],
            },
        ]
        mock_pipeline.return_value = pipe

        result = transcribe_audio(
            self._two_line_clip(),
            device="cpu",
            sample_rate=_ASR_SAMPLE_RATE,
            timestamps="segment",
        )

        self.assertEqual(result["text"], "line one line two")
        self.assertEqual(result["chunks"][1]["start"], 4.5)
        self.assertEqual(result["chunks"][1]["end"], 9.0)
        # the resumed decode got only the audio from the second line on
        self.assertAlmostEqual(
            len(pipe.call_args_list[1][0][0]["raw"]) / _ASR_SAMPLE_RATE, 5.5, places=1
        )
        mock_warn.assert_not_called()

    @patch("dw.tasks.audio_transcription.emit_warning")
    @patch("dw.tasks.audio_transcription.hf_pipeline")
    def test_warns_when_still_short(self, mock_pipeline, mock_warn):
        pipe = MagicMock()
        pipe.type = "seq2seq_whisper"
        pipe.side_effect = [
            {
                "text": "line one",
                "chunks": [{"timestamp": (0.5, 3.0), "text": "line one"}],
            },
            {"text": "", "chunks": []},
        ]
        mock_pipeline.return_value = pipe

        result = transcribe_audio(
            self._two_line_clip(), device="cpu", sample_rate=_ASR_SAMPLE_RATE
        )

        self.assertEqual(result, "line one")
        mock_warn.assert_called_once()


class TestTranscribeAudioRegistration(unittest.TestCase):
    """Test that transcribe_audio is registered as a task command."""

    def test_command_registered(self):
        from dw.tasks.task import _COMMAND_REGISTRY

        self.assertIn("transcribe_audio", _COMMAND_REGISTRY)


if __name__ == "__main__":
    unittest.main()
