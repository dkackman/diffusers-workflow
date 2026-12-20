"""Tests for #2082: check_script's per-line summary on the manifest entry.

`line_summary` on hand-built answers; `Result` and `record_step` carrying it;
and a real workflow run of a check_script step (ASR patched) whose manifest
entry carries `check` while the saved JSON file stays the full answer.
"""

import json
import wave
from pathlib import Path
from unittest.mock import patch

import numpy

from dw import workflow_run as workflow_run_module
from dw.media_types import Checked
from dw.result import Result
from dw.server.api_models import ManifestEntry
from dw.step_cache import step_cache
from dw.tasks import script_check
from dw.tasks.script_summary import LINES_CAP, line_summary
from dw.workflow import Workflow

RATE = 16000
ROW_KEYS = {"line", "shot", "start", "end", "score", "finding"}


def entry(start=1.0, end=2.0, similarity=0.9, shot=None):
    return {
        "expected": "x",
        "heard": "x" if start is not None else "",
        "similarity": similarity,
        "start": start,
        "end": end,
        "shot": shot,
    }


def finding(rule, line, seconds=0.0):
    return {"rule": rule, "severity": "warn", "at": {"line": line, "seconds": seconds}}


def answer(lines, findings=()):
    return {"findings": list(findings), "lines": lines, "transcript": "x"}


# --- line_summary ---------------------------------------------------------


def test_summary_shape():
    summary = line_summary(
        answer(
            [entry(shot="a"), entry(3.0, 4.0, 0.2, shot="b")],
            [
                finding("line_mismatch", 1, 3.0),
                finding("tag_spoken", 1, 3.5),
                finding("speech_where_silent", None, 5.0),
            ],
        )
    )
    assert summary["lines_total"] == 2
    assert summary["lines_heard"] == 2
    assert summary["lines_unheard"] == 0
    assert summary["lines_flagged"] == 1
    assert summary["findings"] == 3
    assert summary["findings_by_rule"] == {
        "line_mismatch": 1,
        "tag_spoken": 1,
        "speech_where_silent": 1,
    }
    assert "lines_truncated" not in summary
    assert [set(row) for row in summary["lines"]] == [ROW_KEYS, ROW_KEYS]
    assert summary["lines"][0] == {
        "line": 0,
        "shot": "a",
        "start": 1.0,
        "end": 2.0,
        "score": 0.9,
        "finding": None,
    }
    # The first finding in the file's order names the line
    assert summary["lines"][1]["finding"] == "line_mismatch"
    assert summary["lines"][1]["score"] == 0.2


def test_unheard_line_has_null_start_and_end():
    summary = line_summary(
        answer(
            [entry(), entry(None, None, 0.0)],
            [finding("line_mismatch", 1, 2.0)],
        )
    )
    row = summary["lines"][1]
    assert row["start"] is None
    assert row["end"] is None
    assert row["finding"] == "line_mismatch"
    assert summary["lines_heard"] == 1
    assert summary["lines_unheard"] == 1


def test_silent_take_has_empty_lines():
    summary = line_summary(answer([]))
    assert summary["lines"] == []
    assert summary["lines_total"] == 0
    assert summary["findings"] == 0


def test_cap_keeps_rows_at_the_limit():
    summary = line_summary(answer([entry() for _ in range(LINES_CAP)]))
    assert LINES_CAP == 40
    assert len(summary["lines"]) == 40
    assert "lines_truncated" not in summary


def test_cap_drops_rows_past_the_limit_and_keeps_counts():
    lines = [entry() for _ in range(LINES_CAP)] + [entry(None, None, 0.0)]
    summary = line_summary(answer(lines, [finding("line_mismatch", 40, 9.0)]))
    assert summary["lines_truncated"] is True
    assert "lines" not in summary
    assert summary["lines_total"] == 41
    assert summary["lines_unheard"] == 1
    assert summary["lines_flagged"] == 1
    assert summary["findings_by_rule"] == {"line_mismatch": 1}


# --- Result and record_step -----------------------------------------------


def test_result_unwraps_checked():
    full = answer([entry()])
    result = Result({})
    result.add_result(Checked(full, line_summary(full)))
    assert result.check == line_summary(full)
    assert result.result_list == [full]


def test_full_json_file_is_unchanged(tmp_path):
    full = answer([entry(), entry(None, None, 0.0)], [finding("line_mismatch", 1)])
    result = Result({"content_type": "application/json"})
    result.add_result(Checked(full, line_summary(full)))
    saved = result.save(str(tmp_path), "check")
    files = [Path(p) for p in saved if str(p).endswith(".json")]
    assert len(files) == 1
    assert json.loads(files[0].read_text()) == full


class RecordingContext:
    def __init__(self):
        self.events = []

    def emit(self, *args, **kwargs):
        self.events.append((args, kwargs))


class FakeLoop:
    def __init__(self):
        self.steps = [None]
        self.workflow_id = "w"
        self.run_context = RecordingContext()
        self.file_named = frozenset()


class FakeStepResult:
    selected = None
    saved_shots = None


class FakeWorkflow:
    def __init__(self):
        self.manifest = []

    def _parent_progress_fields(self):
        return {}


def record(result):
    workflow, loop = FakeWorkflow(), FakeLoop()
    workflow_run_module.record_step(
        workflow,
        loop,
        0,
        {"name": "check"},
        (result, ["check.json"], False, False),
        [],
    )
    return workflow.manifest[0]


def test_record_step_writes_check():
    summary = line_summary(answer([entry()]))
    result = FakeStepResult()
    result.check = summary
    details = record(result)
    assert details["check"] == summary
    ManifestEntry.model_validate(details)


def test_other_tasks_have_no_check_key():
    assert "check" not in record(FakeStepResult())
    plain = Result({})
    plain.add_result({"a": 1})
    assert "check" not in record(plain)


# --- the real path --------------------------------------------------------


def write_wav(path, seconds=3.0):
    samples = (numpy.zeros(int(seconds * RATE))).astype(numpy.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes(samples.tobytes())


def words(text, start=0.0, step=0.5, length=0.4):
    return [
        {"start": start + i * step, "end": start + i * step + length, "text": f" {w}"}
        for i, w in enumerate(text.split())
    ]


def voiced(seconds):
    t = numpy.arange(int(seconds * RATE), dtype=numpy.float32) / RATE
    noise = numpy.random.default_rng(7).standard_normal(t.size) * 0.3
    return (0.1 * (numpy.sin(2 * numpy.pi * 220 * t) + noise)).astype(numpy.float32)


def test_a_check_script_step_records_check_in_the_manifest(tmp_path):
    audio = tmp_path / "take.wav"
    write_wav(audio)
    out = tmp_path / "out"
    step_cache.clear()
    workflow = Workflow(
        {
            "id": "check_summary_test",
            "steps": [
                {
                    "name": "check",
                    "task": {
                        "command": "check_script",
                        "arguments": {
                            "audio": str(audio),
                            "lines": ["hello there", "general kenobi"],
                        },
                    },
                    "result": {"content_type": "application/json"},
                }
            ],
        },
        str(out),
        "test.json",
    )
    canned = {"text": " hello there", "chunks": words("hello there", 0.2)}
    with (
        patch("dw.tasks.audio_transcription.transcribe_audio", return_value=canned),
        patch.object(
            script_check,
            "waveform_and_rate",
            return_value=(voiced(3.0)[None, :], RATE),
        ),
        patch.object(script_check, "resolve_shots", return_value=(None, "none")),
    ):
        workflow.run({})

    details = workflow.manifest[0]
    check = details["check"]
    ManifestEntry.model_validate(details)
    assert check["lines_total"] == 2
    assert len(check["lines"]) == 2
    first, second = check["lines"]
    assert first["start"] is not None
    assert second["start"] is None and second["end"] is None
    assert second["finding"] == "line_mismatch"

    files = list(out.rglob("*.json"))
    saved = [json.loads(p.read_text()) for p in files]
    full = [s for s in saved if isinstance(s, dict) and "transcript" in s]
    assert len(full) == 1
    # The file is the full answer: no summary in it, every answer key kept
    assert "check" not in full[0]
    assert {"findings", "lines", "discarded", "transcript"} <= set(full[0])
    assert len(full[0]["lines"]) == 2
    # The manifest's summary is the file's, condensed
    assert check == line_summary(full[0])
