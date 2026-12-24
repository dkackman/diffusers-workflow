"""The take side of `check_script` (`dw/tasks/script_check.py`): what the
transcriber hears, which heard words are kept, and where each sits.

`script_check` reads this module; nothing here reads `script_check`, so the
rule tables and findings stay on the other side of the seam. It holds:

- the levelling the transcriber hears the take at (`level_for_transcription`,
  `per_shot_chunks`) - the level checks keep reading the original waveform;
- the shot placement the probes' rule gives (`shot_spans` via
  `assess.sample_span`, `overlapping_shot`, `shot_at`, `heard_shot`,
  `clamp_to_shot`, `shots_entry`);
- the guard (`guard_words`): a heard word at or below the dead-air floor
  (`GUARD_FLOOR_DBFS`, the probes' `DEAD_AIR_FLOOR_DBFS`), one repeating the
  previous chunk's exact span, one inside a repetition loop
  (`script_lines.looped_texts_firsts`) or one decoded again at a time
  already heard (`script_lines.rewound_copies`) is discarded, never raised as a
  finding. `word_level` is the measure the guard and the level checks share
  (`dsp.loudest_window_dbfs` over `GUARD_WINDOW_SECONDS`, the window
  `shot_dead_air` measures in), and `audible_runs` the floor-gated blocks
  of a stretch built from it.
"""

from types import SimpleNamespace

from .. import dsp
from ..assessment_rules import DEAD_AIR_FLOOR_DBFS
from ..script_lines import (
    fold_numbers,
    looped_texts_firsts,
    normalize_words,
    rewound_copies,
)
from .assess import DEAD_AIR_WINDOW, sample_span

# A heard word is guarded (discarded as unheard) when its loudest
# GUARD_WINDOW_SECONDS window sits at or below GUARD_FLOOR_DBFS. The floor is
# the assessment probes' dead-air floor and the window is the one
# `shot_dead_air` measures in (`DEAD_AIR_WINDOW`), both read, not copied. The loudest window rather than the whole
# span, because a word timestamp is approximate (+-0.1-0.3 s) and a span
# that overhangs the pause after a word must not average a real word away
GUARD_FLOOR_DBFS = DEAD_AIR_FLOOR_DBFS
GUARD_WINDOW_SECONDS = DEAD_AIR_WINDOW

# Whisper drops soft speech from a quiet input, so the same shot got different
# verdicts by level (#925). The transcriber hears the take scaled so its loud
# end sits near full scale - a take only 2 dB under that still lost a soft
# "Uh," that +6 dB brought back; the level checks keep reading the original
# waveform.
TRANSCRIBE_PEAK = 0.9
TRANSCRIBE_MAX_GAIN = 100.0  # 40 dB: a near-silent take is not boosted to noise


def level_for_transcription(waveform):
    """(waveform, gain) with the 99.9th-percentile magnitude scaled to
    TRANSCRIBE_PEAK (spikes past full scale clipped); gain is 1.0 for silence."""
    import numpy

    loud = float(numpy.percentile(numpy.abs(waveform), 99.9)) if waveform.size else 0.0
    if loud <= 0.0:
        return waveform, 1.0
    gain = min(TRANSCRIBE_PEAK / loud, TRANSCRIBE_MAX_GAIN)
    leveled = numpy.clip(waveform * gain, -1.0, 1.0).astype(numpy.float32)
    return leveled, gain


def shot_spans(records, sample_rate, fps, duration):
    """Each shot record as {name, start, end} in seconds on the take, or None
    when one cannot be placed. Placed by `assess.sample_span`, the rule the
    probes use (recorded sample span, else frames by `fps`). Clipped to the
    take's `duration`."""
    if not sample_rate:
        return None
    media = SimpleNamespace(fps=fps, sample_rate=sample_rate)
    spans = []
    for record in records:
        start, count, _source = sample_span(record, media)
        if start is None:
            return None
        start, end = start / sample_rate, (start + count) / sample_rate
        start = min(max(0.0, float(start)), duration)
        spans.append(
            {
                "name": record["name"],
                "start": start,
                "end": max(start, min(float(end), duration)),
            }
        )
    return spans


def overlapping_shot(spans, start, end):
    """The name of the shot [start, end] overlaps most, or None. A span of no
    length (a one-word line's zero-length chunk) is placed by where it sits."""
    best, best_overlap = None, 0.0
    for span in spans:
        overlap = min(span["end"], end) - max(span["start"], start)
        if overlap > best_overlap or (
            best is None and overlap == 0 and span["start"] <= start < span["end"]
        ):
            best, best_overlap = span["name"], overlap
    return best


def shot_at(spans, seconds):
    """The name of the shot holding `seconds`, or None."""
    for span in spans:
        if span["start"] <= seconds < span["end"]:
            return span["name"]
    return None


def heard_shot(spans, word):
    """The shot a heard word's midpoint falls in, None when no shots are known."""
    if spans is None:
        return None
    return shot_at(spans, (word["start"] + word["end"]) / 2)


def shots_entry(spans):
    if spans is None:
        return None
    return [
        {
            "name": span["name"],
            "start": round_seconds(span["start"]),
            "end": round_seconds(span["end"]),
        }
        for span in spans
    ]


def clamp_to_shot(entry, span):
    """Keep a line's `start`/`end` inside its shot (#1115). Whisper drops a
    passage on a longer input and the word alignment hands that time to a
    neighbouring word, so the first word of the next shot's line can begin
    seconds before the seam. The line belongs to `span`, so its timing is
    reported inside it; the ASR's own times, when they differ, are kept as
    `asr_start` / `asr_end`."""
    if span is None or entry["start"] is None:
        return
    lo, hi = round_seconds(span["start"]), round_seconds(span["end"])
    start, end = entry["start"], entry["end"]
    clamped_start = min(max(start, lo), hi)
    clamped_end = max(min(end, hi), clamped_start)
    if clamped_start != start:
        entry["asr_start"], entry["start"] = start, clamped_start
    if clamped_end != end:
        entry["asr_end"], entry["end"] = end, clamped_end


def word_level(mono, sample_rate, start, end):
    """The loudest GUARD_WINDOW_SECONDS window's rms over [start, end], in
    dBFS, or None for silence (`dsp.loudest_window_dbfs`)."""
    return dsp.loudest_window_dbfs(mono, sample_rate, start, end, GUARD_WINDOW_SECONDS)


def audible_runs(
    mono, sample_rate, start, end, floor_dbfs, min_seconds, margin_seconds
):
    """The audible blocks of the stretch [start, end] (#967, #1115): each run
    of GUARD_WINDOW_SECONDS windows above `floor_dbfs`, runs a sub-floor gap
    shorter than `min_seconds` apart joined, and only those lasting
    `min_seconds` kept, inside [start, end] trimmed by `margin_seconds`
    (script_check's UNHEARD_* thresholds). Sub-floor time is never counted or placed in a block, and a quiet
    stretch of min_seconds or more splits the stretch in two. A block
    edge at the stretch's own (margin-trimmed) edge stays that edge."""
    inner_start, inner_end = (
        start + margin_seconds,
        end - margin_seconds,
    )
    runs = []
    cursor = inner_start
    while cursor < inner_end:
        stop = min(cursor + GUARD_WINDOW_SECONDS, inner_end)
        level = word_level(mono, sample_rate, cursor, stop)
        if level is not None and level > floor_dbfs:
            if runs and cursor - runs[-1][1] < min_seconds:
                runs[-1][1] = stop
            else:
                runs.append([cursor, stop])
        cursor = stop
    found = []
    for first, last in runs:
        first = start if first <= inner_start else first
        last = end if last >= inner_end else last
        if last - first >= min_seconds:
            found.append((first, last))
    return found


def round_seconds(value, places=3):
    return None if value is None else round(float(value), places)


# The discard reasons whose consecutive chunks make one `discarded` entry
_RUN_REASONS = ("repetition", "repeated_span", "rewound")


def guard_words(chunks, mono, sample_rate, script_words=None):
    """Split transcribe_audio's word chunks into (heard, discarded).

    `heard` is [{word, text, start, end}], one per normalized word, a run of
    number words folded to one across chunks (`_folded_heard`) - a chunk
    that normalizes to nothing ('♪', '...') is neither; `discarded` is
    [{text, start, end, level_dbfs, reason, count}] for a chunk at or below
    the floor ("below_floor"), a chunk repeating the previous one's exact span
    ("repeated_span": words cannot share a span, #971), a repetition loop
    ("repetition") or a passage decoded again at times already heard
    ("rewound", #2138). The last three are one entry per run of consecutive
    chunks of that reason: `count` chunks, `text` the first's, `start`/`end`
    the run's span.

    A loop's first occurrence is kept as heard when `script_words` (the
    words the script holds) contains all of its words and it has real
    duration and speech level: Whisper loops on a line it did hear (#961).
    """
    spoken, raw = [], {}
    for chunk in chunks:
        words = normalize_words(chunk.get("text", ""))
        if words:
            # The chunk's words before number folding, so a number Whisper
            # gave a chunk per word ('twenty', 'one') folds whole below
            raw[len(spoken)] = normalize_words(chunk.get("text", ""), numbers=False)
            spoken.append((chunk, words))
    # The loop detector is script_lines' (shared with transcribe_audio's
    # `suspect: "repetition"`); a chunk with no word is in no loop
    looped, firsts = looped_texts_firsts([chunk.get("text", "") for chunk, _ in spoken])

    rewound = rewound_copies([chunk for chunk, _ in spoken])

    heard, discarded = [], []
    run_end = None  # spoken index of the last chunk folded into discarded[-1]
    for index, (chunk, words) in enumerate(spoken):
        start, end = chunk["start"], chunk["end"]
        level = word_level(mono, sample_rate, start, end)
        before = spoken[index - 1] if index else None
        previous_span = (
            None
            if before is None
            else (before[0]["start"], before[0]["end"], before[1])
        )
        first_of_line = (
            index in firsts
            and script_words is not None
            and set(words) <= script_words
            and end > start
        )
        if (start, end, words) == previous_span:
            reason = "repeated_span"
        elif index in looped and not first_of_line:
            reason = "repetition"
        elif index in rewound:
            reason = "rewound"
        elif level is None or level <= GUARD_FLOOR_DBFS:
            reason = "below_floor"
        else:
            reason = None
        if (
            reason in _RUN_REASONS
            and run_end == index - 1
            and discarded[-1]["reason"] == reason
        ):
            # A loop is one entry: its span, its chunk count, its loudest level
            last = discarded[-1]
            # A rewound run can step back before its first chunk
            last["start"] = round_seconds(min(last["start"], start))
            last["end"] = round_seconds(max(last["end"], end))
            last["count"] += 1
            if level is not None and (
                last["level_dbfs"] is None or level > last["level_dbfs"]
            ):
                last["level_dbfs"] = round_seconds(level, 2)
            run_end = index
            continue
        if reason:
            discarded.append(
                {
                    "text": chunk.get("text", "").strip(),
                    "start": round_seconds(start),
                    "end": round_seconds(end),
                    "level_dbfs": round_seconds(level, 2),
                    "reason": reason,
                    "count": 1,
                }
            )
            run_end = index if reason in _RUN_REASONS else None
            continue
        run_end = None
        for word in raw[index]:
            heard.append(
                {
                    "word": word,
                    "text": chunk.get("text", "").strip(),
                    "start": start,
                    "end": end,
                }
            )
    return _folded_heard(heard), discarded


def _folded_heard(heard):
    """`heard` with each run of number words folded to its digits across
    chunks (`script_lines.fold_numbers`, #1297): one entry spanning the run,
    its `text` the run's chunks' texts joined."""
    folded, k = [], 0
    for word, count in fold_numbers([entry["word"] for entry in heard]):
        run = heard[k : k + count]
        k += count
        if count == 1:
            # A lone number word still becomes its digits ('one' is '1')
            folded.append(dict(run[0], word=word))
            continue
        texts = list(dict.fromkeys(entry["text"] for entry in run))
        folded.append(
            {
                "word": word,
                "text": " ".join(texts),
                "start": run[0]["start"],
                "end": run[-1]["end"],
            }
        )
    return folded


def per_shot_chunks(transcribe, waveform, rate, spans):
    """Word chunks from transcribing each shot's span on its own, timestamps
    moved back onto the take's clock. `transcribe(leveled, rate)` is
    transcribe_audio's chunks for one slice; each is levelled alone."""
    chunks = []
    for span in spans:
        lo, hi = int(round(span["start"] * rate)), int(round(span["end"] * rate))
        if hi <= lo:
            continue
        piece, _gain = level_for_transcription(waveform[..., lo:hi])
        for chunk in transcribe(piece, rate):
            chunks.append(
                dict(
                    chunk,
                    start=chunk["start"] + span["start"],
                    end=chunk["end"] + span["start"],
                )
            )
    return chunks
