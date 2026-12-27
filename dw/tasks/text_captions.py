"""`text_overlay`'s `captions`: which entries of a list of timed lines, or of a
`transcribe_audio` result, a clip can show, at what size, and on which of its
frames (#2282).

`text_overlay` owns the drawing and the region; the measuring and wrapping are
`dw/tasks/text_layout.py`'s. What is here is between the two. An entry is
{text, start, end} in seconds. One marked `suspect` for a reason in
`script_lines.SUSPECT_LEFT_OUT` is left out, as `plan_cuts` leaves it out; one
that runs into the next ends where the next starts; one no frame would show is
dropped. Each of those is a warning on the run, never a silent change. All the
captions share one size, and one too long for two lines at that size becomes
several in a row, its time shared out by the length of their words.
"""

import math
from dataclasses import dataclass

from . import text_layout
from ..events import emit_warning
from ..references import DEFERRED, is_ref
from ..script_lines import SUSPECT_LEFT_OUT, suspect_runs
from ..task_domains import as_number, number_problem

# The default size, as a fraction of the frame's shorter side
DEFAULT_SIZE = 0.05
# The smallest size tried: at 1 the bundled face's letters have no width, so a
# word of any length would fit as a dot
_SMALLEST = 2
# The tallest letters and the deepest, on two lines: a size at which this does
# not fit the region's height holds no two-line caption
_TWO_LINES = "Åg\nÅg"
# How far a time may miss a frame boundary, or the next entry's start, and
# still be on it: float noise only
EDGE = 1e-6
# The most entries a warning quotes before it only counts the rest
_QUOTED = 5


@dataclass(frozen=True)
class Caption:
    """One entry the clip shows, in seconds, trimmed to the entry after it."""

    text: str
    start: float
    end: float


def first_frame(seconds, fps):
    """The first frame on screen at or after a time: frame n is on screen
    from n / fps."""
    return math.ceil(seconds * fps - EDGE)


def _entry_problem(command, entry, where, transcribed):
    if not isinstance(entry, dict):
        return f"{command} needs {where} as {{text, start, end}}, got {entry!r}"
    text = entry.get("text")
    # A transcript may hold a chunk with nothing heard in it: skipped, not refused
    if not isinstance(text, str) or not (text.strip() or transcribed):
        return f"{command} needs a 'text' to draw in {where}, got {text!r}"
    times = []
    for key in ("start", "end"):
        value = entry.get(key)
        if value is None:
            return f"{command} needs {where} to have '{key}', in seconds"
        problem = number_problem(value, f"{where}.{key}", command)
        if problem:
            return problem
        times.append(as_number(value))
    start, end = times
    if start is not None and start < 0:
        return f"{command} needs '{where}.start' at 0 or later, got {start:g}"
    if start is not None and end is not None and end < start:
        return f"{command}: {where} ends at {end:g} s, before it starts at {start:g} s"
    return None


def _entries(captions):
    """(the entries, what their list is called) - of the list itself, or of
    the chunks of a transcribe_audio result."""
    if isinstance(captions, dict):
        return captions.get("chunks"), "captions.chunks"
    return captions, "captions"


def captions_problem(command, captions):
    """The refusal for `captions` that cannot be read, or None. An entry, or
    a field of one, that is still a reference is left to the run."""
    entries, name = _entries(captions)
    if not isinstance(entries, list):
        return (
            f"{command} needs 'captions' as a list of {{text, start, end}}, or "
            f"a transcribe_audio result with its chunks (its 'timestamps' set), "
            f"got {type(captions).__name__}"
        )
    if not entries:
        return f"{command} needs at least one entry in '{name}', got an empty list"
    for index, entry in enumerate(entries):
        if is_ref(DEFERRED, entry):
            continue
        problem = _entry_problem(command, entry, f"{name}[{index}]", name != "captions")
        if problem:
            return problem
    return None


def _quoted(captions):
    """The captions as a warning names them: when each starts and its text,
    the first few only."""
    named = [
        f"{caption.start:.2f} s {_clipped(caption.text)!r}"
        for caption in captions[:_QUOTED]
    ]
    more = len(captions) - _QUOTED
    return ", ".join(named) + (f" and {more} more" if more > 0 else "")


def _clipped(text, limit=60):
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _without_suspects(command, rows):
    """The rows less those marked suspect for a reason that leaves them out,
    each run of them reported."""
    for reason, run in suspect_runs(rows):
        if reason in SUSPECT_LEFT_OUT:
            emit_warning(
                f"{command}: left out {len(run)} caption(s) marked suspect "
                f"({reason}), {run[0]['start']:.2f}-"
                f"{max(row['end'] for row in run):.2f} s: "
                f"{_clipped(' '.join(row['text'] for row in run))!r}"
            )
    return [row for row in rows if row.get("suspect") not in SUSPECT_LEFT_OUT]


def _frames(caption, fps, count):
    """The frames of a `count`-frame clip that show a caption."""
    return range(
        first_frame(caption.start, fps), min(count, first_frame(caption.end, fps))
    )


def shown_captions(command, captions, fps, count):
    """The `Caption`s a clip of `count` frames at `fps` shows, in order of
    time, or ValueError when it would show none. `captions` has passed
    `captions_problem`."""
    entries, _ = _entries(captions)
    rows = [
        {
            "text": " ".join(entry["text"].split()),
            "start": as_number(entry["start"]),
            "end": as_number(entry["end"]),
            "suspect": entry.get("suspect"),
        }
        for entry in entries
        if entry["text"].strip()
    ]
    rows.sort(key=lambda row: row["start"])
    kept = _without_suspects(command, rows)

    timed, trimmed = [], []
    for index, row in enumerate(kept):
        end = row["end"]
        if index + 1 < len(kept) and end > kept[index + 1]["start"] + EDGE:
            end = kept[index + 1]["start"]
            trimmed.append(Caption(row["text"], row["start"], end))
        timed.append(Caption(row["text"], row["start"], end))
    if trimmed:
        emit_warning(
            f"{command}: {len(trimmed)} caption(s) ran into the next one and end "
            f"when it starts: {_quoted(trimmed)}"
        )

    shown = [caption for caption in timed if _frames(caption, fps, count)]
    unseen = [caption for caption in timed if not _frames(caption, fps, count)]
    if not shown:
        raise ValueError(
            f"{command}: none of the {len(rows)} caption(s) can be shown - "
            f"{len(rows) - len(kept)} marked suspect, and {len(unseen)} with no "
            f"frame of the clip in their time (it is {count / fps:g} s long at "
            f"{fps:g} fps)"
        )
    _warn_unseen(command, unseen)
    return shown


def _warn_unseen(command, unseen):
    if unseen:
        emit_warning(
            f"{command}: {len(unseen)} caption(s) not drawn, because no frame of "
            f"the clip falls in their time: {_quoted(unseen)}"
        )


def caption_size(command, measure, captions, asked, size, has_room):
    """The one font size every caption is drawn at: `asked`, or by default 5%
    of the frame's shorter side, less only when a word or two lines do not fit
    there. ValueError, naming the word, when one does not fit at `asked` or at
    the smallest size. `measure(text, font_size)` says whether a text fits."""
    words = list(dict.fromkeys(w for caption in captions for w in caption.text.split()))

    def too_big(texts, font_size):
        return next((text for text in texts if not measure(text, font_size)), None)

    if asked is not None:
        word = too_big(words, asked)
        if word is not None:
            raise ValueError(
                f"{command}: at font_size {asked} the word {word!r} does not fit "
                f"- {has_room}. Lower font_size, or omit it to fit"
            )
        return asked
    blocks = [_TWO_LINES, *words]
    largest = max(_SMALLEST, round(DEFAULT_SIZE * min(size)))
    for font_size in range(largest, _SMALLEST - 1, -1):
        block = too_big(blocks, font_size)
        if block is None:
            return font_size
    named = "two lines do" if block == _TWO_LINES else f"the word {block!r} does"
    raise ValueError(
        f"{command}: {named} not fit even at size {_SMALLEST} - {has_room}. Give the "
        f"captions a larger region"
    )


def caption_frames(command, captions, fits, fps, count):
    """{frame index: the lines it shows} for captions wrapped to two lines by
    `fits`. One that needs more is split into several in a row, which share
    its time by the length of their words, as `plan_cuts` times the words of
    a line."""
    frames, unseen = {}, []
    for caption in captions:
        pages = text_layout.wrapped(caption.text, fits)
        lengths = [sum(len(word) for word in page.split()) for page in pages]
        span, total, at = caption.end - caption.start, sum(lengths), 0
        for page, length in zip(pages, lengths):
            part = Caption(
                page,
                caption.start + span * at / total,
                caption.start + span * (at + length) / total,
            )
            at += length
            shown = _frames(part, fps, count)
            frames.update(dict.fromkeys(shown, page))
            if not shown:
                unseen.append(part)
    _warn_unseen(command, unseen)
    return frames
