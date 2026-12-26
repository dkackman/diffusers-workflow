"""The check_script `lines` and `shots` arguments, parsed (#609).

Kept apart from `dw/tasks/script_check.py` so that `dw/task_problems.py`,
which refuses a literal `lines` or `shots` at validation, can call the
same parser the task runs without importing the task - that import closed
a cycle through `tasks.assess`, `tasks.audio_utils` and `tasks.joins` back
into `task_domains` (where the check lived until #790). The task imports these names back, so a caller that
reads them off `script_check` still finds them.

It also holds what the tasks that read a transcript's words share without
importing each other (#822): the repetition-loop detector check_script
discards with and transcribe_audio marks `suspect: "repetition"` with, and
the run grouping plan_cuts warns about suspect chunks by, and the one test
of "this chunk is an earlier one decoded again" (`rewound_copies`, #1138,
#2138) behind check_script's `rewound` discard and `transcript_loop` and
behind transcribe_audio's `suspect: "repetition"`.
"""

import re

from .references import member_keys
from .shots import duplicate_shot_names

COMMAND = "check_script"


# Markup an expected line may carry. A tag in angle brackets (<d>, </d>,
# <scenetrans>, <cutoff>, and whatever a later delivery tag turns out to be),
# a bracketed span ([English], [unclear]) and an H3 speaker ID ((S1),
# (S1,S2)) - a bare parenthetical is dialogue and stays
_MARKUP = re.compile(
    r"<\s*/?\s*([^<>]*?)\s*>|\[([^\[\]]*)\]|\(\s*(S\d+(?:\s*,\s*S\d+)*)\s*\)"
)
_NON_WORD = re.compile(r"[^\w']+")
# A thousands separator between digits ('1,787'), dropped so the number is
# one word
_DIGIT_GROUP = re.compile(r"(?<=\d),(?=\d{3}\b)")

_UNITS = {
    word: value
    for value, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve"
        " thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    )
}
_TENS = {
    word: 10 * value
    for value, word in enumerate(
        "twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2
    )
}
_SCALES = {"thousand": 1000, "million": 1000000, "billion": 1000000000}


def _number_group(words, start):
    """The cardinal written in number words at `words[start:]`, as (value,
    end); value None when `words[start]` starts none."""
    total = current = 0
    end = start
    last = None  # "unit", "teen", "tens", "hundred" or "scale"
    while end < len(words):
        word = words[end]
        if word in _UNITS:
            value = _UNITS[word]
            kind = "teen" if value >= 10 else "unit"
            # A unit follows tens, a hundred or a scale; anything else after a
            # unit or a teen is the next number ('twenty one twenty two')
            if last in ("unit", "teen") or (kind == "teen" and last == "tens"):
                break
            current += value
        elif word in _TENS:
            if last in ("unit", "teen", "tens"):
                break
            current += _TENS[word]
            kind = "tens"
        elif word == "hundred":
            if last == "hundred":
                break
            current = (current or 1) * 100
            kind = "hundred"
        elif word in _SCALES:
            if last is None or last == "scale":
                break
            total += (current or 1) * _SCALES[word]
            current = 0
            kind = "scale"
        elif (
            word == "and"
            and last in ("hundred", "scale")
            and end + 1 < len(words)
            and (words[end + 1] in _UNITS or words[end + 1] in _TENS)
        ):
            end += 1
            continue
        else:
            break
        last = kind
        end += 1
    if end == start:
        return None, start
    return total + current, end


def fold_numbers(words):
    """`words` (normalized, number words not folded) with each run of English
    number words replaced by its digits, as [(word, count)]: `count` the
    words the entry stands for. 'One' and '1' then compare equal, and
    'twenty one' (from 'twenty-one', the hyphen already a split) and '21'.
    'and' inside a number after a hundred or a scale ('two hundred and
    five') is part of it. A year said in halves ('seventeen eighty seven')
    folds to '17 87', which line_similarity's compound join reads as
    '1787'; ordinals ('first') are left as words.

    Not transformers' Whisper `EnglishNumberNormalizer`
    (`transformers.models.whisper.english_normalizer`), checked at the
    pinned transformers: it leaves a lone small number as a word ('article
    one' stays 'article one', so the 'Article One'/'Article 1' case this
    exists for would still differ), rewrites words that are not numbers
    ('first' -> '1st', 'five percent' -> '5%', 'one dollar' -> '$one'), and
    returns a string, not how many words each fold spans - which
    `script_take._folded_heard` needs to give a folded word its chunks'
    span."""
    folded = []
    i = 0
    while i < len(words):
        value, end = _number_group(words, i)
        if value is None:
            folded.append((words[i], 1))
            i += 1
            continue
        folded.append((str(value), end - i))
        i = end
    return folded


def normalize_words(text, numbers=True):
    """`text` as a list of words: lowercase, punctuation stripped, apostrophes
    kept (a curly one read as straight) but not at a word's edges, where they
    are quotation marks. Punctuation splits words, so 'well-known' is the two
    words 'well known' on both sides of the comparison - and 'twenty-one'
    is 'twenty one'.

    With `numbers` (the default), a run of number words is then folded to
    its digits (`fold_numbers`, #1297): 'Article One' and 'Article 1' are the
    same words, and so are 'twenty-one' and '21'. A thousands comma is
    dropped first ('1,787' is '1787'). A caller that folds across several
    texts - one heard word per chunk, 'twenty' then 'one' - passes
    numbers=False and folds the joined list itself (`guard_words`)."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    text = _DIGIT_GROUP.sub("", text)
    words = []
    for word in _NON_WORD.sub(" ", text).split():
        word = word.strip("'_")
        if word:
            words.append(word)
    if numbers:
        return [word for word, _ in fold_numbers(words)]
    return words


# One <d>...</d> body of a prompt; an unclosed <d> runs to the prompt's end
_DIALOGUE = re.compile(r"<\s*d\s*>(.*?)(?:<\s*/\s*d\s*>|\Z)", re.IGNORECASE | re.DOTALL)


def dialogue_text(prompt):
    """The `<d>...</d>` bodies of an H3 prompt, joined in order with a space
    (#1262): the line a dialogue segment is meant to speak. The markup
    inside a body ('[English]', '<cutoff>', '(S1)') is kept, so check_script's
    parse_lines strips it and hears it as `tag_spoken`; the prose outside
    every body is left out. '' when the prompt holds no `<d>` (or is not a
    string)."""
    if not isinstance(prompt, str):
        return ""
    bodies = (" ".join(body.split()) for body in _DIALOGUE.findall(prompt))
    return " ".join(body for body in bodies if body)


# A run of heard words that repeats with a period of at most
# REPEAT_MAX_PERIOD words, REPEAT_RUN_MIN or more times over, is a decoding
# loop - Whisper's hallucination over music or room tone ('Pre-pre-pre-...',
# 'thank you thank you ...'), loud enough to pass the energy guard. Speech
# repeats a word a few times; it does not loop. check_script discards such
# words and transcribe_audio marks them `suspect: "repetition"` (#822)
REPEAT_RUN_MIN = 6
REPEAT_MAX_PERIOD = 6


def repetition_runs(keys):
    """[(first, end, period)] for each stretch of `keys` (heard words) that
    repeats with a period of 1 to REPEAT_MAX_PERIOD and spans at least
    REPEAT_RUN_MIN periods; `keys[first:first + period]` is its first
    occurrence."""
    runs = []
    for period in range(1, REPEAT_MAX_PERIOD + 1):
        k = period
        while k < len(keys):
            if keys[k] != keys[k - period]:
                k += 1
                continue
            first = k - period
            while k < len(keys) and keys[k] == keys[k - period]:
                k += 1
            if k - first >= REPEAT_RUN_MIN * period:
                runs.append((first, k, period))
    return runs


def repetition_loops(keys):
    """The indices of `keys` (heard words) that sit in a repetition loop."""
    looped = set()
    for first, end, _ in repetition_runs(keys):
        looped.update(range(first, end))
    return looped


def looped_texts(texts):
    """The indices of `texts` (transcript chunks' text, in order) holding a word
    of a repetition loop. Over words, not chunks: one chunk can hold a whole
    loop ('Pre-pre-pre'), and a chunk with no word is never in one."""
    return looped_texts_firsts(texts)[0]


def looped_texts_firsts(texts):
    """(looped, firsts): `looped` as looped_texts; `firsts` the chunk indices
    that are the first occurrence of a loop, every word of the chunk in it. A
    period-1 loop of 'pre' has one first word; where runs of several periods
    overlap, the shortest period's first occurrence is the one."""
    sequence, owner = [], []
    for index, text in enumerate(texts):
        words = normalize_words(text)
        owner.extend([index] * len(words))
        sequence.extend(words)
    runs = sorted(repetition_runs(sequence), key=lambda run: run[2])
    looped, first_words = set(), set()
    for first, end, period in runs:
        if not set(range(first, end)) <= looped:
            first_words.update(range(first, first + period))
        looped.update(range(first, end))
    chunks = {owner[k] for k in looped}
    firsts = {
        index
        for index in chunks
        if all(k in first_words for k in range(len(owner)) if owner[k] == index)
    }
    return chunks, firsts


# Two chunks of the same words are one word decoded twice when they start
# within this many seconds of each other or share more than half of the
# shorter one's span: two spoken words cannot occupy the same time
REWIND_START_TOLERANCE = 0.05


def _same_time(chunk, earlier):
    if abs(chunk["start"] - earlier["start"]) <= REWIND_START_TOLERANCE:
        return True
    shared = min(chunk["end"], earlier["end"]) - max(chunk["start"], earlier["start"])
    shorter = min(chunk["end"] - chunk["start"], earlier["end"] - earlier["start"])
    return shared > 0 and shared > shorter / 2


def rewound_copies(chunks, skip_previous=True):
    """The indices of `chunks` (transcript chunks with text, start, end, in
    decoding order) that repeat, at the same time, words already heard further
    back than the previous chunk: Whisper rewound its timestamps and decoded a
    passage again (#2138). The passage can be longer than any period
    repetition_runs looks for, and loop fewer times. A line really said twice
    has later times, so is never one.

    check_script skips the previous chunk (`skip_previous`): it discards what
    this returns, and what repeats the chunk just before is left to its
    exact-span rule (#971). transcribe_audio only marks, never removes, so it
    passes False and also catches a segment decoded twice in a row (#1138)."""
    gap = 1 if skip_previous else 0
    heard, copies = {}, set()
    for index, chunk in enumerate(chunks):
        words = tuple(normalize_words(chunk.get("text", "")))
        if not words:
            continue
        earlier = heard.setdefault(words, [])
        if any(j < index - gap and _same_time(chunk, chunks[j]) for j in earlier):
            copies.add(index)
        else:
            earlier.append(index)
    return copies


# transcribe_audio's `suspect` reasons whose chunk plan_cuts leaves out of the
# sung lines: no word, a repetition loop, no voice under it. A "long" word is
# real lyric, only mistimed, so it stays
SUSPECT_LEFT_OUT = ("no_words", "repetition", "stock_phrase", "silent")


def suspect_runs(chunks):
    """[(reason, [chunk, ...])]: each run of consecutive chunks carrying the
    same `suspect` reason, so a long hallucination is one run, not hundreds."""
    runs, previous = [], None
    for chunk in chunks:
        reason = chunk.get("suspect")
        if reason and reason == previous:
            runs[-1][1].append(chunk)
        elif reason:
            runs.append((reason, [chunk]))
        previous = reason
    return runs


def strip_markup(line):
    """A line with its H3 markup removed, and the words that markup held.

    Returns (text, tokens): the dialogue left once every tag, bracketed span
    and speaker ID is cut out, and the normalized words of what was cut -
    'cutoff', 'unclear', 'english', 's1' - which must not be heard.
    """
    tokens = []

    def cut(match):
        inner = next(group for group in match.groups() if group is not None)
        tokens.extend(normalize_words(inner))
        return " "

    text = _MARKUP.sub(cut, line)
    return " ".join(text.split()), tokens


def parse_lines(lines):
    """The expected lines as [{text, tokens, shot}], or ValueError naming
    `lines`.

    Each entry is a string or {text, shot, start_frame}; markup is stripped
    (strip_markup) and `shot`, the name of the shot the line is spoken in,
    is None when not given. `start_frame` picks one occurrence of a shot
    name the take's map holds more than once (#919); None when not given.
    `[]` means no speech is expected.
    """
    if isinstance(lines, str) or not isinstance(lines, (list, tuple)):
        raise ValueError(
            f"{COMMAND} 'lines' must be a list of strings or {{text, shot}}"
            f" objects ([] for no speech), got {type(lines).__name__}"
        )
    parsed = []
    for index, entry in enumerate(lines):
        shot = start_frame = None
        if isinstance(entry, dict):
            extra = sorted(set(entry) - {"text", "shot", "start_frame"})
            if extra:
                raise ValueError(
                    f"{COMMAND} 'lines'[{index}] has unknown keys {extra};"
                    " a line object takes only 'text', 'shot' and 'start_frame'"
                )
            text = entry.get("text")
            shot = entry.get("shot")
            start_frame = entry.get("start_frame")
            if start_frame is not None and (
                isinstance(start_frame, bool) or not isinstance(start_frame, int)
            ):
                raise ValueError(
                    f"{COMMAND} 'lines'[{index}] 'start_frame' must be an"
                    f" integer frame number, got {start_frame!r}"
                )
            if start_frame is not None and shot is None:
                raise ValueError(
                    f"{COMMAND} 'lines'[{index}] gives 'start_frame' without"
                    " the 'shot' it picks an occurrence of"
                )
            if shot is not None and (not isinstance(shot, str) or not shot.strip()):
                raise ValueError(
                    f"{COMMAND} 'lines'[{index}] 'shot' must be a shot's name"
                    f" (a non-empty string), got {shot!r}"
                )
        else:
            text = entry
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"{COMMAND} 'lines'[{index}] needs non-empty text - a string or"
                " {text, shot}"
            )
        stripped, tokens = strip_markup(text)
        parsed.append(
            {
                "text": stripped,
                "tokens": tokens,
                "shot": shot,
                "start_frame": start_frame,
            }
        )
    return parsed


def parse_shots(shots):
    """A `shots` argument checked: None or [] (none given), or a list of shot
    records each with a name. ValueError naming `shots` otherwise."""
    if shots is None:
        return None
    if not isinstance(shots, (list, tuple)):
        raise ValueError(
            f"{COMMAND} 'shots' must be a list of shot records, got"
            f" {type(shots).__name__}"
        )
    for index, shot in enumerate(shots):
        if not isinstance(shot, dict):
            raise ValueError(
                f"{COMMAND} 'shots'[{index}] must be a shot record (an object),"
                f" got {type(shot).__name__}"
            )
        name = shot.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{COMMAND} 'shots'[{index}] needs a 'name'")
    return list(shots) or None


def matching_shot_names(shot, names):
    """The names in `names` a line's `shot` addresses: `shot` itself when
    the map holds it, else every name carrying it as a `@<member>` key
    (`cold_open` for `shot@cold_open` or `...-shot@cold_open.0-0.0.mp4`)."""
    if shot in names:
        return [shot]
    return list(dict.fromkeys(name for name in names if shot in member_keys(name)))


def _repeated(records):
    """The (file, name) pairs `records` holds more than once."""
    return {
        (file, name)
        for file, dups in (duplicate_shot_names(records) or {}).items()
        for name in dups
    }


def occurrence_name(record):
    """A repeated shot's name made unique by where it sits: `shot@bus#1248`."""
    return f"{record['name']}#{record.get('start_frame')}"


def disambiguated(records):
    """`records` with each name the map holds more than once (within a file)
    renamed by `occurrence_name`, so a span or finding can tell the
    occurrences apart (#919). The same list when nothing repeats."""
    repeated = _repeated(records)
    if not repeated:
        return records
    return [
        dict(record, name=occurrence_name(record))
        if (record.get("file"), record.get("name")) in repeated
        else record
        for record in records
    ]


def shot_names_error(parsed_lines, records, source="argument"):
    """The refusal for a line naming a shot `records` does not hold - unknown,
    a short `@<member>` name more than one shot carries, or a name the map
    holds more than once and the line gives no `start_frame` for - or None.
    The message lists the shots it does hold."""
    names = [record.get("name") for record in records]
    repeated = {name for _, name in _repeated(records)}
    known = ", ".join(repr(name) for name in dict.fromkeys(names))
    nameable = ", ".join(
        repr(name) for name in dict.fromkeys(names) if name not in repeated
    )
    for index, line in enumerate(parsed_lines):
        shot = line["shot"]
        if shot is None:
            continue
        matches = matching_shot_names(shot, names)
        if not matches:
            return (
                f"{COMMAND} 'lines'[{index}] names shot {shot!r}, which the take"
                f" does not have - its shots ({source}) are {known}"
            )
        if len(matches) > 1:
            return (
                f"{COMMAND} 'lines'[{index}] names shot {shot!r}, which more"
                f" than one of the take's shots ({source}) carries - name one"
                f" in full: {', '.join(repr(name) for name in matches)}"
            )
        if matches[0] in repeated:
            frames = [
                record.get("start_frame")
                for record in records
                if record.get("name") == matches[0]
            ]
            start_frame = line.get("start_frame")
            if start_frame is None:
                return (
                    f"{COMMAND} 'lines'[{index}] names shot {shot!r}, which the"
                    f" take's shot map ({source}) holds more than once - add"
                    f" 'start_frame' to say which occurrence: one of {frames}."
                    f" Shots named without it: {nameable or 'none'}"
                )
            if start_frame not in frames:
                return (
                    f"{COMMAND} 'lines'[{index}] 'start_frame' {start_frame}"
                    f" matches no occurrence of shot {shot!r} ({source}) - its"
                    f" start_frames are {frames}"
                )
        elif line.get("start_frame") is not None:
            frame = next(
                record.get("start_frame")
                for record in records
                if record.get("name") == matches[0]
            )
            if frame != line["start_frame"]:
                return (
                    f"{COMMAND} 'lines'[{index}] 'start_frame'"
                    f" {line['start_frame']} does not match shot {shot!r}"
                    f" ({source}), which starts at frame {frame}"
                )
    return None


def with_full_shot_names(parsed_lines, records):
    """`parsed_lines` with each line's short shot name replaced by the name
    `disambiguated(records)` holds: the full name, or for a repeated shot
    `occurrence_name`. Call after `shot_names_error` found nothing."""
    names = [record.get("name") for record in records]
    repeated = {name for _, name in _repeated(records)}
    resolved = []
    for line in parsed_lines:
        shot = line["shot"]
        matches = matching_shot_names(shot, names) if shot is not None else []
        if not matches:
            resolved.append(line)
            continue
        full = matches[0]
        if full in repeated:
            full = f"{full}#{line.get('start_frame')}"
        resolved.append(dict(line, shot=full))
    return resolved
