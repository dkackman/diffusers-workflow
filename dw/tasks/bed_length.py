"""loop_audio's bed length: `duration_seconds`, `target_frames`/`fps`, or
`length_of` (#1966 stage 2, #1973).

A bed is looped to a length the caller names, and exactly one of the three
names it. `length_of` is an audio or video reference whose own audio length is
the bed's: a template that takes one arbitrary clip (`mute-region`) cannot
know the clip's length up front, and a guessed one either leaves the tail of
the shot with no room tone or makes `pair_audio fit: video` warn that audio
was trimmed on every clean run. The reference's length is converted to the
bed's sample rate when the two differ, so the bed covers the same seconds.

The one-of rule is one function, `length_problems`, which validation runs as
loop_audio's registered `static_check` (`loop_audio_errors`) and the task runs
again on the values it was handed (`bed_samples`), so the two refuse the same
arguments with the same sentence.
"""

from ..task_domains import frames_to_samples

COMMAND = "loop_audio"
# The arguments that each name the bed's length; exactly one is given
LENGTH_ARGUMENTS = ("duration_seconds", "target_frames", "length_of")


def length_problems(arguments):
    """[(argument, message)] when more than one length argument is given."""
    given = [name for name in LENGTH_ARGUMENTS if arguments.get(name) is not None]
    if len(given) < 2:
        return []
    return [
        (
            given[-1],
            f"{COMMAND} takes one length - 'duration_seconds', 'target_frames' "
            f"or 'length_of' - not several: got "
            f"{' and '.join(repr(name) for name in given)}",
        )
    ]


def loop_audio_errors(arguments):
    """loop_audio's registered `static_check`: the one-length rule a literal
    workflow can break before it runs."""
    return length_problems(arguments)


def bed_samples(arguments, sample_rate, measure=None):
    """The bed's length in samples at `sample_rate`, and where it came from.

    `arguments` holds `duration_seconds`, `target_frames`, `fps` and
    `length_of` as the task read them; (samples, rate, name) is the length of
    `length_of`'s audio, which `measure()` returns - called only once the
    one-length rule holds, so a refused step loads nothing. Raises ValueError naming the rule
    broken: several lengths, none, `target_frames` without `fps`, or a length
    that comes to no samples.
    """
    problems = length_problems(arguments)
    if problems:
        raise ValueError(problems[0][1])
    if arguments.get("duration_seconds") is not None:
        seconds = arguments["duration_seconds"]
        length, source = int(round(seconds * sample_rate)), "duration_seconds"
    elif arguments.get("target_frames") is not None:
        fps = arguments.get("fps")
        if fps is None:
            raise ValueError(f"{COMMAND} needs 'fps' to count a length in frames")
        frames = arguments["target_frames"]
        length = frames_to_samples(frames, fps, sample_rate)
        source = f"target_frames {frames} at {fps} fps"
    elif arguments.get("length_of") is not None and measure is not None:
        samples, rate, name = measure()
        length = int(round(samples * sample_rate / rate))
        source = f"length_of {name} ({samples / rate:.2f} s at {rate} Hz)"
    else:
        raise ValueError(
            f"{COMMAND} needs one of 'duration_seconds', 'target_frames'/'fps' "
            "or 'length_of' to know how long a bed to make"
        )
    if length <= 0:
        raise ValueError(f"{COMMAND} needs a length above zero, got {length} samples")
    return length, source


def length_of_name(written, resolved):
    """How the log names `length_of`: the reference as the workflow wrote it
    (`previous_result:short`, `variable:clip`), with the location it resolved
    to when that is a different string, so a reader sees both where the
    length came from and which file it was.

    `written` is the step's own argument before references resolve (the
    handler reads it off the task definition), `resolved` the value the task
    was handed. A result object has no location of its own, so a
    `previous_result:` is named by its reference alone (#1973's bounce: "the
    result it names" told the reader neither).
    """
    if isinstance(written, str) and written:
        if isinstance(resolved, str) and resolved != written:
            return f"{written} ({resolved})"
        return written
    if isinstance(resolved, str):
        return resolved
    return "a result with no reference to name it by"


def measure_length_of(length_of, read, name=None):
    """(samples, rate, name) of `length_of`'s audio, or None when unset.

    `read` is audio_utils' `waveform_and_rate`, handed in so this module
    stays below audio_utils (which imports it). `name` is how the log names
    the reference (`length_of_name`); unset, a location names itself. Media
    with no audio track is refused naming 'length_of', the way an 'audio'
    argument with none is: there is no length to size the bed to.
    """
    if length_of is None:
        return None
    if name is None:
        name = length_of_name(None, length_of)
    try:
        waveform, rate = read(length_of, None, "loop_audio 'length_of'")
    except ValueError as error:
        raise ValueError(
            f"loop_audio 'length_of' ({name}) has no audio length to size the "
            f"bed to: {error}"
        ) from error
    return waveform.shape[-1], rate, name
