"""Experimental keyframe pins on MiniMax-H3 ref2va (#2017 stage B, #2033).

A ref2va call may pass `keyframes: [{image, frame}]` - one to four stills, each
pinned to a pixel frame of the render - and `keyframe_until`, the sigma the pins
hold down to. Each still is VAE-encoded the way a condition is, noised from its
own generator, and packed as extra condition rows after the reference and guide
rows, at the target's own rotary time for its frame
(`h3_keyframe_steps.DwH3KeyframePackStep`). While sigma > `keyframe_until` the
rows condition the forward; past it they are released - dropped from the
forward, their latents kept, their velocity zero (`released_rows`, read by
`h3_windows.DwH3WindowedLoopDenoiser`).

Refused unless the server process sets DW_EXPERIMENTAL_REMAKE_KEYFRAMES=1, on
anything but ref2va, with windows, past four keyframes, a frame outside the
render or a `keyframe_until` outside [0, 1] - before the run
(`keyframe_errors`, from `dw.validation`) and again at the call
(`keyframe_refusal`, `h3_keyframe_steps`).

This module holds the names and pure rules and imports no diffusers, so
validation can import it; the block is in h3_keyframe_steps.py.
"""

import os
from numbers import Real

from .. import references
from ..adapter_compatibility import (
    FROM_PRETRAINED_KEY,
    REFERENCE_WORKFLOWS,
    WORKFLOW_KEY,
)
from ..references import render_path
from .h3_rules import (
    HYBRID_WINDOWS_INPUT,
    REFINE_WINDOWS_INPUT,
    not_h3,
)

KEYFRAMES_INPUT = "keyframes"
KEYFRAME_UNTIL_INPUT = "keyframe_until"
KEYFRAME_LIMIT = 4
DEFAULT_KEYFRAME_UNTIL = 0.9
KEYFRAME_KEYS = ("image", "frame")
REMAKE_KEYFRAMES_ENV_VAR = "DW_EXPERIMENTAL_REMAKE_KEYFRAMES"
# The block's state key: [(start, count, until)] in latent rows, read by the
# windowed loop denoiser to release the rows once sigma <= until
KEYFRAME_RELEASE_ROWS = "dw_keyframe_release_rows"
_WINDOW_INPUTS = (REFINE_WINDOWS_INPUT, HYBRID_WINDOWS_INPUT)


def remake_keyframes_enabled():
    """Whether the keyframe pins' flag is on in this process."""
    return os.environ.get(REMAKE_KEYFRAMES_ENV_VAR) == "1"


def flag_problem():
    return (
        f"{KEYFRAMES_INPUT} is experimental (#2017), refused unless "
        f"{REMAKE_KEYFRAMES_ENV_VAR}=1 is set where the server runs"
    )


def _unresolved(value):
    return isinstance(value, str) and references.is_ref(references.UNRESOLVED, value)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def until_problem(value):
    """Why `value` cannot be a `keyframe_until`, or None."""
    if value is None or _unresolved(value):
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        return f"a sigma in [0, 1], got {value!r}"
    return None


def frame_problem(frame, num_frames):
    """Why `frame` cannot pin a keyframe in a render of `num_frames` pixel
    frames (None: not yet known), or None."""
    if _unresolved(frame):
        return None
    if not _is_int(frame):
        return f"a pixel frame index, got {frame!r}"
    if frame < 0 or (_is_int(num_frames) and frame >= num_frames):
        upper = num_frames if _is_int(num_frames) else "num_frames"
        return f"must be in [0, {upper}), got {frame}"
    return None


def keyframe_problems(arguments, num_frames=None):
    """[(argument path suffix, message)] for a step's `keyframes` and
    `keyframe_until`, the flag and the ref2va route aside. `num_frames` is the
    render's pixel frame count, or None when it is not known."""
    problems = []
    keyframes = arguments.get(KEYFRAMES_INPUT)
    until = arguments.get(KEYFRAME_UNTIL_INPUT)
    problem = until_problem(until)
    if problem:
        problems.append(((KEYFRAME_UNTIL_INPUT,), problem))
    if keyframes is None:
        if until is not None:
            problems.append(
                (
                    (KEYFRAME_UNTIL_INPUT,),
                    f"sets how long {KEYFRAMES_INPUT} hold, and there are none",
                )
            )
        return problems
    if _unresolved(keyframes):
        return problems
    if not isinstance(keyframes, (list, tuple)) or not keyframes:
        problems.append(
            (
                (KEYFRAMES_INPUT,),
                f"a list of 1 to {KEYFRAME_LIMIT} {{image, frame}}, got {keyframes!r}",
            )
        )
        return problems
    if len(keyframes) > KEYFRAME_LIMIT:
        problems.append(
            (
                (KEYFRAMES_INPUT,),
                f"at most {KEYFRAME_LIMIT} keyframes, got {len(keyframes)}",
            )
        )
    for index, keyframe in enumerate(keyframes):
        where = (KEYFRAMES_INPUT, index)
        if _unresolved(keyframe):
            continue
        if not isinstance(keyframe, dict):
            problems.append((where, f"an {{image, frame}}, got {keyframe!r}"))
            continue
        unknown = sorted(set(keyframe) - set(KEYFRAME_KEYS))
        missing = [key for key in KEYFRAME_KEYS if keyframe.get(key) is None]
        if unknown:
            problems.append(
                (where, f"takes only image, frame, not {', '.join(unknown)}")
            )
        if missing:
            problems.append((where, f"needs {', '.join(missing)}"))
        if keyframe.get("frame") is not None:
            problem = frame_problem(keyframe["frame"], num_frames)
            if problem:
                problems.append((where + ("frame",), problem))
    return problems


def windows_problem(arguments):
    """Why a step's keyframes cannot run with its windows, or None."""
    for name in _WINDOW_INPUTS:
        if arguments.get(name) is not None:
            return f"cannot be combined with {name}: keyframes run on the whole-sequence forward"
    return None


def keyframe_refusal(arguments, ref2va, num_frames=None):
    """The first reason a call cannot take its `keyframes`, as one message, or
    None - the run-time twin of `keyframe_errors`."""
    keyframes = arguments.get(KEYFRAMES_INPUT)
    if keyframes is None and arguments.get(KEYFRAME_UNTIL_INPUT) is None:
        return None
    if not remake_keyframes_enabled():
        return f"{KEYFRAMES_INPUT}: {flag_problem()}"
    if keyframes is not None and not ref2va:
        return f"{KEYFRAMES_INPUT}: runs on ref2va only (pass references), not t2va or fl2va"
    problem = windows_problem(arguments) if keyframes is not None else None
    if problem:
        return f"{KEYFRAMES_INPUT}: {problem}"
    for where, message in keyframe_problems(arguments, num_frames):
        return f"{render_path(where)}: {message}"
    return None


def _is_ref2va(pipeline, arguments):
    from_pretrained = pipeline.get(FROM_PRETRAINED_KEY)
    workflow = (
        from_pretrained.get(WORKFLOW_KEY) if isinstance(from_pretrained, dict) else None
    )
    return workflow in REFERENCE_WORKFLOWS or arguments.get("references") is not None


def keyframe_errors(workflow_definition, source_indices=None):
    """Every `keyframes` / `keyframe_until` refused before the run, as
    [{path, message}]: the flag off, a step off MiniMax-H3 or off ref2va, with
    windows, past the limit, a frame outside the render, an until outside
    [0, 1]."""
    errors = []
    for _, _, pipeline, source, where in references.iter_steps(
        workflow_definition.get("steps"), source_indices, "pipeline"
    ):
        arguments = pipeline.get("arguments")
        if not isinstance(arguments, dict):
            continue
        keyframes = arguments.get(KEYFRAMES_INPUT)
        until = arguments.get(KEYFRAME_UNTIL_INPUT)
        if keyframes is None and until is None:
            continue
        base = ("steps", source, "pipeline", "arguments")
        named = KEYFRAMES_INPUT if keyframes is not None else KEYFRAME_UNTIL_INPUT

        def error(suffix, message):
            errors.append({"path": render_path(base + suffix), "message": message})

        if not remake_keyframes_enabled():
            error((named,), flag_problem())
            continue
        problem = not_h3(pipeline, named, taken_by=REFERENCE_WORKFLOWS)
        if problem:
            error((named,), problem)
            continue
        if keyframes is not None and not _is_ref2va(pipeline, arguments):
            error(
                (KEYFRAMES_INPUT,),
                f"{KEYFRAMES_INPUT} runs on ref2va only (pass references), not t2va or fl2va",
            )
            continue
        if keyframes is not None:
            problem = windows_problem(arguments)
            if problem:
                error((KEYFRAMES_INPUT,), f"{KEYFRAMES_INPUT} {problem}")
        num_frames = arguments.get("num_frames")
        for suffix, message in keyframe_problems(arguments, num_frames):
            error(suffix, f"{suffix[0]}: {message}")
    return errors


def released_rows(entries, t, device):
    """The keyframe rows released at loop timestep `t` (sigma = 1 - t), as one
    index tensor, or None: an entry `(start, count, until)` is held while
    sigma > until (Viggle holds while sigma >= until; strict here, so 0 holds
    every step and 1 none) and released after."""
    import torch

    sigma = 1.0 - float(t)
    rows = [
        torch.arange(start, start + count, device=device)
        for start, count, until in entries or ()
        if not sigma > until
    ]
    return torch.cat(rows) if rows else None
