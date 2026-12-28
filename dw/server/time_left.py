"""How long a running job has left, from the pieces it has already finished.

A job with repeated parts paces itself: the members of a `for_each` list, the
iterations of a step, the segments of a chained take. `TimeLeft` folds the
job's events into those pieces and answers `time_left(now)`, the `progress`
key of the same name. It is arithmetic only: the caller passes the clock, and
nothing outside the run (the up-front estimate, earlier jobs) is read.

- **Pace** is the median time of the finished pieces of one kind, per step
  group, so a list's later members are not held to another step's pace. It is
  per frame when every frame count involved is known, else per piece.
- **The clock leaves out model loading**, and swaps each denoise loop's first
  pass (`first_pass_s` on its first `pipeline_step`, measured in the worker
  apart from the prompt encoding before it) for that loop's median pass. Both
  are one-off costs that would inflate every piece still to come.
- **No figure is better than a wrong one.** `time_left` is None until a piece
  has finished, and while a pipeline step or composed workflow with no pace of
  its own is still ahead. A utility task ahead does not hide the figure; it is
  named in `not_counted`.
- A composed child's steps reach the job's log too (their events carry
  `parent_step`). Only the job's own steps are pieces.
"""

import statistics
from collections import defaultdict
from dataclasses import dataclass

from ..for_each import group_of, is_member_name

MEMBERS = "members"
ITERATIONS = "iterations"
SEGMENTS = "segments"

TASK = "task"

# The events that say a load is over. A download report, a log line or a
# warning arrives in the middle of one
_ENDS_LOADING = (
    "phase",
    "iteration_start",
    "segment_start",
    "pipeline_step",
    "step_end",
)


@dataclass
class _Step:
    """One step of the queued workflow, as `workflow_start` described it."""

    name: str
    kind: str
    frames: int | None
    ended: bool = False
    reused: bool = False

    @property
    def group(self):
        return group_of(self.name)


@dataclass
class _Piece:
    """A piece being rendered: the working clock it started at, its place
    (`number` of `total`), and whether its time can set a pace."""

    started: float
    number: int = 1
    total: int = 1
    frames: int | None = None
    frames_ahead: int | None = None
    measurable: bool = True


class _Paces:
    """The (seconds, frames) of the finished pieces of one kind."""

    def __init__(self):
        self.samples = []

    def add(self, seconds, frames):
        self.samples.append((max(seconds, 0.0), frames))

    def seconds(self):
        """The median piece, or None before one has finished."""
        if not self.samples:
            return None
        return statistics.median(seconds for seconds, _ in self.samples)

    def seconds_per_frame(self):
        """The median pace per frame, or None when a piece's count is not
        known."""
        if not self.samples or not all(frames for _, frames in self.samples):
            return None
        return statistics.median(seconds / frames for seconds, frames in self.samples)


class _WorkingClock:
    """Seconds spent on the work itself: the wall clock less model loading,
    with each denoise loop's first pass counted as that loop's median one."""

    def __init__(self):
        self._loaded = 0.0
        self._loading_since = None
        # The first passes' excess of the denoise loops before this one
        self._excess = 0.0
        self._first_pass = None
        self._gaps = []
        self._last_pass = None
        self._last_pass_at = None

    def read(self, now):
        return self._without_loading(now) - self._excess - self._loop_excess()

    def loading_started(self, now):
        if self._loading_since is None:
            self._loading_since = now

    def loading_ended(self, now):
        """Whether a load was open."""
        if self._loading_since is None:
            return False
        self._loaded += now - self._loading_since
        self._loading_since = None
        return True

    def pass_ended(self, number, first_pass, now):
        at = self._without_loading(now)
        # The count starts over with each denoise loop
        if self._last_pass is None or number is None or number <= self._last_pass:
            self._excess += self._loop_excess()
            self._first_pass, self._gaps = first_pass, []
        else:
            self._gaps.append(at - self._last_pass_at)
        self._last_pass, self._last_pass_at = number, at

    def _without_loading(self, now):
        until = now if self._loading_since is None else self._loading_since
        return until - self._loaded

    def _loop_excess(self):
        """0 until a second pass says what a steady one takes."""
        if self._first_pass is None or not self._gaps:
            return 0.0
        return self._first_pass - statistics.median(self._gaps)


class TimeLeft:
    """One job's finished and running pieces, folded from its events."""

    def __init__(self):
        self._steps = None
        self._clock = _WorkingClock()
        self._paces = defaultdict(_Paces)
        # The running step, where in the workflow the steps after it start,
        # and its open pieces
        self._step = None
        self._next = 0
        self._member = self._iteration = self._segment = None
        # Composed children the events are inside of
        self._depth = 0
        # Whether the innermost running step is past its own load, so that a
        # load now is a task fetching its model in the middle of its work
        self._working = False
        self._loading_mid_work = False

    def note(self, event, now):
        """Fold one of the job's events, received at `now`."""
        kind = event.get("event")
        self._note_loading(kind, event, now)
        if kind == "workflow_start":
            # The first is the job's; a composed child emits its own
            if self._steps is None:
                self._steps = [
                    _Step(entry["step"], entry["kind"], entry.get("frames"))
                    for entry in event.get("step_kinds") or []
                ]
        elif kind == "pipeline_step":
            self._clock.pass_ended(event.get("step"), event.get("first_pass_s"), now)
        elif kind == "step_start":
            self._working = False
            if event.get("parent_step") is not None:
                self._depth += 1
            else:
                self._start_step(event.get("step"), now)
        elif kind == "step_end":
            if event.get("parent_step") is not None:
                self._depth = max(self._depth - 1, 0)
            else:
                self._end_step(bool(event.get("reused")), now)
        elif kind == "iteration_start":
            self._working = True
            if not self._depth:
                self._start_iteration(event, now)
        elif kind == "segment_start" and not self._depth:
            self._start_segment(event, now)

    def time_left(self, now):
        """`{seconds, basis, finished, total, not_counted}`, or None when this
        run's own pieces cannot say."""
        if not self._steps:
            return None
        clock = self._clock.read(now)
        seconds, counted, not_counted = 0.0, None, []
        if self._step is not None:
            rest = self._rest_of_step(clock)
            if rest is not None:
                seconds, counted = rest, self._step
            elif self._step.kind != TASK:
                return None
            else:
                not_counted.append(self._step.group)
        for step in self._steps[self._next :]:
            whole = self._whole_step(step)
            if whole is not None:
                seconds += whole
                counted = counted or step
            elif step.kind != TASK:
                return None
            elif step.group not in not_counted:
                not_counted.append(step.group)
        # Nothing measured is left, or the last piece has outrun its pace
        if counted is None or round(seconds) < 1:
            return None
        return {
            "seconds": round(seconds),
            **self._basis(counted),
            "not_counted": not_counted,
        }

    # Folding

    def _note_loading(self, kind, event, now):
        if kind == "phase" and event.get("phase") == "loading":
            self._clock.loading_started(now)
            self._loading_mid_work = self._working
        elif kind in _ENDS_LOADING and self._clock.loading_ended(now):
            # A task that loads its model mid-work says nothing between the
            # load and its result, so the two cannot be told apart
            silent = kind in ("iteration_start", "step_end")
            if self._loading_mid_work and (silent or event.get("phase") == "saving"):
                for piece in (self._member, self._iteration, self._segment):
                    if piece is not None:
                        piece.measurable = False

    def _start_step(self, name, now):
        self._depth = 0
        self._step = self._member = self._iteration = self._segment = None
        for position, step in enumerate(self._steps or []):
            if step.name == name:
                self._step, self._next = step, position + 1
                self._member = _Piece(self._clock.read(now), frames=step.frames)
                return

    def _end_step(self, reused, now):
        step = self._step
        if step is None:
            return
        step.ended, step.reused = True, reused
        self._end_iteration(now)
        if is_member_name(step.name) and not reused:
            self._finish(MEMBERS, self._member, now)
        self._step = self._member = None

    def _start_iteration(self, event, now):
        self._end_iteration(now)
        self._iteration = _Piece(
            self._clock.read(now), event["iteration"], event["total_iterations"]
        )

    def _end_iteration(self, now):
        self._end_segment(now)
        if self._iteration is not None and self._iteration.total > 1:
            self._finish(ITERATIONS, self._iteration, now)
        self._iteration = None

    def _start_segment(self, event, now):
        # Another attempt at the running segment starts its clock over
        if self._segment is None or self._segment.number != event["segment"]:
            self._end_segment(now)
        self._segment = _Piece(
            self._clock.read(now),
            event["segment"],
            event["total_segments"],
            event.get("frames"),
            event.get("frames_ahead"),
        )

    def _end_segment(self, now):
        if self._segment is not None and self._segment.total > 1:
            self._finish(SEGMENTS, self._segment, now)
        self._segment = None

    def _finish(self, basis, piece, now):
        if piece.measurable and self._step is not None:
            self._paces[basis, self._step.group].add(
                self._clock.read(now) - piece.started, piece.frames
            )

    # Reading

    def _pace(self, basis, step):
        return self._paces.get((basis, step.group)) or _Paces()

    def _group(self, step):
        return [other for other in self._steps if other.group == step.group]

    def _whole_step(self, step):
        """What a step takes at its group's pace, or None without one."""
        pace = self._pace(MEMBERS, step)
        if all(member.frames for member in self._group(step)):
            per_frame = pace.seconds_per_frame()
            if per_frame is not None:
                return per_frame * step.frames
        return pace.seconds()

    def _rest_of_step(self, clock):
        """What the running step has left, from its smallest measured
        pieces, or None."""
        rest = self._rest_of_iteration(clock)
        if rest is not None and self._iteration is not None:
            ahead = self._iteration.total - self._iteration.number
            if ahead:
                pace = self._pace(ITERATIONS, self._step).seconds()
                rest = None if pace is None else rest + ahead * pace
        if rest is not None:
            return rest
        whole = self._whole_step(self._step)
        return None if whole is None else _remaining(whole, self._member, clock)

    def _rest_of_iteration(self, clock):
        segment = self._segment
        if segment is not None:
            rest = self._rest_of_segments(segment, clock)
            if rest is not None:
                return rest
        if self._iteration is None:
            return None
        pace = self._pace(ITERATIONS, self._step).seconds()
        return None if pace is None else _remaining(pace, self._iteration, clock)

    def _rest_of_segments(self, segment, clock):
        pace = self._pace(SEGMENTS, self._step)
        per_frame = pace.seconds_per_frame()
        if (
            per_frame is not None
            and segment.frames
            and segment.frames_ahead is not None
        ):
            running = per_frame * segment.frames
            ahead = per_frame * segment.frames_ahead
        elif pace.seconds() is not None:
            running = pace.seconds()
            ahead = running * (segment.total - segment.number)
        else:
            return None
        return _remaining(running, segment, clock) + ahead

    def _basis(self, step):
        """The pieces the figure is read from: the job's largest repeated
        part that has a finished one."""
        if self._pace(MEMBERS, step).samples:
            members = [member for member in self._group(step) if not member.reused]
            return {
                "basis": MEMBERS,
                "finished": sum(member.ended for member in members),
                "total": len(members),
            }
        by_segment = self._segment is not None and self._pace(SEGMENTS, step).samples
        if by_segment and self._iteration_is_whole(step):
            basis, piece = SEGMENTS, self._segment
        else:
            basis, piece = ITERATIONS, self._iteration
        return {"basis": basis, "finished": piece.number - 1, "total": piece.total}

    def _iteration_is_whole(self, step):
        """Whether the running iteration is all there is to count, no other
        having finished."""
        repeated = self._iteration is not None and self._iteration.total > 1
        return not (repeated and self._pace(ITERATIONS, step).samples)


def _remaining(pace, piece, clock):
    """What a running piece has left at `pace`: nothing once it is past it."""
    return max(pace - max(clock - piece.started, 0.0), 0.0)
