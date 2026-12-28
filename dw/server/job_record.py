"""A job and the vocabulary a job is described in: its states, the forms of
cost acknowledgement, the spec fields a rerun needs and the event bound.

`Job` is the live record the runner and the SSE clients share; `JobHistory`
(`job_history.py`) persists the finished ones and `JobManager` (`jobs.py`)
queues them.
"""

import secrets
import threading
import time
import uuid

from ..devices import label_of
from ..download_watch import format_progress
from ..workflow_run import SEED_BITS
from ..workspace import DEFAULT_WORKSPACE_NAME
from .time_left import TimeLeft

QUEUED = "queued"
RUNNING = "running"
SUCCEEDED = "succeeded"
FAILED = "failed"
CANCELLED = "cancelled"
TERMINAL_STATES = (SUCCEEDED, FAILED, CANCELLED)

# The prefix every restart tombstone's error starts with (#1220) - what a
# batch is matched on. job_history holds the texts written with it
RESTART_PREFIX = "server restart:"
# The same prefix as the SQL LIKE pattern history selects a batch with (#1266)
RESTART_LIKE = RESTART_PREFIX + "%"
# A list row's `reason` is the error's first line, clipped to this (#1449)
REASON_MAX = 160


def row_reason_fields(status, error, server_instance=None):
    """The list-row fields a job's end leaves (#1449), shared by the live
    summary and history's: `reason`, the error's first line clipped to
    REASON_MAX with a trailing `…`, on a failed or cancelled job that has
    an error; `restart_batch`, its `server_instance`, on a restart tombstone
    only (cancelled, a `server restart:` error, an instance recorded). Each
    is absent, never null, when it does not apply - the full error and its
    traceback stay on the job's detail."""
    if status not in (FAILED, CANCELLED) or not error:
        return {}
    lines = str(error).strip().splitlines()
    first = lines[0].strip() if lines else ""
    if not first:
        return {}
    if len(first) > REASON_MAX:
        first = first[:REASON_MAX].rstrip() + "…"
    fields = {"reason": first}
    if (
        status == CANCELLED
        and server_instance
        and str(error).startswith(RESTART_PREFIX)
    ):
        fields["restart_batch"] = server_instance
    return fields


# Which form of cost acknowledgement a job was queued with (#85): none (the
# web UI and every HTTP caller that sends nothing), a bare boolean, or one
# bound to the plan that was validated
ACK_NONE = "none"
ACK_BOOLEAN = "boolean"
ACK_BOUND = "bound"

# The spec fields a rerun needs - shared by persistence and live rerun
RERUN_SPEC_KEYS = (
    "workflow_path",
    "workflow",
    "base_dir",
    # A rerun belongs in the workspace the original ran in, so the roots
    # that decided that are part of what history keeps
    "workspace",
    "output_dir",
    "asset_dir",
    # so a rerun is attributed to the same catalog entry
    "catalog_name",
    "workflow_dir",
    # what the original run was consented to, kept for the record - a
    # rerun's own request decides its form
    "acknowledged_cost",
    # the note it was submitted with, carried to the rerun's own run
    "note",
    # the requests-ledger link (#1458): a rerun serves the same item
    "request",
    "item",
    # what each 'preference:' step resolved to: a rerun replays it, so it
    # runs the same target unless it asks for another tier (#1626)
    "preferences",
    # the card the job was pinned to (request `device`, #2062): a rerun
    # waits for the same card, and one whose card is gone is refused
    "device",
)

RERUN_SEED_UNKNOWN = "rerun_seed_unknown"


def keep_drawn_seed(arguments, variable, realized):
    """`arguments` with the parent's drawn seed folded into `variable`, and
    the warnings that says - for a rerun with overrides, so a draft
    promoted with one changed variable keeps the parent's staging.

    A template whose seed variable defaults to null draws the seed at run
    time; the number lives only in the realized workflow (`realized`, the
    run's `workflow.json`, top-level `seed`), never in the job's arguments.
    An argument already naming the seed is kept. When the realized seed is
    not on record (a run directory swept, or a job from before run
    tracking) the arguments are left alone and a `rerun_seed_unknown`
    warning says the rerun draws a fresh one."""
    if variable is None or arguments.get(variable) is not None:
        return arguments, []
    seed = (realized or {}).get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool):
        return {**arguments, variable: seed}, []
    return arguments, [
        f"{RERUN_SEED_UNKNOWN}: the seed the original run drew for "
        f"'{variable}' is not on record, so this rerun uses the variable's "
        "default (a fresh seed when that is null) and may not keep the "
        "original's staging"
    ]


# A long run emits thousands of progress events; the tail is what explains
# the outcome. Bounded so history stays a summary store, not an event log
def rerun_arguments(arguments, overrides, new_seed, variable, realized):
    """A rerun's (arguments, warnings): `overrides` merged over the stored
    `arguments`, and the seed in `variable` settled. Overrides keep the seed
    the original drew (`keep_drawn_seed`, over `realized()`), unless one of
    them is an explicit null for the seed - "draw fresh", not a gap to fill.
    `new_seed` draws one here. Raises ValueError when it cannot."""
    overrides = overrides or {}
    arguments = {**arguments, **overrides}
    warnings = []
    draws_fresh = variable is not None and overrides.get(variable, 1) is None
    if not new_seed and not draws_fresh:
        arguments, warnings = keep_drawn_seed(arguments, variable, realized())
    if new_seed:
        if variable in overrides:
            raise ValueError(
                f"'new_seed' and an override of the seed variable "
                f"'{variable}' cannot both be given"
            )
        if variable is None:
            raise ValueError(
                "This workflow does not draw its seed from a variable, so "
                "a rerun cannot change it. A workflow with no seed at all "
                "already draws a fresh one every run."
            )
        # Bounded so the number survives its trip through a browser as
        # JSON - see SEED_BITS
        arguments = {**arguments, variable: secrets.randbits(SEED_BITS)}
    return arguments, warnings


MAX_PERSISTED_EVENTS = 200


class Job:
    """One workflow execution request and everything observed about it."""

    def __init__(self, spec):
        self.id = uuid.uuid4().hex[:12]
        self.spec = spec
        self.workflow_name = spec["workflow_name"]
        self.catalog_name = spec.get("catalog_name")
        self.status = QUEUED
        # Set by JobManager.cancel on a running job: the job's thread
        # checks it before sending Execute, since a cancel that reaches an
        # idle worker is ignored
        self.cancel_requested = False
        self.created_at = time.time()
        self.started_at = None
        self.finished_at = None
        self.manifest = []
        # A copy: run-time warnings are appended to this list (see
        # _note_progress) and the spec is what a rerun is built from
        self.warnings = list(spec.get("warnings", []))
        self.error = None
        self.traceback = None
        # Which run this job turned out to be - reported by the worker's
        # run_start event, unknown until then and forever for a job that
        # never got that far
        self.run_id = None
        self.run_dir = None
        self.run_version = None
        # The card the job ran on - its ordinal ("cuda:1") and its name
        # ("NVIDIA GeForce RTX 3090", None for a card with none) - set when
        # it starts running, so None while queued and forever for a job
        # cancelled before it ran (#462, #693). `device` is the two as one
        # label
        self.device_ordinal = None
        self.device_card = None
        # Which form of cost acknowledgement queued this job (#85)
        self.acknowledged = spec.get("acknowledged") or ACK_NONE
        # The note it was submitted with; written as the run note at run_start
        self.note = spec.get("note")
        self.rerun_of = spec.get("rerun_of")
        self.request = spec.get("request")
        self.item = spec.get("item")
        # The worker's own high-water mark for this run, from its final
        # memory_info message - None for a run that never got that far (#243)
        self.host_memory_peak_rss_mb = None
        # This job's own contribution to that process-lifetime figure -
        # growth since the job's first phase boundary, or the job's current
        # rss when it caused no growth (#272). None for a run that never got
        # a memory_info message at all
        self.host_memory_job_peak_rss_mb = None
        # The largest committed reading during the run (RssAnon + RssShmem +
        # the driver's pinned pages) - RSS without the checkpoint pages the
        # worker maps, which are page cache (#869). None where the platform
        # has no split
        self.host_memory_job_peak_committed_mb = None
        # The host RAM it was projected to hold at its peak when admitted,
        # (mb, basis, runs) - plus inherited_from when basis is inherited -
        # or None (host_ram_need.py, #869)
        self.host_ram_need = None
        # The Hub repos admission found the job names (Admission.repos_named),
        # stamped into dw/model_use.py when its run starts (#1445). Not
        # persisted: a restored job never starts again
        self.repos_named = []
        # Why dispatch is holding it while it is queued - "waiting for host
        # RAM: ..." - or None; a live state, never a warning (#869)
        self.wait_render = None
        self._waiting_for = None
        # "host_ram" | "gpu_busy" | "card_busy" | None: which wait waiting_for describes
        self.wait_kind = None
        self.events = []
        # The running summary a poll reads - see _note_progress. Kept as the
        # events arrive rather than derived from the log on request, because
        # the log is trimmed to its last MAX_PERSISTED_EVENTS and a caller
        # polling a long render should not have to page through it to learn
        # that something moved
        self.last_event_at = None
        self.phase = None
        self.phase_detail = None
        self.phase_started_at = None
        self.step_name = None
        self.parent_step = None
        self.step_index = None
        self.total_steps = None
        self.denoise_step = None
        self.denoise_total_steps = None
        # The run's own finished pieces, which progress()'s time_left is
        # worked out from
        self.time_left = TimeLeft()
        self.condition = threading.Condition()

    @property
    def device(self):
        """`"cuda:1 NVIDIA GeForce RTX 3090"`, or None before it ran."""
        return label_of(self.device_ordinal, self.device_card)

    def add_event(self, event):
        with self.condition:
            # `at` is seconds since the job started (since it was created,
            # for the events before that). Phases say what a step is waiting
            # on; only a clock on each event says what it cost - the
            # lead-in from `step_start` to the first `pipeline_step` on a
            # reused pipeline is the number a "slow start" report needs
            since = self.started_at if self.started_at is not None else self.created_at
            now = time.time()
            self.time_left.note(event, now)
            if event.get("event") == "segment_start":
                # The figure exists only while the job runs. Written onto the
                # event, what it said can be read against what happened
                left = self.time_left.time_left(now)
                event = {**event, "time_left_seconds": left and left["seconds"]}
            self.events.append(
                {"seq": len(self.events), "at": round(now - since, 1), **event}
            )
            self._note_progress(event)
            self.condition.notify_all()

    def _note_progress(self, event):
        """Fold one event into the running summary.

        A single-step generation emits `generating` and then nothing until it
        is done, so 'no new events' is the normal state of a healthy run and
        says nothing about whether it is progressing. What answers that is
        how long it has been that way, and how far into the denoise loop it
        got - both of which are here rather than in the event log.
        """
        now = time.time()
        self.last_event_at = now
        kind = event.get("event")
        if kind == "phase":
            self.phase = event.get("phase")
            self.phase_detail = event.get("detail")
            self.phase_started_at = now
        elif kind == "pipeline_step":
            self.denoise_step = event.get("step")
            self.denoise_total_steps = event.get("total_steps")
        elif kind == "download_progress":
            # Folded into phase_detail rather than a field of its own - a
            # poller already reads phase_detail for what the loading phase
            # is waiting on, and the next "phase" event (loading ending)
            # overwrites it same as any other detail (#343)
            self.phase_detail = format_progress(
                event.get("repo_id"),
                event.get("downloaded_bytes"),
                event.get("bytes_per_second"),
                event.get("seconds_since_bytes_changed"),
            )
        elif kind == "warning":
            # Both channels, on purpose: the event log keeps the moment it
            # happened, `warnings` keeps it where a caller who polled the
            # finished job will actually look, since a warning about the
            # artifact outlives the run that noticed it (#82). The step it
            # fired in is the run's, not the warning's - the engine warns
            # from inside a step without knowing which one it is.
            #
            # A phase-stall report (#176) is the exception: it is a moment,
            # not a fact about the result - a 90 s cold load says "still in
            # phase 'loading'" three times and then succeeds - so it stays
            # in the event log only. `warnings` is the channel a consumer
            # reads after the run, and the regression suites assert it is
            # empty on a clean one.
            message = event.get("message")
            if message and event.get("kind") != "phase_stall":
                named = f"{self.step_name}: {message}" if self.step_name else message
                if named not in self.warnings:
                    self.warnings.append(named)
        elif kind == "step_end":
            # A finished step's files are on disk now; the manifest a poll
            # reads should name them mid-run, not only once the job ends.
            # record_manifest replaces this with the run's own at the end
            # (#799)
            if event.get("files"):
                self.manifest.append(
                    {
                        "step": event.get("step"),
                        "files": event["files"],
                        "subfolder": event.get("subfolder") or "",
                    }
                )
        elif kind == "step_start":
            self.step_name = event.get("step")
            # A sub-workflow counts its own steps from zero; what a caller
            # watching a composed run needs is where the run it queued has
            # got to, so the parent's counter wins when the event carries
            # one and the step name stays the child's (#90)
            self.parent_step = event.get("parent_step")
            self.step_index = event.get("parent_index", event.get("index"))
            self.total_steps = event.get("parent_total_steps", event.get("total_steps"))
            # A new step's denoise loop has not started; the previous step's
            # count would read as this one's progress
            self.denoise_step = None
            self.denoise_total_steps = None

    def progress(self):
        """Where a running job has got to, or None for one that has not
        started - a terminal job has a manifest, which is a better answer
        than a stale phase, except for FAILED: the manifest is only the
        steps that finished, not the one that was running when the job died,
        and that phase (`loading` / `generating` / `decoding` / `saving`) is
        the fastest way to tell what killed it without reading a traceback
        (#269). Frozen at `finished_at` rather than read against the current
        clock, so `seconds_in_phase` reports how long the dead step had been
        running rather than growing forever after the job is long over."""
        if self.last_event_at is None or self.status not in (RUNNING, FAILED):
            return None
        now = (
            self.finished_at
            if self.status == FAILED and self.finished_at
            else time.time()
        )
        summary = {
            "step": self.step_name,
            # The step of the queued workflow the one above is running
            # inside, for a composed run; null when they are the same thing
            "parent_step": self.parent_step,
            "step_index": self.step_index,
            "total_steps": self.total_steps,
            "phase": self.phase,
            "phase_detail": self.phase_detail,
            "seconds_in_phase": (
                round(now - self.phase_started_at, 1) if self.phase_started_at else None
            ),
            # The one number that separates a slow run from a hung one -
            # but only once the denoise loop is running, see below
            "seconds_since_event": round(now - self.last_event_at, 1),
            # Always present, null until the loop starts. A key that only
            # appears once there is a count to report cannot be told apart
            # from a key that is missing because nothing is happening: the
            # lead-in to `generating` - encoding the prompt and any
            # reference image or audio - is over a minute of silence on a
            # large video model, and read as an absent counter it looks
            # exactly like a wedged denoise loop. Null here means the loop
            # has not started; a number that stops moving is the stuck one
            "denoise_step": self.denoise_step,
            "denoise_total_steps": self.denoise_total_steps,
            "time_left": self._time_left(now),
        }
        return summary

    def _time_left(self, now):
        """The whole job's figure (time_left.py): None unless it is running."""
        if self.status != RUNNING:
            return None
        with self.condition:
            return self.time_left.time_left(now)

    def finish(self, status, error=None, traceback_text=None):
        self.status = status
        self.finished_at = time.time()
        self.error = error
        self.traceback = traceback_text
        self.add_event({"event": "job_status", "status": status})

    def events_after(self, after_seq):
        # Clamped: an 'after' below -1 would slice from the END of the log
        # (events[-4:] for after=-5) and silently drop the earlier events a
        # client asking for everything expects
        after_seq = max(after_seq, -1)
        with self.condition:
            return self.events[after_seq + 1 :]

    def wait_for_event(self, after_seq, timeout):
        """Block until an event past after_seq exists or the job ends."""
        with self.condition:
            if len(self.events) > after_seq + 1 or self.status in TERMINAL_STATES:
                return
            self.condition.wait(timeout)

    @property
    def waiting_for(self):
        """Why dispatch holds the job. A wait that changes with the clock
        (`wait_render`) is rendered on each read (#1618)."""
        render = self.wait_render
        return render() if render is not None else self._waiting_for

    @waiting_for.setter
    def waiting_for(self, message):
        self.wait_render = None
        self._waiting_for = message

    def summary(self):
        return {
            "id": self.id,
            "workflow": self.workflow_name,
            "workflow_name": self.catalog_name,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            # Which workspace this job runs in - a live job's spec may not
            # carry one yet (e.g. a caller that never named a workspace),
            # so it defaults the same way history's column does
            "workspace": self.spec.get("workspace") or DEFAULT_WORKSPACE_NAME,
            "run_id": self.run_id,
            # The run's ordinal - 'v4' - so the job that just ran can be
            # named the way the gallery will name it
            "run_version": self.run_version,
            "device": self.device,
            # The card the request pinned the job to, None when unpinned;
            # `device` stays the card it ran on (#2062)
            "requested_device": self.spec.get("device"),
            "acknowledged": self.acknowledged,
            # A cancel asked of a running job that has not stopped yet: a
            # model load or a task has no checkpoint, so the job stays
            # `running` for a while after the request (#892)
            **(
                {"cancel_requested": True}
                if self.cancel_requested and self.status == RUNNING
                else {}
            ),
            **(
                {"waiting_for": self.waiting_for}
                if self.waiting_for and self.status == QUEUED
                else {}
            ),
            **({"note": self.note} if self.note else {}),
            **({"rerun_of": self.rerun_of} if self.rerun_of else {}),
            **({"request": self.request} if self.request else {}),
            **({"item": self.item} if self.item else {}),
            # A live job is never a tombstone (the sweep writes those into a
            # dead server's rows), so only `reason` can apply here
            **row_reason_fields(self.status, self.error),
        }

    def detail(self):
        return {
            **self.summary(),
            "arguments": self.spec.get("arguments", {}),
            **(
                {"overrides": self.spec["overrides"]}
                if self.spec.get("overrides")
                else {}
            ),
            # What each 'preference:' step resolved to, as admission pinned
            # it (dw/preferences.py) - absent for a job with none
            **(
                {"preferences": self.spec["preferences"]}
                if self.spec.get("preferences")
                else {}
            ),
            "warnings": self.warnings,
            "manifest": self.manifest,
            "error": self.error,
            "traceback": self.traceback,
            "event_count": len(self.events),
            "run_dir": self.run_dir,
            "acknowledged_cost": self.spec.get("acknowledged_cost"),
            "progress": self.progress(),
            "host_memory_job_peak_committed_mb": self.host_memory_job_peak_committed_mb,
        }
