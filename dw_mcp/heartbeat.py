"""The progress heartbeat a blocking wait sends while it polls.

A client cuts a tool call that sends nothing for its idle limit - Claude
Code's is 5 min on an HTTP server (docs/MCP.md, "Client time limits") - and
a progress notification resets that clock. So `diagnose.wait_for_job` hands
every poll to a `Heartbeat`, which reports at least every
HEARTBEAT_SECONDS whatever the job is doing (a silent lead-in, `saving`),
and also on a phase or denoise change, never more than once per poll.

`progress` is the seconds waited, not the denoise step: MCP needs it to
grow, and a denoise counter restarts with every step. The message is
built from the job's `progress` block.

This module knows nothing of the MCP SDK: it takes a plain
`report(progress, total, message)` callable. Turning a tool's `Context`
into one is the tool surface's job (`dw_mcp/tools_jobs.py`: `reporter_for`).
"""

import logging
import time

logger = logging.getLogger(__name__)

# A heartbeat at least this often, in seconds, while a wait blocks. Far
# under any idle limit a client documents, and a few lines a minute
HEARTBEAT_SECONDS = 15.0


def progress_message(job):
    """One line saying where a job has got to, from its `progress` block:
    `generating (MiniMax-H3) step 2/3, denoise 14/30, 6s since event`.
    A job with no progress block (queued, just started) is its status."""
    status = job.get("status") or "unknown"
    progress = job.get("progress")
    if not progress:
        position = job.get("queue_position")
        if status == "queued" and position is not None:
            return f"queued, position {position}"
        return status
    phase = progress.get("phase") or status
    detail = progress.get("phase_detail")
    parts = [f"{phase} ({detail})" if detail else phase]
    index, total = progress.get("step_index"), progress.get("total_steps")
    if index is not None and total:
        parts[0] += f" step {index + 1}/{total}"
    denoise, denoise_total = (
        progress.get("denoise_step"),
        progress.get("denoise_total_steps"),
    )
    if denoise is not None:
        parts.append(
            f"denoise {denoise}/{denoise_total}"
            if denoise_total
            else f"denoise {denoise}"
        )
    elif phase == "generating":
        # The lead-in: say so, rather than leave the counter's absence to be
        # read as a hang
        parts.append("denoise not started")
    since = progress.get("seconds_since_event")
    if since is not None:
        parts.append(f"{round(since)}s since event")
    return ", ".join(parts)


def _change_key(job):
    """What counts as 'something changed' between two polls."""
    progress = job.get("progress") or {}
    return (
        job.get("status"),
        progress.get("step_index"),
        progress.get("phase"),
        progress.get("phase_detail"),
        progress.get("denoise_step"),
    )


class Heartbeat:
    """Decides, once per poll, whether to report, and reports.

    `report(progress, total, message)` is called at most once per `beat`:
    when HEARTBEAT_SECONDS have passed since the last report, or when the
    job's phase or denoise step moved. A report that fails is logged and
    dropped - a heartbeat must never end the wait it is keeping alive."""

    def __init__(self, report, total, clock=time.monotonic):
        self.report = report
        self.total = total
        self.clock = clock
        self.last_sent = None
        self.last_key = None

    def beat(self, job, waited):
        if self.report is None:
            return
        now = self.clock()
        key = _change_key(job)
        due = self.last_sent is None or now - self.last_sent >= HEARTBEAT_SECONDS
        if not due and key == self.last_key:
            return
        self.last_sent, self.last_key = now, key
        try:
            self.report(waited, self.total, progress_message(job))
        except Exception as e:
            logger.debug("progress heartbeat not sent: %s", e)
