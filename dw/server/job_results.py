"""Turning a running job's worker messages into the job's record.

`consume_results` reads one worker's replies until the run ends and folds
each into the Job: progress events, logs, memory readings, and the manifest
the run wrote. Every file name is reported relative to the job's own output
directory - the rendering `get_job` and the `step_end`/`workflow_end`
events must all agree on (#284).

The functions take the output directory, the slot and the memory recorder
as arguments and hold no reference to the JobManager. They run on the job's
thread under `slot.lock`: `JobManager._run_on` is the caller.
"""

import os
import logging

from ..worker_protocol import (
    Cancelled,
    CommittedPeak,
    Failed,
    MemoryInfo,
    Output,
    Progress,
    Succeeded,
    UnknownReply,
    WorkerCrashed,
    WorkflowLoaded,
    parse_reply,
    poisons_cuda_context,
)
from ..notes import set_run_note
from ..security import SecurityError, validate_path
from .job_record import CANCELLED, FAILED, SUCCEEDED
from .outputs import output_kinds

logger = logging.getLogger("dw")


def relative_output_names(paths, output_dir):
    """The worker reports absolute paths; clients build '/outputs/<name>'
    URLs, and a run writes under '<output_dir>/<identity>/<run id>/'
    (dw/workflow.py's effective_output_dir) - so every file is reported
    by its name relative to the output directory of the job that wrote
    it, with forward slashes. A path outside it (a task step writing
    elsewhere) is left as it came.

    The job's own directory, not the manager's: a job in a named
    workspace writes under that workspace, and naming it relative to the
    default workspace would produce '../<name>/outputs/...' - a path, not
    a name."""
    names = []
    for path in paths:
        relative = os.path.relpath(path, output_dir)
        if relative.startswith(".."):
            names.append(path)
        else:
            names.append(relative.replace(os.sep, "/"))
    return names


def relative_shots(shots, output_dir):
    """A step's `shots` with each `file` named as `files` names it. A step
    that wrote several files marks every shot with the one it sits in
    (dw/shots.py), and that is the worker's absolute path
    (GHSA-5m72-m9g5-q8vp)."""
    if not isinstance(shots, list):
        return shots
    return [
        (
            {**shot, "file": relative_output_names([shot["file"]], output_dir)[0]}
            if isinstance(shot, dict) and isinstance(shot.get("file"), str)
            else shot
        )
        for shot in shots
    ]


def relative_manifest(manifest, output_dir):
    """A manifest list with every entry's 'files' and its shots' 'file'
    relativised - the rendering `get_job` and `step_end`/`workflow_end`
    events must all agree on (#284)."""
    relative = []
    for entry in manifest:
        entry = dict(entry)
        if "files" in entry:
            entry["files"] = relative_output_names(entry["files"], output_dir)
        if "shots" in entry:
            entry["shots"] = relative_shots(entry["shots"], output_dir)
        relative.append(entry)
    return relative


def _stored_entry(entry):
    """One stored manifest entry or event with any absolute shot `file`
    renamed to the entry's own `files` name for it, else its base name."""
    if not isinstance(entry, dict):
        return entry
    entry = dict(entry)
    shots = entry.get("shots")
    if isinstance(shots, list):
        names = {
            os.path.basename(name): name
            for name in entry.get("files") or []
            if isinstance(name, str)
        }
        renamed = []
        for shot in shots:
            file = shot.get("file") if isinstance(shot, dict) else None
            if isinstance(file, str) and (os.path.isabs(file) or "\\" in file):
                base = os.path.basename(file.replace("\\", "/"))
                shot = {**shot, "file": names.get(base, base)}
            renamed.append(shot)
        entry["shots"] = renamed
    if isinstance(entry.get("manifest"), list):
        entry["manifest"] = stored_manifest(entry["manifest"])
    return entry


def stored_manifest(entries):
    """A manifest or event list read back from history, safe to serve. Rows
    written before shots were relativised at record time hold the worker's
    absolute path in each shot's `file`, and a restart serves them as stored
    (GHSA-5m72-m9g5-q8vp, GHSA-g84m-9567-rvmm)."""
    if not isinstance(entries, list):
        return entries
    return [_stored_entry(entry) for entry in entries]


def record_manifest(job, manifest, output_dir):
    """What the run wrote, named the way clients address outputs.

    Recorded for a failed or cancelled run as well as a successful one -
    the files the steps before the stop wrote are on disk either way,
    and a manifest that omits them is the difference between "this run
    produced nothing" and "this run produced four of five shots"
    (T015)."""
    job.manifest = relative_manifest(
        manifest if manifest is not None else [], output_dir
    )


def record_progress(job, event, output_dir):
    """One run event onto the job, its file names relativised the way
    clients address outputs."""
    if "files" in event:
        event["files"] = relative_output_names(event["files"], output_dir)
        # A running job's page renders each output as its step ends,
        # before there is a manifest to classify
        event["output_kinds"] = output_kinds([{"files": event["files"]}])
    if "shots" in event:
        event["shots"] = relative_shots(event["shots"], output_dir)
    if "manifest" in event:
        # workflow_end carries the run's full manifest nested under this
        # key - it must match get_job's rendering of the same list rather
        # than leaking absolute paths (#284)
        event["manifest"] = relative_manifest(event["manifest"], output_dir)
    if event.get("event") == "run_start":
        job.run_id = event.get("run_id")
        job.run_dir = event.get("run_dir")
        job.run_version = event.get("version")
        if getattr(job, "note", None) and job.run_dir:
            write_run_note(job, output_dir)
    job.add_event(event)


def write_run_note(job, output_dir):
    """The note the job was submitted with, as its run's note. The server
    writes notes.json, never the engine, so this happens here, when the
    worker reports the run directory. Never fatal: the note is worth less
    than the run."""
    try:
        run_dir = validate_path(
            os.path.join(output_dir, job.run_dir), output_dir, allow_create=False
        )
        set_run_note(run_dir, job.note)
    except (SecurityError, OSError) as e:
        logger.warning(f"Could not write the run note for job {job.id}: {e}")


def record_run_memory(job, info, slot, record_memory):
    """A memory reading the run reported. One per phase boundary now,
    not just once post-run (#273) - each folds into the cached reading
    memory_status() answers from while the job is busy, which is what
    makes that call fresh instead of a refusal for the run's whole
    duration. `record_memory(info, slot)` keeps it as the card's reading
    (worker_memory.record_memory)."""
    record_memory(info, slot)
    job.add_event({"event": "memory", "info": slot.last_memory})
    # The worker's own high-water mark, latest reading wins (it is
    # monotonic for the process' life) - persisted as a real column
    # rather than only inside the trimmed event tail (#243)
    info = info or {}
    peak = info.get("host_memory_peak_rss_mb")
    if peak is not None:
        job.host_memory_peak_rss_mb = peak
    # This job's own contribution to that process-lifetime peak, computed
    # against its own baseline (#272) - max() is defensive; by
    # construction each reading only grows
    job_peak = info.get("host_memory_job_peak_rss_mb")
    if job_peak is not None:
        job.host_memory_job_peak_rss_mb = max(
            job_peak, job.host_memory_job_peak_rss_mb or 0
        )
    # The committed part of the worker's RSS (RssAnon + RssShmem + the
    # driver's pinned pages; host_memory.committed_mb): RSS counts the
    # checkpoint pages a worker maps, page cache the host-RAM gate must not
    # charge again (#869). A max over the run's readings - committed memory
    # has no high-water mark, so this is sampled (CommittedPeak) and still a
    # lower bound on the true peak; the gate keeps a margin over it
    # (pool.with_margin).
    #
    # The two peaks are on different bases: the RSS peak above is job-scoped,
    # above the worker's rss at the run's start, this one an absolute reading of the
    # whole process, a previous run's leftovers included. Nothing compares
    # the two; peaks_for_key and the fit take one basis or the other
    record_committed_peak(job, info.get("host_memory_committed_mb"))


def record_committed_peak(job, committed):
    """Fold one committed reading into the job's peak: a boundary reading's,
    or a sampled high from between them (#2235)."""
    if committed is not None:
        job.host_memory_job_peak_committed_mb = max(
            committed, getattr(job, "host_memory_job_peak_committed_mb", None) or 0
        )


def _died_without_reply(job, manager, error):
    """The terminal (status, error, traceback) of a run whose worker died
    without managing to send anything - a signal, not an exception, so
    worker_main's handler never ran and there is no traceback to be had. The
    exit code is the only diagnosis available, and marking the crash here
    matters beyond this job: the manager would otherwise go on believing a
    dead process is active, and every later call that talks to it
    (memory_status above all) would fail against a queue nobody is reading."""
    detail = manager.crash_details()
    manager.mark_crashed()
    if job.cancel_requested:
        # Terminated by JobManager's cancel escalation (#892), or died on its
        # own with the job already asked to stop: the outcome the caller
        # wanted either way
        return (CANCELLED, None, None)
    reason = f"Worker process died: {detail or error}"
    logger.error(f"Job {job.id}: {reason}")
    return (FAILED, reason, None)


def consume_results(job, manager, slot, output_dir, record_memory, on_run_start=None):
    """Read `manager`'s worker messages until the run ends; returns the
    terminal (status, error, traceback) for the caller to apply once the
    card no longer counts the job as current. `slot` is the card's: it
    keeps the run's memory readings, through `record_memory`. `output_dir`
    is the job's own, which its file names are reported relative to.
    `on_run_start()` is called once the run has named its directory, so
    the history row a restart closes can point at it (#1220)."""
    while True:
        try:
            message = manager.get_result()
        except RuntimeError as e:
            return _died_without_reply(job, manager, e)
        reply = parse_reply(message)

        if isinstance(reply, Progress):
            record_progress(job, dict(reply.event), output_dir)
            if on_run_start and reply.event.get("event") == "run_start":
                on_run_start()
        elif isinstance(reply, Output):
            job.add_event({"event": "log", "message": reply.message or ""})
        elif isinstance(reply, WorkflowLoaded):
            job.add_event({"event": "log", "message": reply.workflow_name or ""})
        elif isinstance(reply, MemoryInfo):
            record_run_memory(job, reply.info, slot, record_memory)
        elif isinstance(reply, CommittedPeak):
            record_committed_peak(job, reply.mb)
        elif isinstance(reply, Succeeded):
            record_manifest(job, reply.manifest, output_dir)
            return (SUCCEEDED, None, None)
        elif isinstance(reply, Cancelled):
            record_manifest(job, reply.manifest, output_dir)
            return (CANCELLED, None, None)
        elif isinstance(reply, Failed) and reply.request_id is None:
            # A failed run's steps too: the ones before the failure wrote
            # real files, and a job that reports an empty manifest hides
            # them behind the error that stopped the run
            record_manifest(job, reply.manifest, output_dir)
            if poisons_cuda_context(reply.message, reply.traceback):
                # The worker exits after this reply; let it finish so the
                # next job respawns a clean process rather than queueing
                # behind a dying one
                manager.await_exit()
            return (FAILED, reply.message, reply.traceback)
        elif isinstance(reply, WorkerCrashed):
            manager.mark_crashed()
            return (
                FAILED,
                f"Worker crashed: {reply.message}",
                reply.traceback,
            )
        elif isinstance(reply, UnknownReply):
            logger.warning(f"Unknown worker message type: {reply.type}")
        else:
            # A request's reply (memory_status, memory_cleared,
            # probe_cache, or an error answering one) whose reader gave
            # up before it landed - nobody is waiting for it now
            logger.debug(f"Discarding a stray worker reply: {reply.TYPE}")
