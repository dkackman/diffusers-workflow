"""Finished jobs, persisted so the Jobs view survives server restarts.

The `jobs` table has a `workspace` column; a database that predates it gets
the column added and every existing row backfilled to `default`, since
history that cannot say which workspace a job ran in stops making sense once
there are two.

The card a job ran on is three columns: `device`, the label every reader
returns (`"cuda:1 NVIDIA GeForce RTX 3090"`), and `device_ordinal`/
`device_card`, the same card as the two fields rerun affinity and observed
cost read (#693). A database that predates the two gets them backfilled from
`device` in SQL when it is first opened, so no reader parses the label.
"""

import contextlib
import json
import logging
import os
import re
import sqlite3
import time
import threading

from filelock import FileLock, Timeout

from ..security import SecurityError, validate_path
from ..workspace import DEFAULT_WORKSPACE_NAME
from .host_ram_need import memory_key
from .observed_cost import EVENT_CAP, LOADING_MARKER
from .job_results import stored_manifest
from .job_record import (
    ACK_NONE,
    CANCELLED,
    MAX_PERSISTED_EVENTS,
    QUEUED,
    RERUN_SPEC_KEYS,
    RESTART_LIKE,
    RUNNING,
    SUCCEEDED,
    row_reason_fields,
)

logger = logging.getLogger("dw")


def _memory_key_of(job):
    """The memory key of the definition the job was admitted with, or None -
    history is never refused a row over a key it could not compute."""
    try:
        return memory_key(job.spec.get("definition"), job.spec.get("arguments"))
    except Exception:
        logger.debug("No memory key for job %s", job.id, exc_info=True)
        return None


# The columns added since the table was first written, in the order they
# were added: a database missing one gets it by ALTER, and its rows keep the
# column's default (NULL unless the DDL says otherwise)
_ADDED_COLUMNS = (
    # Databases written before events were persisted
    ("events", "TEXT"),
    # The workspace the job ran in; rows before it are backfilled to
    # 'default' (`JobHistory.__init__`)
    ("workspace", "TEXT DEFAULT 'default'"),
    # The catalog name the job was run from, beside `workflow` (the
    # definition's id). Ids are not unique across a catalog forever; names
    # are, and a later runtime-by-workflow join wants the exact one. Rows
    # before this column stay NULL: old history is unjoinable, new history
    # is exact
    ("workflow_name", "TEXT"),
    # Which run of the workflow this job was - the directory under the
    # output root that holds its manifest and its realized workflow. NULL
    # for every row predating run tracking, and the manager refuses to
    # guess one from file paths
    ("run_id", "TEXT"),
    ("run_dir", "TEXT"),
    # That run's ordinal among the workflow's runs - the 'v4' the gallery
    # shows. NULL before the column, and for a job that never opened a run
    ("run_version", "INTEGER"),
    # Which form of cost acknowledgement queued the job. Rows before the
    # column are 'none' - nothing recorded is nothing recorded
    ("acknowledged", "TEXT DEFAULT 'none'"),
    # The worker's own high-water mark for this run (#243) - NULL for a row
    # predating the column and for any run that never reported one
    # (cancelled/errored before the worker's final memory_info)
    ("host_memory_peak_rss_mb", "REAL"),
    # This job's own peak: where it raised that process-lifetime figure, the
    # new mark minus the worker's rss at the job's first phase boundary
    # (#272, #1754). NULL where the job raised nothing (#1288), for a row
    # predating the column and for any run that never got a memory_info
    # message at all. Older rows keep the figure their version recorded
    ("host_memory_job_peak_rss_mb", "REAL"),
    # The largest committed reading of the run (RssAnon + RssShmem + the
    # driver's pinned pages, host_memory.committed_mb) - its RSS without the
    # mapped checkpoint pages, which are page cache (#869). An absolute process
    # reading, where host_memory_job_peak_rss_mb is job-scoped. NULL
    # for a row predating the column and where the platform has no split
    ("host_memory_job_peak_committed_mb", "REAL"),
    # The card the job ran on - "cuda:1 NVIDIA GeForce RTX 3090" (#462).
    # NULL for a row predating the column: which card that was is not
    # known, and guessing would mislabel a box whose card has been swapped
    ("device", "TEXT"),
    # The same card as two fields - its ordinal ("cuda:1") and its name
    # ("NVIDIA GeForce RTX 3090") - so rerun affinity and observed cost read
    # them rather than parse `device` (#693). `device` stays the label
    # every reader returns. Rows before the columns are backfilled from it
    # once (`_BACKFILL_DEVICE_FIELDS`)
    ("device_ordinal", "TEXT"),
    ("device_card", "TEXT"),
    # The note the job was submitted with. NULL for a row before the column
    # and for a job submitted without one
    ("note", "TEXT"),
    # What decides the run's host-RAM footprint - its pipelines,
    # quantization and offload, arguments resolved
    # (`host_ram_need.memory_key`, #869). NULL for a row predating the
    # column, which counts as no data rather than a guess, and for a run
    # that loads no pipeline
    ("memory_key", "TEXT"),
    # The job a rerun reran. NULL for a fresh submit and for every row
    # before the column
    ("rerun_of", "TEXT"),
    # The requests-ledger request and item the job was submitted for (#1458).
    # NULL for a job with no link and for every row before the columns. A
    # workspace forget renames only `workspace`, so both survive it
    ("request", "TEXT"),
    ("item", "TEXT"),
    # The variables a rerun changed, as JSON. NULL for a job without any
    # and for every row before the column
    ("overrides", "TEXT"),
    # The server that admitted the job - a fresh id per JobManager start
    # (#1220). The startup sweep closes a dead server's open rows by it and
    # leaves a live sibling's alone. NULL for every row before the column,
    # all of which are terminal
    ("server_instance", "TEXT"),
    # A database may hold a column no longer declared here (`kept`, #917,
    # retired once #944 made a workspace delete retire every row, not keep
    # the ones an asset named): the migration only adds what is missing
    # (`_add_missing_columns`), so a stray column is left alone and unread
)


def _json(value):
    return json.dumps(value, default=str)


def _rerun_spec(job):
    """The spec's workflow_name/warnings are derived; keep what rerun needs."""
    return {key: job.spec[key] for key in RERUN_SPEC_KEYS if key in job.spec}


def _attr(name):
    return name, lambda job: getattr(job, name, None)


# What `JobHistory.record` writes: one (column, getter) per recorded column, so
# a new job field is one entry here (plus its `_ADDED_COLUMNS` DDL), not a
# placeholder and a positional value. `_attr` reads None for a test double
# or an older in-memory Job predating a column: absent means unknown, which the
# column itself allows (#243)
_RECORDED = (
    ("id", lambda job: job.id),
    ("workflow", lambda job: job.workflow_name),
    ("status", lambda job: job.status),
    ("created_at", lambda job: job.created_at),
    ("started_at", lambda job: job.started_at),
    ("finished_at", lambda job: job.finished_at),
    ("arguments", lambda job: _json(job.spec.get("arguments", {}))),
    ("spec", lambda job: _json(_rerun_spec(job))),
    ("manifest", lambda job: _json(job.manifest)),
    ("warnings", lambda job: _json(job.warnings)),
    ("error", lambda job: job.error),
    ("events", lambda job: _json(job.events[-MAX_PERSISTED_EVENTS:])),
    ("workspace", lambda job: job.spec.get("workspace") or DEFAULT_WORKSPACE_NAME),
    ("workflow_name", lambda job: job.catalog_name),
    ("run_id", lambda job: job.run_id),
    ("run_dir", lambda job: job.run_dir),
    ("acknowledged", lambda job: job.acknowledged),
    _attr("host_memory_peak_rss_mb"),
    _attr("host_memory_job_peak_rss_mb"),
    _attr("host_memory_job_peak_committed_mb"),
    _attr("run_version"),
    _attr("device"),
    _attr("device_ordinal"),
    _attr("device_card"),
    _attr("note"),
    ("memory_key", _memory_key_of),
    _attr("rerun_of"),
    _attr("request"),
    _attr("item"),
    (
        "overrides",
        lambda job: _json(job.spec["overrides"]) if job.spec.get("overrides") else None,
    ),
    _attr("server_instance"),
)

# What the startup sweep writes into a dead server's open rows (#1220). Both
# start `server restart:`, the prefix the docs promise a caller can match on
RESTART_QUEUED = "server restart: queued, never started"
RESTART_RUNNING = (
    "server restart: running when the server stopped; "
    "partial outputs may be in {run_dir}"
)
# A dispatched row that had not reported its run directory yet. A batch is
# matched on job_record's RESTART_PREFIX, beside the row-reason helper
RESTART_RUNNING_NO_RUN = (
    "server restart: running when the server stopped, before it opened a run"
)


def _like_escaped(text):
    """`text` with LIKE's metacharacters escaped (ESCAPE '\\'): generated
    names routinely hold '_', which would otherwise match any character."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


# The states a row is open in: written live, closed at the job's end or by
# the next startup's sweep. Readers skip them - an open row is this server's
# own job, served from memory, or a live sibling's, never a frozen one
_OPEN_STATES = (QUEUED, RUNNING)
_OPEN_PLACEHOLDERS = ", ".join("?" for _ in _OPEN_STATES)

# `device_ordinal`/`device_card` from `device`, in SQL: an ordinal never
# holds a space, so the label splits at its first one, and a label with none
# (`cpu`, `mps`) is all ordinal with no card
_BACKFILL_DEVICE_FIELDS = (
    "UPDATE jobs SET"
    " device_ordinal = CASE WHEN INSTR(device, ' ') > 0"
    " THEN SUBSTR(device, 1, INSTR(device, ' ') - 1)"
    " ELSE device END,"
    " device_card = CASE WHEN INSTR(device, ' ') > 0"
    " THEN SUBSTR(device, INSTR(device, ' ') + 1) END"
    " WHERE device IS NOT NULL"
)


def _add_missing_columns(connection):
    """ALTER in each `_ADDED_COLUMNS` column the jobs table lacks; the names
    added. ALTER is the whole migration - the column and its DDL are this
    module's constants, never input."""
    present = {row[1] for row in connection.execute("PRAGMA table_info(jobs)")}
    added = set()
    for column, ddl in _ADDED_COLUMNS:
        if column not in present:
            connection.execute(f"ALTER TABLE jobs ADD COLUMN {column} {ddl}")
            added.add(column)
    return added


# Appended to the workspace of a retired workspace's rows (#944); no workspace
# name can contain a space and parenthesis.
DELETED_SUFFIX = " (deleted)"


class JobHistory:
    """Jobs, persisted so the Jobs view survives server restarts.

    Every admitted job has a row (#1220), closed at terminal state or at the
    next startup. JobManager records it `queued` at submit, again `running`
    at dispatch and when the run reports its directory, and `_finish`
    overwrites it with the terminal row. A write that fails is logged and
    the job goes on: a missing row never costs a job.

    A row names the server that admitted it (`server_instance`). Each
    server holds a lock on `<root>/servers/<instance>.lock` for its life;
    the OS drops it when the process dies, SIGKILL and power loss included.
    At startup `open_instances` lists the other servers with open rows, and
    the manager closes a dead one's (`close_instance`) as `cancelled` with
    an `error` starting `server restart:`. A lock that cannot be taken is a
    live sibling on the same database, and its rows are left alone. This
    holds only on a local filesystem: flock over NFS is not reliable.

    The readers (`get`, `recent_summaries`) serve closed rows only. A live job is the manager's to serve from memory, and a
    sibling's open row must not show here as a job that never moves.

    The last MAX_PERSISTED_EVENTS progress events ride along, so a job can
    still explain itself after a restart; everything earlier is dropped.
    """

    def __init__(self, db_path):
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        with self._connect() as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    workflow TEXT,
                    status TEXT,
                    created_at REAL,
                    started_at REAL,
                    finished_at REAL,
                    arguments TEXT,
                    spec TEXT,
                    manifest TEXT,
                    warnings TEXT,
                    error TEXT,
                    events TEXT
                )""")
            added = _add_missing_columns(connection)
            # Rows predating workspaces belong to the default one
            if "workspace" in added:
                connection.execute(
                    "UPDATE jobs SET workspace = 'default' WHERE workspace IS NULL"
                )
            if "device_ordinal" in added or "device_card" in added:
                connection.execute(_BACKFILL_DEVICE_FIELDS)
            # `rerun_ids` (#1266), the gallery's prompts, a request's jobs
            for index, on in (
                ("jobs_rerun_of", "rerun_of"),
                ("jobs_run_id", "run_id"),
                ("jobs_request", "workspace, request"),
            ):
                connection.execute(f"CREATE INDEX IF NOT EXISTS {index} ON jobs ({on})")

    @contextlib.contextmanager
    def _connect(self):
        # WAL mode lets a reader (the web UI polling job status, an MCP
        # get_job call) proceed without blocking behind whatever write the
        # worker is mid-transaction on, and vice versa - the default
        # rollback-journal mode takes a database-wide lock for the
        # duration of a write. journal_mode is a property of the database
        # file, not the connection, but PRAGMA is cheap and idempotent, so
        # it is set on every connect rather than assumed to have stuck.
        #
        # The block commits on success and rolls back on an exception (what
        # sqlite3's own context manager does), then closes the connection:
        # one left to GC checkpoints the WAL whenever it is collected,
        # rewriting jobs.sqlite at an arbitrary later moment.
        with contextlib.closing(sqlite3.connect(self.db_path, timeout=5)) as connection:
            # Readers take columns by name; a positional index is a silent
            # miss the next time a column is added
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA journal_mode=WAL")
            with connection:
                yield connection

    def record(self, job):
        columns = ", ".join(column for column, _ in _RECORDED)
        placeholders = ", ".join("?" for _ in _RECORDED)
        values = tuple(getter(job) for _, getter in _RECORDED)
        with self._lock, self._connect() as connection:
            connection.execute(
                f"INSERT OR REPLACE INTO jobs ({columns}) VALUES ({placeholders})",
                values,
            )

    def open_instances(self, exclude=None):
        """The servers, other than `exclude`, with a queued or running row."""
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT DISTINCT server_instance FROM jobs"
                " WHERE status IN (?, ?) AND server_instance IS NOT NULL",
                (QUEUED, RUNNING),
            ).fetchall()
        return sorted(
            row["server_instance"] for row in rows if row["server_instance"] != exclude
        )

    def close_instance(self, instance, finished_at):
        """Close a dead server's open rows as cancelled, each with why: the
        restart, and for one that ran, where its partial outputs are. The
        ids closed, oldest first."""
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT id, status, run_dir FROM jobs WHERE server_instance = ?"
                " AND status IN (?, ?) ORDER BY created_at",
                (instance, QUEUED, RUNNING),
            ).fetchall()
            for row in rows:
                if row["status"] == QUEUED:
                    error = RESTART_QUEUED
                elif row["run_dir"]:
                    error = RESTART_RUNNING.format(run_dir=row["run_dir"])
                else:
                    error = RESTART_RUNNING_NO_RUN
                connection.execute(
                    "UPDATE jobs SET status = ?, finished_at = ?, error = ?"
                    " WHERE id = ?",
                    (CANCELLED, finished_at, error, row["id"]),
                )
        return [row["id"] for row in rows]

    def restart_batch(self, job_id):
        """The tombstones the server that left `job_id` left (#1266), as
        (server_instance, [{id, workflow, workflow_name, workspace,
        created_at}]) oldest first - or None when `job_id` is not one: a row
        closed `cancelled` with a `server restart:` error and a
        `server_instance` (NULL before #1245). Own SQL, no row cap.
        A retired workspace's rows are members too, `workspace` still
        carrying DELETED_SUFFIX, so the caller can say why it skips one."""
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT server_instance FROM jobs WHERE id = ? AND status = ?"
                " AND error LIKE ? AND server_instance IS NOT NULL",
                (job_id, CANCELLED, RESTART_LIKE),
            ).fetchone()
            if row is None:
                return None
            instance = row["server_instance"]
            rows = connection.execute(
                "SELECT id, workflow, workflow_name, workspace, created_at FROM jobs"
                " WHERE server_instance = ? AND status = ? AND error LIKE ?"
                " ORDER BY created_at, id",
                (instance, CANCELLED, RESTART_LIKE),
            ).fetchall()
        return instance, [dict(member) for member in rows]

    def rerun_ids(self, ids):
        """{original id: rerun id} for each id among `ids` that a recorded
        job names in `rerun_of` - open rows included, so a rerun still
        queued counts. The earliest rerun when there are several."""
        ids = list(ids)
        found = {}
        with self._lock, self._connect() as connection:
            # Chunked under SQLite's bound-parameter limit
            for start in range(0, len(ids), 500):
                chunk = ids[start : start + 500]
                marks = ", ".join("?" for _ in chunk)
                for row in connection.execute(
                    f"SELECT id, rerun_of FROM jobs WHERE rerun_of IN ({marks})"
                    " ORDER BY created_at DESC",
                    chunk,
                ):
                    found[row["rerun_of"]] = row["id"]
        return found

    def peaks_for_key(self, key):
        return self.peaks_and_basis_for_key(key)[0]

    def peaks_and_basis_for_key(self, key):
        """(peaks, basis) - `peaks_for_key`'s list, and the
        host_memory_projection field it was read on (COMMITTED_PEAK or
        RSS_PEAK; None with no peaks), so a fit is compared on one basis."""
        from ..host_memory_projection import COMMITTED_PEAK, RSS_PEAK

        peaks, committed = self._peaks_for_key(key)
        basis = COMMITTED_PEAK if committed else RSS_PEAK
        return peaks, basis if peaks else None

    def _peaks_for_key(self, key):
        """This machine's committed job peak, in MB, for every successful run
        with this memory key - inline and renamed runs too, since the key is
        not the workflow's name (#869). Empty for a key no run has reported.

        Committed is RSS without the checkpoint pages the worker maps: those
        are page cache, which MemAvailable already counts as free and a
        second worker mapping the same weights shares - an H3 run's ~122 GB
        RSS is ~43 GB committed. Two workers mapping *different* checkpoints
        compete for that page cache and evict and re-read each other's
        pages: a slowdown, not an OOM, so it is not charged. Once any run of
        the key measured it, only those runs answer; a key with RSS-only
        history answers with RSS, the larger figure, until one does - the
        bases are never mixed in one answer (the RSS peak is job-scoped,
        above the worker's starting rss; the committed one an absolute
        process reading)."""
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT host_memory_job_peak_rss_mb AS peak,"
                " host_memory_job_peak_committed_mb AS committed FROM jobs WHERE status = ?"
                " AND memory_key = ? AND (host_memory_job_peak_rss_mb IS NOT NULL"
                " OR host_memory_job_peak_committed_mb IS NOT NULL)",
                (SUCCEEDED, key),
            ).fetchall()
        committed = [row["committed"] for row in rows if row["committed"] is not None]
        rss = [row["peak"] for row in rows if row["peak"] is not None]
        return (committed or rss), bool(committed)

    def _history_where(self, workspace, statuses, request=None, item=None):
        """The WHERE clauses and params shared by the summary list and its
        count, or None when the filter can match no closed row."""
        params = []
        clauses = []
        if workspace:
            clauses.append("workspace = ?")
            params.append(workspace)
        else:
            clauses.append("workspace NOT LIKE ?")
            params.append(f"%{DELETED_SUFFIX}")
        # Closed rows only (the class docstring): asked for open states
        # alone, history has nothing to add
        if statuses:
            statuses = [s for s in statuses if s not in _OPEN_STATES]
            if not statuses:
                return None
            placeholders = ", ".join("?" for _ in statuses)
            clauses.append(f"status IN ({placeholders})")
            params.extend(statuses)
        clauses.append(f"status NOT IN ({_OPEN_PLACEHOLDERS})")
        params.extend(_OPEN_STATES)
        if request:
            clauses.append("request = ?")
            params.append(request)
            if item:
                clauses.append("item = ?")
                params.append(item)
        return clauses, params

    def count_summaries(
        self, workspace=None, statuses=None, exclude_ids=(), request=None, item=None
    ):
        """How many rows `recent_summaries` would match with no limit, not
        counting `exclude_ids` (#1466)."""
        where = self._history_where(workspace, statuses, request, item)
        if where is None:
            return 0
        clauses, params = where
        exclude_ids = list(exclude_ids)
        if exclude_ids:
            clauses.append(f"id NOT IN ({', '.join('?' for _ in exclude_ids)})")
            params.extend(exclude_ids)
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM jobs WHERE " + " AND ".join(clauses), params
            ).fetchone()
        return row[0]

    def recent_summaries(
        self, limit=200, workspace=None, statuses=None, request=None, item=None
    ):
        """Summary rows only - the jobs list is polled, and parsing four JSON
        blobs per row just to show six scalars was pure waste.

        `workspace` filters to one workspace's rows; omitted, history spans
        all of them the way the list already did before workspaces existed.
        `statuses` filters to a set of terminal states - in SQL rather than
        over the returned rows, or the newest-first cap above would be
        spent on rows the filter then drops.
        """
        query = (
            "SELECT id, workflow, status, created_at, started_at, finished_at,"
            " workspace, workflow_name, run_id, acknowledged, run_version,"
            " device, note, run_dir,"
            " CASE WHEN json_valid(spec) THEN json_extract(spec, '$.output_dir') END"
            " AS output_dir,"
            " CASE WHEN json_valid(spec) THEN json_extract(spec, '$.device') END"
            " AS requested_device,"
            " rerun_of, request, item, error, server_instance"
            " FROM jobs"
        )
        where = self._history_where(workspace, statuses, request, item)
        if where is None:
            return []
        clauses, params = where
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._lock, self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [
            {
                "id": row["id"],
                "workflow": row["workflow"],
                "status": row["status"],
                "created_at": row["created_at"],
                "started_at": row["started_at"],
                "finished_at": row["finished_at"],
                "workspace": row["workspace"] or DEFAULT_WORKSPACE_NAME,
                "workflow_name": row["workflow_name"],
                "run_id": row["run_id"],
                "acknowledged": row["acknowledged"] or ACK_NONE,
                "run_version": row["run_version"],
                "device": row["device"],
                "requested_device": row["requested_device"],
                "historical": True,
                # Only when set: JobSummary.note is absent, never null
                **({"note": row["note"]} if row["note"] else {}),
                # Where the run is, for the list to read its current note
                # from; JobManager.list takes these off before serving
                "_run_dir": row["run_dir"],
                "_output_dir": row["output_dir"],
                **({"rerun_of": row["rerun_of"]} if row["rerun_of"] else {}),
                **({"request": row["request"]} if row["request"] else {}),
                **({"item": row["item"]} if row["item"] else {}),
                # `reason` and, on a restart tombstone, `restart_batch` - so
                # a caller triages the list without a get_job per row (#1449)
                **row_reason_fields(
                    row["status"], row["error"], row["server_instance"]
                ),
            }
            for row in rows
        ]

    def get(self, job_id):
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT id, workflow, status, created_at, started_at, finished_at,"
                " arguments, spec, manifest, warnings, error, workspace,"
                " workflow_name, run_id, run_dir, acknowledged, events,"
                " run_version, device, note, rerun_of, request, item, overrides,"
                " server_instance,"
                " host_memory_job_peak_committed_mb FROM jobs WHERE id = ?"
                f" AND status NOT IN ({_OPEN_PLACEHOLDERS})",
                (job_id, *_OPEN_STATES),
            ).fetchone()
        return self._to_detail(row) if row else None

    def request_jobs(self, workspace, request):
        """Every closed job linked to `request` in `workspace`, oldest first:
        one indexed query (`jobs_request`). Open jobs are the live queue's.
        `arguments` is the stored JSON text; `workflow_name` the catalog
        name it ran from (NULL for an inline workflow)."""
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT id, item, status, run_id, run_dir, note, error, created_at,"
                " started_at, finished_at, workflow_name, arguments,"
                " CASE WHEN json_valid(spec) THEN json_extract(spec, '$.output_dir') END"
                " AS output_dir FROM jobs WHERE workspace = ? AND request = ?"
                f" AND status NOT IN ({_OPEN_PLACEHOLDERS}) ORDER BY created_at",
                (workspace, request, *_OPEN_STATES),
            ).fetchall()
        return [dict(row) for row in rows]

    def manifest_of(self, job_id):
        """One closed job's stored manifest, or None: a primary-key read of
        the one column. A row is written once, when its job ends."""
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT manifest FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
        try:
            return stored_manifest(json.loads(row["manifest"])) if row else None
        except (TypeError, ValueError):
            return None

    def run_ids_for_request(self, workspace, request, item=None):
        """The run ids of `workspace`'s jobs linked to `request` (and, with
        `item`, to that item of it) - what the run-based gallery filters by."""
        sql = "SELECT run_id FROM jobs WHERE workspace = ? AND request = ?"
        sql += " AND run_id IS NOT NULL" + (" AND item = ?" if item else "")
        params = [workspace, request, *([item] if item else [])]
        with self._lock, self._connect() as connection:
            rows = connection.execute(sql, params).fetchall()
        return {row["run_id"] for row in rows}

    def select(self, sql, params):
        """The rows of one read query, for a reader that lives outside this
        module (`job_prompts.py`): the same lock and connection as every
        other read."""
        with self._lock, self._connect() as connection:
            return connection.execute(sql, params).fetchall()

    def device_ordinal(self, job_id):
        """The ordinal of the card a finished job ran on ('cuda:1'), or None
        for a job that never ran or that history has never seen."""
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT device_ordinal FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
        return row["device_ordinal"] if row else None

    def watermark(self):
        """How far the table has got - what a derived figure caches against.

        A job landing changes every observed cost and changes no file, so an
        mtime cache cannot see it (dw/server/observed_cost.py). Counted over
        `workflow_name IS NOT NULL` rather than every row, because
        `orphan_workflow_history` (#274) detaches a deleted workflow's rows by
        clearing that column rather than deleting the row - an ordinary
        `COUNT(*)` would not move, and `ObservedCosts` would keep serving the
        purged figure until an unrelated job happened to land. Counting only
        the joinable rows falls by exactly the amount a purge detaches, the
        same as a prune lowering it.
        """
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS runs, MAX(finished_at) AS last_finished FROM jobs"
                " WHERE workflow_name IS NOT NULL"
            ).fetchone()
        return (row["runs"], row["last_finished"]) if row else (0, None)

    def storage_stats(self):
        """What the history costs on disk (#1457): the database file with its
        WAL/SHM sidecars, every row (a real `COUNT(*)`, not the listing's
        capped total, #1466) and the oldest and newest row's `created_at`.

        A figure that can't be read is None rather than an exception - this
        rides on `GET /api/server`, which never fails for it."""
        stats = {
            "path": os.path.abspath(self.db_path),
            "size_bytes": None,
            "rows": None,
            "oldest": None,
            "newest": None,
        }
        try:
            stats["size_bytes"] = sum(
                os.path.getsize(path)
                for path in (self.db_path, self.db_path + "-wal", self.db_path + "-shm")
                if os.path.isfile(path)
            )
        except OSError:
            logger.debug("Could not size %s", self.db_path, exc_info=True)
        try:
            with self._lock, self._connect() as connection:
                row = connection.execute(
                    "SELECT COUNT(*) AS row_count, MIN(created_at) AS oldest,"
                    " MAX(created_at) AS newest FROM jobs"
                ).fetchone()
            stats.update(
                rows=row["row_count"], oldest=row["oldest"], newest=row["newest"]
            )
        except sqlite3.Error:
            logger.debug("Could not count %s", self.db_path, exc_info=True)
        return stats

    def finished_runs(self):
        """Every successful, named run grouped by (workspace, workflow name),
        as the rows an observed cost is derived from.

        One query for the whole catalog rather than one per workflow. The
        cold/warm split is decided in SQL on the persisted event tail - a
        `loading` phase as `json.dumps` wrote it - so 200 events per row are
        never parsed to answer a yes/no question, and whether that tail hit
        its cap comes back too, because a run whose `loading` phase was
        trimmed away has to count as neither rather than as warm.

        Rows with no `workflow_name` (recorded before the column existed, or
        run from an inline definition, or orphaned by `orphan_workflow_history`)
        are unjoinable and left out. The workspace dimension is always in the
        key here; whether a caller treats two workspaces as one history (a
        shared catalog source, #154) or as separate (a workspace's own
        writable copy, #274) is decided in `ObservedCosts.rows_for`, which is
        the layer that knows which kind of source it was asked about.
        """
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT workflow_name, workspace, started_at, finished_at,"
                " arguments, manifest, INSTR(COALESCE(events, ''), ?) > 0,"
                " COALESCE(json_array_length(COALESCE(events, '[]')), 0) >= ?,"
                " host_memory_peak_rss_mb, host_memory_job_peak_rss_mb,"
                " host_memory_job_peak_committed_mb, device,"
                " device_ordinal, device_card FROM jobs WHERE status = ? AND workflow_name IS NOT NULL"
                " AND started_at IS NOT NULL AND finished_at IS NOT NULL",
                (LOADING_MARKER, EVENT_CAP, SUCCEEDED),
            ).fetchall()
        grouped = {}
        for (
            name,
            workspace,
            started,
            finished,
            arguments,
            manifest,
            had_load,
            at_cap,
            peak_rss_mb,
            job_peak_rss_mb,
            job_peak_committed_mb,
            device,
            ordinal,
            card,
        ) in rows:
            key = (workspace or DEFAULT_WORKSPACE_NAME, name)
            grouped.setdefault(key, []).append(
                {
                    "started_at": started,
                    "finished_at": finished,
                    "duration": finished - started,
                    "arguments": arguments,
                    "manifest": manifest,
                    "had_load": bool(had_load),
                    "events_at_cap": bool(at_cap),
                    "host_memory_peak_rss_mb": peak_rss_mb,
                    "host_memory_job_peak_rss_mb": job_peak_rss_mb,
                    "host_memory_job_peak_committed_mb": job_peak_committed_mb,
                    "device": device,
                    "device_ordinal": ordinal,
                    "device_card": card,
                }
            )
        return grouped

    def orphan_workflow_history(self, workspace, workflow_name):
        """Detach this (workspace, workflow_name)'s finished runs from cost
        history (#274).

        Deleting a workflow does not delete the job rows that ran it - those
        stay for `list_jobs`/`get_job` and any other audit trail - but a name
        reused afterwards, in this workspace or a fresh one copied from it,
        must not inherit the old identity's figures. Setting `workflow_name`
        to NULL is enough: `finished_runs()` already excludes rows where it
        is NULL, the same rule that already excludes a run from an inline
        definition.
        """
        with self._lock, self._connect() as connection:
            connection.execute(
                "UPDATE jobs SET workflow_name = NULL"
                " WHERE workspace = ? AND workflow_name = ?",
                (workspace, workflow_name),
            )

    def forget_workspace(self, workspace):
        """Retire the rows recorded in this workspace (#913). A new workspace
        reusing the name starts with none: every row moves to a workspace
        name no workspace can be called, so no listing of the name finds it.
        The rows stay, so a job id still resolves for `get_job` and
        `get_job_workflow` (#944), which fold the recorded arguments into the
        run's definition without the workspace. Returns the rows retired."""
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                "UPDATE jobs SET workspace = ? WHERE workspace = ?",
                (f"{workspace}{DELETED_SUFFIX}", workspace),
            )
            return cursor.rowcount

    def events_for(self, job_id):
        """A finished job's persisted event tail. [] for a job recorded
        before events were kept, None for a job history has never seen -
        the caller needs to tell 'no events' from 'no such job'."""
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT events FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
        if row is None or not row["events"]:
            return None if row is None else []
        try:
            return stored_manifest(json.loads(row["events"]))
        except json.JSONDecodeError:
            return []

    def job_for_file(self, file_name, workspace=None):
        """The most recent job that actually wrote this output file.

        LIKE metacharacters are escaped - generated names routinely contain
        '_', which would otherwise match any character and let a similarly
        named later job claim the file.

        A manifest entry marked 'reused' is a step-cache hit republishing an
        earlier run's files, so it is skipped: attribution belongs to the job
        that wrote the file, not to every later run that reused it.

        `workspace` narrows the scan to one workspace - two workspaces can
        each produce a file with the same relative name, and without this a
        later job in another workspace could wrongly claim the match.
        """
        # Unbounded on purpose: every later fixed-seed rerun republishes the
        # file with 'reused', so a LIMIT would let the writing job fall out of
        # the window after that many reruns and leave the file unattributed.
        # The LIKE filter already restricts the scan to manifests naming it.
        query = (
            "SELECT id, status, manifest FROM jobs WHERE manifest LIKE ? ESCAPE '\\'"
        )
        query += " AND workspace = ?" if workspace else ""
        params = [f"%{_like_escaped(file_name)}%", *([workspace] if workspace else [])]
        query += " ORDER BY finished_at DESC"
        with self._lock, self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        for row in rows:
            if self._manifest_wrote(row["manifest"], file_name):
                return {"id": row["id"], "status": row["status"]}
        return None

    def jobs_publishing_file(self, file_name, workspace):
        """Every job of `workspace` linked to a request whose manifest lists
        this output file - the one that wrote it and every later one that
        republished it from the step cache ('reused') - as `{id, request,
        item}`, newest first. The same match as `job_for_file`; an open row
        (a job still queued or running) is skipped."""
        query = (
            "SELECT id, request, item, manifest FROM jobs"
            " WHERE manifest LIKE ? ESCAPE '\\' AND workspace = ?"
            " AND request IS NOT NULL"
            f" AND status NOT IN ({_OPEN_PLACEHOLDERS})"
            " ORDER BY finished_at DESC, created_at DESC"
        )
        params = (f"%{_like_escaped(file_name)}%", workspace, *_OPEN_STATES)
        with self._lock, self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [
            {"id": row["id"], "request": row["request"], "item": row["item"]}
            for row in rows
            if self._manifest_wrote(row["manifest"], file_name, reused=True)
        ]

    @staticmethod
    def _manifest_wrote(manifest_text, file_name, reused=False):
        """Whether this manifest names the file in an entry it wrote itself
        (or, with `reused`, in any entry).

        A manifest that will not parse falls back to the LIKE match that
        found it - a row recorded before entries carried 'reused' cannot
        have been a reuse anyway.
        """
        try:
            manifest = json.loads(manifest_text)
        except (TypeError, ValueError):
            return True
        if not isinstance(manifest, list):
            return True
        # A manifest entry names a file the way the run recorded it - a
        # server-recorded manifest holds names relative to the output
        # directory (_relative_output_names), a directly-run workflow's holds
        # absolute paths. The caller names it relative to the output
        # directory, so match on the tail either way - the same relationship
        # the LIKE substring match relied on
        wanted = file_name.replace(os.sep, "/")

        def names_file(path):
            normalized = path.replace(os.sep, "/")
            return normalized == wanted or normalized.endswith("/" + wanted)

        return any(
            (reused or not entry.get("reused"))
            and any(names_file(path) for path in entry.get("files") or [])
            for entry in manifest
            if isinstance(entry, dict)
        )

    @staticmethod
    def _to_detail(row):
        def parse(text, fallback):
            try:
                return json.loads(text)
            except (TypeError, ValueError):
                return fallback

        spec = parse(row["spec"], {})
        # The persisted tail is capped at MAX_PERSISTED_EVENTS, and
        # get_job_events serves that same tail - so counting it, rather than
        # hardcoding 0, keeps event_count truthful about what a caller who
        # pages through get_job_events will actually see (#289)
        events = parse(row["events"], [])
        return {
            "id": row["id"],
            "workflow": row["workflow"],
            "status": row["status"],
            "created_at": row["created_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "arguments": parse(row["arguments"], {}),
            "spec": spec,
            "manifest": stored_manifest(parse(row["manifest"], [])),
            "warnings": parse(row["warnings"], []),
            "error": row["error"],
            "workspace": row["workspace"] or DEFAULT_WORKSPACE_NAME,
            "workflow_name": row["workflow_name"],
            "run_id": row["run_id"],
            "run_dir": row["run_dir"],
            "run_version": row["run_version"],
            "device": row["device"],
            "requested_device": (spec or {}).get("device"),
            "acknowledged": row["acknowledged"] or ACK_NONE,
            "acknowledged_cost": (spec or {}).get("acknowledged_cost"),
            "host_memory_job_peak_committed_mb": row[
                "host_memory_job_peak_committed_mb"
            ],
            "traceback": None,
            "event_count": len(events) if isinstance(events, list) else 0,
            "historical": True,
            **({"note": row["note"]} if row["note"] else {}),
            **({"rerun_of": row["rerun_of"]} if row["rerun_of"] else {}),
            **({"request": row["request"]} if row["request"] else {}),
            **({"item": row["item"]} if row["item"] else {}),
            **({"overrides": parse(row["overrides"], {})} if row["overrides"] else {}),
            # A detail is a summary plus more, so it carries the row fields
            # too (#1449) - beside the full `error` they summarise
            **row_reason_fields(row["status"], row["error"], row["server_instance"]),
        }


# ------------------------------------------------------------ server liveness
#
# Which servers on this database are alive (#1220; JobHistory's docstring):
# each holds `servers/<instance>.lock` beside the database for its life

# A server instance id as JobManager writes it (uuid4().hex)
_INSTANCE = re.compile(r"[0-9a-f]{32}")


def _server_lock_path(history, instance):
    """`servers/<instance>.lock` beside the database. `instance` is read back
    out of the database, so it is held to the hex JobManager writes and
    confined to the directory."""
    if not isinstance(instance, str) or not _INSTANCE.fullmatch(instance):
        raise SecurityError(f"Not a server instance id: {instance!r}")
    servers = os.path.join(os.path.dirname(os.path.abspath(history.db_path)), "servers")
    return validate_path(os.path.join(servers, f"{instance}.lock"), servers)


def hold_server_lock(history, instance):
    """Take `instance`'s lock for the server's lifetime: whoever can take it
    later knows the server has gone. None when it cannot be taken, which
    costs only the restart record."""
    try:
        path = _server_lock_path(history, instance)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        lock = FileLock(path, thread_local=False)
        lock.acquire(timeout=0)
        return lock
    except Exception as e:
        logger.warning(f"Could not take the server lock: {e}")
        return None


def release_server_lock(lock):
    """A clean stop gives the lock up and removes its file; the next startup
    then closes whatever the server left open."""
    if lock is None:
        return
    with contextlib.suppress(Exception):
        lock.release()
        os.remove(lock.lock_file)


def close_dead_servers(history, instance):
    """Close the open rows of every server but `instance` whose lock is free
    - it is dead - as cancelled with a `server restart:` error, then remove
    its lock file. A held lock is a live sibling, whose rows are left alone.
    Never fatal: a sweep that fails leaves rows open, never the server down."""
    try:
        instances = history.open_instances(exclude=instance)
    except Exception as e:
        logger.warning(f"Could not read open jobs from history: {e}")
        return
    for dead in instances:
        try:
            path = _server_lock_path(history, dead)
            lock = FileLock(path, thread_local=False)
            try:
                lock.acquire(timeout=0)
            except Timeout:
                continue
            try:
                closed = history.close_instance(dead, time.time())
            finally:
                lock.release()
            with contextlib.suppress(OSError):
                os.remove(path)
            if closed:
                logger.info(
                    f"Closed {len(closed)} job(s) server {dead} left open "
                    f"when it stopped: {', '.join(closed)}"
                )
        except Exception as e:
            logger.warning(f"Could not close server {dead}'s jobs: {e}")
