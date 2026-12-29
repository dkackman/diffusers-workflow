"""Background downloads into the Hugging Face hub cache, with progress and
cancellation.

`download_spec` checks and normalises what to fetch, and `DownloadManager`
runs each spec on a thread of its own: a whole snapshot, a diffusers
selection, some component subfolders or one file. `_fetch_files` pins every
file to one commit and `_write_ref` points the ref at it once all are in.

What is already in the cache, whether it is whole, and which files a load
selects are `dw/hub_cache.py`'s. Imports go one way: this module imports
`hub_cache`, never the reverse, and neither imports the plan (the server
passes `plan_downloads._select_files` in as the manager's `select_fn`).
"""

import logging
import os
import re
import tempfile
import threading
import time
import uuid

from .hub_cache import (
    _COMMIT_HASH,
    _REF_NAME,
    _repo_folder_name,
    _resolved_cache_dir,
)
from .security import validate_path

try:
    # Xet-backed downloads aggregate into two bars built from our tracker
    # class: reconstruction (file bytes written) and transfer (network
    # bytes). Only reconstruction matches the file-size total the manager
    # reports against - counting both would double the progress - and the
    # transfer bar is recognizable by the bar_format it is created with
    from huggingface_hub.utils._xet_progress_reporting import XET_TRANSFER_BAR_FORMAT
except ImportError:  # older huggingface_hub - no xet aggregation
    XET_TRANSFER_BAR_FORMAT = None

logger = logging.getLogger("dw")


class DownloadCancelled(Exception):
    """Raised inside a download's progress callback to abort it."""


class DownloadInFlight(ValueError):
    """`start` was asked for a spec already downloading; `download` is that
    download's status dict."""

    def __init__(self, message, download):
        super().__init__(message)
        self.download = download


# A revision or subfolder a spec names: hub-shaped, never a path escape
_SPEC_PART = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._\-/]*$")


def _spec_part(value, what):
    if (
        not isinstance(value, str)
        or not _SPEC_PART.match(value)
        or ".." in value.split("/")
        or value.endswith("/")
    ):
        raise ValueError(f"Invalid {what}: {value!r}")
    return value


def download_spec(spec):
    """A download spec, checked and normalised: a repo id (a whole snapshot,
    POST /api/models/download) or a dict `{repo_id, revision?, components?,
    filename?, variant?, skip?, selection?}` (POST /api/models/prefetch,
    #1781). Its `kind` is `file` with a filename, `components` with
    components, else `repo`; a `repo` with `selection: "diffusers"` fetches
    the file set a diffusers load selects (`diffusers_selection`)
    rather than every file. Raises ValueError for a spec that is none of
    these."""
    from huggingface_hub.utils import HFValidationError, validate_repo_id

    if isinstance(spec, str):
        spec = {"repo_id": spec}
    if not isinstance(spec, dict):
        raise ValueError("A download spec is a repo id or an object")
    repo_id = spec.get("repo_id")
    if not isinstance(repo_id, str):
        raise ValueError("A download spec names its repo_id")
    try:
        validate_repo_id(repo_id)
    except HFValidationError as e:
        raise ValueError(str(e))
    revision = spec.get("revision")
    if revision is not None:
        _spec_part(revision, "revision")
    components = spec.get("components")
    filename = spec.get("filename")
    if components is not None and filename is not None:
        raise ValueError("A download is components or a file, not both")
    normal = {"repo_id": repo_id, "revision": revision}
    if filename is not None:
        normal["kind"] = "file"
        normal["filename"] = _spec_part(filename, "filename")
    elif components is not None:
        if not isinstance(components, (list, tuple)) or not components:
            raise ValueError("components is a non-empty list of subfolders")
        normal["kind"] = "components"
        normal["components"] = sorted({_spec_part(c, "component") for c in components})
    else:
        normal["kind"] = "repo"
        normal["selection"] = (
            "diffusers" if spec.get("selection") == "diffusers" else "snapshot"
        )
        variant = spec.get("variant")
        if variant is not None:
            normal["variant"] = _spec_part(variant, "variant")
        skip = spec.get("skip")
        if skip:
            normal["skip"] = sorted({_spec_part(c, "component") for c in skip})
    return normal


def _spec_key(spec):
    """What makes two downloads the same one: the repo, the revision (none
    is main), the subset or file, and for a diffusers selection its variant
    and skips, which choose other files (#1899); a snapshot's last part is
    None, and it stands for every selection of the repo (`start`)."""
    selection = None
    if spec.get("selection") == "diffusers":
        selection = (spec.get("variant"), tuple(spec.get("skip") or ()))
    return (
        spec["repo_id"],
        spec.get("revision") or "main",
        tuple(spec.get("components") or ()),
        spec.get("filename"),
        selection,
    )


def _spec_label(spec):
    if spec.get("filename"):
        return f"'{spec['repo_id']}/{spec['filename']}'"
    if spec.get("components"):
        return f"'{spec['repo_id']}' (components: {', '.join(spec['components'])})"
    return f"'{spec['repo_id']}'"


class DownloadManager:
    """Background downloads into the hub cache, with progress.

    One thread per download; progress is fed by a tqdm-compatible tracker
    that hf_hub_download instantiates per file, so the counters aggregate
    across the file pool. A file the cache already holds (hub's shared blob
    store included) transfers nothing, so `_fetch_files` counts the rest of
    each file as it lands: `downloaded` is bytes now in the cache, and a
    download completes only with every file there (#1837). Cancellation raises out of the next progress tick (and aborts the xet session);
    huggingface_hub's partial files remain resumable, so a cancelled or
    failed download picks up where it stopped when retried.

    A download is one spec (`download_spec`): a whole snapshot (`kind`
    `repo`, every file at main, `download_fn`), or, from the prefetch
    (#1781), the diffusers selection of a repo, some of its component
    subfolders, or one file, each at a revision - listed by `select_fn`
    and fetched by `fetch_fn`. Every kind lives in this one manager, so the
    `is_active()` guards see them all.
    """

    KEEP_FINISHED = 20

    def __init__(self, download_fn=None, info_fn=None, select_fn=None, fetch_fn=None):
        # Injectable for tests - the defaults reach the network. `select_fn`
        # has none: the server passes `plan_downloads._select_files`
        if download_fn is None or info_fn is None:
            from huggingface_hub import HfApi

            download_fn = download_fn or _download_repo
            info_fn = info_fn or (
                lambda repo_id: HfApi().repo_info(repo_id, files_metadata=True)
            )
        self._download_fn = download_fn
        self._info_fn = info_fn
        self._select_fn = select_fn
        self._fetch_fn = fetch_fn or _fetch_files
        self._lock = threading.Lock()
        self._downloads = {}
        # The server's `Changes`, set by create_app; a terminal download bumps it
        self.changes = None

    def start(self, spec):
        """Begin downloading `spec` (a repo id or a `download_spec` dict);
        returns the download's status dict. Raises ValueError for an invalid
        spec and DownloadInFlight (a ValueError) for one already in flight."""
        spec = download_spec(spec)
        key = _spec_key(spec)

        cancel_event = threading.Event()
        with self._lock:
            for entry in self._downloads.values():
                # The same download, or the snapshot (every file) of its repo
                same = entry["_key"] in (key, (*key[:4], None))
                if same and entry["status"] == "downloading":
                    # The caller may never have had the id (#2312)
                    raise DownloadInFlight(
                        f"{_spec_label(spec)} is already downloading "
                        f"(download {entry['id']}): follow it with list_downloads, "
                        "or stop it with cancel_download",
                        _public(entry),
                    )
            entry = {
                "id": uuid.uuid4().hex[:12],
                "repo_id": spec["repo_id"],
                "kind": spec["kind"],
                "status": "downloading",
                "downloaded": 0,
                "total": None,
                "error": None,
                "started_at": time.time(),
                "finished_at": None,
                # True from cancel() until the download is terminal, so a
                # consumer can tell "stopping" from "still pulling" (#899)
                "cancel_requested": False,
                # Set before the entry is published: cancel() reaches for this
                # the moment the id is visible, and assigning it after the
                # lock left a window where cancelling raised KeyError
                "_cancel": cancel_event,
                "_spec": spec,
                "_key": key,
            }
            # Only what the spec names, so a snapshot's entry reads as before
            for field in ("components", "filename", "revision"):
                if spec.get(field) is not None:
                    entry[field] = spec[field]
            self._downloads[entry["id"]] = entry
            self._prune()

        thread = threading.Thread(
            target=self._run, args=(entry, cancel_event), daemon=True
        )
        thread.start()
        return self.status(entry["id"])

    def _run(self, entry, cancel_event):
        spec = entry["_spec"]
        try:
            tracker = _tracker_class(self, entry, cancel_event)
            if spec["kind"] == "repo" and spec["selection"] == "snapshot":
                self._run_snapshot(entry, tracker)
            else:
                # The listing is the download's own: a repo that cannot be
                # listed, or a file it does not hold, fails the download
                names, sizes, commit, ref = self._select_fn(spec)
                with self._lock:
                    entry["total"] = sum(size or 0 for size in sizes) or None
                if cancel_event.is_set():
                    raise DownloadCancelled()
                self._fetch_fn(spec["repo_id"], names, commit, ref, tracker)
            self._finish(entry, "completed")
        except DownloadCancelled:
            self._finish(entry, "cancelled")
        except Exception as e:
            # An aborted xet transfer surfaces as whatever the library
            # raises; a requested cancel is a cancel, not a failure
            if cancel_event.is_set():
                self._finish(entry, "cancelled")
            else:
                self._finish(entry, "failed", str(e))

    def _run_snapshot(self, entry, tracker):
        try:
            info = self._info_fn(entry["repo_id"])
            total = sum(sibling.size or 0 for sibling in (info.siblings or []))
            with self._lock:
                entry["total"] = total or None
        except Exception as e:
            # Size is cosmetic; the download itself decides success
            logger.debug(f"No size metadata for {entry['repo_id']}: {e}")
        self._download_fn(entry["repo_id"], tqdm_class=tracker)

    def _finish(self, entry, status, error=None):
        with self._lock:
            entry["status"] = status
            entry["error"] = error
            entry["finished_at"] = time.time()
            entry["cancel_requested"] = False
        self._changed()

    def _changed(self):
        """A download ended (done, failed or cancelled): the hub cache and
        the downloads list moved. Never raises: a counter is a hint."""
        if self.changes is None:
            return
        try:
            self.changes.bump_all("models")
        except Exception as e:
            logger.warning(f"Could not bump change counters for a download: {e}")

    def _add_progress(self, entry, n):
        with self._lock:
            entry["downloaded"] += n

    def cancel(self, download_id):
        """Request cancellation; returns the status dict or None if unknown.
        The record shows `cancel_requested` until it is terminal. A plain
        download stops at its next chunk; an xet transfer, which ticks only
        as it writes a file, is aborted outright (#899)."""
        abort_xet = False
        with self._lock:
            entry = self._downloads.get(download_id)
            if entry is None:
                return None
            if entry["status"] == "downloading":
                entry["_cancel"].set()
                entry["cancel_requested"] = True
                # The xet session is process-wide: abort it only when no
                # other download shares it
                abort_xet = all(
                    other is entry or other["status"] != "downloading"
                    for other in self._downloads.values()
                )
        if abort_xet:
            _abort_xet_session()
        return self.status(download_id)

    def status(self, download_id):
        with self._lock:
            entry = self._downloads.get(download_id)
            return _public(entry) if entry else None

    def status_list(self):
        """Every tracked download, newest first."""
        with self._lock:
            entries = sorted(
                self._downloads.values(),
                key=lambda e: e["started_at"],
                reverse=True,
            )
            return [_public(entry) for entry in entries]

    def is_active(self):
        with self._lock:
            return any(
                entry["status"] == "downloading" for entry in self._downloads.values()
            )

    def _prune(self):
        # Called with the lock held: drop the oldest finished entries
        finished = sorted(
            (e for e in self._downloads.values() if e["status"] != "downloading"),
            key=lambda e: e["started_at"],
        )
        excess = len(finished) - self.KEEP_FINISHED
        for entry in finished[: max(0, excess)]:
            del self._downloads[entry["id"]]


def _download_repo(repo_id, tqdm_class, max_workers=4, cache_dir=None):
    """Fetch every file of repo_id at `main`, through `_fetch_files`, which
    writes `refs/main` once every file is in and no cancel came."""
    from huggingface_hub import HfApi

    # repo_info's default revision is `main` - the ref written after
    info = HfApi().repo_info(repo_id)
    files = [sibling.rfilename for sibling in info.siblings or []]
    _fetch_files(repo_id, files, info.sha, "main", tqdm_class, max_workers, cache_dir)


def _fetch_files(
    repo_id, filenames, commit, ref, tqdm_class, max_workers=4, cache_dir=None
):
    """Fetch `filenames` of repo_id at `commit`, stopping promptly on a
    cancel (#899), then point `ref` at the commit.

    Stands in for `snapshot_download`, whose file pool runs every queued file
    to the end after a cancel (its worker threads swallow the tracker's
    exception, and aborting the xet session only ends the files in flight).
    Here each file checks the cancel event before it starts, so a cancel
    leaves at most the aborted in-flight files behind.

    Every file is pinned to `commit`, and hf_hub_download writes no ref for
    a commit-hash revision, so this writes `refs/<ref>` itself once every
    file is in and no cancel came - without `refs/main`
    `repo_download_incomplete` reads the pull as unfinished and an offline
    load cannot resolve `main`. A cancelled pull writes no ref, and `ref`
    None (a pinned commit, read by hash) writes none.

    Raises RuntimeError, writing no ref, when a fetched file is not in the
    cache at `commit` afterwards (#1837)."""
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    cancel_event = tqdm_class._cancel_event
    missing = []

    def fetch(filename):
        if cancel_event.is_set():
            raise DownloadCancelled()
        ticked = [0]
        file_tracker = type("FileTracker", (tqdm_class,), {"_file_bytes": ticked})
        try:
            hf_hub_download(
                repo_id,
                filename=filename,
                revision=commit,
                tqdm_class=file_tracker,
                cache_dir=cache_dir,
            )
        except BaseException as e:
            # An aborted xet session raises KeyboardInterrupt, which would
            # pass `_run`'s handlers and leave the record downloading (#2145)
            if cancel_event.is_set():
                raise DownloadCancelled() from e
            raise
        cached = try_to_load_from_cache(
            repo_id, filename, cache_dir=cache_dir, revision=commit
        )
        if not isinstance(cached, str):
            missing.append(filename)
            return
        # Bytes no progress tick reported: a cache or shared-store hit, or
        # the part a resumed download already had
        rest = os.path.getsize(cached) - ticked[0]
        if rest > 0:
            tqdm_class._manager._add_progress(tqdm_class._entry, rest)

    pool = ThreadPoolExecutor(max_workers=max_workers)
    try:
        for future in [pool.submit(fetch, name) for name in filenames]:
            future.result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if cancel_event.is_set():
        raise DownloadCancelled()
    if missing:
        raise RuntimeError(
            f"'{repo_id}' is incomplete: not in the cache after the download: "
            + ", ".join(sorted(missing))
        )
    if ref is not None:
        _write_ref(repo_id, ref, commit, cache_dir)


def _write_ref(repo_id, ref, commit, cache_dir=None):
    """Point repo_id's `refs/<ref>` at `commit`, atomically: a temp file in
    the refs folder, then os.replace over the ref. A ref that is not one
    plain name (`refs/pr/1`) is left unwritten: a load by hash still works."""
    if not isinstance(ref, str) or not _REF_NAME.match(ref):
        logger.debug(f"Not writing ref {ref!r} for {repo_id}")
        return
    if not isinstance(commit, str) or not _COMMIT_HASH.match(commit):
        # The ref names a snapshot folder; anything but a commit hash is
        # not a value to write into the cache
        raise ValueError(f"'{repo_id}' resolved to no commit hash: {commit!r}")
    resolved = _resolved_cache_dir(cache_dir)
    repo_dir = validate_path(
        os.path.join(resolved, _repo_folder_name(repo_id)), resolved
    )
    refs_dir = validate_path(os.path.join(repo_dir, "refs"), repo_dir)
    ref_path = validate_path(os.path.join(refs_dir, ref), refs_dir)
    os.makedirs(refs_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=refs_dir, prefix=f".{ref}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(commit)
        os.replace(tmp_path, ref_path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _abort_xet_session():
    """Stop in-flight hf_xet transfers (the hub's own KeyboardInterrupt path)."""
    try:
        from huggingface_hub.utils._xet import abort_xet_session

        abort_xet_session()
    except Exception as e:
        logger.debug(f"Could not abort the xet session: {e}")


def _public(entry):
    return {key: value for key, value in entry.items() if not key.startswith("_")}


def _tracker_class(manager, entry, cancel_event):
    """A tqdm stand-in snapshot_download instantiates per file; every update
    feeds the shared counters and honours cancellation."""
    return type(
        "Tracker",
        (_Tracker,),
        {"_manager": manager, "_entry": entry, "_cancel_event": cancel_event},
    )


class _Tracker:
    """The tqdm surface huggingface_hub drives; _tracker_class binds one to a
    download's counters and cancel event."""

    _manager = None
    _entry = None
    _cancel_event = None
    # One file's counted ticks, on the per-file class `_fetch_files` makes
    _file_bytes = None

    def __init__(self, *args, **kwargs):
        # The hub builds a file's bar before it starts the transfer, after
        # the metadata request: a cancel in that gap stops here. Its abort
        # already ran, so the file would open a fresh session and run to the
        # end, its ticks' exception swallowed by hf_xet (#2145)
        if self._cancel_event.is_set():
            raise DownloadCancelled()
        self.n = 0
        self.total = kwargs.get("total")
        # The xet transfer bar still ticks (cancellation works through
        # it) but its network bytes stay out of the shared counters
        self._counted = (
            XET_TRANSFER_BAR_FORMAT is None
            or kwargs.get("bar_format") != XET_TRANSFER_BAR_FORMAT
        )

    def update(self, n=1):
        if self._cancel_event.is_set():
            raise DownloadCancelled()
        if n:
            self.n += n
            if self._counted:
                self._manager._add_progress(self._entry, n)
                if self._file_bytes is not None:
                    self._file_bytes[0] += n
        return True

    def close(self):
        pass

    def refresh(self):
        pass

    def set_description(self, *args, **kwargs):
        pass

    def set_description_str(self, *args, **kwargs):
        pass

    def set_postfix(self, *args, **kwargs):
        pass

    def set_postfix_str(self, *args, **kwargs):
        pass

    @property
    def format_dict(self):
        # What tqdm exposes for rate rendering; huggingface_hub reads
        # 'rate' from it when composing the xet speed postfix
        return {"n": self.n, "total": self.total, "elapsed": 0, "rate": None}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    @staticmethod
    def get_lock():
        return threading.RLock()

    @staticmethod
    def set_lock(lock):
        pass
