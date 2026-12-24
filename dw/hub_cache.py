"""Inventory and deletion for the Hugging Face hub cache.

Every from_pretrained download lands in the hub cache and stays there until
something deletes it - a few video models is a few hundred GB. This wraps
huggingface_hub's own cache scanner so the server can show what is on disk
and free it, without inventing any path handling of its own: deletion goes
through scan_cache_dir's delete_revisions strategy, which only ever removes
revisions it found inside the cache directory.
"""

import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from types import SimpleNamespace

from huggingface_hub import constants, scan_cache_dir
from huggingface_hub.utils import CacheNotFound

from .security import SecurityError, validate_path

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

# What the hub names a blob by: an LFS sha256 or a git blob id
_ETAG = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def _resolved_cache_dir(cache_dir):
    return str(cache_dir) if cache_dir else constants.HF_HUB_CACHE


def scan_models(cache_dir=None):
    """The cache's contents as plain data: repos sorted largest-first,
    with per-revision detail, plus disk totals for the volume it lives on."""
    resolved = _resolved_cache_dir(cache_dir)
    try:
        scan = scan_cache_dir(resolved)
    except CacheNotFound:
        # No cache directory yet - nothing downloaded is a state, not an error
        return {
            "cache_dir": resolved,
            "size_on_disk": 0,
            "repos": [],
            "warnings": [],
            "disk_free": None,
            "disk_total": None,
        }

    repos = []
    for repo in scan.repos:
        revisions = sorted(
            repo.revisions, key=lambda rev: rev.last_modified or 0, reverse=True
        )
        repos.append(
            {
                "repo_id": repo.repo_id,
                "repo_type": repo.repo_type,
                "size_on_disk": repo.size_on_disk,
                "nb_files": repo.nb_files,
                "last_accessed": repo.last_accessed,
                "last_modified": repo.last_modified,
                "revisions": [
                    {
                        "commit_hash": revision.commit_hash,
                        "size_on_disk": revision.size_on_disk,
                        "refs": sorted(revision.refs),
                        "last_modified": revision.last_modified,
                    }
                    for revision in revisions
                ],
            }
        )
    repos.sort(key=lambda entry: entry["size_on_disk"], reverse=True)

    usage = shutil.disk_usage(resolved)
    return {
        "cache_dir": resolved,
        "size_on_disk": scan.size_on_disk,
        "repos": repos,
        "warnings": [str(warning) for warning in scan.warnings],
        "disk_free": usage.free,
        "disk_total": usage.total,
    }


_WEIGHT_SUFFIXES = (
    ".safetensors",
    ".bin",
    ".msgpack",
    ".onnx",
    ".pt",
    ".pth",
    ".ckpt",
    ".gguf",
)


def _repo_folder_name(repo_id, repo_type="model"):
    return f"{repo_type}s--{repo_id.replace('/', '--')}"


def _snapshot_dir(repo_dir, revision=None):
    """The snapshot directory `revision` names (`refs/main` when None): a
    commit hash by its own folder, a branch through its ref. None with no
    readable ref or no matching snapshot folder, itself a sign the pull
    never finished, and for a revision that is neither."""
    commit = revision or "main"
    if not _COMMIT_HASH.match(commit):
        if not _REF_NAME.match(commit):
            return None
        try:
            with open(
                validate_path(os.path.join(repo_dir, "refs", commit), repo_dir)
            ) as f:
                commit = f.read().strip()
        except (OSError, SecurityError):
            return None
    snapshot = os.path.join(repo_dir, "snapshots", commit)
    return snapshot if os.path.isdir(snapshot) else None


# Component classes that carry no weights: a folder holding only config
# files is whole for them
_WEIGHTLESS_CLASS_MARKERS = ("Scheduler", "Tokenizer", "Processor", "Extractor")


def _model_repo_incomplete(snapshot):
    """Whether a repo with no model_index.json is a transformers model left
    with only its configs: a root config.json naming its `architectures`
    marks it a model repo, and the #894 component rule decides it by that
    class - so a config fetched alone (an AutoConfig probe, a pull stopped
    after the small files) does not read as the whole repo (#1404). Any
    other repo - a checkpoint, a LoRA, a processor-only repo - is whole."""
    try:
        with open(os.path.join(snapshot, "config.json")) as f:
            architectures = json.load(f).get("architectures")
    except (OSError, ValueError, AttributeError):
        return False
    if not isinstance(architectures, list) or not architectures:
        return False
    class_name = architectures[0]
    if not isinstance(class_name, str):
        return False
    return _component_incomplete(snapshot, None, class_name)


# The files that mark a cached component folder, to find its snapshot by
_FOLDER_MARKERS = (
    "config.json",
    "scheduler_config.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
)


# The file a pipeline repo names its components in
MODEL_INDEX = "model_index.json"


def diffusers_selection(siblings, variant=None, skip=None, components=None):
    """The file names a diffusers `from_pretrained` of a repo fetches, from
    its file list (only files with a known size are considered). A repo
    with a `model_index.json` gives the file set diffusers itself selects (`variant_compatible_siblings` under `_get_ignore_patterns`,
    the calls `DiffusionPipeline.download` makes): one weight format per
    component, the requested `variant` with a plain-file fallback, root
    checkpoints left out, a component named in `skip` (passed as null) left
    out. `components` is what the index declares: only those folders are held
    to the one-format rule, as in `download`, so a folder the index does not
    name (an ONNX or OpenVINO export) cannot push the selection to pickled
    weights (#1745); None takes every folder. A repo without a
    `model_index.json` (a modular or single-checkpoint
    repo) is taken whole, an upper bound (#1580). Diffusers is imported
    here, not at module load, to keep it off the validate import path."""
    sizes = _sized(siblings)
    if MODEL_INDEX not in sizes:
        return sorted(sizes)
    from diffusers.pipelines.pipeline_loading_utils import (
        _get_ignore_patterns,
        filter_model_files,
        variant_compatible_siblings,
    )

    skip = set(skip or ())
    filenames = set(sizes)
    folders = {f.split("/")[0] for f in filenames if "/" in f}
    if components is not None:
        folders &= set(components)
    model_folders = {
        f.rpartition("/")[0] for f in filter_model_files(filenames)
    } & folders
    try:
        ignore = _get_ignore_patterns(
            list(skip),
            model_folders,
            filenames,
            True,
            False,
            False,
            False,
            False,
            variant,
        )
    except EnvironmentError:
        # No complete safetensors set: diffusers falls back to pickled weights
        ignore = _get_ignore_patterns(
            list(skip),
            model_folders,
            filenames,
            False,
            True,
            False,
            False,
            False,
            variant,
        )
    chosen, _ = variant_compatible_siblings(
        filenames, variant=variant, ignore_patterns=ignore
    )
    selected = set(chosen) | {MODEL_INDEX}
    selected |= {f for f in filenames if f.split("/")[0] in folders - model_folders}
    selected |= {f"{k}/config.json" for k in model_folders}
    return sorted(
        f for f in selected & filenames if f.split("/")[0] not in skip or "/" not in f
    )


def _sized(siblings):
    """{rfilename: size} of the siblings whose size is known."""
    return {
        getattr(s, "rfilename", None) or "": s.size
        for s in siblings
        if getattr(s, "size", None)
    }


def _load_bytes(siblings, variant=None, skip=None, components=None):
    """Bytes a diffusers `from_pretrained` of a repo fetches: the sizes of
    `diffusers_selection`'s files, so the plan's size and a prefetch's file
    set come from one function (#1781)."""
    sizes = _sized(siblings)
    if MODEL_INDEX not in sizes:
        # Taken whole: sum every sized sibling, not the name-keyed map, so
        # siblings without a name still count (the selection's upper bound).
        return sum(s.size for s in siblings if getattr(s, "size", None))
    return sum(
        sizes[f] for f in diffusers_selection(siblings, variant, skip, components)
    )


def folder_held(cached, cache_root, subfolder, variant, component):
    """Whether a cached snapshot holds `subfolder` complete, by the #894
    component rule, with the component's name standing for its class.
    `cached(filename)` is the repo's cache lookup at the revision, so a
    pinned commit needs no `refs/main`; the folder is found through a config
    file of its own and must lie under `cache_root`."""
    class_name = next(
        (m for m in _WEIGHTLESS_CLASS_MARKERS if m.lower() in component.lower()),
        "Model",
    )
    prefix = f"{subfolder}/" if subfolder else ""
    for marker in _FOLDER_MARKERS:
        path = cached(prefix + marker)
        if path is None:
            continue
        try:
            folder = validate_path(os.path.dirname(path), cache_root)
        except SecurityError as e:
            logger.debug(f"Cached folder not read: {e}")
            return False
        return not _component_incomplete(folder, variant, class_name)
    return False


def folder_selection(siblings, subfolder, variant=None):
    """The siblings a component load reads from `subfolder` (`""`: the root)
    of a repo's file list: `diffusers_selection` over that
    folder standing in as a pipeline's one declared component, so a folder and
    a whole repo are selected by one rule (#1835). Only the folder's own
    files, less the repo's prose. A folder none of whose weights the selection
    takes (no weight name diffusers knows) is taken whole, an upper bound.
    Empty when there is nothing there, or diffusers would accept no file set
    (a variant the folder's weights do not have)."""
    from diffusers.pipelines.pipeline_loading_utils import filter_model_files

    prefix = f"{subfolder}/" if subfolder else ""
    files = {}
    for sibling in siblings:
        name = getattr(sibling, "rfilename", None) or ""
        rest = name[len(prefix) :]
        if (
            name.startswith(prefix)
            and rest
            and "/" not in rest
            and not rest.endswith(".md")
            and rest != ".gitattributes"
        ):
            files[rest] = sibling
    weights = set(filter_model_files(files))
    # Names alone decide the selection; the 1s stand for the sizes it needs
    stand_in = [SimpleNamespace(rfilename=MODEL_INDEX, size=1)] + [
        SimpleNamespace(rfilename=f"component/{name}", size=1) for name in files
    ]
    try:
        selected = diffusers_selection(
            stand_in,
            # A weightless folder (a scheduler) has no variant to ask for
            variant if weights else None,
            None,
            {"component"},
        )
    except (EnvironmentError, ValueError) as e:
        logger.debug(f"No file set for folder {subfolder!r}: {e}")
        return []
    chosen = {n.partition("/")[2] for n in selected if n.startswith("component/")}
    if weights and not weights & chosen:
        chosen = set(files)
    return [files[name] for name in sorted(chosen)]


def _is_component_spec(value):
    """Whether a model_index.json value names a component to load: a
    [library, class] pair of strings. The index also holds list-valued
    settings (Krea 2's `text_encoder_select_layers`) and `[null, null]` for
    an optional component the pipeline ships without; neither has a folder
    to fetch (#1741)."""
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(part, str) for part in value)
    )


def index_components(index):
    """The components a parsed model_index.json declares, as
    {folder name: class name} - the one reading of "is this index entry a
    component", for the cached-completeness check and the plan's download
    sizing alike (#1745). A `_`-prefixed key is metadata, a value that is not
    a [library, class] pair is not a component (`_is_component_spec`), and a
    key that is not a plain folder name is dropped: the file comes from
    whoever published the repo, so an absolute or '..' key would point a
    listdir anywhere and make validate_workflow's downloads_required a yes/no
    oracle for directories on the box."""
    return {
        key: value[1]
        for key, value in index.items()
        if not key.startswith("_")
        and _is_component_spec(value)
        and os.path.basename(key) == key
        and key not in (".", "..")
    }


def _component_incomplete(folder, variant, class_name=None):
    """Whether a diffusers pipeline component's folder is missing files a
    load would need. The rule, by `class_name` (#894):

    - A weightless class (Scheduler, Tokenizer, Processor, Extractor - see
      `_WEIGHTLESS_CLASS_MARKERS`) is complete once its folder exists and is
      non-empty.
    - Any other class is weight-bearing: it is incomplete with no weight
      files (an earlier pull that stopped after the configs), with a weight
      file that is a dangling symlink (its blob never arrived), or with a
      shard named by a `*.index.json` weight_map that is absent.
    - The `variant` check applies only when a variant is actually
      requested, since an unvarianted component (most schedulers, safety
      checkers) never carries a tagged file."""
    if not os.path.isdir(folder):
        return True
    try:
        entries = os.listdir(folder)
    except OSError:
        return True
    if not entries:
        return True
    weight_files = [e for e in entries if e.endswith(_WEIGHT_SUFFIXES)]
    # A weight-bearing component whose folder holds only configs (an earlier
    # pull that stopped after the small files) is not whole (#894)
    if not weight_files:
        return isinstance(class_name, str) and not any(
            marker in class_name for marker in _WEIGHTLESS_CLASS_MARKERS
        )
    # A symlink whose blob is gone is a file that never arrived
    if any(not os.path.exists(os.path.join(folder, e)) for e in weight_files):
        return True
    for name in entries:
        if name.endswith(".safetensors.index.json") or name.endswith(".bin.index.json"):
            try:
                with open(os.path.join(folder, name)) as f:
                    shards = set(json.load(f).get("weight_map", {}).values())
            except (OSError, ValueError, AttributeError):
                continue
            if any(
                os.path.basename(shard) != shard
                or not os.path.exists(os.path.join(folder, shard))
                for shard in shards
            ):
                return True
    if not variant:
        return False
    return not any(f".{variant}." in name for name in weight_files)


def repo_download_incomplete(
    repo_id, cache_dir=None, variant=None, skip=(), unchanged=None, revision=None
):
    """Whether repo_id, though listed by `scan_models`, is left over from an
    interrupted pull rather than fully fetched (#382): a cancelled
    `snapshot_download` leaves the revision folder in place - the repo still
    shows up in `scan_cache_dir` - but with an in-progress blob or with whole
    components never fetched.

    Two checks, in order of how cheap they are to rule out: any
    `*.incomplete` blob (huggingface_hub's own marker for a file mid-transfer)
    anywhere in the repo's `blobs/` makes the repo incomplete outright. Past
    that, a diffusers pipeline repo (one with a `model_index.json` in its
    current snapshot) is checked component by component, by its class and
    for the requested `variant` (see `_component_incomplete`); a plain checkpoint/LoRA repo (no `model_index.json`) has
    nothing further to check beyond its blobs.  This is not a full hub
    file-list diff - it does not fetch the repo's file list from the hub, so
    a file that was never attempted at all on an otherwise-untouched repo
    (nothing downloaded, no blobs, no snapshot) is caught by the "no snapshot"
    case, not enumerated.

    `skip` names components the load passes as None (`"safety_checker":
    null`): diffusers never fetches their folders, so they are not checked.

    A component folder the `refs/main` snapshot lacks altogether is not
    missing when another snapshot holds it whole (#1759): the hub moves
    `main` on any commit, a load that passes the component in fetches the
    rest and leaves its folder out, and the next load of it links the cached
    blobs. `unchanged`, when given, is asked whether the hub still serves
    those files (their repo-relative names) as cached.

    `revision` checks that snapshot instead (a commit, or a branch through
    its ref): a pinned load reads it alone, so no other snapshot stands in.
    """
    resolved = _resolved_cache_dir(cache_dir)
    try:
        # _is_repo_id has already held repo_id to Hub's one-segment shape;
        # this keeps the cache folder inside the cache on its own terms
        repo_dir = validate_path(
            os.path.join(resolved, _repo_folder_name(repo_id)), resolved
        )
    except SecurityError:
        return True
    if not os.path.isdir(repo_dir):
        return True

    blobs_dir = os.path.join(repo_dir, "blobs")
    if os.path.isdir(blobs_dir):
        try:
            if any(name.endswith(".incomplete") for name in os.listdir(blobs_dir)):
                return True
        except OSError:
            return True

    snapshot = _snapshot_dir(repo_dir, revision)
    if snapshot is None:
        return True

    index_path = os.path.join(snapshot, "model_index.json")
    if not os.path.isfile(index_path):
        # Not a diffusers pipeline repo: blob completeness is all there is,
        # unless it is a transformers model repo left with only its configs
        return _model_repo_incomplete(snapshot)
    try:
        with open(index_path) as f:
            index = json.load(f)
    except (OSError, ValueError):
        return False

    # A component is a folder beside model_index.json
    for key, class_name in index_components(index).items():
        if key in skip:
            continue
        folder = os.path.join(snapshot, key)
        if not _component_incomplete(folder, variant, class_name):
            continue
        # A folder that is there but short is a pull that stopped part way
        if (
            os.path.exists(folder)
            or revision
            or not _held_elsewhere(repo_dir, key, variant, class_name, unchanged)
        ):
            return True
    return False


def _held_elsewhere(repo_dir, component, variant, class_name, unchanged):
    """Whether some snapshot of the repo holds `component` whole, and
    `unchanged` (when given) accepts the files it holds."""
    snapshots = os.path.join(repo_dir, "snapshots")
    try:
        commits = sorted(os.listdir(snapshots))
    except OSError:
        return False
    for commit in commits:
        snapshot = os.path.join(snapshots, commit)
        folder = os.path.join(snapshot, component)
        if _component_incomplete(folder, variant, class_name):
            continue
        if unchanged is None or unchanged(
            [
                os.path.relpath(os.path.join(root, name), snapshot).replace(os.sep, "/")
                for root, _dirs, names in os.walk(folder)
                for name in names
            ]
        ):
            return True
    return False


def blob_cached(repo_id, etag, cache_dir=None):
    """Whether the repo's `blobs/` holds the file the hub serves under `etag`
    (an LFS file's sha256, else its git blob id). The blob is named for the
    etag whether it is the file itself or a link into a shared store, so the
    name is what is asked, never a snapshot link's final target."""
    if not isinstance(etag, str) or not _ETAG.fullmatch(etag):
        return False
    resolved = _resolved_cache_dir(cache_dir)
    try:
        path = validate_path(
            os.path.join(resolved, _repo_folder_name(repo_id), "blobs", etag), resolved
        )
    except SecurityError:
        return False
    return os.path.exists(path)


def delete_model(repo_id, cache_dir=None):
    """Delete every cached revision of repo_id. Returns the bytes freed.

    Raises ValueError when the repo is not in the cache - the caller typed
    or raced something, and nothing was deleted.
    """
    scan = scan_cache_dir(_resolved_cache_dir(cache_dir))
    repo = next((r for r in scan.repos if r.repo_id == repo_id), None)
    if repo is None:
        raise ValueError(f"'{repo_id}' is not in the hub cache")

    strategy = scan.delete_revisions(
        *[revision.commit_hash for revision in repo.revisions]
    )
    freed = strategy.expected_freed_size
    strategy.execute()
    return freed


# ------------------------------------------------------------------ downloads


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
# A ref this manager writes under the repo's refs/ folder: one plain name
_REF_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._\-]*$")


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
                    raise DownloadInFlight(
                        f"{_spec_label(spec)} is already downloading", _public(entry)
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


_COMMIT_HASH = re.compile(r"^[0-9a-f]{40}$")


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
