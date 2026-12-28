"""Inventory, deletion, completeness and file selection for the Hugging Face
hub cache.

Every from_pretrained download lands in the hub cache and stays there until
something deletes it - a few video models is a few hundred GB. This wraps
huggingface_hub's own cache scanner so the server can show what is on disk
and free it, without inventing any path handling of its own: deletion goes
through scan_cache_dir's delete_revisions strategy, which only ever removes
revisions it found inside the cache directory.

It also answers whether a cached repo or component folder is whole
(`repo_download_incomplete`, `folder_held`) and which of a repo's files a load
fetches (`diffusers_selection`, `folder_selection`). Fetching them is
`dw/hub_downloads.py`, which imports this module; this one never imports it,
nor the plan.
"""

import json
import logging
import os
import re
import shutil
from types import SimpleNamespace

from huggingface_hub import constants, scan_cache_dir
from huggingface_hub.utils import CacheNotFound

from .security import SecurityError, validate_path

logger = logging.getLogger("dw")

# What the hub names a blob by: an LFS sha256 or a git blob id
_ETAG = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_COMMIT_HASH = re.compile(r"^[0-9a-f]{40}$")
# A ref read or written under the repo's refs/ folder: one plain name
_REF_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._\-]*$")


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
