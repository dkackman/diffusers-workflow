"""The system routes' response models: GET /api/health and GET /api/server
(the server's address, runtime, directories and storage), and the worker
memory, model cache, download, disk cache and update routes.

`dw/server/api_models.py` re-exports every name here; import from it, not
from this module.
"""

from typing import Literal

from pydantic import ConfigDict, Field

from .api_models_base import ApiModel, sometimes


class WorkerInfo(ApiModel):
    device: str = Field(description="The card this worker is pinned to.")
    name: str | None = Field(description="The card as a job record's device names it.")
    vram_gb: float | None = Field(
        description="What the card holds, in the GB a catalog cost entry is written in."
    )
    current_job: str | None
    alive: bool
    host_memory_rss_mb: float = sometimes(
        "The worker process's resident host memory; absent while it is not running."
    )
    pid: int = sometimes("The worker process's pid; absent while it is not running.")
    workspace: str = sometimes("The workspace of `current_job`; absent while idle.")
    oom_score_adj: int = sometimes(
        "The kernel oom_score_adj read from /proc at call time: 1000 for a pool's "
        "latest-dispatch worker, else its spawn value; absent where unreadable."
    )


class HealthInfo(ApiModel):
    status: str
    version: str
    worker_alive: bool = Field(
        description="Whether any worker is alive. Workers are on-demand: false on an "
        "idle server that has not run a job yet is normal - no model process "
        "is resident, not a fault. A memory clear keeps a live worker alive "
        "(same pid); it frees models, it does not restart the process."
    )
    current_job: str | None = Field(
        description="The longest-running job; `workers` names every running one."
    )
    workers: list[WorkerInfo] = Field(
        description="One entry per card the server runs a worker on (--devices), "
        "each running its own job: one job per GPU."
    )
    queued: int
    hostname: str = Field(description="Which machine answered.")
    device: str
    mcp: bool
    attention_backends: list[str] = Field(
        default_factory=list,
        description="Attention backends this server's device can run, for the UI's "
        "dropdown; 'sparse' only where comfy-kitchen's compiled kernels loaded",
    )


class ServerAddress(ApiModel):
    address: str
    family: str
    interface: str | None


class McpMount(ApiModel):
    mounted: bool
    path: str


class ServerRuntime(ApiModel):
    python_version: str
    torch_version: str | None
    cuda_version: str | None
    driver_version: str | None
    packages: dict[str, str | None] = Field(
        description="Installed version of each package the engine leans on; null "
        "when it is not installed."
    )


class ServerDirectories(ApiModel):
    workspace: str | None = Field(
        description="The workspace the folders below are folders of, when the "
        "server resolved one; an individually overridden folder still reports its "
        "own path."
    )
    workflows: str
    assets: str | None
    outputs: str
    prompts: str | None


class JobHistoryStorage(ApiModel):
    path: str = Field(description="The job-history SQLite database.")
    size_bytes: int | None = Field(
        description="The database file plus its WAL/SHM sidecars."
    )
    rows: int | None = Field(
        description="Every row in the history, open jobs included: a real "
        "count, not the job listing's capped `total`."
    )
    oldest: float | None = Field(
        description="The oldest row's created_at (epoch seconds)."
    )
    newest: float | None = Field(
        description="The newest row's created_at (epoch seconds)."
    )


class LogStorage(ApiModel):
    path: str = Field(description="The active log file.")
    size_bytes: int | None = Field(description="The active log file's size.")
    backups: int | None = Field(description="Rotated backups on disk (at most 7).")
    total_bytes: int | None = Field(description="The active log plus its backups.")


class ServerStorage(ApiModel):
    """What the server's own records take on disk. Read-only: a figure that
    can't be read is null, never an error on this route."""

    job_history: JobHistoryStorage | None = Field(
        description="Null when the history database is not open."
    )
    logs: LogStorage | None = Field(description="Null when no log file is configured.")


class ServerInfo(ApiModel):
    hostname: str
    version: str
    device: str
    bind_host: str
    port: int
    wildcard_bind: bool
    auth_required: bool
    trust_workflows: bool = Field(
        description="With this off, a workflow file is untrusted input: no arbitrary "
        "imports, no remote code, no location outside the workspace's roots."
    )
    mcp: McpMount
    addresses: list[ServerAddress]
    runtime: ServerRuntime
    directories: ServerDirectories
    storage: ServerStorage


# ----------------------------------------------------------------- system


class MemoryDetail(ApiModel):
    """The worker's own memory report. Open even in strict mode: its keys
    vary by backend, and the UI reads only the ones declared here."""

    model_config = ConfigDict(extra="allow")

    run_count: int = sometimes()
    gpu_available: bool = sometimes()
    gpu_device_name: str | None = None
    gpu_memory_allocated_mb: int | float = sometimes()
    gpu_memory_reserved_mb: int | float = sometimes()
    gpu_memory_free_mb: int | float = sometimes()
    gpu_memory_total_mb: int | float = sometimes()


class MemoryInfo(ApiModel):
    live: bool = Field(description="Measured now, rather than the last reading.")
    info: MemoryDetail | None
    stale: bool = Field(
        description="`info` is an earlier reading: compare only `live` readings."
    )
    reason: str | None = Field(description="Why the reading is not a live one.")
    age_seconds: int | float | None
    device: str = sometimes("The card this reading is of, as `cuda:1`.")


class CardMemory(MemoryInfo):
    device: str = Field(description="The card this reading is of, as `cuda:1`.")


class MemoryStatus(MemoryInfo):
    workers: list[CardMemory] = sometimes(
        "One reading per card; the top level repeats the first card's."
    )


class CardCleared(ApiModel):
    device: str
    cleared: bool = Field(description="False for a card left alone: it runs a job.")
    info: MemoryDetail | None = sometimes()
    reason: str = sometimes("Why the card was not cleared: `job_running`.")
    job: str = sometimes("The job the card is running.")


class MemoryCleared(ApiModel):
    cleared: bool
    info: MemoryDetail | None
    device: str = sometimes("The card cleared, when the request named one.")
    workers: list[CardCleared] = sometimes(
        "Each card's outcome; a card running a job is left alone."
    )


class ModelRevision(ApiModel):
    commit_hash: str
    size_on_disk: int
    refs: list[str]
    last_modified: int | float | None


class ModelRepo(ApiModel):
    repo_id: str
    repo_type: str
    size_on_disk: int
    nb_files: int
    last_accessed: int | float | None = Field(
        description="The newest access time (atime) of the repo's files - a "
        "fallback for last_job_use: copies and backups bump it, and a "
        "noatime or relatime disk may never move it."
    )
    last_modified: int | float | None
    revisions: list[ModelRevision]
    last_job_use: int | float | None = Field(
        description="Epoch seconds a dw job that named this repo last "
        "started (dw/model_use.py); null when no dw job has used it since "
        "tracking began - then last_accessed is the only date there is.",
    )


class ModelCache(ApiModel):
    cache_dir: str
    size_on_disk: int
    repos: list[ModelRepo]
    warnings: list[str]
    disk_free: int | None
    disk_total: int | None


class ModelDownload(ApiModel):
    id: str
    repo_id: str
    status: Literal["downloading", "completed", "cancelled", "failed"]
    downloaded: int
    total: int | None
    error: str | None
    started_at: int | float
    finished_at: int | float | None
    cancel_requested: bool = Field(
        default=False,
        description="A cancel was requested and the download has not yet "
        "stopped: it is stopping, not still pulling.",
    )
    kind: Literal["repo", "components", "file"] = Field(
        default=None,
        description="What is fetched: `repo` the whole repo (every file from "
        "POST /api/models/download, the diffusers file selection from the "
        "prefetch), `components` some subfolders, `file` one file.",
    )
    components: list[str] = sometimes("The subfolders a `components` download fetches.")
    filename: str = sometimes("The one file a `file` download fetches.")
    revision: str = sometimes(
        "The branch or commit fetched; absent means main. A commit writes no ref."
    )


class ModelDownloads(ApiModel):
    downloads: list[ModelDownload] = Field(description="Newest first.")


class ModelDeleted(ApiModel):
    repo_id: str
    deleted: bool
    freed: int = Field(description="Bytes freed.")


class DiskCacheEntry(ApiModel):
    id: str = Field(description="The entry's 64-hex key: its directory name.")
    bytes: int
    files: int
    unreadable: bool = Field(
        description="True when its entry.json is missing or unreadable; the "
        "fields below are then null, and it can still be deleted."
    )
    model: str | None
    subfolder: str | None
    component: str | None
    created: float | None = Field(description="Epoch seconds.")
    last_hit: float | None = Field(
        description="Epoch seconds of the last load that read it; null if none has."
    )


class DiskCacheInfo(ApiModel):
    name: str
    root: str
    enabled: bool
    bytes: int
    files: int
    last_used: float | None = Field(
        description="The newest file's mtime (epoch seconds); null when empty."
    )
    clearable: bool
    not_clearable_reason: str | None = None
    cost_of_clearing: str
    disk_free: int | None
    disk_total: int | None
    low_disk: bool | None = Field(
        default=None,
        description="For a cache with a free-space floor (quantized): the "
        "volume is under it, so new entries are not saved.",
    )
    entries: list[DiskCacheEntry] | None = Field(
        default=None, description="For a cache with entries (quantized)."
    )


class DiskCacheList(ApiModel):
    caches: list[DiskCacheInfo]


class DiskCacheCleared(ApiModel):
    name: str
    cleared: bool
    freed: int = Field(description="Bytes freed.")
    files: int


class DiskCacheEntryDeleted(ApiModel):
    name: str
    entry: str
    deleted: bool
    freed: int = Field(description="Bytes freed.")


class DiffusersInstall(ApiModel):
    version: str | None
    commit: str | None = Field(description="The git commit, for a git install.")


class DiffusersStatus(ApiModel):
    status: Literal["idle", "running", "succeeded", "failed"]
    error: str | None
    log: str | None
    started_at: int | float | None
    finished_at: int | float | None
    requested_commit: str | None
    revert: bool
    before: DiffusersInstall | None = Field(
        description="What was installed when the update started."
    )
    version: str | None
    commit: str | None


class DwUpdateState(ApiModel):
    version: str = Field(description="The installed dw version.")
    latest: str | None = Field(
        description="The newest release on PyPI; null when it could not be read."
    )
    newer: bool | None = Field(
        description="True when `latest` is a newer release than `version` (a "
        "PEP 440 compare); null when `latest` is null or either version can't "
        "be parsed.",
    )
    managed: bool = Field(
        description="True when a service manager restarts this server, which is "
        "what lets it update itself."
    )
    command: str = Field(
        description="The one-line install command for this OS: how an unmanaged "
        "copy updates."
    )
    status: Literal["idle", "running", "succeeded", "failed"]
    error: str | None
    log: str | None = Field(description="The last lines of the update's output.")
