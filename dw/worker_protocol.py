"""
The worker's wire protocol: one frozen dataclass per command and reply.

The queue carries their wire dicts (to_wire/from_wire), and parse_reply is
where a reply dict becomes a type. A request's reply echoes its request_id
(see WorkerManager.request). This module imports neither dw.worker nor
dw.worker_manager, so the parent reads the types without loading the worker.
"""

from dataclasses import dataclass, fields
from typing import Any, ClassVar, Dict, List, Optional, Tuple

# ------------------------------------------------------------------ protocol
# One frozen dataclass per command and reply; the queue carries their wire
# dicts (to_wire/from_wire), and parse_reply is where a reply dict becomes a
# type. A request's reply echoes its request_id (see WorkerManager.request).


@dataclass(frozen=True)
class _Message:
    """Wire mapping shared by every message: `TYPE` is the dict's "type",
    each field is a key, and a field named in `OPTIONAL` is left off the
    wire while it is None - the keys that were only ever sent when set."""

    TYPE: ClassVar[str] = ""
    OPTIONAL: ClassVar[Tuple[str, ...]] = ()

    def to_wire(self) -> Dict[str, Any]:
        wire = {"type": self.TYPE}
        for f in fields(self):
            value = getattr(self, f.name)
            if value is None and f.name in self.OPTIONAL:
                continue
            wire[f.name] = value
        return wire

    @classmethod
    def from_wire(cls, wire: Dict[str, Any]):
        return cls(**{f.name: wire.get(f.name) for f in fields(cls)})


# Commands, parent to worker


@dataclass(frozen=True)
class Execute(_Message):
    """Run the admitted snapshot (see _handle_execute)."""

    TYPE: ClassVar[str] = "execute"
    OPTIONAL: ClassVar[Tuple[str, ...]] = ("asset_dir", "preferences")
    definition: Dict[str, Any]
    file_spec: str
    source: str
    workflow_dir: Optional[str]
    output_dir: str
    arguments: Dict[str, Any]
    log_level: str
    asset_dir: Optional[str] = None
    # Admission's pinned 'preference:' resolutions, by pin key - the run
    # replays them rather than resolving again (dw/preferences.py)
    preferences: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class ProbeCache(_Message):
    """Execute's snapshot, asking which steps the step cache would serve."""

    TYPE: ClassVar[str] = "probe_cache"
    OPTIONAL: ClassVar[Tuple[str, ...]] = ("asset_dir", "log_level")
    request_id: str
    definition: Dict[str, Any]
    file_spec: str
    source: str
    output_dir: str
    arguments: Dict[str, Any]
    workflow_dir: Optional[str] = None
    asset_dir: Optional[str] = None
    log_level: Optional[str] = None


@dataclass(frozen=True)
class Cancel(_Message):
    TYPE: ClassVar[str] = "cancel"


@dataclass(frozen=True)
class Shutdown(_Message):
    TYPE: ClassVar[str] = "shutdown"


@dataclass(frozen=True)
class ClearMemory(_Message):
    TYPE: ClassVar[str] = "clear_memory"
    request_id: str


@dataclass(frozen=True)
class MemoryStatus(_Message):
    TYPE: ClassVar[str] = "memory_status"
    request_id: str


# Replies, worker to parent


@dataclass(frozen=True)
class WorkflowLoaded(_Message):
    TYPE: ClassVar[str] = "workflow_loaded"
    workflow_name: str


@dataclass(frozen=True)
class Output(_Message):
    TYPE: ClassVar[str] = "output"
    message: str


@dataclass(frozen=True)
class Progress(_Message):
    """A run event, whose keys sit beside "type" on the wire."""

    TYPE: ClassVar[str] = "progress"
    # An event's own "type" key - `cache_stats` carries the cache's (#886) -
    # would overwrite the message's and the parent would drop the event as an
    # UnknownReply, so it crosses the wire under this name instead
    EVENT_TYPE_KEY: ClassVar[str] = "event_type"
    event: Dict[str, Any]

    def to_wire(self) -> Dict[str, Any]:
        wire = {k: v for k, v in self.event.items() if k != "type"}
        if "type" in self.event:
            wire[self.EVENT_TYPE_KEY] = self.event["type"]
        wire["type"] = self.TYPE
        return wire

    @classmethod
    def from_wire(cls, wire: Dict[str, Any]):
        event = {k: v for k, v in wire.items() if k not in ("type", cls.EVENT_TYPE_KEY)}
        if cls.EVENT_TYPE_KEY in wire:
            event["type"] = wire[cls.EVENT_TYPE_KEY]
        return cls(event=event)


@dataclass(frozen=True)
class MemoryInfo(_Message):
    TYPE: ClassVar[str] = "memory_info"
    info: Dict[str, Any]


@dataclass(frozen=True)
class CommittedPeak(_Message):
    """A new high of the running job's committed host memory, sampled between
    the phase-boundary `memory_info` readings (#2235)."""

    TYPE: ClassVar[str] = "committed_peak"
    mb: float


@dataclass(frozen=True)
class Succeeded(_Message):
    TYPE: ClassVar[str] = "success"
    message: str
    run_count: int
    manifest: List[Dict[str, Any]]


@dataclass(frozen=True)
class Cancelled(_Message):
    TYPE: ClassVar[str] = "cancelled"
    message: str
    manifest: List[Dict[str, Any]]


@dataclass(frozen=True)
class Failed(_Message):
    """A run's failure, or a command the worker could not handle. It carries
    a request_id only when it answers a request, so the reader waiting on
    that id gets it rather than timing out."""

    TYPE: ClassVar[str] = "error"
    OPTIONAL: ClassVar[Tuple[str, ...]] = ("traceback", "manifest", "request_id")
    message: str
    traceback: Optional[str] = None
    manifest: Optional[List[Dict[str, Any]]] = None
    request_id: Optional[str] = None


@dataclass(frozen=True)
class WorkerCrashed(_Message):
    TYPE: ClassVar[str] = "worker_crashed"
    message: str
    traceback: str


@dataclass(frozen=True)
class MemoryStatusReply(_Message):
    TYPE: ClassVar[str] = "memory_status"
    request_id: Optional[str]
    info: Dict[str, Any]


@dataclass(frozen=True)
class MemoryCleared(_Message):
    TYPE: ClassVar[str] = "memory_cleared"
    request_id: Optional[str]
    info: Dict[str, Any]


@dataclass(frozen=True)
class ProbeCacheReply(_Message):
    TYPE: ClassVar[str] = "probe_cache"
    OPTIONAL: ClassVar[Tuple[str, ...]] = ("error",)
    request_id: Optional[str]
    cached: Optional[List[str]]
    error: Optional[str] = None


@dataclass(frozen=True)
class UnknownReply(_Message):
    """A reply dict whose type no class claims, kept whole."""

    message: Dict[str, Any]

    @property
    def type(self):
        return self.message.get("type")

    def to_wire(self) -> Dict[str, Any]:
        return dict(self.message)

    @classmethod
    def from_wire(cls, wire: Dict[str, Any]):
        return cls(message=dict(wire))


_REPLY_TYPES = {
    reply.TYPE: reply
    for reply in (
        WorkflowLoaded,
        Output,
        Progress,
        MemoryInfo,
        CommittedPeak,
        Succeeded,
        Cancelled,
        Failed,
        WorkerCrashed,
        MemoryStatusReply,
        MemoryCleared,
        ProbeCacheReply,
    )
}


def workflow_identity(source, file_spec, definition):
    """The workflow identity a worker caches by: the file_spec for a job
    from a path, the definition's id for an inline one. The worker keys its
    warm pipeline and step cache on it, and the server's card affinity
    routes by it, so both call this one rule (#462)."""
    if source == "path":
        return ("path", file_spec)
    return ("inline", (definition or {}).get("id"))


def parse_reply(wire: Dict[str, Any]):
    """The typed reply a worker message dict is - an UnknownReply for a type
    no class claims, never an exception."""
    reply_type = _REPLY_TYPES.get(wire.get("type"), UnknownReply)
    return reply_type.from_wire(wire)


_POISONED_CUDA_MARKERS = (
    "device-side assert",
    "CUDA_ERROR_ASSERT",
    "Sticky error detected",
    "illegal memory access",
)


def poisons_cuda_context(*texts) -> bool:
    """True when a failure's text shows a CUDA error that no later call in
    this process can recover from."""
    return any(
        marker in (text or "") for text in texts for marker in _POISONED_CUDA_MARKERS
    )
