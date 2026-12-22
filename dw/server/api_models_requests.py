"""Response and request-body models for the requests ledger routes
(`routes/requests.py`): `LedgerAccepted` through `NoteDeleted`. Moved out of
`api_models_library.py` unchanged; `api_models.py` re-exports them, so the UI
response contract and the OpenAPI document are the same. The library, asset and
gallery models stay in `api_models_library.py`."""

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from .api_models_base import ApiModel, JobStatus, OutputKind, sometimes
from ..ledger import MAX_CLOSE_REASON_LENGTH, MAX_WHY_LENGTH
from ..ledger_items import MAX_TITLE_LENGTH


class LedgerAccepted(ApiModel):
    job: str
    run_id: str | None


class LedgerNoteRef(ApiModel):
    """What a note is about: one item, planned or rendered, and maybe one of
    its linked jobs and one of that job's files."""

    item: str = Field(description="The item key.")
    job: str = sometimes("A job linked to the item.")
    output: str = sometimes(
        "One file of the job's manifest, relative to the workspace's outputs."
    )
    kind: OutputKind = sometimes("The file's kind, set by the server.")
    attempt: int | None = sometimes(
        "On a read, when the ref names a job: the job's 1-based place among "
        "the item's attempts; null when the job is no longer linked to it."
    )
    gone: bool = sometimes(
        "On a read: true when the item is dropped or out of the plan, or the "
        "job is no longer linked or its run is gone."
    )


class LedgerNote(ApiModel):
    """One note the user wrote for the agent; only request-notes routes write one."""

    id: str = Field(description="Unique within the request; never reused.")
    text: str
    created: str = Field(description="When the note was first saved.")
    at: str = Field(description="When its text last changed.")
    refs: list[LedgerNoteRef] = sometimes(
        "The items, takes or files the note is about."
    )


class LedgerOutput(ApiModel):
    """The one file that stands for a job: what a list shows as its proof."""

    name: str = Field(
        description="The file as the job's manifest and the gallery name it, "
        "relative to the workspace's outputs: `/api/gallery/{name}/thumbnail`."
    )
    kind: OutputKind = Field(description="A thumbnail exists for image and video.")


class LedgerAttempt(ApiModel):
    job: str
    status: JobStatus
    note: str = sometimes("The job's note.")
    reason: str = sometimes(
        "Only with reasons=true: why a failed or cancelled job ended, "
        "the first line of its error."
    )
    minutes: int | float | None = Field(
        description="Run time; null until the job has started."
    )
    output: LedgerOutput | None = Field(
        description="The job's first final image or video, else its first "
        "sound or text; null when it wrote none or its run is gone."
    )


class LedgerResult(ApiModel):
    job: str
    run_id: str | None
    output: LedgerOutput | None


class LedgerReview(ApiModel):
    until: str = Field(description="The deadline of the hold, an ISO time in UTC.")
    state: Literal["holding", "redirected", "due"] = Field(
        description="redirected when a note was left after the hold was set, "
        "else due once the deadline has passed, else holding."
    )
    seconds_left: int = Field(
        description="Whole seconds to the deadline at read time, 0 once passed."
    )


class LedgerAcceptedBasis(ApiModel):
    at: str = Field(description="When the acceptance was recorded, an ISO time.")
    prompts: dict[str, str] = sometimes(
        "The sha256 of each referenced prompt's text when the acceptance was "
        "recorded: it holds until that text changes again."
    )


class LedgerItem(ApiModel):
    key: str
    title: str
    depends_on: list[str]
    estimate_minutes: int | float | None
    workflow: str | None
    arguments: dict[str, Any]
    dropped: bool
    accepted: LedgerAccepted | None
    notes: list[LedgerNote] = Field(description="The user's notes on the item.")
    status: Literal[
        "dropped", "done", "revised", "running", "queued", "failed", "planned"
    ] = Field(
        description="Derived from the item's linked jobs, first that holds: dropped, "
        "done (a result exists) - or revised when its workflow or arguments changed "
        "after every succeeded take and no take was accepted since - running, "
        "queued, failed (every linked job failed or was cancelled), planned."
    )
    revised_because: list[str] = sometimes(
        "What moved on a revised item: `workflow`, `arguments`, `prompt:<name>` (a "
        "referenced prompt's text changed). Absent unless the item is revised."
    )
    changed_at: str | None = Field(
        description="When the item was created or its workflow or arguments last "
        "changed, stamped by the server; null on an item stored before the stamp."
    )
    accepted_basis: "LedgerAcceptedBasis | None" = Field(
        description="When a take was last accepted while the item read "
        "revised, stamped by the server; the item reads done until its plan "
        "changes again. Null when none was."
    )
    ready: bool = Field(
        description="A job could be queued for it now: planned or revised, "
        "with a stored workflow and every dependency done, in an open request."
    )
    attempts: list["LedgerAttempt"] = Field(
        description="Every linked job, oldest first."
    )
    result: "LedgerResult | None" = Field(
        description="The accepted job's run, else the latest succeeded job's "
        "run whose directory still exists; null when neither."
    )
    accepted_missing: bool = sometimes(
        "True when an accepted job's run directory is gone; `result` then "
        "falls back to the latest succeeded attempt."
    )
    spent_minutes: int | float = Field(
        description="Minutes the item's linked jobs ran, summed."
    )
    review_until: str | None = Field(
        description="When the user's review of the item ends, an ISO time in "
        "UTC; null when it is not held."
    )
    review_set_at: str | None = Field(
        description="When the current deadline was set, stamped by the server; "
        "null when it is not held."
    )
    review: LedgerReview = sometimes(
        "The hold as read now; absent unless the item is planned or revised, its request "
        "open and a deadline set."
    )


class LedgerHistoryEntry(ApiModel):
    revision: int
    at: str
    by: Literal["agent", "user"]
    why: str
    goal: str | None = sometimes("The goal, when this revision changed it.")
    state: Literal["open", "done", "abandoned"] = sometimes(
        "The state, when this revision set or changed it: who closed or "
        "reopened the request, when and why."
    )
    close: Literal[
        "close_proposed", "close_withdrawn", "close_declined", "close_accepted"
    ] = sometimes("What this revision did to the close proposal.")
    changed: dict[
        str,
        list[
            Literal[
                "added",
                "dropped",
                "restored",
                "renamed",
                "workflow",
                "arguments",
                "depends_on",
            ]
        ],
    ] = sometimes(
        "What this revision changed, by item key. Kept on the newest few "
        "revisions that changed an item."
    )


class LedgerCloseProposal(ApiModel):
    state: Literal["done", "abandoned"] = Field(
        description="The state the agent proposes closing to."
    )
    reason: str
    by: Literal["agent"]
    at: str
    revision: int = Field(description="The revision that proposed it.")
    outcome: Literal["pending", "accepted", "declined"] = Field(
        description="pending until the user closes the request (accepted) or "
        "keeps it open (declined)."
    )
    decided_at: str = sometimes("When the user accepted or declined it.")
    note: str = sometimes("The user's note on a decline.")


class LedgerRequest(ApiModel):
    id: str
    title: str
    state: Literal["open", "done", "abandoned"]
    revision: int
    prompt: str | None = Field(description="The ask that started it; write-once.")
    goal: str
    notes: list[LedgerNote] = Field(
        description="The user's notes on the whole request."
    )
    next_note: int = Field(description="The number of the next note id.")
    agent_wrote_at: str | None = Field(
        description="When the agent last wrote the plan; null when it never has."
    )
    close_proposal: LedgerCloseProposal = sometimes(
        "The agent's latest proposal to close the request, and the user's "
        "answer; only the user closes."
    )
    items: list[LedgerItem]
    history: list[LedgerHistoryEntry]
    spent_minutes: int | float = Field(description="Minutes every linked job ran.")
    remaining_minutes: int | float = Field(
        description="Estimates of the items not done and not dropped."
    )
    warnings: list[str] | None = Field(
        default=None,
        description="On a write only: what it did not do, e.g. an `accepted` "
        "sent with a plan edit, which is not recorded.",
    )


class LedgerSummary(ApiModel):
    id: str
    title: str
    state: Literal["open", "done", "abandoned"]
    revision: int
    items: int
    status_counts: dict[str, int]
    ready: int = Field(description="Items a job could be queued for now.")
    cover: list[LedgerOutput] = Field(
        description="Up to three outputs of the latest results, newest first."
    )
    spent_minutes: int | float
    remaining_minutes: int | float
    updated_at: str | None
    close_proposed: bool = sometimes(
        "Only while the agent's proposal to close the request waits on the user."
    )
    needs: dict[str, int] = sometimes(
        "Only with needs=true: how many items want the user, by reason - held, ready, "
        "failed (can run again), revised, choose, accepted_missing - and notes_waiting."
    )


class LedgerList(ApiModel):
    workspace: str
    requests: list[LedgerSummary]
    unreadable: str = sometimes(
        "Why requests.json could not be read, when it is there but is not a "
        "ledger; `requests` is then empty and every write is 409 "
        "`ledger_unreadable` until the file is fixed or removed."
    )


class OpenRequestSummary(LedgerSummary):
    workspace: str = Field(description="The workspace the request is in.")


class OpenRequestList(ApiModel):
    requests: list[OpenRequestSummary] = Field(
        description="Every workspace's open requests, newest change first."
    )
    unreadable: dict[str, str] = sometimes(
        "Workspace name -> why its requests.json could not be read; its "
        "requests are left out."
    )


class LedgerDeleted(ApiModel):
    id: str
    workspace: str
    deleted: bool
    revision: int = Field(description="The revision that was deleted.")
    linked_jobs: int = Field(
        description="Jobs linked to it; each keeps its row, link and files."
    )


class CloseProposalWrite(BaseModel):
    """The agent's proposal to close a request; the user accepts or declines it."""

    model_config = ConfigDict(extra="forbid")

    state: Literal["done", "abandoned"]
    reason: str = Field(description=f"One line, at most {MAX_CLOSE_REASON_LENGTH}")


class CloseDecline(BaseModel):
    """The user's decline of a pending close proposal."""

    model_config = ConfigDict(extra="forbid")

    outcome: Literal["declined"]
    note: str | None = Field(
        default=None,
        description=f"Optional; one line, at most {MAX_CLOSE_REASON_LENGTH}",
    )


def _close_form(value):
    """Which form a `close_proposal` body is checked as: the user's decline
    when it says `outcome`, else the agent's proposal. Checked as one form,
    a bad body is told what that form wants - not both forms' errors."""
    if isinstance(value, CloseDecline) or (
        isinstance(value, dict) and "outcome" in value
    ):
        return "decline"
    return "propose"


CLOSE_FORMS = {
    "propose": "the agent proposes a close as {state: done|abandoned, reason} "
    "(set_request's propose_close)",
    "decline": 'the user declines a close proposal as {outcome: "declined", note}',
}

CloseProposalBody = Annotated[
    Annotated[CloseProposalWrite, Tag("propose")]
    | Annotated[CloseDecline, Tag("decline")],
    Discriminator(_close_form),
]


class RequestWrite(BaseModel):
    """One request's whole plan (`items`, with `title` and `goal`), or new
    items added to it (`item`, one or a list, with only `revision` and `why`)."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(
        default=None,
        description=f"One line, at most {MAX_TITLE_LENGTH}; a whole-plan write needs it",
    )
    goal: str | None = Field(
        default=None, description="What done looks like; a whole-plan write needs it"
    )
    items: list[dict[str, Any]] | None = Field(
        default=None,
        description="The ordered plan; each item is key, title, depends_on, "
        "estimate_minutes, workflow, arguments, accepted, review_until (an ISO "
        "time with a UTC offset, 60 seconds to 24 hours ahead, holding the item "
        "for the user's review; null clears it); an item's `notes` "
        "are ignored (the request-notes routes write them)",
    )
    item: dict[str, Any] | list[dict[str, Any]] | None = Field(
        default=None,
        description="Instead of items: one new item, or a list of them, appended "
        "last in order at one revision, every stored item kept as stored. Sent "
        "with revision and why only; all or nothing: a key already stored, live "
        "or dropped, is 422 `item_exists`, a key twice in the list 422 "
        "`duplicate_item`; a missing request is 404 `unknown_request` (never "
        "created)",
    )
    revision: int = Field(description="The revision read, or 0 to create")
    why: str = Field(description=f"One line, at most {MAX_WHY_LENGTH}")
    prompt: str | None = Field(default=None, description="Create only")
    state: Literal["open", "done", "abandoned"] | None = None
    purge: list[str] | None = Field(
        default=None,
        description="Keys of stored items this plan leaves out, removed for "
        "good instead of kept as dropped; their jobs keep their link and files",
    )
    close_proposal: CloseProposalBody | None = Field(
        default=None,
        description="Only the user closes a request. The agent proposes a "
        "close with {state, reason}, or withdraws one pending with null; the "
        'user declines one pending with {outcome: "declined", note} (422 '
        "`no_close_proposal` when none is), and a user's state done or "
        "abandoned accepts it. Left out, the stored proposal is kept",
    )
    by: Literal["agent", "user"] = Field(
        default="user", description="Who wrote this revision; the UI is the user"
    )

    @model_validator(mode="after")
    def _one_write_form(self):
        """Exactly one of `items` (with `title` and `goal`) and `item` (with
        only `revision` and `why`)."""
        sent = self.model_fields_set
        if ("items" in sent) == ("item" in sent):
            raise ValueError(
                "send items (the whole plan) or item (new items to add), "
                "not both and not neither"
            )
        if "item" in sent:
            extra = sent - {"item", "revision", "why", "by"}
            if extra:
                raise ValueError(
                    f"an add sends only item, revision and why, not "
                    f"{sorted(extra)} - change the rest with a whole-plan write"
                )
        elif self.title is None or self.goal is None:
            raise ValueError("a whole-plan write (items) needs title and goal")
        return self

    @field_validator("close_proposal", mode="wrap")
    @classmethod
    def _one_close_form(cls, value, handler):
        """A malformed `close_proposal` is one 422 at `close_proposal`
        saying which form it was read as and each field at fault."""
        try:
            return handler(value)
        except ValidationError as e:
            faults = []
            for error in e.errors():
                path = [str(p) for p in error["loc"] if p not in CLOSE_FORMS]
                faults.append(f"{'.'.join(path) or 'value'}: {error['msg']}")
            text = f"{CLOSE_FORMS[_close_form(value)]} - {'; '.join(faults)}"
            raise PydanticCustomError("close_proposal", "{text}", {"text": text})


class NoteRefWrite(BaseModel):
    """One reference of a new note. `kind` is the server's to set."""

    model_config = ConfigDict(extra="forbid")

    item: str | None = Field(
        default=None,
        description="The item key; left out on an item's note, that item. "
        "Alone, it names a planned shot that may have no job yet",
    )
    job: str | None = Field(default=None, description="A job linked to that item")
    output: str | None = Field(
        default=None,
        description="One file of that finished job's manifest, as the gallery "
        "names it (relative to the workspace's outputs); left out, the note "
        "is about the take as a whole",
    )


class NoteAdd(BaseModel):
    """One new note for the agent, from the user."""

    model_config = ConfigDict(extra="forbid")

    request: str = Field(description="The request id")
    item: str | None = Field(
        default=None, description="The item key; left out, the request's own notes"
    )
    text: str = Field(description="The note, at most 4,000 characters")
    refs: list[NoteRefWrite] | None = Field(
        default=None,
        description="The items, takes or files the note is about, at most 16; "
        "an item's note references only that item",
    )


class NoteEdit(BaseModel):
    """A note's new text. Its references never change."""

    model_config = ConfigDict(extra="forbid")

    request: str = Field(description="The request id")
    note: str = Field(description="The note id")
    text: str = Field(description="The note, at most 4,000 characters")


class NoteWritten(ApiModel):
    note: LedgerNote
    revision: int = Field(description="The request's revision after the write.")


class NotesChannelState(ApiModel):
    listening: bool = Field(
        description="True while a notes channel polled this workspace's "
        "request list in the last 30 seconds."
    )
    last_seen: str | None = Field(
        description="ISO UTC time of the last such poll, null if none since "
        "the server started."
    )


class ChangeCounts(ApiModel):
    """One counter per kind of data a page lists; each only grows."""

    requests: int = Field(description="Request ledger writes: requests and notes.")
    prompts: int = Field(description="Prompt library saves and deletes.")
    workflows: int = Field(description="Workflow saves, patches and deletes.")
    assets: int = Field(description="Asset uploads, keeps, deletes and notes.")
    gallery: int = Field(
        description="Outputs landing from a finished job, and star, note or "
        "delete of an output."
    )
    jobs: int = Field(
        description="Job queue, start, finish, cancel and move, and a run deleted."
    )
    models: int = Field(
        description="Model downloads, cancels and deletes, cache clears, and "
        "a diffusers update. Server-wide."
    )
    loras: int = Field(description="LoRA catalog saves and deletes. Server-wide.")


class WorkspaceChanges(ApiModel):
    epoch: str = Field(
        description="Random id of this workspace's counters: new on a server "
        "restart and when the workspace is created again. A different epoch "
        "means everything changed."
    )
    workspaces: int = Field(
        description="Server-wide counter of workspace create, delete and note writes."
    )
    kinds: ChangeCounts = Field(description="This workspace's counters, by kind.")


class NoteDeleted(ApiModel):
    revision: int = Field(description="The request's revision after the write.")
