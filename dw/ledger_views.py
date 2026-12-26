"""The requests ledger's views: a stored request as read, with what its
linked jobs derive.

Pure functions over the stored request and the job dicts the caller hands
over (`{job, item, status, run_id, run_dir, run_exists, note, created_at,
started_at, finished_at, workflow, arguments, output, prompt_digests}`)
and, for rule 2, a `prompts` callable (`name -> sha256 of that prompt's
text now`, or None when it no longer resolves: `dw.prompts.PromptDigests`);
nothing here reads the job store.
The read side of the file is here too (`read_requests`, which a write
starts from, and `unreadable`). An item's `status`, `ready`, `attempts`, `result` and
`spent_minutes` (and a revised item's `revised_because`), a request's `spent_minutes` and `remaining_minutes`, a list
row's `cover`, and each note reference's `attempt` and `gone` are derived
here at read time and never stored. `dw/ledger.py` owns the file, the
writes and their rules, and answers these views as `ledger.request_view`
and `ledger.summary_view`.
"""

import json
import os
from datetime import datetime, timezone

from . import references
from .workspace import REQUESTS_FILE_NAME

# The list's `cover`: this many result outputs, found among at most
# COVER_SCAN of a request's latest results - the bound on what one row of a
# polled list may read
COVER_SIZE = 3
COVER_SCAN = 8


def _minutes(job):
    """How long a linked job ran, in minutes to two places, or None when it
    has not both started and finished."""
    started, finished = job.get("started_at"), job.get("finished_at")
    if started is None or finished is None:
        return None
    return round(max(finished - started, 0) / 60, 2)


def _epoch(text):
    """A stored ISO time as epoch seconds, or None when it is not one."""
    moment = _moment(text)
    return moment.timestamp() if moment is not None else None


def _current(item, job):
    """Rule 1: whether succeeded take `job` is current for `item`'s plan:
    the plan has not changed since the take was created (`changed_at` not
    later than its `created_at`), or the item's `workflow` and `arguments`
    equal the take's as submitted (`_same_workflow`)."""
    changed = _epoch(item.get("changed_at"))
    created = job.get("created_at")
    if changed is None or (created is not None and changed <= created):
        return True
    return _same_workflow(item, job) and (item.get("arguments") or {}) == (
        job.get("arguments") or {}
    )


def _same_workflow(item, job):
    """Whether the item names the workflow the take ran from. A take with no
    recorded catalog name (an inline definition, an older row) is not
    counted as a difference: no claim without evidence."""
    return job.get("workflow") is None or item.get("workflow") == job.get("workflow")


def _accepted_since(item):
    """Whether an acceptance was recorded at or after the plan's last
    change (`accepted_basis.at` >= `changed_at`)."""
    basis = item.get("accepted_basis")
    at = _epoch(basis.get("at")) if isinstance(basis, dict) else None
    changed = _epoch(item.get("changed_at"))
    return at is not None and changed is not None and at >= changed


def prompt_names(arguments):
    """The prompt names the `prompt:` references in `arguments` name,
    wherever they sit (a nested dict or list too), first-seen order - each
    as the run manifest records it (`ref_name(...).strip()`, dw/realize.py)."""
    names = []

    def walk(value):
        if isinstance(value, str):
            name = references.ref_name(references.PROMPT, value)
            if name is not None and name.strip() not in names:
                names.append(name.strip())
        elif isinstance(value, dict):
            for inner in value.values():
                walk(inner)
        elif isinstance(value, list):
            for inner in value:
                walk(inner)

    walk(arguments or {})
    return names


def current_prompts(item, prompts):
    """`{name: digest}` for each prompt the item's current arguments
    reference that still resolves (`prompts(name)` not None). Empty with no
    `prompts` callable, so a caller that hands none gets rule 1 alone."""
    if prompts is None:
        return {}
    found = {}
    for name in prompt_names(item.get("arguments")):
        digest = prompts(name)
        if digest is not None:
            found[name] = digest
    return found


def _recorded_digests(job):
    digests = job.get("prompt_digests")
    if callable(digests):
        digests = digests()
    return digests if isinstance(digests, dict) else {}


def _moved_prompts(item, job, now):
    """Rule 2: the names in `now` (the item's current prompt digests) whose
    text differs from what take `job` ran with. For the accepted take, the
    acceptance basis's digest for a name wins when it holds one (a re-accept
    takes the text as it stood then); every other take is judged by its own
    recorded digests, so a newer take run on the current text is current
    even while an older one is accepted. A name with no recorded digest (a
    take from before digests were recorded) counts as equal, and a prompt
    that no longer resolves is not in `now`: no claim without evidence."""
    if not now:
        return []
    accepted = {}
    chosen = item.get("accepted")
    if isinstance(chosen, dict) and chosen.get("job") == job.get("job"):
        basis = item.get("accepted_basis")
        prompts = basis.get("prompts") if isinstance(basis, dict) else None
        accepted = prompts if isinstance(prompts, dict) else {}
    recorded = _recorded_digests(job)
    moved = []
    for name, digest in now.items():
        was = accepted.get(name, recorded.get(name))
        if isinstance(was, str) and was != digest:
            moved.append(name)
    return moved


def _take_current(item, job, now):
    """Whether take `job` is current: its plan holds (rule 1, or an
    acceptance recorded since the plan last changed) and no prompt it
    references has new text (rule 2)."""
    plan = _accepted_since(item) or _current(item, job)
    return plan and not _moved_prompts(item, job, now)


def is_revised(item, jobs, prompts=None):
    """Whether an item with a succeeded take reads `revised`: no succeeded
    take is current (`_take_current`) - its plan changed after every one and
    no acceptance was recorded since (rule 1), or a prompt its arguments
    reference has text other than the take ran with (rule 2; `prompts` the
    `name -> digest` callable, None for rule 1 alone). An item with no
    `changed_at` (stored before the stamp) is revised by rule 2 only."""
    takes = [job for job in jobs if job.get("status") == "succeeded"]
    if not takes:
        return False
    now = current_prompts(item, prompts)
    return not any(_take_current(item, job, now) for job in takes)


def revised_because(item, jobs, result=None, prompts=None):
    """What moved on a revised item, as a list (`["arguments"]`,
    `["workflow", "arguments"]`, `["prompt:p"]`, `["arguments", "prompt:p"]`):
    the fields that differ from its result take, else from its latest
    succeeded take, then each prompt whose text moved (`_moved_prompts`)."""
    take = result
    if take is None:
        takes = [job for job in jobs if job.get("status") == "succeeded"]
        take = takes[-1] if takes else {}
    plan_held = _accepted_since(item) or _current(item, take)
    because = []
    if not plan_held and not _same_workflow(item, take):
        because.append("workflow")
    if not plan_held and (item.get("arguments") or {}) != (take.get("arguments") or {}):
        because.append("arguments")
    because += [
        references.make_ref(references.PROMPT, name)
        for name in _moved_prompts(item, take, current_prompts(item, prompts))
    ]
    # changed_at moved past every take but nothing differs from this one:
    # another take carried the difference; the plan itself is what moved
    return because or ["arguments"]


def _item_status(item, jobs, prompts=None):
    """An item's status, derived from the jobs linked to it: dropped; done
    (any succeeded), or revised when its plan changed after every succeeded
    take (`is_revised`); running; queued; failed (every linked job failed
    or was cancelled); planned (none)."""
    if item.get("dropped"):
        return "dropped"
    statuses = {job.get("status") for job in jobs}
    if "succeeded" in statuses:
        return "revised" if is_revised(item, jobs, prompts) else "done"
    if "running" in statuses:
        return "running"
    if "queued" in statuses:
        return "queued"
    if statuses:
        return "failed"
    return "planned"


def _output(job):
    """A linked job's proof - `{name, kind}` of the one output that stands
    for it, or None - while its run directory exists. The caller derives
    it; one handed over as a callable is read only here, so a view pays
    only for the proofs it shows."""
    output = job.get("output") if job.get("run_exists") else None
    return output() if callable(output) else output


def _result(item, jobs):
    """`(job, accepted_missing)`: the accepted job when it is set and its
    run still exists, else the latest-finished succeeded job whose run
    exists, else None."""
    accepted = item.get("accepted")
    missing = False
    if accepted:
        for job in jobs:
            if job.get("job") == accepted.get("job") and job.get("run_exists"):
                return job, False
        missing = True
    kept = [
        job
        for job in jobs
        if job.get("status") == "succeeded" and job.get("run_exists")
    ]
    if not kept:
        return None, missing
    return max(kept, key=lambda job: job.get("finished_at") or 0), missing


def _ready(request, grouped, prompts=None):
    """The keys of the items a job could be queued for now: planned or
    revised, with a stored workflow and every dependency done, in an open
    request."""
    if request.get("state") != "open":
        return set()
    items = request.get("items", [])
    status = {
        i.get("key"): _item_status(i, grouped.get(i.get("key"), []), prompts)
        for i in items
    }
    return {
        i.get("key")
        for i in items
        if status[i.get("key")] in ("planned", "revised")
        and i.get("workflow")
        and all(status.get(dep) == "done" for dep in i.get("depends_on") or [])
    }


def _cover(request, grouped):
    """Up to COVER_SIZE outputs of the latest results, newest first, reading
    at most COVER_SCAN proofs."""
    results = []
    for item in request.get("items", []):
        job, _ = _result(item, grouped.get(item.get("key"), []))
        if job is not None and not item.get("dropped"):
            results.append(job)
    results.sort(key=lambda job: job.get("finished_at") or 0, reverse=True)
    cover = []
    for job in results[:COVER_SCAN]:
        output = _output(job)
        if output and output not in cover:
            cover.append(output)
        if len(cover) == COVER_SIZE:
            break
    return cover


def _jobs_by_item(jobs):
    grouped = {}
    for job in jobs:
        grouped.setdefault(job.get("item"), []).append(job)
    for group in grouped.values():
        group.sort(key=lambda job: job.get("created_at") or 0)
    return grouped


def _positions(jobs):
    """Each linked job's `(item, attempt, held)`: its item, its 1-based
    place among `jobs` (the attempts of one item, oldest first), and whether
    what it made still stands - its run exists, or it is queued or running
    and has opened no run yet."""
    return {
        job.get("job"): (job.get("item"), place, _held(job))
        for place, job in enumerate(jobs, 1)
    }


def _held(job):
    if job.get("run_exists"):
        return True
    return not job.get("run_dir") and job.get("status") in ("queued", "running")


def _read_ref(ref, positions, live):
    """One stored reference as read: `attempt` when it names a job (the
    job's 1-based place among its item's attempts, null when the job is no
    longer linked to that item), and `gone: True` when its item is not in
    `live` (dropped or out of the plan), or its job is unlinked, or its run
    is gone (a job that opened a run since removed, or ended with none)."""
    gone = ref.get("item") not in live
    out = dict(ref)
    if "job" in ref:
        item, attempt, held = positions.get(ref["job"], (None, None, False))
        if item != ref.get("item"):
            attempt, held = None, False
        out["attempt"] = attempt
        gone = gone or not held
    if gone:
        out["gone"] = True
    return out


def _noted(notes, positions, live):
    """The notes as read, each reference in a note's `refs` enriched by
    `_read_ref`. `live` is the keys of the items in the plan and not
    dropped. The stored notes are not changed."""
    out = []
    for note in notes or []:
        if note.get("refs"):
            refs = [_read_ref(ref, positions, live) for ref in note["refs"]]
            note = {**note, "refs": refs}
        out.append(note)
    return out


def _live_keys(items):
    return {item.get("key") for item in items if not item.get("dropped")}


def item_changes(before, after):
    """`{key: [what]}` for the items one write changed, so the web UI can name
    each change's writer. planDiff.ts copies this rule; both are held to
    tests/fixtures/plan_change_cases.json."""
    was = {item.get("key"): item for item in before}
    now = {item["key"]: item for item in after}
    changes = {}
    for key, item in now.items():
        old = was.get(key)
        if old is None:
            what = [] if item.get("dropped") else ["added"]
        else:
            what = [
                name
                for field, name, empty in _COMPARED
                if _typed(old.get(field) or empty) != _typed(item.get(field) or empty)
            ]
            if bool(old.get("dropped")) != bool(item.get("dropped")):
                what.append("dropped" if item.get("dropped") else "restored")
        if what:
            changes[key] = what
    for key, old in was.items():
        if key not in now and not old.get("dropped"):
            changes[key] = ["dropped"]
    return changes


def _typed(value):
    """`value` for comparing as JSON would: `true` is not `1`, which Python's
    `==` says it is. Arguments hold scalars only."""
    if isinstance(value, dict):
        return {k: (isinstance(v, bool), v) for k, v in value.items()}
    return value


_COMPARED = (
    ("title", "renamed", ""),
    ("workflow", "workflow", None),
    ("arguments", "arguments", {}),
    ("depends_on", "depends_on", []),
)


def _moment(text):
    """A stored time as an aware datetime, or None when it is not one."""
    try:
        moment = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None
    return moment if moment.utcoffset() is not None else None


def _review(item, notes, now):
    """The hold on a planned or revised item of an open request, `{until, state,
    seconds_left}`: `redirected` when a note (the item's or the request's,
    in `notes`) is at or after the moment the hold was set (any note, when
    the stamp is missing or unreadable), else `due` once
    `now` reaches the deadline, else `holding`. None when the item has no
    readable hold. `seconds_left` is whole and never negative."""
    until = _moment(item.get("review_until"))
    if until is None:
        return None
    set_at = _moment(item.get("review_set_at"))
    now = now or datetime.now(timezone.utc)
    left = max(int((until - now).total_seconds()), 0)
    if any(
        set_at is None or ((at := _moment(note.get("at"))) is not None and at >= set_at)
        for note in notes
    ):
        state = "redirected"
    else:
        state = "due" if now >= until else "holding"
    return {"until": item["review_until"], "state": state, "seconds_left": left}


def _hold_used(item, jobs):
    """Whether the item's hold was spent: one of its `jobs` was created at or
    after the hold was set, so a later revision was never offered under it
    (#2130). A new `review_until` restamps and holds again."""
    set_at = _epoch(item.get("review_set_at"))
    return set_at is not None and any(
        job.get("created_at") is not None and job["created_at"] >= set_at
        for job in jobs
    )


def _hold(item, jobs, status, request_notes, state, now):
    """`_review` of a planned or revised item of an open request whose hold
    no job has used (`_hold_used`), else None."""
    if status not in ("planned", "revised") or state != "open":
        return None
    if _hold_used(item, jobs):
        return None
    return _review(item, [*(item.get("notes") or []), *request_notes], now)


def item_view(
    item, jobs, ready=False, request_notes=(), state="open", now=None, prompts=None
):
    """One item as read, with what its linked `jobs` derive: `status`,
    `ready`, `attempts` (every linked job, oldest first, as `{job, status,
    note, minutes, output}` - `note` only when set, `minutes` null until it
    has run, `output` its proof or null), `result` (`{job, run_id,
    output}`), `accepted_missing` (only when true), `spent_minutes` and
    `revised_because` (only on a revised item: `revised_because`) and
    `review` (only on a planned or revised item of an open request with an unused
    hold: see `_hold`; `request_notes` are the request's own notes, `state` its
    state, `now` the aware time to read it at; `prompts` the `name ->
    digest` callable rule 2 reads, None for rule 1 alone)."""
    attempts = [
        {
            "job": job.get("job"),
            "status": job.get("status"),
            **({"note": job["note"]} if job.get("note") else {}),
            **({"reason": job["reason"]} if job.get("reason") else {}),
            "minutes": _minutes(job),
            "output": _output(job),
        }
        for job in jobs
    ]
    chosen, missing = _result(item, jobs)
    result = chosen and {
        "job": chosen["job"],
        "run_id": chosen.get("run_id"),
        "output": attempts[jobs.index(chosen)]["output"],
    }
    status = _item_status(item, jobs, prompts)
    review = _hold(item, jobs, status, request_notes, state, now)
    because = (
        revised_because(item, jobs, chosen if chosen in jobs else None, prompts)
        if status == "revised"
        else None
    )
    return {
        **item,
        **{
            field: item.get(field) if isinstance(item.get(field), str) else None
            for field in ("review_until", "review_set_at")
        },
        "notes": _noted(item.get("notes"), _positions(jobs), _live_keys([item])),
        "changed_at": item.get("changed_at")
        if isinstance(item.get("changed_at"), str)
        else None,
        "accepted_basis": item.get("accepted_basis")
        if isinstance(item.get("accepted_basis"), dict)
        else None,
        "status": status,
        **({"revised_because": because} if because else {}),
        "ready": ready,
        "attempts": attempts,
        "result": result,
        **({"accepted_missing": True} if missing else {}),
        "spent_minutes": _spent(jobs),
        **({"review": review} if review else {}),
    }


def _spent(jobs):
    return round(sum(_minutes(job) or 0 for job in jobs), 2)


def _remaining(request, grouped, prompts=None):
    """What is left to do: the estimates of the items not done and not
    dropped (a revised item counts again)."""
    total = 0
    for item in request.get("items", []):
        status = _item_status(item, grouped.get(item.get("key"), []), prompts)
        if status in ("done", "dropped"):
            continue
        total += item.get("estimate_minutes") or 0
    return round(total, 2)


def _opened(request):
    """When this instance of a request was created, as epoch seconds: the
    stored `created`, else the first history entry's time (a file from
    before `created`, to the second), else None."""
    created = request.get("created")
    if isinstance(created, (int, float)) and not isinstance(created, bool):
        return created
    history = request.get("history") or []
    return _epoch(history[0].get("at")) if history else None


def takes(request, jobs):
    """The `jobs` linked to a request's id that are takes of this instance
    of it: those created since it was. A job is linked by id alone, and
    only to a request that exists, so an older one belongs to a deleted
    request that had the id (#1761). `request` is the stored one; None (no
    such request) keeps every job, as does a time either side lacks."""
    since = _opened(request) if request else None
    if since is None:
        return list(jobs)
    return [
        job
        for job in jobs
        if job.get("created_at") is None or job["created_at"] >= since
    ]


def request_view(request, jobs=(), now=None, prompts=None):
    """A stored request as read: every item with its derived fields
    (`item_view`) and the request's `spent_minutes` and `remaining_minutes`.
    `jobs` are the linked jobs (`{job, item, status, run_id, run_dir,
    run_exists, note, created_at, started_at, finished_at, output}`). `now`
    is an aware datetime to read the review holds at, the current time when
    omitted. `prompts` is the `name -> digest` callable rule 2 reads (None:
    rule 1 alone); wrap it in one memo per view (`dw.prompts.PromptDigests`)."""
    jobs = takes(request, jobs)
    grouped = _jobs_by_item(jobs)
    ready = _ready(request, grouped, prompts)
    positions = {}
    for key, group in grouped.items():
        if key is not None:
            positions.update(_positions(group))
    view = {
        **request,
        "notes": _noted(
            request.get("notes"), positions, _live_keys(request.get("items", []))
        ),
        "agent_wrote_at": request.get("agent_wrote_at"),
    }
    view.pop("created", None)  # `takes` reads it; no part of the view
    now = now or datetime.now(timezone.utc)
    view["items"] = [
        item_view(
            item,
            grouped.get(item.get("key"), []),
            item.get("key") in ready,
            request.get("notes") or [],
            request.get("state"),
            now,
            prompts,
        )
        for item in request.get("items", [])
    ]
    view["spent_minutes"] = _spent(jobs)
    view["remaining_minutes"] = _remaining(request, grouped, prompts)
    return view


def _close_proposed(request):
    proposal = request.get("close_proposal")
    return isinstance(proposal, dict) and proposal.get("outcome") == "pending"


def summary_view(request, jobs=(), prompts=None, needs=False):
    """One row of the list: what a request is, without its items. `prompts`
    as `request_view`'s. With `needs`, the row's `needs` (`needs_counts`).
    `close_proposed` is there, true, only while the agent's proposal to
    close the request waits on the user."""
    jobs = takes(request, jobs)
    grouped = _jobs_by_item(jobs)
    counts = {}
    for item in request.get("items", []):
        status = _item_status(item, grouped.get(item.get("key"), []), prompts)
        counts[status] = counts.get(status, 0) + 1
    history = request.get("history") or []
    return {
        "id": request.get("id"),
        "title": request.get("title"),
        "state": request.get("state"),
        "revision": request.get("revision"),
        "items": len(request.get("items", [])),
        "status_counts": counts,
        "ready": len(_ready(request, grouped, prompts)),
        "cover": _cover(request, grouped),
        "spent_minutes": _spent(jobs),
        "remaining_minutes": _remaining(request, grouped, prompts),
        "updated_at": history[-1].get("at") if history else None,
        **({"close_proposed": True} if _close_proposed(request) else {}),
        **(
            {"needs": needs_counts(_needs_shape(request, grouped, prompts))}
            if needs
            else {}
        ),
    }


# --- what wants the user ----------------------------------------------------

# A list row's `needs` keys, in the order the request page's needs line
# gives them (ui/src/lib/request/standing.ts)
NEEDS_REASONS = ("held", "ready", "failed", "revised", "choose", "accepted_missing")


def _needs_shape(request, grouped, prompts=None):
    """The request as `needs_counts` reads it: each item's `status`,
    `ready`, `attempts` (`{job, status}`), `review` and `accepted_missing`,
    derived as `request_view` derives them but without outputs - no proof
    callable is called."""
    ready = _ready(request, grouped, prompts)
    notes, now = request.get("notes") or [], datetime.now(timezone.utc)
    items = []
    for item in request.get("items", []):
        jobs = grouped.get(item.get("key"), [])
        status = _item_status(item, jobs, prompts)
        items.append(
            {
                **item,
                "status": status,
                "ready": item.get("key") in ready,
                "attempts": [
                    {"job": j.get("job"), "status": j.get("status")} for j in jobs
                ],
                "review": _hold(item, jobs, status, notes, request.get("state"), now),
                "accepted_missing": _result(item, jobs)[1],
            }
        )
    return {**request, "items": items}


def _in_flight(item):
    return any(a.get("status") in ("queued", "running") for a in item["attempts"])


def _asks(item):
    """What the item would ask of the user that a hold stands in for:
    `ready` (planned and ready), `revised` (revised, no take in flight)."""
    if item.get("status") == "planned" and item.get("ready"):
        return "ready"
    if item.get("status") == "revised" and not _in_flight(item):
        return "revised"
    return None


def _runs_again(item, statuses):
    """A failed item that can run again: not every attempt cancelled, every
    dependency done, and a stored workflow."""
    attempts = item["attempts"]
    cancelled = bool(attempts) and all(a.get("status") == "cancelled" for a in attempts)
    done = all(statuses.get(key) == "done" for key in item.get("depends_on") or [])
    return (
        item.get("status") == "failed"
        and not cancelled
        and done
        and bool(item.get("workflow"))
    )


def _item_needs(item, statuses):
    """The reasons one live item of an open request wants the user. A hold
    counts as `held` only in place of what it would otherwise ask."""
    ask = _asks(item)
    good = sum(a.get("status") == "succeeded" for a in item["attempts"])
    reasons = [
        ("held" if item.get("review") else ask, ask is not None),
        ("failed", _runs_again(item, statuses)),
        ("choose", not item.get("accepted") and good >= 2),
        ("accepted_missing", bool(item.get("accepted_missing"))),
    ]
    return [reason for reason, holds in reasons if holds]


def needs_counts(view):
    """How many items of a read-shape request want the user, by reason
    (NEEDS_REASONS), and `notes_waiting`, every key present. An open
    request's live items only: `held` when a review hold stands in for
    `ready` or `revised`; `failed` when it can run again (`_runs_again`);
    `choose` with two or more good takes and none accepted;
    `accepted_missing`. The request page's `planState` is the same rule
    (ui/src/lib/request/itemState.ts); tests/fixtures/request_needs_cases.json
    holds the two equal."""
    counts = dict.fromkeys((*NEEDS_REASONS, "notes_waiting"), 0)
    items = view.get("items") or []
    live = [item for item in items if not item.get("dropped")]
    if view.get("state") == "open":
        statuses = {item.get("key"): item.get("status") for item in items}
        for item in live:
            for reason in _item_needs({"attempts": [], **item}, statuses):
                counts[reason] += 1
    notes = [*(view.get("notes") or [])]
    notes += [note for item in live for note in item.get("notes") or []]
    counts["notes_waiting"] = sum(note_waiting(note, view) for note in notes)
    return counts


def _instant(at):
    """An ISO time as an aware datetime (one without an offset read as
    UTC), or None."""
    try:
        when = datetime.fromisoformat(at)
    except (TypeError, ValueError):
        return None
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def note_waiting(note, request):
    """Whether a note still waits on the agent: on an open request, saved at
    or after the agent's last write (`agent_wrote_at`; none, or a time on
    either side that does not read, leaves it waiting). The rule
    `dw_mcp/ledger.py` `note_waiting` states, pinned to the same
    tests/fixtures/note_waiting_cases.json."""
    if not note or request.get("state") != "open":
        return False
    saved, wrote = _instant(note.get("at")), _instant(request.get("agent_wrote_at"))
    return saved is None or wrote is None or saved >= wrote


STATES = ("open", "done", "abandoned")


class LedgerError(ValueError):
    """A write the ledger refuses. `status` is the HTTP status the server
    answers with and `code` a stable name a client can branch on."""

    def __init__(self, message, *, status=400, code="invalid_request", **extra):
        super().__init__(message)
        self.status = status
        self.code = code
        self.extra = extra

    def detail(self):
        return {"code": self.code, "message": str(self), **self.extra}


def ledger_path(root):
    return os.path.join(root, REQUESTS_FILE_NAME)


def _unreadable(why):
    return LedgerError(
        f"{REQUESTS_FILE_NAME} could not be read ({why}); fix or remove it "
        "before writing",
        status=409,
        code="ledger_unreadable",
    )


def _request_fault(request_id, request):
    """What is wrong with one stored request's shape, or None: the fields
    the views read without checking."""
    if not isinstance(request, dict):
        return "is not an object"
    if request.get("id") != request_id:
        return "is stored under another id"
    if request.get("state") not in STATES:
        return "has no known state"
    revision = request.get("revision")
    if isinstance(revision, bool) or not isinstance(revision, int):
        return "has no revision"
    items = request.get("items")
    if not isinstance(items, list) or not all(
        isinstance(item, dict) and isinstance(item.get("key"), str) for item in items
    ):
        return "has items that are not a list of keyed objects"
    history = request.get("history", [])
    if not isinstance(history, list) or not all(isinstance(h, dict) for h in history):
        return "has a history that is not a list of objects"
    return None


def _load(root):
    """The stored ledger, `{}` when there is no file. Raises LedgerError
    (`ledger_unreadable`) when the file is there but is not a ledger - not
    readable, not JSON, or JSON of another shape - so a write never
    replaces a file it could not read. The message never names the folder."""
    path = ledger_path(root)
    try:
        with open(path) as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        # An OSError's text carries the file's absolute path; its strerror
        # does not
        why = (e.strerror or type(e).__name__) if isinstance(e, OSError) else e
        raise _unreadable(why) from e
    requests = data.get("requests") if isinstance(data, dict) else None
    if not isinstance(requests, dict):
        raise _unreadable('it is not {"requests": {...}}')
    for request_id, request in requests.items():
        fault = _request_fault(request_id, request)
        if fault:
            raise _unreadable(f"request {str(request_id)[:64]!r} {fault}")
        _upgrade(request)
    return requests


def _upgrade(request):
    """Bring a stored request to the notes shape, in place, and return it.
    A stored `comment {text, at}` (the request's, then each item's in plan
    order) becomes one note `{id, text, created, at}` with `created = at`;
    `next_note` counts past the ids handed out; `agent_wrote_at` is filled
    from the latest agent entry in the history when it was never stored.
    Idempotent, and `comment` is never written again. A request with no
    `close_proposal` (every file before it) needs nothing; one that is not
    an object is dropped, so the views read a dict or nothing."""
    request.setdefault("next_note", 1)
    if "close_proposal" in request and not isinstance(request["close_proposal"], dict):
        del request["close_proposal"]
    for owner in (request, *request["items"]):
        comment = owner.pop("comment", None)
        owner.setdefault("notes", [])
        if isinstance(comment, dict) and comment.get("text"):
            at = comment.get("at")
            owner["notes"].append(
                {
                    "id": f"n{request['next_note']}",
                    "text": comment["text"],
                    "created": at,
                    "at": at,
                }
            )
            request["next_note"] += 1
    if "agent_wrote_at" not in request:
        agent = [
            h.get("at") for h in request.get("history") or [] if h.get("by") == "agent"
        ]
        request["agent_wrote_at"] = agent[-1] if agent else None
    return request


def read_requests(root):
    """Every stored request by id, `{}` when there is none or the file is
    unreadable. Takes no lock."""
    if root is None:
        return {}
    try:
        return _load(root)
    except LedgerError:
        return {}


def unreadable(root):
    """The `ledger_unreadable` LedgerError for a file that is there but is
    not a ledger, or None."""
    if root is None:
        return None
    try:
        _load(root)
    except LedgerError as e:
        return e
    return None
