"""What this server's own history says a workflow costs.

`cost` is a maintainer's claim: runs they measured, on cards they name,
written into the workflow. `dw/workflow_schema.json` says of it *"Never
derived; absent means unknown"*, and that sentence is load-bearing - so this
module does not touch it. It reports a sibling, `observed`, which is only ever
this box's own finished jobs (#93, split out of #91).

The report that asked for it: `list_workflows(shape="shot",
traits="identity-referenced")` answered `cost: null` for seven of eight
entries, on a box that had run `templates/minimax/reference-to-video` five
times at one size - 511, 464.9, 478, ~460, ~467 seconds. The consumer is told
to quote a price before spending GPU minutes and the catalog answered
"unknown" for the template their series actually used.

Five rules, each of which is a way the naive median would lie:

- **Comparability.** A 141-frame run does not inform a 124-frame estimate.
  A workflow declares `cost_drivers` - the variables that move its cost - and
  runs are bucketed by those values; the bucket reported is the one a caller
  gets by *default*, so it stays comparable to the curated figure. A workflow
  declaring no drivers falls back to default-arguments-only runs, which is
  thin but never wrong. What `cost` prices beside the drivers - a guide
  count, a video reference's frames - splits the buckets too (#2217).
- **Cold is not warm.** The same `text-to-image` run is 13.6 s with the model
  on disk and 6.3 s with it resident. Averaging those describes neither, so
  `cold_minutes` and `warm_minutes` are separate, each with its own run
  count, and the one comparable to curated `cost` (wall clock *including*
  model load) is the one named `cold`.
- **A cached run is not a run.** A seeded workflow whose every step hit the
  step cache finishes in seconds and wrote nothing. Counting those would
  collapse the figure toward zero for exactly the templates that get re-run
  most.
- **A stalled run is not a measurement.** A run whose decode and save sat
  in a host memory stall (`timing.host_stall_s`) says what the host was
  doing, not what the workflow costs (#2220).
- **Legibility over stability.** History is prunable, so the number moves.
  `runs` and `since` are what make that readable rather than surprising.

Durations and arguments come off the job row - one query, no per-run JSON
reads from the run directories. A workflow whose `cost` prices
`video_reference_exponent` also reads the headers of the clips its rows name,
so a row whose clip is gone (an `output:` in a pruned run directory, say) does
not match a quote whose clip length is known.
"""

import functools
import json
import logging
import time

from ..cost_scaling import conditioning_shape, matched_chain
from ..media import probe_metadata
from ..plan_pricing import ENTRY_FRAMES_KEY, list_entry_frames
from ..presets import effective_variables

logger = logging.getLogger("dw")

COST_DRIVERS_KEY = "cost_drivers"
# A phase event as `json.dumps` wrote it. Matched in SQL so a run's 200
# persisted events are never parsed just to ask whether the weights loaded.
LOADING_MARKER = '"phase": "loading"'
# Persisted events are trimmed to the newest 200 (`MAX_PERSISTED_EVENTS`), so
# a long run's `loading` phase can be gone from the record. Such a run counts
# toward `runs` and toward neither side of the split - claiming it was warm
# because the evidence was trimmed is the one answer that would be wrong.
EVENT_CAP = 200


def declared_drivers(definition):
    """The variables the author says move this workflow's cost.

    A name the workflow declares no variable for is dropped rather than
    bucketed on: its effective value is None for every run, so it would put
    every run in one bucket while looking like it had partitioned them.
    `tests/test_observed_cost.py` sweeps the catalog for one, since a driver
    that quietly checks nothing is the failure this whole module exists to
    avoid.
    """
    drivers = definition.get(COST_DRIVERS_KEY)
    if not isinstance(drivers, list):
        return []
    variables = definition.get("variables") or {}
    return [name for name in drivers if isinstance(name, str) and name in variables]


def _bucket_key(definition, arguments, probe=None):
    """What makes two runs of this workflow comparable, or None when they
    are not comparable at all.

    With declared drivers: the effective value of each, which is what the run
    passed or else the stored default. Without: only a run that overrode
    nothing that matters is comparable, and since nothing is declared to
    matter, that means a run that overrode nothing at all - except a
    task-only workflow, whose runs are all comparable (#921).

    With drivers, what `cost` prices beside them is part of the key too
    (`cost_scaling.conditioning_shape`, #2217): a run's guide count and
    video reference lengths, which are inputs rather than drivers. `probe`
    reads a clip's header (`_memoized_probe` over many rows).
    """
    variables = definition.get("variables") or {}
    drivers = declared_drivers(definition)
    if drivers:
        # the chosen preset bundle included: a driver a bundle moves buckets
        # on the value the run used
        values = effective_variables(definition, arguments)
        key = tuple((name, _comparable(values.get(name))) for name in sorted(drivers))
        shape = conditioning_shape(definition, arguments, probe)
        return key + (("conditioning", shape),) if shape else key
    if _is_task_only(definition):
        # No pipeline loads, so a task's inputs (an audio file, a list of
        # lines) are data rather than a size; with nothing declared to
        # scale the cost, every run is comparable (#921)
        return ()
    if any(key in variables for key in arguments):
        return None
    return ()


def _comparable(value):
    """A driver value as something hashable and stable across JSON round
    trips - 124 and "124" are one bucket, since the engine coerces.

    A *list* driver buckets on its length, not its contents: a `shots` list
    costs what its number of entries costs, and two four-shot runs of one
    template are comparable however different their prompts. Bucketing on
    contents would give every run its own bucket and so a permanent
    `runs: 1`, which is the same as reporting nothing.
    """
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list):
        return ("entries", len(value))
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return json.dumps(value, sort_keys=True, default=str)


def _is_task_only(definition):
    """Whether every declared step is a plain task - no `pipeline`,
    `pipeline_reference` or composed `workflow` step anywhere.

    Such a workflow never logs a `loading` phase, so every run of it lands
    in `had_load: False` and the cold/warm split below would bucket it all
    as warm forever - silently withholding `cold_minutes`, the only figure
    `_observed` (dw/plan_pricing.py) will quote as `basis: "observed"` (#439). A
    task-only run has no model-load component to separate from its wall
    clock, so its whole duration is what a curated `cost` figure would be
    measured against, and is reported as `cold` rather than `warm`.

    False when `steps` is missing or empty - an inline or otherwise
    step-less definition is not evidence either way, so the ordinary
    `had_load` split stays in force rather than guessing.
    """
    steps = definition.get("steps")
    if not isinstance(steps, list) or not steps:
        return False
    for step in steps:
        if not isinstance(step, dict):
            return False
        if "pipeline" in step or "pipeline_reference" in step or "workflow" in step:
            return False
    return True


def _every_step_was_reused(manifest_text):
    """Whether this run generated nothing - every manifest entry a step-cache
    hit republishing an earlier run's files."""
    try:
        manifest = json.loads(manifest_text or "[]")
    except (TypeError, ValueError):
        return False
    if not isinstance(manifest, list) or not manifest:
        return False
    return all(
        isinstance(entry, dict) and entry.get("reused") is True for entry in manifest
    )


# A run is stalled when its manifest's host stalls reach both of these
STALLED_MIN_S = 10.0
STALLED_SHARE = 0.1


def _was_stalled(manifest_text, duration):
    """Whether host memory stalls are a material part of this run's duration."""
    try:
        manifest = json.loads(manifest_text or "[]")
    except (TypeError, ValueError):
        return False
    stalled = 0
    for entry in manifest if isinstance(manifest, list) else []:
        timing = entry.get("timing") if isinstance(entry, dict) else None
        seconds = timing.get("host_stall_s") if isinstance(timing, dict) else None
        if isinstance(seconds, (int, float)):
            stalled += seconds
    return stalled >= STALLED_MIN_S and stalled >= duration * STALLED_SHARE


def _was_partial(definition, row_arguments):
    """Whether this run's chain rendered only part of its plan: given a
    `resume_from`, or a probe's `stop_after`, by its own arguments. Read from
    the setting, not from the kept files, which a swept run directory no
    longer has."""
    from ..cost_scaling import _chain_blocks, _resolved

    variables = effective_variables(definition, row_arguments)
    return any(
        _resolved(chain.get(key), variables) is not None
        for chain, _ in _chain_blocks(definition.get("steps"))
        for key in ("resume_from", "stop_after")
    )


def seen_shapes(definition, rows, keys, *, since=None):
    """The shapes (#1615) `rows` - runs of the workflow `definition` - ran
    at, for `first_at_shape.keys` `keys`: each succeeded, full run's
    `run_shapes` at its own stored arguments, presets resolved. A partial
    chain (`_was_partial`) is left out: it may not have reached every shape
    its arguments name. With `since` (the `triton` cache's last clear,
    `disk_caches.last_cleared`), a row that finished at or before it is left
    out too: the kernels it autotuned were cleared. No `since`, every row."""
    from ..plan_pricing import run_shapes

    shapes = set()
    for row in rows:
        if since is not None and (row.get("finished_at") or 0) <= since:
            continue
        try:
            row_arguments = json.loads(row.get("arguments") or "{}")
        except (TypeError, ValueError):
            continue
        if not isinstance(row_arguments, dict):
            continue
        if _was_partial(definition, row_arguments):
            continue
        shapes |= run_shapes(
            definition, effective_variables(definition, row_arguments), keys
        )
    return shapes


def _rendered_segments(definition, row_arguments, manifest_text):
    """The segments a full chain run rendered, or None when it cannot be
    told: the plan's count its take's shots carry (`planned_segments`,
    `dw/shots.py`; a partial run is left out before this is asked), else a
    countable chain's own count at the run's arguments."""
    from ..cost_scaling import _chain_segments

    try:
        manifest = json.loads(manifest_text or "[]")
    except (TypeError, ValueError):
        manifest = []
    for entry in manifest if isinstance(manifest, list) else []:
        shots = entry.get("shots") if isinstance(entry, dict) else None
        for shot in shots if isinstance(shots, list) else []:
            count = shot.get("planned_segments") if isinstance(shot, dict) else None
            if isinstance(count, int) and not isinstance(count, bool) and count > 0:
                return count
    return _chain_segments(definition, effective_variables(definition, row_arguments))


def _memoized_probe():
    """`probe_metadata`, reading each file once across the rows of one
    aggregation: most runs of a workflow name the same clips."""
    return functools.lru_cache(maxsize=None)(probe_metadata)


def _row_duration(definition, row, wanted, per_segment, probe=None):
    """One row's comparable duration in seconds, or None when it is not a
    measurement of the run being asked about: a step-cache replay, another
    bucket, a partial chain, no duration, a run stalled on host memory, or -
    priced `per_segment` - a take whose segment count cannot be told, which is
    left out of the basis."""
    if _every_step_was_reused(row["manifest"]):
        return None
    try:
        row_arguments = json.loads(row["arguments"] or "{}")
    except (TypeError, ValueError):
        return None
    if not isinstance(row_arguments, dict):
        return None
    if _bucket_key(definition, row_arguments, probe) != wanted:
        return None
    if _was_partial(definition, row_arguments):
        # Rendered only part of the plan (the segments after its kept
        # ones, or a probe's first k): its duration is not a full-N
        # run's, and neither setting is a cost driver
        return None
    duration = row["duration"]
    if duration is None or duration <= 0 or _was_stalled(row["manifest"], duration):
        return None
    if not per_segment:
        return duration
    segments = _rendered_segments(definition, row_arguments, row["manifest"])
    return duration / segments if segments else None


def cold_bucket_arguments(definition, rows):
    """The stored arguments of the newest comparable run of each bucket that
    has one that loaded the weights - the runs a plan with no history of its
    own may borrow from (#2207)."""
    buckets = {}
    task_only = _is_task_only(definition)
    probe = _memoized_probe()
    for row in sorted(rows, key=lambda r: r["finished_at"] or 0, reverse=True):
        if not (task_only or row["had_load"]):
            continue
        try:
            row_arguments = json.loads(row["arguments"] or "{}")
        except (TypeError, ValueError):
            continue
        if not isinstance(row_arguments, dict):
            continue
        key = _bucket_key(definition, row_arguments, probe)
        if key is None or key in buckets:
            continue
        if _row_duration(definition, row, key, False, probe) is not None:
            buckets[key] = row_arguments
    return list(buckets.values())


def _row_frames(definition, row):
    """The frames one run's list drivers rendered (`list_entry_frames` at its
    stored arguments), or None when its entries carry no `num_frames`."""
    try:
        row_arguments = json.loads(row["arguments"] or "{}")
    except (TypeError, ValueError):
        return None
    if not isinstance(row_arguments, dict):
        return None
    return list_entry_frames(definition, effective_variables(definition, row_arguments))


def _median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


# The newest runs a side's median is taken over. A box gets faster (an engine
# change, a cache) or slower, so a median over its whole history keeps quoting
# the speed it had months ago: lem's reference-to-video template sat at ~460 s
# from September runs while it now takes ~250-340 s, a 1.3x over-quote on every
# inline copy (#1037). `runs` and the range still cover every comparable run.
RECENT_RUNS = 5


def _minutes_block(prefix, durations):
    """One side of the cold/warm split, or {} when it has no runs. `durations`
    are newest first (`observed_for` sorts them); the figure is the median of the newest `RECENT_RUNS`."""
    if not durations:
        return {}
    return {
        f"{prefix}_minutes": round(_median(durations[:RECENT_RUNS]) / 60, 2),
        f"{prefix}_runs": len(durations),
        f"{prefix}_range_minutes": [
            round(min(durations) / 60, 2),
            round(max(durations) / 60, 2),
        ],
    }


def observed_for(
    definition, rows, device=None, device_name=None, arguments=None, per_segment=False
):
    """This server's history for one workflow, as the `observed` block, or
    None when it has nothing comparable to report.

    `rows` are that workflow's finished runs as `history_rows` yields them,
    already narrowed to the server's current card (`ObservedCosts.observed`
    does that by each row's `device`, #462). `device`/`device_name` name that
    card in the block.

    `arguments` are the run being asked about, and they choose the bucket:
    the listing asks with none, so its figure is the one the *defaults* give
    and stays comparable to a curated `cost`, while a plan asks with the
    caller's own values and gets the figure for the run it is quoting, or
    None when this box has never run that shape (#154).

    `per_segment` (set by itself for a matched chain, asked for by
    `deps.inherited_observed` when a matched chain inherits a countable
    template's) divides each run by the segments it rendered, and the
    block says `per_segment: true`.
    """
    probe = _memoized_probe()
    wanted = _bucket_key(definition, arguments or {}, probe)
    if wanted is None:
        # No declared drivers and the caller overrode something: nothing here
        # is comparable to the run being asked about
        return None
    # A matched chain's segment count is its track's, so its takes are only
    # comparable per segment (`cost_scaling.observed_render_scaling`)
    per_segment = per_segment or matched_chain(
        definition, effective_variables(definition, arguments)
    )
    task_only = _is_task_only(definition)
    cold, warm, unclassified, earliest = [], [], 0, None
    cold_frames = []
    # Rows arrive unordered; the recent-runs median reads newest first
    for row in sorted(rows, key=lambda r: r["finished_at"] or 0, reverse=True):
        duration = _row_duration(definition, row, wanted, per_segment, probe)
        if duration is None:
            continue
        if task_only or row["had_load"]:
            cold.append(duration)
            cold_frames.append(_row_frames(definition, row))
        elif row["events_at_cap"]:
            unclassified += 1
        else:
            warm.append(duration)
        finished = row["finished_at"]
        if finished and (earliest is None or finished < earliest):
            earliest = finished

    runs = len(cold) + len(warm) + unclassified
    if not runs:
        return None
    drivers = declared_drivers(definition)
    observed = {
        "device": device,
        "name": device_name,
        "runs": runs,
        "comparable": "drivers" if drivers else "default-arguments",
        **({"per_segment": True} if per_segment else {}),
        **_minutes_block("cold", cold),
        **_minutes_block("warm", warm),
    }
    if drivers:
        # A list driver is reported as the length it buckets on, so the
        # figure says what it is a figure *for* without carrying a whole
        # default shot list into the listing
        # The *effective* driver values - the caller's where they supplied
        # one, else the stored default - so the block says which run it is a
        # figure for rather than always describing the defaults
        values = effective_variables(definition, arguments)
        effective = {name: values.get(name) for name in sorted(drivers)}
        observed["drivers"] = {
            name: len(value) if isinstance(value, list) else value
            for name, value in effective.items()
        }
    frames = cold_frames[:RECENT_RUNS]
    if frames and not per_segment and all(value is not None for value in frames):
        # The frames the cold median was measured at: a bucket matches a list
        # on its length, so a plan for the same list with its shots at other
        # frame counts rescales by this (#1696) rather than discarding the
        # history (#796). Over the same newest runs as `cold_minutes`, and
        # left out when any of them cannot say
        observed[ENTRY_FRAMES_KEY] = _median(frames)
    if unclassified:
        # Says the numbers do not add up, and why, rather than letting a
        # reader assume a trimmed run was a warm one
        observed["unclassified_runs"] = unclassified
    if earliest:
        observed["since"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(earliest))
    return observed


class ObservedCosts:
    """The `observed` block per workflow name, recomputed when the job table
    has moved.

    One query for the whole listing rather than one per workflow, cached
    against the jobs table's own high-water mark - the same reason
    `workflow_details` caches against a file's mtime, except that a job
    landing changes every figure and no file changes at all.
    """

    def __init__(self, history):
        self.history = history
        self._mark = None
        self._rows = {}
        self._device = None
        self._card = None
        # (kind, card name) per named card, read once
        self._cards = {}

    def device(self):
        """The accelerator every figure here is about, as (type, card name).

        Computed once: it cannot change inside a process, and the listing is
        the agent's hot path - asking torch for the card's name on every call
        would be a torch round trip per catalog read. The card is the one
        this server's worker runs on (`dw.serve --devices cuda:1` names
        cuda:1, not whichever card is index 0), read by its ordinal from
        dw/devices.py, and it is what `observed` buckets rows by.
        """
        if self._device is None:
            from .. import get_device, get_device_type
            from ..devices import card_name

            kind, card = None, None
            try:
                kind = get_device_type(get_device())
            except Exception:
                logger.debug("observed cost: could not read the device type")
            try:
                # Asked for separately: the name's absence is not the
                # device's absence, and one try around both let a failure
                # on the second answer `device: null` for a box plainly
                # running on CUDA
                card = card_name()
            except Exception:
                logger.debug("observed cost: could not read the device name")
            self._card = card
            # The block names the card only for CUDA, as it always has
            self._device = (kind, card if kind == "cuda" else None)
        return self._device

    def card(self, ordinal):
        """A named card ('cuda:1') as (type, card name) - what
        `observed(card=...)` prices for. Read once per card, for the same
        reason `device` is."""
        if ordinal not in self._cards:
            from ..devices import card_name

            kind = str(ordinal).split(":", 1)[0]
            try:
                name = card_name(ordinal)
            except Exception:
                logger.debug("observed cost: could not read %s's name", ordinal)
                name = None
            self._cards[ordinal] = (kind, name)
        return self._cards[ordinal]

    def _on_this_card(self, rows, card=None):
        """The rows that ran on the card this server runs on now, or on
        `card` when one is named (#462).

        A row names its card (`device_card`, "NVIDIA GeForce RTX 3090") and
        counts when the card name matches, whichever index it had - a 3090
        run tells a 3090 estimate, not a 4090 one. A row from before jobs
        carried a device (no `device_ordinal`) ran on the box's default
        card, so it counts as that card's *name* (#1278): on a box of two
        identical cards a plan routed to the non-default one still matches
        them, as a run of the same model of card."""
        from ..devices import detect_device

        if card is not None:
            _, name = self.card(card)
        else:
            self.device()
            name = self._card
        # The default card's name through the owner, so it is read once
        default_name = self.card(detect_device())[1]
        kept = []
        for row in rows:
            if row.get("device_ordinal") is None:
                if default_name == name:
                    kept.append(row)
            elif row.get("device_card") == name:
                kept.append(row)
        return kept

    def refresh(self):
        """Bring the cached rows up to the table's watermark, once.

        Returns False when there is no history to read or the read failed -
        the caller then has no rows and knows why. A listing calls this
        once and then asks `rows_for(name, fresh=False)` per entry, so the
        COUNT(*) under the history lock happens once per request rather
        than once per workflow."""
        if self.history is None:
            return False
        try:
            mark = self.history.watermark()
        except Exception:
            logger.debug("observed cost: could not read the job watermark")
            return False
        if mark != self._mark:
            try:
                self._rows = self.history.finished_runs()
            except Exception:
                logger.debug("observed cost: could not read job history")
                self._rows = {}
                return False
            self._mark = mark
        return True

    def rows_for(self, name, *, fresh=True, workspace=None):
        """That workflow's comparable-candidate runs, refreshing the cache
        when the table has moved (unless the caller already did).

        `workspace` is the identity a workspace-writable workflow's own copy
        is scoped to (#274): two workspaces that each save a workflow called
        the same thing are different workflows, so passing a workspace name
        answers only for that one's own history and no other. Omitting it -
        what a shared, read-only catalog source (a template or example) is
        asked with - keeps #154's behavior: every workspace's runs of that
        catalog entry are one pool, unioned across whichever workspaces
        happen to have run it.
        """
        if fresh and not self.refresh():
            return []
        if workspace is not None:
            return self._rows.get((workspace, name), [])
        rows = []
        for (row_workspace, row_name), workspace_rows in self._rows.items():
            if row_name == name:
                rows.extend(workspace_rows)
        return rows

    def rows_on_card(self, name, *, fresh=True, workspace=None, card=None):
        """Every finished run of `name` (scoped as `rows_for` scopes it) that
        ran on a card with this card's name, or `card`'s (`_on_this_card`) -
        the rows #1615's "shapes this card has run" are read from."""
        return self._on_this_card(
            self.rows_for(name, fresh=fresh, workspace=workspace), card
        )

    def cold_arguments(self, name, definition, *, workspace=None, card=None):
        """`cold_bucket_arguments` over `name`'s runs on this card, scoped as
        `observed` scopes them; [] on anything unreadable."""
        rows = self.rows_on_card(name, workspace=workspace, card=card)
        try:
            return cold_bucket_arguments(definition, rows)
        except Exception:
            logger.debug("observed cost: no cold runs for %s", name, exc_info=True)
            return []

    def observed(
        self,
        name,
        definition,
        arguments=None,
        *,
        fresh=True,
        workspace=None,
        card=None,
        per_segment=False,
    ):
        """`name`'s `observed` block. `card` ('cuda:1') prices it for that
        card - the one a plan's job would be dispatched to - rather than the
        server's own, and names that card in the block."""
        rows = self.rows_on_card(name, fresh=fresh, workspace=workspace, card=card)
        if not rows:
            return None
        if card is not None:
            device, device_name = self.card(card)
            device_name = device_name if device == "cuda" else None
        else:
            device, device_name = self.device()
        try:
            return observed_for(
                definition,
                rows,
                device=device,
                device_name=device_name,
                arguments=arguments,
                per_segment=per_segment,
            )
        except Exception:
            # A figure is a nicety; a listing that 500s because one row had a
            # shape nobody expected is not
            logger.debug("observed cost: could not aggregate %s", name, exc_info=True)
            return None
