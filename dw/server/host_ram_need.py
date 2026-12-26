"""How much host RAM a run is projected to hold at its peak (#869).

Two jobs on two cards share one host, and a pair of heavy ones can run it
out of memory together. This module is the figure a dispatcher compares
with the host's free RAM; it projects and never refuses.

A run's *memory key* is what decides its host-RAM footprint, read from the
definition with the caller's arguments resolved:
  - the sorted pipeline identity (component_type, model_name, workflow) of
    every pipeline step (`dw/vram_estimate.py` pipeline_identity);
  - every `quantization_config`, `offload` and `group_offload` value, found
    the way `vram_inheritance._found` finds them.
A task-only workflow (no pipeline step, no child workflow) is keyed instead
by its sorted task commands, every `model_name` they name, and the same
settings (#2235); its inputs and their sizes are not in it, so the largest run
of those commands answers for all of them.

The workflow's name is not in it, so a renamed copy and an inline copy of a
template share the template's history, and a different `weights_dtype` (fed
into a quantization config) or offload is a different key. Frame count,
resolution and reference count are not in it either (#869's D3).

`projected_peak` answers, in order:
  - `observed`: the largest committed peak (`host_memory_job_peak_committed_mb`,
    RssAnon + RssShmem + the driver's pinned pages) of this machine's
    successful runs with the same key, or the largest job peak RSS for a key
    no run measured that on (the max, not a median: under-projecting is the
    failure this exists for; `JobHistory.peaks_for_key`);
  - `fit`: `host_memory_projection`'s projection for a list run, from this
    workflow's own history - also ahead of `observed` when it is the larger
    for a shape that holds its pipeline across the list, since the key
    leaves list length out and a longer list outgrows the observed max
    (#910). The fit reads committed rows once any of the workflow's has
    one, as `observed` does for the key's (`host_memory_projection.peak_field`);
    the two can differ, so the fit is weighed against `observed` only when
    both read the same basis;
  - otherwise None - no figure.

Mapped checkpoint pages are not charged: they are page cache, which
MemAvailable counts as free. Two workers loading different checkpoints evict
and re-read each other's pages - a slowdown, not an OOM. The figure is a
peak as recorded, a lower bound; the gate adds its margin
(`dw/host_ram_declared.py`: `with_margin`).

Validate quotes the figure as `plan.host_memory` (`host_memory_block`) and, on
a multi-card host, how many such runs the host's total RAM holds at once with
that margin (`concurrent_runs`, #1909) - the gate's own arithmetic stated
before the job is queued, with a warning when it is fewer than the cards.
"""

import hashlib
import json
import logging

from ..host_memory_projection import projected_mb, releases_between_iterations

# The declaration and its refusal live in dw/host_ram_declared.py (the
# preference resolver reads them too); re-exported for this module's callers
from ..host_ram_declared import (  # noqa: F401
    composed_too_small,
    declared_mb,
    host_too_small,
    with_margin,
)
from ..presets import effective_variables
from ..variables import VariableNotFoundError, replace_variables
from ..vram_estimate import pipeline_identity
from ..vram_inheritance import _found

logger = logging.getLogger("dw")

# Where a run's host-RAM footprint changes without its pipeline changing.
# group_offload is offload by another name: it streams weights from host RAM
_SETTINGS = ("quantization_config", "offload", "group_offload")


def _pipeline_steps(node):
    """Every dict under `node` that loads a pipeline, a for_each step's too."""
    if isinstance(node, dict):
        if isinstance(node.get("pipeline"), dict):
            yield node
        for value in node.values():
            yield from _pipeline_steps(value)
    elif isinstance(node, list):
        for item in node:
            yield from _pipeline_steps(item)


def _task_commands(steps):
    """The sorted commands of a task-only workflow's steps; empty when a step
    composes a child workflow, whose pipelines this definition can't show."""
    steps = [step for step in steps or [] if isinstance(step, dict)]
    if any("workflow" in step for step in steps):
        return []
    tasks = [step.get("task") for step in steps]
    commands = {task.get("command") for task in tasks if isinstance(task, dict)}
    return sorted(command for command in commands if isinstance(command, str))


def memory_key(definition, arguments=None):
    """The run's memory key as a short hex digest: its pipelines', or a
    task-only workflow's commands. None for a definition with a pipeline it
    can't name, one composing a child workflow without a pipeline of its own,
    one with neither, or one referencing a variable it doesn't declare."""
    if not isinstance(definition, dict):
        return None
    # the chosen preset bundle included, as the run folds it
    variables = effective_variables(definition, arguments)
    # Deep substitution, not `_found`'s: `weights_dtype` sits inside a
    # quantization config rather than being one
    try:
        steps = replace_variables(definition.get("steps"), variables)
    except VariableNotFoundError:
        return None
    loaders = list(_pipeline_steps(steps))
    identities = {pipeline_identity(step) for step in loaders}
    identities.discard(None)
    if identities:
        parts = {"pipelines": sorted(json.dumps(identity) for identity in identities)}
    elif loaders or not (commands := _task_commands(steps)):
        return None
    else:
        parts = {
            "tasks": commands,
            "models": sorted(_found(steps, "model_name", {})),
        }
    for key in _SETTINGS:
        parts[key] = sorted(_found(steps, key, {}))
    text = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def projected_peak(definition, arguments, history, *, rows=None, list_entries=None):
    """(mb, basis, runs) for the projected host-RAM peak, or None.

    A peak inherited from a template (deps.inherited_host_ram) adds a fourth
    element, `inherited_from`, when basis is `inherited`; this answers three.

    A declared `host_ram_gb` (`declared_mb`) is a floor under the answer: the
    larger of it and the observed or fitted figure wins, basis `declared`
    when it is the declared one (#1227).

    `history` is the server's `JobHistory` (this machine's runs); `rows` are
    this workflow's own finished runs as `ObservedCosts.rows_for` answers
    them, and `list_entries` the request's list lengths - the fit's inputs,
    absent for an inline definition, which has no history by name.
    """
    measured = _measured_peak(definition, arguments, history, rows, list_entries)
    declared = declared_mb(definition, arguments)
    if declared is not None and (measured is None or declared > measured[0]):
        return declared, "declared", 0
    return measured


def _measured_peak(definition, arguments, history, rows, list_entries):
    fit = projected_mb(definition, list_entries, rows or [])
    key = memory_key(definition, arguments)
    if key is not None and history is not None:
        peaks, basis = history.peaks_and_basis_for_key(key)
        if peaks:
            # The key leaves list length out, so a resident list longer than
            # any observed one outgrows the observed max: the fit's growth is
            # taken when it is the larger, as validate's warning quotes (#910)
            # - compared only on one basis, committed or RSS: the workflow's
            # rows and this key's may have recorded different ones
            if (
                fit is not None
                and (basis is None or fit.get("field") == basis)
                and fit["projected_mb"] > max(peaks)
                and not releases_between_iterations(definition)
            ):
                return fit["projected_mb"], "fit", fit["runs"]
            return max(peaks), "observed", len(peaks)
    if fit is not None:
        return fit["projected_mb"], "fit", fit["runs"]
    return None


def host_memory_block(need):
    """`need` as validate's `plan.host_memory`, or None for no figure."""
    if not need:
        return None
    mb, basis, runs, *source = need
    block = {"projected_mb": round(mb), "basis": basis, "runs": runs}
    if source:
        block["inherited_from"] = source[0]
    return block


def concurrent_runs(block, total_mb, cards):
    """How many runs with `block`'s projected peak this host's total RAM holds
    at once with the gate's margin (`with_margin`), at most `cards` - or None
    on a single-card host, with no block, or with no reading of the host
    (#1909). Never below 1: the gate never holds a job with nothing else
    running (`pool.host_ram_wait`). Total RAM, not MemAvailable, so it is a
    floor on waiting rather than a prediction."""
    if not block or not total_mb or not cards or cards < 2:
        return None
    needed = with_margin(block["projected_mb"])
    return max(1, min(cards, int(total_mb // needed)))


def concurrent_warning(block, total_mb, cards):
    """The validate line when fewer runs fit the host at once than it has
    cards, worded from figures and naming no model, or None. Never a
    refusal."""
    concurrent = (block or {}).get("concurrent")
    if concurrent is None or concurrent >= cards:
        return None
    needed = with_margin(block["projected_mb"]) / 1024
    figures = (
        f"needs ~{needed:.0f} GB of {total_mb / 1024:.0f} GB host RAM with its margin"
    )
    if concurrent == 1:
        return (
            f"runs one at a time on this host: {figures}, so a second card won't "
            "shorten a batch of these. N of them take about N × the estimate"
        )
    return (
        f"runs at most {concurrent} at a time on this host's {cards} cards: "
        f"{figures}. N of them take about N ÷ {concurrent} × the estimate"
    )
