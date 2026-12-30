"""The plan a validate call answers with: what a run of a workflow with a
caller's arguments will actually execute, what it will have to download
first, and what the workflow's own cost block says it will take - with a
fingerprint over the work, so an acknowledgement can be bound to it and a
run whose shape changed after consent refused (#85, stage 2).

Everything here is derived from the same resolvers the run uses -
`Workflow.expanded_definition` folds the arguments, substitutes and expands
`for_each` through the stages the run prepares with, and `realize_workflow`
records those folded variables and inlines the prompts - so the plan
describes the run and not an approximation of it. Nothing here knows a
model: every minute comes from a `cost` block and every repo name from a
`from_pretrained_arguments`.

The estimate is `dw/plan_estimate.py`'s `estimate`, which sets this box's
history against what the `cost` block prices the run at (`dw/plan_pricing.py`);
`_checked_estimate` here floors a checked chain's quote at the same chain
unchecked.

A step's denoising passes are counted by `dw/step_passes.py`: a pipeline
whose config fixes a `denoising_step_list` runs `len - 1` of them, and a
`denoising_step_list` cost driver scales the figure by that count
(`cost_scaling._driver_scaling`, #1316).
"""

import copy
import hashlib
import json
import logging
import os

from .cost_chain import _unchecked_arguments
from .cost_scaling import UNKNOWN, _chain_retries, words_check_term
from .elision import elide_definition
from . import references
from .plan_children import sub_workflow_paths
from .plan_downloads import downloads_required
from .plan_estimate import _cached_minutes, _observed_block, estimate
from .plan_licenses import plan_licenses
from .plan_pricing import _shown_minutes, list_entries, with_first_at_shape
from .presets import effective_variables

# Re-exported: dw/server/routes/jobs.py and the tests read the plan's gate
# warnings from here, beside build_plan
from .plan_downloads import gate_warnings as gate_warnings
from .plan_downloads import missing_repo_errors as missing_repo_errors
from .realize import read_sub_workflow, realize_workflow
from .step_cache import cached_steps as _count_cached_steps
from .variables import same_number

logger = logging.getLogger("dw")

FINGERPRINT_PREFIX = "sha256:"
# Top-level keys that document, classify or price a workflow rather than
# shape its output - the fingerprint is keyed only by what can change the
# generated output, so editing one of these never busts an acknowledgement
# (#905). Pinned by tests/test_plan.py::TestFingerprintKeys
DOCUMENTATION_KEYS = (
    "configures",
    "cost",
    "cost_drivers",
    "description",
    "host_ram_gb",
    "license",
    "shape",
    "summary",
    "traits",
    "vram_estimate",
)
# A variable constraint's keys that explain the rule rather than state it
CONSTRAINT_DOCUMENTATION_KEYS = ("reason",)
# A step result's keys that name, place or label its files without changing
# their bytes. The step cache keeps file_base_name and subfolder: a hit
# republishes the cached files verbatim and writes none (dw/step_cache.py)
PLACEMENT_RESULT_KEYS = ("file_base_name", "role", "subfolder")


def _work_fingerprint(
    candidate, expanded, definition, annotations, base_dir, prompt_dir
):
    """The plan's fingerprint: the work includes the text a stored prompt
    holds now, not only its name - so it is taken over the expansion with
    each 'prompt:' inlined, as realization inlines it into the record, and
    each composed child's own work digest."""
    work, _ = realize_workflow(
        expanded,
        None,
        seed=0,
        base_dir=base_dir,
        prompt_dir=prompt_dir,
        output_root=candidate.output_dir,
        workflow_dir=candidate.workflow_dir,
        pin_outputs=False,
    )
    return fingerprint(
        work,
        definition,
        {
            **annotations,
            "sub_workflows": {
                path: child_work_digest(path, base_dir, candidate.workflow_dir)
                for path in annotations.get("sub_workflows") or {}
            },
        },
    )


def build_plan(
    candidate,
    arguments,
    *,
    device,
    prompt_dir=None,
    cache_dir=None,
    lookup_sizes=True,
    cache_probe=None,
    observed=None,
    observed_for_child=None,
    seen_shapes=None,
):
    """What a run of `candidate` with `arguments` will execute and cost.

    Args:
        candidate: The Workflow the route built - it carries the file spec
            (so base_dir), the output root and the confinement a run has.
        arguments: The caller's arguments, already past `argument_errors`;
            like validation, bad ones would be left unfolded (the defaults
            planned) rather than raised here.
        device: The backend that is serving - 'cuda', 'mps' or 'cpu'.
        prompt_dir: The prompt library, for inlining.
        cache_dir: The hub cache to check downloads against; None for the
            default.
        lookup_sizes: Whether to ask the hub how large a missing repo is.
        cache_probe: A callable taking the run's arguments and answering the
            step names the worker's cache would serve, or None when it
            cannot say; without one `cached_steps` is None.
        observed: This box's own history for this workflow, as an `observed`
            block (dw/server/observed_cost.py) or a callable taking the
            run's arguments and answering one - what the estimate quotes in
            preference to a curated figure (#154). None on a caller that has
            no history to offer, which is every caller but the server.
        observed_for_child: A callable taking a composed child's local path,
            its parsed definition, and the composing step's own `arguments`,
            answering that child's own `observed` block or None - so a
            composing workflow's estimate can roll up a child's history
            instead of resetting to `unknown` when the parent has no figure
            of its own (#268), bucketed against the value the composing step
            actually passes rather than always the child's stored defaults
            (#341). None on a caller that cannot resolve a child's catalog
            name to look history up by.
        seen_shapes: A callable taking a `first_at_shape.keys` list and
            answering the shapes this card has already run this workflow at
            (#1615), as the set of tuples `dw/plan_pricing.py`'s
            `run_shapes` builds for those keys; the estimate adds the term for
            each of the run's shapes not in it. None (no history to judge
            by) adds no term.
    """
    definition = candidate.workflow_definition
    base_dir = (
        os.path.dirname(os.path.abspath(candidate.file_spec))
        if candidate.file_spec
        else None
    )
    # The expansion validation took, which folds and expands exactly as
    # the run does (Workflow._fold, Workflow._expand) - and resolves each
    # 'preference:' step, so it comes before the realization that digests
    # what they resolved to
    expanded = candidate.expanded_definition(arguments)
    nested = _Nested(candidate, arguments, device, observed_for_child)
    realized, annotations = realize_workflow(
        definition,
        candidate.folded_variables(arguments),
        seed=0,
        base_dir=base_dir,
        prompt_dir=prompt_dir,
        output_root=candidate.output_dir,
        workflow_dir=candidate.workflow_dir,
        pin_outputs=False,
        preference_targets=candidate.preference_targets(),
    )
    # The plan is what the run does, and a run does not execute a step
    # nothing reads (dw/elision.py, #122) - so the step count, the downloads
    # and the fingerprint are all taken after elision, and the acknowledged
    # cost is the cost of the work that happens
    elided = elide_definition(expanded, definition)
    entries = list_entries(definition, realized)
    # The defaults a curated cost was measured at - the default preset
    # bundle among them
    measured_entries = list_entries(
        definition, {"variables": effective_variables(definition)}
    )
    step_count = len(expanded.get("steps") or [])
    cache_hits = _count_cached_steps(definition, realized, arguments, cache_probe)
    return {
        "fingerprint": _work_fingerprint(
            candidate, expanded, definition, annotations, base_dir, prompt_dir
        ),
        "steps": step_count,
        "elided_steps": elided,
        # One line per 'preference:' step: what it resolved to and what it
        # skipped (dw/preferences.py) - a composed child's own included, at
        # the tier that came down the chain (#1721)
        **(
            {"preferences": lines}
            if (lines := candidate.preference_lines() + nested.preference_lines())
            else {}
        ),
        # The terms the catalog declares for what the run loads (#2020)
        **({"licenses": found} if (found := plan_licenses(definition, nested)) else {}),
        "list_entries": entries,
        "cached_steps": cache_hits,
        "downloads_required": downloads_required(
            expanded, base_dir, candidate.workflow_dir, cache_dir, lookup_sizes
        ),
        "estimate": _hybrid_unpriced(
            expanded,
            # The first pass at each unseen shape lands after the floor (#1615)
            with_first_at_shape(
                _checked_estimate(
                    candidate,
                    arguments,
                    definition,
                    expanded,
                    entries,
                    device,
                    base_dir,
                    measured_entries=measured_entries,
                    observed=observed,
                    cached_steps=cache_hits,
                    total_steps=step_count,
                    observed_for_child=observed_for_child,
                    price_child=nested.price,
                ),
                definition,
                arguments,
                device,
                seen_shapes,
            ),
        ),
    }


# How deep the plan follows a composition into its children's children; a
# cycle is validation's to refuse, this only bounds the walk
_MAX_NESTING = 8


class _Nested:
    """The children `workflow`'s expansion for `arguments` composes, each
    opened at the tier that expansion hands down (Workflow.composed_child) -
    so the plan reads a 'preference:' step one level down or more the way
    the run resolves it: its line, and a price for a child with no figure of
    its own (#1721). Each child is opened once per plan."""

    def __init__(self, workflow, arguments, device, observed_for_child, depth=0):
        self.workflow = workflow
        self.arguments = arguments
        self.device = device
        self.observed_for_child = observed_for_child
        self.depth = depth
        self._opened = {}

    def _child(self, path, step_arguments):
        """(child, its expansion, its _Nested) or None when it cannot be
        opened or expanded - what the other readers already report."""
        if self.depth >= _MAX_NESTING:
            return None
        key = (path, json.dumps(step_arguments or {}, sort_keys=True, default=repr))
        if key not in self._opened:
            try:
                child = self.workflow.composed_child(path, self.arguments)
                child_arguments = step_arguments or None
                child_expanded = child.expanded_definition(child_arguments)
                self._opened[key] = (
                    child,
                    child_expanded,
                    _Nested(
                        child,
                        child_arguments,
                        self.device,
                        self.observed_for_child,
                        self.depth + 1,
                    ),
                )
            except Exception as e:
                logger.debug(f"Composed child {path} not opened for the plan: {e}")
                self._opened[key] = None
        return self._opened[key]

    def preference_lines(self):
        """Each composed child's preference lines, nested ones included,
        each named by the child path it was resolved in."""
        lines = []
        for path, step_arguments in sub_workflow_paths(
            self.workflow.expanded_definition(self.arguments)
        ):
            opened = self._child(path, step_arguments)
            if opened is None:
                continue
            child, _, nested = opened
            for line in child.preference_lines() + nested.preference_lines():
                lines.append(f"in {path}: {line}")
        return list(dict.fromkeys(lines))

    def price(self, path, step_arguments):
        """The estimate of one composed child from what it composes, or None."""
        opened = self._child(path, step_arguments)
        if opened is None:
            return None
        child, child_expanded, nested = opened
        definition = child.workflow_definition
        try:
            return estimate(
                definition,
                child_expanded,
                list_entries(
                    definition,
                    {"variables": child.folded_variables(nested.arguments) or {}},
                ),
                self.device,
                os.path.dirname(os.path.abspath(child.file_spec)),
                child.workflow_dir,
                measured_entries=list_entries(
                    definition, {"variables": effective_variables(definition)}
                ),
                observed_for_child=self.observed_for_child,
                price_child=nested.price,
            )
        except Exception as e:
            logger.debug(f"Composed child {path} not priced: {e}")
            return None


def _hybrid_unpriced(expanded, estimate):
    """`estimate` with its minutes withdrawn when a step generates under
    `experimental_hybrid_windows` (#1188, EXPERIMENTAL): its time is windows
    times steps of forwards plus host transfers, which no template's history
    or scaling measures, so any figure would be a guess. A real cost model
    waits on its promotion."""
    from .pipeline_processors.h3_rules import HYBRID_WINDOWS_INPUT

    hybrid = any(
        isinstance(step.get("arguments"), dict)
        and step["arguments"].get(HYBRID_WINDOWS_INPUT) is not None
        for _, _, step, _, _ in references.iter_steps(
            expanded.get("steps"), key="pipeline"
        )
        if isinstance(step, dict)
    )
    if not hybrid or not isinstance(estimate, dict):
        return estimate
    unpriced = {
        key: None for key in estimate if key == "minutes" or key.endswith("_minutes")
    }
    estimate = {k: v for k, v in estimate.items() if k != "observed_runs"}
    return {
        **estimate,
        **unpriced,
        "basis": UNKNOWN,
        "unpriced_reason": (
            f"{HYBRID_WINDOWS_INPUT} is experimental: its time is one forward "
            f"per window per step plus the host-RAM transfers, which no "
            f"template's history or scaling measures"
        ),
    }


def _checked_estimate(
    candidate,
    arguments,
    definition,
    expanded,
    entries,
    device,
    base_dir,
    *,
    measured_entries,
    observed,
    cached_steps,
    total_steps,
    observed_for_child,
    price_child=None,
):
    """`estimate` for the run, floored, for a checked chain, at what the
    same chain unchecked quotes plus what checking adds (#1334).

    A checked chain's history and the same chain's unchecked history are
    separate buckets (`check` and `retries` are cost drivers). A thin checked
    bucket from a fast box tempers below the curated figure, while the
    unchecked shape with no history quotes the curated one at full
    authority, so a checked chain could quote no more than the same chain
    unchecked. The floor is the unchecked twin's own quote - its own
    expansion and its own history, exactly what validating it returns -
    plus the worst-case extra the check carries (the re-rolls and the words
    passes: the curated checked figure less the curated unchecked one).
    That extra is positive whenever the chain is checked, so a checked chain
    always quotes strictly more than its unchecked twin. The higher of the
    checked quote and the floor is quoted, with `scaled` still naming the
    checked worst case and saying the floor was taken."""

    def quote(shape, block):
        return estimate(
            definition,
            shape,
            entries,
            device,
            base_dir,
            candidate.workflow_dir,
            measured_entries=measured_entries,
            observed=block,
            cached_steps=cached_steps,
            total_steps=total_steps,
            observed_for_child=observed_for_child,
            price_child=price_child,
        )

    result = quote(
        expanded,
        _observed_block(observed, arguments, definition, expanded, entries, device),
    )
    if result.get("minutes") is None or not _chain_is_checked(definition, expanded):
        return result
    unchecked = _unchecked_arguments(definition, arguments)
    if unchecked is None:
        return result
    try:
        twin_expanded = candidate.expanded_definition(unchecked)
        if _chain_is_checked(definition, twin_expanded):
            return result
        # A fixed block is this run's own history, so the twin has none
        twin_block = (
            _observed_block(
                observed, unchecked, definition, twin_expanded, entries, device
            )
            if callable(observed)
            else None
        )
        twin = quote(twin_expanded, twin_block)
        extra = (quote(expanded, None).get("minutes") or 0) - (
            quote(twin_expanded, None).get("minutes") or 0
        )
    except Exception:
        logger.warning("No unchecked floor for the checked chain", exc_info=True)
        return result
    if twin.get("minutes") is None or extra <= 0:
        return result
    floor = round(twin["minutes"] + extra, 1)
    if floor <= result["minutes"]:
        return result
    note = (
        f"floored at the same chain unchecked ({_shown_minutes(twin['minutes'])} "
        f"min) plus its worst case ({_shown_minutes(round(extra, 1))} min); this "
        f"box's checked history alone quoted {_shown_minutes(result['minutes'])} min"
    )
    return {
        **result,
        "minutes": floor,
        "cached_minutes": _cached_minutes(floor, cached_steps, total_steps),
        "scaled": "; ".join(part for part in (result.get("scaled"), note) if part),
    }


def _chain_is_checked(definition, expanded):
    """Whether the workflow's one chain may re-roll or words-check at
    `expanded`'s variables - what the worst case adds to its quote."""
    variables = (expanded or {}).get("variables") or {}
    words_minutes, _ = words_check_term(definition, variables)
    return _chain_retries(definition, variables) > 0 or bool(words_minutes)


def output_only(doc):
    """Remove from a workflow definition, in place, every key that cannot
    change the generated output (#905): the documentation keys, each
    variable constraint's reason, and each step result's placement keys.
    Returns `doc`."""
    for key in DOCUMENTATION_KEYS:
        doc.pop(key, None)
    constraints = doc.get("variable_constraints")
    if isinstance(constraints, dict):
        for rule in constraints.values():
            if isinstance(rule, dict):
                for key in CONSTRAINT_DOCUMENTATION_KEYS:
                    rule.pop(key, None)
    for step in doc.get("steps") or []:
        result = step.get("result") if isinstance(step, dict) else None
        if isinstance(result, dict):
            for key in PLACEMENT_RESULT_KEYS:
                result.pop(key, None)
    return doc


def _canonical_digest(doc):
    # default=repr: a realized 'constant:' can be any Python value, and the
    # fingerprint only needs it to be stable, not round-trippable
    serialized = json.dumps(
        same_number(doc),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=repr,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def child_work_digest(path, base_dir, workflow_dir):
    """The digest of a composed child's work: its file with `output_only`
    applied, so editing a child's cost or documentation leaves the parent's
    fingerprint alone. None when the file cannot be read; a file that is not
    a JSON object is digested as bytes."""
    raw = read_sub_workflow(path, base_dir, workflow_dir)
    if raw is None:
        return None
    try:
        child = json.loads(raw)
    except ValueError:
        child = None
    if not isinstance(child, dict):
        return hashlib.sha256(raw).hexdigest()
    return _canonical_digest(output_only(child))


def fingerprint(expanded, definition, annotations=None):
    """SHA-256 over the expanded definition with everything that is not
    work removed: the seed wherever it sits, and whatever `output_only`
    removes.

    `definition` is the workflow as written, consulted for whether the
    top-level seed named a variable - if it did, that variable's folded
    value is the seed too and is blanked at its source. `annotations` is
    what realization recorded beside the copy; its sub-workflow digests go
    into the hash, since a composed child edited between the quote and the
    call is different work the parent's text cannot show - build_plan
    passes them as `child_work_digest`s.
    """
    doc = copy.deepcopy(expanded)
    if annotations and annotations.get("sub_workflows"):
        doc["__sub_workflows__"] = dict(annotations["sub_workflows"])
    doc.pop("seed", None)
    output_only(doc)
    written_seed = definition.get("seed")
    name = references.ref_name(references.VARIABLE, written_seed)
    if name is not None:
        variables = doc.get("variables")
        if isinstance(variables, dict) and name in variables:
            variables[name] = None
    for step in doc.get("steps") or []:
        if isinstance(step, dict):
            step.pop("seed", None)
            pipeline = step.get("pipeline")
            if isinstance(pipeline, dict):
                pipeline.pop("seed", None)
    return FINGERPRINT_PREFIX + _canonical_digest(doc)
