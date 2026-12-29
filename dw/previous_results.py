import copy
import logging
from collections.abc import Mapping
from itertools import product

import torch

from . import references
from .arguments import (
    build_objects,
)
from .for_each import cross_entry_key, render_path
from .step_cache import reference_resolves_to

logger = logging.getLogger("dw")

# Maximum number of iterations to prevent resource exhaustion
MAX_ITERATIONS = 10000


def argument_seed(arguments, default=None):
    """The seed one call runs under: its generator's (the pipeline's own
    'seed' over the step's), else a `seed` argument, else `default`."""
    if not isinstance(arguments, Mapping):
        return default
    generator = arguments.get("generator")
    if isinstance(generator, torch.Generator):
        return generator.initial_seed()
    seed = arguments.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool):
        return seed
    return default


def get_iterations(argument_template, previous_results, base_dir=None):
    """Generate argument combinations using previous task results.

    Takes a template of arguments and expands any references to previous results
    into all possible combinations of those results.

    Args:
        argument_template: Dict or list containing argument definitions
        previous_results: Dict of results from previously executed steps
        base_dir: The workflow file's directory, which its own files may be
            read from

    Returns:
        List of argument dictionaries, one for each possible combination
    """
    # An 'inputs' list is already one iteration per entry. The static check
    # (previous_result_reference_errors) accepts a reference inside one, so the
    # run must resolve it too rather than hand the task the literal string:
    # a reference entry is one iteration per result it names, and an object
    # entry expands exactly as an 'arguments' template would
    if isinstance(argument_template, list):
        iterations = []
        for entry in argument_template:
            if references.is_ref(references.PREVIOUS_RESULT, entry):
                iterations.extend(
                    get_previous_results(
                        previous_results,
                        references.ref_name(references.PREVIOUS_RESULT, entry),
                    )
                )
            elif isinstance(entry, dict):
                iterations.extend(get_iterations(entry, previous_results, base_dir))
            else:
                iterations.append(entry)
            if len(iterations) > MAX_ITERATIONS:
                raise ValueError(
                    f"Too many iterations generated: more than {MAX_ITERATIONS} "
                    f"from an 'inputs' list. Consider splitting it across steps."
                )
        return iterations

    # Find any references to previous results in the template
    # Returns dict of {arg_key: result_reference}
    result_refs = find_previous_result_refs(argument_template)

    # If no references found, return the template as-is
    if not result_refs:
        logger.debug("No result references found in template")
        # Shallow copy: realize_args may have already loaded large media
        # (PIL images, full video frame lists) into the template, so a deep
        # copy would multiply memory use. Contract: iteration dicts may only
        # be mutated at the top level (key pop/assign); nested values are
        # shared across iterations and must never be mutated in place.
        return [dict(argument_template)]

    logger.debug(f"Found {len(result_refs)} result references: {result_refs}")

    # Create a dictionary mapping each reference path to its possible values
    # Example: {('image',): [img1, img2], ('prompt',): ['text1', 'text2']}
    ref_results = {
        ref_path: list(get_previous_results(previous_results, ref_value))
        for ref_path, ref_value in result_refs.items()
    }

    # Generate all possible combinations of argument values
    keys = list(ref_results.keys())
    iterations = []

    # Guard the cartesian product BEFORE building it - the product's size is
    # known from the reference counts, and checking after the loop would only
    # report the resource exhaustion it exists to prevent
    combinations = 1
    for key in keys:
        combinations *= len(ref_results[key])
    if combinations > MAX_ITERATIONS:
        raise ValueError(
            f"Too many iterations generated: {combinations} exceeds maximum of {MAX_ITERATIONS}. "
            f"This usually indicates too many previous_result references creating a cartesian product. "
            f"Consider reducing the number of multi-value results or splitting into multiple steps."
        )

    # Use itertools.product to create cartesian product of all possible values
    # Example: if ref_results has 2 images and 2 prompts, creates 4 combinations
    for values in product(*[ref_results[k] for k in keys]):
        # Create fresh shallow copy of template for each combination.
        # Nested values (e.g. loaded PIL images, video frame lists) are
        # shared across iterations, not deep-copied, to avoid multiplying
        # media memory usage by the iteration count. Contract: iteration
        # dicts may only be mutated at the top level (key pop/assign);
        # nested values must never be mutated in place.
        arguments = dict(argument_template)

        # Replace each reference with its actual value
        for path, value in zip(keys, values):
            # Handle nested dictionary properties
            # If value is dict and contains the key we're looking for, use that property
            key = path[-1]
            arguments = substitute_at_path(
                arguments,
                path,
                value[key] if isinstance(value, dict) and key in value else value,
            )

        # Now that the media exists, build the objects that were waiting for it -
        # a reference constructed from a step's output rather than from a file
        iterations.append(build_objects(arguments, base_dir))

    logger.debug(f"Generated {len(iterations)} argument combinations")
    return iterations


def get_previous_results(previous_results, previous_result_name):
    """Retrieve results or specific properties from previous tasks.

    Args:
        previous_results: Dict of results from previous steps
        previous_result_name: String identifying the result, optionally with property
                            Format: "step_name" or "step_name.property_name"

    Returns:
        List of results or specific properties from the referenced step
    """
    # Step names are unrestricted strings and may themselves contain dots
    # (e.g. "v1.0"), so resolve against the known step names rather than
    # blindly splitting on the first/only ".".

    # Exact match: the whole reference is a known step name, no property.
    if previous_result_name in previous_results:
        logger.debug(f"Getting all artifacts from result {previous_result_name}")
        return _as_frame_lists(previous_results[previous_result_name].get_artifacts())

    if "." not in previous_result_name:
        raise _not_found(previous_results, previous_result_name)

    # Find the longest known step name the reference resolves to, and treat
    # the remainder as the property name. The exact-match case returned
    # above, so every name reaching here is a strict '<name>.' prefix.
    result_name = max(
        (
            name
            for name in previous_results
            if reference_resolves_to(previous_result_name, name)
        ),
        key=len,
        default=None,
    )

    if result_name is None:
        raise _not_found(previous_results, previous_result_name)

    property_name = previous_result_name[len(result_name) + 1 :]
    logger.debug(f"Getting property {property_name} from result {result_name}")
    return _as_frame_lists(
        previous_results[result_name].get_artifact_properties(property_name)
    )


def _as_frame_lists(artifacts):
    """The artifacts a reference hands on, with a saved chain's frames as a list.

    A chain step's video, once saved, holds a SavedFrames that decodes the
    file it wrote only when a frame is asked for (#667). Every consumer
    downstream - the video tasks' frame accessor, pair_audio, a pipeline's
    `video` argument, encode_video - takes a list of frames, so this is the
    one place the lazy sequence becomes one, on the way into the step that
    names it. The stored result keeps its SavedFrames: a chain nobody reads
    never decodes, and Result.retainable still sees what it was built from.
    """
    from .media_types import AudioVideo
    from .pipeline_processors.chain_spill import SavedFrames

    handed = []
    for artifact in artifacts:
        if isinstance(artifact, SavedFrames):
            artifact = artifact.as_list()
        elif isinstance(artifact, AudioVideo) and isinstance(
            artifact.frames, SavedFrames
        ):
            artifact = copy.copy(artifact)
            artifact.frames = artifact.frames.as_list()
        handed.append(artifact)
    return handed


def resolve_chain_lists(step_action, previous_results):
    """Resolve a pipeline chain's `prompts`, `lines` and `keystone_images`
    against previous results.

    These lists are not part of the step's argument template, so the cartesian
    pass that expands `previous_result:` everywhere else never reaches them.
    That matters for a chain whose opening segment is written by a different
    step from the ones that continue it - a continuation prompt declares a video
    reference the first segment does not have.

    Each key is either a list whose entries resolve independently (one value per
    entry, never multiplying iterations; a reference that produced several
    artifacts uses the first), or one `previous_result:<step>.<key>` string
    naming a JSON list of strings - how a `narration_lines` step hands on its
    `prompts` and `lines`. A `lines` list with no reference in it is left to
    the run as written. `keystone_images` (#1308 Amendment 1) resolves the
    same way to images (`_resolve_image_list`).

    The resolved lists are left on the step action (`chain_prompts`,
    `chain_lines`, `chain_keystone_images`) for run_chain to pick up, and
    nothing happens at all for a pipeline without them.
    """
    definition = getattr(step_action, "pipeline_definition", None)
    if not isinstance(definition, dict):
        return

    chain = definition.get("chain", None) or {}
    prompts = chain.get("prompts", None)
    if prompts:
        if isinstance(prompts, str) and not references.is_ref(
            references.PREVIOUS_RESULT, prompts
        ):
            raise ValueError(
                "chain 'prompts' must be a list with one prompt per segment, "
                f"got the string {prompts!r}"
            )
        step_action.chain_prompts = _resolve_chain_list(
            step_action, "prompts", prompts, previous_results
        )

    lines = chain.get("lines", None)
    if lines and (
        isinstance(lines, str)
        or any(references.is_ref(references.PREVIOUS_RESULT, e) for e in lines)
    ):
        step_action.chain_lines = _resolve_chain_list(
            step_action, "lines", lines, previous_results
        )

    images = chain.get("keystone_images", None)
    if images and (
        isinstance(images, str)
        or any(references.is_ref(references.PREVIOUS_RESULT, e) for e in images)
    ):
        step_action.chain_keystone_images = _resolve_image_list(
            step_action, images, previous_results
        )


# The name the per-segment prompts alone were resolved under
resolve_chain_prompts = resolve_chain_lists


def _resolve_chain_list(step_action, key, value, previous_results):
    """One chain key's resolved list: a whole-list reference, or its entries."""
    if isinstance(value, str):
        if not references.is_ref(references.PREVIOUS_RESULT, value):
            return value  # a variable left over is the run's to refuse
        artifacts = get_previous_results(
            previous_results, references.ref_name(references.PREVIOUS_RESULT, value)
        )
        found = artifacts[0] if artifacts else None
        if not isinstance(found, list) or not all(isinstance(e, str) for e in found):
            # No step label here: run_step is the one labeller, and
            # step_action.name is the model's name, not the step's
            raise ValueError(
                f"Chain '{key}' reference '{value}' must name a list of strings, "
                f"got {found!r}"
            )
        return list(found)

    resolved = []
    for entry in value:
        if references.is_ref(references.PREVIOUS_RESULT, entry):
            artifacts = get_previous_results(
                previous_results, references.ref_name(references.PREVIOUS_RESULT, entry)
            )
            if not artifacts:
                raise ValueError(f"Chain {key} reference '{entry}' produced no result")
            if len(artifacts) > 1:
                logger.warning(
                    f"Chain {key} reference '{entry}' produced {len(artifacts)} "
                    f"results - using the first"
                )
            entry = artifacts[0]
        resolved.append(entry)
    return resolved


def _first_image(artifact):
    """One image out of what a reference hands on: the first of a list (an
    image step's `images`, one per for_each entry), else the artifact."""
    return artifact[0] if isinstance(artifact, list) and artifact else artifact


def _resolve_image_list(step_action, value, previous_results):
    """A chain's `keystone_images` resolved: one `previous_result:` naming a
    list of images (an image step's `images`, or a for_each step's results,
    one image each - the first per entry), or a list whose reference entries
    each resolve to their first image. What is not an image is the run's to
    refuse (ChainConfig)."""
    if isinstance(value, str):
        if not references.is_ref(references.PREVIOUS_RESULT, value):
            return value
        artifacts = get_previous_results(
            previous_results, references.ref_name(references.PREVIOUS_RESULT, value)
        )
        if len(artifacts) == 1 and isinstance(artifacts[0], list):
            artifacts = artifacts[0]
        if not artifacts:
            raise ValueError(
                f"Chain 'keystone_images' reference '{value}' produced no images"
            )
        return [_first_image(artifact) for artifact in artifacts]
    resolved = _resolve_chain_list(
        step_action, "keystone_images", value, previous_results
    )
    return [_first_image(entry) for entry in resolved]


def find_previous_result_refs(arguments):
    """Find all values in an argument structure that reference previous results.

    A reference is written either as a value with the `previous_result:` prefix, or
    as the step name a 'from_previous_result' object description is built from. Both
    are found at any depth: an argument that takes a constructed object holds it
    inside a list - MiniMax-H3's 'references' - so the reference is nested rather
    than sitting at the top of the arguments.

    Args:
        arguments: Dictionary of argument definitions

    Returns:
        Dict mapping the path of each reference to the result name it names. A path
        is the tuple of keys and list indices that reaches the value, so a top-level
        {'image': 'previous_result:step1'} comes back as {('image',): 'step1'}
    """
    found = {}
    _collect_refs(arguments, (), found)
    return found


def _collect_refs(value, path, found):
    """Walk an argument structure, collecting every reference by its path.

    The object description names its step bare, the way it would name a
    file - the prefix would only repeat what the key already says - and is
    not read for a prefixed spelling.
    """
    for where, name, _ in references.iter_previous_result_references(
        value, descend_into_from=False, path=path
    ):
        found[where] = name


def substitute_at_path(container, path, value):
    """A copy of container with value placed at path.

    Only the containers along the path are copied. Everything beside them stays
    shared, which is the same contract the top-level copy keeps: iterations share
    their nested values, so a substitution deep in one must not be visible in the
    others.

    Args:
        container: The dict or list to substitute into
        path: Tuple of keys and indices reaching the value to replace
        value: What to put there

    Returns:
        The copied container
    """
    key = path[0]
    replacement = (
        value if len(path) == 1 else substitute_at_path(container[key], path[1:], value)
    )

    if isinstance(container, list):
        copied = list(container)
        copied[key] = replacement
        return copied

    copied = dict(container)
    copied[key] = replacement
    return copied


class StepResults(dict):
    """The run's results, which also remembers every step that produced one.

    `release_unreferenced_results` deletes a result the moment no remaining
    step references it, so by the time a misspelled reference fails, the
    steps that ran are gone from the dict and the error printed
    'Available results: []' on a run where several steps had completed
    (T015). Keeping the names - not the results, which is the whole point of
    releasing them - costs nothing and is the one thing that diagnostic
    needed.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.completed_steps = list(self.keys())

    def __setitem__(self, key, value):
        if key not in self.completed_steps:
            self.completed_steps.append(key)
        super().__setitem__(key, value)


def _not_found(previous_results, previous_result_name):
    """The error a reference that names nothing raises.

    Names what is there as well as what was asked for: the gap between them
    is the fix, and on a long run it is the only thing standing between a
    typo and another 40 minutes of GPU. A step whose result
    `release_unreferenced_results` has already dropped is still named, under
    "Earlier steps that ran" (from `completed_steps`), so a typo is still
    checked against every step that ran.
    """
    message = (
        f"Previous result '{previous_result_name}' not found. "
        f"Available results: {list(previous_results.keys())}"
    )
    released = [
        name
        for name in getattr(previous_results, "completed_steps", ())
        if name not in previous_results
    ]
    if released:
        message += (
            f". Earlier steps that ran: {released} - their results were "
            f"released because no remaining step references them"
        )
    return KeyError(message)


def previous_result_reference_errors(workflow_definition, source_indices=None):
    """Every 'previous_result:' reference that names no earlier step.

    References resolve lazily, one step at a time, so a reference naming a
    step that does not exist is only discovered when execution reaches it -
    after everything before it has run. On a workflow whose steps are
    generation steps that is 40 minutes of GPU spent to learn about a typo
    a read of the file would have caught (T005). The names are all in the
    definition, so this is answerable before anything runs.

    The definition handed here has already been substituted and expanded,
    so every reference in it is literal; a 'variable:' still spelled out is
    one nothing resolved and is left alone.

    `source_indices`, when given, is the source step index of each step -
    expansion of a 'for_each' group turns one written step into several, and
    the path an error carries has to be one the author can find in the file
    they wrote.
    """
    errors = []
    seen = []
    # `where` names which expansion it was: the source path alone points at
    # the one step the author wrote, and every member reports the same path
    for _, step, _, source, where in references.iter_steps(
        workflow_definition.get("steps"), source_indices
    ):
        name = step.get("name")
        found = {}
        _collect_reference_paths(step, (), found)
        for path, reference in sorted(found.items(), key=lambda item: str(item[0])):
            if any(reference_resolves_to(reference, name) for name in seen):
                continue
            # A sibling entry later in the list is cross_entry_reference_errors'
            # to report, with the fix that applies (#1101)
            if cross_entry_key(reference, name) is not None:
                continue
            location = render_path(("steps", source) + path)
            errors.append(
                {
                    "path": location,
                    "message": (
                        f"previous_result '{reference}'{where} names no earlier "
                        f"step. Steps available here: {seen}"
                    ),
                }
            )
        if isinstance(name, str):
            seen.append(name)
    return errors


def cross_entry_reference_errors(workflow_definition, source_indices=None):
    """Every for_each member that reads another entry of its own list (#1101).

    `expand_for_each` rewrites a bare reference to the member's own group
    (`shot` inside `shot@b`) to the same key, but a literal
    `previous_result:shot@a` inside `shot@b` - spliced in through `item:` or
    written out - passed validation and made the list's order part of its
    meaning (#509, #813). Entries of one list can't read each other: the only
    member-to-member read is same-key pairing (`refine@a` reading `shot@a`).
    Another group over the same list reading another key (`trim@b` reading
    `shot@a`) is a read from outside the group - every `shot@*` has run
    before any `trim@*` - and stays legal, as do steps after the group and
    `gather:`.

    Both spellings, the 'previous_result:' prefix and 'from_previous_result',
    with or without a '.property'. Membership is read off the member names
    (`for_each.cross_entry_key`), so nothing else from the expansion is
    needed beyond the source indices the paths use.
    """
    errors = []
    for _, step, _, source, _ in references.iter_steps(
        workflow_definition.get("steps"), source_indices
    ):
        name = step.get("name")
        if not isinstance(name, str):
            continue
        found = {}
        _collect_reference_paths(step, (), found)
        for path, reference in sorted(found.items(), key=lambda item: str(item[0])):
            key = cross_entry_key(reference, name)
            if key is None:
                continue
            errors.append(
                {
                    "path": render_path(("steps", source) + path),
                    "message": (
                        f"previous_result '{reference}' in member '{name}' reads "
                        f"another entry ('{key}') of the same for_each list. "
                        f"Entries of one list can't read each other. Generate "
                        f"'{key}' in its own run and pass its file to this one "
                        f"as an output: reference (guide: for_each)."
                    ),
                }
            )
    return errors


def _collect_reference_paths(value, path, found):
    """Every literal previous-result reference under `value`, by JSON path.

    Both spellings: the 'previous_result:' prefix on a string, and the
    'from_previous_result' key of a constructed object, which names a step
    without the prefix. A key whose value is a 'variable:' reference is
    one nothing resolved, and is left alone.
    """
    for where, name, via in references.iter_previous_result_references(
        value, descend_into_from=False, path=path
    ):
        if via == "key" and references.is_ref(references.VARIABLE, name):
            continue
        found[where] = name


def selected_field(step_data, selected):
    """The manifest/step_end 'selected' block for a step's Result.selected.

    Carries the winning position and score always; adds 'entry' - the
    for_each member name ('shot@b') - only when the step's 'candidates'
    argument was built from a gather: reference, recoverable at this point
    only because step_data still holds the post-for_each-expansion,
    pre-argument-resolution reference strings (dw/for_each.py's _gather()).
    """
    if selected is None:
        return None

    field = dict(selected)
    candidates = step_data.get("task", {}).get("arguments", {}).get("candidates")
    if isinstance(candidates, list):
        position = selected.get("position")
        if isinstance(position, int) and 0 <= position < len(candidates):
            candidate = candidates[position]
            entry = references.ref_name(references.PREVIOUS_RESULT, candidate)
            if entry is not None:
                field["entry"] = entry
    return field


def release_unreferenced_results(results, remaining_refs):
    """Drop results no remaining reference can resolve to.

    A reference resolves to a result whose name it equals or extends with a
    property ('step.mask'), so any result that is such a prefix stays. Saved
    artifacts are already on disk - holding every intermediate image and frame
    list in RAM until the workflow ends is what OOMs long chains.
    """
    for name in [
        n
        for n in results
        if not any(reference_resolves_to(ref, n) for ref in remaining_refs)
    ]:
        logger.debug(f"Releasing result: {name}")
        del results[name]
