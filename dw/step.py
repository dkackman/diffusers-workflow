import logging
import os
from . import references
from .argument_media import fetch_computed_urls
from .assets import asset_library, resolve_asset_reference
from .events import WorkflowCancelled, get_context
from .location_checks import refuse_computed_arguments
from .pipeline_processors.pipeline import Pipeline
from .introspection import missing_task_argument_message, missing_task_arguments
from .result import Result
from .previous_results import argument_seed, get_iterations, resolve_chain_lists
from .runs import output_root, resolve_output_reference
from .tasks.task import Task
from .workspace import resolve_workspace

logger = logging.getLogger("dw")


def _check_required_arguments(command, arguments):
    """Refuse a task whose required arguments are not all present, in the
    validator's wording rather than Python's."""
    if not isinstance(arguments, dict):
        # An 'inputs' list template - consumed whole, no names to miss
        return
    missing = missing_task_arguments(command, arguments)
    if missing:
        message = missing_task_argument_message(command, missing, arguments)
        raise ValueError(message[0].upper() + message[1:])


class Step:
    """
    Represents a single step in a workflow execution.
    Manages execution of pipelines, tasks, or sub-workflows with their configurations.
    """

    def __init__(
        self,
        step_definition,
        default_seed,
        workflow_definition=None,
        consumed_by_normalizer=False,
        audio_replaced_downstream=False,
        workflow_seed=None,
        base_dir=None,
    ):
        """Initialize step with its configuration and seed value.

        workflow_definition, when given, is the original (unsubstituted)
        definition of the workflow this step belongs to - embedded metadata
        carries it so a saved image can be reopened as the workflow that
        made it.

        consumed_by_normalizer is whether a later step resets this result's
        level (normalize_audio/match_levels) before anything ships it - see
        step_cache.normalized_downstream and audio_qc.py's headroom checks.

        audio_replaced_downstream is whether a later pair_audio replaces this
        result's audio track (step_cache.audio_replaced_downstream, #800).

        workflow_seed is the run's own seed, embedded beside the step's
        when the two differ."""
        self.step_definition = step_definition
        self.workflow_definition = workflow_definition
        self.consumed_by_normalizer = consumed_by_normalizer
        self.audio_replaced_downstream = audio_replaced_downstream
        self.iteration = None
        # The workflow file's directory, which its own files may be read from
        self.base_dir = base_dir

        self.workflow_seed = workflow_seed
        # Get step-specific seed or use default if not specified
        self.default_seed = self.step_definition.get("seed", default_seed)
        logger.debug(f"Initialized step: {self.name} with seed: {self.default_seed}")

    @property
    def name(self):
        return self.step_definition.get("name", "unknown")

    def run(self, previous_results, previous_pipelines, step_action):
        """
        Execute the step's action with all possible argument combinations.

        Args:
            previous_results: Results from previous steps, used for argument generation
            previous_pipelines: Previously created pipelines that might be referenced
            step_action: The actual action to execute (Pipeline/Task/Workflow)
        """
        try:
            step_name = self.step_definition["name"]
            logger.debug(f"Starting execution of step: {step_name}")

            # Create result container with any special configuration from step definition
            # This handles how results should be saved/processed
            result = Result(
                self.step_definition.get("result", {}),
                consumed_by_normalizer=self.consumed_by_normalizer,
            )
            # What a non-finite artifact's refusal names as its source (#2018)
            if isinstance(step_action, Task):
                result.source = f"task '{step_action.name}'"

            # Collect metadata for embedding if enabled
            result_def = self.step_definition.get("result", {})
            if result_def.get("embed_metadata", False):
                metadata = self._collect_metadata()
                result.set_metadata(metadata)

            # Log what type of action we're executing (Pipeline/Task/Workflow)
            action_type = type(step_action).__name__
            logger.info(f"Running {action_type} {step_name}:{step_action.name}...")

            # A chained pipeline's per-segment prompts live outside the argument
            # template, so they are resolved here rather than by the pass below
            resolve_chain_lists(step_action, previous_results)

            # Get all possible argument combinations for this step
            # This expands any references to previous results into concrete values
            iterations = get_iterations(
                step_action.argument_template, previous_results, self.base_dir
            )
            logger.debug(f"Generated {len(iterations)} argument combinations")

            # The metadata above was read from the definition, where an
            # argument may still be a 'previous_result:' reference - now that
            # the iterations exist, record what the step actually ran with
            if result.metadata is not None:
                _realize_metadata_arguments(result.metadata, iterations)
                # ... and by then an 'asset:'/'output:' reference is the
                # server path it resolved to, which a shared file must not
                # carry (#1880)
                if "arguments" in result.metadata:
                    result.metadata["arguments"] = shareable_arguments(
                        result.metadata["arguments"]
                    )

            # Execute the action for each set of arguments
            if not iterations:
                logger.warning(f"Step {step_name} has no iterations to execute")
                return result

            run_context = get_context()
            outer_replaced = run_context.audio_replaced_downstream
            run_context.audio_replaced_downstream = self.audio_replaced_downstream
            try:
                self._run_iterations(
                    run_context,
                    step_name,
                    step_action,
                    iterations,
                    previous_pipelines,
                    result,
                )
            finally:
                run_context.audio_replaced_downstream = outer_replaced

            logger.debug(f"Successfully completed step: {step_name}")
            return result
        except WorkflowCancelled:
            logger.info(f"Step {self.name} cancelled")
            raise
        except Exception as e:
            # One log line with the full traceback - callers decide handling.
            # (Configuration, I/O, runtime and unexpected errors all logged and
            # re-raised identically, so one clause replaces the old four)
            iteration = getattr(self, "iteration", None)
            where = f"iteration {iteration} of " if iteration else ""
            logger.error(
                f"{type(e).__name__} in {where}step {self.name}: {e}",
                exc_info=True,
            )
            raise

    def _run_iterations(
        self,
        run_context,
        step_name,
        step_action,
        iterations,
        previous_pipelines,
        result,
    ):
        """Run the action once per argument set, adding each to `result`."""
        # A chain resume tells a fan-out's finished iteration (rendered in
        # full) from a lone chain with nothing left to render (refused)
        step_action.chain_fan_out = len(iterations) > 1
        seeds = []
        for i, arguments in enumerate(iterations, 1):
            run_context.check_cancelled()
            logger.debug(
                f"Running iteration {i}/{len(iterations)} with arguments: {arguments}"
            )
            run_context.emit(
                "iteration_start",
                step=step_name,
                iteration=i,
                total_iterations=len(iterations),
            )
            self.iteration = i
            # A required argument that never arrived - because it was left
            # out, or because a variable or an earlier step resolved to
            # nothing - used to reach Python and come back as
            # "resample_audio() missing 1 required positional argument:
            # 'audio'", which names the calling convention rather than the
            # workflow. The static pass in validation_errors refuses the
            # literal case first; this is the backstop it cannot see (#141)
            if isinstance(step_action, Task):
                _check_required_arguments(step_action.command, arguments)
                action = {"command": step_action.command, "arguments": arguments}
                refuse_computed_arguments({"task": action}, self.base_dir)
                arguments = fetch_computed_urls(arguments)
            elif isinstance(step_action, Pipeline):
                action = {"arguments": arguments}
                refuse_computed_arguments({"pipeline": action}, self.base_dir)
                arguments = fetch_computed_urls(arguments, videos=True)
            # Read before the run, which may consume a 'seed' argument
            used = argument_seed(arguments, self.default_seed)
            iteration_result = step_action.run(arguments, previous_pipelines)
            result.add_result(iteration_result)
            # A sub-workflow's arguments name the child's variables, so only
            # the child knows the seed its result was made under (#1765)
            if isinstance(getattr(step_action, "result_seed", None), (int, list)):
                used = step_action.result_seed
            for seed in used if isinstance(used, list) else [used]:
                if seed is not None and seed not in seeds:
                    seeds.append(seed)
        self._record_seed(result, seeds)

    def _record_seed(self, result, seeds):
        """Record the seed(s) the iterations ran under, in the embedded
        metadata too: the step's inherited seed is not what a 'pipeline.seed'
        or a sub-workflow's own seed rendered with (#1765). Saving happens
        after the step, so the metadata is still open."""
        if not seeds:
            return
        result.seed = seeds[0] if len(seeds) == 1 else seeds
        if result.metadata is None or "seed" not in result.metadata:
            return
        result.metadata["seed"] = result.seed
        if self.workflow_seed is not None and self.workflow_seed != result.seed:
            result.metadata["workflow_seed"] = self.workflow_seed

    def _collect_metadata(self):
        """Collect step metadata for embedding in saved images."""
        metadata = {"step_name": self.name}

        # The whole recipe, not just this step's slice of it - this is what
        # lets a gallery open an image as the workflow that produced it,
        # and the seed is what makes reopening it reproduce this exact image
        if self.workflow_definition is not None:
            metadata["workflow"] = self.workflow_definition
            metadata["seed"] = self.default_seed

        if "pipeline" in self.step_definition:
            pipeline_def = self.step_definition["pipeline"]
            pretrained_args = pipeline_def.get("from_pretrained_arguments", {})
            if "model_name" in pretrained_args:
                metadata["model_name"] = pretrained_args["model_name"]
            metadata["arguments"] = dict(pipeline_def.get("arguments", {}))

        elif "task" in self.step_definition:
            task_def = self.step_definition["task"]
            metadata["task_command"] = task_def.get("command", "unknown")
            metadata["arguments"] = dict(task_def.get("arguments", {}))

        return metadata


# What json.dumps can embed without falling back to str() - anything else
# (a PIL image, a tensor, a video's frames) keeps its reference in metadata
JSON_SCALARS = (str, int, float, bool)


def _realize_metadata_arguments(metadata, iterations):
    """Replace the embedded arguments with the values the step really ran with.

    Step metadata is collected from the definition, so an argument written as
    "previous_result:expand" is still a reference there - a gallery showing it
    would display the reference instead of the prompt the pipeline saw. The
    iterations hold the resolved values, so lift the JSON-safe ones back into
    the metadata. When iterations disagree (a step fanned out over several
    prior results) every distinct value is kept, in order.
    """
    arguments = metadata.get("arguments")
    if not arguments or not iterations:
        return

    for key in list(arguments):
        values = []
        for iteration in iterations:
            if not isinstance(iteration, dict) or key not in iteration:
                values = []
                break
            value = iteration[key]
            if not isinstance(value, JSON_SCALARS):
                values = []
                break
            if value not in values:
                values.append(value)
        if values:
            arguments[key] = values[0] if len(values) == 1 else values


def _spellings(path):
    """A directory as written and with its links resolved - a resolved
    reference carries the second, an argument may carry either."""
    absolute = os.path.abspath(os.path.expanduser(str(path)))
    return {absolute, os.path.realpath(absolute)}


def _private_roots():
    """The directories whose paths say whose machine this is: the home
    directory, the workspace, the asset libraries and the output root.
    Longest first, so a nested root is taken off before its parent."""
    roots = set()
    for name in (
        lambda: os.path.expanduser("~"),
        lambda: resolve_workspace().root,
        output_root,
        lambda: [root.root for root in asset_library().roots()],
    ):
        try:
            found = name()
        except Exception as e:
            logger.debug(f"Embedded metadata: a root could not be read: {e}")
            continue
        for path in found if isinstance(found, list) else [found]:
            if path:
                roots |= _spellings(path)
    # A home of '/' (a container's root user) would make every path private
    return sorted((r for r in roots if r != os.path.dirname(r)), key=len, reverse=True)


def _under(path, roots):
    return any(path == root or path.startswith(root + os.sep) for root in roots)


def _reference_for(path):
    """The `asset:` or `output:` reference that resolves to `path`, or None.
    Only a reference that resolves back to the same file is returned, so a
    name another library root shadows is not recorded as that other file."""
    real = os.path.realpath(path)
    candidates = []
    try:
        library = asset_library()
        root = library.root_for_path(real)
        if root is not None:
            name = os.path.relpath(real, os.path.realpath(root.root))
            candidates.append((references.ASSET, name, library))
        candidates.append(
            (
                references.OUTPUT,
                os.path.relpath(real, os.path.realpath(output_root())),
                None,
            )
        )
    except Exception as e:
        logger.debug(f"Embedded metadata: no reference for a path argument: {e}")
    for kind, name, library in candidates:
        reference = references.make_ref(kind, name.replace(os.sep, "/"))
        try:
            if kind == references.ASSET:
                resolved = resolve_asset_reference(reference, library=library)
            else:
                resolved = resolve_output_reference(reference)
        except Exception:
            continue
        if os.path.realpath(resolved) == real:
            return reference
    return None


def _shareable_string(value, roots):
    """A string argument as a shared file may carry it: a path under a
    private root becomes its reference, else its file name alone. Anything
    that is not such a path (a prompt, a URL, a path elsewhere) is kept."""
    if "\0" in value or not os.path.isabs(value):
        return value
    path = os.path.normpath(value)
    if not (_under(path, roots) or _under(os.path.realpath(path), roots)):
        return value
    return _reference_for(path) or os.path.basename(path)


def shareable_arguments(value, roots=None):
    """A step's realized arguments as its saved file may embed them (#1880).

    The realized arguments hold each `asset:`/`output:` reference as the
    absolute path it resolved to - `/Users/<name>/diffusers-workspace/...` -
    and `embed_metadata` writes them into a file meant to be shared. Every
    such path, at any depth, is mapped back to the reference that resolves
    to it; one with no reference keeps its file name only. A value JSON
    cannot hold is embedded as its `str()`, as before, with any private
    directory taken out of it. Scalars, prompts and URLs are untouched.
    """
    if roots is None:
        roots = _private_roots()
    if isinstance(value, dict):
        return {k: shareable_arguments(v, roots) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [shareable_arguments(item, roots) for item in value]
    if isinstance(value, str):
        return _shareable_string(value, roots)
    if value is None or isinstance(value, JSON_SCALARS):
        return value
    text = str(value)
    for root in roots:
        text = text.replace(root + os.sep, "")
    return text
