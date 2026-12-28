"""
Trust gate for workflow files: validation of classes, imports, and arguments
an untrusted (default) workflow may name without --trust-workflows.
"""

import os
import re
from .security import UntrustedWorkflowError


# The environment variable a parent process sets to hand its --trust-workflows
# choice down to a spawned worker subprocess - multiprocessing's 'spawn' start
# method launches a fresh interpreter that inherits os.environ, the same way
# DW_PROMPT_DIR reaches the worker (see dw/serve.py)
TRUST_WORKFLOWS_ENV_VAR = "DW_TRUST_WORKFLOWS"

# Dotted type/pre_load_modules references that resolve under one of these
# top-level packages are treated as part of the diffusers ecosystem the tool
# already assumes, and are allowed even for an untrusted workflow - everything
# else requires --trust-workflows. This is the dependency set pyproject.toml
# declares for exactly this purpose ("Quantization backends - config_objects.py
# loads them dynamically"), plus the framework packages workflows target
# directly, plus 'dw' itself - a workflow's own community_pipelines component
# lives in this package, not a third party one
TRUSTED_TOP_LEVEL_PACKAGES = (
    "diffusers",
    "torch",
    "torchvision",
    "transformers",
    "accelerate",
    "peft",
    "sdnq",
    "torchao",
    "optimum",  # optimum-quanto
    "gguf",
    "bitsandbytes",
    "dw",
)


# What an untrusted workflow may name as a class. The package allowlist above
# is necessary but not sufficient: every '*_type' value is a class the run
# constructs or calls from_pretrained on with the workflow's own arguments,
# and a class defined inside an allowed package can still do anything in its
# constructor - start a process, open a file for writing. So a class reached
# untrusted must also be one of the kinds below, each of which is a
# checkpoint-loading component or plain data. Each base is (module, name) and
# is matched by identity through sys.modules: a class can only subclass a
# base whose module is already imported, so nothing is imported to check,
# and a package that is not installed simply contributes no bases.
CONSTRUCTIBLE_BASE_CLASSES = (
    # diffusers: models, pipelines, schedulers, quantization configs
    ("diffusers.models.modeling_utils", "ModelMixin"),
    ("diffusers.pipelines.pipeline_utils", "DiffusionPipeline"),
    ("diffusers.modular_pipelines.modular_pipeline", "ModularPipeline"),
    ("diffusers.schedulers.scheduling_utils", "SchedulerMixin"),
    ("diffusers.quantizers.quantization_config", "QuantizationConfigMixin"),
    # transformers: models, tokenizers, processors, quantization configs
    ("transformers.modeling_utils", "PreTrainedModel"),
    ("transformers.tokenization_utils_base", "PreTrainedTokenizerBase"),
    ("transformers.processing_utils", "ProcessorMixin"),
    ("transformers.feature_extraction_utils", "FeatureExtractionMixin"),
    ("transformers.image_processing_base", "ImageProcessingMixin"),
    ("transformers.utils.quantization_config", "QuantizationConfigMixin"),
    # torchao quantization configs (quant_type); sdnq's SDNQConfig is a
    # diffusers QuantizationConfigMixin and is accepted through that
    ("torchao.core.config", "AOBaseConfig"),
)

# Modules whose classes are the libraries' auto-dispatch factories
# (AutoPipelineFor*, transformers' Auto*): they have no base in common with
# what they dispatch to, construct nothing themselves, and load only through
# from_pretrained - whose remote-code arguments are gated separately
# (require_trusted_from_pretrained_arguments)
CONSTRUCTIBLE_FACTORY_MODULES = (
    "diffusers.pipelines.auto_pipeline",
    "transformers.models.auto.",
)

# Reference and condition descriptions (MiniMaxH3ImageReference,
# LTX2VideoCondition, ...) are dataclasses with no base of their own. A
# dataclass's generated __init__ only assigns its fields, so one defined in
# these packages is plain data - unless it adds a __post_init__, which runs
# arbitrary code; those are accepted only once reviewed and listed below
CONSTRUCTIBLE_DATACLASS_PACKAGES = (
    "diffusers.pipelines.",
    "diffusers.modular_pipelines.",
)
REVIEWED_POST_INIT_DATACLASSES = (
    # __post_init__ only defaults fps to a module constant
    "diffusers.modular_pipelines.minimax_h3.references.MiniMaxH3VideoReference",
)

# attn_processor_type names an attention processor, constructed with no
# arguments. They share no base class; diffusers defines them in its models
# package, named '...Processor' (or '...Processor2_0'). Their constructors
# record configuration, except that one (LTX2VideoVaeNeighborhoodNattenProcessor)
# fetches a kernel from the Hub - from a repo diffusers hardcodes, never one
# its arguments name, and only when DIFFUSERS_DISABLE_REMOTE_CODE is unset
# (see dw/kernel_availability.py)
_ATTENTION_PROCESSOR_NAME = re.compile(r"Processor(\d+_\d+)?$")
_ATTENTION_PROCESSOR_PACKAGE = "diffusers.models."


def _constructible_bases():
    import sys

    bases = []
    for module_name, class_name in CONSTRUCTIBLE_BASE_CLASSES:
        module = sys.modules.get(module_name)
        base = getattr(module, class_name, None) if module is not None else None
        if isinstance(base, type):
            bases.append(base)
    return tuple(bases)


def is_constructible_class(cls) -> bool:
    """Whether an untrusted workflow may name `cls` as a type to construct.

    True for a subclass of CONSTRUCTIBLE_BASE_CLASSES, a class defined in
    CONSTRUCTIBLE_FACTORY_MODULES, a dataclass defined in
    CONSTRUCTIBLE_DATACLASS_PACKAGES with no unreviewed __post_init__, or a
    diffusers attention processor. See the comments on each for why.
    """
    import dataclasses

    if not isinstance(cls, type):
        return False
    # Real inheritance only: issubclass would also honour an ABC's register()
    # and __subclasshook__, and AOBaseConfig is an ABC
    bases = _constructible_bases()
    if any(base in cls.__mro__ for base in bases):
        return True
    module = getattr(cls, "__module__", None)
    if not isinstance(module, str):
        return False
    qualified = f"{module}.{cls.__qualname__}"
    if any(
        module == prefix.rstrip(".") or module.startswith(prefix)
        for prefix in CONSTRUCTIBLE_FACTORY_MODULES
    ):
        return True
    if dataclasses.is_dataclass(cls) and module.startswith(
        CONSTRUCTIBLE_DATACLASS_PACKAGES
    ):
        return (
            getattr(cls, "__post_init__", None) is None
            or qualified in REVIEWED_POST_INIT_DATACLASSES
        )
    return module.startswith(_ATTENTION_PROCESSOR_PACKAGE) and bool(
        _ATTENTION_PROCESSOR_NAME.search(cls.__name__)
    )


def require_constructible_class(name: str, cls, what: str) -> None:
    """Refuse a class an untrusted workflow may not construct.

    Raises:
        UntrustedWorkflowError: If untrusted and `cls` is not
            is_constructible_class
    """
    if workflows_are_trusted() or is_constructible_class(cls):
        return
    raise UntrustedWorkflowError(
        f"Refusing to load {what} '{name}': an untrusted workflow may only "
        f"name a model, pipeline, scheduler, tokenizer, processor, "
        f"quantization config, auto-pipeline/auto-model factory, attention "
        f"processor or reference/condition dataclass from the diffusers "
        f"ecosystem, and '{getattr(cls, '__module__', '?')}."
        f"{getattr(cls, '__qualname__', '?')}' is none of these - its "
        f"constructor could run anything with the workflow's arguments. Pass "
        f"--trust-workflows if you trust this workflow's source."
    )


def set_trust_workflows(trusted: bool) -> None:
    """Record the process-wide --trust-workflows choice.

    Called once at CLI/server startup, before any workflow loads. A spawned
    worker subprocess reads the same choice back from the environment
    variable this sets, rather than needing it passed as an argument.
    """
    os.environ[TRUST_WORKFLOWS_ENV_VAR] = "1" if trusted else "0"


def workflows_are_trusted() -> bool:
    """Whether the process has been told to trust workflow files fully.

    Defaults to untrusted (False) when nothing has set the flag, which is
    the secure default for any code path that loads a workflow without
    going through the CLI/server startup that calls set_trust_workflows().
    """
    return os.environ.get(TRUST_WORKFLOWS_ENV_VAR) == "1"


def _top_level_package(dotted_name: str) -> str:
    return dotted_name.split(".", 1)[0]


def require_trusted_dotted_name(dotted_name: str, what: str) -> None:
    """Refuse a dotted-name import outside the diffusers ecosystem unless
    the workflow is trusted.

    Args:
        dotted_name: The module.path.Name a workflow supplied
        what: Short phrase naming what kind of value this was ('a *_type
            value', 'a config_type value', ...), for the error message

    Raises:
        UntrustedWorkflowError: If untrusted and the name is outside
            TRUSTED_TOP_LEVEL_PACKAGES
    """
    if workflows_are_trusted():
        return

    top_level = _top_level_package(dotted_name)
    if top_level in TRUSTED_TOP_LEVEL_PACKAGES:
        return

    raise UntrustedWorkflowError(
        f"Refusing to load {what} '{dotted_name}': it imports the "
        f"'{top_level}' module, which is outside the ecosystem "
        f"({', '.join(TRUSTED_TOP_LEVEL_PACKAGES)}) this workflow is "
        f"allowed to reach untrusted. Loading a workflow JSON file can "
        f"execute arbitrary Python - see docs/SECURITY.md. Pass "
        f"--trust-workflows if you trust this workflow's source."
    )


def require_trusted_pre_load_modules(module_names) -> None:
    """Refuse a pre_load_modules entry outside the diffusers ecosystem
    unless the workflow is trusted.

    pre_load_modules exists to run a module's import-time registration
    side effects - sdnq registering its quantization method with diffusers
    is the pattern the bundled example workflows use - so an in-ecosystem
    module name is allowed the same way an in-ecosystem dotted type
    reference is; anything else requires trust.

    Raises:
        UntrustedWorkflowError: If untrusted and any name is outside
            TRUSTED_TOP_LEVEL_PACKAGES
    """
    for module_name in module_names or []:
        require_trusted_dotted_name(module_name, "pre_load_modules entry")


REMOTE_CODE_ARGUMENTS = ("trust_remote_code", "custom_pipeline")

# Loader keywords that say where a download is written or how the Hub is
# reached: `cache_dir` and `local_dir` put a repo's files in any directory
# the server can write, `proxies` and `mirror` route the request through a
# host the workflow names. Refused untrusted wherever a block's keys become
# a loader's keyword arguments
LOADER_REDIRECT_ARGUMENTS = ("cache_dir", "local_dir", "proxies", "mirror")

# A single-file checkpoint's original config, by either spelling. diffusers opens
# the file it names, or fetches the URL with requests itself, past the host
# policy (dw/outbound.py)
ORIGINAL_CONFIG_ARGUMENTS = ("original_config", "original_config_file")

# The blocks of a pipeline definition whose keys are passed to a loader as
# keyword arguments: from_pretrained's, and a modular pipeline's
# load_components', which hands each to every component's from_pretrained. An
# object's constructor takes `from_arguments` the same way
LOADER_ARGUMENT_BLOCKS = (
    "from_pretrained_arguments",
    "load_components",
    "from_arguments",
)


def require_trusted_from_pretrained_arguments(
    arguments, what: str, block: str = "from_pretrained_arguments"
) -> None:
    """Refuse loader arguments that make diffusers/transformers download and
    execute Python from the Hub, or that redirect the download, unless the
    workflow is trusted.

    `trust_remote_code: true` runs a repo's own modeling code; `custom_pipeline`
    fetches a pipeline module from the Hub (or a local path) and imports it.
    Both are arbitrary code chosen by the workflow file, reached without any
    importlib call of ours - so the importlib gate alone would leave them open.
    A modular pipeline's `load_components` block passes its keys to every
    component's from_pretrained, so it is gated as `from_pretrained_arguments`
    is. LOADER_REDIRECT_ARGUMENTS and ORIGINAL_CONFIG_ARGUMENTS are refused in
    either.

    Args:
        arguments: The from_pretrained_arguments or load_components block
        what: The component being loaded, for the error message
        block: The block's own name, for the error message

    Raises:
        UntrustedWorkflowError: If untrusted and any such argument is set
    """
    if workflows_are_trusted() or not isinstance(arguments, dict) or not arguments:
        return
    for key in REMOTE_CODE_ARGUMENTS:
        if arguments.get(key):
            raise UntrustedWorkflowError(
                f"Refusing to load {what}: its {block} set "
                f"'{key}', which downloads and executes Python from the model "
                f"repository. Loading a workflow JSON file can execute arbitrary "
                f"Python - see docs/SECURITY.md. Pass --trust-workflows if you "
                f"trust this workflow's source."
            )
    for key in LOADER_REDIRECT_ARGUMENTS:
        if arguments.get(key) is not None:
            raise UntrustedWorkflowError(
                f"Refusing to load {what}: its {block} set '{key}', which "
                f"says where on the server a download is written or which "
                f"host it is fetched through - see docs/SECURITY.md. Pass "
                f"--trust-workflows if you trust this workflow's source."
            )
    for key in ORIGINAL_CONFIG_ARGUMENTS:
        if arguments.get(key) is not None:
            raise UntrustedWorkflowError(
                f"Refusing to load {what}: its {block} set '{key}', which "
                f"diffusers reads from any file or URL the server can reach - "
                f"see docs/SECURITY.md. Pass --trust-workflows if you trust "
                f"this workflow's source."
            )


# The keys of a `loras` entry an untrusted workflow may set. dw reads four
# itself; every other key is a keyword argument to diffusers'
# load_lora_weights (adapters.load_loras), and that loader takes the Hub
# download's own: `use_safetensors` false reads a pickle, `cache_dir` writes
# the download to any directory on the server, `proxies` routes the request.
# So the keys are listed rather than the refusals (SE-F066)
LORA_ENTRY_KEYS = frozenset(
    {
        "model_name",
        "adapter_name",
        "scale",
        "alpha",
        "weight_name",
        "subfolder",
        "revision",
    }
)


def _require_lora_weight_file(index, lora) -> None:
    """A loras entry's `weight_name` and `subfolder` name a safetensors file
    inside the repo. The ending is matched as diffusers matches it, exactly:
    any other spelling ('.SAFETENSORS') is read there as a pickle."""
    from .security import SecurityError, validate_weight_name

    for key in ("weight_name", "subfolder"):
        value = lora.get(key)
        if value is None:
            continue
        try:
            validate_weight_name(value, None, key)
        except (SecurityError, ValueError) as e:
            raise UntrustedWorkflowError(f"Refusing loras[{index}]: {e}") from e
    name = lora.get("weight_name")
    if name is not None and not name.endswith(".safetensors"):
        raise UntrustedWorkflowError(
            f"Refusing loras[{index}]: its weight_name '{name}' does not end "
            f"in '.safetensors', and any other file is read as a pickle. Pass "
            f"--trust-workflows if you trust this workflow's source."
        )


def require_trusted_lora_entries(loras) -> None:
    """Refuse a `loras` entry carrying a loader keyword outside
    LORA_ENTRY_KEYS unless the workflow is trusted.

    Raises:
        UntrustedWorkflowError: If untrusted and an entry sets another key
    """
    if workflows_are_trusted() or not isinstance(loras, list):
        return
    for index, lora in enumerate(loras):
        if not isinstance(lora, dict):
            continue
        _require_lora_weight_file(index, lora)
        for key in sorted(set(lora) - LORA_ENTRY_KEYS, key=str):
            raise UntrustedWorkflowError(
                f"Refusing loras[{index}]: it sets '{key}', which is passed "
                f"to the LoRA loader as a keyword argument. An untrusted "
                f"workflow may set only "
                f"{', '.join(sorted(LORA_ENTRY_KEYS))} - see docs/SECURITY.md. "
                f"Pass --trust-workflows if you trust this workflow's source."
            )


# What an untrusted `ip_adapter` may set, for the reason LORA_ENTRY_KEYS gives:
# the rest are keyword arguments to diffusers' load_ip_adapter
IP_ADAPTER_KEYS = frozenset(
    {
        "model_name",
        "weight_name",
        "subfolder",
        "scale",
        "image_encoder_folder",
        "revision",
    }
)


def require_trusted_ip_adapter(definition) -> None:
    """Refuse an `ip_adapter` that sets a loader keyword outside
    IP_ADAPTER_KEYS unless the workflow is trusted.

    Raises:
        UntrustedWorkflowError: If untrusted and it sets another key
    """
    if workflows_are_trusted() or not isinstance(definition, dict):
        return
    for key in sorted(set(definition) - IP_ADAPTER_KEYS, key=str):
        raise UntrustedWorkflowError(
            f"Refusing ip_adapter: it sets '{key}', which is passed to the IP "
            f"adapter loader as a keyword argument. An untrusted workflow may "
            f"set only {', '.join(sorted(IP_ADAPTER_KEYS))} - see "
            f"docs/SECURITY.md. Pass --trust-workflows if you trust this "
            f"workflow's source."
        )


def require_trusted_block(block, what: str) -> None:
    """Refuse a pipeline definition that reaches for remote code: its loader
    blocks (`_require_trusted_loaders`), then a TASK_REMOTE_CODE_ARGUMENTS key
    anywhere else in it, such as the arguments its `generate()` takes.

    Raises:
        UntrustedWorkflowError: If untrusted and any block sets a remote-code
            key or names a pre_load_modules entry outside the ecosystem
    """
    _require_trusted_loaders(block, what)
    require_trusted_call_arguments(block, what)


def require_trusted_call_arguments(arguments, what: str) -> None:
    """Refuse a call whose arguments set a TASK_REMOTE_CODE_ARGUMENTS key
    anywhere, unless the workflow is trusted. For the arguments a workflow
    gives a pipeline, a model's generate() or a constructor.

    Raises:
        UntrustedWorkflowError: If untrusted and any such key is set
    """
    if workflows_are_trusted():
        return
    found = remote_code_arguments(arguments)
    if found:
        path, key = found[0]
        where = ".".join(str(part) for part in path)
        raise UntrustedWorkflowError(
            f"Refusing to run {what}: it sets '{key}' (at '{where}'), which "
            f"downloads and executes Python from a model repository, so it "
            f"needs trusted workflows - see docs/SECURITY.md. Pass "
            f"--trust-workflows if you trust this workflow's source."
        )


def require_plain_text(value, what: str) -> None:
    """Refuse an object or a list where a model is given text, unless the
    workflow is trusted. transformers takes one as chat messages, and opens the
    path or URL an image or audio part of a message names.

    Raises:
        UntrustedWorkflowError: If untrusted and the value is not plain text
    """
    if workflows_are_trusted() or not isinstance(value, (dict, list, tuple)):
        return
    raise UntrustedWorkflowError(
        f"Refusing {what}: it must be text, not {type(value).__name__} - a model "
        f"reads that as chat messages, whose parts can name any file or URL. "
        f"Pass --trust-workflows if you trust this workflow's source."
    )


def _require_trusted_loaders(block, what: str) -> None:
    """require_trusted_from_pretrained_arguments over a whole definition:
    every nested block's from_pretrained_arguments, so a gate that covers a
    block added later without enumerating it. A `pre_load_modules` list is
    put to require_trusted_pre_load_modules wherever it sits, so validate,
    submit and the worker's pre-release check refuse what the loader would
    (#1511).

    Raises:
        UntrustedWorkflowError: If untrusted and any block sets a remote-code
            key or names a pre_load_modules entry outside the ecosystem
    """
    if not isinstance(block, dict):
        return
    for name in LOADER_ARGUMENT_BLOCKS:
        require_trusted_from_pretrained_arguments(block.get(name), what, name)
    for key, value in block.items():
        if key == "pre_load_modules" and isinstance(value, list):
            require_trusted_pre_load_modules(
                [name for name in value if isinstance(name, str)]
            )
        if key == "loras":
            require_trusted_lora_entries(value)
        if key == "ip_adapter":
            require_trusted_ip_adapter(value)
        if isinstance(value, dict):
            _require_trusted_loaders(value, key)
        elif isinstance(value, list):
            for entry in value:
                _require_trusted_loaders(entry, key)


# generate() arguments that load and run code from the Hub. transformers'
# generate() hands `custom_generate` (a repo id) to load_custom_generate, which
# downloads that repo's custom_generate/generate.py and executes it in place of
# the built-in decoding loop; `trust_remote_code` is what lets it. A task that
# passes a workflow's generate_kwargs through reaches that with no from_pretrained
# call for require_trusted_from_pretrained_arguments to see
GENERATE_REMOTE_CODE_ARGUMENTS = ("custom_generate", "trust_remote_code")


def require_trusted_generate_arguments(arguments, what: str) -> None:
    """Refuse generate() arguments that download and execute Python from the
    Hub unless the workflow is trusted.

    Args:
        arguments: The generate_kwargs block a workflow supplied
        what: The task or call being configured, for the error message

    Raises:
        UntrustedWorkflowError: If untrusted and any of
            GENERATE_REMOTE_CODE_ARGUMENTS is set
    """
    if workflows_are_trusted() or not isinstance(arguments, dict):
        return
    for key in GENERATE_REMOTE_CODE_ARGUMENTS:
        if arguments.get(key):
            raise UntrustedWorkflowError(
                f"Refusing to run {what}: its generate_kwargs set '{key}', which "
                f"downloads and executes Python from a Hub repository, so it "
                f"needs trusted workflows - see docs/SECURITY.md. Pass "
                f"--trust-workflows if you trust this workflow's source."
            )


# Every argument name above, wherever in a task step's arguments it sits. A
# task hands only the arguments it names to a load or a generate() call, so a
# top-level `trust_remote_code` on generate_speech was dropped rather than
# obeyed - but it validated clean, as did the nested forms the task refused
# only at run (GHSA-hhfj-p9xj-xjmr). Refused at validate and in Task.run for
# every command, so no task can grow a path that forwards one ungated
TASK_REMOTE_CODE_ARGUMENTS = tuple(
    dict.fromkeys(REMOTE_CODE_ARGUMENTS + GENERATE_REMOTE_CODE_ARGUMENTS)
)


def remote_code_arguments(value, path=()):
    """Every (path, key) under `value` - a step's arguments, walked through
    nested objects and lists - where a TASK_REMOTE_CODE_ARGUMENTS key is set.
    `path` ends with the key itself."""
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key in TASK_REMOTE_CODE_ARGUMENTS and item:
                found.append((path + (key,), key))
            else:
                found.extend(remote_code_arguments(item, path + (key,)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found.extend(remote_code_arguments(item, path + (index,)))
    return found


def _remote_code_task_message(command, path, key):
    where = ".".join(str(part) for part in path)
    return (
        f"Refusing to run task '{command}': its arguments set '{key}' (at "
        f"'{where}'), which downloads and executes Python from a Hub "
        f"repository, so it needs trusted workflows - see docs/SECURITY.md. "
        f"Pass --trust-workflows if you trust this workflow's source"
    )


def require_trusted_task_arguments(command, arguments) -> None:
    """Refuse a task step whose arguments set a TASK_REMOTE_CODE_ARGUMENTS key
    anywhere, unless the workflow is trusted.

    Raises:
        UntrustedWorkflowError: If untrusted and any such key is set
    """
    if workflows_are_trusted():
        return
    found = remote_code_arguments(arguments)
    if found:
        path, key = found[0]
        raise UntrustedWorkflowError(_remote_code_task_message(command, path, key))


def refuse_unused_task_remote_code(command, arguments) -> None:
    """For a kwargs task that loads no Hub code from its arguments: the trust
    gate's refusal when untrusted, and a plain ValueError when trusted for a
    top-level TASK_REMOTE_CODE_ARGUMENTS key it would otherwise drop
    silently - looking as if it took effect (#1121, #1133).

    Raises:
        UntrustedWorkflowError: If untrusted and any such key is set
        ValueError: If trusted and such a key is set at the top level
    """
    require_trusted_task_arguments(command, arguments)
    given = [name for name in TASK_REMOTE_CODE_ARGUMENTS if arguments.get(name)]
    if given:
        names = " or ".join(map(repr, given))
        raise ValueError(
            f"{command} takes no {names} argument - it loads no Hub code from "
            "its arguments, so the setting would have no effect. Drop it"
        )


# The step keys whose block carries arguments a loaded pipeline is called with
PIPELINE_STEP_KEYS = ("pipeline", "pipeline_reference")


def task_remote_code_errors(workflow_definition, source_indices=None):
    """require_trusted_task_arguments as a validate pass, over the
    substituted, expanded definition: every remote-code key in a task step's
    arguments, as [{path, message}], so the run is refused before it queues."""
    from .references import iter_steps, render_path

    if workflows_are_trusted():
        return []
    errors = []
    for _, _, task, source, where in iter_steps(
        workflow_definition.get("steps"), source_indices, "task"
    ):
        command = task.get("command")
        for path, key in remote_code_arguments(task.get("arguments"), ("arguments",)):
            errors.append(
                {
                    "path": render_path(("steps", source, "task") + path),
                    "message": f"{_remote_code_task_message(command, path[1:], key)}"
                    f"{where}.",
                }
            )
    return errors


def pipeline_remote_code_errors(workflow_definition, source_indices=None):
    """require_trusted_block over each step that runs a pipeline, its own or
    one an earlier step loaded (`pipeline_reference`), as a validate pass: the
    gate the worker runs before a load (workflow_probes.require_trusted_steps),
    so the same message, as [{path, message}] at the step's pipeline path
    (#1410)."""
    from .references import iter_steps, render_path

    if workflows_are_trusted():
        return []
    errors = []
    for kind in PIPELINE_STEP_KEYS:
        for _, _, block, source, where in iter_steps(
            workflow_definition.get("steps"), source_indices, kind
        ):
            try:
                require_trusted_block(block, "pipeline")
            except UntrustedWorkflowError as e:
                errors.append(
                    {
                        "path": render_path(("steps", source, kind)),
                        "message": f"{e}{where}",
                    }
                )
    return errors
