"""The host RAM a workflow declares it needs, and the refusal when a host can
never hold it (#1227).

A workflow's top-level `host_ram_gb` (a number, or a `variable:` a
`presets.tier` bundle sets) is the figure; `with_margin` is the margin the
host-RAM gate keeps over any projected peak. Admission refuses a run whose
declaration plus margin exceeds the machine's total RAM (`host_too_small`),
and a `preference:` resolution skips a target for the same verdict
(dw/preferences.py), so the two never disagree.

One need is read off the run instead of declared (#1905): on Apple silicon a
component SDNQ quantizes as it loads is held whole, unquantized, in the memory
the host and the accelerator share, so `host_too_small` also refuses a run with
such a component, no quantized-cache entry for it, and weights the machine
cannot hold. What each component loads and whether the cache has it are the
loader's own answers (dw/quantized_cache.py). It is a floor (the largest component alone), so it refuses only
what could not have loaded.

Admission and the preference resolver ask `composed_too_small`, which asks
the same of every composed child (#2148).

It lives outside `dw/server/` because the engine's preference resolver reads
it; `dw/server/host_ram_need.py` (the projected peak) and `dw/server/pool.py`
(the dispatch gate) import it from here.
"""

import contextvars
import copy
import json
import logging
import struct
from types import SimpleNamespace

from . import get_device_type, quantized_cache
from .arguments import realize_args
from .component_load import choose_names
from .component_switch import settle_component_switches
from .hub_outage import resolve_commit
from .pipeline_processors.config_objects import (
    create_quantization_config,
    get_quantization_configuration,
)
from .plan_children import composing_steps
from .plan_downloads import read_modular_index
from .presets import effective_variables
from .security import validate_path
from .variables import VariableNotFoundError, replace_variables

# The share of a projected peak the gate keeps free above it, and its floor.
# A recorded committed peak is the largest of readings taken at phase
# boundaries (dw/worker.py's _on_event) and on a timer between them
# (host_memory.CommittedPeakSampler), not a high-water mark - committed
# memory has none to read - so a transient between two readings (a
# component's weights staged before its old copy is freed) is not in it and
# the peak is a lower bound. The RSS peak it replaced hid this: ru_maxrss
# counted ~80 GB of checkpoint page cache on an H3 run (#869)
HOST_RAM_MARGIN_FRACTION = 0.10
HOST_RAM_MARGIN_MIN_MB = 2048

_DTYPE_KEYS = ("torch_dtype", "dtype")

logger = logging.getLogger("dw")


def with_margin(peak_mb):
    """`peak_mb` with the gate's margin over it."""
    return peak_mb + max(peak_mb * HOST_RAM_MARGIN_FRACTION, HOST_RAM_MARGIN_MIN_MB)


def declared_mb(definition, arguments=None):
    """The host RAM (MB) the definition declares for the run (`host_ram_gb`,
    a number or a `variable:` reference a presets bundle sets), or None when
    it declares none or the figure does not resolve to a positive number
    (#1227)."""
    if not isinstance(definition, dict) or "host_ram_gb" not in definition:
        return None
    variables = effective_variables(definition, arguments)
    try:
        value = replace_variables({"v": definition["host_ram_gb"]}, variables)["v"]
    except VariableNotFoundError:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        return None
    return float(value) * 1024.0


def _resolved(value, variables):
    try:
        return replace_variables({"v": value}, variables).get("v")
    except VariableNotFoundError:
        return None


def _quantized_loads(definition, variables):
    """(candidate, cacheable, cache_dir) for every component a pipeline step
    has SDNQ quantize as it loads: a modular pipeline's
    `load_components.quantization_config`, or a component's own
    `quantization_config` beside its `from_pretrained_arguments`. The
    candidate is the loader's own (dw/quantized_cache.py), built from the
    definition instead of a live pipeline."""
    for step in definition.get("steps") or []:
        pipeline = step.get("pipeline") if isinstance(step, dict) else None
        if not isinstance(pipeline, dict):
            continue
        # a component this run switched off is neither sized nor counted
        pipeline = settle_component_switches(pipeline, variables)
        try:
            yield from _modular_loads(pipeline, variables)
        except Exception as e:
            logger.warning(f"Could not read the components a step loads: {e}")
        for name, block in pipeline.items():
            if not isinstance(block, dict) or not _is_sdnq(
                _resolved(block.get("quantization_config"), variables)
            ):
                continue
            try:
                yield from _component_loads(name, block, variables)
            except Exception as e:
                logger.warning(f"Could not read how {name} loads: {e}")


def _is_sdnq(definition):
    if not isinstance(definition, dict):
        return False
    configuration = definition.get("configuration")
    if not isinstance(configuration, dict):
        return False
    return str(configuration.get("config_type", "")).endswith("SDNQConfig")


def _realized(values):
    """The type and dtype names in `values` loaded, as the run loads them."""
    values = copy.deepcopy(values)
    realize_args(values)
    return values


def _component_loads(name, block, variables):
    block = _resolved(block, variables) or {}
    arguments = block.get("from_pretrained_arguments") or {}
    arguments = {
        **arguments,
        **_realized({k: arguments[k] for k in _DTYPE_KEYS if k in arguments}),
        "quantization_config": get_quantization_configuration(
            _realized({"quantization_config": block["quantization_config"]})
        ),
    }
    repo = arguments.pop("model_name", None)
    if repo:
        candidate, cacheable = quantized_cache.component_candidate(
            name, None, repo, arguments
        )
        yield candidate, cacheable, candidate.cache_dir


def _modular_loads(pipeline, variables):
    load = (pipeline.get("configuration") or {}).get("load_components")
    load = _resolved(load, variables)
    if not isinstance(load, dict):
        return
    quantization = load.get("quantization_config")
    if not isinstance(quantization, dict):
        return
    # per component, so a `default` entry reaches every component it names none
    # for; a component some other backend quantizes stays named, as None
    if not any(_is_sdnq(config) for config in quantization.values()):
        return
    arguments = {
        **load,
        **_realized({k: load[k] for k in _DTYPE_KEYS if k in load}),
        "quantization_config": {
            name: (
                create_quantization_config(_realized({"config": config})["config"])
                if _is_sdnq(config)
                else None
            )
            for name, config in quantization.items()
        },
    }
    source = _resolved(pipeline.get("from_pretrained_arguments"), variables) or {}
    repo = source.get("model_name")
    index = (
        read_modular_index(repo, source.get("revision"), source.get("cache_dir"), False)
        if repo
        else None
    )
    index = {
        name: value[2]
        for name, value in (index or {}).items()
        if isinstance(value, list) and len(value) == 3 and isinstance(value[2], dict)
    }
    # the specs the pipeline reads off its index; with none cached, a stand-in
    # in the subfolder of each component the quantization config names
    specs = {
        name: _component_spec(source, name, indexed)
        for name, indexed in (
            index.items() or ((n, None) for n in quantization if n != "default")
        )
    }
    # load_components() skips a component already on the pipeline: one with
    # its own block or shared from an earlier step is attached before it runs.
    # A `workflow` filter needs the blocks class, which validation never
    # loads, so the gate chooses as if there were none: a wider set, so it
    # can refuse more than the load would quantize, never less
    registered = set(pipeline.get("reused_components") or [])
    registered.update(
        n
        for n, block in pipeline.items()
        if isinstance(block, dict) and "from_pretrained_arguments" in block
    )
    names = choose_names(specs, arguments.get("names"), None, registered)
    for candidate in quantized_cache.sdnq_candidates(names, specs, arguments):
        yield candidate, True, candidate.cache_dir or source.get("cache_dir")


def _component_spec(source, name, indexed):
    """The spec a modular pipeline reads for component `name`, before
    `load_components`' own overrides: its entry in the repository's
    `modular_model_index.json` (a null source stays null, so load_components()
    never picks it), or with no index cached a stand-in in the subfolder of
    the component's own name."""
    repo, revision = source.get("model_name"), source.get("revision")
    if indexed is None:
        indexed = {"pretrained_model_name_or_path": repo, "subfolder": name}
    return SimpleNamespace(
        pretrained_model_name_or_path=indexed.get("pretrained_model_name_or_path"),
        subfolder=indexed.get("subfolder"),
        revision=indexed.get("revision") or revision,
        variant=indexed.get("variant"),
        default_creation_method="from_pretrained",
        type_hint=None,
        load_id=None,
    )


# The cap the safetensors library applies to a header.
_MAX_HEADER_BYTES = 100_000_000
_FLOAT_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}
_DTYPE_BYTES = {"float64": 8, "float32": 4, "float16": 2, "bfloat16": 2}


def _loaded_mb(repo_folder, files, torch_dtype):
    """The memory (MB) the weights in these safetensors files take once loaded
    as `torch_dtype`, read from their headers: a float tensor is converted to
    it, anything else keeps its stored size."""
    target = _DTYPE_BYTES.get(str(torch_dtype).strip("{}").removeprefix("torch."))
    total = 0
    for path in files:
        with open(validate_path(path, repo_folder), "rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            if length > _MAX_HEADER_BYTES:
                raise ValueError(
                    f"safetensors header of {length} bytes exceeds {_MAX_HEADER_BYTES}"
                )
            header = json.loads(f.read(length))
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            start, end = tensor["data_offsets"]
            stored = _FLOAT_BYTES.get(tensor["dtype"])
            total += (end - start) * (target / stored if target and stored else 1)
    return total / (1024 * 1024)


def cold_quantize_too_large(definition, arguments, total_mb):
    """The refusal for a run that would quantize, on load, a component this
    Apple silicon host cannot hold unquantized, or None (#1905). No refusal
    for a component whose size cannot be read (not downloaded yet), one the
    quantized cache already holds, or on any other accelerator."""
    if not total_mb or not isinstance(definition, dict):
        return None
    if get_device_type() != "mps":
        return None
    variables = effective_variables(definition, arguments)
    for candidate, cacheable, cache_dir in _quantized_loads(definition, variables):
        name, repo = candidate.name, candidate.model_name
        subfolder = candidate.subfolder
        try:
            # pre-quantized weights in a local folder quantize nothing
            if not repo or candidate.variant or quantized_cache.is_local_path(repo):
                continue
            commit = resolve_commit(repo, candidate.revision, cache_dir, subfolder)
            if commit is None:
                continue
            if (
                cacheable
                and quantized_cache.enabled()
                and quantized_cache.has_entry(
                    quantized_cache.cache_root(), candidate, commit
                )
            ):
                continue
            files = quantized_cache.snapshot_weight_files(
                repo, commit, subfolder, cache_dir
            )
            if files is None:
                continue
            size = _loaded_mb(*files, candidate.torch_dtype)
        except Exception as e:
            logger.warning(f"Could not size the {name} load from {repo}: {e}")
            continue
        if with_margin(size) <= total_mb:
            continue
        weights = candidate.config_arguments.get("weights_dtype")
        return (
            f"this run quantizes the {name} of {repo} to {weights} as it loads, "
            f"with no quantized-cache entry for it: {size / 1024:.0f} GB of "
            "unquantized weights, which Apple silicon holds in the memory the "
            f"accelerator shares, and this host has {total_mb / 1024:.0f} GB in "
            "total. Point the component at pre-quantized weights (a local folder "
            "with no quantization_config) or run it on a larger host"
        )
    return None


def host_too_small(definition, arguments, total_mb):
    """The refusal for a run whose declared host RAM (with the gate's margin)
    exceeds the machine's total RAM - it could never start, however long it
    waited - or None. An observed peak only ever delays (#1227). A run with no
    declaration, or within it, is still refused for a load too large to
    quantize here (`cold_quantize_too_large`)."""
    declared = declared_mb(definition, arguments)
    if declared is None or not total_mb or with_margin(declared) <= total_mb:
        return cold_quantize_too_large(definition, arguments, total_mb)
    needed = with_margin(declared)
    return (
        f"this run declares about {declared / 1024:.0f} GB of host RAM "
        f"({needed / 1024:.0f} GB with the gate's margin) and this host has "
        f"{total_mb / 1024:.0f} GB in total; choose a lighter tier or weights "
        "dtype, or run it on a larger host"
    )


# A cycle is validation's to refuse; this only bounds the walk
_MAX_NESTING = 8
# The files whose children are being checked: expanding one resolves its
# 'preference:' steps, which asks this of their targets - itself, maybe
_walking = contextvars.ContextVar("host_ram_walking", default=frozenset())


def composed_too_small(definition, workflow, arguments, total_mb, depth=0):
    """`host_too_small` for `definition` and for every child `workflow`'s
    `workflow` steps run, each with the arguments that step hands it (#2148;
    `workflow` is the definition's own Workflow, or None): a child
    loads what it loads however it is reached. The first refusal, naming the
    step, or None. A child that cannot be opened or expanded refuses nothing -
    validation reports it."""
    message = host_too_small(definition, arguments, total_mb)
    if message or workflow is None or not total_mb or depth >= _MAX_NESTING:
        return message
    spec = getattr(workflow, "file_spec", None)
    if spec in _walking.get():
        return None
    token = _walking.set(_walking.get() | {spec})
    try:
        return _children_too_small(workflow, arguments, total_mb, depth)
    finally:
        _walking.reset(token)


def _children_too_small(workflow, arguments, total_mb, depth):
    try:
        expanded = workflow.expanded_definition(arguments)
    except Exception as e:
        logger.debug(f"Composed children not checked for host RAM: {e}")
        return None
    for step, path, step_arguments in composing_steps(expanded, include_builtin=True):
        try:
            child = workflow.composed_child(path, arguments)
            message = composed_too_small(
                child.workflow_definition,
                child,
                step_arguments or None,
                total_mb,
                depth + 1,
            )
        except Exception as e:
            logger.debug(f"Could not check the host RAM of {path}: {e}")
            continue
        if message:
            return f"step '{step}' runs {path}: {message}"
    return None
