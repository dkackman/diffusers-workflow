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
cannot hold. It is a floor (the largest component alone), so it refuses only
what could not have loaded.

It lives outside `dw/server/` because the engine's preference resolver reads
it; `dw/server/host_ram_need.py` (the projected peak) and `dw/server/pool.py`
(the dispatch gate) import it from here.
"""

import json
import logging
import struct

from . import get_device_type, quantized_cache
from .hub_outage import _cached_file, resolve_commit
from .presets import effective_variables
from .security import validate_path
from .variables import VariableNotFoundError, replace_variables

# The share of a projected peak the gate keeps free above it, and its floor.
# A recorded committed peak is the largest of readings taken at phase
# boundaries (dw/worker.py's _on_event), not a high-water mark - committed
# memory has none to read - so a transient between two boundaries (a
# component's weights staged before its old copy is freed) is not in it and
# the peak is a lower bound. The RSS peak it replaced hid this: ru_maxrss
# counted ~80 GB of checkpoint page cache on an H3 run (#869)
HOST_RAM_MARGIN_FRACTION = 0.10
HOST_RAM_MARGIN_MIN_MB = 2048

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
    """(component, repo, subfolder, revision, cache_dir, weights_dtype, dtype)
    for every component a pipeline step has SDNQ quantize as it loads: a
    modular pipeline's `load_components.quantization_config`, or a component's
    own `quantization_config` beside its `from_pretrained_arguments`."""
    for step in definition.get("steps") or []:
        pipeline = step.get("pipeline") if isinstance(step, dict) else None
        if not isinstance(pipeline, dict):
            continue
        source = _resolved(pipeline.get("from_pretrained_arguments"), variables) or {}
        load = (pipeline.get("configuration") or {}).get("load_components") or {}
        load = _resolved(load, variables) or {}
        for name, config in (load.get("quantization_config") or {}).items():
            spec = _component_spec(source, name)
            dtype = load.get("torch_dtype", load.get("dtype"))
            yield from _sdnq_load(name, config, spec, dtype)
        for name, block in pipeline.items():
            if not isinstance(block, dict) or "quantization_config" not in block:
                continue
            block = _resolved(block, variables) or {}
            spec = block.get("from_pretrained_arguments") or {}
            dtype = spec.get("torch_dtype", spec.get("dtype"))
            yield from _sdnq_load(name, block.get("quantization_config"), spec, dtype)


def _component_spec(source, name):
    """Where a modular pipeline's component `name` loads from: what the
    repository's `modular_model_index.json` says when the cache holds it, else
    the subfolder of the component's own name."""
    repo, revision = source.get("model_name"), source.get("revision")
    spec = {"model_name": repo, "subfolder": name, "revision": revision}
    spec["cache_dir"] = source.get("cache_dir")
    try:
        path = _cached_file(
            repo, "modular_model_index.json", revision or "main", spec["cache_dir"]
        )
        with open(path) as f:
            named = json.load(f)[name][2]
        spec["model_name"] = named["pretrained_model_name_or_path"] or repo
        spec["subfolder"] = named["subfolder"]
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        pass
    return spec


def _sdnq_load(name, config, spec, dtype):
    if not isinstance(config, dict) or not isinstance(dtype, (str, type(None))):
        return
    kind = (config.get("configuration") or {}).get("config_type", "")
    repo = spec.get("model_name")
    if not str(kind).endswith("SDNQConfig") or not repo or spec.get("variant"):
        return
    # pre-quantized weights in a local folder quantize nothing
    if quantized_cache.is_local_path(repo):
        return
    weights = str((config.get("arguments") or {}).get("weights_dtype")).strip("{}")
    source = (repo, spec.get("subfolder"), spec.get("revision"), spec.get("cache_dir"))
    yield (name, *source, weights, dtype)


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
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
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
    for name, repo, subfolder, revision, cache_dir, weights, dtype in _quantized_loads(
        definition, variables
    ):
        try:
            commit = resolve_commit(repo, revision, cache_dir, subfolder)
            if commit is None:
                continue
            if quantized_cache.enabled() and quantized_cache.has_entry(
                quantized_cache.cache_root(), repo, subfolder, commit, weights
            ):
                continue
            files = quantized_cache.snapshot_weight_files(
                repo, commit, subfolder, cache_dir
            )
            if files is None:
                continue
            size = _loaded_mb(*files, dtype)
        except Exception as e:
            logger.warning(f"Could not size the {name} load from {repo}: {e}")
            continue
        if with_margin(size) <= total_mb:
            continue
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
