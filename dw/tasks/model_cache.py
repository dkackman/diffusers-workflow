import logging

logger = logging.getLogger("dw")

# Loaded task models, keyed by whatever identifies a load - typically
# (task, model_name, device). step.py runs a task handler once per cartesian
# product iteration; without this, segmenting 20 images would load the same
# multi-gigabyte checkpoints 20 times over
_cache = {}


def cached_model(key, factory):
    """Return the model for key, loading it with factory() on first use.

    Args:
        key: Hashable identity of the load - include the model name and the
            device, plus anything else that changes what factory() builds
        factory: Zero-argument callable performing the actual load

    Returns:
        The cached or freshly loaded model
    """
    if key not in _cache:
        logger.info(f"Loading task model: {key}")
        _cache[key] = factory()
    else:
        logger.debug(f"Reusing cached task model: {key}")
    return _cache[key]


def announced_model(key, factory, *, command, label, repo, revision=None):
    """`cached_model`, with the load named on the run's events.

    A consumer over MCP sees the event stream and nothing else, so which
    weights a task ran is only known if it says so (#2051). A cold load
    emits a `loading` phase naming the model, repo and revision, plus a
    `log` event carrying them as fields, and watches the hub download
    (`dw.download_watch`) so arriving bytes read as progress. A cache hit
    says so in a `log` event with the same fields.

    Args:
        key: The `cached_model` key
        factory: The zero-argument load
        command: The task command, carried as a field
        label: The model's human name (e.g. "BEN3")
        repo: The hub repo the weights come from
        revision: The pinned commit, or None for the repo's default branch

    Returns:
        (model, whether it was loaded now)
    """
    from .. import download_watch
    from ..events import emit_log, emit_phase

    source = f"{repo} @ {revision}" if revision else repo
    short = f"{repo} @ {revision[:12]}" if revision else repo
    fields = dict(command=command, model=label, repo_id=repo, revision=revision)
    loaded = []

    def load():
        loaded.append(True)
        emit_phase("loading", detail=f"{label} ({short})")
        emit_log(f"{command}: loading {label} from {source}", cached=False, **fields)
        with download_watch.watch(repo):
            return factory()

    model = cached_model(key, load)
    if not loaded:
        emit_log(f"{command}: {label} already loaded ({source})", cached=True, **fields)
    return model, bool(loaded)


def clear_model_cache():
    """Release every cached task model.

    Wired into the worker's memory cleanup - dropping the references here is
    what lets gc and the allocator actually reclaim the weights.
    """
    if _cache:
        logger.info(f"Clearing {len(_cache)} cached task models")
    _cache.clear()


def hf_pipeline_placement(device):
    """How a transformers pipeline is told where to load.

    A device_map has the loading threads cast their shards straight onto the
    device, which races inside torch's Metal shader cache on MPS. Passing
    `device` instead leaves the load on the CPU and moves the finished model in
    one call on this thread. Every task that builds a transformers pipeline
    spells `**hf_pipeline_placement(device)` so the accommodation lives once.
    """
    from .. import get_device_type

    if get_device_type(device) == "mps":
        return {"device": device}
    return {"device_map": device}
