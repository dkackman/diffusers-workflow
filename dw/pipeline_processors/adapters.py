import torch
import logging
from ..events import emit_phase, emit_warning
from ..trust import workflows_are_trusted

logger = logging.getLogger("dw")


def set_adapter_alpha(pipeline, adapter_name, alpha):
    """Override the network alpha an adapter was loaded with.

    peft scales an adapter by `scale * alpha / rank`, and the alpha comes from
    the checkpoint: a per-module `.alpha` tensor, else a `__metadata__` alpha
    where the loader honors one, else the rank itself. That is the right
    default, and for a file that records the wrong figure (or none) it is
    wrong. Check the header before overriding: the MiniMax-H3 turbo LoRAs each
    record the alpha they were trained at, and upstream's `--lora-alpha 128`
    matches the one 768p file that records 128 - stating it for the 8-step
    768p file, which records 8, ran that one at sixteen times its trained
    strength. The number is a property of the model, so the workflow states
    it rather than the engine guessing.

    Set before the caller's set_adapters(), which is what recomputes each
    layer's scaling from the alpha found here.

    Args:
        pipeline: The loaded pipeline
        adapter_name: Which adapter's alpha to override
        alpha: The network alpha to use

    Raises:
        ValueError: if alpha is not positive, or no loaded layer carries the
            adapter - an alpha that silently applied to nothing is the quality
            failure it exists to prevent
    """
    alpha = float(alpha)
    if alpha <= 0:
        raise ValueError(f"A lora 'alpha' must be positive, got {alpha}.")

    touched = 0
    ranks = set()
    for module in _lora_layers(pipeline):
        if adapter_name in getattr(module, "lora_alpha", {}):
            module.lora_alpha[adapter_name] = alpha
            ranks.add(module.r[adapter_name])
            touched += 1

    if not touched:
        raise ValueError(
            f"Cannot set alpha {alpha} on adapter '{adapter_name}' - no loaded "
            "layer carries it. Nothing would have been scaled."
        )

    # The figure upstream's own runner prints, because alpha alone says
    # nothing without the rank it is divided by
    effective = sorted(alpha / rank for rank in ranks)
    logger.info(
        f"Adapter '{adapter_name}': alpha {alpha} over rank(s) "
        f"{sorted(ranks)} - scaling {effective[0]:.6g}"
        + (f" to {effective[-1]:.6g}" if len(effective) > 1 else "")
        + " before the adapter weight"
    )


def _lora_holders(pipeline):
    """The torch modules a LoRA can have been loaded into."""
    holders = []
    for name in getattr(pipeline, "_lora_loadable_modules", []) or []:
        holders.append(getattr(pipeline, name, None))
    if not any(holder is not None for holder in holders):
        components = getattr(pipeline, "components", None)
        if isinstance(components, dict):
            holders.extend(components.values())
    return [h for h in holders if isinstance(h, torch.nn.Module)]


def _lora_layers(pipeline):
    """Every peft-wrapped module under a pipeline, whatever holds it.

    A pipeline names the components a LoRA can reach; a modular one holds them
    in `components` instead. Walking both and de-duplicating by identity is
    what keeps this working for MiniMax-H3, whose two DiT partitions are
    separate components, without enumerating model names here.
    """
    from peft.tuners.tuners_utils import BaseTunerLayer

    seen = set()
    for holder in _lora_holders(pipeline):
        if not isinstance(holder, torch.nn.Module):
            continue
        for module in holder.modules():
            if isinstance(module, BaseTunerLayer) and id(module) not in seen:
                seen.add(id(module))
                yield module


def active_loras(loras):
    """The `loras` entries that will load: a null `model_name` switches one
    off, which is how a caller runs a template's step without its adapter -
    the list itself is fixed JSON, and a variable can null a value but not
    remove an entry."""
    return [
        lora
        for lora in loras or []
        if not isinstance(lora, dict) or lora.get("model_name") is not None
    ]


def adapter_settings(loras):
    """(adapter_names, adapter_weights, alphas) for the active entries of
    `loras`. An adapter is named by its own adapter_name or its ORIGINAL
    index - a nulled entry keeps its slot, so the name a hit re-applies to
    is the name the load gave. Reads the entries, never pops them.

    `or` on adapter_name, because a variable nulled by the caller arrives as
    a present None; float() on scale, because the schema takes a 'variable:'
    reference there, and a variable declared as a string default substitutes
    as one."""
    names, weights, alphas = [], [], {}
    for i, lora in enumerate(loras or []):
        if not isinstance(lora, dict) or lora.get("model_name") is None:
            continue
        name = lora.get("adapter_name") or str(i)
        names.append(name)
        scale = lora.get("scale")
        weights.append(1.0 if scale is None else float(scale))
        if lora.get("alpha") is not None:
            alphas[name] = lora["alpha"]
    return names, weights, alphas


def set_adapter_scales(pipeline, names, weights):
    """Set each named adapter's scale on every loaded layer that carries it,
    without re-activating the adapters.

    The warm-pipeline path. diffusers' set_adapters() activates as well as
    scales, and activation goes through peft's set_adapter(), which sets
    requires_grad on the adapter weights - after a run under model offload
    those are inference tensors, and torch refuses ("Setting requires_grad=True
    on inference tensor outside InferenceMode" - seen on a 3090 the first time
    a scale changed on a warm Flux pipeline, 2026-10-10).
    A pipeline that already ran holds the adapters active, so a hit only
    needs each layer's set_scale(), which recomputes scale * alpha / rank and
    touches no tensor.

    Raises:
        ValueError: if an adapter is carried by no loaded layer - a scale
            that applied to nothing would silently run the old value
    """
    touched = {name: 0 for name in names}
    for module in _lora_layers(pipeline):
        scaling = getattr(module, "scaling", None)
        if not isinstance(scaling, dict):
            continue
        for name, weight in zip(names, weights):
            if name in scaling:
                module.set_scale(name, weight)
                touched[name] += 1
    missing = [name for name, count in touched.items() if not count]
    if missing:
        raise ValueError(
            f"Cannot set the scale of adapter(s) {missing} - no loaded layer "
            "carries them. Nothing would have been scaled."
        )


def apply_adapter_settings(loras, pipeline, activate=False):
    """Set each active LoRA's alpha, then every scale, on a pipeline that
    already holds the adapters. Alpha first: the scale pass is what recomputes
    each layer's scaling from it. No-op with no active entry.

    `activate` is the cold path, right after load_lora_weights: diffusers'
    set_adapters() activates the adapters and sets their scales in one call.
    A warm pipeline (a cache hit) has them active already and takes the
    scale-only path - see set_adapter_scales for why it must.
    """
    names, weights, alphas = adapter_settings(loras)
    if not names:
        return
    for name, alpha in alphas.items():
        set_adapter_alpha(pipeline, name, alpha)
    logger.info(f"Setting adapter weights: {list(zip(names, weights))}")
    if activate:
        # Positionally - diffusers' mixin calls the second parameter
        # 'adapter_weights' while custom pipelines that delegate to the model
        # (ostris/Krea2OstrisEdit) call it 'weights'
        pipeline.set_adapters(names, weights)
    else:
        set_adapter_scales(pipeline, names, weights)


def _adapter_loaded(pipeline, adapter):
    """Whether some layer carries the adapter. True for a pipeline with no
    peft-aware component to inspect: there is nothing to look at."""
    if not _lora_holders(pipeline):
        return True
    return any(
        adapter in (getattr(module, "scaling", None) or {})
        for module in _lora_layers(pipeline)
    )


def _require_adapter_loaded(pipeline, adapter, model_name, weight_name):
    """Fail at the load, naming the file, when no layer carries the adapter.

    diffusers drops a state dict whose keys it cannot map (an unprefixed or
    mixed-style file) with at most a log line, and the run then dies at
    set_adapters() with "not in the list of present adapters", which never
    says the file was the problem.
    """
    if _adapter_loaded(pipeline, adapter):
        return
    source = f"{model_name}/{weight_name}" if weight_name else str(model_name)
    raise ValueError(
        f"LoRA '{adapter}' ({source}) matched 0 keys: no module of the "
        "pipeline carries it after loading, so the file's key format was not "
        "recognised (diffusers expects keys prefixed with the component, e.g. "
        "'transformer.', in one consistent naming style) and applying it "
        "would do nothing."
    )


def load_loras(loras, pipeline):
    """Load and configure LoRA models.

    Names, scales and alphas come from adapter_settings, read before the
    entries are popped, so a load and a later cache hit's
    apply_adapter_settings set the same values on the same names."""
    # A snapshot of each entry's runtime keys, taken before the pops below
    settings = [
        {k: lora.get(k) for k in ("model_name", "adapter_name", "scale", "alpha")}
        if isinstance(lora, dict)
        else lora
        for lora in loras or []
    ]
    names = iter(adapter_settings(settings)[0])

    for i, lora in enumerate(loras or []):
        if isinstance(lora, dict) and lora.get("model_name") is None:
            # Switched off - said to the caller by warn_adapters before the
            # run started, so only logged here
            logger.info(f"LoRA {i} has a null model_name - not loaded")
            continue
        model_name = lora.pop("model_name", None)
        logger.info(f"Loading LoRA: {model_name}")
        emit_phase("loading", detail=f"LoRA: {model_name}")

        # Popped before the load: everything left in the dict is a keyword
        # argument to load_lora_weights; the scale and alpha are applied to
        # the layers afterwards rather than passed to it
        for key in ("adapter_name", "scale", "alpha"):
            lora.pop(key, None)

        # Untrusted, the weights are safetensors whether or not the entry
        # names a file: without this a repo holding only a .bin is read as a
        # pickle (SE-F066; trust.require_trusted_lora_entries keeps the
        # entry from saying otherwise)
        safe = {} if workflows_are_trusted() else {"use_safetensors": True}
        adapter = next(names)
        source = _source(model_name, lora)
        try:
            pipeline.load_lora_weights(model_name, adapter_name=adapter, **lora, **safe)
        except OSError as e:
            # A missing repo, subfolder or file: diffusers' message names the
            # path it looked for, never the entry the workflow wrote
            raise ValueError(
                f"LoRA '{adapter}' ({source}) could not be loaded: {e}"
            ) from e
        if not _adapter_loaded(pipeline, adapter):
            alpha = _load_bare_keys(pipeline, adapter, model_name, lora, source)
            if alpha is not None and settings[i].get("alpha") is None:
                settings[i]["alpha"] = alpha
        _require_adapter_loaded(pipeline, adapter, model_name, lora.get("weight_name"))

    apply_adapter_settings(settings, pipeline, activate=True)


def _source(model_name, lora):
    """The entry's file as a message names it: repo, subfolder, weight file."""
    parts = [str(model_name), lora.get("subfolder"), lora.get("weight_name")]
    return "/".join(str(p).strip("/") for p in parts if p)


def _load_bare_keys(pipeline, adapter, model_name, lora, source):
    """Load a LoRA whose keys are bare diffusers module names (#2017 Q4 (a)).

    Called only once the normal load has matched nothing, so a file diffusers
    loads today never comes here. Re-keys the cached safetensors file under
    `transformer.` and loads the state dict, leaving diffusers' routing to pick
    the partition. Returns the network alpha the file's metadata records (a
    dict carries none of its own), or None; returns None too, loading
    nothing, when the file is not cached safetensors or not bare-key - the
    caller's _require_adapter_loaded then fails as before.
    """
    from .lora_keys import cached_weight_file, read_bare_key_file

    path = cached_weight_file(model_name, lora)
    known = getattr(pipeline, "_lora_loadable_modules", None) or ()
    bare = read_bare_key_file(path, known) if path else None
    if bare is None:
        return None
    state_dict, alpha = bare
    # Only the state dict goes on: the file keywords named what is now read
    extra = {
        k: v
        for k, v in lora.items()
        if k not in ("weight_name", "subfolder", "revision", "cache_dir")
    }
    try:
        pipeline.load_lora_weights(state_dict, adapter_name=adapter, **extra)
    except ValueError as e:
        # peft refuses keys that name no module of the model ("Target modules
        # ... not found"); the caller's _require_adapter_loaded then fails
        # naming the entry, as it does for any file that matched nothing
        logger.info(f"LoRA '{adapter}' ({source}): bare keys not loaded: {e}")
        return None
    if _adapter_loaded(pipeline, adapter):
        holders = _holders_carrying(pipeline, adapter)
        into = f" into {', '.join(repr(h) for h in holders)}" if holders else ""
        emit_warning(
            f"LoRA '{adapter}' ({source}) was loaded as bare keys{into}: "
            f"its {len(state_dict)} keys "
            "name the denoiser's modules without a component prefix, so dw "
            "re-keyed them under 'transformer.' for diffusers to route.",
            kind="lora_bare_keys",
            adapter=adapter,
            components=holders,
        )
    return alpha


def _holders_carrying(pipeline, adapter):
    """The names of the pipeline's LoRA-loadable components that carry the
    adapter on some layer."""
    from peft.tuners.tuners_utils import BaseTunerLayer

    names = []
    for name in getattr(pipeline, "_lora_loadable_modules", []) or []:
        holder = getattr(pipeline, name, None)
        if isinstance(holder, torch.nn.Module) and any(
            isinstance(m, BaseTunerLayer)
            and adapter in (getattr(m, "scaling", None) or {})
            for m in holder.modules()
        ):
            names.append(name)
    return names


def load_ip_adapter(ip_adapter_definition, pipeline):
    """Load and configure IP-Adapter if specified."""
    if ip_adapter_definition is not None:
        model_name = ip_adapter_definition.pop("model_name")
        logger.info(f"Loading IP-Adapter: {model_name}")
        scale = ip_adapter_definition.pop("scale", None)
        pipeline.load_ip_adapter(model_name, **ip_adapter_definition)
        if scale is not None:
            pipeline.set_ip_adapter_scale(scale)
