import torch
import contextlib
import functools
import logging
from .config_objects import (
    get_group_offload_configuration,
)
from .. import empty_device_cache, get_device_type, resolve_device
from ..events import emit_warning
from ..type_helpers import has_method

logger = logging.getLogger("dw")


# The calls that mean "this component is working now". A component is moved to
# the accelerator around whichever of these it actually defines
_ON_DEMAND_ENTRY_POINTS = ("forward", "encode", "decode")


def _to_device(value, device):
    """A tensor argument moved to `device`; anything else as it came."""
    if isinstance(value, torch.Tensor) and value.device.type != get_device_type(device):
        return value.to(device)
    return value


def apply_on_demand_placement(
    component, component_name, device, group_offloaded, offload_device="cpu"
):
    """Keep a component in system memory and move it to the device only while it runs.

    Sits between the two placements dw already has. A 'device' component is resident
    for the whole run, which wastes the accelerator on something used twice; group
    offloading streams per submodule forward, which restreams the whole model once
    per call of every leaf - ruinous for a VAE, whose tiled decode calls its blocks
    once per tile. This moves the model as a whole around each entry point, so a
    tiling loop sits inside a single pair of transfers.

    That trade only pays for components called a handful of times per run. A
    denoising transformer is called once per step, so per-call transfers would cost
    far more than they save - group offloading is the tool for those.

    Args:
        component: The component to place
        component_name: Name of the component, for logging
        device: Device to run the component on
        group_offloaded: Whether group offloading was applied to this component
        offload_device: Where the component rests between calls

    Raises:
        ValueError: If the component is also group offloaded
    """
    if group_offloaded:
        raise ValueError(
            f"Component '{component_name}' sets both 'group_offload' and "
            "'residency: on_demand'. A group offloaded module holds one group at a "
            "time and ignores the whole-model moves on-demand placement makes, so "
            "the two cannot both own its placement - pick one"
        )

    if get_device_type(device) == "cpu":
        # Nothing to move it off of, so the wrappers would be pure overhead
        logger.debug(
            f"Ignoring 'residency: on_demand' for {component_name} - {device} is the "
            "device it would rest on anyway"
        )
        return

    component.to(offload_device)

    # One depth counter for the whole component, not one per entry point: decode()
    # calls forward() internally, and an inner return must not offload the model
    # out from under the call that is still running
    state = {"depth": 0}

    @contextlib.contextmanager
    def hold():
        if state["depth"] == 0:
            component.to(device)
        state["depth"] += 1
        try:
            yield
        finally:
            state["depth"] -= 1
            if state["depth"] == 0:
                component.to(offload_device)
                # Hand the freed space back to the driver rather than leaving it
                # reserved - the headroom is the entire point of doing this
                empty_device_cache()

    # For a caller that runs the component through something other than its
    # entry points (a private method of it): held_on_device() reads this
    component._dw_on_demand_hold = hold

    def wrap(entry_point):
        original = getattr(component, entry_point, None)
        if not callable(original):
            return False

        @functools.wraps(original)
        def on_demand(*args, **kwargs):
            with hold():
                # A caller reads the device a component runs on while it is still
                # resting (diffusers' IC-LoRA pipelines size the reference pixels by
                # get_module_execution_device(vae), which is the CPU then), so the
                # tensors it passes in arrive on the wrong side of the weights this
                # call just moved: conv3d on CPU pixels with CUDA weights dies with
                # 'slow_conv3d_forward' not available on CUDA (#2027)
                args = tuple(_to_device(a, device) for a in args)
                kwargs = {k: _to_device(v, device) for k, v in kwargs.items()}
                return original(*args, **kwargs)

        # functools.wraps carries __wrapped__, so inspect.signature() still reports
        # the real parameters. Callers introspect them: MiniMax H3's denoiser picks
        # which arguments to pass by reading signature(transformer.forward)
        setattr(component, entry_point, on_demand)
        return True

    wrapped = [name for name in _ON_DEMAND_ENTRY_POINTS if wrap(name)]
    if not wrapped:
        raise ValueError(
            f"Component '{component_name}' sets 'residency: on_demand' but defines "
            f"none of {', '.join(_ON_DEMAND_ENTRY_POINTS)}, so there is no call to "
            "move it around"
        )
    logger.info(
        f"Placing {component_name} on demand: resting on {offload_device}, "
        f"running on {device} around {', '.join(wrapped)}"
    )


def held_on_device(component):
    """A context that keeps `component` on its device while it is open.

    For code that runs a component through something other than its
    forward/encode/decode - the one-frame decode in h3_hold_steps calls the
    VAE's private `_decode_clip` - which on-demand placement does not wrap, so
    an on-demand component would still be resting in system memory. It shares
    the wrappers' depth count, so an entry point called inside it does not
    offload early. Any other component (resident, group offloaded, on the CPU)
    is left where it is."""
    hold = getattr(component, "_dw_on_demand_hold", None)
    return hold() if callable(hold) else contextlib.nullcontext()


def apply_mps_rope_precision(pipeline, device):
    """Run a RoPE that asks for float64 in float32 on MPS, which has no float64.

    diffusers makes this choice itself for Wan, Lumina2, SkyReels-V2, ChronoEdit
    and Sana-Video. LTX-2's transformer and text connectors read a
    `double_precision` flag at forward time instead, and left on (the default)
    it failed LTX-2.5's first step on a Mac with "Cannot convert a MPS Tensor to
    float64". Keyed on the flag rather than a model name, so any module that
    exposes one gets the same treatment."""
    if get_device_type(device) != "mps":
        return
    components = getattr(pipeline, "components", None)
    if not isinstance(components, dict):
        return
    for component_name, component in components.items():
        if not isinstance(component, torch.nn.Module):
            continue
        switched = 0
        for module in component.modules():
            if getattr(module, "double_precision", None) is True:
                module.double_precision = False
                switched += 1
        if switched:
            emit_warning(
                f"Computing {switched} float64 RoPE module(s) in {component_name} in "
                "float32 - MPS has no float64 (diffusers does the same for Wan)",
                kind="device_adjusted",
                setting="double_precision",
                requested="float64",
                applied="float32",
            )


def attention_slicing_requested(configuration, device):
    """Whether a pipeline's attention runs sliced: automatic on MPS unless
    'disable_attention_slicing' is set, opt-in ('enable_attention_slicing')
    everywhere else.

    Which is faster on MPS depends on the model. Measured on an M5 Pro (torch
    2.14), MPS SDPA is slow at head dims 40, 48 and 160 and fast at 32 and
    64-128 - slicing made SD 1.5 (40/80/160) ~20% faster end to end and
    SDXL-shaped attention (64) 2.4x slower. It stays automatic because the
    catalog's quick-start is SD 1.5; SDXL on a Mac can opt out."""
    if configuration.get("enable_attention_slicing", False):
        return True
    return get_device_type(device) == "mps" and not configuration.get(
        "disable_attention_slicing", False
    )


def apply_attention_slicing(pipeline, configuration, device):
    """Turn on attention slicing when attention_slicing_requested says so.

    Turned on by the device rather than the workflow (automatic on MPS), it
    is a run-time correction the caller is told about (#1727); asked for
    with 'enable_attention_slicing', it is only logged. Modular pipelines
    have no attention slicing - skipped rather than failed."""
    if not attention_slicing_requested(configuration, device):
        return
    if not has_method(pipeline, "enable_attention_slicing"):
        logger.debug(
            f"{type(pipeline).__name__} does not support attention slicing, skipping"
        )
        return
    if configuration.get("enable_attention_slicing", False):
        logger.debug("Enabling attention slicing for pipeline")
    else:
        emit_warning(
            f"Turning on attention slicing on {device} - automatic on MPS, "
            "where it is often the faster path; set 'disable_attention_slicing' "
            "to run unsliced",
            kind="device_adjusted",
            setting="attention_slicing",
            requested=False,
            applied=True,
        )
    pipeline.enable_attention_slicing()


def auto_cpu_offload_enabled(configuration):
    """Whether the configuration asks its components manager to offload to the CPU."""
    return configuration.get("components_manager", {}).get(
        "enable_auto_cpu_offload", False
    )


def auto_cpu_offload_active(configuration, device):
    """Whether the components manager actually owns device placement.

    Mirrors the MPS skip in create_components_manager() - on MPS the manager
    never installs its offload hooks, so callers must not assume it owns
    device placement there.
    """
    return auto_cpu_offload_enabled(configuration) and get_device_type(device) != "mps"


def create_components_manager(configuration, device):
    """Create the components manager for a modular pipeline, when one is configured.

    A ComponentsManager tracks the components of a modular pipeline and can keep only
    the ones currently running on the device, moving the rest to system memory.

    Args:
        configuration: Pipeline configuration dictionary
        device: Device the pipeline runs on

    Returns:
        A configured ComponentsManager, or None when the pipeline does not use one
    """
    manager_configuration = configuration.get("components_manager", None)
    if manager_configuration is None:
        return None

    # Imported here because importing modular diffusers warns that it is experimental
    from diffusers import ComponentsManager

    logger.info("Creating components manager")
    components_manager = ComponentsManager()

    if auto_cpu_offload_enabled(configuration):
        # ComponentsManager.enable_auto_cpu_offload() calls device.mem_get_info(),
        # which torch does not implement for MPS. Unified memory also makes the
        # feature far less useful there than on CUDA, so skip it rather than fail.
        if get_device_type(device) == "mps":
            emit_warning(
                "Skipping components_manager auto CPU offload on MPS - it needs "
                "device memory info torch does not report there, and unified "
                "memory leaves it little to save; components stay on the device",
                kind="device_adjusted",
                setting="enable_auto_cpu_offload",
                requested=True,
                applied=False,
            )
        else:
            offload_arguments = {}
            memory_reserve_margin = manager_configuration.get(
                "memory_reserve_margin", None
            )
            if memory_reserve_margin is not None:
                offload_arguments["memory_reserve_margin"] = memory_reserve_margin

            # Enabled before the components load so each one is hooked as it is added
            logger.info(f"Enabling components manager auto CPU offload on {device}")
            components_manager.enable_auto_cpu_offload(
                device=device, **offload_arguments
            )

    return components_manager


def has_component_group_offload(configuration):
    """Whether a per-component entry keeps its component off the device.

    The 'components' block is applied by configure_components() after the pipeline is
    loaded, but load_component() has to decide where to materialize weights and whether
    to move the pipeline to the device before that block is ever read. A workflow whose
    only offload configuration lives under components.* still needs both of those
    earlier decisions to treat it as offloading.

    Group offloading and on-demand residency both qualify: each leaves its component in
    system memory between uses, so materializing the pipeline on the device first would
    load in full exactly what these were configured to avoid holding.

    Args:
        configuration: Configuration of the component being loaded

    Returns:
        True when any per-component entry keeps its component off the device
    """
    components = configuration.get("components") or {}
    return any(
        isinstance(settings, dict)
        and (
            settings.get("group_offload") is not None
            or settings.get("residency") == "on_demand"
        )
        for settings in components.values()
    )


# kept_off_by_pipeline's answer for a component kept off the device whole
WHOLE_COMPONENT = ("",)

# A declared component's own settings that say where it goes
_OWN_PLACEMENT = ("device", "offload", "group_offload", "preserve_device_placement")


def _rests_off_device(settings):
    """Whether a 'components' entry keeps what it names off the device."""
    device = settings.get("device")
    return (
        settings.get("group_offload") is not None
        or settings.get("residency") == "on_demand"
        or (device is not None and get_device_type(device) == "cpu")
    )


def kept_off_by_pipeline(
    pipeline_configuration, component_name, component_configuration, device
):
    """What of a declared component its pipeline's settings keep off the device.

    A component a step declares in a block of its own loads before the pipeline
    does, from its own configuration, but the pipeline places it: through its
    own offload settings, or the 'components' entry naming it. Moved to the
    device as it loads, it is resident in full before any of them applies.

    A sibling's entry does not count: that stops the pipeline from being moved,
    so a declared component nothing keeps off has to be moved as it loads. A
    placement the component's own block sets wins.

    Returns:
        WHOLE_COMPONENT, the dotted paths inside the component that entries
        like 'text_encoder.model' keep off, or () when it goes to the device
    """
    if get_device_type(device) == "cpu" or any(
        component_configuration.get(key) for key in _OWN_PLACEMENT
    ):
        return ()
    if (
        pipeline_configuration.get("offload") is not None
        or pipeline_configuration.get("group_offload") is not None
        or auto_cpu_offload_active(pipeline_configuration, device)
    ):
        return WHOLE_COMPONENT
    paths = []
    for name, settings in (pipeline_configuration.get("components") or {}).items():
        root, _, path = name.partition(".")
        if root == component_name and _rests_off_device(settings or {}):
            paths.append(path)
    return WHOLE_COMPONENT if "" in paths else tuple(paths)


def _move_except(module, kept_off, device):
    """Move a module to the device, all but the dotted paths in `kept_off`."""
    if not kept_off:
        module.to(device)
        return
    if "" in kept_off:
        return
    # Its own tensors only: torch's `to` always takes the children along
    module._apply(lambda tensor: tensor.to(device), recurse=False)
    for name, child in module.named_children():
        inside = [path.partition(".") for path in kept_off]
        _move_except(child, [rest for root, _, rest in inside if root == name], device)


def loading_device(configuration, kept_off=()):
    """The device a component's weights are materialized on while it loads.

    Offloading brings each part of a model onto the device only while it runs, so the
    weights have to land in system memory first. A default torch device pointing at the
    GPU would build every module directly in VRAM instead, running a large pipeline out
    of memory before its offload hooks are ever installed.

    Args:
        configuration: Configuration of the component being loaded
        kept_off: What of it its pipeline keeps off the device
            (kept_off_by_pipeline)

    Returns:
        A context manager active for the duration of the load
    """
    offloads = (
        configuration.get("offload", None) is not None
        or configuration.get("group_offload", None) is not None
        or has_component_group_offload(configuration)
        or bool(kept_off)
    )

    if offloads:
        logger.debug("Loading into system memory - the component will be offloaded")
        return torch.device("cpu")

    return contextlib.nullcontext()


def place_component(
    component,
    component_name,
    configuration,
    device,
    components_manager=None,
    kept_off=(),
):
    """Give a loaded component its offloading hooks and its device.

    Split out of load_component because placement has to come last. Every hook
    here - group offloading, layerwise casting, model or sequential CPU offload -
    pins the modules and weights that exist when it is installed, so anything that
    adds or replaces weights afterwards (a LoRA, an IP-Adapter) is left outside the
    hook's bookkeeping: sequential offload streams the weights it recorded onto the
    accelerator and the adapter's own tensors are never among them, which runs the
    step on uninitialized weights and produces NaN.

    `device` is translated by `resolve_device` first, before anything reads the
    backend, so the MPS accommodations below (the sequential-to-model downgrade
    here, and attention slicing and the compile skip elsewhere) fire for a
    device translated to MPS as they do for one written as `mps`.
    `exclude_from_cpu_offload` is sequential-only: it does not survive the
    downgrade to model offload, which warns that it was dropped.

    Args:
        component: The loaded pipeline or component
        component_name: What is being placed, for the log
        configuration: The component's configuration block
        device: Device the component runs on
        components_manager: The modular pipeline's components manager, if it has one
        kept_off: What of a declared component its pipeline keeps off the device
            (kept_off_by_pipeline) - left where it loaded, for the pipeline to place

    Returns:
        The placed component
    """
    # Translate before anything reads the backend - the offload downgrades below
    # have to see the device the component will actually run on
    device = resolve_device(device)

    # Handle group_offload configuration
    group_offload_configuration = get_group_offload_configuration(configuration, device)
    if group_offload_configuration is not None:
        component.enable_group_offload(**group_offload_configuration)

    # Handle enable_layerwise_casting configuration
    enable_layerwise_casting_configuration = configuration.get(
        "enable_layerwise_casting", None
    )
    if enable_layerwise_casting_configuration is not None:
        component.enable_layerwise_casting(**enable_layerwise_casting_configuration)

    # Configure component device settings
    preserve_device_placement = configuration.get("preserve_device_placement", False)
    offload = configuration.get("offload", None)

    # Offloading streams a model between system memory and an accelerator - there is
    # nothing to stream to when the run is on the CPU
    if offload is not None and get_device_type(device) == "cpu":
        emit_warning(
            f"Ignoring '{offload}' offload - {device} is not an accelerator, so "
            "there is nothing to offload to; the model runs without offload",
            kind="device_adjusted",
            setting="offload",
            requested=offload,
            applied=None,
        )
        offload = None

    # Sequential offload streams each submodule onto the accelerator as it runs,
    # a trade only a separate memory pool rewards. MPS shares one pool with the
    # CPU, so the streaming hands back no residency and costs a copy per
    # submodule per step. Model offload keeps the coarse win - idle components
    # off the Metal allocator - without paying that
    if offload == "sequential" and get_device_type(device) == "mps":
        excluded = configuration.get("exclude_from_cpu_offload", [])
        ignored = (
            f"; 'exclude_from_cpu_offload' ({', '.join(excluded)}) is sequential-only "
            "and does not carry over"
            if excluded
            else ""
        )
        emit_warning(
            f"Using model offload in place of sequential on {device} - sequential "
            f"streams weights per submodule, which buys back no memory on unified "
            f"memory{ignored}",
            kind="device_adjusted",
            setting="offload",
            requested="sequential",
            applied="model",
        )
        offload = "model"

    if offload == "model":
        logger.debug(f"Enabling model CPU offload onto {device}")
        component.enable_model_cpu_offload(device=device)
    elif offload == "sequential":
        logger.debug(f"Enabling sequential CPU offload onto {device}")
        for excluded_name in configuration.get("exclude_from_cpu_offload", []):
            logger.debug(f"Excluding {excluded_name} from CPU offload")
            component._exclude_from_cpu_offload.append(excluded_name)
        component.enable_sequential_cpu_offload(device=device)
    elif components_manager is not None and auto_cpu_offload_active(
        configuration, device
    ):
        # Moving everything to the device here would defeat the offloading - the
        # manager's hooks bring each component on device as the pipeline needs it
        logger.debug("Device placement is owned by the components manager")
    elif has_component_group_offload(configuration):
        # configure_components() installs group-offload hooks per-component after
        # this returns - moving the whole pipeline to the device now would load it
        # in full before those hooks exist, defeating the offloading
        logger.info(
            f"components configure group offloading - not moving pipeline to {device}"
        )
    elif kept_off:
        logger.info(f"The pipeline's settings place {component_name} - not moving it")
        _move_except(component, kept_off, device)
    elif hasattr(component, "to") and not preserve_device_placement:
        logger.debug(f"Moving {component_name} to device: {device}")
        component = component.to(device)

    return component
