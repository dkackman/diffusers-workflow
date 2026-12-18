"""Settings applied to a component once it is loaded: attention backend and
processor, VAE tiling, module-list truncation, identity swaps, torch.compile,
and `get_component`, which finds the component they apply to.

`configure_components` in `dw/pipeline_processors/components.py` calls them,
and that module re-exports them.
"""

import torch
import logging
from ..type_helpers import has_method
from .. import get_device_type
from ..events import emit_warning

logger = logging.getLogger("dw")


def set_component_attention_backend(component, backend):
    """Pin one component's attention backend without changing anyone else's.

    diffusers' set_attention_backend writes the backend onto the component's own
    processors, then also makes it the process-wide active backend - the default
    for every model that pins none. The persistent worker outlives the job, so an
    H3 transformer pinned to sage_hub would route every later model through sage,
    and models sage cannot serve (Music3's head_dim-256 audio decoder, LTX's
    attention mask) crash. Restoring the active backend keeps the pin on the
    component it was asked for; its processors pass their own backend explicitly.

    The restore reads a private registry attribute, so it runs only while that
    attribute exists (#1315): a diffusers that renamed it just pins the backend.
    """
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry

    if not hasattr(_AttentionBackendRegistry, "_active_backend"):
        component.set_attention_backend(backend)
        return
    active_backend = _AttentionBackendRegistry._active_backend
    try:
        component.set_attention_backend(backend)
    finally:
        _AttentionBackendRegistry.set_active_backend(active_backend)


def enable_tiling(component, component_name, component_configuration):
    """Turn on tiled decoding for a component whose configuration asks for it.

    The pipeline-level `vae` block covers the component actually named 'vae'. This
    covers any other component that decodes - LTX-2.5's `diffusion_decoder`, which
    otherwise decodes the whole video volume in a single allocation and asks for
    tens of GiB at 2x resolutions. `true` takes the model's own default tile size;
    a dict passes the tile and stride sizes through, which is what a card smaller
    than those defaults needs.

    Args:
        component: The loaded component
        component_name: Its name, for logging and errors
        component_configuration: That component's configuration block

    Raises:
        ValueError: If the component has no enable_tiling() to call
    """
    tiling = component_configuration.get("enable_tiling", False)
    if not tiling:
        return

    if not has_method(component, "enable_tiling"):
        raise ValueError(
            f"'{component_name}' does not support tiling - "
            f"{type(component).__name__} has no enable_tiling()"
        )

    arguments = tiling if isinstance(tiling, dict) else {}
    logger.info(
        f"Enabling tiling on {component_name}"
        + (f" with {', '.join(arguments)}" if arguments else "")
    )
    component.enable_tiling(**arguments)


def set_attn_processor(component, component_name, component_configuration):
    """Swap a component's attention processor for the one its configuration names.

    The pipeline-level `unet` and `transformer` blocks cover those two components.
    This covers any other one that carries attention - LTX-2.5's
    `diffusion_decoder`, whose default `LTX2VideoVaeNeighborhoodAttnProcessor` is a
    portable FlexAttention fallback rather than the NATTEN path the decoder was
    built around, and which diffusers' own docstring calls larger than device memory
    at production grids.

    The value is a type, resolved by the `_type` suffix convention, and is
    constructed with no arguments - the same shape the `unet`/`transformer` blocks
    have used since they were written.

    Args:
        component: The loaded component
        component_name: Its name, for logging and errors
        component_configuration: That component's configuration block

    Raises:
        ValueError: If the component has no set_attn_processor() to call
    """
    attn_processor_type = component_configuration.get("attn_processor_type", None)
    if attn_processor_type is None:
        return

    if not has_method(component, "set_attn_processor"):
        raise ValueError(
            f"'{component_name}' does not take an attention processor - "
            f"{type(component).__name__} has no set_attn_processor()"
        )

    logger.info(
        f"Setting {component_name} attention processor: {attn_processor_type.__name__}"
    )
    component.set_attn_processor(attn_processor_type())


def _resolve_submodule(component, component_name, path):
    """Follow a dotted path from a component to a module inside it.

    Args:
        component: The component the path starts from
        component_name: Its name, for errors
        path: Dotted attribute path relative to the component, e.g.
            'language_model.layers'

    Returns:
        (parent, attribute_name, module) - the module and where it hangs

    Raises:
        ValueError: If any step of the path is not an attribute
    """
    parent = None
    module = component
    for attribute_name in path.split("."):
        parent = module
        module = getattr(parent, attribute_name, _MISSING)
        if module is _MISSING:
            raise ValueError(
                f"'{component_name}' has no module at '{path}' - "
                f"{type(parent).__name__} has no attribute '{attribute_name}'"
            )
    return parent, path.rsplit(".", 1)[-1], module


def truncate_module_lists(component, component_name, component_configuration):
    """Drop the tail of a ModuleList a run never reads.

    An encoder used for its hidden states can run layers whose output nothing
    consumes: MiniMax-H3 conditions on hidden_states[50] of its 64-layer
    Qwen3-VL, so layers 51-63 compute - and, offloaded, stream from system
    memory - for nothing, on every encode. Keeping 51 layers leaves
    hidden_states[50] bit-identical (index 50 of the returned tuple is the
    input to layer 50, recorded before it runs; keeping only 50 would make it
    the final-norm output instead, which is a different tensor).

    The configuration maps a dotted path inside the component to the number of
    entries to keep:

        "truncate_layers": { "language_model.layers": 51 }

    Truncation is in place, so the component's registration on its pipeline and
    its config are untouched - a block that validates against
    config.num_hidden_layers still sees the checkpoint's own count.

    Args:
        component: The loaded component
        component_name: Its name, for logging and errors
        component_configuration: That component's configuration block

    Raises:
        ValueError: If a path does not lead to a ModuleList, or keep is not
            a positive count
    """
    truncations = component_configuration.get("truncate_layers", None)
    if not truncations:
        return

    for path, keep in truncations.items():
        _, _, module_list = _resolve_submodule(component, component_name, path)
        if not isinstance(module_list, torch.nn.ModuleList):
            raise ValueError(
                f"'{component_name}' cannot truncate '{path}' - it is a "
                f"{type(module_list).__name__}, not a ModuleList"
            )
        keep = int(keep)
        if keep < 1:
            raise ValueError(
                f"'{component_name}' truncate_layers keeps {keep} of '{path}' - "
                "at least one layer has to remain"
            )
        if keep >= len(module_list):
            logger.warning(
                f"'{component_name}' truncate_layers keeps {keep} of '{path}', "
                f"which already has {len(module_list)} - nothing to drop"
            )
            continue
        logger.info(
            f"Truncating {component_name} '{path}' from {len(module_list)} "
            f"layers to {keep}"
        )
        del module_list[keep:]


def replace_modules_with_identity(component, component_name, component_configuration):
    """Swap out modules a run never calls, freeing what they hold.

    For weights that exist on the checkpoint but are outside the path the
    pipeline actually runs - a language-model head on a model used as an
    encoder, say. The module is replaced with an Identity so the model keeps
    its shape for anything that looks the attribute up, while its parameters
    are dropped rather than held (and, offloaded, pinned) for a call that
    never comes.

        "remove_modules": [ "lm_head" ]

    Args:
        component: The loaded component
        component_name: Its name, for logging and errors
        component_configuration: That component's configuration block

    Raises:
        ValueError: If a named module does not exist on the component
    """
    for path in component_configuration.get("remove_modules", []):
        parent, attribute_name, _ = _resolve_submodule(component, component_name, path)
        logger.info(f"Replacing {component_name} '{path}' with Identity")
        setattr(parent, attribute_name, torch.nn.Identity())


def apply_compile(component, component_name, compile_configuration, device):
    """Compile a component with torch.compile.

    Compilation happens in place (nn.Module.compile) so the module stays registered
    on its pipeline. With 'repeated_blocks' true, only the model's repeated block
    classes are compiled (diffusers' regional compilation) - near the same speedup
    as full compilation with a fraction of the cold-start cost.

    Args:
        component: The component to compile
        component_name: Name of the component, for logging
        compile_configuration: Dict of options - 'repeated_blocks' selects regional
            compilation, everything else ('mode', 'fullgraph', 'dynamic', ...) is
            passed to torch.compile
        device: Device the component runs on
    """
    # Inductor support on MPS is too immature to be worth the compile time
    if get_device_type(device) == "mps":
        emit_warning(
            f"Skipping torch.compile for {component_name} on MPS - inductor "
            "support there is too immature to be worth the compile time; it "
            "runs uncompiled",
            kind="device_adjusted",
            setting="compile",
            component=component_name,
            requested=True,
            applied=False,
        )
        return

    options = dict(compile_configuration)
    repeated_blocks = options.pop("repeated_blocks", False)

    if repeated_blocks:
        if not has_method(component, "compile_repeated_blocks"):
            raise ValueError(
                f"repeated_blocks compilation requires a diffusers model with "
                f"repeated block support, {type(component).__name__} does not have it"
            )
        logger.info(f"Compiling repeated blocks of {component_name}")
        component.compile_repeated_blocks(**options)
    else:
        logger.info(f"Compiling {component_name}")
        component.compile(**options)


_MISSING = object()


def get_component(pipeline, component_name):
    """Look a component up on a pipeline, by name or by a dotted path into it.

    A dotted path reaches a module inside a component, which is how a component that
    holds the model rather than being one - a transformers model wrapping its own - is
    offloaded.

    A modular pipeline registers a component it has not loaded (a workflow selection
    that does not use it) as a None-valued attribute rather than omitting it entirely -
    that is a real attribute, not a typo, so it is returned as None rather than
    raising. A component whose load failed fails the load instead
    (`component_load.load_checked`), so it never reaches here as None. A missing
    attribute is still a hard error: it means the name itself is wrong. Callers
    decide what "unloaded" should mean for them (skip with a warning, skip silently, ...); this just tells them apart.

    Args:
        pipeline: The loaded pipeline
        component_name: Name of the component, e.g. 'vae' or 'text_encoder.model'

    Returns:
        The named component, or None if it (or a step along a dotted path) is
        registered but not loaded

    Raises:
        ValueError: If the pipeline has no attribute by that name (or dotted path)
    """
    component = pipeline
    for attribute_name in component_name.split("."):
        component = getattr(component, attribute_name, _MISSING)
        if component is _MISSING:
            raise ValueError(
                f"{type(pipeline).__name__} has no component '{component_name}'"
            )
        if component is None:
            return None

    return component
