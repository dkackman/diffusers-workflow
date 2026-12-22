"""LoRA files whose keys are bare diffusers module names (#2017, plan Q4 (a)).

A diffusers LoRA mixin loads a state dict whose keys name the component they
belong to (`transformer.proj_in.lora_A.weight`) or that it knows how to
convert. A file saved straight off the model with peft
(`transformer.save_lora_adapter` without the pipeline wrapper) carries the
module names alone - `proj_in.lora_A.weight` - and the MiniMax-H3 mixin, for
one, loads nothing from it: it treats a file as unprefixed only when a key
carries peft's `.default.` infix, and otherwise warns and returns. Viggle's
Remake LoRAs are such files.

dw re-keys such a file under `transformer.` and passes the state dict on, so
diffusers' own routing decides the partition (on MiniMax-H3 ref2va that is
`transformer_ref`, the only one loaded). The check runs only after the
normal load has matched nothing (`adapters.load_loras`), so a file diffusers
loads today takes exactly the path it took before, on any pipeline.

What this module will read:
- a `.safetensors` file, never a pickle, and only one already in the local
  Hugging Face cache - the failed normal load is what downloaded it, so dw
  itself fetches nothing and names no path the Hub cache did not give it;
- its header first (key names and `__metadata__`), the tensors only once
  the header has shown the file to be bare-key.
"""

import json
import logging

logger = logging.getLogger("dw")

# The name diffusers reads when an entry names no weight file
DEFAULT_WEIGHT_NAME = "pytorch_lora_weights.safetensors"

# Component prefixes the LoRA mixins route on. A key starting with one of
# these, or with a name the pipeline's own mixin lists, is not bare
_COMPONENT_PREFIXES = frozenset(
    {
        "transformer",
        "transformer_ref",
        "transformer_2",
        "unet",
        "text_encoder",
        "text_encoder_2",
        "text_encoder_3",
        "prior",
        "decoder",
    }
)

# peft's LoRA factor names: a key carrying neither is some other format
# (Kohya's lora_down/lora_up, LoKr, ...) that a mixin may convert itself
_LORA_FACTORS = (".lora_A.", ".lora_B.")


def cached_weight_file(model_name, lora):
    """The local path of the entry's safetensors file in the Hub cache, or
    None when the entry does not name one that is cached.

    `lora` is the entry's loader keywords (`weight_name`, `subfolder`,
    `revision`, `cache_dir`), as passed to load_lora_weights.
    """
    if not isinstance(model_name, str):
        return None
    weight_name = lora.get("weight_name") or DEFAULT_WEIGHT_NAME
    if not isinstance(weight_name, str) or not weight_name.endswith(".safetensors"):
        return None
    subfolder = lora.get("subfolder")
    filename = f"{subfolder.strip('/')}/{weight_name}" if subfolder else weight_name

    from huggingface_hub import try_to_load_from_cache

    try:
        path = try_to_load_from_cache(
            model_name,
            filename,
            cache_dir=lora.get("cache_dir"),
            revision=lora.get("revision"),
        )
    except Exception as e:  # an invalid repo id is not a bare-key file
        logger.debug(f"LoRA {model_name}/{filename}: not resolved in the cache ({e})")
        return None
    return path if isinstance(path, str) and path.endswith(".safetensors") else None


def has_component_prefix(key, known_prefixes=()):
    """Whether a LoRA key names the component it belongs to: its first
    segment is a mixin's routing prefix (`known_prefixes`, or a common one)."""
    return key.split(".", 1)[0] in _COMPONENT_PREFIXES | set(known_prefixes or ())


def is_bare_key(keys, known_prefixes=()):
    """Whether a LoRA file's keys are bare diffusers module names.

    True when every key is a peft LoRA factor (`lora_A`/`lora_B`), none
    carries a component prefix (the mixin's own `known_prefixes`, or one of
    the common ones) and none carries peft's `.default.` infix.
    """
    keys = list(keys)
    if not keys:
        return False
    for key in keys:
        if ".default." in key or has_component_prefix(key, known_prefixes):
            return False
        if not any(factor in key for factor in _LORA_FACTORS):
            return False
    return True


def _file_alpha(file_metadata):
    """The network alpha a safetensors `__metadata__` records, or None.

    diffusers writes its adapter config as JSON under `lora_adapter_metadata`
    (`lora_alpha`, with `alpha_pattern` for per-module exceptions); some
    files record a plain `alpha` entry instead. A per-module pattern is not a
    single figure, so it yields None and the layers keep `alpha == rank`.
    """
    if not file_metadata:
        return None
    raw = file_metadata.get("lora_adapter_metadata")
    if raw:
        try:
            config = json.loads(raw)
        except ValueError:
            config = None
        if isinstance(config, dict):
            for prefix in ("", "transformer."):
                alpha = config.get(f"{prefix}lora_alpha")
                if alpha is not None and not config.get(f"{prefix}alpha_pattern"):
                    try:
                        return float(alpha)
                    except (TypeError, ValueError):
                        return None
    if file_metadata.get("alpha") is not None:
        try:
            return float(file_metadata["alpha"])
        except (TypeError, ValueError):
            return None
    return None


def read_bare_key_file(path, known_prefixes=()):
    """(state_dict re-keyed under `transformer.`, alpha or None) for a
    bare-key safetensors file, or None when the file is not bare-key.

    The header is read first; the tensors are loaded only for a bare-key
    file.
    """
    if not isinstance(path, str) or not path.endswith(".safetensors"):
        return None
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        if not is_bare_key(keys, known_prefixes):
            return None
        file_metadata = f.metadata()
        state_dict = {f"transformer.{key}": f.get_tensor(key) for key in keys}
    return state_dict, _file_alpha(file_metadata)
