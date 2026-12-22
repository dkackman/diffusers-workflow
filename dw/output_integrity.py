"""Refuse a non-finite (NaN or +/-Inf) output before anything is written from it.

A numeric blow-up - an fp16 VAE overflowing, an int8 transformer saturating -
does not raise inside diffusers. It comes back as NaN, the writers cast that to
undefined bytes, and the job "succeeds" with a black picture or a silent track
after the full GPU run (#2018). A NaN is a failure, not a value to clamp, so
the step fails, naming what to look at: which output, how many values, the
tensor dtype, the step's dtype and quantization, and the device.

`refuse_non_finite` walks one output value: torch tensors (floating dtypes,
checked on their own device), numpy float arrays, `AudioTrack` / `AudioVideo`
(frames and audio separately), diffusers output objects, and lists, tuples and
dicts of these. Integer, bool and PIL values cannot hold NaN and are skipped.
The NaN/Inf counts are only taken on the failure path; a clean output costs one
`isfinite().all()` per array.

Callers: `Pipeline._run_once` on the raw pipeline output (every segment of a
chain, before `chain_spill` encodes it), and - through `guard_postprocess` -
on the float tensor a pipeline hands its `image_processor` /
`video_processor`, before the default `pil` output turns NaN into black; `Result._artifacts_for` for task
outputs before any file is opened, and the writers (`frames_for_encoding`,
`warn_without_headroom`) as the last line of defence. The message carries no
`Step '...'` prefix: the worker labels a failure once (#1719).
"""

from collections.abc import Mapping
from contextlib import contextmanager

import numpy

from .events import emit_warning

# A pipeline output's field, said the way a person names it
_COMPONENT_NAMES = {
    "images": "image",
    "image": "image",
    "frames": "video frames",
    "videos": "video frames",
    "video": "video frames",
    "audio": "audio",
    "audios": "audio",
    "waveform": "audio",
    "prediction": "prediction",
}


class NonFiniteOutputError(ValueError):
    """An output holds NaN or +/-Inf values and was not saved.

    `details` carries the fields the message names, for the
    `non_finite_output` event and for tests.
    """

    def __init__(self, message, details):
        super().__init__(message)
        self.details = details


def _component_for(key, component):
    return _COMPONENT_NAMES.get(str(key), component if component else str(key))


def _is_array(value):
    torch = _torch()
    return isinstance(value, numpy.ndarray) or (
        torch is not None and isinstance(value, torch.Tensor)
    )


def _all_finite(value):
    """True when the array has no NaN/Inf, or is not a float/complex one."""
    if isinstance(value, numpy.ndarray):
        if value.dtype.kind not in "fc" or value.size == 0:
            return True
        return bool(numpy.isfinite(value).all())
    if not (value.is_floating_point() or value.is_complex()) or value.numel() == 0:
        return True
    return bool(_torch().isfinite(value).all())


def _first_non_finite(value, component):
    """(component, array) of the first non-finite array in `value`, or None."""
    if _is_array(value):
        return None if _all_finite(value) else (component, value)
    if isinstance(value, (str, bytes, int, float, bool)) or value is None:
        return None

    from .media_types import AudioTrack, AudioVideo

    if isinstance(value, AudioVideo):
        return _first_non_finite(value.frames, "video frames") or _first_non_finite(
            value.audio, "audio"
        )
    if isinstance(value, AudioTrack):
        return _first_non_finite(value.audio, "audio")
    if isinstance(value, Mapping):
        # A diffusers BaseOutput is an OrderedDict of its non-None fields,
        # so its field names say which output this is
        for key, item in value.items():
            found = _first_non_finite(item, _component_for(key, None))
            if found:
                return found
        return None
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _first_non_finite(item, component)
            if found:
                return found
        return None
    return None


def _torch():
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dependency in practice
        return None
    return torch


def _counts(array):
    """(nan, inf, total, dtype) of an array that failed the finite check."""
    torch = _torch()
    if torch is not None and isinstance(array, torch.Tensor):
        nan = int(torch.isnan(array).sum())
        inf = int(torch.isinf(array).sum())
        return nan, inf, array.numel(), str(array.dtype).replace("torch.", "")
    return (
        int(numpy.isnan(array).sum()),
        int(numpy.isinf(array).sum()),
        int(array.size),
        str(array.dtype),
    )


def refuse_non_finite(value, *, component, context):
    """Raise NonFiniteOutputError if `value` holds any NaN or +/-Inf.

    Args:
        value: One output - a tensor, array, AudioTrack, AudioVideo, a
            diffusers output object, or a list/tuple/dict of these
        component: What the value is when its own shape does not say
            (image, video frames, audio, prediction); a diffusers output's
            field name or an AudioVideo's part overrides it
        context: Where it came from, a dict with any of `source` (the
            pipeline or task), `pipeline_dtype`, `quantization` and `device`

    Emits a `non_finite_output` warning before raising: a failed job leaves
    no terminal event, so the counts would otherwise reach only the error
    text.
    """
    found = _first_non_finite(value, component)
    if found is None:
        return
    found_component, array = found
    nan, inf, total, dtype = _counts(array)
    details = {
        "component": found_component,
        "nan": nan,
        "inf": inf,
        "total": total,
        "dtype": dtype,
        "source": context.get("source"),
        "pipeline_dtype": context.get("pipeline_dtype") or "n/a",
        "quantization": context.get("quantization") or "none",
        "device": str(context.get("device") or getattr(array, "device", "cpu")),
    }
    source = f" from {details['source']}" if details["source"] else ""
    message = (
        f"The {found_component} output{source} is not finite: {nan} NaN and "
        f"{inf} Inf of {total} values ({dtype}; pipeline dtype "
        f"{details['pipeline_dtype']}, quantization: {details['quantization']}, "
        f"device {details['device']}). Nothing was saved."
    )
    if details["pipeline_dtype"] != "n/a":
        message += (
            " NaN or Inf from a pipeline is a numeric overflow, usually from a "
            "reduced-precision dtype or quantization on one of its components - "
            "a wider dtype for that component is the usual fix."
        )
    emit_warning(message, kind="non_finite_output", **details)
    raise NonFiniteOutputError(message, details)


def describe_dtypes(pipeline):
    """The pipeline's dtype, plus each component whose dtype differs from it -
    an fp16 VAE inside a bf16 pipeline is exactly what this error is about."""
    base = getattr(pipeline, "dtype", None)
    base_name = _dtype_name(base)
    differing = []
    components = getattr(pipeline, "components", None)
    if isinstance(components, Mapping):
        for name, module in components.items():
            dtype = _module_dtype(module)
            if dtype is not None and _dtype_name(dtype) != base_name:
                differing.append(f"{name} {_dtype_name(dtype)}")
    if not differing:
        return base_name
    return f"{base_name or 'n/a'} ({', '.join(differing)})"


def _module_dtype(module):
    try:
        return getattr(module, "dtype", None) if hasattr(module, "parameters") else None
    except Exception:
        return None


def _dtype_name(dtype):
    if dtype is None:
        return None
    return str(dtype).replace("torch.", "")


def describe_quantization(pipeline_definition):
    """Each component's quantization in a pipeline definition, read
    generically: `component=ConfigType` for every `quantization_config`
    found, whether on a component's own definition or a per-component map
    under the pipeline's `from_pretrained_arguments`. "none" when there is
    none."""
    found = []
    _collect_quantization(pipeline_definition, None, found)
    return ", ".join(found) if found else "none"


def _collect_quantization(node, owner, found):
    if isinstance(node, Mapping):
        for key, item in node.items():
            if key == "quantization_config" and isinstance(item, Mapping):
                if "configuration" in item:
                    found.append(_quantization_entry(owner, item))
                else:
                    for component, config in item.items():
                        if isinstance(config, Mapping):
                            found.append(_quantization_entry(component, config))
            else:
                _collect_quantization(
                    item, key if isinstance(item, Mapping) else owner, found
                )
    elif isinstance(node, list):
        for item in node:
            _collect_quantization(item, owner, found)


def _quantization_entry(component, config):
    configuration = config.get("configuration")
    config_type = (
        configuration.get("config_type") if isinstance(configuration, Mapping) else None
    )
    name = getattr(config_type, "__name__", None) or str(config_type or "quantized")
    name = name.rsplit(".", 1)[-1]
    return f"{component}={name}" if component else name


# The processors diffusers itself names on a pipeline, the method that turns
# their float tensor into PIL / uint8, and what that tensor is. Nothing here
# names a model: every stock pipeline and modular block calls these.
_POSTPROCESSORS = (
    ("image_processor", "postprocess", "image"),
    ("video_processor", "postprocess_video", "video frames"),
)


@contextmanager
def guard_postprocess(pipeline, context):
    """Check what a pipeline postprocesses, for the duration of one call.

    A pipeline's default `output_type` `pil` converts the decoded float
    tensor to PIL inside diffusers, where NaN is cast to black before dw
    sees the output (#2018). While this is entered, the live pipeline's
    `image_processor.postprocess` and `video_processor.postprocess_video`
    (when present) run `refuse_non_finite` on the tensor they receive first.
    The wrap goes on the processor instance, so a modular pipeline's blocks,
    which reach it through `components`, see it too; the originals come back
    in a `finally`, after a success or a failure.

    A pipeline without these processors - one that hand-rolls
    `numpy_to_pil` - is left alone, covered only for float outputs.

    Args:
        pipeline: The live diffusers pipeline about to be called
        context: As `refuse_non_finite`'s `context`
    """
    restore = []
    try:
        for attribute, method, component in _POSTPROCESSORS:
            processor = _processor(pipeline, attribute)
            original = getattr(processor, method, None) if processor else None
            if not callable(original):
                continue
            own = method in getattr(processor, "__dict__", {})
            setattr(
                processor,
                method,
                _checked(original, component, context),
            )
            restore.append((processor, method, own, original))
        yield
    finally:
        for processor, method, own, original in reversed(restore):
            if own:
                setattr(processor, method, original)
            else:
                processor.__dict__.pop(method, None)


def _processor(pipeline, attribute):
    try:
        return getattr(pipeline, attribute, None)
    except Exception:  # a modular pipeline's lookup of a missing component
        return None


def _checked(original, component, context):
    def postprocess(*args, **kwargs):
        if kwargs.get("output_type", args[1] if len(args) > 1 else None) != "latent":
            tensor = args[0] if args else kwargs.get("image", kwargs.get("video"))
            refuse_non_finite(tensor, component=component, context=context)
        return original(*args, **kwargs)

    return postprocess
