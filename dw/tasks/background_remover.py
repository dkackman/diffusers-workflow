"""remove_background: cut a subject out of its background into an RGBA image.

Two models, chosen by `model_name` from a fixed list (#2051). Each choice
maps here to one fixed repo, so no caller value reaches `from_pretrained`,
`hf_hub_download` or `trust_remote_code`:

- "ben3": PramaLLC/BEN3's ONNX export, read at a pinned commit and run on
  onnxruntime - no remote code. Its inference reproduces
  bench/matting_probe.py's `ben3_matte`, the path the matting bench scored.
- "rmbg-2.0": briaai/RMBG-2.0 through transformers, which runs the repo's
  own modelling code (`trust_remote_code=True`); gated on the Hub.

Every run names the weights it used on its events (`announced_model`), and
a BEN3 run names the onnxruntime provider it ran on: over MCP the events are
the only record of which model made a cutout.

Import-light by design: torch, torchvision, transformers and onnxruntime are
imported inside the loaders, so the plan's weight lookup and `dw.serve`
never load an inference runtime (tests/test_background_remover.py).
"""

import weakref

import numpy as np
from PIL import Image

from ..task_domains import choice_errors
from .model_cache import announced_model
from .weights import file_entries, repo_entries

COMMAND = "remove_background"

BEN3 = "ben3"
RMBG_2 = "rmbg-2.0"
# BEN3 is the default: Don accepted the DINOv3 field-of-use terms its encoder
# carries over RMBG-2.0's non-commercial, gated, remote-code ones (#2050)
DEFAULT_MODEL = BEN3
MODEL_CHOICES = (BEN3, RMBG_2)

BEN3_REPO = "PramaLLC/BEN3"
BEN3_FILE = "ben3.onnx"
BEN3_REVISION = "65375e59851e9ce58ca5033bfa44f4ff75aa00d5"
RMBG_REPO = "briaai/RMBG-2.0"

# What `plan.licenses` quotes for each choice
BEN3_LICENSE = (
    "PramaLLC BEN3 (matting): MIT code with a DINOv3-licensed encoder; the "
    "DINOv3 License bars military, weapons, nuclear and trade-controlled use."
)
RMBG_LICENSE = "BRIA RMBG-2.0 (background removal): CC BY-NC 4.0, non-commercial."

# BEN3's ONNX graph: a square input in [0, 1], no normalisation
BEN3_SIZE = 1024
BEN3_INPUT = "images"
BEN3_OUTPUTS = ["masks", "scores"]


def model_choice(arguments):
    """The `model_name` a step runs: its own when given as a literal, else
    the default (an unset value, or one a later step supplies)."""
    value = (arguments or {}).get("model_name", DEFAULT_MODEL)
    return value if value in MODEL_CHOICES else DEFAULT_MODEL


def required_weights(arguments):
    """The weights the chosen model loads, for the plan (dw/tasks/weights.py)."""
    if model_choice(arguments) == BEN3:
        return file_entries(BEN3_REPO, BEN3_FILE, revision=BEN3_REVISION)
    return repo_entries(RMBG_REPO)


def license_terms(arguments):
    """The chosen model's terms, for `plan.licenses`."""
    return BEN3_LICENSE if model_choice(arguments) == BEN3 else RMBG_LICENSE


def remove_background_errors(arguments):
    """[(argument, message)] for a `model_name` outside the fixed choices -
    the validate-time refusal, worded as the run's own."""
    return choice_errors(COMMAND, arguments)


def remove_background(image, model_name=DEFAULT_MODEL, device=None):
    """Cut the subject out of an image, returning an RGBA PNG-ready image at
    the source size whose alpha is the subject's matte.

    Args:
        image: The image to process
        model_name: Which matting model cuts the subject out - 'ben3', the
            default (BEN3, MIT code with a DINOv3-licensed encoder whose
            licence bars military, weapons, nuclear and trade-controlled use,
            see docs/ATTRIBUTIONS.md; ONNX, not gated) or 'rmbg-2.0'
            (RMBG-2.0, CC BY-NC 4.0, gated, runs remote code)
        device: Device override for this task (e.g. cpu, cuda:1) - BEN3 runs
            on CUDA through onnxruntime, and on the CPU everywhere else
    """
    if model_name not in MODEL_CHOICES:
        raise ValueError(
            f"{COMMAND} needs 'model_name' as one of {list(MODEL_CHOICES)}, "
            f"got {model_name!r}"
        )
    if model_name == BEN3:
        return _ben3_cutout(image, device)
    return _rmbg_cutout(image, device)


def ben3_providers(device):
    """The onnxruntime providers for `device`: CUDA on its card index, then
    the CPU, for a CUDA device; the CPU alone for anything else."""
    from .. import get_device_type

    if get_device_type(device) != "cuda":
        return ["CPUExecutionProvider"]
    index = 0
    text = str(device) if device is not None else ""
    if ":" in text:
        index = int(text.rpartition(":")[2])
    return [("CUDAExecutionProvider", {"device_id": index}), "CPUExecutionProvider"]


def ben3_session(device, command=COMMAND):
    """The cached onnxruntime session for BEN3 on `device`, its load named
    on the run's events."""

    def load():
        try:
            import onnxruntime
        except ImportError as error:
            fallback = f", or use model_name='{RMBG_2}'" if command == COMMAND else ""
            raise RuntimeError(
                f"{command} with BEN3 needs onnxruntime, which "
                f"this platform's install does not carry - `pip install "
                f"onnxruntime` adds it{fallback}"
            ) from error
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=BEN3_REPO, filename=BEN3_FILE, revision=BEN3_REVISION
        )
        return onnxruntime.InferenceSession(path, providers=ben3_providers(device))

    return _announced(
        ("background_remover", BEN3_REPO, str(device)), load, BEN3, command
    )


# Each choice's name on the run's events, and where its weights come from
_SOURCES = {
    BEN3: dict(label="BEN3", repo=BEN3_REPO, revision=BEN3_REVISION),
    RMBG_2: dict(label="RMBG-2.0", repo=RMBG_REPO, revision=None),
}


def _announced(key, load, model_name, command=COMMAND):
    """The cached model for `model_name`, named on the run's events; a cold
    load's `loading` phase hands back to the task's own afterwards."""
    from ..events import emit_phase

    model, loaded = announced_model(key, load, command=command, **_SOURCES[model_name])
    if loaded:
        emit_phase("task", detail=command)
    return model


def cpu_warning(session, device, command=COMMAND):
    """Why a BEN3 cutout (or `command`'s matte) runs on the CPU, or None when
    it runs on CUDA: the device is not a CUDA one, or onnxruntime could not
    start CUDA on it."""
    from .. import get_device_type

    device_type = get_device_type(device)
    active = list(session.get_providers())
    if device_type != "cuda":
        return (
            f"{command}: BEN3 runs on CUDA or the CPU, and this device is "
            f"{device_type}; it ran on the CPU"
        )
    if not active or active[0] != "CUDAExecutionProvider":
        return (
            f"{command}: BEN3 could not start onnxruntime's CUDA provider on "
            f"{device} (providers {active}); it ran on the CPU"
        )
    return None


# What each run has already been told - which provider BEN3 ran on, that it
# ran on the CPU: once a run, not once a frame of a clip (per_frame calls the
# task once for each)
_TOLD_RUNS = weakref.WeakKeyDictionary()


def _once_per_run(kind, emit, message, **data):
    from ..events import current_context

    context = current_context()
    if context is not None:
        told = _TOLD_RUNS.setdefault(context, set())
        if kind in told:
            return
        told.add(kind)
    emit(message, **data)


def report_provider(session, device, command=COMMAND):
    """Name the onnxruntime provider BEN3 ran on for `command`, and warn when
    it is the CPU - once a run each, per command."""
    from ..events import emit_log, emit_warning

    active = list(session.get_providers())
    provider = active[0] if active else "none"
    _once_per_run(
        (command, "provider"),
        emit_log,
        f"{command}: BEN3 ran on onnxruntime {provider} ({device})",
        command=command,
        model="BEN3",
        provider=provider,
    )
    warning = cpu_warning(session, device, command)
    if warning is not None:
        _once_per_run((command, "cpu"), emit_warning, warning)


def pick_mask(masks, scores):
    """Each batch item's mask at its highest score: masks (B, K, H, W) and
    scores (B, K) give (B, H, W)."""
    best = np.argmax(scores, axis=1)
    return masks[np.arange(masks.shape[0]), best]


def ben3_alpha(session, image):
    """BEN3's matte for a PIL image, as an 8-bit L image at its size."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    x = np.asarray(rgb.resize((BEN3_SIZE, BEN3_SIZE), Image.BILINEAR), np.float32)
    x = (x / 255.0).transpose(2, 0, 1)[None]
    masks, scores = session.run(BEN3_OUTPUTS, {BEN3_INPUT: x})
    mask = np.clip(pick_mask(np.asarray(masks), np.asarray(scores))[0], 0.0, 1.0)
    alpha = Image.fromarray((mask * 255).round().astype(np.uint8))
    return alpha.resize((w, h), Image.BILINEAR)


def _ben3_cutout(image, device):
    session = ben3_session(device)
    report_provider(session, device)
    cutout = image.convert("RGB")
    cutout.putalpha(ben3_alpha(session, image))
    return cutout


def _rmbg_cutout(image, device):
    import torch
    from torchvision import transforms

    def load_model():
        from transformers import AutoModelForImageSegmentation

        model = AutoModelForImageSegmentation.from_pretrained(
            RMBG_REPO, trust_remote_code=True
        )
        model.to(device)
        model.eval()
        return model

    model = _announced(
        ("background_remover", RMBG_REPO, str(device)), load_model, RMBG_2
    )

    transform_image = transforms.Compose(
        [
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    working_copy = image.copy()
    input_images = transform_image(working_copy).unsqueeze(0).to(device)

    with torch.no_grad():
        preds = model(input_images)[-1].sigmoid().cpu()
    pred = preds[0].squeeze()
    pred_pil = transforms.ToPILImage()(pred)
    mask = pred_pil.resize(working_copy.size)
    working_copy.putalpha(mask)
    return working_copy
