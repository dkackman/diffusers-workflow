"""diffusers-workflow: device detection and the startup that configures it.

The default torch device is deliberately never set. Diffusers loads weights
into system memory and then places them, onto the device or under offload
hooks; a default device of 'cuda' would build every module directly in VRAM
and run a large pipeline out of memory before any offload hook exists. Device
placement is explicit throughout dw.
"""

from .settings import resolve_path, load_settings
from .log_setup import setup_logging
import functools
import gc
import os
import re
import logging
import subprocess
import sys
import warnings
from dotenv import load_dotenv

load_dotenv()  # Loads .env from current directory

# Allow MPS to use all available unified memory by default
# This prevents "MPS backend out of memory" errors with large models
# Users can override by setting these env vars before import
if "PYTORCH_MPS_HIGH_WATERMARK_RATIO" not in os.environ:
    os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

# Let the CUDA allocator grow segments instead of fragmenting fixed-size ones.
# Multi-step workflows churn differently-shaped allocations (generate, upscale,
# interpolate), and fragmentation is what OOMs a card that nominally has room
if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def _parallel_loading_default(platform):
    """Whether diffusers loads a sharded checkpoint on several threads.

    A pure cold-start win on CUDA. On MPS the loader threads each copy their
    tensors onto the device at once, and that segfaulted LTX-2.5's SDNQ
    transformer load (exit 139, four threads inside copy_ to mps) where the
    serial load succeeded in 39s. diffusers reads the variable once at import,
    before dw can ask torch for a device, so this goes by platform: macOS has
    no CUDA, and its accelerator is always MPS."""
    return "false" if platform == "darwin" else "true"


if "HF_ENABLE_PARALLEL_LOADING" not in os.environ:
    os.environ["HF_ENABLE_PARALLEL_LOADING"] = _parallel_loading_default(sys.platform)


def _set_numpy_hugepage_default(environ, platform):
    """NUMPY_MADVISE_HUGEPAGE=0 on Linux, keeping any value already set.

    numpy otherwise asks for huge pages on large arrays, which on a Linux host
    with THP defrag=madvise can stall in memory compaction: video decode and
    save held up for minutes (#2226, #2337). numpy reads the variable once, at
    its first import, so nothing may import numpy above this call."""
    if platform == "linux":
        environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")


_set_numpy_hugepage_default(os.environ, sys.platform)


def _set_ffmpeg_start_default(environ):
    """Start ffmpeg without running Python in the forked child, keeping any
    value already set.

    imageio-ffmpeg otherwise passes a `preexec_fn`, and with one the child runs
    every library's at-fork hooks before it becomes ffmpeg. With anyio 4.17,
    which adds such a hook, CI's suite hung waiting on that child, and without
    the `preexec_fn` it did not (#2342). The cost, except on Windows, where
    this changes nothing: Ctrl-C in a terminal reaches ffmpeg too."""
    environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")


_set_ffmpeg_start_default(os.environ)


def _inductor_cache_dir_default(environ):
    """Where torch.compile keeps its on-disk cache.

    Inductor's own default is /tmp/torchinductor_<user>, which a reboot wipes.
    A fresh worker always retraces, but a cache hit skips codegen and kernel
    builds - most of a cold compile, about 90s of MiniMax-H3's first step on a
    3090 - so the user's cache directory keeps that paid once per shape rather
    than once per boot. An empty XDG_CACHE_HOME counts as unset, per the spec."""
    base = environ.get("XDG_CACHE_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache"
    )
    return os.path.join(base, "dw", "torchinductor")


if "TORCHINDUCTOR_CACHE_DIR" not in os.environ:
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = _inductor_cache_dir_default(os.environ)


def _without_jit_profiling_quirk(value):
    """SB_DISABLE_QUIRKS with disable_jit_profiling in it, keeping what was set.

    Importing speechbrain (the speech and voice tasks) switches the whole
    process to torch's legacy JIT executor, whose graph fuser has no MPS
    backend. The worker persists between jobs, so every later TorchScript
    model in it - the zoe depth processor's attractor layers - then failed
    with "Unknown device for graph fuser" (#2137)."""
    quirks = [name for name in (value or "").split(",") if name]
    if "disable_jit_profiling" not in quirks:
        quirks.append("disable_jit_profiling")
    return ",".join(quirks)


os.environ["SB_DISABLE_QUIRKS"] = _without_jit_profiling_quirk(
    os.environ.get("SB_DISABLE_QUIRKS")
)

# The one Triton matmul config dw pins SDNQ to (#1910). Left alone, sdnq
# autotunes sdnq_scaled_mm_kernel inside a denoise step whenever the sequence
# length lands in a bucket it has not seen: 15 configs compiled and timed for
# each linear shape, 4-7 minutes of MiniMax-H3's first step on a 3090. With
# one config Triton has nothing to benchmark
_SDNQ_MATMUL_PIN = {
    "SDNQ_TRITON_MM_BLOCK_SIZE_M_LIST": "64",
    "SDNQ_TRITON_MM_BLOCK_SIZE_N_LIST": "128",
    "SDNQ_TRITON_MM_BLOCK_SIZE_K_LIST": "64",
    "SDNQ_TRITON_MM_GROUP_SIZE_M_LIST": "8",
    "SDNQ_TRITON_MM_NUM_STAGES_LIST": "4",
}


def _pin_sdnq_matmul(environ, cuda_version):
    """Pin SDNQ's Triton matmul autotune to one config on a CUDA torch build.

    Each variable is set only if unset, so an operator's own value wins (naming
    several values turns the autotune back on). sdnq reads them once, when it is
    imported, so this has to run first. `cuda_version` is torch.version.cuda:
    the build is asked, not the card, so that importing dw never touches CUDA."""
    if cuda_version is None:
        return
    for name, value in _SDNQ_MATMUL_PIN.items():
        environ.setdefault(name, value)


# Suppress all common library warnings before any imports
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
# ...except torch's notice that an op the MPS backend lacks ran on the CPU. With
# PYTORCH_ENABLE_MPS_FALLBACK set (the fp4-fp8-for-torch-mps autoload sets it)
# that is otherwise a step that got several times slower with nothing to say why.
# Later filters take precedence, so this one wins over the blanket ignore above
warnings.filterwarnings(
    "default",
    message=r".*not currently supported on the MPS backend and will fall back",
    category=UserWarning,
)

# Eager (but guarded) import of torch. This module's own top-level code needs
# torch's exceptions/types unconditionally to detect its absence gracefully
# (see _TORCH_AVAILABLE below) rather than deferring the try/except to first
# use everywhere torch is touched. It would be nice for a torch-free path like
# `python -m dw.validate` (pure JSON schema validation) to skip this multi-
# second import, but that isn't achievable by changing dw/__init__.py alone:
# dw/validate.py imports dw/workflow.py, which does its own unconditional
# `import torch` at module scope (Workflow.run() uses torch.Generator() for
# seeding) - so torch loads regardless of what this module does. Making the
# import here lazy without also restructuring dw/workflow.py's random-seed
# handling would just move the cost around, not remove it, and touching
# dw/workflow.py's import structure is a larger, riskier change than this
# fix pass is meant to make. Left eager on purpose; see the audit notes for
# why a real fix needs to start in dw/workflow.py, not here.
try:
    import torch
    import diffusers
    from packaging import version

    _TORCH_AVAILABLE = True
    # Before anything imports sdnq, which nothing above this line does
    _pin_sdnq_matmul(os.environ, torch.version.cuda)
except ImportError as e:
    _TORCH_AVAILABLE = False
    _TORCH_IMPORT_ERROR = e
    # Create dummy objects to prevent AttributeError
    torch = None
    diffusers = None
    version = None


def _read_version():
    # Single-sourced from pyproject.toml. A regex on the text is enough for
    # one line, without parsing the whole file. In a wheel install there is
    # no pyproject on disk - the package metadata carries it.
    try:
        pyproject = os.path.join(os.path.dirname(__file__), "..", "pyproject.toml")
        with open(pyproject, encoding="utf-8") as f:
            match = re.search(r'^version = "([^"]+)"$', f.read(), re.MULTILINE)
        if match:
            return match.group(1)
    except OSError:
        pass
    try:
        from importlib.metadata import version

        return version("diffusers-workflow")
    except Exception:
        return "unknown"


__version__ = _read_version()

settings = load_settings()


def detect_device():
    """
    Detect the best device available on this machine.
    Priority: CUDA > MPS > CPU

    Returns:
        str: Device identifier ('cuda', 'mps', or 'cpu')
    """
    if not _TORCH_AVAILABLE:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def get_device():
    """
    Get the device to run on.

    An explicit choice wins over detection - the DW_DEVICE environment variable for a
    single run, or the 'device' setting for a standing one. Either can name a specific
    accelerator ('cuda:1'), force a CPU run to rule out a GPU-specific problem, or pin
    a machine that has both to one backend.

    Returns:
        str: Device identifier ('cuda', 'cuda:1', 'mps', 'cpu', ...)
    """
    if not _TORCH_AVAILABLE:
        return "cpu"

    configured_device = os.environ.get("DW_DEVICE") or settings.device
    if configured_device:
        try:
            # Only checks that torch understands the name - whether the machine has
            # that device surfaces when a model is loaded onto it
            torch.device(configured_device)
            return configured_device
        except (RuntimeError, TypeError, ValueError) as e:
            logging.warning(f"Ignoring invalid configured device: {e}")

    return detect_device()


def get_device_type(device=None):
    """
    Get the backend a device belongs to - 'cuda' for 'cuda:1', 'mps' for 'mps'.

    A device identifier can carry an index, so comparisons against a backend name have
    to be made on the type alone or a device like 'cuda:1' matches nothing.

    Args:
        device: Device identifier, or None to use the device dw is running on

    Returns:
        str: Backend name ('cuda', 'mps', 'xpu', 'cpu', ...)
    """
    if not _TORCH_AVAILABLE:
        return "cpu"

    return torch.device(device if device is not None else get_device()).type


def backend_available(device_type):
    """
    Whether this machine can actually run on a backend.

    Only the backends dw knows how to probe get an answer. An unrecognized one is
    reported available rather than guessed at, so a device torch understands and dw
    does not is left alone instead of being rewritten.

    Args:
        device_type: Backend name ('cuda', 'mps', 'cpu', ...)

    Returns:
        bool: Whether the backend is usable here
    """
    if not _TORCH_AVAILABLE:
        return device_type == "cpu"

    if device_type == "cpu":
        return True

    if device_type == "cuda":
        return torch.cuda.is_available()

    if device_type == "mps":
        return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

    is_available = getattr(getattr(torch, device_type, None), "is_available", None)
    return bool(is_available()) if callable(is_available) else True


def resolve_device(requested):
    """
    Translate a device a workflow asked for into one this machine has.

    A device named in a workflow is nearly always the author saying 'the accelerator'
    rather than 'specifically NVIDIA', so a workflow written on a CUDA box runs on a
    Mac and back again. The backend is what gets translated - an index is left alone
    when the backend matches, since 'cuda:1' on a single-GPU CUDA box is a genuine
    mistake and not a portability problem. A CPU device is never rewritten: pinning a
    step to the CPU is how a GPU-specific problem gets ruled out.

    Args:
        requested: Device identifier from a workflow, or None for no override

    Returns:
        The device to use, or None if None was passed
    """
    if requested is None or not _TORCH_AVAILABLE:
        return requested

    try:
        device = torch.device(requested)
    except (RuntimeError, TypeError, ValueError):
        # Not a device torch understands - let the failure surface where it is used
        return requested

    if device.type == "cpu" or backend_available(device.type):
        return requested

    target = get_device()
    if device.index is not None:
        logging.warning(
            f"Workflow asks for '{requested}', which this machine has no {device.type} "
            f"backend for - running on {target}. The device index is dropped, so a "
            "workflow that meant to spread work across accelerators will not."
        )
    else:
        logging.warning(
            f"Workflow asks for '{requested}', which this machine has no {device.type} "
            f"backend for - running on {target}"
        )

    return target


def get_autocast_device_type():
    """
    Get the device type to use for torch.autocast.
    MPS doesn't support autocast, so use 'cpu' for MPS devices.

    Returns:
        str: Device type for autocast ('cuda' or 'cpu')
    """
    if get_device_type() == "cuda":
        return "cuda"

    # MPS and CPU both use 'cpu' for autocast
    return "cpu"


def preferred_task_dtype(device=None):
    """
    Get the preferred torch dtype for a lightweight inference task (captioning,
    text generation, diffusion upscaling, depth estimation).

    fp16 produces NaN values on MPS and is unsupported by many CPU operations,
    so only CUDA gets it - everything else runs in fp32.

    Args:
        device: Device identifier, or None to use the device dw is running on

    Returns:
        torch.dtype: torch.float16 on CUDA, torch.float32 otherwise (or None
            if torch isn't available)
    """
    if not _TORCH_AVAILABLE:
        return None

    return torch.float16 if get_device_type(device) == "cuda" else torch.float32


# Where transformers and diffusers memoize tensors: model, processor and
# pipeline code. Their utils are left alone, since the lru_caches there are
# warn-once and availability checks
_TENSOR_CACHE_MODULES = (
    "transformers.models.",
    "transformers.image_processing",
    "transformers.video_processing",
    "diffusers.models.",
    "diffusers.pipelines.",
)


def clear_library_tensor_caches():
    """
    Empty the module-level lru_caches of transformers and diffusers.

    Those libraries memoize position embeddings and the like on the function
    rather than on the model (SAM2's is 64 MB on the card), so the tensor
    stays allocated after every reference to the model is gone (#1800).

    Returns:
        int: How many caches held something and were emptied
    """
    wrapper_type = type(functools.lru_cache(maxsize=1)(len))
    cleared = 0
    for obj in gc.get_objects():
        if type(obj) is not wrapper_type:
            continue
        module = str(getattr(obj, "__module__", ""))
        if module.startswith(_TENSOR_CACHE_MODULES) and obj.cache_info().currsize:
            obj.cache_clear()
            cleared += 1
    return cleared


def empty_device_cache(synchronize=False):
    """
    Empty the allocator cache of the device dw is configured for, if its
    backend has one. A no-op on CPU.

    Dispatch honors the DW_DEVICE/settings override (via get_device_type())
    but also checks the backend's own availability before calling into it,
    matching the belt-and-suspenders checks the call sites used to do
    individually.

    Args:
        synchronize: Also block until pending device work completes before
            returning. Skipped by default - it's expensive and callers on a
            hot path (e.g. between-run cleanup) don't need it.
    """
    if not _TORCH_AVAILABLE:
        return

    device_type = get_device_type()
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        if synchronize:
            torch.cuda.synchronize()
    elif (
        device_type == "mps"
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        if hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        if synchronize and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()


def device_memory_stats():
    """
    Snapshot of allocator memory usage for the device dw is configured for.

    CUDA exposes free/total via torch.cuda.mem_get_info. MPS reports
    allocated (tensors), reserved (everything the Metal driver holds) and
    total (Metal's recommended working set); free is total minus reserved.
    CPU, or a CUDA/MPS backend that isn't actually available despite being
    the configured device type, results in an "unavailable" snapshot.

    Returns:
        dict with keys:
            available (bool): whether the backend could be queried
            device_name (str or None)
            allocated_mb (float)
            reserved_mb (float)
            free_mb (float or None): None only when the backend's capacity
                probe itself fails
            total_mb (float or None): None only when the backend's capacity
                probe itself fails
    """
    stats = {
        "available": False,
        "device_name": None,
        "allocated_mb": 0.0,
        "reserved_mb": 0.0,
        "free_mb": None,
        "total_mb": None,
    }

    if not _TORCH_AVAILABLE:
        return stats

    device_type = get_device_type()
    if device_type == "cuda" and torch.cuda.is_available():
        stats["available"] = True
        stats["device_name"] = torch.cuda.get_device_name(0)
        stats["allocated_mb"] = torch.cuda.memory_allocated() / 1024 / 1024
        stats["reserved_mb"] = torch.cuda.memory_reserved() / 1024 / 1024
        try:
            free, total = torch.cuda.mem_get_info()
            stats["free_mb"] = free / 1024 / 1024
            stats["total_mb"] = total / 1024 / 1024
        except (RuntimeError, AttributeError):
            pass
    elif (
        device_type == "mps"
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        # Unified memory: 'reserved' is everything the Metal driver holds for
        # this process, and the ceiling is Metal's recommended working set -
        # the figure past which an allocation starts to page
        stats["available"] = True
        stats["device_name"] = f"{_apple_chip_name()} (MPS)"
        stats["allocated_mb"] = torch.mps.current_allocated_memory() / 1024 / 1024
        stats["reserved_mb"] = torch.mps.driver_allocated_memory() / 1024 / 1024
        try:
            total = torch.mps.recommended_max_memory() / 1024 / 1024
            stats["total_mb"] = total
            stats["free_mb"] = max(total - stats["reserved_mb"], 0.0)
        except (RuntimeError, AttributeError):
            pass

    return stats


@functools.lru_cache(maxsize=1)
def _apple_chip_name():
    """The chip's marketing name ('Apple M5 Pro'), so a reading from an 8 GB M1
    and one from a 128 GB M4 Max are not reported as the same device."""
    try:
        result = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        return result.stdout.strip() or "Apple Silicon"
    except (OSError, subprocess.SubprocessError):
        return "Apple Silicon"


def device_capacity_gb(device=None):
    """How much memory the accelerator can hold, in GiB - Metal's recommended
    working set on MPS, the card's total on CUDA - or None where there is no
    accelerator or the probe fails. Used where a check needs a ceiling for a
    device no curated 'cost' entry describes."""
    if not _TORCH_AVAILABLE:
        return None
    try:
        device_type = get_device_type(device)
        if device_type == "mps":
            return torch.mps.recommended_max_memory() / 1024**3
        if device_type == "cuda":
            index = torch.device(device or get_device()).index or 0
            return torch.cuda.get_device_properties(index).total_memory / 1024**3
    except (RuntimeError, AttributeError, AssertionError):
        return None
    return None


def _torch_import_hint(platform=None):
    if (platform or sys.platform) == "win32":
        return (
            "On Windows this usually means the Microsoft Visual C++ "
            "Redistributable is missing: install "
            "https://aka.ms/vs/17/release/vc_redist.x64.exe and run again.\n"
            "Otherwise, run dw from the venv where torch is installed."
        )
    return (
        "Please ensure you're using the virtual environment where torch is installed.\n"
        "Activate the venv: source venv/bin/activate"
    )


def startup(log_level=None):
    if not _TORCH_AVAILABLE:
        raise ImportError(
            f"PyTorch is not available. {_TORCH_IMPORT_ERROR}\n" + _torch_import_hint()
        )

    # The default torch device is deliberately left alone. Diffusers loads weights into
    # system memory and then places them - moving them to the device, or hooking them
    # for offloading. A default device of 'cuda' pre-empts that by building every module
    # directly in VRAM, which runs a large pipeline out of memory before its offload
    # hooks are ever installed. Device placement is explicit throughout dw instead.
    device = get_device()
    device_type = get_device_type(device)

    # MPS-specific configuration (Apple Silicon)
    if device_type == "mps":
        # Suppress autocast warnings (MPS doesn't support autocast,
        # and libraries may try to use it with 'cuda' device_type)
        warnings.filterwarnings(
            "ignore",
            message=".*User provided device_type of 'cuda'.*",
            category=UserWarning,
            module="torch.amp.autocast_mode",
        )

        logging.info(
            f"MPS backend - watermark ratio: "
            f"{os.environ.get('PYTORCH_MPS_HIGH_WATERMARK_RATIO', 'default')}"
        )

    # Check if we have a GPU backend (CUDA or MPS)
    if device_type == "cpu":
        logging.warning(
            "No GPU backend available (CUDA or MPS). Running on CPU may be slow."
        )

    if version.parse(torch.__version__) < version.parse("2.0.0"):
        raise Exception(
            f"Pytorch must be 2.0 or greater (found {torch.__version__}). Run install script. Quitting."
        )

    if log_level is not None:
        settings.log_level = log_level

    setup_logging(
        resolve_path(settings.log_filename),
        settings.log_level,
        log_to_console=settings.log_to_console,
    )

    logging.info(f"Version {__version__}")
    logging.debug(f"Torch version {torch.__version__}")
    logging.info(f"Using device: {device}")

    diffusers.logging.set_verbosity_error()

    configure_torch(settings, device_type)


def configure_torch(settings, device_type):
    """Apply the three PyTorch settings to this process (#1229).

    `torch.backends` flags belong to a process, so every process that runs a
    pipeline calls this: `startup()` for the CLI and the served worker
    (`dw/worker.py`) for every job dw.serve runs. The worker also calls it at
    each job start, in case something a pipeline imported moved them.

    TF32 is applied on any backend (the matmul precision hint) and the cuDNN
    flags only when `device_type` is "cuda" - a value from `get_device_type()`.
    """
    # TF32 (Ampere+): faster fp32 matmuls, numerically different from full fp32.
    # Off by default, so same-seed output and the catalog cost rows hold
    if settings.enable_tf32:
        torch.set_float32_matmul_precision("high")
    else:
        torch.set_float32_matmul_precision("highest")
    if device_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(settings.enable_tf32)

        # The cuDNN autotuner times candidate algorithms on the first call
        # per shape and keeps the fastest. Timing is load-dependent, so a busy
        # neighbour card can make it pick differently: same seed, different
        # bytes. Off by default
        torch.backends.cudnn.benchmark = bool(settings.cudnn_benchmark)

        torch.backends.cudnn.enabled = True

        # Restricts cuDNN to its deterministic algorithms, so the same seed
        # gives the same output. On by default; with benchmark also on, the
        # autotuner chooses among the deterministic algorithms only
        torch.backends.cudnn.deterministic = bool(settings.cudnn_deterministic)

    logging.debug(f"Applied {torch_flags_report()}")


def torch_numerics():
    """The numeric settings this process runs with, as a run manifest records
    them (#1643): torch and diffusers versions and the three flags
    `configure_torch` applies, read back live from `torch.backends` as
    `torch_flags_report` reads them - a dict, not that string. Off CUDA the
    cuDNN/TF32 flags are recorded as read, whatever they are."""
    return {
        "version": str(torch.__version__),
        "diffusers_version": str(diffusers.__version__),
        "enable_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
    }


def torch_flags_report():
    """The PyTorch flags this process runs with, read back from
    `torch.backends` rather than from settings - so a dependency that
    overrode them shows. e.g. 'torch: cudnn benchmark=false
    deterministic=true, tf32=false'."""

    def _flag(value):
        return "true" if value else "false"

    return (
        f"torch: cudnn benchmark={_flag(torch.backends.cudnn.benchmark)} "
        f"deterministic={_flag(torch.backends.cudnn.deterministic)}, "
        f"tf32={_flag(torch.backends.cuda.matmul.allow_tf32)}"
    )
