# Dependencies

## Installation

### An installed copy (recommended)

One line installs uv, a Python 3.12 venv, the torch build for your machine,
`diffusers-workflow[server,mcp]` from PyPI and diffusers from GitHub `main`, then
runs `dw setup`. No git, Python or Node is needed for dw itself; Claude Code's plugin step
(`claude plugin marketplace add`) clones from GitHub, so it needs git. [INSTALL.md](INSTALL.md) has the
one-liners, where everything goes and every option.

The rest of this section is the checkout path, for working on dw itself.

### Checkout, Linux / macOS

```bash
bash ./install.sh
source ./activate
```

### Checkout, Windows

```powershell
.\install.ps1
.\venv\scripts\activate
```

The install scripts need Python 3.12-3.14. Each deletes and recreates `venv/`, installs PyTorch for the detected GPU, then dw with the `server` and `dev` extras (`pip install -e ".[server,dev]"`), diffusers from git HEAD, the platform extras below, and, when `npm` is on the `PATH`, builds the web UI (`npm ci && npm run build` in `ui/`). Without npm the server has no page at `/`; install Node.js 24.20 or newer and run those two commands in `ui/`.

### Docker (Linux, NVIDIA)

A container image with torch, dw and its dependencies built in, sharing the
workspace and caches with a native install on the same host:
[DOCKER.md](DOCKER.md).

### Manual Installation

```bash
python3 -m venv venv
source venv/bin/activate

pip install "torch<2.16" torchvision torchaudio  # Linux CUDA 13: add --index-url https://download.pytorch.org/whl/cu130; macOS: "torch<2.15"
pip install -e ".[server,mcp]"            # the server and dw-mcp (requirements.txt is -e .[server], without dw-mcp)
pip install --force-reinstall --no-deps git+https://github.com/huggingface/diffusers
pip install diffusers                     # adds any dependency the git commit needs
(cd ui && npm ci && npm run build)        # the web UI at /; needs Node.js 24.20 or newer
```

dw does not import torchaudio, but diffusers' MiniMax H3 blocks need it to resample an audio reference, so install it from the same index as torch.

## Where the Dependency List Lives

`pyproject.toml` is the single source. Its `dependencies` list and its `server`, `mcp` and `dev` extras are what the wheel declares, what `requirements.txt` and `requirements-test.txt` point at, and what the install scripts and CI install. To add or change a dependency, edit `pyproject.toml`. Refresh the version floors from a working venv with `python scripts/refresh_dep_floors.py`.

The scripts handle what `pyproject.toml` cannot express: the PyTorch index, diffusers from git HEAD, and the platform extras below.

`constraints-openapi.txt` pins the FastAPI and Pydantic that `ui/src/lib/generated/openapi.json` is generated under. CI installs them with `pip -c`, and `scripts/dump_openapi.py` refuses to write under any other versions.

## Notable Dependencies

The full list is in `pyproject.toml`. These are the ones with behaviour worth knowing:

- **spandrel, facexlib** back the `upscale` and `restore_faces` tasks. On first use, `restore_faces` has facexlib download its face detection and parsing weights (about 110 MB) from facexlib's GitHub releases into the facexlib package directory. It is the one model download that bypasses the Hugging Face cache and dw's download manager; while the weights are missing, a validate's `plan.downloads_required` lists them as URL entries.
- **numba** is there for its floor. dw does not import it; `facexlib` needs it and sets no minimum. When numpy 2.6 came out ahead of a numba that supports it, an old uv (0.5) picked the new numpy with numba 0.53.1, which does not build on Python 3.12, and the install failed. Newer uv and pip were not affected. Every numba at or above the floor says which numpy it supports, so the resolver holds numpy back until numba catches up.
- **comfy-kitchen** (`<0.3`) is Sol-Attn sparse attention for MiniMax H3's generated-video rows. Its compiled CUDA/HIP kernels ship for Linux and Windows; elsewhere it installs an eager-only build.
- **sdnq** supplies the SDNQ quantization and its Triton matmul, which dw pins to one config on CUDA (#1910). sdnq 0.3.0 adds a register-pressure prune, so the range was capped below 0.3 until an end-to-end H3 int8 shot on CUDA was measured (#2003). With the pin, 0.3.0's matmul has one config, Triton skips the prune for a one-config list, and the first denoise step took 21-24 s against 19 s on 0.2.8, with no "trying small configs" fallback.
- **kernels** fetches Hub-hosted compiled kernels at run time, for example NATTEN's `na3d` for LTX-2.5's diffusion decoder.
- **speechbrain, demucs** back `generate_speech`'s `speaker_embedding` and the `attribute_voices` task. Both are imported lazily, and their weights download only when a call uses them.
- **onnxruntime** runs `remove_background`'s BEN3 model (`model_name="ben3"`). Linux and Windows on x86_64 install `onnxruntime-gpu`, which runs BEN3 on the CUDA card the step's device names and falls back to the CPU with a warning when CUDA cannot start. macOS installs the CPU build, since onnxruntime has no MPS provider, and every BEN3 cutout there runs on the CPU with one warning a run. Other platforms (Linux on ARM) install neither; `pip install onnxruntime` adds it there. It is imported lazily inside the BEN3 loader only, so `dw.serve` and the plan never load it.
- **piexif** embeds generation metadata as EXIF `UserComment` when a step's `result.embed_metadata` is `true` and the content type is JPEG or WebP. PNG embedding uses Pillow's `PngInfo`; an MP4/MOV's `dw` and `comment` tags are written and read through PyAV (`av`).
- **fastapi, uvicorn** (the `server` extra) run `dw.serve` and the web UI. **mcp** (the `mcp` extra, also in `dev`) runs `dw_mcp`.

## Platform-Specific Dependencies

**All platforms:** torch is pinned below 2.16 (`pyproject.toml`, the install and bootstrap scripts, the Docker image and CI). torch 2.16 removed the public `torch.jit.script`, and `controlnet_aux` (0.0.10, its latest release) uses it at import time, so it cannot be imported there and the preprocessors dw runs through it fail. Lift the pin when `controlnet_aux` imports on the newer torch; `tests/test_torch_pin.py` imports it. An environment that already has 2.16 is repaired by installing `"torch<2.16" torchvision torchaudio` into it from the index it was installed from.

**Linux:** bitsandbytes, through its `sys_platform == 'linux'` marker in `pyproject.toml`.

**Windows:** `install.ps1` installs bitsandbytes and kernels explicitly.

**macOS (MPS):** `install.sh` adds fp4-fp8-for-torch-mps (FP8/FP4 dtypes for Metal; autoloads on every torch import, overrides mm/linear/copy on the MPS dispatch key and sets `PYTORCH_ENABLE_MPS_FALLBACK=1`) and fluidtop (a GPU/power TUI; needs sudo). On macOS torch is pinned below 2.15 (`install.sh` and `pyproject.toml`): torch 2.15 with that autoload fails `scalar ** mps_tensor`, which breaks every Grounding-DINO run. bitsandbytes and flash_attn are not available on macOS.

## Optional

**flash_attn** speeds up attention on CUDA, and some LLM workflows (for example Phi mini-instruct) require it. It needs the [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit):

```bash
pip install flash_attn
```

## Specifying Python Version

```bash
export INSTALL_PYTHON_VERSION=3.13
bash ./install.sh
```

Without it, `install.sh` takes the newest of `python3.14`, `python3.13` and `python3.12` on the `PATH`. `install.ps1` always runs plain `python`; `INSTALL_PYTHON_VERSION` only has to match that interpreter's version.

## Troubleshooting

**Hugging Face authentication (401/403 downloading a model):** Most workflows under `workflows/` (Flux, LTX-2.5, MiniMax...) use **gated** models, which need the repo owner to approve your account. A run against one fails with an error naming the repo and `hf auth login`. Request access on the model's page (e.g. [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev)), then log in once:

```bash
hf auth login
```

`workflows/templates/text-to-image.json` uses an ungated model and needs no login, so use it to confirm an install works.

**Package conflicts:** Re-run the install script; it recreates the venv from scratch.

**CUDA not detected:** The install scripts run `nvidia-smi` and read the CUDA version the driver supports. A CUDA 13 driver (>= 580) gets torch from the cu130 index, an older driver gets PyPI's wheel with its bundled CUDA 12 runtime, and no working `nvidia-smi` gets the CPU-only build. A manual `pip install "torch<2.16"` on Linux gets PyPI's wheel. Verify with `python -c "import torch; print(torch.cuda.is_available())"`.

**MPS not detected:** Requires Apple Silicon. Verify with `python -c "import torch; print(torch.backends.mps.is_available())"`.
