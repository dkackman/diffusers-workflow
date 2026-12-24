#!/bin/bash

# 100% credit to chia and chia dev team - https://github.com/Chia-Network/chia-blockchain

set -o errexit


UBUNTU=false
DEBIAN=false
MACOS=false
if [ "$(uname)" = "Linux" ]; then
  #LINUX=1
  if command -v apt-get >/dev/null; then
    if command -v lsb_release >/dev/null; then
      OS_ID=$(lsb_release -is)
      if [ "$OS_ID" = "Debian" ]; then
        DEBIAN=true
      else
        UBUNTU=true
      fi
    fi
  fi
elif [ "$(uname)" = "Darwin" ]; then
  MACOS=true
fi

# Check for non 64 bit ARM64/Raspberry Pi installs
if [ "$(uname -m)" = "armv7l" ]; then
  echo ""
  echo "WARNING:"
  echo "diffusers-workflow requires a 64 bit OS and this is 32 bit armv7l"
  echo "Exiting."
  exit 1
fi

UBUNTU_PRE_20=0
UBUNTU_20=0
UBUNTU_21=0
UBUNTU_22=0

if $UBUNTU; then
  if command -v lsb_release >/dev/null; then
    LSB_RELEASE=$(lsb_release -rs)
    # In case Ubuntu minimal does not come with bc
    if ! command -v bc > /dev/null 2>&1; then
      sudo apt install bc -y
    fi
    # Mint 20.04 responds with 20 here so 20 instead of 20.04
    if [ "$(echo "$LSB_RELEASE<20" | bc)" = "1" ]; then
      UBUNTU_PRE_20=1
    elif [ "$(echo "$LSB_RELEASE<21" | bc)" = "1" ]; then
      UBUNTU_20=1
    elif [ "$(echo "$LSB_RELEASE<22" | bc)" = "1" ]; then
      UBUNTU_21=1
    else
      UBUNTU_22=1
    fi
  fi
fi

# You can specify preferred python version by exporting `INSTALL_PYTHON_VERSION`
# e.g. `export INSTALL_PYTHON_VERSION=3.12`
INSTALL_PYTHON_PATH=
PYTHON_MAJOR_VER=
PYTHON_MINOR_VER=

find_python() {
  set +e
  unset BEST_VERSION
  for V in 314 3.14 313 3.13 312 3.12; do
    if command -v python$V >/dev/null; then
      if [ "$BEST_VERSION" = "" ]; then
        BEST_VERSION=$V
      fi
    fi
  done

  if [ -n "$BEST_VERSION" ]; then
    INSTALL_PYTHON_VERSION="$BEST_VERSION"
    INSTALL_PYTHON_PATH=python${INSTALL_PYTHON_VERSION}
    PY3_VER=$($INSTALL_PYTHON_PATH --version | cut -d ' ' -f2)
    PYTHON_MAJOR_VER=$(echo "$PY3_VER" | cut -d'.' -f1)
    PYTHON_MINOR_VER=$(echo "$PY3_VER" | cut -d'.' -f2)
  fi
  set -e
}

if [ "$INSTALL_PYTHON_VERSION" = "" ]; then
  echo "Searching available python executables..."
  find_python
else
  echo "Python $INSTALL_PYTHON_VERSION is requested"
  INSTALL_PYTHON_PATH=python${INSTALL_PYTHON_VERSION}
  PY3_VER=$($INSTALL_PYTHON_PATH --version | cut -d ' ' -f2)
  PYTHON_MAJOR_VER=$(echo "$PY3_VER" | cut -d'.' -f1)
  PYTHON_MINOR_VER=$(echo "$PY3_VER" | cut -d'.' -f2)
fi

if ! command -v "$INSTALL_PYTHON_PATH" >/dev/null; then
  echo "${INSTALL_PYTHON_PATH:-python3.12 to python3.14} was not found" >&2
  echo "diffusers-workflow requires Python version >= 3.12 and <= 3.14 (3.10 and 3.11 are not supported)" >&2
  exit 1
fi

if [ "$PYTHON_MAJOR_VER" -ne "3" ] || [ "$PYTHON_MINOR_VER" -lt "12" ] || [ "$PYTHON_MINOR_VER" -ge "15" ]; then
  echo "diffusers-workflow requires Python version >= 3.12 and <= 3.14" >&2
  echo "Current Python version = $INSTALL_PYTHON_VERSION" >&2
  # If Arch, direct to Arch Wiki
  if type pacman >/dev/null 2>&1 && [ -f "/etc/arch-release" ]; then
    echo "Please see https://wiki.archlinux.org/title/python#Old_versions for support." >&2
  fi

  exit 1
fi
echo "Python version is $INSTALL_PYTHON_VERSION"

# Delete the venv folder if present
if [ -d "venv" ]; then
  rm -rf ./venv
fi

# Create the venv and add soft link to activate
$INSTALL_PYTHON_PATH -m venv venv
if [ ! -f "activate" ]; then
  ln -s venv/bin/activate .
fi

# Activate the virtual environment
# shellcheck disable=SC1091
. ./activate

# Upgrade pip
python -m pip install --upgrade pip

# Install PyTorch first - platform/GPU-aware, so the resolver below sees it
# satisfied and leaves it alone. torchaudio comes with it, from the same index
# so its build matches: dw does not import it, but diffusers' MiniMax H3 blocks
# use it to resample an audio reference that is not already at the audio VAE's
# rate, and without it those pipelines fail at the first setup block.
#
# On macOS PyPI's wheel is the right one (MPS support is built in). On
# Linux, PyPI's wheel bundles a CUDA 12.x runtime; pytorch.org's cu130
# index carries a CUDA 13 build that needs a newer driver (>= 580). So we
# probe for a working NVIDIA driver via nvidia-smi and, if found, read the
# CUDA version it supports: a CUDA 13-capable driver gets the cu130 build,
# an older one stays on PyPI's CUDA 12 wheel rather than a build its driver
# cannot load (which would silently fall back to the CPU).
if $MACOS; then
  echo "macOS detected - installing torch with MPS support"
  # <2.15: torch 2.15 + the fp4-fp8 MPS autoload breaks scalar ** mps_tensor (#1395)
  pip install "torch<2.15" torchvision torchaudio
else
  # <2.16: torch 2.16 removed torch.jit.script, which controlnet_aux needs to import (#2194)
  DRIVER_CUDA=""
  # `command -v` alone only proves the binary exists; a stale/broken driver
  # can leave nvidia-smi installed but failing, so also require it to run.
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    DRIVER_CUDA=$(nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9]*' | grep -o '[0-9]*$' || true)
    DRIVER_CUDA=${DRIVER_CUDA:-12}
  fi

  if [ -z "$DRIVER_CUDA" ]; then
    echo "No CUDA GPU detected - installing CPU-only torch"
    pip install "torch<2.16" torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
  elif [ "$DRIVER_CUDA" -ge 13 ]; then
    echo "CUDA $DRIVER_CUDA driver detected - installing GPU-enabled torch (cu130)"
    pip install "torch<2.16" torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
  else
    echo "CUDA $DRIVER_CUDA driver detected - installing PyPI torch (bundled CUDA 12 runtime)"
    pip install "torch<2.16" torchvision torchaudio
  fi
fi

# Everything else resolves from pyproject.toml - the single source of the
# dependency list (bitsandbytes included, via its linux platform marker).
# Editable install with the server + dev extras.
pip install -e ".[server,dev]"

# Diffusers from GitHub (releases lag the newest model pipelines) - after
# the resolver, so it isn't replaced by the released version. Forced, because
# main keeps one dev version string for a release cycle and --upgrade would
# keep an older commit; --no-deps so torch is not reinstalled, then a plain
# install adds any dependency the new commit needs (as dw/server/updater.py)
pip install --force-reinstall --no-deps git+https://github.com/huggingface/diffusers
pip install diffusers

# Platform-specific extras pyproject can't express
if $MACOS; then
  # FP8/FP4 dtype support for MPS (auto-activates via torch.backends)
  pip install fp4-fp8-for-torch-mps fluidtop
fi

# Web UI - dw-serve serves the built SPA from ui/dist, so a checkout has no
# web UI at / until it is built. npm ci installs exactly the lockfile.
if command -v npm >/dev/null; then
  echo ""
  echo "Building the web UI..."
  (cd ui && npm ci && npm run build)
else
  echo ""
  echo "npm was not found - skipping the web UI build, so dw-serve will have no page at /."
  echo "Install Node.js (24.20 or newer, which brings npm), then build it:"
  echo "  cd ui && npm ci && npm run build"
fi

echo ""
echo "Installation complete!"
echo ""
echo "To activate the virtual environment, run:"
echo "  . ./activate"
echo ""
if $MACOS; then
  echo "Note: Running on Apple Silicon with MPS (Metal Performance Shaders) backend."
  echo "Some features (bitsandbytes quantization, flash_attn) are not available on macOS."
else
  echo "Note: Some LLM workflows (e.g., Phi mini-instruct) require flash_attn,"
  echo "which requires the CUDA Toolkit: https://developer.nvidia.com/cuda-toolkit"
fi
