"""torch is capped below 2.16 wherever dw installs it (#2194).

torch 2.16 removed torch.jit.script, which controlnet_aux calls at import time.
"""

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
INSTALLERS = [
    ".github/workflows/ci.yml",
    "install.sh",
    "install.ps1",
    "dw/install_scripts/bootstrap.sh",
    "dw/install_scripts/bootstrap.ps1",
    "docker/Dockerfile",
    "docs/DEPENDENCIES.md",
    "requirements.txt",
]
# A torch requirement named beside torchvision, or assigned to the bootstrap's
# TORCH_PKG: every way these files ask for torch
REQUESTS = re.compile(
    r"""(?:pip\s+install\s+(?:-\S+\s+)*|@\(|TORCH_PKG=)["']?(torch(?![\w-])[^"'\s,]*)"""
)


def test_controlnet_aux_imports():
    # The real package, not a mock: a torch that breaks its import fails here
    from dw.tasks.image_utils import _import_controlnet_aux

    assert _import_controlnet_aux().CannyDetector


@pytest.mark.parametrize("name", INSTALLERS)
def test_every_torch_install_is_capped(name):
    requests = REQUESTS.findall((REPO / name).read_text(encoding="utf-8"))

    assert requests, f"{name}: no torch install found"
    assert all(r in ("torch<2.16", "torch<2.15") for r in requests), requests
