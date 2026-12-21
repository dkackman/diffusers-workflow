"""dw pins SDNQ's Triton matmul to one config on a CUDA build (#1910).

Autotuning it cost 4-7 minutes of a MiniMax-H3 job's first denoise step at
each new sequence length. The pin rests on environment variables sdnq reads
when it is imported, and pyproject.toml leaves sdnq uncapped (0.3.0 was measured end to end on
H3 int8 in #2003), so a new release can land unseen: the last test here runs the installed sdnq's own kernel module, so an upgrade that
renames a variable (or adds a config dimension) fails instead of quietly
bringing the autotune back.
"""

import os
import subprocess
import sys

import dw

# Imports sdnq's scaled matmul module with triton stubbed out, which is all it
# takes to build its config list on a machine with no triton (macOS)
_COUNT_CONFIGS = """
import sys
from unittest.mock import MagicMock
import torch
torch.version.cuda = sys.argv[1] or None
import dw
import torch.library
triton = MagicMock()
# sdnq 0.3 reads device properties while building the list (get_warp_props);
# an empty dict makes it use its own defaults, and 0.2.x never asks
triton.runtime.driver.active.utils.get_device_properties.return_value = {}
# sdnq 0.3.1 repeats a lone config so its pruning hook fires, so count distinct ones
triton.Config = lambda kwargs, **k: (tuple(sorted(kwargs.items())), tuple(sorted(k.items())))
sys.modules["triton"] = triton
sys.modules["triton.language"] = triton.language
torch.library.triton_op = lambda *a, **k: lambda f: MagicMock()
torch.library.wrap_triton = MagicMock()
from sdnq.kernels import triton_scaled_mm
print(len(set(triton_scaled_mm.autotune_configs)))
"""


def _config_count(cuda_version, **overrides):
    env = {k: v for k, v in os.environ.items() if k not in dw._SDNQ_MATMUL_PIN}
    env.update(overrides)
    result = subprocess.run(
        [sys.executable, "-c", _COUNT_CONFIGS, cuda_version],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return int(result.stdout.strip().splitlines()[-1])


def test_pins_on_a_cuda_build():
    environ = {}
    dw._pin_sdnq_matmul(environ, "12.8")
    assert environ == dw._SDNQ_MATMUL_PIN


def test_leaves_other_builds_alone():
    environ = {}
    dw._pin_sdnq_matmul(environ, None)
    assert environ == {}


def test_an_operators_value_wins():
    environ = {"SDNQ_TRITON_MM_BLOCK_SIZE_M_LIST": "128,256"}
    dw._pin_sdnq_matmul(environ, "12.8")
    assert environ["SDNQ_TRITON_MM_BLOCK_SIZE_M_LIST"] == "128,256"
    assert environ["SDNQ_TRITON_MM_BLOCK_SIZE_N_LIST"] == "128"


def test_installed_sdnq_builds_one_config_after_import_dw():
    assert _config_count("12.8") == 1


def test_installed_sdnq_autotunes_without_the_pin():
    # The count above means something only if sdnq would otherwise offer more
    assert _config_count("") > 1
