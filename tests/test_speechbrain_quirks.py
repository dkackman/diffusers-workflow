"""speechbrain must not change the process's TorchScript executor (#2137)."""

import os
import subprocess
import sys

import dw

# A fresh interpreter: speechbrain applies its quirks once, on first import
_PROBE = """
import dw
import torch
import speechbrain

@torch.jit.script
def inv_attractor(dx, alpha: float = 300, gamma: int = 2):
    return dx.div(1 + alpha * dx.pow(gamma))

if torch.backends.mps.is_available():
    for _ in range(3):
        inv_attractor(torch.rand(1, 4, 8, 8, device="mps"))
# each setter returns the value it replaced
print(torch._C._jit_set_profiling_executor(True), torch._C._jit_set_profiling_mode(True))
"""


def test_speechbrain_leaves_the_jit_executor_alone(tmp_path):
    # a file, not -c: torch.jit.script reads the source, and before 3.13
    # inspect cannot get it for code passed with -c
    script = tmp_path / "probe.py"
    script.write_text(_PROBE, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "SB_DISABLE_QUIRKS"}
    # a script's sys.path starts at its own folder, not the working directory
    root = os.path.dirname(os.path.dirname(dw.__file__))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    probe = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert probe.returncode == 0, probe.stderr[-2000:]
    assert probe.stdout.split()[-2:] == ["True", "True"]


def test_the_users_own_quirk_list_is_kept():
    merge = dw._without_jit_profiling_quirk

    assert merge(None) == "disable_jit_profiling"
    assert merge("allow_tf32") == "allow_tf32,disable_jit_profiling"
    assert merge("disable_jit_profiling") == "disable_jit_profiling"
