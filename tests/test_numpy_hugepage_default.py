"""dw sets NUMPY_MADVISE_HUGEPAGE=0 on Linux, before numpy loads (#2337).

numpy reads the variable once, at its first import, so the order in
dw/__init__.py matters as much as the value. The subprocess runs the real
import of dw and stops at the first request for numpy. sys.platform is faked
there, so both platforms are covered wherever the tests run.
"""

import os
import subprocess
import sys

import pytest

import dw

_PROBE = """
import multiprocessing, os, sys
# Loaded under the real platform: the stdlib picks its paths by sys.platform
import subprocess, logging, json, pathlib, warnings, dotenv, concurrent_log_handler

real = sys.platform


class NumpyRequested(BaseException):
    pass


class Probe:
    def find_spec(self, name, path=None, target=None):
        if name == "numpy":
            raise NumpyRequested


assert "numpy" not in sys.modules
sys.meta_path.insert(0, Probe())
sys.platform = sys.argv[1]
try:
    import dw
    import numpy
except NumpyRequested:
    pass
else:
    raise SystemExit("numpy was never requested")
sys.platform = real
# A worker is spawned with its parent's environment
with multiprocessing.get_context("spawn").Pool(1) as pool:
    worker = pool.apply(os.getenv, ("NUMPY_MADVISE_HUGEPAGE",))
print(os.environ.get("NUMPY_MADVISE_HUGEPAGE"), worker)
"""


def _at_numpy_import(platform, preset=None):
    env = {k: v for k, v in os.environ.items() if k != "NUMPY_MADVISE_HUGEPAGE"}
    if preset is not None:
        env["NUMPY_MADVISE_HUGEPAGE"] = preset
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, platform],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().splitlines()[-1]


def test_linux_has_it_off_before_numpy_loads_and_in_a_worker():
    assert _at_numpy_import("linux") == "0 0"


def test_an_explicit_setting_wins():
    assert _at_numpy_import("linux", preset="1") == "1 1"


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_stays_unset_off_linux(platform):
    environ = {}
    dw._set_numpy_hugepage_default(environ, platform)
    assert environ == {}


def test_macos_import_leaves_it_unset():
    assert _at_numpy_import("darwin") == "None None"
