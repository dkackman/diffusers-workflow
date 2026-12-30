"""imageio-ffmpeg starts ffmpeg with no `preexec_fn` (#2342).

With one, the forked child runs Python before it becomes ffmpeg, at-fork hooks
included, and with anyio 4.17 it froze there: the CI suite hung on the first
video read that followed server tests. The freeze needs the whole suite's
threads to show, so what is pinned here is that no Python runs in the child.
"""

import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="no fork, so no preexec_fn, on Windows"
)

VARIABLE = "IMAGEIO_FFMPEG_NO_PREVENT_SIGINT"

# A video written and read back, with each start of ffmpeg recorded
_PROBE = """
import subprocess, sys
import dw
import numpy, imageio

started = []
real = subprocess.Popen


class Recorded(real):
    def __init__(self, *args, **kwargs):
        started.append(kwargs.get("preexec_fn"))
        super().__init__(*args, **kwargs)


subprocess.Popen = Recorded
frames = [numpy.zeros((64, 64, 3), dtype="uint8")] * 4
imageio.mimsave(sys.argv[1], frames, fps=8)
with imageio.get_reader(sys.argv[1]) as reader:
    assert sum(1 for _ in reader) == 4
print(len(started) >= 2, any(started))
"""


def _starts(tmp_path, preset=None):
    env = {k: v for k, v in os.environ.items() if k != VARIABLE}
    if preset is not None:
        env[VARIABLE] = preset
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, str(tmp_path / "clip.mp4")],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().splitlines()[-1]


def test_ffmpeg_starts_without_python_in_the_child(tmp_path):
    assert _starts(tmp_path) == "True False"


def test_an_explicit_setting_wins(tmp_path):
    assert _starts(tmp_path, preset="0") == "True True"
