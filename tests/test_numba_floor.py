"""dw declares a numba floor, though only facexlib uses numba.

facexlib accepts any numba. With no floor of dw's own, numpy 2.6.0 (out before
a numba that supports it) made an old uv pick numba 0.53.1, from before numba
capped numpy, and the install failed on Python 3.12.
"""

import tomllib
from pathlib import Path

from packaging.requirements import Requirement

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def declared(name):
    deps = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    found = [Requirement(d) for d in deps["dependencies"]]
    return [r for r in found if r.name == name]


def test_numba_has_a_floor_past_the_releases_that_never_capped_numpy():
    floors = declared("numba")

    assert len(floors) == 1, "numba is not declared exactly once"
    assert floors[0].marker is None, "every platform needs the floor"
    # 0.66.0 is the last numba that refuses the numpy dw requires
    assert not floors[0].specifier.contains("0.66.0")
    assert not floors[0].specifier.contains("0.53.1")
