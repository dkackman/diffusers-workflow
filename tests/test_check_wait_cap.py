"""scripts/check_wait_cap.sh: the daemon's environment cannot be changed from a
launchd restart, so it says when the served MCP wait cap is not the wanted one
(#2232). launchctl is a stub printing what `launchctl print` prints."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_wait_cap.sh"
PLIST = "/Library/LaunchDaemons/com.local.dw.plist"

pytestmark = pytest.mark.skipif(
    os.name == "nt" or not shutil.which("bash"), reason="needs bash"
)


def run(tmp_path, environment, exit_code=0):
    state = (
        "system/com.local.dw = {\n"
        f"\tpath = {PLIST}\n"
        "\tstdout path = /Users/x/dw-serve.log\n"
        "\tdefault environment = {\n\t\tPATH => /usr/bin\n\t}\n"
        f"\tenvironment = {{\n{environment}\t}}\n}}\n"
    )
    (tmp_path / "state").write_text(state)
    stub = tmp_path / "launchctl"
    stub.write_text(f'#!/bin/sh\ncat "{tmp_path}/state"\nexit {exit_code}\n')
    stub.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    done = subprocess.run(
        ["bash", str(SCRIPT), "com.local.dw", "600"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout


def test_a_stale_cap_names_served_wanted_and_the_plist(tmp_path):
    out = run(tmp_path, "\t\tDW_MCP_MAX_WAIT_SECONDS => 1800\n")
    assert "served: 1800" in out
    assert "wanted: 600" in out
    assert PLIST in out
    assert "bootstrap" in out


def test_the_wanted_cap_says_nothing(tmp_path):
    assert run(tmp_path, "\t\tDW_MCP_MAX_WAIT_SECONDS => 600\n") == ""


def test_an_unset_cap_is_reported(tmp_path):
    out = run(tmp_path, "\t\tHOME => /Users/x\n")
    assert "not set in the daemon" in out
    assert PLIST in out


def test_unreadable_state_warns_without_failing(tmp_path):
    assert "not checked" in run(tmp_path, "", exit_code=1)
