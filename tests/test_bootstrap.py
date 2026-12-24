"""Pins for the one-line bootstrap scripts (dw/install_scripts/).

bootstrap.sh runs under bash with DW_BOOTSTRAP_DRY_RUN=1 and fake `uname`,
`nvidia-smi`, `uv` and `curl` first on PATH, so the tests read the commands it
would run and nothing is downloaded or installed. HOME and DW_INSTALL_ROOT point
into tmp_path."""

import json
import re
import os
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "dw" / "install_scripts"
PYPROJECT = REPO / "pyproject.toml"
BASH = shutil.which("bash")
PWSH = shutil.which("pwsh")
SHA = "0123456789abcdef0123456789abcdef01234567"
CPU = "https://download.pytorch.org/whl/cpu"
CU130 = "https://download.pytorch.org/whl/cu130"


@dataclass
class Out:
    text: str

    @property
    def lines(self):
        return [line for line in self.text.splitlines() if line.strip()]

    @property
    def torch_line(self):
        return next(line for line in self.lines if " torchvision " in line)

    @property
    def last_line(self):
        return self.lines[-1]


def _fake(path: Path, name: str, body: str) -> None:
    exe = path / name
    exe.write_text("#!/bin/sh\n" + body + "\n")
    exe.chmod(0o755)


def _fakes(tmp_path, driver_cuda, system, sha):
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir(exist_ok=True)
    _fake(bin_dir, "uname", f'echo "{system}"')
    _fake(bin_dir, "uv", "exit 0")
    if driver_cuda is None:
        _fake(bin_dir, "nvidia-smi", "exit 9")
    else:
        _fake(
            bin_dir,
            "nvidia-smi",
            f'echo "| NVIDIA-SMI 1  Driver Version: 1  CUDA Version: {driver_cuda}  |"',
        )
    if sha is None:
        _fake(bin_dir, "curl", "exit 22")
    else:
        _fake(bin_dir, "curl", f'echo \'{{"sha": "{sha}", "node_id": "x"}}\'')
    return bin_dir


@pytest.fixture
def run_bootstrap(tmp_path):
    root = tmp_path / "root"

    def run(
        driver_cuda=None,
        args=(),
        system="Linux",
        sha=SHA,
        root_dir=root,
        env=None,
        script=SCRIPTS / "bootstrap.sh",
    ):
        bin_dir = _fakes(tmp_path, driver_cuda, system, sha)
        home = tmp_path / "home"
        home.mkdir(exist_ok=True)
        full_env = {
            "PATH": f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin",
            "HOME": str(home),
            "DW_INSTALL_ROOT": str(root_dir),
            "DW_BOOTSTRAP_DRY_RUN": "1",
            "DW_BOOTSTRAP_TTY": "0",
            **(env or {}),
        }
        result = subprocess.run(
            [BASH, str(script), *args],
            env=full_env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        return Out(result.stdout)

    run.root = root
    return run


def _record(root: Path, index: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "install.json").write_text(
        json.dumps({"torch_index": index, "version": "0", "diffusers_commit": None})
    )


def _existing_venv(root: Path) -> None:
    py = root / "venv" / "bin" / "python"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text("#!/bin/sh\n")
    py.chmod(0o755)


needs_bash = pytest.mark.skipif(BASH is None, reason="bash not available")


@needs_bash
@pytest.mark.parametrize(
    "driver_cuda,expected",
    [("13.0", CU130), ("12.4", "pypi"), (None, CPU)],
)
def test_torch_index_follows_the_driver(driver_cuda, expected, run_bootstrap):
    out = run_bootstrap(driver_cuda=driver_cuda)
    if expected == "pypi":
        assert "--index-url" not in out.torch_line
    else:
        assert f"--index-url {expected}" in out.torch_line
    assert f"torch index: {expected}" in out.text
    # uv takes a package from the first index that has it, and the PyTorch
    # index carries an old requests: the dw install must weigh both indexes
    dw_line = next(line for line in out.lines if "diffusers-workflow[" in line)
    if expected == "pypi":
        assert "--extra-index-url" not in dw_line
    else:
        assert f"--extra-index-url {expected}" in dw_line
        assert "--index-strategy unsafe-first-match" in dw_line


@needs_bash
def test_macos_uses_pypi_with_the_pin_and_the_mps_extra(run_bootstrap):
    out = run_bootstrap(driver_cuda="13.0", system="Darwin")
    assert "--index-url" not in out.torch_line and "torch<2.15" in out.torch_line
    assert "fp4-fp8-for-torch-mps" in out.text


@needs_bash
def test_a_rerun_keeps_the_recorded_torch_index(run_bootstrap):
    _record(run_bootstrap.root, CPU)
    _existing_venv(run_bootstrap.root)
    out = run_bootstrap(driver_cuda="13.0")
    assert "whl/cpu" in out.torch_line and "uv venv" not in out.text
    assert " -U " in out.text


@needs_bash
def test_the_torch_index_flag_overrides_the_record_and_is_not_passed_on(run_bootstrap):
    _record(run_bootstrap.root, CPU)
    out = run_bootstrap(driver_cuda=None, args=["--torch-index", "cu130", "--no-open"])
    assert "whl/cu130" in out.torch_line
    assert out.last_line.endswith("dw setup --no-open")


@needs_bash
def test_a_fresh_install_makes_the_venv_and_pins_torch(run_bootstrap):
    out = run_bootstrap(driver_cuda=None)
    assert "+ uv venv --seed --python 3.12 " in out.text
    assert " -U " not in out.text
    assert "-c " in out.text and "torch-constraints.txt" in out.text


@needs_bash
def test_it_installs_the_server_and_mcp_extras_and_hands_off(run_bootstrap):
    out = run_bootstrap(driver_cuda=None, args=["--no-open"])
    assert "diffusers-workflow[server,mcp]" in out.text
    assert out.last_line.endswith("dw setup --no-open")


@needs_bash
def test_version_and_wheel_choose_the_requirement(run_bootstrap):
    assert (
        "diffusers-workflow[server,mcp]==1.2.3"
        in run_bootstrap(args=["--version", "1.2.3"]).text
    )
    wheel = run_bootstrap(
        env={"DW_BOOTSTRAP_WHEEL": "/tmp/dw-1.0-py3-none-any.whl"}
    ).text
    assert (
        "/tmp/dw-1.0-py3-none-any.whl[server,mcp]" in wheel
        and "diffusers-workflow[" not in wheel
    )


@needs_bash
def test_a_release_stamped_script_installs_its_release(run_bootstrap, tmp_path):
    """The release job's stamp (scripts/stamp_bootstrap.py) on a copy: that copy
    installs its own version, and --version and DW_BOOTSTRAP_WHEEL still win."""
    stamped = tmp_path / "bootstrap.sh"
    shutil.copy(SCRIPTS / "bootstrap.sh", stamped)
    shutil.copy(SCRIPTS / "bootstrap.ps1", tmp_path / "bootstrap.ps1")
    result = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "stamp_bootstrap.py"),
            "4.5.6",
            str(stamped),
            str(tmp_path / "bootstrap.ps1"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "diffusers-workflow[server,mcp]==4.5.6" in run_bootstrap(script=stamped).text
    assert (
        "diffusers-workflow[server,mcp]==1.2.3"
        in run_bootstrap(script=stamped, args=["--version", "1.2.3"]).text
    )
    wheel = run_bootstrap(
        script=stamped, env={"DW_BOOTSTRAP_WHEEL": "/tmp/dw-1.0-py3-none-any.whl"}
    ).text
    assert "diffusers-workflow[" not in wheel


@needs_bash
def test_diffusers_comes_from_an_archive_not_git(run_bootstrap):
    out = run_bootstrap(driver_cuda=None)
    assert "git+" not in out.text
    assert (
        f"--reinstall --no-deps https://github.com/huggingface/diffusers/archive/{SHA}.zip"
        in out.text
    )
    assert f'"diffusers_commit": "{SHA}"' in out.text


@needs_bash
@pytest.mark.parametrize("sha", [None, "not-a-sha", SHA.upper()])
def test_a_failed_sha_fetch_falls_back_to_released_diffusers(sha, run_bootstrap):
    out = run_bootstrap(sha=sha)
    assert "archive" not in out.text and '"diffusers_commit": null' in out.text
    assert "uv pip install" in out.text and out.text.rstrip().endswith("dw setup")


@needs_bash
def test_dry_run_installs_nothing(run_bootstrap, tmp_path):
    root = tmp_path / "fresh" / "root"
    run_bootstrap(driver_cuda=None, root_dir=root)
    assert not root.exists() and not root.parent.exists()


@needs_bash
def test_the_sha_override_replaces_the_github_lookup(run_bootstrap):
    other = "f" * 40
    out = run_bootstrap(sha=None, env={"DW_BOOTSTRAP_DIFFUSERS_SHA": other})
    assert f"archive/{other}.zip" in out.text
    assert f'"diffusers_commit": "{other}"' in out.text
    bad = run_bootstrap(sha=SHA, env={"DW_BOOTSTRAP_DIFFUSERS_SHA": "nope"})
    assert "archive" not in bad.text and '"diffusers_commit": null' in bad.text


@needs_bash
def test_the_body_runs_from_main_called_on_the_last_line():
    lines = [
        line
        for line in (SCRIPTS / "bootstrap.sh").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert lines[-1] == 'main "$@"'


@needs_bash
def test_yes_keeps_the_terminal_redirect_off_the_handoff(run_bootstrap):
    out = run_bootstrap(args=("--yes",))
    assert out.last_line.endswith("dw setup --yes")
    assert "/dev/tty" not in out.text


@needs_bash
def test_an_available_tty_is_redirected_onto_the_handoff(run_bootstrap):
    out = run_bootstrap(env={"DW_BOOTSTRAP_TTY": "1"})
    assert out.last_line.endswith("</dev/tty")


@needs_bash
def test_yes_suppresses_the_redirect_even_with_a_tty(run_bootstrap):
    out = run_bootstrap(args=("--yes",), env={"DW_BOOTSTRAP_TTY": "1"})
    assert out.last_line.endswith("dw setup --yes")
    assert "/dev/tty" not in out.text


@needs_bash
def test_the_tty_hook_is_ignored_without_a_dry_run(tmp_path):
    """A real run (every command a fake, in tmp_path) must probe /dev/tty
    itself. With no controlling terminal the probe fails, so dw setup is run
    without the redirect; were DW_BOOTSTRAP_TTY=1 honoured, the redirect from
    the missing /dev/tty would fail and dw would never start."""
    root = tmp_path / "root"
    bin_dir = _fakes(tmp_path, None, "Linux", SHA)
    py = root / "venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("#!/bin/sh\necho 1.0\n")
    py.chmod(0o755)
    ran = tmp_path / "dw-ran"
    _fake(py.parent, "dw", f'echo "$@" > "{ran}"')
    home = tmp_path / "home"
    home.mkdir()
    result = subprocess.run(
        [BASH, str(SCRIPTS / "bootstrap.sh")],
        env={
            "PATH": f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin",
            "HOME": str(home),
            "DW_INSTALL_ROOT": str(root),
            "DW_BOOTSTRAP_TTY": "1",
        },
        capture_output=True,
        text=True,
        timeout=60,
        start_new_session=True,  # no controlling terminal: /dev/tty cannot open
    )
    assert result.returncode == 0, result.stderr
    assert ran.is_file()


def test_the_bootstrap_ships_in_the_wheel():
    package_data = tomllib.loads(PYPROJECT.read_text())["tool"]["setuptools"][
        "package-data"
    ]
    assert "install_scripts/*" in package_data["dw"]
    assert (SCRIPTS / "bootstrap.sh").is_file() and (
        SCRIPTS / "bootstrap.ps1"
    ).is_file()


@pytest.mark.skipif(PWSH is None, reason="pwsh not available")
@pytest.mark.parametrize(
    "driver_cuda,expected",
    [("13.0", CU130), ("12.4", "pypi"), (None, CPU)],
)
def test_the_powershell_twin_follows_the_driver(driver_cuda, expected, tmp_path):
    bin_dir = _fakes(tmp_path, driver_cuda, "Linux", None)
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path / "home"),
        "DW_INSTALL_ROOT": str(tmp_path / "root"),
        "DW_BOOTSTRAP_DRY_RUN": "1",
        "DW_BOOTSTRAP_DIFFUSERS_SHA": SHA,
    }
    result = subprocess.run(
        [
            PWSH,
            "-NoProfile",
            "-File",
            str(SCRIPTS / "bootstrap.ps1"),
            "-TorchIndex",
            "",
            "--no-open",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert f"torch index: {expected}" in result.stdout
    assert "diffusers-workflow[server,mcp]" in result.stdout
    dw_line = next(
        line for line in result.stdout.splitlines() if "diffusers-workflow[" in line
    )
    assert ("--index-strategy unsafe-first-match" in dw_line) == (expected != "pypi")
    assert f"archive/{SHA}.zip" in result.stdout


def _pwsh_dry_run(tmp_path, helper, args=("--no-open",), scriptblock=False):
    bin_dir = _fakes(tmp_path, None, "Linux", None)
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path / "home"),
        "DW_INSTALL_ROOT": str(tmp_path / "root"),
        "DIFFUSERS_HELPER_ROOT": str(helper),
        "DW_BOOTSTRAP_DRY_RUN": "1",
        "DW_BOOTSTRAP_DIFFUSERS_SHA": SHA,
    }
    script = str(SCRIPTS / "bootstrap.ps1")
    if scriptblock:
        # the documented one-liner's form: `& ([scriptblock]::Create((irm ...))) ...`
        # unquoted, as typed: a quoted '-TorchIndex' is a value, not a name
        assert all(re.fullmatch(r"[-\w]+", a) for a in args)
        quoted = " ".join(args)
        path = script.replace("'", "''")
        command = [
            PWSH,
            "-NoProfile",
            "-Command",
            f"& ([scriptblock]::Create((Get-Content -Raw -LiteralPath '{path}'))) {quoted}",
        ]
    else:
        command = [PWSH, "-NoProfile", "-File", script, *args]
    result = subprocess.run(
        command,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.skipif(PWSH is None, reason="pwsh not available")
def test_the_powershell_upgrade_ends_setups_task_before_pip(tmp_path):
    helper = tmp_path / "helper"
    helper.mkdir()
    (helper / "setup-manifest.json").write_text(
        json.dumps({"entries": [{"kind": "service", "key": "dw-serve"}]})
    )
    lines = _pwsh_dry_run(tmp_path, helper).splitlines()
    end = lines.index("+ schtasks /End /TN dw-serve")
    first_pip = next(i for i, line in enumerate(lines) if " pip install " in line)
    assert end < first_pip


@pytest.mark.skipif(PWSH is None, reason="pwsh not available")
@pytest.mark.parametrize(
    "args", [["-TorchIndex", "cpu", "--yes", "--no-service"], ["--yes", "--no-service"]]
)
def test_the_powershell_setup_flags_reach_dw_setup(args, tmp_path):
    bin_dir = _fakes(tmp_path, None, "Linux", None)
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path / "home"),
        "DW_INSTALL_ROOT": str(tmp_path / "root"),
        "DW_BOOTSTRAP_DRY_RUN": "1",
        "DW_BOOTSTRAP_DIFFUSERS_SHA": SHA,
    }
    result = subprocess.run(
        [PWSH, "-NoProfile", "-File", str(SCRIPTS / "bootstrap.ps1"), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "==--" not in result.stdout
    assert "--index-url --" not in result.stdout
    exec_line = next(x for x in result.stdout.splitlines() if "+ exec" in x)
    assert "setup --yes --no-service" in exec_line


@pytest.mark.skipif(PWSH is None, reason="pwsh not available")
def test_the_powershell_install_ends_no_task_setup_did_not_record(tmp_path):
    assert "schtasks" not in _pwsh_dry_run(tmp_path, tmp_path / "no-helper")


@pytest.mark.skipif(PWSH is None, reason="pwsh not available")
@pytest.mark.parametrize(
    "args, index",
    [
        (["-TorchIndex", "cpu", "--yes", "--no-service"], "whl/cpu"),
        (["--yes", "--no-service"], None),
    ],
    ids=["after-torch-index", "flags-only"],
)
def test_the_scriptblock_one_liner_passes_setup_flags_to_dw_setup(
    tmp_path, args, index
):
    """#2048, in the documented `& ([scriptblock]::Create(...))` form: that is
    where the flags bound to -TorchIndex or -Version (`-File` bound them right)"""
    out = _pwsh_dry_run(tmp_path, tmp_path / "no-helper", args, scriptblock=True)
    lines = out.splitlines()
    assert any(
        line.startswith("+ exec ") and line.endswith(" setup --yes --no-service")
        for line in lines
    ), out
    assert "==--" not in out
    torch_line = next(line for line in lines if " torchvision " in line)
    assert "torch<2.16" in torch_line
    assert "--no-service" not in torch_line and "--yes" not in torch_line
    if index:
        assert index in torch_line


def _ps1_code():
    """bootstrap.ps1 without its comments."""
    text = (SCRIPTS / "bootstrap.ps1").read_text(encoding="utf-8")
    return "\n".join(line.split("#", 1)[0] for line in text.splitlines())


def test_the_windows_script_never_exits_the_host():
    """`exit` in the documented `& ([scriptblock]::Create((irm ...)))` form
    closes the PowerShell window the user typed it into, taking setup's
    output or the error with it. A failure throws; the end returns."""
    assert not re.search(r"\bexit\b", _ps1_code())


def test_the_windows_upgrade_checks_for_processes_in_the_venv_before_pip():
    """A running dw-mcp.exe (Claude open) cannot be replaced by uv: the
    upgrade stops first and says what to close, before anything is changed."""
    code = _ps1_code()
    check = code.index("Get-Process")
    assert check < code.index('"pip", "install"')
    assert "Close Claude Desktop and Claude Code, then run this again" in code


def test_schtasks_end_cannot_abort_the_upgrade():
    """Windows PowerShell 5.1 turns a native command's redirected stderr
    into a terminating error under Stop; a task already gone must not."""
    code = _ps1_code()
    end = code.index("& schtasks /End")
    relaxed = code.rindex('$ErrorActionPreference = "Continue"', 0, end)
    assert '$ErrorActionPreference = "Stop"' not in code[relaxed:end]
    assert '$ErrorActionPreference = "Stop"' in code[end:]
