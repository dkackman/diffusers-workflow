"""The per-user `dw-serve` service `dw setup` installs: launchd, systemd or Task Scheduler.

The service starts `dw-serve` at login on loopback with the MCP endpoint and
`--managed`, and the service manager restarts it when it exits (an update exits
with code 75 to ask for that). Task Scheduler is not trusted with that restart:
it logs an action that exits with 75 as completed, and its RestartOnFailure does
not fire (#2049). So on Windows the exiting server starts
`python -m dw.setup_service --relaunch-after <pid>` (`spawn_task_relaunch`),
which waits for it and its task to stop, then runs `schtasks /Run`. If
RestartOnFailure does fire as well, the task's IgnoreNew drops the second start. Every command goes through a `Runner`, so the
default one passes its arguments through `sanitize_command_args()` and never
uses a shell, and a test hands in a recording fake. Setup removes only a service
its manifest records, and refuses to overwrite a definition it did not write.
"""

import getpass
import logging
import os
import plistlib
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from xml.sax.saxutils import escape

from dw.security import InvalidInputError, sanitize_command_args
from dw.setup_state import (
    Manifest,
    SetupError,
    beside_python,
    claude_executable,
    install_root,
)

Runner = Callable[[list[str]], subprocess.CompletedProcess]

SERVICE_LABEL = "com.github.dkackman.dw-serve"  # launchd
_UNIT_NAME = "dw-serve"  # systemd unit and Windows task name
_TIMEOUT = 120


def default_runner(args: list[str]) -> subprocess.CompletedProcess:
    """Run `args` without a shell, capturing output; a missing program, or an
    argument `sanitize_command_args()` refuses, is a SetupError.

    `claude` is run by its full path (`claude_executable`), so it is found off
    PATH too and npm's `claude.cmd` runs on Windows.
    """
    if args and args[0] == "claude":
        args = [claude_executable() or "claude", *args[1:]]
    try:
        safe = sanitize_command_args(args)
    except InvalidInputError as e:  # a home or user path holding `$`, `&`, ...
        raise SetupError(f"refused to run {args[0]}: {e}") from e
    try:
        return subprocess.run(
            safe,
            capture_output=True,
            text=True,
            # claude prints UTF-8 (its `❯` list pointer) whatever the console's
            # code page is; cp1252 cannot decode it
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise SetupError(f"could not run {args[0]}: {e}") from e


def _name(platform: str) -> str:
    return SERVICE_LABEL if platform == "darwin" else _UNIT_NAME


def serve_command(port: int = 8765, platform: str | None = None) -> list[str]:
    """The dw-serve of the interpreter running setup. On Windows that is
    `python -m dw.serve`: a server run from dw-serve.exe keeps that file open, so
    the pip of an update cannot replace it (#2049). The Windows task definition
    has no environment, so it is also told a DW_INSTALL_ROOT."""
    platform = platform or sys.platform
    if platform == "win32":
        server = [str(beside_python("python", platform)), "-m", "dw.serve"]
    else:
        server = [str(beside_python("dw-serve", platform))]
    command = [
        *server,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--mcp",
        "--managed",
    ]
    if platform == "win32" and os.environ.get("DW_INSTALL_ROOT"):
        command += ["--install-root", os.environ["DW_INSTALL_ROOT"]]
    return command


def service_environment() -> dict[str, str]:
    """What the service's environment adds: DW_INSTALL_ROOT when it is set,
    so the server reads the same install record setup did."""
    root = os.environ.get("DW_INSTALL_ROOT")
    return {"DW_INSTALL_ROOT": root} if root else {}


def working_directory() -> Path:
    """The install root: never a directory that looks like a workspace, so
    the server never adopts the service manager's default (often $HOME)."""
    return install_root()


def _uid() -> int:
    return os.getuid() if hasattr(os, "getuid") else 0


def _launch_agents_dir() -> Path:
    return Path.home() / "Library" / "LaunchAgents"


def _plist_path() -> Path:
    return _launch_agents_dir() / f"{SERVICE_LABEL}.plist"


def _log_dir() -> Path:
    return Path.home() / "Library" / "Logs" / "diffusers-workflow"


def _unit_path() -> Path:
    return Path.home() / ".config" / "systemd" / "user" / f"{_UNIT_NAME}.service"


def launchd_plist(
    command: list[str],
    log_dir: Path,
    workdir: Path | None = None,
    env: dict[str, str] | None = None,
) -> bytes:
    plist = {
        "Label": SERVICE_LABEL,
        "ProgramArguments": list(command),
        "RunAtLoad": True,
        "KeepAlive": True,
        "StandardOutPath": str(log_dir / "dw-serve.log"),
        "StandardErrorPath": str(log_dir / "dw-serve.err.log"),
    }
    if workdir is not None:
        plist["WorkingDirectory"] = str(workdir)
    if env:
        plist["EnvironmentVariables"] = dict(env)
    return plistlib.dumps(plist)


def _systemd_word(word: str) -> str:
    word = word.replace("%", "%%")
    if any(c.isspace() for c in word) or '"' in word:
        return '"' + word.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return word


def systemd_unit(
    command: list[str],
    workdir: Path | None = None,
    env: dict[str, str] | None = None,
) -> str:
    exec_start = " ".join(_systemd_word(w) for w in command)
    extra = ""
    if workdir is not None:
        extra += f"WorkingDirectory={str(workdir).replace('%', '%%')}\n"
    for key, value in (env or {}).items():
        extra += f"Environment={_systemd_word(f'{key}={value}')}\n"
    return (
        "[Unit]\n"
        "Description=diffusers-workflow server (dw-serve)\n"
        "After=network.target\n"
        "\n"
        "[Service]\n"
        f"ExecStart={exec_start}\n"
        f"{extra}"
        "Restart=always\n"
        "RestartSec=5\n"
        "\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def windows_task_xml(command: list[str], workdir: Path | None = None) -> str:
    user = os.environ.get("USERNAME") or getpass.getuser()
    domain = os.environ.get("USERDOMAIN")
    account = escape(f"{domain}\\{user}" if domain else user)
    arguments = escape(subprocess.list2cmdline(command[1:]))
    where = (
        f"<WorkingDirectory>{escape(str(workdir))}</WorkingDirectory>"
        if workdir is not None
        else ""
    )
    # RestartOnFailure does not fire on an exit code, so an update's exit 75 is
    # restarted by spawn_task_relaunch, and a crash waits for the next logon (#2049)
    return (
        '<?xml version="1.0" encoding="UTF-16"?>\n'
        '<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">\n'
        "  <Triggers>\n"
        f"    <LogonTrigger><Enabled>true</Enabled><UserId>{account}</UserId></LogonTrigger>\n"
        "  </Triggers>\n"
        "  <Principals>\n"
        f'    <Principal id="Author"><UserId>{account}</UserId>'
        "<LogonType>InteractiveToken</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal>\n"
        "  </Principals>\n"
        "  <Settings>\n"
        "    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>\n"
        "    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>\n"
        "    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>\n"
        "    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>\n"
        "    <RestartOnFailure><Interval>PT1M</Interval><Count>3</Count></RestartOnFailure>\n"
        "  </Settings>\n"
        '  <Actions Context="Author">\n'
        f"    <Exec><Command>{escape(command[0])}</Command>"
        f"<Arguments>{arguments}</Arguments>{where}</Exec>\n"
        "  </Actions>\n"
        "</Task>\n"
    )


def _check_platform(platform: str) -> None:
    if platform not in ("darwin", "linux", "win32"):
        raise SetupError(f"no per-user service support for platform {platform!r}")


def _run(runner: Runner, args: list[str], what: str) -> subprocess.CompletedProcess:
    result = runner(args)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise SetupError(f"{what} failed (exit {result.returncode}): {detail}")
    return result


def _write_ours(path: Path, content: bytes, recorded: bool) -> None:
    """Write our definition; refuse to replace one setup did not write."""
    if path.exists() and not recorded and path.read_bytes() != content:
        raise SetupError(
            f"{path} already exists and setup did not create it; "
            "remove it or rename it, then run setup again"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


BOOTSTRAP_ATTEMPTS = 5
BOOTSTRAP_DELAY = 1.0


def install_service(
    manifest: Manifest,
    runner: Runner,
    platform: str = sys.platform,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    _check_platform(platform)
    name = _name(platform)
    recorded = manifest.has("service", name)
    command = serve_command(platform=platform)
    workdir, env = working_directory(), service_environment()
    workdir.mkdir(parents=True, exist_ok=True)
    if platform == "darwin":
        path = _plist_path()
        _log_dir().mkdir(parents=True, exist_ok=True)
        _write_ours(path, launchd_plist(command, _log_dir(), workdir, env), recorded)
        # recorded before bootstrap, as on Linux: a bootstrap that keeps
        # failing must not leave a plist a later run refuses as not ours
        manifest.record("service", name, {"platform": platform, "path": str(path)})
        manifest.save()
        domain = f"gui/{_uid()}"
        runner(
            ["launchctl", "bootout", f"{domain}/{SERVICE_LABEL}"]
        )  # may not be loaded
        # bootout is asynchronous: bootstrap can fail (exit 5) while the old
        # job is still tearing down, so retry a few times.
        for attempt in range(BOOTSTRAP_ATTEMPTS):
            try:
                _run(
                    runner,
                    ["launchctl", "bootstrap", domain, str(path)],
                    "launchctl bootstrap",
                )
                break
            except SetupError:
                if attempt == BOOTSTRAP_ATTEMPTS - 1:
                    raise
                sleep(BOOTSTRAP_DELAY)
        return f"started the launchd agent {SERVICE_LABEL} ({path})"
    if platform == "linux":
        path = _unit_path()
        unit = systemd_unit(command, workdir, env)
        _write_ours(path, unit.encode("utf-8"), recorded)
        manifest.record("service", name, {"platform": platform, "path": str(path)})
        manifest.save()
        _run(
            runner, ["systemctl", "--user", "daemon-reload"], "systemctl daemon-reload"
        )
        # decide from systemd, not the manifest: a failed enable leaves the
        # service recorded but never enabled
        enabled = runner(["systemctl", "--user", "is-enabled", name]).returncode == 0
        if enabled:
            restart_service(runner, platform)
            return f"restarted the systemd user unit {name} ({path})"
        _run(
            runner, ["systemctl", "--user", "enable", "--now", name], "systemctl enable"
        )
        return f"enabled and started the systemd user unit {name} ({path})"
    if not recorded and runner(["schtasks", "/Query", "/TN", name]).returncode == 0:
        raise SetupError(
            f"a scheduled task named {name} already exists and setup did not create it"
        )
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "dw-serve-task.xml"
        xml.write_bytes(windows_task_xml(command, workdir).encode("utf-16"))
        _run(
            runner,
            ["schtasks", "/Create", "/TN", name, "/XML", str(xml), "/F"],
            "schtasks /Create",
        )
    manifest.record("service", name, {"platform": platform})
    manifest.save()
    # /Create /F replaces the definition but leaves a running server running,
    # and the new one could not bind its port: end it first
    restart_service(runner, platform)
    return f"created and started the scheduled task {name}"


def uninstall_service(
    manifest: Manifest, runner: Runner, platform: str = sys.platform
) -> str:
    _check_platform(platform)
    name = _name(platform)
    if not manifest.has("service", name):
        return "nothing to remove: setup did not install a service"
    if platform == "darwin":
        runner(["launchctl", "bootout", f"gui/{_uid()}/{SERVICE_LABEL}"])
        _plist_path().unlink(missing_ok=True)
        message = f"removed the launchd agent {SERVICE_LABEL}"
    elif platform == "linux":
        runner(["systemctl", "--user", "disable", "--now", name])
        _unit_path().unlink(missing_ok=True)
        runner(["systemctl", "--user", "daemon-reload"])
        message = f"removed the systemd user unit {name}"
    else:
        runner(["schtasks", "/End", "/TN", name])
        runner(["schtasks", "/Delete", "/TN", name, "/F"])
        message = f"removed the scheduled task {name}"
    manifest.forget("service", name)
    manifest.save()
    return message


def linger_enabled(runner: Runner) -> bool:
    result = runner(["loginctl", "show-user", getpass.getuser(), "-p", "Linger"])
    return result.returncode == 0 and "Linger=yes" in (result.stdout or "")


def enable_linger(runner: Runner, use_sudo: bool) -> bool:
    command = ["loginctl", "enable-linger", getpass.getuser()]
    return runner((["sudo"] if use_sudo else []) + command).returncode == 0


def service_status(runner: Runner, platform: str = sys.platform) -> dict:
    """`stops_at_logout` is None when it cannot be told (loginctl missing)."""
    _check_platform(platform)
    name = _name(platform)
    if platform == "darwin":
        result = runner(["launchctl", "print", f"gui/{_uid()}/{SERVICE_LABEL}"])
        installed = result.returncode == 0
        running = installed and "state = running" in (result.stdout or "")
        return {"installed": installed, "running": running, "stops_at_logout": True}
    if platform == "linux":
        enabled = runner(["systemctl", "--user", "is-enabled", name])
        installed = enabled.returncode == 0 or _unit_path().exists()
        running = runner(["systemctl", "--user", "is-active", name]).returncode == 0
        try:
            stops: bool | None = not linger_enabled(runner)
        except SetupError:
            stops = None
        return {"installed": installed, "running": running, "stops_at_logout": stops}
    installed = runner(["schtasks", "/Query", "/TN", name]).returncode == 0
    return {
        "installed": installed,
        "running": installed and _task_running(runner, name),
        "stops_at_logout": True,
    }


def _task_running(runner: Runner, name: str) -> bool:
    """Whether the scheduled task is running, read from `Get-ScheduledTask`'s
    `State`: an enum name, the same in every locale, where schtasks' own
    status text is translated."""
    result = runner(
        [
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            f"(Get-ScheduledTask -TaskName '{name}').State",
        ]
    )
    return result.returncode == 0 and (result.stdout or "").strip() == "Running"


def restart_service(runner: Runner, platform: str = sys.platform) -> None:
    _check_platform(platform)
    name = _name(platform)
    if platform == "darwin":
        _run(
            runner,
            ["launchctl", "kickstart", "-k", f"gui/{_uid()}/{SERVICE_LABEL}"],
            "launchctl kickstart",
        )
    elif platform == "linux":
        _run(runner, ["systemctl", "--user", "restart", name], "systemctl restart")
    else:
        runner(["schtasks", "/End", "/TN", name])
        _run(runner, ["schtasks", "/Run", "/TN", name], "schtasks /Run")


# --- the relaunch after an update (#2049)

# Windows process-creation flags (subprocess defines them only on Windows)
_DETACHED_PROCESS = 0x00000008
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_BREAKAWAY_FROM_JOB = 0x01000000
RELAUNCH_WAIT_SECONDS = 60.0
RELAUNCH_POLL_SECONDS = 1.0
RELAUNCH_ATTEMPTS = 3
RELAUNCH_CONFIRM_SECONDS = 10.0
RELAUNCH_LOG = "relaunch.log"
# What the relauncher did, for a Windows machine nobody is watching; main()
# sends it to <install root>/relaunch.log
_relaunch_log = logging.getLogger("dw.relaunch")


def _process_alive(pid: int) -> bool:
    """Whether process `pid` is still running."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        synchronize, wait_timeout = 0x00100000, 0x00000102
        handle = kernel32.OpenProcess(synchronize, False, pid)
        if not handle:
            return False
        try:
            return kernel32.WaitForSingleObject(handle, 0) == wait_timeout
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def relaunch_task(
    pid: int,
    runner: Runner = default_runner,
    alive: Callable[[int], bool] = _process_alive,
    sleep: Callable[[float], None] = time.sleep,
    wait: float = RELAUNCH_WAIT_SECONDS,
    poll: float = RELAUNCH_POLL_SECONDS,
    attempts: int = RELAUNCH_ATTEMPTS,
    confirm: float = RELAUNCH_CONFIRM_SECONDS,
) -> bool:
    """Start the dw-serve task again once server `pid` has exited and the task
    no longer reads Running, or once `wait` seconds have passed.

    Each `schtasks /Run` is confirmed by the task reading Running within
    `confirm` seconds; one that is not (dropped while the old instance still
    counted as running) is tried again, `attempts` times in all. True when the
    task was seen running, or `/Run` succeeded and the state cannot be read."""

    def task_state() -> bool | None:
        try:
            return _task_running(runner, _UNIT_NAME)
        except SetupError:
            return None

    waited = 0.0
    while waited < wait and (alive(pid) or task_state()):
        sleep(poll)
        waited += poll
    if waited >= wait:
        _relaunch_log.warning(f"pid {pid} or its task still running after {wait}s")
    for attempt in range(1, attempts + 1):
        try:
            result = runner(["schtasks", "/Run", "/TN", _UNIT_NAME])
        except SetupError as e:
            _relaunch_log.error(f"cannot run schtasks: {e}")
            return False
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()
            _relaunch_log.warning(
                f"schtasks /Run failed (attempt {attempt}, exit "
                f"{result.returncode}): {detail}"
            )
            sleep(poll)
            continue
        seen = 0.0
        while True:
            state = task_state()
            if state is None:
                _relaunch_log.info("task started; its state cannot be read")
                return True
            if state:
                _relaunch_log.info(f"task running (attempt {attempt})")
                return True
            if seen >= confirm:
                break
            sleep(poll)
            seen += poll
        _relaunch_log.warning(f"task not running {confirm}s after attempt {attempt}")
    _relaunch_log.error(
        f"gave up after {attempts} attempts; run `schtasks /Run /TN {_UNIT_NAME}`"
    )
    return False


def spawn_task_relaunch(pid: int, popen: Callable = subprocess.Popen) -> bool:
    """Start the detached `relaunch_task(pid)` process; True when it started.

    It breaks away from the task's job object when the job allows that, so
    ending the task cannot end it; when the job does not, it starts inside."""
    try:
        command = sanitize_command_args(
            [sys.executable, "-m", "dw.setup_service", "--relaunch-after", str(pid)]
        )
    except InvalidInputError:
        return False
    detached = _DETACHED_PROCESS | _CREATE_NEW_PROCESS_GROUP
    for flags in (detached | _CREATE_BREAKAWAY_FROM_JOB, detached):
        try:
            popen(
                command,
                creationflags=flags,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
            )
            return True
        except OSError:
            continue
    return False


def main(argv: list[str] | None = None) -> int:
    """`python -m dw.setup_service --relaunch-after PID`: the relauncher."""
    import argparse

    parser = argparse.ArgumentParser(prog="python -m dw.setup_service")
    parser.add_argument("--relaunch-after", type=int, required=True, metavar="PID")
    args = parser.parse_args(argv)
    try:
        root = install_root()
        root.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(root / RELAUNCH_LOG, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        _relaunch_log.addHandler(handler)
        _relaunch_log.setLevel(logging.INFO)
    except (OSError, SetupError):
        pass  # no log is no reason not to relaunch
    _relaunch_log.info(f"relaunching dw-serve after pid {args.relaunch_after}")
    return 0 if relaunch_task(args.relaunch_after) else 1


if __name__ == "__main__":
    raise SystemExit(main())
