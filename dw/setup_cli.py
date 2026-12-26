"""`dw setup` and `dw agent`: the command that ties the installer together.

`dw setup` reads the install record, leaves an already-running server alone,
installs the per-user service, registers Claude Desktop and Claude Code (and,
as `--clients` chooses, Codex CLI, Cursor, Gemini CLI and Hermes Agent: `setup_clients.CLIENTS`), and can
report (`--status`) or undo (`--uninstall`) what it did. It changes only what
its manifest records. `dw agent` starts Claude Code with the dw-notes channel.
Every OS and Claude call goes through a collaborator module, so a test fakes
them; prompts read stdin only on a terminal and never under `--yes`.
"""

import argparse
import getpass
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser

import dw
from dw import setup_clients, setup_hermes, setup_service, setup_skills
from dw.setup_state import (
    Manifest,
    SetupError,
    beside_python,
    install_root,
    read_install_record,
)

DEFAULT_PORT = 8765
_PROMPT_DONE = "Start a new Claude session to pick up the registration."
_NO_CLAUDE = "Claude Code not found"
_LABELS = {name: spec.label for name, spec in setup_clients.CLIENTS.items()}


def _platform() -> str:
    return sys.platform


def _interactive() -> bool:
    return sys.stdin.isatty()


def _input(prompt: str) -> str:
    return input(prompt)


def _open_browser(url: str) -> None:
    webbrowser.open(url)


def _hf_token() -> str | None:
    from huggingface_hub import get_token

    return get_token()


def _hf_login() -> bool:
    # `hf` beside this interpreter: an installed copy's venv is not on PATH
    try:
        login = [str(beside_python("hf")), "auth", "login"]
        return subprocess.run(login, check=False).returncode == 0
    except OSError:
        return False


# What an answering server whose health cannot be read may be
_UNREADABLE = "a dw server started with --token, or another program"


def _url(port: int) -> str:
    return f"http://127.0.0.1:{port}"


def server_answering(port: int) -> bool:
    """True when something answers `GET /api/health` on loopback within 2
    seconds with any HTTP response. A `dw-serve --token ...` answers 401 to
    a caller with no token and still holds the port (#1899); whether the
    answer can be read is `server_busy`'s to say."""
    try:
        with urllib.request.urlopen(f"{_url(port)}/api/health", timeout=2):  # noqa: S310
            return True
    except urllib.error.HTTPError:
        return True
    except (OSError, urllib.error.URLError, ValueError):
        return False


# How long setup waits for a service it just started to answer. A first start
# imports torch from a cold disk: over 60 s on a CPU-only Windows VM (#2090)
SERVICE_WAIT_SECONDS = 180
SERVICE_POLL_SECONDS = 2
# Polls in a row the service must read as stopped before it counts as dead, so
# a service manager that is still launching it is not taken for one
SERVICE_STOPPED_POLLS = 3


def _wait_for_server(port: int, service_running) -> str:
    """Wait for the service just started: "answering", "stopped" (it exited, so
    waiting longer is pointless) or "starting" (alive but silent at the limit)."""
    deadline = time.monotonic() + SERVICE_WAIT_SECONDS
    stopped = 0
    while True:
        if server_answering(port):
            return "answering"
        stopped = 0 if service_running() else stopped + 1
        if stopped >= SERVICE_STOPPED_POLLS:
            return "stopped"
        if time.monotonic() >= deadline:
            return "starting"
        time.sleep(SERVICE_POLL_SECONDS)


def _report_start(port: int, runner, platform: str) -> None:
    """Wait for the service setup just started and say how that went."""
    print("service: waiting for the server to answer (a first start can take minutes)")
    outcome = _wait_for_server(
        port, lambda: setup_service.service_status(runner, platform)["running"]
    )
    if outcome == "answering":
        print(f"service: the server answers at {_url(port)}")
    elif outcome == "starting":
        print(
            f"service: still starting; nothing answers at {_url(port)} after "
            f"{SERVICE_WAIT_SECONDS} s. Check again with `dw setup --status`"
        )
    else:
        hint = (
            " On Windows, torch needs the Microsoft Visual C++ Redistributable: "
            "https://aka.ms/vs/17/release/vc_redist.x64.exe"
            if platform == "win32"
            else ""
        )
        print(
            f"service: the server exited before it answered at {_url(port)}. Run "
            f"{beside_python('dw-serve', platform)} by hand to see why.{hint}"
        )


def server_busy(port: int) -> bool | None:
    """Whether the server is running or holding a job (`current_job` or
    `queued` in `GET /api/health`); None when that cannot be read."""
    try:
        with urllib.request.urlopen(f"{_url(port)}/api/health", timeout=2) as response:  # noqa: S310
            health = json.loads(response.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, ValueError):
        return None
    if not isinstance(health, dict):
        return None
    return bool(health.get("current_job")) or bool(health.get("queued"))


def _our_service_installed(manifest: Manifest, runner, platform: str) -> bool:
    """Whether the answering server is setup's own service: the manifest
    records one and the service manager reports it installed and running. A
    recorded service that is installed but stopped did not start the server
    that answers, so that server is left alone. A re-run of the bootstrap (the
    upgrade) rewrites setup's own service and restarts it."""
    if not manifest.entries("service"):
        return False
    try:
        status = setup_service.service_status(runner, platform)
        return bool(status["installed"] and status["running"])
    except SetupError:
        return False


def _restart_allowed(args) -> bool:
    busy = server_busy(args.port)
    if busy is None:
        # Not known to be idle: a restart is the caller's to choose
        print(
            "Warning: the dw server's /api/health cannot be read, so setup "
            "cannot tell whether it is running a job; restarting the service "
            "stops any it has."
        )
    elif busy:
        print(
            "Warning: the dw server is running a job or has jobs queued; "
            "restarting the service stops them."
        )
    else:
        return True
    return _confirm("Restart it now?", args.yes, default=False)


def agent_command(extra: list[str]) -> list[str]:
    return [
        "claude",
        "--dangerously-load-development-channels",
        "server:dw-notes",
        *extra,
    ]


def _confirm(question: str, yes: bool, default: bool) -> bool:
    if yes:
        return True
    if not _interactive():
        return default
    answer = _input(f"{question} [{'Y/n' if default else 'y/N'}] ").strip().lower()
    return default if not answer else answer.startswith("y")


def _plugin_version(out: str) -> str | None:
    """The dw plugin's version in a `claude plugin list` output, or None."""
    block = re.search(
        re.escape(setup_clients.PLUGIN) + r"(.*?)(?:\n\s*[❯>]\s|\Z)", out, re.DOTALL
    )
    found = re.search(r"[Vv]ersion:?\s*v?(\S+)", block.group(1)) if block else None
    return found.group(1) if found else None


def _desktop_state(manifest: Manifest, platform: str) -> dict:
    # Whether the config parses is `client_state`'s (through `read_json_object`);
    # Desktop's `registered` counts any dw entry, setup's or a hand-made one
    state = setup_clients.client_state(setup_clients.DESKTOP, manifest, platform)
    return {
        "present": setup_clients.desktop_present(platform),
        "registered": state in ("registered", "foreign"),
        "ours": manifest.has("desktop", "dw"),
    }


def _code_state(runner, manifest: Manifest) -> dict:
    cli = setup_clients.claude_cli()
    state = {
        "cli": cli,
        "plugin": False,
        "plugin_version": None,
        "notes_channel": False,
        "duplicates": [],
    }
    if cli is None:
        return state
    listing = runner(["claude", "plugin", "list"])
    state["plugin"] = setup_clients.PLUGIN in (listing.stdout or "")
    if state["plugin"]:
        state["plugin_version"] = _plugin_version(listing.stdout or "")
    # Each listing is read once per status (they are slow)
    servers = setup_clients._mcp_servers(runner)
    state["notes_channel"] = "dw-notes" in (servers or {})
    ours = {e["key"] for e in manifest.entries("code-mcp")}
    state["duplicates"] = [
        n for n in setup_clients.code_duplicates(servers) if n not in ours
    ]
    return state


def status_report(runner, platform: str, port: int = DEFAULT_PORT) -> dict:
    manifest = Manifest.load()
    try:
        service = setup_service.service_status(runner, platform)
    except SetupError:
        service = {"installed": False, "running": False, "stops_at_logout": None}
    answering = server_answering(port)
    desktop = _desktop_state(manifest, platform)
    code = _code_state(runner, manifest)
    clients = {
        name: spec.state(manifest, platform)
        for name, spec in setup_clients.CLIENTS.items()
    }
    record = read_install_record()
    version = dw.__version__
    missing = []
    if record is None:
        missing.append("install record")
    if not answering:
        missing.append("server not answering")
    if not service["installed"]:
        missing.append("service")
    if desktop["present"] and not desktop["registered"]:
        missing.append("Claude Desktop registration")
    if code["cli"] is not None:
        if not code["plugin"]:
            missing.append("Claude Code plugin")
        if not code["notes_channel"]:
            missing.append("dw-notes channel")
    return {
        "version": version,
        "install_root": str(install_root()),
        "install_record": record,
        "server": {
            "url": _url(port),
            "answering": answering,
            "managed": answering and bool(service["running"]),
        },
        "service": service,
        "desktop": desktop,
        "code": code,
        "clients": dict(sorted(clients.items())),
        "plugin_version_mismatch": code["plugin_version"] is not None
        and setup_clients.versions_differ(code["plugin_version"], version),
        "missing": missing,
    }


def _print_status(report: dict, readable: bool = True) -> None:
    """The report as text. `readable` is whether the answering server's
    health could be read: one that cannot (a token-protected dw server, or
    another program on the port) is said to be exactly that."""
    server, desktop, code = report["server"], report["desktop"], report["code"]
    print(f"dw {report['version']} installed at {report['install_root']}")
    print(f"install record: {report['install_record'] or 'none'}")
    answering = "answering" if server["answering"] else "not answering"
    if server["answering"] and not readable:
        answering += f", but its /api/health cannot be read ({_UNREADABLE})"
    print(
        f"server {server['url']}: {answering}"
        f"{', managed by the service' if server['managed'] else ''}"
    )
    service = report["service"]
    print(
        f"service: {'installed' if service['installed'] else 'not installed'}, "
        f"{'running' if service['running'] else 'not running'}"
    )
    print(
        f"Claude Desktop: {'present' if desktop['present'] else 'absent'}, "
        f"{'registered' if desktop['registered'] else 'not registered'}"
        f"{' (by setup)' if desktop['ours'] else ''}"
    )
    print(
        f"Claude Code: {code['cli'] or _NO_CLAUDE}; plugin "
        f"{code['plugin_version'] or ('installed' if code['plugin'] else 'missing')}; "
        f"notes channel {'present' if code['notes_channel'] else 'missing'}"
    )
    clients = report.get("clients") or {}
    print(
        "other clients: "
        + "; ".join(f"{_LABELS.get(n, n)} {state}" for n, state in clients.items())
    )
    if code["duplicates"]:
        print(f"duplicate dw servers in Claude Code: {', '.join(code['duplicates'])}")
    if report["plugin_version_mismatch"]:
        print(f"the plugin version differs from dw {report['version']}")
    print(f"missing: {', '.join(report['missing']) or 'nothing'}")


def _step(label: str, failures: list[str], action) -> None:
    try:
        print(f"{label}: {action()}")
    except (SetupError, OSError) as e:  # an unwritable folder fails one step
        failures.append(label)
        print(f"{label}: failed: {e}")


def _install(args, runner, platform: str) -> int:
    manifest = Manifest.load()
    failures: list[str] = []
    record = read_install_record()
    print(f"dw {dw.__version__}; install record: {record or 'none'}")
    _service(args, manifest, runner, platform, failures)
    if args.no_desktop:
        print("Claude Desktop: skipped (--no-desktop)")
    elif platform == "linux":
        print("Claude Desktop: skipped, no Claude Desktop on Linux")
    else:
        _step(
            "Claude Desktop",
            failures,
            lambda: setup_clients.register_desktop(manifest, platform),
        )
        print(setup_clients.desktop_plugin_steps())
    if args.no_code and args.no_desktop:
        print("dw-mcp shim: skipped (--no-code --no-desktop)")
    else:
        # Claude Code and Cowork (Claude Desktop) both start the plugin's dw
        # server through this path, so it does not wait on the claude CLI
        _step("dw-mcp shim", failures, lambda: setup_clients.write_mcp_shim(manifest))
    if args.no_code:
        print("Claude Code: skipped (--no-code)")
    elif setup_clients.claude_cli() is None:
        print(f"Claude Code: skipped, {_NO_CLAUDE}")
    else:
        # Read once, for the registration and the duplicate warning
        servers = setup_clients._mcp_servers(runner)
        _step(
            "Claude Code",
            failures,
            lambda: setup_clients.register_code(
                manifest, runner, dw.__version__, servers
            ),
        )
        ours = {e["key"] for e in manifest.entries("code-mcp")}
        for name in setup_clients.code_duplicates(servers):
            if name not in ours:
                print(
                    f"Warning: Claude Code already has an MCP server named {name} "
                    "that duplicates the plugin's dw tools; remove it with "
                    f"`claude mcp remove {name}`."
                )
    _other_clients(args, manifest, platform, failures)
    _hf(args)
    if not args.no_open:
        _open_browser(_url(args.port))
    print(_PROMPT_DONE)
    return 1 if failures else 0


def _other_clients(args, manifest: Manifest, platform: str, failures) -> None:
    """Register the clients `--clients` chooses (Claude's have their own flags),
    link the dw skills for those that read them, then point the rest at the
    agent-rules guide."""
    chosen = setup_clients.chosen_clients(args.clients, manifest, platform)
    for spec in chosen:
        _step(
            spec.label,
            failures,
            lambda spec=spec: spec.register(manifest, platform),
        )
    registered = {s.name for s in chosen if s.state(manifest, platform) == "registered"}
    if registered.intersection(setup_skills.READERS):
        _step(
            "dw skills", failures, lambda: setup_skills.link_skills(manifest, platform)
        )
    if "hermes" in registered and not setup_hermes.reads_skills_from(
        setup_skills.skills_dir()
    ):
        print(
            "Hermes Agent reads those skills once ~/.agents/skills is listed under "
            f"skills.external_dirs in {setup_hermes.config_path()}; setup does not "
            "edit that list."
        )
    if registered:
        print(setup_clients.AGENT_RULES_POINTER)


def _service(args, manifest: Manifest, runner, platform: str, failures) -> None:
    """Install the service, or rewrite and restart setup's own one; leave a
    server setup's service did not start alone."""
    answering = server_answering(args.port)
    ours = (
        answering
        and not args.no_service
        and _our_service_installed(manifest, runner, platform)
    )
    if answering and not ours and server_busy(args.port) is None:
        # Answering, but nothing setup can read: it is not known to be a dw
        # server, let alone an idle one
        print(
            f"Something already answers at {_url(args.port)} but its "
            f"/api/health cannot be read ({_UNREADABLE}); setup's service did "
            "not start it; no service installed."
        )
    elif answering and not ours:
        print(
            f"A dw server is already running at {_url(args.port)} that setup's "
            "service did not start; no service installed."
        )
    if args.no_service:
        print("service: skipped (--no-service)")
    elif answering and not ours:
        return
    elif platform not in ("darwin", "linux", "win32"):
        print(f"service: skipped, no service manager for {platform}")
    elif ours and not _restart_allowed(args):
        print(
            "service: not restarted; the running server keeps the old version "
            "until it restarts - run dw setup again when its jobs finish"
        )
    else:
        if ours:
            print(f"The server at {_url(args.port)} is setup's service; restarting it.")
        _step(
            "service",
            failures,
            lambda: setup_service.install_service(manifest, runner, platform),
        )
        if "service" not in failures:
            _report_start(args.port, runner, platform)
        if platform == "linux" and "service" not in failures:
            _linger(args, manifest, runner)


def _linger(args, manifest: Manifest, runner) -> None:
    try:
        if setup_service.linger_enabled(runner):
            return
    except SetupError:
        return
    print("The service stops at logout unless lingering is enabled for your user.")
    if not _confirm("Enable lingering now (needs sudo)?", args.yes, default=False):
        print(
            "linger: not enabled; run `sudo loginctl enable-linger $USER` to keep dw running"
        )
        return
    try:
        enabled = setup_service.enable_linger(runner, use_sudo=True)
    except SetupError as e:
        print(f"linger: failed: {e}")
        return
    if enabled:
        manifest.record("linger", getpass.getuser(), {})
        manifest.save()
        print("linger: enabled")
    else:
        print("linger: sudo refused; the service stops at logout")


def _hf(args) -> None:
    if args.yes or not _interactive() or _hf_token():
        return
    if _confirm("No Hugging Face login found. Run `hf auth login` now?", False, True):
        if not _hf_login():
            print("Hugging Face login did not complete; run `hf auth login` later.")


def _uninstall(args, runner, platform: str) -> int:
    manifest = Manifest.load()
    failures: list[str] = []
    if not manifest.entries():
        print("Nothing to remove: setup has recorded no changes.")
        return 0
    if not _confirm("Remove everything dw setup added?", args.yes, default=False):
        print("Nothing removed.")
        return 0
    if any(
        manifest.entries(k) for k in ("code-plugin", "code-marketplace", "code-mcp")
    ):
        if setup_clients.claude_cli() is None:
            print(f"Claude Code: skipped, {_NO_CLAUDE}; its entries stay recorded")
        else:
            _step(
                "Claude Code",
                failures,
                lambda: setup_clients.unregister_code(manifest, runner),
            )
    if manifest.entries("shim"):
        _step("dw-mcp shim", failures, lambda: setup_clients.remove_mcp_shim(manifest))
    if manifest.entries("desktop"):
        _step(
            "Claude Desktop",
            failures,
            lambda: setup_clients.unregister_desktop(manifest, platform),
        )
    for spec in setup_clients.CLIENTS.values():
        if manifest.entries(spec.name):
            _step(
                spec.label,
                failures,
                lambda spec=spec: spec.unregister(manifest, platform),
            )
    if manifest.entries(setup_skills.KIND):
        _step("dw skills", failures, lambda: setup_skills.unlink_skills(manifest))
    if manifest.entries("service"):
        _step(
            "service",
            failures,
            lambda: setup_service.uninstall_service(manifest, runner, platform),
        )
    for entry in manifest.entries("linger"):
        manifest.forget("linger", entry["key"])
        manifest.save()
        print("linger: left enabled; run `sudo loginctl disable-linger $USER` to undo")
    return 1 if failures else 0


def _setup(args) -> int:
    runner = setup_service.default_runner
    platform = _platform()
    try:
        if args.status:
            report = status_report(runner, platform, args.port)
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                answering = report["server"]["answering"]
                _print_status(
                    report, not answering or server_busy(args.port) is not None
                )
            return 0
        if args.uninstall:
            return _uninstall(args, runner, platform)
        return _install(args, runner, platform)
    except SetupError as e:
        print(f"dw setup: {e}", file=sys.stderr)
        return 1


def _agent(extra: list[str]) -> int:
    claude = setup_clients.claude_cli()
    if claude is None:
        print(
            "Claude Code was not found on PATH. Install it from "
            f"https://claude.com/claude-code, then run `{beside_python('dw')} agent` "
            "again.",
            file=sys.stderr,
        )
        return 1
    command = [claude, *agent_command(extra)[1:]]
    if sys.platform == "win32":
        return subprocess.run(command, check=False).returncode
    os.execvp(command[0], command)
    return 0  # pragma: no cover


def _clients_arg(value: str):
    try:
        return setup_clients.parse_clients(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dw")
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("setup", help="install the service and register Claude")
    setup.add_argument("--yes", action="store_true", help="take every default")
    setup.add_argument("--no-service", action="store_true")
    setup.add_argument("--no-desktop", action="store_true")
    setup.add_argument("--no-code", action="store_true")
    setup.add_argument("--no-open", action="store_true", help="do not open the web UI")
    setup.add_argument(
        "--clients",
        type=_clients_arg,
        default="detected",
        metavar="LIST",
        help="which of codex,cursor,gemini,hermes to register: a comma list, or detected "
        "(installed ones, the default), recorded (those setup registered before) "
        "or none; Claude Desktop and Claude Code keep --no-desktop/--no-code",
    )
    # --status and --uninstall exclude each other; --json needs --status (main)
    mode = setup.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="report, change nothing")
    mode.add_argument("--uninstall", action="store_true")
    setup.add_argument("--json", action="store_true", help="with --status, print JSON")
    setup.add_argument("--port", type=int, default=DEFAULT_PORT)
    sub.add_parser("agent", help="start Claude Code with the dw-notes channel")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["agent"]:  # everything after `agent` belongs to claude
        return _agent(argv[1:])
    parser = _parser()
    args = parser.parse_args(argv)
    if args.json and not args.status:
        parser.error("--json needs --status")
    return _setup(args)


if __name__ == "__main__":
    sys.exit(main())
