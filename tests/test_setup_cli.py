"""dw setup / dw agent, with every OS and Claude call faked."""

import json
import os
import sys
import subprocess

import pytest

from dw import setup_cli, setup_clients, setup_service
from dw.setup_state import beside_python


class Fakes:
    def __init__(self):
        self.server_answering = False
        self.wait_outcome = "answering"
        self.claude_cli = "/usr/bin/claude"
        self.platform = "darwin"
        self.interactive = False
        self.answers = []
        self.linger_on = False
        self.service_installs = []
        self.linger_calls = []
        self.marketplace_adds = 0
        self.removed = []
        self.opened = []
        self.out = ""
        self.manifest = None
        self.shims = []
        self.service_installed = False
        # None: the service runs whenever it is installed
        self.service_running = None
        self.busy = False


@pytest.fixture
def fakes(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("DIFFUSERS_HELPER_ROOT", str(tmp_path / "settings"))
    monkeypatch.setenv("DW_INSTALL_ROOT", str(tmp_path / "root"))
    f = Fakes()
    from dw.setup_state import Manifest

    f.manifest = Manifest.load()
    runner_calls = []

    def runner(args):
        runner_calls.append(args)
        return subprocess.CompletedProcess(args, 1, "", "")

    def install_service(manifest, run, platform, **_):
        f.service_installs.append(platform)
        manifest.record("service", "svc", {})
        manifest.save()
        return "installed"

    def uninstall_service(manifest, run, platform):
        f.removed.append("service")
        manifest.forget("service", "svc")
        manifest.save()
        return "removed"

    def register_desktop(manifest, platform):
        manifest.record("desktop", "dw", {})
        manifest.save()
        return "registered"

    def unregister_desktop(manifest, platform):
        f.removed.append("desktop")
        manifest.forget("desktop", "dw")
        manifest.save()
        return "removed"

    def register_code(manifest, run, version, servers=None):
        if not manifest.has("code-marketplace", "m"):
            f.marketplace_adds += 1
        manifest.record("code-marketplace", "m", {})
        manifest.save()
        return "Claude Code: added"

    def unregister_code(manifest, run):
        f.removed.append("code")
        manifest.forget("code-marketplace", "m")
        manifest.save()
        return "removed"

    def write_mcp_shim(manifest, platform=None):
        f.shims.append("write")
        manifest.record("shim", "dw-mcp", {})
        manifest.save()
        return "added dw-mcp shim"

    def remove_mcp_shim(manifest, platform=None):
        f.removed.append("shim")
        manifest.forget("shim", "dw-mcp")
        manifest.save()
        return "removed dw-mcp shim"

    def enable_linger(run, use_sudo):
        f.linger_calls.append(use_sudo)
        return True

    def ask(prompt):
        return f.answers.pop(0)

    patches = {
        (setup_cli, "server_answering"): lambda port: f.server_answering,
        (setup_cli, "_wait_for_server"): lambda port, running: f.wait_outcome,
        (setup_cli, "_platform"): lambda: f.platform,
        (setup_cli, "_interactive"): lambda: f.interactive,
        (setup_cli, "_input"): ask,
        (setup_cli, "_open_browser"): f.opened.append,
        (setup_cli, "_hf_token"): lambda: "token",
        (setup_service, "default_runner"): runner,
        (setup_service, "install_service"): install_service,
        (setup_service, "uninstall_service"): uninstall_service,
        (setup_service, "linger_enabled"): lambda run: f.linger_on,
        (setup_service, "enable_linger"): enable_linger,
        (setup_service, "service_status"): lambda run, platform: {
            "installed": f.service_installed,
            "running": f.service_installed
            if f.service_running is None
            else f.service_running,
            "stops_at_logout": None,
        },
        (setup_cli, "server_busy"): lambda port: f.busy,
        (setup_clients, "claude_cli"): lambda: f.claude_cli,
        (setup_clients, "register_desktop"): register_desktop,
        (setup_clients, "unregister_desktop"): unregister_desktop,
        (setup_clients, "desktop_present"): lambda platform: platform != "linux",
        (setup_clients, "register_code"): register_code,
        (setup_clients, "unregister_code"): unregister_code,
        (setup_clients, "write_mcp_shim"): write_mcp_shim,
        (setup_clients, "remove_mcp_shim"): remove_mcp_shim,
        (setup_clients, "code_duplicates"): lambda servers: [],
        (setup_clients, "_mcp_servers"): lambda run: {},
    }
    for (mod, name), value in patches.items():
        monkeypatch.setattr(mod, name, value)

    def run_main(argv):
        code = setup_cli.main(argv)
        f.out += capsys.readouterr().out
        f.manifest = Manifest.load()
        return code

    f.run = run_main
    f.runner_calls = runner_calls
    return f


def test_an_answering_server_gets_no_service(fakes):
    fakes.server_answering = True
    assert fakes.run(["setup", "--yes", "--no-open"]) == 0
    assert fakes.service_installs == [] and "already running" in fakes.out


def test_setup_is_safe_to_rerun(fakes):
    fakes.run(["setup", "--yes", "--no-open"])
    fakes.run(["setup", "--yes", "--no-open"])
    assert len(fakes.manifest.entries("service")) == 1
    assert len(fakes.manifest.entries("desktop")) == 1
    assert fakes.marketplace_adds == 1


def test_status_json_has_the_contract_keys(fakes):
    assert fakes.run(["setup", "--status", "--json"]) == 0
    report = json.loads(fakes.out)
    assert set(report) == {
        "version", "install_root", "install_record", "server", "service",
        "desktop", "code", "clients", "plugin_version_mismatch", "missing",
    }  # fmt: skip
    assert set(report["server"]) == {"url", "answering", "managed"}
    assert set(report["clients"]) == {"codex", "cursor", "gemini", "hermes"}
    assert set(report["desktop"]) == {"present", "registered", "ours"}
    assert fakes.manifest.entries() == []


def test_status_text_names_what_is_missing(fakes):
    fakes.run(["setup", "--status"])
    assert "missing:" in fakes.out and "service" in fakes.out


def test_uninstall_removes_only_manifest_entries(fakes):
    fakes.run(["setup", "--yes", "--no-open"])
    assert fakes.run(["setup", "--uninstall", "--yes"]) == 0
    assert fakes.manifest.entries() == []
    assert sorted(fakes.removed) == ["code", "desktop", "service", "shim"]


def test_uninstall_with_nothing_recorded_does_nothing(fakes):
    fakes.run(["setup", "--uninstall", "--yes"])
    assert fakes.removed == [] and "Nothing to remove" in fakes.out


def test_skipped_targets_say_why(fakes):
    fakes.claude_cli = None
    fakes.platform = "linux"
    fakes.run(["setup", "--yes", "--no-open"])
    assert "Claude Code not found" in fakes.out
    assert "no Claude Desktop on Linux" in fakes.out


def test_flags_skip_steps(fakes):
    fakes.run(
        ["setup", "--yes", "--no-open", "--no-service", "--no-desktop", "--no-code"]
    )
    assert fakes.service_installs == [] and fakes.manifest.entries() == []
    assert fakes.opened == []


def test_a_failing_step_exits_nonzero_and_continues(fakes, monkeypatch):
    def boom(manifest, run, platform):
        raise setup_cli.SetupError("no permission")

    monkeypatch.setattr(setup_service, "install_service", boom)
    assert fakes.run(["setup", "--yes", "--no-open"]) == 1
    assert "no permission" in fakes.out and fakes.manifest.has("desktop", "dw")


def test_agent_loads_the_notes_channel():
    assert setup_cli.agent_command(["-c"]) == [
        "claude", "--dangerously-load-development-channels", "server:dw-notes", "-c",
    ]  # fmt: skip


def test_agent_without_claude_says_how_to_install(monkeypatch, capsys):
    monkeypatch.setattr(setup_clients, "claude_cli", lambda: None)
    assert setup_cli.main(["agent"]) == 1
    assert "Install it" in capsys.readouterr().err


def test_agent_execs_claude_by_its_full_path(monkeypatch):
    monkeypatch.setattr(
        setup_clients, "claude_cli", lambda: "/home/u/.local/bin/claude"
    )
    monkeypatch.setattr(setup_cli.sys, "platform", "linux")
    seen = []
    monkeypatch.setattr(
        setup_cli.os, "execvp", lambda prog, argv: seen.append((prog, argv))
    )
    setup_cli.main(["agent", "-c"])
    expected = ["/home/u/.local/bin/claude", *setup_cli.agent_command(["-c"])[1:]]
    assert seen == [(expected[0], expected)]


def test_linux_asks_before_lingering(fakes):
    fakes.platform = "linux"
    fakes.interactive = True
    fakes.answers = ["n"]
    fakes.run(["setup", "--no-open"])
    assert fakes.linger_calls == [] and "stops at logout" in fakes.out


def test_linux_yes_enables_lingering(fakes):
    fakes.platform = "linux"
    fakes.run(["setup", "--yes", "--no-open"])
    assert fakes.linger_calls == [True]
    assert len(fakes.manifest.entries("linger")) == 1


def test_linux_without_a_terminal_declines_lingering_and_says_so(fakes):
    fakes.platform = "linux"
    fakes.run(["setup", "--no-open"])
    assert fakes.linger_calls == [] and "not enabled" in fakes.out


def test_setup_opens_the_web_ui(fakes):
    fakes.run(["setup", "--yes"])
    assert fakes.opened == ["http://127.0.0.1:8765"]
    assert "Start a new Claude session" in fakes.out


def test_own_mcp_server_is_not_reported_as_a_duplicate(fakes, monkeypatch):
    fakes.manifest.record("code-mcp", "dw", {})
    fakes.manifest.save()
    monkeypatch.setattr(setup_clients, "code_duplicates", lambda run: ["dw", "other"])
    fakes.run(["setup", "--yes", "--no-open"])
    assert "named other" in fakes.out and "named dw" not in fakes.out


def test_the_shim_is_written_without_the_claude_cli(fakes):
    fakes.claude_cli = None
    assert fakes.run(["setup", "--yes", "--no-open"]) == 0
    assert fakes.shims == ["write"] and fakes.manifest.has("shim", "dw-mcp")


def test_the_shim_is_written_for_desktop_alone(fakes):
    fakes.run(["setup", "--yes", "--no-open", "--no-code"])
    assert fakes.shims == ["write"]


def test_no_shim_without_either_client(fakes):
    fakes.run(["setup", "--yes", "--no-open", "--no-code", "--no-desktop"])
    assert fakes.shims == [] and "shim: skipped" in fakes.out


def test_uninstall_removes_the_shim_without_the_claude_cli(fakes):
    fakes.run(["setup", "--yes", "--no-open"])
    fakes.claude_cli = None
    fakes.run(["setup", "--uninstall", "--yes"])
    assert "shim" in fakes.removed and not fakes.manifest.has("shim", "dw-mcp")


def _recorded_service(fakes):
    fakes.run(["setup", "--yes", "--no-open"])
    fakes.service_installs.clear()
    fakes.server_answering = True
    fakes.service_installed = True


def test_a_rerun_rewrites_and_restarts_its_own_answering_service(fakes):
    _recorded_service(fakes)
    assert fakes.run(["setup", "--yes", "--no-open"]) == 0
    assert fakes.service_installs == ["darwin"] and "restarting it" in fakes.out


def test_a_foreign_answering_server_is_left_alone(fakes):
    fakes.server_answering = True
    fakes.service_installed = True  # a service, but not one setup recorded
    fakes.run(["setup", "--yes", "--no-open"])
    assert fakes.service_installs == [] and "did not start" in fakes.out


def test_an_answering_server_whose_service_is_gone_is_foreign(fakes):
    _recorded_service(fakes)
    fakes.service_installed = False
    fakes.run(["setup", "--yes", "--no-open"])
    assert fakes.service_installs == []


def test_a_busy_server_is_restarted_only_when_asked(fakes):
    _recorded_service(fakes)
    fakes.busy = True
    fakes.interactive = True
    fakes.answers = ["n"]
    fakes.run(["setup", "--no-open"])
    assert fakes.service_installs == [] and "not restarted" in fakes.out
    assert "running a job" in fakes.out
    fakes.answers = ["y"]
    fakes.run(["setup", "--no-open"])
    assert fakes.service_installs == ["darwin"]


def test_a_busy_server_without_a_terminal_is_not_restarted(fakes):
    _recorded_service(fakes)
    fakes.busy = True
    fakes.run(["setup", "--no-open"])
    assert fakes.service_installs == []


def test_yes_restarts_a_busy_server_after_warning(fakes):
    _recorded_service(fakes)
    fakes.busy = True
    fakes.run(["setup", "--yes", "--no-open"])
    assert fakes.service_installs == ["darwin"] and "running a job" in fakes.out


def test_server_busy_reads_health(monkeypatch):
    import io

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    bodies = {
        "idle": b'{"current_job": null, "queued": 0}',
        "running": b'{"current_job": "j1", "queued": 0}',
        "queued": b'{"current_job": null, "queued": 2}',
    }
    for name, expected in (("idle", False), ("running", True), ("queued", True)):
        monkeypatch.setattr(
            setup_cli.urllib.request,
            "urlopen",
            lambda url, timeout, body=bodies[name]: Response(body),
        )
        assert setup_cli.server_busy(8765) is expected

    def refuse(url, timeout):
        raise OSError("refused")

    monkeypatch.setattr(setup_cli.urllib.request, "urlopen", refuse)
    assert setup_cli.server_busy(8765) is None


@pytest.mark.parametrize(
    "plugin,mismatch", [("0.23.0-alpha.1", False), ("0.22.0", True)]
)
def test_plugin_mismatch_compares_pep440_versions(fakes, monkeypatch, plugin, mismatch):
    monkeypatch.setattr(setup_cli.dw, "__version__", "0.23.0a1")
    monkeypatch.setattr(
        setup_cli,
        "_code_state",
        lambda run, manifest: {
            "cli": "/c",
            "plugin": True,
            "plugin_version": plugin,
            "notes_channel": True,
            "duplicates": [],
        },  # fmt: skip
    )
    fakes.run(["setup", "--status", "--json"])
    assert json.loads(fakes.out)["plugin_version_mismatch"] is mismatch


def test_a_stopped_service_does_not_claim_an_answering_server(fakes):
    fakes.manifest.record("service", "svc", {})
    fakes.manifest.save()
    fakes.server_answering = True
    fakes.service_installed = True
    fakes.service_running = False
    assert fakes.run(["setup", "--yes", "--no-open"]) == 0
    assert fakes.service_installs == []
    assert "already running" in fakes.out
    assert "restarting it" not in fakes.out


def _count_mcp_listings(monkeypatch):
    reads = []

    def servers(run):
        reads.append(1)
        return {}

    monkeypatch.setattr(setup_clients, "_mcp_servers", servers)
    return reads


def test_status_reads_each_claude_listing_once(fakes, monkeypatch):
    reads = _count_mcp_listings(monkeypatch)
    assert fakes.run(["setup", "--status"]) == 0
    plugin_lists = [c for c in fakes.runner_calls if c == ["claude", "plugin", "list"]]
    assert len(plugin_lists) == 1
    assert len(reads) == 1


def test_install_reads_the_mcp_listing_once(fakes, monkeypatch):
    reads = _count_mcp_listings(monkeypatch)
    passed = []
    real = setup_clients.register_code

    def register_code(manifest, run, version, servers=None):
        passed.append(servers)
        return real(manifest, run, version, servers)

    monkeypatch.setattr(setup_clients, "register_code", register_code)
    assert fakes.run(["setup", "--yes", "--no-open", "--no-service"]) == 0
    assert passed == [{}]
    assert len(reads) == 1


@pytest.mark.parametrize(
    "argv", [["setup", "--status", "--uninstall"], ["setup", "--json"]]
)
def test_conflicting_flags_exit_2(fakes, argv, capsys):
    with pytest.raises(SystemExit) as exit_info:
        setup_cli.main(argv)
    assert exit_info.value.code == 2


def test_json_with_uninstall_names_the_rule(fakes, capsys):
    with pytest.raises(SystemExit):
        setup_cli.main(["setup", "--uninstall", "--json"])
    assert "--json needs --status" in capsys.readouterr().err


def test_agent_without_claude_names_dw_by_its_full_path(monkeypatch, capsys):
    from dw.setup_state import beside_python

    monkeypatch.setattr(setup_clients, "claude_cli", lambda: None)
    assert setup_cli.main(["agent"]) == 1
    assert f"`{beside_python('dw')} agent`" in capsys.readouterr().err


def test_hf_login_runs_the_hf_beside_this_interpreter(monkeypatch):
    # An installed copy's venv is not on PATH, so a bare `hf` is not found
    seen = {}

    def fake_run(args, **kwargs):
        seen["args"] = args
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert setup_cli._hf_login() is True
    assert seen["args"] == [str(beside_python("hf")), "auth", "login"]


def test_hf_login_that_cannot_start_is_a_failed_login_not_a_traceback(monkeypatch):
    def missing(args, **kwargs):
        raise FileNotFoundError(args[0])

    monkeypatch.setattr(subprocess, "run", missing)
    assert setup_cli._hf_login() is False


def _health_refused_with(monkeypatch, status):
    """`GET /api/health` answers `status` with no readable body, as a
    `dw-serve --token ...` answers a caller that has no token."""

    def refuse(url, timeout):
        raise setup_cli.urllib.error.HTTPError(url, status, "refused", {}, None)

    monkeypatch.setattr(setup_cli.urllib.request, "urlopen", refuse)


@pytest.mark.parametrize("status", [401, 403, 404, 500])
def test_any_http_response_is_a_server_answering(monkeypatch, status):
    """#1899: a token-protected server's 401 was read as no server, so setup
    went on to start a service on a port that was held."""
    _health_refused_with(monkeypatch, status)
    assert setup_cli.server_answering(8765) is True
    assert setup_cli.server_busy(8765) is None


def test_nothing_listening_is_not_answering(monkeypatch):
    def refuse(url, timeout):
        raise setup_cli.urllib.error.URLError(ConnectionRefusedError("refused"))

    monkeypatch.setattr(setup_cli.urllib.request, "urlopen", refuse)
    assert setup_cli.server_answering(8765) is False


def test_a_server_setup_cannot_read_is_left_alone_and_not_called_idle(fakes):
    fakes.server_answering = True
    fakes.busy = None
    assert fakes.run(["setup", "--yes", "--no-open"]) == 0
    assert fakes.service_installs == []
    assert "cannot be read" in fakes.out and "--token" in fakes.out
    assert "no service installed" in fakes.out
    assert "A dw server is already running" not in fakes.out
    assert "idle" not in fakes.out


def test_status_says_when_the_answering_server_cannot_be_read(fakes):
    fakes.server_answering = True
    fakes.busy = None
    fakes.run(["setup", "--status", "--json"])
    report = json.loads(fakes.out)
    assert report["server"]["answering"] is True
    assert "server not answering" not in report["missing"]
    fakes.out = ""
    fakes.run(["setup", "--status"])
    assert "answering, but its /api/health cannot be read" in fakes.out
    assert "server not answering" not in fakes.out


def test_status_of_a_readable_server_reads_as_before(fakes):
    fakes.server_answering = True
    fakes.run(["setup", "--status"])
    assert ": answering\n" in fakes.out


def test_its_own_service_is_not_restarted_unasked_when_health_cannot_be_read(fakes):
    _recorded_service(fakes)
    fakes.busy = None
    fakes.run(["setup", "--no-open"])
    assert fakes.service_installs == []
    assert "cannot tell whether it is running a job" in fakes.out
    fakes.run(["setup", "--yes", "--no-open"])
    assert fakes.service_installs == ["darwin"]


def _client_dirs(tmp_path, cursor=True, gemini=True):
    if cursor:
        (tmp_path / ".cursor").mkdir()
    if gemini:
        (tmp_path / ".gemini").mkdir()
    return tmp_path / ".cursor" / "mcp.json", tmp_path / ".gemini" / "settings.json"


_QUIET = ["setup", "--yes", "--no-open", "--no-service", "--no-desktop", "--no-code"]


def test_detected_clients_are_registered_with_the_pointer(fakes, tmp_path):
    cursor, gemini = _client_dirs(tmp_path)
    cursor.write_text(json.dumps({"mcpServers": {"other": {"command": "o"}}}))
    assert fakes.run(_QUIET) == 0
    assert fakes.out.count("registered dw in Cursor") == 1
    assert fakes.out.count("registered dw in Gemini CLI") == 1
    assert setup_clients.AGENT_RULES_POINTER in fakes.out
    assert set(json.loads(cursor.read_text())["mcpServers"]) == {"other", "dw"}
    assert "dw" in json.loads(gemini.read_text())["mcpServers"]


def test_status_json_reports_the_clients(fakes, tmp_path, monkeypatch):
    monkeypatch.delenv("CODEX_HOME", raising=False)
    _client_dirs(tmp_path)
    fakes.run(_QUIET)
    fakes.out = ""
    fakes.run(["setup", "--status", "--json"])
    report = json.loads(fakes.out)
    assert report["clients"] == {
        "codex": "not installed",
        "cursor": "registered",
        "gemini": "registered",
        "hermes": "not installed",
    }


def test_clients_none_touches_nothing(fakes, tmp_path):
    _client_dirs(tmp_path)
    assert fakes.run([*_QUIET, "--clients", "none"]) == 0
    assert not (tmp_path / ".cursor" / "mcp.json").exists()
    assert not (tmp_path / ".gemini" / "settings.json").exists()
    assert setup_clients.AGENT_RULES_POINTER not in fakes.out


def test_clients_named_touches_only_that_one(fakes, tmp_path):
    cursor, gemini = _client_dirs(tmp_path)
    assert fakes.run([*_QUIET, "--clients", "gemini"]) == 0
    assert gemini.exists() and not cursor.exists()


def test_clients_recorded_refreshes_only_recorded(fakes, tmp_path):
    cursor, gemini = _client_dirs(tmp_path)
    fakes.run([*_QUIET, "--clients", "gemini"])
    assert fakes.run([*_QUIET, "--clients", "recorded"]) == 0
    assert "dw is already registered in Gemini CLI" in fakes.out
    assert not cursor.exists()


def test_named_absent_client_is_skipped(fakes, tmp_path):
    assert fakes.run([*_QUIET, "--clients", "cursor"]) == 0
    assert "Cursor is not installed; skipped" in fakes.out
    assert "Gemini" not in fakes.out
    assert not (tmp_path / ".cursor").exists()


def test_no_client_dirs_no_client_lines(fakes, tmp_path):
    assert fakes.run(_QUIET) == 0
    assert "Cursor" not in fakes.out and "Gemini" not in fakes.out
    assert not (tmp_path / ".cursor").exists()
    assert not (tmp_path / ".gemini").exists()


def test_jsonc_client_fails_setup_untouched(fakes, tmp_path):
    cursor, _ = _client_dirs(tmp_path, gemini=False)
    cursor.write_text('{\n  // mine\n  "mcpServers": {}\n}\n')
    original = cursor.read_bytes()
    assert fakes.run(_QUIET) == 1
    assert "add this entry by hand" in fakes.out
    assert cursor.read_bytes() == original


@pytest.mark.skipif(sys.platform == "win32", reason="links are POSIX only")
def test_a_client_that_reads_skills_gets_them(fakes, tmp_path, monkeypatch):
    monkeypatch.delenv("HERMES_HOME", raising=False)
    (tmp_path / ".hermes").mkdir()
    assert fakes.run([*_QUIET, "--clients", "hermes"]) == 0
    skills = tmp_path / ".agents" / "skills"
    assert (skills / "minimax-h3" / "SKILL.md").is_file()
    assert "skills.external_dirs" in fakes.out
    fakes.run(["setup", "--uninstall", "--yes"])
    assert list(skills.iterdir()) == []


def test_cursor_alone_links_no_skills(fakes, tmp_path):
    _client_dirs(tmp_path, gemini=False)
    fakes.run(_QUIET)
    assert not (tmp_path / ".agents").exists()


def test_unknown_client_is_a_usage_error(fakes):
    with pytest.raises(SystemExit) as e:
        fakes.run([*_QUIET, "--clients", "vscode"])
    assert e.value.code == 2


def test_uninstall_removes_the_client_entries(fakes, tmp_path):
    cursor, gemini = _client_dirs(tmp_path)
    cursor.write_text(json.dumps({"mcpServers": {"other": {"command": "o"}}}))
    fakes.run(_QUIET)
    assert fakes.run(["setup", "--uninstall", "--yes"]) == 0
    assert json.loads(cursor.read_text()) == {"mcpServers": {"other": {"command": "o"}}}
    assert json.loads(gemini.read_text()) == {"mcpServers": {}}
    assert fakes.manifest.entries("cursor") == []
    assert fakes.manifest.entries("gemini") == []


def test_uninstall_leaves_a_hand_written_entry(fakes, tmp_path):
    cursor, _ = _client_dirs(tmp_path, gemini=False)
    cursor.write_text(json.dumps({"mcpServers": {"dw": {"command": "mine"}}}))
    original = cursor.read_bytes()
    fakes.run(_QUIET)
    assert "left as it is" in fakes.out
    fakes.run(["setup", "--uninstall", "--yes"])
    assert cursor.read_bytes() == original


@pytest.mark.parametrize(
    "body, registered",
    [
        (None, False),
        (b"{}", False),
        (b'{"mcpServers": {"dw": {"command": "/elsewhere/dw-mcp"}}}', True),
        (b'{"mcpServers": {"dw": {}}} // note', False),
        (b"[1, 2]", False),
        (b"\xff\xfe not utf-8", False),
        (b'{"mcpServers": ["dw"]}', False),
    ],
)
def test_desktop_status_asks_the_one_config_reader(fakes, tmp_path, body, registered):
    """`--status`'s Desktop `registered` comes from `client_state`, so an
    unparseable config reads as not registered, as `read_json_object` rules."""
    path = setup_clients.desktop_config_path("darwin")
    if body is not None:
        path.parent.mkdir(parents=True)
        path.write_bytes(body)
    state = setup_cli._desktop_state(fakes.manifest, "darwin")
    assert state["registered"] is registered
    assert state["ours"] is False


def test_codex_through_the_cli_registers_reports_and_uninstalls(
    fakes, tmp_path, monkeypatch
):
    monkeypatch.delenv("CODEX_HOME", raising=False)
    (tmp_path / ".codex").mkdir()
    cfg = tmp_path / ".codex" / "config.toml"
    cfg.write_text("# mine\n[mcp_servers.other]\ncommand = 'o'\n")
    original = cfg.read_bytes()
    assert fakes.run([*_QUIET, "--clients", "codex"]) == 0
    assert "registered dw in Codex CLI" in fakes.out
    assert setup_clients.AGENT_RULES_POINTER in fakes.out
    assert cfg.read_bytes().startswith(original)
    fakes.out = ""
    assert fakes.run([*_QUIET, "--clients", "codex"]) == 0
    assert "dw is already registered in Codex CLI" in fakes.out
    fakes.out = ""
    fakes.run(["setup", "--status", "--json"])
    assert json.loads(fakes.out)["clients"]["codex"] == "registered"
    assert fakes.run(["setup", "--uninstall", "--yes"]) == 0
    assert cfg.read_bytes() == original


def test_unparseable_codex_config_fails_setup_untouched(fakes, tmp_path, monkeypatch):
    monkeypatch.delenv("CODEX_HOME", raising=False)
    (tmp_path / ".codex").mkdir()
    cfg = tmp_path / ".codex" / "config.toml"
    cfg.write_text("model = = 'x'\n")
    assert fakes.run(_QUIET) == 1
    assert "add this entry by hand" in fakes.out
    assert cfg.read_text() == "model = = 'x'\n"


def test_setup_says_when_the_started_service_exited(fakes):
    fakes.platform = "win32"
    fakes.wait_outcome = "stopped"
    fakes.run(["setup", "--yes", "--no-open"])
    assert "exited before it answered" in fakes.out
    assert "vc_redist.x64.exe" in fakes.out


def test_a_slow_start_is_not_reported_as_a_dead_server(fakes):
    fakes.platform = "win32"
    fakes.wait_outcome = "starting"
    fakes.run(["setup", "--yes", "--no-open"])
    assert "still starting" in fakes.out
    assert "vc_redist" not in fakes.out


def test_setup_says_when_the_started_service_answers(fakes):
    fakes.run(["setup", "--yes", "--no-open"])
    assert "the server answers at" in fakes.out
    assert "nothing answers" not in fakes.out


@pytest.mark.parametrize(
    "answers,running,expected",
    [
        ([False, False, True], [True, True], "answering"),
        # one stopped reading while the service manager launches it is not an exit
        ([False, False, True], [False, True], "answering"),
        ([False] * 3, [False] * 3, "stopped"),
        ([False] * 99, [True] * 99, "starting"),
    ],
)
def test_wait_for_server(monkeypatch, answers, running, expected):
    clock = [0.0]
    answers, running = iter(answers), iter(running)
    monkeypatch.setattr(setup_cli, "server_answering", lambda port: next(answers))
    monkeypatch.setattr(setup_cli.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        setup_cli.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s)
    )
    assert setup_cli._wait_for_server(8765, lambda: next(running)) == expected


def test_torch_import_hint_names_the_redistributable_on_windows():
    import dw

    assert "vc_redist.x64.exe" in dw._torch_import_hint("win32")
    assert "source venv/bin/activate" in dw._torch_import_hint("linux")


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="needs a folder this user cannot write",
)
def test_an_unwritable_config_folder_fails_that_client_only(
    fakes, monkeypatch, tmp_path
):
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.delenv("CODEX_HOME", raising=False)
    homes = [tmp_path / ".hermes", tmp_path / ".codex"]
    for home, name in zip(homes, ["config.yaml", "config.toml"]):
        home.mkdir()
        (home / name).write_text('model = "x"\n' if "toml" in name else "model: x\n")
        home.chmod(0o500)
    try:
        code = fakes.run(["setup", "--yes", "--no-open", "--clients", "hermes,codex"])
    finally:
        for home in homes:
            home.chmod(0o700)

    assert code == 1
    assert fakes.out.count("Permission denied") == 2
    assert "Traceback" not in fakes.out
    assert "Start a new" in fakes.out
