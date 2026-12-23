"""The Update dw button's engine (dw/server/self_update.py): the commands, the
latest-release lookup and the restart exit. Nothing here runs pip, reaches the
network or stops the test process."""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from dw.server import self_update
from dw.server.self_update import DwUpdater, build_upgrade_commands


@pytest.fixture(autouse=True)
def _fresh_cache():
    self_update.forget_latest()
    yield
    self_update.forget_latest()


class TestUpgradeCommands:
    def test_upgrade_pins_the_installed_torch(self, tmp_path):
        cmds = build_upgrade_commands(
            "/v/bin/python",
            "2.14.1+cu130",
            "https://download.pytorch.org/whl/cu130",
            constraints_dir=tmp_path,
            git=True,
        )
        assert (tmp_path / "constraints.txt").read_text().strip() == (
            "torch==2.14.1+cu130"
        )
        first = cmds[0]
        assert "diffusers-workflow[server,mcp]" in first
        assert first[first.index("-c") + 1] == str(tmp_path / "constraints.txt")
        assert first[-2:] == [
            "--extra-index-url",
            "https://download.pytorch.org/whl/cu130",
        ]
        assert cmds[-1][-6:] == [
            "setup",
            "--yes",
            "--no-open",
            "--no-service",
            "--clients",
            "recorded",
        ]

    def test_diffusers_moves_to_main_between_them(self, tmp_path):
        cmds = build_upgrade_commands("/v/py", "2.1", None, tmp_path, git=True)
        assert any(
            c[:3] == ["/v/py", "-m", "pip"] and "--force-reinstall" in c for c in cmds
        )
        assert cmds[0] is not cmds[-1] and len(cmds) == 4

    def test_pypi_and_no_record_add_no_extra_index(self, tmp_path):
        for index in ("pypi", None):
            first = build_upgrade_commands("/v/py", "2.1", index, tmp_path, git=True)[0]
            assert "--extra-index-url" not in first

    def test_the_torch_index_comes_from_the_install_record(self, monkeypatch):
        record = {"torch_index": "https://download.pytorch.org/whl/cpu"}
        monkeypatch.setattr(self_update, "read_install_record", lambda: record)
        assert self_update.torch_index_from_record() == record["torch_index"]
        monkeypatch.setattr(
            self_update, "read_install_record", lambda: {"torch_index": "pypi"}
        )
        assert self_update.torch_index_from_record() is None
        monkeypatch.setattr(self_update, "read_install_record", lambda: None)
        assert self_update.torch_index_from_record() is None


class TestRunCommands:
    @staticmethod
    def wire(monkeypatch, codes, error=None):
        ran = []

        def run_commands(commands):
            ran.append(commands)
            if error is not None and commands == [["dw", "setup"]]:
                raise error
            code = codes.pop(0)
            return SimpleNamespace(returncode=code, stdout=f"out{code}", stderr="")

        monkeypatch.setattr(
            self_update,
            "build_upgrade_commands",
            lambda *a, **k: [["pip", "dw"], ["pip", "diffusers"], ["dw", "setup"]],
        )
        monkeypatch.setattr(self_update, "installed_torch_version", lambda: None)
        monkeypatch.setattr(self_update, "run_commands", run_commands)
        return ran

    def test_the_refresh_runs_after_the_installs(self, monkeypatch):
        ran = self.wire(monkeypatch, [0, 0])
        assert self_update._run_commands().returncode == 0
        assert ran == [[["pip", "dw"], ["pip", "diffusers"]], [["dw", "setup"]]]

    def test_a_failed_install_stops_before_the_refresh(self, monkeypatch):
        ran = self.wire(monkeypatch, [3])
        assert self_update._run_commands().returncode == 3 and len(ran) == 1

    def test_a_failure_after_the_first_install_is_partial(self, monkeypatch):
        self.wire(monkeypatch, [3])
        assert not getattr(self_update._run_commands(), "partial", False)
        real = self_update.run_commands

        def second_fails(commands):
            return SimpleNamespace(returncode=3, stdout="", stderr="", ran=2)

        monkeypatch.setattr(self_update, "run_commands", second_fails)
        assert self_update._run_commands().partial is True
        monkeypatch.setattr(self_update, "run_commands", real)

    def test_an_install_that_raises_after_the_first_is_partial(self, monkeypatch):
        self.wire(monkeypatch, [])

        def raises(commands):
            error = subprocess.TimeoutExpired(commands[-1], 1)
            error.ran = 1  # the dw step finished before this one hung
            raise error

        monkeypatch.setattr(self_update, "run_commands", raises)
        with pytest.raises(subprocess.TimeoutExpired) as raised:
            self_update._run_commands()
        assert raised.value.partial is True

    def test_a_failed_refresh_still_succeeds_and_says_so(self, monkeypatch, caplog):
        self.wire(monkeypatch, [0, 1])
        result = self_update._run_commands()
        assert result.returncode == 0
        assert "registration refresh" in result.stderr
        assert "registration refresh" in caplog.text

    def test_a_refresh_that_cannot_start_still_succeeds(self, monkeypatch):
        self.wire(monkeypatch, [0], error=FileNotFoundError("no dw"))
        result = self_update._run_commands()
        assert result.returncode == 0 and "no dw" in result.stderr

    @staticmethod
    def wire_constraints(monkeypatch, codes, error=None):
        """Run the real command builder with torch held, and record the
        constraints file the first command was handed."""
        seen = {}

        def run_commands(commands):
            command = commands[0]
            seen["file"] = Path(command[command.index("-c") + 1])
            seen["existed"] = seen["file"].is_file()
            if error is not None:
                raise error
            return SimpleNamespace(returncode=codes.pop(0), stdout="", stderr="")

        monkeypatch.setattr(self_update, "installed_torch_version", lambda: "2.1")
        monkeypatch.setattr(self_update, "torch_index_from_record", lambda: None)
        monkeypatch.setattr(self_update, "run_commands", run_commands)
        return seen

    def test_the_constraints_dir_is_removed_after_a_success(self, monkeypatch):
        seen = self.wire_constraints(monkeypatch, [0, 0])
        assert self_update._run_commands().returncode == 0
        assert seen["file"].name == "constraints.txt" and seen["existed"]
        assert not seen["file"].parent.exists()

    def test_the_constraints_dir_is_removed_after_a_failure(self, monkeypatch):
        seen = self.wire_constraints(monkeypatch, [3])
        assert self_update._run_commands().returncode == 3
        assert seen["existed"] and not seen["file"].parent.exists()

    def test_the_constraints_dir_is_removed_after_an_exception(self, monkeypatch):
        seen = self.wire_constraints(monkeypatch, [], error=OSError("pip vanished"))
        with pytest.raises(OSError):
            self_update._run_commands()
        assert seen["existed"] and not seen["file"].parent.exists()

    def test_the_refresh_is_the_dw_beside_the_interpreter(self, tmp_path):
        cmds = build_upgrade_commands("/v/py", None, None, tmp_path, git=True)
        assert Path(cmds[-1][0]).parent == Path(sys.executable).parent


class TestInstallCommand:
    def test_posix_and_windows_one_liners(self):
        assert self_update.install_command("darwin").endswith("bootstrap.sh | bash")
        assert self_update.install_command("linux").startswith("curl -LsSf ")
        windows = self_update.install_command("win32")
        assert "bootstrap.ps1 -OutFile" in windows
        assert "iex" not in windows

    def test_the_docs_repeat_the_one_liners(self):
        root = Path(__file__).resolve().parent.parent
        for doc in ("README.md", "docs/INSTALL.md"):
            text = (root / doc).read_text(encoding="utf-8")
            assert self_update.INSTALL_COMMAND_POSIX in text
            assert self_update.INSTALL_COMMAND_WINDOWS in text


class TestLatestVersion:
    def test_reads_pypi_info_version_and_caches(self):
        calls = []

        def fetch(url, timeout):
            calls.append(url)
            return {"info": {"version": "0.24.0"}}

        now = [0.0]
        assert self_update.latest_version(fetch, lambda: now[0]) == "0.24.0"
        now[0] = 599
        assert self_update.latest_version(fetch, lambda: now[0]) == "0.24.0"
        assert calls == ["https://pypi.org/pypi/diffusers-workflow/json"]
        now[0] = 601
        self_update.latest_version(fetch, lambda: now[0])
        assert len(calls) == 2

    def test_any_failure_is_none_and_is_cached_too(self):
        def boom(url, timeout):
            raise OSError("offline")

        assert self_update.latest_version(boom) is None
        assert (
            self_update.latest_version(lambda u, t: {"info": {"version": "9"}}) is None
        )

    def test_a_slow_fetch_does_not_hold_the_lock(self):
        """#1743: a second cold read fetches for itself rather than waiting
        behind the first read's upstream GET."""
        import threading

        entered, release = threading.Event(), threading.Event()
        results = {}

        def slow(url, timeout):
            entered.set()
            release.wait(10)
            return {"info": {"version": "1.0.0"}}

        first = threading.Thread(
            target=lambda: results.update(first=self_update.latest_version(slow))
        )
        first.start()
        try:
            assert entered.wait(5)
            started = time.monotonic()
            second = self_update.latest_version(lambda u, t: {"info": {"version": "2"}})
            assert second == "2" and time.monotonic() - started < 1
        finally:
            release.set()
            first.join(5)
        # The later write wins; either value is a real release
        assert results["first"] == "1.0.0"
        assert self_update.latest_version(lambda u, t: {"info": {}}) == "1.0.0"


class TestDwUpdater:
    @staticmethod
    def exits():
        codes = []
        return codes, codes.append

    def test_success_exits_for_a_restart(self):
        codes, exit_fn = self.exits()
        updater = DwUpdater(run_fn=lambda: None, exit_fn=exit_fn, delay=0)
        updater.start()
        updater.join()
        assert codes == [75]
        assert updater.status()["status"] == "succeeded"

    def test_failure_reports_and_does_not_exit(self):
        codes, exit_fn = self.exits()
        failed = SimpleNamespace(returncode=2, stdout="out", stderr="boom")
        updater = DwUpdater(run_fn=lambda: failed, exit_fn=exit_fn, delay=0)
        updater.start()
        updater.join()
        state = updater.status()
        assert state["status"] == "failed" and "code 2" in state["error"]
        assert "boom" in state["log"] and codes == []

    def test_a_file_held_open_says_what_to_close(self):
        """pip on Windows cannot replace dw-mcp.exe while Claude runs it (#2049)."""
        result = SimpleNamespace(
            returncode=1, stdout="", stderr="ERROR: [WinError 32] in use: 'dw-mcp.exe'"
        )
        updater = DwUpdater(run_fn=lambda: result, exit_fn=lambda code: None, delay=0)
        updater.start()
        updater.join(5)
        status = updater.status()
        assert status["status"] == "failed"
        assert "close Claude Desktop and Claude Code" in status["error"]

    def test_a_failure_after_the_dw_step_still_refuses_jobs(self):
        """The new dw is on disk under the old server: no job until a restart."""
        codes, exit_fn = self.exits()
        failed = SimpleNamespace(returncode=2, stdout="", stderr="boom", partial=True)
        updater = DwUpdater(run_fn=lambda: failed, exit_fn=exit_fn, delay=0)
        assert updater.submission_refusal() is None
        updater.start()
        updater.join()
        state = updater.status()
        assert state["status"] == "failed" and codes == []
        assert "restart dw-serve" in state["error"]
        assert "partly updated" in updater.submission_refusal()

    def test_a_step_that_raises_after_the_dw_step_still_refuses_jobs(self):
        """A timeout on the diffusers archive, say: the dw step had landed."""

        def run():
            error = subprocess.TimeoutExpired(["pip"], 1)
            error.partial = True
            raise error

        updater = DwUpdater(run_fn=run, exit_fn=lambda code: None, delay=0)
        updater.start()
        updater.join()
        assert updater.status()["status"] == "failed"
        assert "partly updated" in updater.submission_refusal()

    def test_a_finished_update_refuses_jobs_until_the_restart(self):
        """No gap between pip finishing and the exit: a job let in there
        would hold the restart back and leave every later job refused."""
        asked = []

        def exit_fn(code):
            asked.append(updater.submission_refusal())

        updater = DwUpdater(run_fn=lambda: None, exit_fn=exit_fn, delay=0)
        updater.start()
        updater.join()
        assert asked and "dw is updating" in asked[0]

    def test_a_failure_before_anything_installed_lifts_the_refusal(self):
        failed = SimpleNamespace(returncode=2, stdout="", stderr="boom")
        updater = DwUpdater(run_fn=lambda: failed, exit_fn=lambda code: None, delay=0)
        updater.start()
        updater.join()
        assert updater.submission_refusal() is None

    def test_an_update_finished_under_a_running_job_refuses_new_jobs(self):
        codes, exit_fn = self.exits()
        updater = DwUpdater(
            run_fn=lambda: None, exit_fn=exit_fn, delay=0, is_busy=lambda: True
        )
        updater.start()
        updater.join()
        assert codes == []
        assert "restart dw-serve" in updater.submission_refusal()

    def test_a_running_update_refuses_jobs(self):
        release = threading.Event()
        updater = DwUpdater(run_fn=release.wait, exit_fn=lambda code: None, delay=0)
        updater.start()
        try:
            assert "dw is updating" in updater.submission_refusal()
        finally:
            release.set()
            updater.join()

    def test_an_exception_is_a_failure(self):
        codes, exit_fn = self.exits()

        def run():
            raise RuntimeError("no interpreter")

        updater = DwUpdater(run_fn=run, exit_fn=exit_fn, delay=0)
        updater.start()
        updater.join()
        assert updater.status()["error"] == "no interpreter" and codes == []

    def test_one_at_a_time(self):
        release = []
        updater = DwUpdater(
            run_fn=lambda: time.sleep(0.05) if not release else None,
            exit_fn=lambda code: None,
            delay=0,
        )
        updater.start()
        with pytest.raises(ValueError):
            updater.start()
        updater.join()

    def test_request_restart_records_the_code_and_raises_sigint(self, monkeypatch):
        raised = []
        monkeypatch.setattr(self_update.signal, "raise_signal", raised.append)
        monkeypatch.setitem(self_update._restart, "code", None)
        self_update.request_restart()
        assert raised == [self_update.signal.SIGINT]
        assert self_update.restart_requested() == 75


class TestHandOffRestart:
    """#2049: on Windows the exiting server starts the task again itself"""

    def test_a_managed_windows_server_starts_the_relauncher_for_itself(self):
        spawned = []
        assert self_update.hand_off_restart(
            True, platform="win32", spawn=lambda pid: spawned.append(pid) or True
        )
        assert spawned == [os.getpid()]

    @pytest.mark.parametrize(
        "managed, platform", [(True, "linux"), (True, "darwin"), (False, "win32")]
    )
    def test_elsewhere_the_service_manager_restarts_it(self, managed, platform):
        spawned = []
        assert not self_update.hand_off_restart(
            managed, platform=platform, spawn=spawned.append
        )
        assert spawned == []

    def test_a_relauncher_that_cannot_start_is_logged(self, caplog):
        assert not self_update.hand_off_restart(
            True, platform="win32", spawn=lambda pid: False
        )
        assert "schtasks /Run /TN dw-serve" in caplog.text
