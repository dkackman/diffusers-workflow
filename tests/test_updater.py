"""Unit tests for the diffusers updater's pip command construction and
release-floor lookup. The HTTP-facing lifecycle (start/status, busy/refused
states) is covered in tests/test_server.py::TestDiffusersUpdate; these tests
stay below the FastAPI layer and never spawn a real pip subprocess."""

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from dw.server import updater
from dw.server.updater import (
    DIFFUSERS_GIT_URL,
    PYPI_PACKAGE,
    build_pip_commands,
    release_floor,
)
from dw.server.updater import git_usable as real_git_usable


class TestBuildPipCommands:
    def test_default_tracks_git_head(self):
        commands = build_pip_commands()
        assert commands == [
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--force-reinstall",
                "--no-deps",
                DIFFUSERS_GIT_URL,
            ],
            [sys.executable, "-m", "pip", "install", PYPI_PACKAGE],
        ]

    def test_commit_pins_the_git_install(self):
        commands = build_pip_commands(commit="abc1234")
        assert commands[0][-1] == f"{DIFFUSERS_GIT_URL}@abc1234"

    def test_a_git_install_replaces_an_install_of_the_same_version(self):
        """diffusers main keeps one dev version string for a whole release
        cycle, so `--upgrade` saw the newer commit as already satisfied and
        left the old one installed while reporting success (#663). The git
        install is forced, and without its dependencies - forcing those
        would reinstall torch."""
        for commands in (build_pip_commands(), build_pip_commands(commit="abc1234")):
            install = commands[0]
            assert "--force-reinstall" in install
            assert "--no-deps" in install
            assert "--upgrade" not in install

    def test_a_git_install_then_fills_in_new_dependencies(self):
        """The forced install skipped dependencies; a plain install of the
        package name (no URL, so no second clone, and no --upgrade, so the
        git build stays) adds whatever the new commit requires."""
        follow_up = build_pip_commands()[1]
        assert follow_up == [sys.executable, "-m", "pip", "install", PYPI_PACKAGE]

    def test_revert_installs_the_pinned_release_without_git(self):
        commands = build_pip_commands(revert=True)
        assert len(commands) == 1
        args = commands[0]
        assert args[:4] == [sys.executable, "-m", "pip", "install"]
        target = args[4]
        assert target.startswith(f"{PYPI_PACKAGE}==")
        assert "git+" not in target
        assert target == f"{PYPI_PACKAGE}=={release_floor()}"

    def test_revert_ignores_commit(self):
        """revert wins if both were somehow passed through - the route
        itself rejects this combination before start() is ever called, but
        build_pip_commands stays defensively unambiguous."""
        commands = build_pip_commands(commit="abc1234", revert=True)
        assert len(commands) == 1
        assert "git+" not in commands[0][-1]
        assert commands[0][-1] == f"{PYPI_PACKAGE}=={release_floor()}"

    def test_python_names_the_interpreter(self):
        """The container entrypoint installs into its overlay venv, not the
        interpreter it runs under."""
        for commands in (
            build_pip_commands(python="/data/env/venv/bin/python"),
            build_pip_commands(revert=True, python="/data/env/venv/bin/python"),
        ):
            assert all(c[0] == "/data/env/venv/bin/python" for c in commands)


class TestReleaseFloor:
    def test_matches_the_pin_in_pyproject_toml(self):
        import re
        from pathlib import Path

        from packaging.requirements import Requirement
        from packaging.version import Version

        from dw.server.updater import _RELEASE_FLOOR_PATTERN, FALLBACK_RELEASE_FLOOR

        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        text = pyproject.read_text()
        match = re.search(r'"(diffusers>=[^"]+)"', text)
        assert match, "pyproject.toml should pin a diffusers floor"
        specifier = Requirement(match.group(1)).specifier
        (floor,) = specifier
        # The release itself, which `pip install diffusers==<floor>` can find
        release = Version(floor.version).base_version
        assert FALLBACK_RELEASE_FLOOR == release
        # Read from the file, not the fallback that a failed match would give
        assert _RELEASE_FLOOR_PATTERN.search(text).group(1) == release
        assert release_floor() == release
        # The floor admits that release and the git HEAD that led up to it, so
        # an install never swaps a host's git build for the release
        assert specifier.contains(release_floor())
        assert specifier.contains(f"{release_floor()}.dev0", prereleases=True)

    @pytest.mark.parametrize(
        "requirement, installed, expected",
        [
            ("diffusers>=0.44.0.dev0", "0.44.0", None),
            ("diffusers>=0.44.0.dev0", "0.45.0.dev0", None),
            ("diffusers>=0.44.0.dev0", "0.45.0", "diffusers>=0.45.0.dev0"),
            ("safetensors>=0.8.0", "0.9.0", "safetensors>=0.9.0"),
            ("safetensors>=0.8.0", "0.8.0", None),
        ],
    )
    def test_refreshing_the_floors_keeps_a_dev_floor_a_dev_floor(
        self, monkeypatch, requirement, installed, expected
    ):
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "scripts/refresh_dep_floors.py"
        spec = importlib.util.spec_from_file_location("refresh_dep_floors", path)
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        monkeypatch.setattr(script, "version", lambda name: installed)
        assert script.refreshed(requirement) == expected

    def test_transformers_requirement_refuses_5170(self):
        """5.17.0 broke every generate_speech call (#232). Whether it is kept
        out by an exclusion or by a floor past it, the requirement must not
        admit it."""
        import re
        from pathlib import Path

        from packaging.requirements import Requirement

        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        text = pyproject.read_text()
        match = re.search(r'"(transformers[<>=!,.0-9 ]+)"', text)
        assert match, "pyproject.toml should declare transformers"
        specifier = Requirement(match.group(1)).specifier
        assert "5.17.0" not in specifier, (
            "pyproject.toml must not admit the broken 5.17.0 release (#232)"
        )

    def test_falls_back_when_pyproject_is_unreadable(self, monkeypatch):
        from dw.server import updater as updater_module

        monkeypatch.setattr(
            updater_module,
            "_PYPROJECT_PATH",
            updater_module._PYPROJECT_PATH.parent / "does-not-exist.toml",
        )
        assert release_floor() == updater_module.FALLBACK_RELEASE_FLOOR


class TestDiffusersUpdaterRunFn:
    """The default _run_fn sanitizes and runs the built commands in order -
    verified here with subprocess.run mocked out, never actually invoked."""

    def _fake_run(self, monkeypatch, returncodes=None):
        from types import SimpleNamespace

        calls = []
        codes = list(returncodes or [])

        def fake_run(args, **kwargs):
            calls.append((args, kwargs))
            code = codes.pop(0) if codes else 0
            return SimpleNamespace(
                returncode=code, stdout=f"out{len(calls)}", stderr=f"err{len(calls)}"
            )

        monkeypatch.setattr("dw.server.updater.subprocess.run", fake_run)
        return calls

    def test_run_pip_invokes_subprocess_with_built_commands(self, monkeypatch):
        from dw.server.updater import DiffusersUpdater

        calls = self._fake_run(monkeypatch)

        result = DiffusersUpdater._run_pip(commit="deadbee")
        assert result.returncode == 0
        assert [args for args, _ in calls] == build_pip_commands(commit="deadbee")
        for _, kwargs in calls:
            # shell=True is never passed - subprocess.run defaults to
            # shell=False, and the call here never overrides it
            assert kwargs.get("shell", False) is False
            assert kwargs["capture_output"] is True
            assert kwargs["text"] is True

    def test_run_pip_keeps_every_command_output(self, monkeypatch):
        from dw.server.updater import DiffusersUpdater

        self._fake_run(monkeypatch)

        result = DiffusersUpdater._run_pip()
        assert "out1" in result.stdout and "out2" in result.stdout
        assert "err1" in result.stderr and "err2" in result.stderr

    def test_a_failed_git_install_stops_before_the_dependency_pass(self, monkeypatch):
        from dw.server.updater import DiffusersUpdater

        calls = self._fake_run(monkeypatch, returncodes=[1])

        result = DiffusersUpdater._run_pip()
        assert result.returncode == 1
        assert len(calls) == 1

    def test_run_pip_revert_invokes_subprocess_with_release_pin(self, monkeypatch):
        from dw.server.updater import DiffusersUpdater

        calls = self._fake_run(monkeypatch)

        DiffusersUpdater._run_pip(revert=True)
        assert len(calls) == 1
        assert calls[0][0][-1] == f"{PYPI_PACKAGE}=={release_floor()}"
        assert "git+" not in calls[0][0][-1]


class TestWithoutGit:
    def test_without_git_head_installs_the_main_archive(self):
        cmds = updater.build_pip_commands(git=False, commit="a" * 40)
        assert (
            cmds[0][-1]
            == f"https://github.com/huggingface/diffusers/archive/{'a' * 40}.zip"
        )

    def test_without_git_head_resolves_main(self, monkeypatch):
        monkeypatch.setattr(updater, "main_commit", lambda fetch=None: "c" * 40)
        assert updater.build_pip_commands(git=False)[0][-1].endswith(f"{'c' * 40}.zip")

    def test_without_git_a_short_commit_is_refused(self):
        with pytest.raises(ValueError):
            updater.build_pip_commands(git=False, commit="abc1234")

    def test_with_git_the_target_is_unchanged(self):
        assert updater.build_pip_commands(git=True)[0][-1] == updater.DIFFUSERS_GIT_URL

    def test_main_commit_reads_the_sha(self):
        seen = {}

        def fetch(url, timeout):
            seen["url"] = url
            return {"sha": "d" * 40}

        assert updater.main_commit(fetch=fetch) == "d" * 40
        assert seen["url"].startswith("https://api.github.com/")

    def test_main_commit_failure_is_a_runtime_error(self):
        def fetch(url, timeout):
            raise OSError("offline")

        with pytest.raises(RuntimeError, match="offline"):
            updater.main_commit(fetch=fetch)

    def test_main_commit_rejects_a_malformed_sha(self):
        with pytest.raises(RuntimeError):
            updater.main_commit(fetch=lambda url, timeout: {"sha": "zz"})

    def test_the_commit_is_read_from_an_archive_install(self, monkeypatch):
        url = f"https://github.com/huggingface/diffusers/archive/{'b' * 40}.zip"
        fake = SimpleNamespace(
            version="0.1",
            read_text=lambda name: json.dumps({"url": url, "archive_info": {}}),
        )
        monkeypatch.setattr("importlib.metadata.distribution", lambda name: fake)
        assert updater.diffusers_install_info()["commit"] == "b" * 40


class TestGitUsable:
    """The real probe (conftest pins `updater.git_usable` to True for the rest)."""

    @staticmethod
    def probe(monkeypatch, which, results):
        ran = []

        def fake_run(args, **kwargs):
            ran.append(list(args))
            return SimpleNamespace(returncode=results.get(args[0], 0))

        monkeypatch.setattr(updater.shutil, "which", lambda name: which)
        monkeypatch.setattr(updater.subprocess, "run", fake_run)
        return ran

    def test_an_installed_copy_always_uses_the_archive(self, tmp_path, monkeypatch):
        (tmp_path / "install-root").mkdir(exist_ok=True)
        (tmp_path / "install-root" / "install.json").write_text("{}")
        ran = self.probe(monkeypatch, "/opt/homebrew/bin/git", {})
        assert real_git_usable(platform="darwin") is False and ran == []

    def test_no_git_on_path(self, monkeypatch):
        self.probe(monkeypatch, None, {})
        assert real_git_usable(platform="linux") is False

    def test_a_working_git_counts(self, monkeypatch):
        ran = self.probe(monkeypatch, "/usr/bin/git", {})
        assert real_git_usable(platform="linux") is True
        assert ran == [["/usr/bin/git", "--version"]]

    def test_a_failing_git_does_not_count(self, monkeypatch):
        self.probe(monkeypatch, "/usr/bin/git", {"/usr/bin/git": 1})
        assert real_git_usable(platform="linux") is False

    def test_the_macos_stub_is_not_run_without_the_command_line_tools(
        self, monkeypatch
    ):
        ran = self.probe(monkeypatch, "/usr/bin/git", {"xcode-select": 2})
        assert real_git_usable(platform="darwin") is False
        assert ran == [["xcode-select", "-p"]]

    def test_the_macos_stub_counts_with_the_command_line_tools(self, monkeypatch):
        ran = self.probe(monkeypatch, "/usr/bin/git", {})
        assert real_git_usable(platform="darwin") is True
        assert ran == [["xcode-select", "-p"], ["/usr/bin/git", "--version"]]

    def test_build_pip_commands_without_usable_git_uses_the_archive(self, monkeypatch):
        monkeypatch.setattr(updater, "git_usable", lambda platform=None: False)
        monkeypatch.setattr(updater, "main_commit", lambda fetch=None: "e" * 40)
        assert build_pip_commands()[0][-1].endswith(f"{'e' * 40}.zip")


class TestRunCommands:
    def test_stops_at_the_first_failure_and_keeps_every_output(self, monkeypatch):
        calls = []

        def fake_run(args, **kwargs):
            calls.append(args)
            assert kwargs.get("shell", False) is False
            return SimpleNamespace(
                returncode=len(calls) - 1, stdout=f"o{len(calls)}", stderr="e"
            )

        monkeypatch.setattr(updater.subprocess, "run", fake_run)
        result = updater.run_commands([["a"], ["b"], ["c"]])
        assert calls == [["a"], ["b"]] and result.returncode == 1
        assert result.stdout == "o1\no2"

    def test_no_commands_succeed(self):
        assert updater.run_commands([]).returncode == 0


def test_run_commands_says_how_many_finished_before_one_raised(monkeypatch):
    """A caller that must know whether an earlier step landed (dw's own
    update) reads `ran` off the error."""
    from dw.server import updater

    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if len(calls) == 2:
            raise subprocess.TimeoutExpired(command, 1)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(updater.subprocess, "run", run)
    with pytest.raises(subprocess.TimeoutExpired) as raised:
        updater.run_commands([["a"], ["b"], ["c"]])
    assert raised.value.ran == 1
