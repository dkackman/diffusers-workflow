"""Codex CLI registration: the append-only TOML block (`dw/setup_codex.py`).

HOME is tmp_path and `CODEX_HOME` is unset unless a test sets it; every write
goes through the real `register` / `unregister`, and every result is re-read
with `tomllib`.
"""

import tomllib
from pathlib import Path

import pytest

from dw import setup_clients, setup_codex, setup_state


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("DW_INSTALL_ROOT", str(tmp_path / "root"))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)


@pytest.fixture
def manifest(tmp_path):
    return setup_state.Manifest.load(tmp_path / "manifest.json")


@pytest.fixture
def cfg(tmp_path):
    (tmp_path / ".codex").mkdir()
    return tmp_path / ".codex" / "config.toml"


def _dw_mcp():
    return str(setup_state.beside_python("dw-mcp"))


_EXISTING = (
    "# my codex config\n"
    'model = "o4"  # trailing comment\n'
    "\n"
    "[mcp_servers.other]\n"
    "command = 'other'\n"
    'args = ["--x"]\n'
    "\n"
    "[mcp_servers.other.env]\n"
    "KEY = 'v'\n"
)


def test_block_is_appended_after_every_existing_byte(cfg, manifest):
    cfg.write_text(_EXISTING)
    original = cfg.read_bytes()
    msg = setup_codex.register(manifest, "darwin")
    assert msg == f"registered dw in Codex CLI ({cfg})"
    after = cfg.read_bytes()
    assert after.startswith(original)
    assert after[len(original) :].decode() == (
        f"\n# added by dw setup\n[mcp_servers.dw]\ncommand = '{_dw_mcp()}'\nargs = []\n"
    )
    data = tomllib.loads(after.decode())
    assert data["mcp_servers"]["dw"] == {"command": _dw_mcp(), "args": []}
    assert data["mcp_servers"]["other"]["env"] == {"KEY": "v"}
    assert data["model"] == "o4"
    # the first write keeps the original as a backup
    assert (cfg.parent / "config.toml.dw-backup").read_bytes() == original
    assert setup_codex.state(manifest, "darwin") == "registered"


def test_rerun_adds_no_second_block(cfg, manifest):
    cfg.write_text(_EXISTING)
    setup_codex.register(manifest, "darwin")
    once = cfg.read_bytes()
    msg = setup_codex.register(manifest, "darwin")
    assert msg == f"dw is already registered in Codex CLI ({cfg})"
    assert cfg.read_bytes() == once
    assert once.decode().count("[mcp_servers.dw]") == 1


def test_codex_home_is_the_file_written(tmp_path, monkeypatch, manifest):
    codex_home = tmp_path / "elsewhere"
    codex_home.mkdir()
    (tmp_path / ".codex").mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    setup_codex.register(manifest, "darwin")
    assert "mcp_servers" in tomllib.loads((codex_home / "config.toml").read_text())
    assert not (tmp_path / ".codex" / "config.toml").exists()


def test_hand_written_dw_block_is_reported_and_left(cfg, manifest):
    mine = "[mcp_servers.dw]\ncommand = '/opt/my-dw-mcp'\nargs = ['--mine']\n"
    cfg.write_text(mine)
    msg = setup_codex.register(manifest, "darwin")
    assert "already has a dw entry" in msg and "left as it is" in msg
    assert cfg.read_text() == mine
    assert setup_codex.state(manifest, "darwin") == "foreign"
    assert list(manifest.entries("codex")) == []
    assert not (cfg.parent / "config.toml.dw-backup").exists()


def test_inline_table_mcp_servers_is_refused_untouched(cfg, manifest):
    inline = "mcp_servers = { other = { command = 'o' } }\n"
    cfg.write_text(inline)
    with pytest.raises(setup_state.SetupError) as e:
        setup_codex.register(manifest, "darwin")
    assert "add this entry by hand" in str(e.value)
    assert "[mcp_servers.dw]" in str(e.value)
    assert cfg.read_text() == inline
    assert list(manifest.entries("codex")) == []


def test_unparseable_file_is_refused_untouched(cfg, manifest):
    broken = "model = = 'x'\n"
    cfg.write_text(broken)
    with pytest.raises(setup_state.SetupError) as e:
        setup_codex.register(manifest, "darwin")
    assert "does not parse as TOML" in str(e.value)
    assert "add this entry by hand" in str(e.value)
    assert cfg.read_text() == broken
    assert setup_codex.state(manifest, "darwin") == "unparseable"


@pytest.mark.parametrize(
    "command",
    [
        r"C:\Users\Don Kackman\dw\venv\Scripts\dw-mcp.exe",
        r"\\server\share\venv\Scripts\dw-mcp.exe",
        "/home/o'brien/venv/bin/dw-mcp",
    ],
)
def test_path_round_trips_through_tomllib(cfg, manifest, monkeypatch, command):
    monkeypatch.setattr(setup_codex, "beside_python", lambda name: Path(command))
    cfg.write_text(_EXISTING)
    setup_codex.register(manifest, "win32")
    data = tomllib.loads(cfg.read_text())
    assert data["mcp_servers"]["dw"] == {"command": command, "args": []}


def test_uninstall_restores_the_original_bytes(cfg, manifest):
    cfg.write_bytes(_EXISTING.encode())
    original = cfg.read_bytes()
    setup_codex.register(manifest, "darwin")
    msg = setup_codex.unregister(manifest, "darwin")
    assert msg == f"removed dw from Codex CLI ({cfg})"
    assert cfg.read_bytes() == original
    assert list(manifest.entries("codex")) == []
    assert setup_codex.state(manifest, "darwin") == "not registered"


def test_uninstall_keeps_crlf_and_no_trailing_newline(cfg, manifest):
    original = b"model = 'o4'\r\n[mcp_servers.other]\r\ncommand = 'o'"
    cfg.write_bytes(original)
    setup_codex.register(manifest, "darwin")
    assert tomllib.loads(cfg.read_text())["mcp_servers"]["dw"]["args"] == []
    setup_codex.unregister(manifest, "darwin")
    assert cfg.read_bytes() == original


def test_uninstall_deletes_a_file_setup_created(cfg, manifest):
    setup_codex.register(manifest, "darwin")
    assert cfg.exists()
    setup_codex.unregister(manifest, "darwin")
    assert not cfg.exists()
    assert cfg.parent.is_dir()


def test_uninstall_after_an_edit_leaves_the_block(cfg, manifest):
    cfg.write_text(_EXISTING)
    setup_codex.register(manifest, "darwin")
    edited = cfg.read_text().replace("args = []", "args = ['--verbose']")
    cfg.write_text(edited)
    assert setup_codex.state(manifest, "darwin") == "foreign"
    msg = setup_codex.unregister(manifest, "darwin")
    assert msg == (
        f"the dw entry in Codex CLI ({cfg}) was changed since setup; left as it is"
    )
    assert cfg.read_text() == edited
    assert list(manifest.entries("codex")) == []


def test_no_codex_dir_creates_nothing(tmp_path, manifest):
    assert (
        setup_codex.register(manifest, "darwin")
        == "Codex CLI is not installed; skipped"
    )
    assert not (tmp_path / ".codex").exists()
    assert setup_codex.state(manifest, "darwin") == "not installed"
    assert not setup_clients.CLIENTS["codex"].present("darwin")


def test_a_new_dw_mcp_path_replaces_setups_own_block(cfg, manifest, monkeypatch):
    cfg.write_text(_EXISTING)
    original = cfg.read_bytes()
    setup_codex.register(manifest, "darwin")
    monkeypatch.setattr(setup_codex, "beside_python", lambda name: Path("/new/dw-mcp"))
    assert setup_codex.register(manifest, "darwin").startswith("registered dw")
    text = cfg.read_text()
    assert text.count("[mcp_servers.dw]") == 1
    assert tomllib.loads(text)["mcp_servers"]["dw"]["command"] == "/new/dw-mcp"
    setup_codex.unregister(manifest, "darwin")
    assert cfg.read_bytes() == original


def test_codex_is_a_client_row(cfg, manifest):
    assert setup_clients.parse_clients("codex,cursor") == ("codex", "cursor")
    chosen = setup_clients.chosen_clients("detected", manifest, "darwin")
    assert [c.name for c in chosen] == ["codex"]
    setup_clients.CLIENTS["codex"].register(manifest, "darwin")
    recorded = setup_clients.chosen_clients("recorded", manifest, "darwin")
    assert [c.name for c in recorded] == ["codex"]


@pytest.mark.parametrize(
    "extra", ["startup_timeout_sec = 30\n", "[mcp_servers.dw.env]\nTOKEN = 'x'\n"]
)
def test_user_addition_to_the_block_is_foreign_and_survives_uninstall(
    cfg, manifest, extra
):
    cfg.write_text(_EXISTING)
    setup_codex.register(manifest, "darwin")
    edited = cfg.read_text() + extra
    cfg.write_text(edited)
    assert setup_codex.state(manifest, "darwin") == "foreign"
    msg = setup_codex.unregister(manifest, "darwin")
    assert "changed since setup; left as it is" in msg
    assert cfg.read_bytes() == edited.encode()


def test_backup_of_a_private_file_is_private(cfg, manifest):
    cfg.write_text(_EXISTING)
    cfg.chmod(0o600)
    setup_codex.register(manifest, "darwin")
    backup = cfg.with_name("config.toml.dw-backup")
    assert backup.stat().st_mode & 0o777 == 0o600


def test_uninstall_through_a_later_symlink_keeps_the_link(tmp_path, cfg, manifest):
    cfg.write_text(_EXISTING)
    setup_codex.register(manifest, "darwin")
    dotfiles = tmp_path / "dotfiles"
    dotfiles.mkdir()
    real = dotfiles / "config.toml"
    cfg.rename(real)
    cfg.symlink_to(real)
    setup_codex.unregister(manifest, "darwin")
    assert cfg.is_symlink()
    assert real.read_text() == _EXISTING


@pytest.mark.parametrize("first", ["elsewhere", "default"])
def test_a_changed_home_orphans_nothing(cfg, tmp_path, manifest, monkeypatch, first):
    other = tmp_path / "h"
    other.mkdir()
    homes = [str(other), None] if first == "elsewhere" else [None, str(other)]
    for home in homes:
        if home:
            monkeypatch.setenv("CODEX_HOME", home)
        else:
            monkeypatch.delenv("CODEX_HOME", raising=False)
        msg = setup_codex.register(manifest, "darwin")
        assert setup_codex.state(manifest, "darwin") == "registered"
    assert "also recorded in" in msg
    assert len(manifest.entries("codex")) == 2
    setup_codex.unregister(manifest, "darwin")
    assert not cfg.exists() and not (other / "config.toml").exists()
    assert manifest.entries("codex") == []
