"""Hermes Agent registration: the text-edited YAML entry (`dw/setup_hermes.py`).

HOME is tmp_path; every write goes through the real `register` / `unregister`,
and every result is re-read with PyYAML.
"""

import time
from pathlib import Path

import pytest
import yaml

from dw import setup_clients, setup_hermes, setup_state


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)


@pytest.fixture
def manifest(tmp_path):
    return setup_state.Manifest.load(tmp_path / "manifest.json")


@pytest.fixture
def cfg(tmp_path):
    (tmp_path / ".hermes").mkdir()
    return tmp_path / ".hermes" / "config.yaml"


def _dw():
    return {"command": str(setup_state.beside_python("dw-mcp")), "args": []}


_NO_SERVERS = "# mine\nmodel: x  # why\nskills:\n  creation_nudge_interval: 15\n"
_SERVERS = (
    "model: x\n"
    "mcp_servers:  # my servers\n"
    "    # the first\n"
    "    other:\n"
    "        command: o\n"
    "\n"
    "tail: 1  # last\n"
)


@pytest.mark.parametrize(
    "text",
    [
        _NO_SERVERS,
        _SERVERS,
        "model: x",  # no final newline
        "model: x\nmcp_servers:\n",
        "mcp_servers:\n  a:\n    command: a\n",
        "",
        "mcp_servers: {}\n",
        "a: 1\nmcp_servers: { }  # none yet\nb: 2\n",
        "mcp_servers: ~\n",
        "mcp_servers: null",
        "mcp_servers:",
        "model: x\r\nmcp_servers:\r\n\r\n  a:\r\n    command: a\r\n",
        "model: x\r\n",
        "mcp_servers: {}\r\n",
        "\ufeffmcp_servers:\n  a:\n    command: a\n",
        "\ufeffmodel: x\n",
    ],
)
def test_round_trip_adds_only_dw_and_restores_the_bytes(cfg, manifest, text):
    cfg.write_bytes(text.encode())
    before = yaml.safe_load(text) or {}
    assert "registered dw in Hermes Agent" in setup_hermes.register(manifest)
    written = cfg.read_bytes().decode()
    if "\r\n" in text:
        assert "\n" not in written.replace("\r\n", "")
    after = yaml.safe_load(written)
    assert after["mcp_servers"].pop("dw") == _dw()
    assert after["mcp_servers"] == (before.get("mcp_servers") or {})
    assert {k: v for k, v in after.items() if k != "mcp_servers"} == {
        k: v for k, v in before.items() if k != "mcp_servers"
    }
    assert setup_hermes.state(manifest) == "registered"
    once = cfg.read_bytes()
    assert "already registered" in setup_hermes.register(manifest)
    assert cfg.read_bytes() == once
    assert "removed dw" in setup_hermes.unregister(manifest)
    assert cfg.read_bytes().decode() == text
    assert manifest.entries("hermes") == []


def test_comments_survive_and_the_original_is_backed_up(cfg, manifest):
    cfg.write_text(_SERVERS)
    setup_hermes.register(manifest)
    for comment in ("# my servers", "# the first", "# last"):
        assert comment in cfg.read_text()
    assert cfg.with_name("config.yaml.dw-backup").read_text() == _SERVERS


def test_a_file_setup_created_is_deleted_again(cfg, manifest):
    setup_hermes.register(manifest)
    assert cfg.exists()
    setup_hermes.unregister(manifest)
    assert not cfg.exists()


@pytest.mark.parametrize(
    "text",
    ["mcp_servers: {a: {command: a}}\n", "a: [\n", "- a\n"],
)
def test_what_cannot_be_edited_safely_is_refused_untouched(cfg, manifest, text):
    cfg.write_text(text)
    with pytest.raises(setup_state.SetupError, match="add this entry by hand"):
        setup_hermes.register(manifest)
    assert cfg.read_text() == text
    assert manifest.entries("hermes") == []


def test_a_hand_written_entry_is_left(cfg, manifest):
    mine = "mcp_servers:\n  dw:\n    command: mine\n"
    cfg.write_text(mine)
    assert "left as it is" in setup_hermes.register(manifest)
    assert cfg.read_text() == mine
    assert setup_hermes.state(manifest) == "foreign"


def test_an_edited_entry_is_the_persons(cfg, manifest):
    setup_hermes.register(manifest)
    cfg.write_text(cfg.read_text().replace("args: []", "args: [--url, x]"))
    edited = cfg.read_text()
    assert setup_hermes.state(manifest) == "foreign"
    assert "changed since setup" in setup_hermes.unregister(manifest)
    assert cfg.read_text() == edited


def test_a_reformatted_file_is_registered_but_not_cut(cfg, manifest):
    cfg.write_text(_SERVERS)
    setup_hermes.register(manifest)
    cfg.write_text(yaml.safe_dump(yaml.safe_load(cfg.read_text())))
    text = cfg.read_text()
    assert setup_hermes.state(manifest) == "registered"
    assert "hermes mcp remove dw" in setup_hermes.unregister(manifest)
    assert cfg.read_text() == text


@pytest.mark.parametrize(
    "text", ["model:\n  name: x\n", "model:\n  name: x\nmcp_servers: {}\n", ""]
)
def test_a_server_added_under_setups_own_key_stays_when_dw_goes(cfg, manifest, text):
    cfg.write_text(text)
    setup_hermes.register(manifest)
    cfg.write_text(cfg.read_text() + "  other:\n    command: o\n")
    assert "removed dw" in setup_hermes.unregister(manifest)
    # cutting the whole block would hang `other` under `model`
    after = yaml.safe_load(cfg.read_text())
    assert after["mcp_servers"] == {"other": {"command": "o"}}
    assert after.get("model") == (yaml.safe_load(text) or {}).get("model")


def test_a_rewritten_file_after_a_move_says_how_to_finish(cfg, manifest, monkeypatch):
    cfg.write_text(_SERVERS)
    monkeypatch.setattr(setup_hermes, "beside_python", lambda n: Path("/old/dw-mcp"))
    setup_hermes.register(manifest)
    cfg.write_text(yaml.safe_dump(yaml.safe_load(cfg.read_text())))
    monkeypatch.setattr(setup_hermes, "beside_python", lambda n: Path("/new/dw-mcp"))
    with pytest.raises(setup_state.SetupError, match="hermes mcp remove dw"):
        setup_hermes.register(manifest)


@pytest.mark.parametrize("first", ["elsewhere", "default"])
def test_a_changed_home_orphans_nothing(cfg, tmp_path, manifest, monkeypatch, first):
    other = tmp_path / "h"
    other.mkdir()
    homes = [str(other), None] if first == "elsewhere" else [None, str(other)]
    for home in homes:
        if home:
            monkeypatch.setenv("HERMES_HOME", home)
        else:
            monkeypatch.delenv("HERMES_HOME", raising=False)
        msg = setup_hermes.register(manifest)
        assert setup_hermes.state(manifest) == "registered"
    assert "also recorded in" in msg
    assert len(manifest.entries("hermes")) == 2
    setup_hermes.unregister(manifest)
    assert not cfg.exists() and not (other / "config.yaml").exists()
    assert manifest.entries("hermes") == []


def test_a_moved_dw_mcp_replaces_setups_entry(cfg, manifest, monkeypatch):
    cfg.write_text(_SERVERS)
    monkeypatch.setattr(setup_hermes, "beside_python", lambda n: Path("/o'ld/dw-mcp"))
    setup_hermes.register(manifest)
    assert yaml.safe_load(cfg.read_text())["mcp_servers"]["dw"]["command"] == (
        "/o'ld/dw-mcp"
    )
    monkeypatch.setattr(setup_hermes, "beside_python", lambda n: Path("/new/dw-mcp"))
    setup_hermes.register(manifest)
    servers = yaml.safe_load(cfg.read_text())["mcp_servers"]
    assert servers["dw"]["command"] == "/new/dw-mcp"
    assert set(servers) == {"dw", "other"}
    setup_hermes.unregister(manifest)
    assert cfg.read_text() == _SERVERS


def test_hermes_home_and_windows(tmp_path, monkeypatch, manifest):
    client = setup_clients.CLIENTS["hermes"]
    assert not client.present("darwin")
    (tmp_path / "h").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "h"))
    assert client.present("linux") and not client.present("win32")
    assert client.state(manifest, "win32") == "unsupported"
    assert "skipped" in client.register(manifest, "win32")
    client.register(manifest, "linux")
    assert (tmp_path / "h" / "config.yaml").exists()


@pytest.mark.parametrize(
    "text, reads",
    [
        ("", False),
        ("skills:\n  external_dirs: []\n", False),
        ("skills:\n  external_dirs:\n    - ~/.agents/skills\n", True),
        ("skills:\n  external_dirs: $HOME/.agents/skills\n", True),
    ],
)
def test_reads_skills_from(cfg, tmp_path, text, reads):
    cfg.write_text(text)
    directory = tmp_path / ".agents" / "skills"
    assert setup_hermes.reads_skills_from(directory) is reads


def test_comment_lines_with_windows_endings_stay_fast():
    """CodeQL #95: the time doubled with each comment line, 2 s at 22 of them."""
    started = time.perf_counter()
    assert setup_hermes._CHILD.match("#\r\n" * 25 + "x") is None
    assert time.perf_counter() - started < 1
    child = setup_hermes._CHILD.match("  # one\r\n\r\n# two\r\n    a:\r\n")
    assert child[1] == "    "
