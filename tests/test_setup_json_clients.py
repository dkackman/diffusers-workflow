"""Cursor and Gemini CLI registration (the `JsonClient` table); HOME is tmp_path."""

import json
from pathlib import Path

import pytest

from dw import setup_clients, setup_state

CURSOR = setup_clients.CLIENTS["cursor"]
GEMINI = setup_clients.CLIENTS["gemini"]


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
def cursor_cfg(tmp_path):
    (tmp_path / ".cursor").mkdir()
    return tmp_path / ".cursor" / "mcp.json"


@pytest.fixture
def gemini_cfg(tmp_path):
    (tmp_path / ".gemini").mkdir()
    return tmp_path / ".gemini" / "settings.json"


def _dw_mcp():
    return str(setup_clients.beside_python("dw-mcp"))


def test_cursor_merge_keeps_other_servers_and_backs_up(cursor_cfg, manifest):
    other = {"command": "other", "args": ["x"]}
    cursor_cfg.write_text(json.dumps({"mcpServers": {"other": other}, "keep": 1}))
    original = cursor_cfg.read_bytes()
    msg = setup_clients.register_json_client(CURSOR, manifest, "darwin")
    assert msg == f"registered dw in Cursor ({cursor_cfg})"
    data = json.loads(cursor_cfg.read_text())
    assert data["keep"] == 1
    assert data["mcpServers"]["other"] == other
    assert data["mcpServers"]["dw"] == {
        "type": "stdio",
        "command": _dw_mcp(),
        "args": [],
    }
    assert Path(data["mcpServers"]["dw"]["command"]).is_absolute()
    backup = cursor_cfg.with_name("mcp.json.dw-backup")
    assert backup.read_bytes() == original
    assert manifest.entries("cursor")[0]["detail"]["command"] == _dw_mcp()


def test_gemini_settings_file_is_created(gemini_cfg, manifest):
    msg = setup_clients.register_json_client(GEMINI, manifest, "linux")
    assert msg == f"registered dw in Gemini CLI ({gemini_cfg})"
    data = json.loads(gemini_cfg.read_text())
    assert data == {"mcpServers": {"dw": {"command": _dw_mcp(), "args": []}}}
    assert not gemini_cfg.with_name("settings.json.dw-backup").exists()


def test_rerun_adds_no_duplicate_and_leaves_the_file(cursor_cfg, gemini_cfg, manifest):
    gemini_cfg.write_text(json.dumps({"theme": "dark"}))
    for spec in (CURSOR, GEMINI):
        setup_clients.register_json_client(spec, manifest, "darwin")
    before = {p: p.read_bytes() for p in (cursor_cfg, gemini_cfg)}
    for spec, path in ((CURSOR, cursor_cfg), (GEMINI, gemini_cfg)):
        msg = setup_clients.register_json_client(spec, manifest, "darwin")
        assert msg == f"dw is already registered in {spec.label} ({path})"
    assert {p: p.read_bytes() for p in before} == before
    assert len(manifest.entries("cursor")) == 1
    assert len(manifest.entries("gemini")) == 1


def test_foreign_dw_entry_is_left_alone(cursor_cfg, manifest):
    cursor_cfg.write_text(json.dumps({"mcpServers": {"dw": {"command": "mine"}}}))
    original = cursor_cfg.read_bytes()
    msg = setup_clients.register_json_client(CURSOR, manifest, "darwin")
    assert "already has a dw entry" in msg and "left as it is" in msg
    assert cursor_cfg.read_bytes() == original
    assert manifest.entries("cursor") == []
    assert setup_clients.client_state(CURSOR, manifest, "darwin") == "foreign"


def test_jsonc_is_refused_untouched_with_the_snippet(cursor_cfg, manifest):
    cursor_cfg.write_text('{\n  // mine\n  "mcpServers": {}\n}\n')
    original = cursor_cfg.read_bytes()
    with pytest.raises(setup_state.SetupError) as e:
        setup_clients.register_json_client(CURSOR, manifest, "darwin")
    assert "add this entry by hand" in str(e.value)
    assert '"mcpServers"' in str(e.value) and _dw_mcp() in str(e.value)
    assert cursor_cfg.read_bytes() == original
    assert not cursor_cfg.with_name("mcp.json.dw-backup").exists()
    assert manifest.entries("cursor") == []
    assert setup_clients.client_state(CURSOR, manifest, "darwin") == "unparseable"


@pytest.mark.parametrize(
    "content",
    [b"\xff\xfe not utf-8", b"[1, 2]", b'{"a": 1,}'],
    ids=["bytes", "list", "trailing-comma"],
)
def test_one_parse_decision_for_merge_snippet_and_status(cursor_cfg, manifest, content):
    """`setup_state.read_json_object` owns "does this config parse": the merge, the
    snippet refusal and `--status` agree on every file it refuses."""
    cursor_cfg.write_bytes(content)
    with pytest.raises(setup_state.UnparseableConfig):
        setup_state.read_json_object(cursor_cfg, "config file")
    with pytest.raises(setup_state.SetupError):
        setup_state.merge_json_file(cursor_cfg, lambda d: {**d, "x": 1})
    with pytest.raises(setup_state.SetupError, match="add this entry by hand"):
        setup_clients.register_json_client(CURSOR, manifest, "darwin")
    assert cursor_cfg.read_bytes() == content
    assert setup_clients.client_state(CURSOR, manifest, "darwin") == "unparseable"


def test_uninstall_removes_exactly_setups_entry(cursor_cfg, manifest):
    other = {"command": "other", "args": []}
    cursor_cfg.write_text(json.dumps({"mcpServers": {"other": other}}))
    setup_clients.register_json_client(CURSOR, manifest, "darwin")
    msg = setup_clients.unregister_json_client(CURSOR, manifest, "darwin")
    assert msg == f"removed dw from Cursor ({cursor_cfg})"
    assert json.loads(cursor_cfg.read_text()) == {"mcpServers": {"other": other}}
    assert manifest.entries("cursor") == []


@pytest.mark.parametrize(
    "edit",
    [
        {"args": ["--edited"]},
        {"env": {"X": "1"}},
    ],
)
def test_an_edit_keeping_the_command_is_left_alone(cursor_cfg, manifest, edit):
    """The bounce on #1985: an edit to `args` or `env` with the command kept
    is the person's entry, for uninstall, re-register and status alike."""
    other = {"command": "/bin/echo", "args": ["x"]}
    cursor_cfg.write_text(json.dumps({"mcpServers": {"other": other}}))
    setup_clients.register_json_client(CURSOR, manifest, "darwin")
    data = json.loads(cursor_cfg.read_text())
    data["mcpServers"]["dw"] = {**data["mcpServers"]["dw"], **edit}
    cursor_cfg.write_text(json.dumps(data))
    content = cursor_cfg.read_bytes()

    assert setup_clients.client_state(CURSOR, manifest, "darwin") == "foreign"
    msg = setup_clients.register_json_client(CURSOR, manifest, "darwin")
    assert "that setup did not write; left as it is" in msg
    assert cursor_cfg.read_bytes() == content

    msg = setup_clients.unregister_json_client(CURSOR, manifest, "darwin")
    assert msg == "the dw entry in Cursor was changed since setup; left as it is"
    assert cursor_cfg.read_bytes() == content
    assert manifest.entries("cursor") == []


def test_a_record_without_the_entry_matches_on_command(cursor_cfg, manifest):
    """A manifest written before the whole entry was kept still uninstalls."""
    command = _dw_mcp()
    cursor_cfg.write_text(
        json.dumps({"mcpServers": {"dw": {"command": command, "args": []}}})
    )
    manifest.record("cursor", "dw", {"path": str(cursor_cfg), "command": command})
    assert setup_clients.client_state(CURSOR, manifest, "darwin") == "registered"
    msg = setup_clients.unregister_json_client(CURSOR, manifest, "darwin")
    assert msg == f"removed dw from Cursor ({cursor_cfg})"
    assert json.loads(cursor_cfg.read_text()) == {"mcpServers": {}}


def test_uninstall_after_a_hand_edit_leaves_it(gemini_cfg, manifest):
    setup_clients.register_json_client(GEMINI, manifest, "darwin")
    gemini_cfg.write_text(json.dumps({"mcpServers": {"dw": {"command": "edited"}}}))
    msg = setup_clients.unregister_json_client(GEMINI, manifest, "darwin")
    assert msg == "the dw entry in Gemini CLI was changed since setup; left as it is"
    assert json.loads(gemini_cfg.read_text())["mcpServers"]["dw"] == {
        "command": "edited"
    }
    assert manifest.entries("gemini") == []


def test_absent_client_is_skipped_and_nothing_created(tmp_path, manifest):
    msg = setup_clients.register_json_client(CURSOR, manifest, "darwin")
    assert msg == "Cursor is not installed; skipped"
    assert not (tmp_path / ".cursor").exists()
    assert setup_clients.client_state(CURSOR, manifest, "darwin") == "not installed"


def test_windows_is_unsupported(manifest):
    msg = setup_clients.register_json_client(GEMINI, manifest, "win32")
    assert "Windows" in msg and "skipped" in msg
    assert setup_clients.client_state(GEMINI, manifest, "win32") == "unsupported"


def test_client_state_registered_and_not_registered(cursor_cfg, manifest):
    assert setup_clients.client_state(CURSOR, manifest, "darwin") == "not registered"
    setup_clients.register_json_client(CURSOR, manifest, "darwin")
    assert setup_clients.client_state(CURSOR, manifest, "darwin") == "registered"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("detected", "detected"),
        ("recorded", "recorded"),
        ("none", "none"),
        ("gemini", ("gemini",)),
        ("cursor, gemini,cursor", ("cursor", "gemini")),
    ],
)
def test_parse_clients(value, expected):
    assert setup_clients.parse_clients(value) == expected


@pytest.mark.parametrize("value", ["", "vscode", "cursor,vscode"])
def test_parse_clients_refuses_unknown(value):
    with pytest.raises(ValueError):
        setup_clients.parse_clients(value)


def test_codex_name_is_refused_until_stage_b():
    # Codex joins the table in stage B; until then the name is refused
    with pytest.raises(ValueError):
        setup_clients.parse_clients("codex")


def test_chosen_clients(cursor_cfg, manifest):
    def names(choice):
        chosen = setup_clients.chosen_clients(choice, manifest, "darwin")
        return [s.name for s in chosen]

    assert names("detected") == ["cursor"]
    assert names("none") == []
    assert names("recorded") == []
    assert names(("gemini",)) == ["gemini"]
    setup_clients.register_json_client(CURSOR, manifest, "darwin")
    assert names("recorded") == ["cursor"]


def test_codex_state(tmp_path, monkeypatch):
    assert setup_clients.codex_state("darwin") == "not installed"
    codex = tmp_path / "codex-home"
    codex.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex))
    assert setup_clients.codex_state("darwin") == "not registered"
    (codex / "config.toml").write_text("[mcp_servers.dw]\ncommand = 'x'\n")
    assert setup_clients.codex_state("darwin") == "foreign"
    (codex / "config.toml").write_text("not = = toml")
    assert setup_clients.codex_state("darwin") == "unparseable"
