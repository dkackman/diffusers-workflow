"""The dw skill links in ~/.agents/skills (`dw/setup_skills.py`); HOME is tmp_path."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from dw import setup_clients, setup_skills, setup_state

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="links are POSIX only")


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)


@pytest.fixture
def manifest(tmp_path):
    return setup_state.Manifest.load(tmp_path / "manifest.json")


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / "source"
    for name in ("one", "two"):
        (root / name).mkdir(parents=True)
        (root / name / "SKILL.md").write_text(name)
    monkeypatch.setattr(setup_skills, "source_dir", lambda: root)
    return root


def _links():
    return sorted(p.name for p in setup_skills.skills_dir().iterdir())


def test_a_checkout_links_every_plugin_skill(manifest):
    setup_skills.link_skills(manifest, "linux")
    plugin = REPO / "plugins" / "dw" / "skills"
    assert _links() == sorted(p.parent.name for p in plugin.glob("*/SKILL.md"))
    assert all((p / "SKILL.md").is_file() for p in setup_skills.skills_dir().iterdir())


def test_rerun_follows_the_source(manifest, source, tmp_path, monkeypatch):
    setup_skills.link_skills(manifest, "linux")
    moved = source.rename(tmp_path / "moved")
    (moved / "two" / "SKILL.md").unlink()
    monkeypatch.setattr(setup_skills, "source_dir", lambda: moved)
    setup_skills.link_skills(manifest, "linux")
    assert _links() == ["one"]
    assert os.readlink(setup_skills.skills_dir() / "one") == str(moved / "one")
    assert [e["key"] for e in manifest.entries("skill")] == ["one"]


def test_someone_elses_skill_is_reported_and_survives(manifest, source):
    mine = setup_skills.skills_dir() / "one"
    mine.mkdir(parents=True)
    (mine / "SKILL.md").write_text("mine")
    said = setup_skills.link_skills(manifest, "linux")
    assert said.startswith("1 dw skills") and "left as they are: one" in said
    setup_skills.unlink_skills(manifest)
    assert _links() == ["one"] and (mine / "SKILL.md").read_text() == "mine"


def test_unlink_leaves_a_repointed_link(manifest, source, tmp_path):
    setup_skills.link_skills(manifest, "linux")
    link = setup_skills.skills_dir() / "one"
    link.unlink()
    link.symlink_to(tmp_path)
    assert setup_skills.unlink_skills(manifest).startswith("removed 1 ")
    assert _links() == ["one"]
    assert manifest.entries("skill") == []


def test_windows_links_nothing(manifest, source):
    assert "skipped" in setup_skills.link_skills(manifest, "win32")
    assert not setup_skills.skills_dir().exists()


def test_the_readers_are_clients():
    assert set(setup_skills.READERS) <= set(setup_clients.CLIENTS)


def test_build_dist_puts_the_skills_in_the_package(tmp_path):
    script = (REPO / "scripts" / "build_dist.sh").read_text()
    step = re.search(r"^rm -rf dw/skills\n.*\n", script, re.M)
    assert step, "build_dist.sh lost its dw/skills step"
    skill = tmp_path / "plugins" / "dw" / "skills" / "one"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("one")
    (tmp_path / "dw").mkdir()
    subprocess.run(["bash", "-ec", step[0]], cwd=tmp_path, check=True)
    assert (tmp_path / "dw" / "skills" / "one" / "SKILL.md").is_file()
    assert "recursive-include dw/skills *" in (REPO / "MANIFEST.in").read_text()
    assert "dw/skills/" in (REPO / ".gitignore").read_text().splitlines()
