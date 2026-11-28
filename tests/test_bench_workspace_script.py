"""scripts/bench_workspace.sh (#1838): the bench workspace a session checks
before it queues a job."""

import filecmp
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "bench_workspace.sh"
STORED = sorted((REPO / "bench" / "workflows").glob("h3-image-mps-*.json"))

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None, reason="needs bash to run the script"
)


def run(command, workspace):
    return subprocess.run(
        ["bash", str(SCRIPT), command, str(workspace)],
        capture_output=True,
        text=True,
        timeout=30,
    )


def add_int8(workspace):
    for part in ("text_encoder", "transformer"):
        folder = workspace / "assets" / "h3-prequantized-int8" / part
        folder.mkdir(parents=True)
        (folder / "quantization_config.json").write_text("{}")


@pytest.fixture
def provisioned(tmp_path):
    workspace = tmp_path / "bench"
    add_int8(workspace)
    assert run("sync", workspace).returncode == 0
    return workspace


def test_sync_copies_every_stored_workflow_byte_for_byte(provisioned):
    assert {f.name for f in STORED} >= {
        "h3-image-mps-t2i.json",
        "h3-image-mps-edit3.json",
        "h3-image-mps-t2i-ostris-vae.json",
    }
    for source in STORED:
        copy = provisioned / "workflows" / "bench" / source.name
        assert filecmp.cmp(source, copy, shallow=False)
    assert (provisioned / "outputs").is_dir()
    result = run("check", provisioned)
    assert result.returncode == 0, result.stderr


def test_sync_keeps_other_files_and_restores_a_drifted_one(provisioned):
    stored = provisioned / "workflows" / "bench"
    (stored / "mine.json").write_text("{}")
    (stored / STORED[0].name).write_text("{}")
    assert run("sync", provisioned).returncode == 0
    assert (stored / "mine.json").read_text() == "{}"
    assert filecmp.cmp(STORED[0], stored / STORED[0].name, shallow=False)


def test_check_reports_a_drifted_and_a_missing_workflow(provisioned):
    stored = provisioned / "workflows" / "bench"
    (stored / STORED[0].name).write_text("{}")
    (stored / STORED[1].name).unlink()
    result = run("check", provisioned)
    assert result.returncode == 1
    assert f"{STORED[0].name} differs" in result.stderr
    assert f"{STORED[1].name} is missing" in result.stderr


def test_check_reports_missing_folders(provisioned):
    shutil.rmtree(provisioned / "outputs")
    shutil.rmtree(provisioned / "assets" / "h3-prequantized-int8" / "transformer")
    # an empty folder is not a copy
    (
        provisioned
        / "assets"
        / "h3-prequantized-int8"
        / "text_encoder"
        / "quantization_config.json"
    ).unlink()
    result = run("check", provisioned)
    assert result.returncode == 1
    for missing in ("outputs is missing", "transformer is", "text_encoder is"):
        assert missing in result.stderr


@pytest.mark.parametrize("suffix", ["", "/"])
def test_a_symlinked_root_is_refused(provisioned, tmp_path, suffix):
    link = tmp_path / "linked"
    link.symlink_to(provisioned, target_is_directory=True)
    result = run("check", f"{link}{suffix}")
    assert result.returncode == 1
    assert "is a symlink" in result.stderr
    (provisioned / "workflows" / "bench" / STORED[0].name).write_text("{}")
    assert run("sync", f"{link}{suffix}").returncode == 1
    assert (provisioned / "workflows" / "bench" / STORED[0].name).read_text() == "{}"


def test_check_of_an_absent_workspace_creates_nothing(tmp_path):
    result = run("check", tmp_path / "absent")
    assert result.returncode == 1
    assert not (tmp_path / "absent").exists()
