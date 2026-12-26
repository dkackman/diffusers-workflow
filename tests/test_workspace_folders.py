"""Workspace folders (dw/workspace_folders.py): the sidebar's filing, kept in
one file at the root while every workspace stays where it is on disk."""

import json
import os

import pytest

from dw.workspace_folders import FOLDERS_FILE_NAME, read_placed

from .test_server_workspaces import server, workspace_root  # noqa: F401 - fixtures


@pytest.fixture
def client(server):  # noqa: F811
    with server() as client:
        for name in ("alaska", "bench", "droplets"):
            assert client.post("/api/workspaces", json={"name": name}).is_success
        yield client


def place(client, **changes):
    return client.patch("/api/workspace-folders", json={"place": changes})


def folders(client):
    listed = client.get("/api/workspaces").json()["workspaces"]
    return {w["name"]: w["folder"] for w in listed if "folder" in w}


def test_nothing_is_placed_until_someone_places_it(client, workspace_root):  # noqa: F811
    assert folders(client) == {}
    assert not os.path.exists(os.path.join(workspace_root.root, FOLDERS_FILE_NAME))


def test_filing_moves_nothing_on_disk(client, workspace_root):  # noqa: F811
    r = place(client, alaska="Short films", bench="Short films")
    assert r.json() == {"placed": {"alaska": "Short films", "bench": "Short films"}}
    assert folders(client) == r.json()["placed"]
    assert os.path.isdir(os.path.join(workspace_root.root, "alaska", "outputs"))
    assert client.get("/api/gallery?workspace=alaska").status_code == 200


def test_out_of_a_folder_is_remembered_and_null_forgets(client):
    place(client, alaska="Films", bench="Films")
    place(client, alaska="")
    assert folders(client) == {"alaska": "", "bench": "Films"}
    place(client, alaska=None)
    assert folders(client) == {"bench": "Films"}


def test_the_default_workspace_is_never_filed(client):
    r = client.patch(
        "/api/workspace-folders", json={"place": {"alaska": "F", "default": "F"}}
    )
    assert r.status_code == 400
    # all or nothing
    assert folders(client) == {}


def test_an_unknown_workspace_is_404(client):
    assert place(client, ghost="Films").status_code == 404


@pytest.mark.parametrize("name", ["x" * 101, "a\nb", "a\x00b"])
def test_a_name_a_folder_cannot_take(client, name):
    assert place(client, alaska=name).status_code == 400


def test_a_name_is_trimmed_and_blank_is_no_folder(client):
    place(client, alaska="  Films ", bench="   ")
    assert folders(client) == {"alaska": "Films", "bench": ""}


def test_a_deleted_workspace_leaves_its_folder(client, workspace_root):  # noqa: F811
    place(client, alaska="Films", bench="Films")
    assert client.delete("/api/workspaces/alaska?acknowledged=true").is_success
    assert read_placed(workspace_root.root) == {"bench": "Films"}
    client.post("/api/workspaces", json={"name": "alaska"})
    assert folders(client) == {"bench": "Films"}


@pytest.mark.parametrize(
    "text", ["", "[]", '{"placed": 3}', '{"placed": {"alaska": 4, "default": "F"}}']
)
def test_an_unreadable_file_is_no_folders(client, workspace_root, text):  # noqa: F811
    with open(os.path.join(workspace_root.root, FOLDERS_FILE_NAME), "w") as f:
        f.write(text)
    assert folders(client) == {}
    assert place(client, alaska="Films").is_success
    assert folders(client) == {"alaska": "Films"}


def test_a_placement_of_a_workspace_gone_from_disk_is_dropped(
    client,
    workspace_root,  # noqa: F811
):
    path = os.path.join(workspace_root.root, FOLDERS_FILE_NAME)
    with open(path, "w") as f:
        json.dump({"placed": {"gone": "Films"}}, f)
    assert folders(client) == {}
    place(client, alaska="Films")
    assert read_placed(workspace_root.root) == {"alaska": "Films"}


def test_an_edited_ledger_counts_as_use(client, workspace_root):  # noqa: F811
    path = os.path.join(workspace_root.root, "alaska", "requests.json")
    with open(path, "w") as f:
        f.write("{}")
    os.utime(path, (4_000_000_000, 4_000_000_000))
    listed = client.get("/api/workspaces?times=true").json()["workspaces"]
    assert {w["name"]: w["mtime"] for w in listed}["alaska"] == 4_000_000_000
