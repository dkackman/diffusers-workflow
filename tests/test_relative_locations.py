"""A refusal or an MCP listing names a file or a library the way a client
does - a catalog name, a reference, an origin - and not by where the server
keeps it."""

import json
import os

import pytest

from dw_mcp import assets, catalog, confine, loras, prompts
from dw_mcp.client import DwApiError, DwClient

from .test_restart_tombstones import (
    a_dead_server_with_three_jobs,
    restarted_client,
    set_column,
)
from .test_server import valid_workflow, wait_for_status
from .test_server_library_path import make_server  # noqa: F401 - a fixture
from .test_worker_execute import _drain, _make_worker, snapshot_command


def assert_no_location(text, *directories):
    for directory in directories:
        for spelling in (str(directory), os.path.realpath(directory)):
            assert spelling not in text


def refused(response, tmp_path):
    assert response.status_code == 400, response.text
    assert_no_location(response.text, tmp_path, os.getcwd())
    return response.json()["detail"]


@pytest.fixture
def server(make_server):  # noqa: F811 - the fixture above
    made = make_server()
    os.makedirs(os.path.join(made.workspace.root, "loras"))
    return made


@pytest.fixture
def finished(server):
    """A finished job of the saved workflow `qa/shot`: (job id, its file, a
    bound acknowledgement of its plan)."""
    path = os.path.join(server.workspace.workflows, "qa", "shot.json")
    os.makedirs(os.path.dirname(path))
    with open(path, "w") as file:
        json.dump(valid_workflow(), file)
    request = {"workflow_path": "qa/shot"}
    plan = server.client.post("/api/validate", json=request).json()["plan"]
    job_id = server.client.post("/api/jobs", json=request).json()["id"]
    wait_for_status(server.client, job_id, ["succeeded"])
    return job_id, path, plan


class TestARerunWhoseWorkflowIsGone:
    @pytest.mark.parametrize("form", ["none", "boolean", "bound", "overrides"])
    def test_it_names_the_workflow_as_the_catalog_does(
        self, server, finished, tmp_path, form
    ):
        job_id, path, bound = finished
        os.remove(path)
        body = {
            "none": {},
            "boolean": {"acknowledged_cost": True},
            "bound": {"acknowledged_cost": bound},
            "overrides": {"arguments": {"prompt": "another"}},
        }[form]
        detail = refused(
            server.client.post(f"/api/jobs/{job_id}/rerun", json=body), tmp_path
        )
        assert "'qa/shot'" in detail and job_id in detail

    def test_it_points_at_where_the_workflow_moved(self, server, finished, tmp_path):
        job_id, path, _ = finished
        os.rename(path, os.path.join(server.workspace.workflows, "shot.json"))
        detail = refused(server.client.post(f"/api/jobs/{job_id}/rerun"), tmp_path)
        assert detail.endswith("did you mean shot?")

    def test_a_bound_rerun_of_a_file_off_the_search_path(self, server, tmp_path):
        """The file is still there, but its examples tree is not served any
        more: only the plan of a bound rerun looks it up by name."""
        example = server.checkout / "workflows" / "example.json"
        example.write_text(json.dumps(valid_workflow()))
        request = {"workflow_path": "example"}
        plan = server.client.post("/api/validate", json=request).json()["plan"]
        job_id = server.client.post("/api/jobs", json=request).json()["id"]
        wait_for_status(server.client, job_id, ["succeeded"])
        server.state.examples_dirs = []
        detail = refused(
            server.client.post(
                f"/api/jobs/{job_id}/rerun", json={"acknowledged_cost": plan}
            ),
            tmp_path,
        )
        assert "'example'" in detail

    def test_a_file_that_is_there_still_reruns(self, server, finished):
        job_id, _, bound = finished
        for body in ({}, {"acknowledged_cost": bound}):
            response = server.client.post(f"/api/jobs/{job_id}/rerun", json=body)
            assert response.status_code == 201, response.text

    def test_an_inline_job_whose_folder_is_gone(self, server, tmp_path):
        folder = os.path.join(server.workspace.workflows, "drafts")
        os.makedirs(folder)
        job_id = server.client.post(
            "/api/jobs", json={"workflow": valid_workflow(), "base_dir": folder}
        ).json()["id"]
        wait_for_status(server.client, job_id, ["succeeded"])
        os.rmdir(folder)
        detail = refused(server.client.post(f"/api/jobs/{job_id}/rerun"), tmp_path)
        assert job_id in detail

    @pytest.mark.parametrize("consent", [None, True])
    def test_a_restart_batch_skips_it_with_the_same_words(self, tmp_path, consent):
        ids = a_dead_server_with_three_jobs(tmp_path)
        gone = str(tmp_path / "workflows" / "qa" / "shot.json")
        for job_id in ids:
            spec = {"workflow_path": gone, "workflow_dir": str(tmp_path / "workflows")}
            set_column(tmp_path, job_id, "spec", json.dumps(spec))
        with restarted_client(tmp_path) as (client, _manager):
            response = client.post(
                f"/api/jobs/{ids[0]}/rerun-restart-batch",
                json={"acknowledged_cost": consent},
            )
        assert response.status_code == 200, response.text
        assert_no_location(response.text, tmp_path)
        skipped = response.json()["skipped"]
        assert [entry["id"] for entry in skipped] == ids
        assert all("'qa/shot'" in entry["reason"] for entry in skipped)


def test_a_restart_batch_that_cannot_write_its_outputs(tmp_path):
    ids = a_dead_server_with_three_jobs(tmp_path)
    (tmp_path / "blocked").write_text("a file, where a folder has to go")
    spec = {
        "workflow": valid_workflow(),
        "workflow_dir": str(tmp_path / "workflows"),
        "output_dir": str(tmp_path / "blocked" / "out"),
    }
    set_column(tmp_path, ids[0], "spec", json.dumps(spec))
    with restarted_client(tmp_path) as (client, _manager):
        response = client.post(
            f"/api/jobs/{ids[0]}/rerun-restart-batch", json={"acknowledged_cost": True}
        )
    assert_no_location(response.text, tmp_path)
    skipped = {entry["id"]: entry["reason"] for entry in response.json()["skipped"]}
    assert skipped[ids[0]].startswith("rerun failed after admission: ")


@pytest.mark.parametrize("route", ["jobs", "validate"])
@pytest.mark.parametrize("base_dir", ["elsewhere", "../elsewhere"])
def test_a_refused_base_dir_is_quoted_as_sent(server, tmp_path, route, base_dir):
    detail = refused(
        server.client.post(
            f"/api/{route}", json={"workflow": valid_workflow(), "base_dir": base_dir}
        ),
        tmp_path,
    )
    assert detail.endswith(f": {base_dir}")


def save(server, name, definition):
    path = os.path.join(server.workspace.workflows, f"{name}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as file:
        json.dump(definition, file)
    return path


def composing(path):
    return {"id": "parent", "steps": [{"name": "child", "workflow": {"path": path}}]}


def answers(server, tmp_path, request):
    """What validate and submit say of a request both refuse."""
    checked = server.client.post("/api/validate", json=request)
    submitted = server.client.post("/api/jobs", json=request)
    assert submitted.status_code == 400, submitted.text
    assert checked.json().get("valid") is not True
    for response in (checked, submitted):
        assert_no_location(response.text, tmp_path, os.getcwd())
    return checked.text, submitted.text


class TestWhatAdmissionRefuses:
    @pytest.mark.parametrize("reason", ["fingerprint", "downloads"])
    def test_a_stale_acknowledgement(self, server, finished, tmp_path, reason):
        """The plan it answers with names the workspace, not its folder."""
        job_id, _, plan = finished
        stale = {
            "fingerprint": {"fingerprint": "sha256:0", "minutes": 1},
            "downloads": {"fingerprint": plan["fingerprint"], "downloads": []},
        }[reason]
        assert plan["downloads_required"]
        for route, body in (
            ("/api/jobs", {"workflow_path": "qa/shot"}),
            (f"/api/jobs/{job_id}/rerun", {}),
        ):
            response = server.client.post(
                route, json={**body, "acknowledged_cost": stale}
            )
            assert response.status_code == 409, response.text
            assert_no_location(response.text, tmp_path, os.getcwd())
            detail = response.json()["detail"]
            assert detail["reason"] == reason
            assert detail["plan"]["workspace"] == "default"

    def test_a_missing_prompt_names_the_library(self, server, finished, tmp_path):
        arguments = {"prompt": "prompt:gone"}
        request = {"workflow": valid_workflow(), "arguments": arguments}
        for text in answers(server, tmp_path, request):
            assert "'gone' in the prompt library (workspace, examples)" in text
        rerun = server.client.post(
            f"/api/jobs/{finished[0]}/rerun", json={"arguments": arguments}
        )
        assert "prompt library" in refused(rerun, tmp_path)

    def test_an_invalid_builtin_name(self, server, tmp_path):
        for text in answers(server, tmp_path, {"workflow": composing("builtin:nope")}):
            assert "Invalid builtin workflow name: nope" in text

    def test_a_cycle_names_the_catalog_files(self, server, tmp_path):
        save(server, "loop/a", composing("b.json"))
        save(server, "loop/b", composing("a.json"))
        for text in answers(server, tmp_path, {"workflow_path": "loop/a"}):
            assert "loop/b.json -> loop/a.json" in text

    @pytest.mark.skipif(
        os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
        reason="needs a file its owner cannot read",
    )
    @pytest.mark.parametrize("unreadable", ["parent", "child"])
    def test_an_unreadable_file(self, server, tmp_path, unreadable):
        save(server, "parent", composing("child.json"))
        save(server, "child", valid_workflow())
        os.chmod(os.path.join(server.workspace.workflows, f"{unreadable}.json"), 0)
        _, submitted = answers(server, tmp_path, {"workflow_path": "parent"})
        assert f"Permission denied: '{unreadable}.json'" in submitted

    def test_a_missing_builtin(self, server, tmp_path):
        request = {"workflow": composing("builtin:absent.json")}
        for text in answers(server, tmp_path, request):
            assert "the builtin workflows: absent.json" in text

    def test_an_output_that_links_out(self, server, finished, tmp_path):
        target = tmp_path / "elsewhere.png"
        target.write_bytes(b"x")
        run = os.path.join(server.workspace.outputs, "shot", "run-1")
        os.makedirs(run)
        os.symlink(target, os.path.join(run, "linked.png"))
        arguments = {"prompt": "output:shot/run-1/linked.png"}
        request = {"workflow": valid_workflow(), "arguments": arguments}
        for text in answers(server, tmp_path, request):
            assert "outside allowed directory: 'linked.png'" in text
        rerun = server.client.post(
            f"/api/jobs/{finished[0]}/rerun", json={"arguments": arguments}
        )
        assert "'linked.png'" in refused(rerun, tmp_path)

    @pytest.mark.parametrize("kind", ["prompts", "assets"])
    @pytest.mark.parametrize("tree", ["workspace", "examples"])
    def test_a_link_out_of_a_library(self, server, tmp_path, kind, tree):
        root = {
            "workspace": getattr(server.workspace, kind),
            "examples": str(server.checkout / kind),
        }[tree]
        leaf = {"prompts": "linked.json", "assets": "linked.png"}[kind]
        target = tmp_path / "elsewhere" / leaf
        target.parent.mkdir()
        target.write_text(json.dumps({"text": "x"}))
        os.symlink(target, os.path.join(root, leaf))
        value = {"prompts": "prompt:linked", "assets": "asset:linked.png"}[kind]
        request = {"workflow": valid_workflow(), "arguments": {"prompt": value}}
        for text in answers(server, tmp_path, request):
            assert f"leads outside the {tree} {kind} library" in text


# ------------------------------------------------------- the MCP listings


@pytest.fixture
def mcp(server):
    client = DwClient(base_url="http://localhost")
    client._http.close()
    client._http = server.client
    return client


LISTINGS = {
    "workflows, unfiltered": lambda c: catalog.list_workflows(c),
    "workflows, by shape": lambda c: catalog.list_workflows(c, shape="image"),
    "prompts": prompts.list_prompts,
    "loras": loras.list_loras,
    "assets": assets.list_assets,
    "assets, in detail": lambda c: assets.list_assets(c, detail=True),
    "assets, cut short": lambda c: assets.list_assets(c, detail=True, limit=1),
}


@pytest.mark.parametrize("listing", LISTINGS.values(), ids=LISTINGS.keys())
def test_an_mcp_listing_names_libraries_by_origin(server, mcp, tmp_path, listing):
    for directory in (server.workspace.assets, server.checkout / "assets"):
        with open(os.path.join(directory, "still.png"), "wb") as file:
            file.write(b"x")
    answer = listing(mcp)
    assert answer["libraries"]
    for library in answer["libraries"]:
        assert sorted(library) == ["origin", "writable"]
    assert_no_location(json.dumps(answer), tmp_path, os.getcwd())


def test_a_mounted_upload_is_confined_as_before(server, mcp):
    """The roots come from the HTTP listing, which still carries them: the
    shared library is a legal source, a read-only one is not."""
    mcp.mounted = True
    shared = os.path.join(server.workspace.common_assets, "bed.png")
    outside = str(server.checkout / "assets" / "bed.png")
    for path in (shared, outside):
        with open(path, "wb") as file:
            file.write(b"x")

    roots = confine.remote_roots(
        mcp, None, assets.SOURCE_DIRECTORIES, writable_libraries=True, refusal="x"
    )
    assert os.path.realpath(server.workspace.common_assets) in roots
    assert os.path.realpath(server.checkout / "assets") not in roots
    assert assets.upload_asset(mcp, shared)["reference"].startswith("asset:")
    with pytest.raises(DwApiError, match="Refusing to read"):
        assets.upload_asset(mcp, outside)


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="needs a file its owner cannot read",
)
def test_list_loras_for_an_unreadable_workflow(server, mcp, tmp_path):
    os.chmod(save(server, "shut", valid_workflow()), 0)
    with pytest.raises(DwApiError) as refusal:
        loras.list_loras(mcp, model="shut")
    assert "Permission denied: 'shut.json'" in str(refusal.value)
    assert_no_location(str(refusal.value), tmp_path)


def test_a_prompt_save_over_a_link_out(server, tmp_path):
    target = tmp_path / "elsewhere.json"
    target.write_text("{}")
    os.symlink(target, os.path.join(server.prompt_dir, "linked.json"))
    response = server.client.put(
        "/api/prompts/linked", json={"prompt": {"text": "a lighthouse"}}
    )
    assert response.status_code == 404, response.text
    assert_no_location(response.text, tmp_path)
    assert target.read_text() == "{}"


# ------------------------------------------- opening a file that cannot be read

unreadable_files = pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="needs a file its owner cannot read",
)


@unreadable_files
@pytest.mark.parametrize(
    "method, route, kind",
    [
        ("GET", "/api/workflows/qa/shut", "workflow"),
        ("GET", "/api/workflows/qa/shut/variables", "workflow"),
        ("PATCH", "/api/workflows/qa/shut", "workflow"),
        ("GET", "/api/prompts/qa/shut", "prompt"),
    ],
)
def test_opening_an_unreadable_file(server, tmp_path, caplog, method, route, kind):
    root = {"workflow": server.workspace.workflows, "prompt": server.prompt_dir}[kind]
    path = os.path.join(root, "qa", "shut.json")
    os.makedirs(os.path.dirname(path))
    with open(path, "w") as file:
        json.dump(valid_workflow(), file)
    os.chmod(path, 0)
    body = {"json": {}} if method == "PATCH" else {}
    with caplog.at_level("WARNING", logger="dw"):
        response = server.client.request(method, route, **body)
    assert response.status_code == 500, response.text
    assert_no_location(response.text, tmp_path, os.getcwd())
    assert response.json()["detail"] == (
        f"Could not read {kind}: Permission denied: 'shut.json'"
    )
    assert os.path.realpath(path) in caplog.text
    assert "Permission denied" in caplog.text


@pytest.mark.parametrize("kind", ["workflow", "prompt"])
def test_opening_a_malformed_file_says_what_is_wrong(server, tmp_path, kind):
    root = {"workflow": server.workspace.workflows, "prompt": server.prompt_dir}[kind]
    with open(os.path.join(root, "torn.json"), "w") as file:
        file.write("not json {")
    response = server.client.get(f"/api/{kind}s/torn")
    assert response.status_code == 500, response.text
    assert_no_location(response.text, tmp_path)
    assert "Expecting value: line 1" in response.json()["detail"]


# ------------------------------------------------ a run's prompt that is broken


@pytest.mark.parametrize(
    "state, said",
    [
        ("torn", "not valid JSON"),
        ("invalid", "not a valid prompt"),
        ("undecodable", "can't decode"),
        pytest.param("shut", "Permission denied", marks=unreadable_files),
    ],
)
def test_a_job_whose_prompt_cannot_be_used(tmp_path, monkeypatch, caplog, state, said):
    """The real engine and the real worker handler: the run resolves the
    reference itself, so what it says of the file is what the job reports."""
    library = tmp_path / "ws" / "prompts"
    (library / "cast").mkdir(parents=True)
    path = library / "cast" / "fox.json"
    path.write_bytes(
        {
            "torn": b"not json {",
            "invalid": b'{"description": "no text"}',
            "undecodable": b'{"text": "\xff"}',
            "shut": b'{"text": "a fox"}',
        }[state]
    )
    if state == "shut":
        path.chmod(0)
    monkeypatch.setenv("DW_PROMPT_DIR", str(library))
    workflows = tmp_path / "ws" / "workflows"
    workflows.mkdir()
    definition = {
        "id": "reads_a_prompt",
        "steps": [
            {
                "name": "say",
                "task": {
                    "command": "compose_text",
                    "arguments": {"text": "prompt:cast/fox"},
                },
                "result": {"content_type": "text/plain"},
            }
        ],
    }
    worker = _make_worker()
    with caplog.at_level("INFO", logger="dw"):
        worker._handle_execute(
            snapshot_command(
                file_spec=str(workflows / "say.json"),
                definition=definition,
                workflow_dir=str(workflows),
                output_dir=str(tmp_path / "ws" / "outputs"),
            )
        )
    messages = _drain(worker.result_queue)
    error = next(m for m in messages if m["type"] == "error")
    assert "cast/fox" in error["message"] and said in error["message"]
    for message in messages:
        assert_no_location(json.dumps(message, default=str), library)
    assert str(path) in caplog.text and said in caplog.text
