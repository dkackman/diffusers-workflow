"""The LoRA catalog over HTTP: the server's own library at <root>/loras,
shared by every workspace, with an examples tree's loras/ behind it."""

import json
import os

import pytest
from fastapi.testclient import TestClient

from dw.server import deps
from dw.server.app import create_app
from dw.server.jobs import JobManager
from dw.server.routes import loras as lora_routes
from dw.workspace import Workspace, create_workspace

from .test_server import ScriptedWorkerManager, success_script

QWEN = "Qwen/Qwen-Image-2.1"


def entry(**overrides):
    body = {
        "model_name": "prithivMLmods/Qwen-Image-2.1-Voxel-Style",
        "base_models": [QWEN],
        "description": "Blocky voxel look",
        "use_when": "voxel or blocky 3D requests",
        "status": "trial",
    }
    body.update(overrides)
    return body


def write(root, name, body):
    path = os.path.join(root, f"{name}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as file:
        json.dump(body, file)


@pytest.fixture
def server(tmp_path, monkeypatch):
    for variable in (
        "DW_PROMPT_PATH",
        "DW_ASSET_PATH",
        "DW_WORKFLOW_PATH",
        "DW_PROMPT_DIR",
        "DW_ASSET_DIR",
    ):
        monkeypatch.delenv(variable, raising=False)
    checkout = tmp_path / "repo"
    (checkout / "workflows" / "models").mkdir(parents=True)
    write(
        str(checkout / "workflows"),
        "models/qwen",
        {
            "steps": [
                {
                    "name": "s",
                    "pipeline": {"from_pretrained_arguments": {"model_name": QWEN}},
                }
            ]
        },
    )
    write(
        str(checkout / "workflows"),
        "models/h3-ref",
        {
            "steps": [
                {
                    "name": "s",
                    "pipeline": {
                        "from_pretrained_arguments": {
                            "model_name": "MiniMaxAI/MiniMax-H3",
                            "workflow": "ref2va",
                        }
                    },
                }
            ]
        },
    )
    write(str(checkout / "loras"), "qwen-image/voxel", entry())
    write(
        str(checkout / "loras"),
        "minimax-h3/realism",
        entry(
            model_name="fal/R",
            base_models=["MiniMaxAI/MiniMax-H3"],
            workflow="t2va",
            status="proven",
            evidence=[{"note": "best"}],
        ),
    )
    write(str(checkout / "loras"), "broken", {"model_name": "not valid"})
    workspace = Workspace(tmp_path / "studio", "flag").ensure()
    manager = JobManager(
        workspace.outputs,
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
        workflow_dir=workspace.workflows,
    )
    app = create_app(
        workflow_dir=workspace.workflows,
        output_dir=workspace.outputs,
        job_manager=manager,
        prompt_dir=workspace.prompts,
        asset_dir=workspace.assets,
        examples_dirs=[str(checkout / "workflows")],
        workspace=workspace.root,
    )
    with TestClient(app, base_url="http://localhost") as client:
        client.workspace = workspace
        client.checkout = checkout
        yield client


class TestListing:
    def test_lists_valid_entries_and_skips_an_invalid_file(self, server):
        body = server.get("/api/loras").json()
        assert [row["name"] for row in body["loras"]] == [
            "minimax-h3/realism",
            "qwen-image/voxel",
        ]
        assert body["loras"][0]["origin"] == "examples"
        assert body["loras"][0]["writable"] is False

    def test_a_repo_id_filters_exactly(self, server):
        body = server.get("/api/loras", params={"model": QWEN}).json()
        assert [row["name"] for row in body["loras"]] == ["qwen-image/voxel"]
        assert body["resolved"] == [{"repo": QWEN, "workflow": None}]
        assert (
            server.get(
                "/api/loras", params={"model": "Qwen/Qwen-Image-2.1-2509"}
            ).json()["loras"]
            == []
        )

    def test_a_workflow_name_resolves_to_its_bases(self, server):
        body = server.get("/api/loras", params={"model": "models/qwen"}).json()
        assert [row["name"] for row in body["loras"]] == ["qwen-image/voxel"]

    def test_a_reference_workflow_does_not_list_a_t2va_entry(self, server):
        body = server.get("/api/loras", params={"model": "models/h3-ref"}).json()
        assert body["loras"] == []
        assert body["resolved"] == [
            {"repo": "MiniMaxAI/MiniMax-H3", "workflow": "ref2va"}
        ]

    def test_the_workflow_parameter_narrows_a_repo(self, server):
        params = {"model": "MiniMaxAI/MiniMax-H3", "workflow": "ref2va"}
        assert server.get("/api/loras", params=params).json()["loras"] == []

    def test_status_and_tag_filter(self, server):
        assert [
            r["name"]
            for r in server.get("/api/loras", params={"status": "proven"}).json()[
                "loras"
            ]
        ] == ["minimax-h3/realism"]

    def test_neither_a_workflow_nor_a_repo_is_a_400(self, server):
        response = server.get("/api/loras", params={"model": "no-such-thing"})
        assert response.status_code == 400
        assert "no-such-thing" in response.json()["detail"]


class TestWrites:
    def test_save_lands_in_the_roots_library_and_shadows_the_shipped_one(self, server):
        response = server.put(
            "/api/loras/qwen-image/voxel", json={"entry": entry(scale={"default": 0.8})}
        )
        assert response.status_code == 200
        saved = os.path.join(server.workspace.root, "loras", "qwen-image", "voxel.json")
        assert os.path.isfile(saved)
        got = server.get("/api/loras/qwen-image/voxel")
        assert got.json()["scale"] == {"default": 0.8}
        assert got.headers["X-Lora-Origin"] == "workspace"

    def test_an_invalid_entry_is_a_400(self, server):
        response = server.put("/api/loras/x", json={"entry": entry(status="proven")})
        assert response.status_code == 400

    def test_a_traversing_name_is_a_400(self, server):
        # the client may normalise the '..' away, which lands on no route at all
        assert server.put("/api/loras/../x", json={"entry": entry()}).status_code in (
            400,
            404,
            405,
        )

    def test_the_name_recommend_is_refused(self, server):
        response = server.put("/api/loras/recommend", json={"entry": entry()})
        assert response.status_code == 400

    def test_a_named_workspace_sees_the_same_library(self, server):
        server.put("/api/loras/mine", json={"entry": entry()})
        create_workspace(server.workspace, "other")
        names = [
            r["name"]
            for r in server.get("/api/loras", params={"workspace": "other"}).json()[
                "loras"
            ]
        ]
        assert "mine" in names

    def test_deleting_a_shipped_entry_is_a_403(self, server):
        assert server.delete("/api/loras/qwen-image/voxel").status_code == 403

    def test_deleting_an_own_entry(self, server):
        server.put("/api/loras/mine", json={"entry": entry()})
        assert server.delete("/api/loras/mine").json() == {
            "name": "mine",
            "deleted": True,
        }
        assert server.get("/api/loras/mine").status_code == 404

    def test_a_corrupt_entry_is_a_404_naming_it_unreadable(self, server):
        path = os.path.join(server.workspace.root, "loras", "bad.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as file:
            file.write("{not json")
        response = server.get("/api/loras/bad")
        assert response.status_code == 404
        assert "bad" in response.json()["detail"]
        assert "unreadable" in response.json()["detail"]

    def test_the_schema_has_its_own_route(self, server):
        assert server.get("/api/lora-schema").json()["title"] == "LoRA catalog entry"

    def test_a_workflow_that_is_not_an_object_is_a_400(self, server):
        write(str(server.checkout / "workflows"), "models/listy", [1, 2])
        response = server.get("/api/loras", params={"model": "models/listy"})
        assert response.status_code == 400
        assert "models/listy" in response.json()["detail"]


PEOPLE = "fal/MiniMax-H3-Realism-People-LoRA"
PEOPLE_FILE = "h3-realism-people-t2v-i2v-r2v.safetensors"
H3_TEMPLATE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "workflows",
    "templates",
    "minimax",
    "reference-to-video.json",
)


def people_entry(status, **overrides):
    return entry(
        model_name=PEOPLE,
        weight_name=PEOPLE_FILE,
        base_models=["MiniMaxAI/MiniMax-H3"],
        workflow=["t2va", "fl2va"],
        status=status,
        **({"evidence": [{"note": "R3"}]} if status == "proven" else {}),
        **overrides,
    )


def h3_people(workflow, for_each=None):
    """The shipped reference-to-video template, its adapters swapped for
    the realism file and its workflow for `workflow`."""
    with open(H3_TEMPLATE, encoding="utf-8") as file:
        definition = json.load(file)
    # The ceiling is the host's business, not this check's
    definition.pop("vram_estimate", None)
    for step in definition["steps"]:
        pipeline = step.get("pipeline") or {}
        if pipeline.get("loras"):
            pipeline["from_pretrained_arguments"]["workflow"] = workflow
            pipeline["loras"] = [{"model_name": PEOPLE, "weight_name": PEOPLE_FILE}]
            if for_each:
                step["for_each"] = for_each
    return definition


def validated(server, workflow):
    return server.post(
        "/api/validate", json={"workflow": workflow}, params={"sizes": False}
    ).json()


class TestTheCatalogPlacesAnAdapter:
    """#870: the server's validate reads the catalog before the file name."""

    def test_a_trial_entry_warns_and_promoting_it_refuses(self, server):
        assert (
            server.put(
                "/api/loras/minimax-h3/people", json={"entry": people_entry("trial")}
            ).status_code
            == 200
        )
        trial = validated(server, h3_people("ref2va"))
        assert trial["valid"] is True, trial
        assert any(
            "minimax-h3/people" in warning and "trial" in warning
            for warning in trial["warnings"]
        ), trial["warnings"]
        # The proven copy wins the shared file, and the listing changed
        assert (
            server.put(
                "/api/loras/minimax-h3/people-proven",
                json={"entry": people_entry("proven")},
            ).status_code
            == 200
        )
        proven = validated(server, h3_people("ref2va"))
        assert proven["valid"] is False
        assert "minimax-h3/people-proven" in proven["errors"][0]["message"]
        clean = validated(server, h3_people("fl2va"))
        assert clean["valid"] is True
        assert not any(PEOPLE_FILE in warning for warning in clean["warnings"])

    def test_one_build_per_listing_for_every_member(self, server, monkeypatch):
        server.put(
            "/api/loras/minimax-h3/people", json={"entry": people_entry("proven")}
        )
        builds = []
        real = deps.catalog_index

        def counted(entries):
            builds.append(len(entries))
            return real(entries)

        monkeypatch.setattr(deps, "catalog_index", counted)
        server.app.state.lora_indexes = None
        workflow = h3_people(
            "ref2va", for_each=[{"name": "wide"}, {"name": "closeup"}, {"name": "cu"}]
        )
        first = validated(server, workflow)
        second = validated(server, workflow)
        assert len(builds) == 1, builds
        for answer in (first, second):
            assert answer["valid"] is False
            adapters = [
                error
                for error in answer["errors"]
                if "minimax-h3/people" in error["message"]
            ]
            assert len(adapters) == 3, answer["errors"]


@pytest.fixture
def hub(monkeypatch):
    calls = {}

    def fake(bases, query, terms, limit, rejected, api=None, timeout=None):
        calls.update(
            bases=bases, query=query, terms=terms, limit=limit, rejected=rejected
        )
        return calls.get("results", []), calls.get("error")

    monkeypatch.setattr(lora_routes, "search_hub", fake)
    return calls


class TestRecommend:
    def test_catalog_first_then_hub(self, server, hub):
        hub["results"] = [{"source": "hub", "status": "candidate", "model_name": "x/y"}]
        body = server.get(
            "/api/loras/recommend",
            params={"model": "models/qwen", "query": "voxel style"},
        ).json()
        assert [row["name"] for row in body["catalog"]] == ["qwen-image/voxel"]
        assert body["catalog"][0]["source"] == "catalog"
        assert body["hub"] == hub["results"]
        assert hub["bases"] == ["Qwen/Qwen-Image-2.1"]
        assert hub["terms"] == ["voxel"]
        assert "trial" in body["note"]

    def test_rejected_entries_are_not_offered_but_suppress_the_hub(self, server, hub):
        server.put(
            "/api/loras/qwen-image/bad",
            json={
                "entry": entry(
                    model_name="bad/one",
                    status="rejected",
                    evidence=[{"note": "noise"}],
                )
            },
        )
        body = server.get(
            "/api/loras/recommend", params={"model": QWEN, "query": ""}
        ).json()
        assert "qwen-image/bad" not in [row["name"] for row in body["catalog"]]
        assert hub["rejected"] == {"bad/one": "noise"}

    @pytest.mark.parametrize("usable_base, called", [(QWEN, False), ("x/other", True)])
    def test_a_usable_entry_for_this_base_keeps_its_repo_from_being_rejected(
        self, server, hub, usable_base, called
    ):
        bodies = {
            "bad": entry(
                model_name="a/mixed", status="rejected", evidence=[{"note": "no"}]
            ),
            "good": entry(model_name="a/mixed", base_models=[usable_base]),
        }
        for name, body in bodies.items():
            put = server.put(f"/api/loras/qwen-image/{name}", json={"entry": body})
            assert put.status_code == 200
        body = server.get("/api/loras/recommend", params={"model": QWEN}).json()
        names = [row["name"] for row in body["catalog"]]
        assert "qwen-image/bad" not in names
        assert ("a/mixed" in hub["rejected"]) is called

    def test_a_hub_failure_still_returns_the_catalog(self, server, hub):
        hub["error"] = "Hub search timed out after 20 s"
        body = server.get(
            "/api/loras/recommend", params={"model": QWEN, "query": "voxel"}
        ).json()
        assert body["hub_error"] == "Hub search timed out after 20 s"
        assert body["catalog"]

    def test_recommend_is_not_read_as_an_entry_name(self, server, hub):
        response = server.get("/api/loras/recommend", params={"model": QWEN})
        assert response.status_code == 200
        assert "catalog" in response.json()

    def test_limit_is_bounded(self, server, hub):
        assert (
            server.get(
                "/api/loras/recommend", params={"model": QWEN, "limit": 0}
            ).status_code
            == 422
        )
        assert (
            server.get(
                "/api/loras/recommend", params={"model": QWEN, "limit": 26}
            ).status_code
            == 422
        )

    def test_a_model_with_no_repo_bases_skips_the_hub(self, server, hub):
        write(
            str(server.checkout / "workflows"),
            "models/local",
            {
                "steps": [
                    {
                        "name": "s",
                        "pipeline": {
                            "from_pretrained_arguments": {"model_name": "./weights"}
                        },
                    }
                ]
            },
        )
        body = server.get(
            "/api/loras/recommend", params={"model": "models/local"}
        ).json()
        assert body["resolved"] == [] and body["hub"] == [] and "bases" not in hub

    def test_an_overlong_query_is_a_422(self, server, hub):
        query = "x" * 201
        assert (
            server.get(
                "/api/loras/recommend", params={"model": QWEN, "query": query}
            ).status_code
            == 422
        )

    def test_a_200_character_query_is_accepted(self, server, hub):
        query = "x" * 200
        response = server.get(
            "/api/loras/recommend", params={"model": QWEN, "query": query}
        )
        assert response.status_code == 200
        assert "catalog" in response.json()


def test_a_workspace_named_loras_is_warned_about(tmp_path, monkeypatch, caplog):
    for variable in (
        "DW_PROMPT_PATH",
        "DW_ASSET_PATH",
        "DW_WORKFLOW_PATH",
        "DW_PROMPT_DIR",
        "DW_ASSET_DIR",
    ):
        monkeypatch.delenv(variable, raising=False)
    workspace = Workspace(tmp_path / "studio", "flag").ensure()
    old = tmp_path / "studio" / "loras"
    for sub in ("workflows", "assets", "outputs"):
        (old / sub).mkdir(parents=True)
    manager = JobManager(
        workspace.outputs,
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
        workflow_dir=workspace.workflows,
    )
    with caplog.at_level("WARNING", logger="dw"):
        create_app(
            workflow_dir=workspace.workflows,
            output_dir=workspace.outputs,
            job_manager=manager,
            prompt_dir=workspace.prompts,
            asset_dir=workspace.assets,
            examples_dirs=[],
            workspace=workspace.root,
        )
    messages = [r.getMessage() for r in caplog.records]
    assert any(str(old) in m and "reserved" in m for m in messages)


class TestDeclaredResponse:
    """GET /api/loras declares LoraList (#1480). Under strict responses an
    entry key the model does not know is a 500, and response_model filtering
    could drop one silently: each row must come back exactly as stored."""

    FULL = entry(
        model_name="fal/Full",
        weight_name="sub/full.safetensors",
        revision="abc123",
        workflow=["t2va", "ref2va"],
        trigger="fullstyle",
        scale={"default": 1, "range": [0.5, 1.25]},
        stacks_with=["qwen-image/voxel"],
        status="proven",
        evidence=[{"note": "kept", "job": "j1", "issue": 42}],
        license="apache-2.0",
        tags=["style"],
    )

    def test_a_row_with_every_optional_field_is_unchanged(self, server):
        write(str(server.checkout / "loras"), "qwen-image/full", self.FULL)
        response = server.get("/api/loras", params={"model": QWEN})
        assert response.status_code == 200
        row = next(
            r for r in response.json()["loras"] if r["name"] == "qwen-image/full"
        )
        assert row == {
            "name": "qwen-image/full",
            "origin": "examples",
            "writable": False,
            **self.FULL,
        }
        # a stored int stays an int
        assert isinstance(row["scale"]["default"], int)

    def test_a_row_with_no_scale_and_a_null_workflow_is_unchanged(self, server):
        bare = entry(model_name="fal/Bare", workflow=None)
        write(str(server.checkout / "loras"), "qwen-image/bare", bare)
        rows = server.get("/api/loras", params={"model": QWEN}).json()["loras"]
        row = next(r for r in rows if r["name"] == "qwen-image/bare")
        assert row == {
            "name": "qwen-image/bare",
            "origin": "examples",
            "writable": False,
            **bare,
        }
        assert "scale" not in row

    def test_resolved_is_absent_without_a_model(self, server):
        assert "resolved" not in server.get("/api/loras").json()


def test_every_shipped_entry_loads_through_the_row_model():
    """Every entry under the repo's loras/ survives LoraRow unchanged in
    strict mode - the guard against a shipped field the model lacks."""
    from dw.server.api_models import STRICT, LoraRow

    assert STRICT
    root = os.path.join(os.path.dirname(os.path.dirname(__file__)), "loras")
    paths = sorted(
        os.path.join(folder, name)
        for folder, _dirs, names in os.walk(root)
        for name in names
        if name.endswith(".json")
    )
    assert paths, "no shipped LoRA entries found"
    for path in paths:
        with open(path) as file:
            stored = json.load(file)
        name = os.path.relpath(path, root).removesuffix(".json")
        row = {"name": name, "origin": "examples", "writable": False, **stored}
        dumped = LoraRow.model_validate(row).model_dump(mode="json", exclude_unset=True)
        assert dumped == row, name
