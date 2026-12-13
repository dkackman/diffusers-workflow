"""Which workspace an MCP session works in: chosen once, and carried by
every request it makes afterwards."""

import json
from pathlib import Path

import httpx
import pytest

from dw_mcp.client import DEFAULT_WORKSPACE, DwApiError, DwClient
from dw_mcp.workspaces import (
    PLUGIN_UPDATE_COMMANDS,
    create_workspace,
    delete_workspace,
    list_workspaces,
    plugin_current_from,
    use_workspace,
    server_info,
)


def listing(*names):
    return {
        "workspace_root": "/studio",
        "default": DEFAULT_WORKSPACE,
        "workspaces": [{"name": name, "default": name == "default"} for name in names],
    }


def recording(response=None, status=200):
    """A client that answers everything the same way, recording the requests
    it was asked to make."""
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(status, json=response if response is not None else {})

    return DwClient(transport=httpx.MockTransport(handler)), seen


class TestSelection:
    def test_the_default_sends_no_selector(self):
        """A session that has not chosen looks exactly like one from before
        workspaces existed."""
        client, seen = recording(listing("default"))
        list_workspaces(client)
        # the path is /api/workspaces, so check the query, not the string
        assert seen[0].url.params.get("workspace") is None

    def test_choosing_one_scopes_every_later_request(self):
        client, seen = recording(listing("default", "shots"))
        use_workspace(client, "shots")
        client.get_json("/api/workflows")
        assert "workspace=shots" in str(seen[-1].url)

    def test_the_environment_names_one(self, monkeypatch):
        monkeypatch.setenv("DW_MCP_WORKSPACE", "studio")
        client, seen = recording()
        client.get_json("/api/gallery")
        assert "workspace=studio" in str(seen[-1].url)

    def test_an_explicit_choice_beats_the_environment(self, monkeypatch):
        monkeypatch.setenv("DW_MCP_WORKSPACE", "studio")
        client = DwClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})),
            workspace="shots",
        )
        assert client.workspace == "shots"

    def test_an_unknown_name_is_refused_before_it_scopes_anything(self):
        client, _seen = recording(listing("default", "shots"))
        with pytest.raises(DwApiError, match="No workspace named"):
            use_workspace(client, "ghost")
        assert client.workspace == DEFAULT_WORKSPACE

    def test_the_listing_says_which_one_is_current(self):
        client, _seen = recording(listing("default", "shots"))
        use_workspace(client, "shots")
        assert list_workspaces(client)["current"] == "shots"

    def test_a_file_fetch_carries_the_selector_too(self):
        """get_output_image and friends read the /outputs route, which is
        workspace-scoped like everything else."""
        client, seen = recording(listing("default", "shots"))
        use_workspace(client, "shots")
        client.get_bytes_if("/outputs/still.png", lambda _type: True)
        assert "workspace=shots" in str(seen[-1].url)


class TestLifecycle:
    def test_creating_one_does_not_switch_to_it(self):
        client, seen = recording({"name": "shots"})
        create_workspace(client, "shots")
        assert seen[-1].method == "POST"
        assert client.workspace == DEFAULT_WORKSPACE

    def test_creating_one_says_it_did_not_switch(self):
        """A create-then-run sequence landed a five-shot job in the wrong
        workspace; the result now says where the session still is."""
        client, _ = recording({"name": "shots"})
        result = create_workspace(client, "shots")
        assert result["current"] == DEFAULT_WORKSPACE
        assert "use_workspace" in result["next"]

    def test_creating_one_names_no_server_folder(self):
        """GHSA-crqf-hw9p-r739: the server's answer carries the folders it
        made; the MCP result names the workspace only."""
        client, _ = recording(
            {
                "name": "shots",
                "default": False,
                "root": "/home/u/ws/shots",
                "workflows": "/home/u/ws/shots/workflows",
                "assets": "/home/u/ws/shots/assets",
                "outputs": "/home/u/ws/shots/outputs",
                "prompts": "/home/u/ws/prompts",
                "common_assets": "/home/u/ws/common/assets",
            }
        )
        result = create_workspace(client, "shots")
        assert set(result) == {"name", "default", "current", "next"}
        assert "/home/u" not in str(result)

    def test_creating_with_use_switches_to_it(self):
        client, _seen = recording(listing("default", "shots"))
        result = create_workspace(client, "shots", use=True)
        assert client.workspace == "shots"
        assert result["current"] == "shots"

    def test_deleting_refuses_until_the_cost_is_acknowledged(self):
        client, seen = recording({"detail": "would remove 12 files"}, status=409)
        with pytest.raises(DwApiError) as refusal:
            delete_workspace(client, "shots")
        # the refusal carries what the server said it would remove, so the
        # caller can decide rather than just being told no
        assert "12 files" in str(refusal.value)
        assert "acknowledged_cost=True" in str(refusal.value)
        assert seen[-1].url.params.get("acknowledged") is None

    def test_refusal_names_only_the_mcp_acknowledgement_param(self):
        # The server's own 409 names its HTTP query param (`acknowledged=true`,
        # dw/server/routes/library.py); an MCP caller has no such parameter and must not
        # be told to use it - only `acknowledged_cost=True` should appear (#437)
        client, seen = recording(
            {
                "detail": {
                    "message": "Deleting workspace 'shots' removes these "
                    "files permanently.",
                    "contents": {"outputs": {"files": 12, "bytes": 400}},
                }
            },
            status=409,
        )
        with pytest.raises(DwApiError) as refusal:
            delete_workspace(client, "shots")
        message = str(refusal.value)
        assert "acknowledged_cost=True" in message
        assert "acknowledged=true" not in message
        assert seen[-1].url.params.get("acknowledged") is None

    def test_deleting_a_nonexistent_one_carries_no_acknowledgement_instruction(self):
        # A 404 can never be fixed by acknowledging - the workspace does not
        # exist to delete - so the "call again with acknowledged_cost=True"
        # sentence must not be appended to it (#438)
        client, seen = recording({"detail": "No such workspace: ghost"}, status=404)
        with pytest.raises(DwApiError) as refusal:
            delete_workspace(client, "ghost")
        message = str(refusal.value)
        assert "No such workspace: ghost" in message
        assert "acknowledged_cost" not in message
        assert seen[-1].url.params.get("acknowledged") is None

    def test_a_coded_no_workspace_keeps_the_recovery_hint(self):
        client, _seen = recording(
            {"detail": {"code": "no_workspace", "message": "No such workspace: ghost"}},
            status=404,
        )
        with pytest.raises(DwApiError) as refusal:
            delete_workspace(client, "ghost")
        assert str(refusal.value) == (
            "No such workspace: ghost - list_workspaces shows what exists; "
            "use_workspace switches."
        )

    def test_deleting_the_default_workspace_carries_no_acknowledgement_instruction(
        self,
    ):
        # The server refuses this with 400, not 409 - also not something
        # acknowledging can fix
        client, _seen = recording(
            {"detail": "The default workspace cannot be deleted"}, status=400
        )
        with pytest.raises(DwApiError) as refusal:
            delete_workspace(client, "default")
        message = str(refusal.value)
        assert "cannot be deleted" in message
        assert "acknowledged_cost" not in message

    def test_deleting_the_current_one_falls_back_to_the_default(self):
        client, seen = recording(listing("default", "shots"))
        use_workspace(client, "shots")
        result = delete_workspace(client, "shots", acknowledged_cost=True)
        assert seen[-1].method == "DELETE"
        assert "acknowledged=true" in str(seen[-1].url)
        assert client.workspace == DEFAULT_WORKSPACE
        assert result["current"] == DEFAULT_WORKSPACE


class TestServerInfo:
    def test_default_workspace_returns_server_directories_unchanged(self):
        """When in the default workspace, directories come straight from
        /api/server and the workspace field is added."""

        def handler(request):
            if request.url.path == "/api/server":
                return httpx.Response(
                    200,
                    json={
                        "device": "cuda",
                        "version": "0.1.0",
                        "directories": {
                            "workflows": "/home/user/workflows",
                            "assets": "/home/user/assets",
                            "outputs": "/home/user/outputs",
                            "prompts": "/home/user/prompts",
                        },
                    },
                )
            return httpx.Response(200, json={})

        client = DwClient(transport=httpx.MockTransport(handler))
        result = server_info(client)

        assert result["workspace"] == DEFAULT_WORKSPACE
        assert result["directories"]["workflows"] == "/home/user/workflows"
        assert result["directories"]["assets"] == "/home/user/assets"
        assert result["directories"]["outputs"] == "/home/user/outputs"
        assert result["directories"]["prompts"] == "/home/user/prompts"
        assert result["device"] == "cuda"
        assert result["version"] == "0.1.0"

    def test_named_workspace_reads_its_directories_from_api_server(self):
        """/api/server answers for the workspace the request names (#389),
        so a named session's directories come from it alone - one request,
        and never the workspace listing."""
        seen = []

        def handler(request):
            seen.append((request.url.path, request.url.params.get("workspace")))
            if request.url.path == "/api/server":
                return httpx.Response(
                    200,
                    json={
                        "device": "cuda",
                        "version": "0.1.0",
                        "directories": {
                            "workflows": "/studio/shots/workflows",
                            "assets": "/studio/shots/assets",
                            "outputs": "/studio/shots/outputs",
                            "prompts": "/home/user/prompts",
                        },
                    },
                )
            if request.url.path == "/api/caches":
                return httpx.Response(200, json={"caches": []})
            raise AssertionError(f"unexpected request {request.url.path}")

        client = DwClient(transport=httpx.MockTransport(handler))
        client.workspace = "shots"
        result = server_info(client)

        assert seen == [("/api/server", "shots"), ("/api/caches", "shots")]
        assert result["workspace"] == "shots"
        assert result["directories"]["workflows"] == "/studio/shots/workflows"
        assert result["directories"]["prompts"] == "/home/user/prompts"
        assert result["device"] == "cuda"

    @staticmethod
    def info_client(caches_response):
        def handler(request):
            if request.url.path == "/api/server":
                return httpx.Response(200, json={"device": "cuda", "version": "0.1.0"})
            if request.url.path == "/api/caches":
                return caches_response
            raise AssertionError(f"unexpected request {request.url.path}")

        return DwClient(transport=httpx.MockTransport(handler))

    def test_caches_carry_only_the_size_fields(self):
        listing = {
            "caches": [
                {
                    "name": "inductor",
                    "root": "/home/user/.cache/dw/torchinductor",
                    "enabled": True,
                    "bytes": 1234,
                    "files": 5,
                    "last_used": 1700000000.0,
                    "clearable": True,
                    "cost_of_clearing": "recompiles",
                    "disk_free": 99,
                    "disk_total": 1000,
                }
            ]
        }
        client = self.info_client(httpx.Response(200, json=listing))

        result = server_info(client)

        assert result["caches"] == [
            {
                "name": "inductor",
                "bytes": 1234,
                "files": 5,
                "enabled": True,
                "clearable": True,
                "disk_free": 99,
            }
        ]

    def test_a_cache_with_entries_carries_only_their_count(self):
        listing = {
            "caches": [
                {
                    "name": "quantized",
                    "bytes": 300,
                    "files": 3,
                    "enabled": True,
                    "clearable": True,
                    "disk_free": 99,
                    "low_disk": False,
                    "entries": [{"id": "a" * 64}, {"id": "b" * 64}],
                }
            ]
        }
        client = self.info_client(httpx.Response(200, json=listing))

        [quantized] = server_info(client)["caches"]

        assert quantized["entry_count"] == 2
        assert "entries" not in quantized

    def test_cache_entries_lists_each_entry_on_request(self):
        entry = {
            "id": "a" * 64,
            "bytes": 100,
            "files": 2,
            "unreadable": False,
            "model": "org/m",
            "subfolder": "transformer",
            "component": "FluxTransformer2DModel",
            "created": 1.0,
            "last_hit": None,
            "extra": "dropped",
        }
        listing = {"caches": [{"name": "quantized", "bytes": 100, "entries": [entry]}]}
        client = self.info_client(httpx.Response(200, json=listing))

        [quantized] = server_info(client, cache_entries=True)["caches"]

        [listed] = quantized["entries"]
        assert listed["component"] == "FluxTransformer2DModel"
        assert listed["model"] == "org/m"
        assert listed["subfolder"] == "transformer"
        assert "extra" not in listed

    @pytest.mark.parametrize("status", [404, 500])
    def test_caches_omitted_when_the_listing_fails(self, status):
        client = self.info_client(httpx.Response(status, json={"detail": "no"}))

        result = server_info(client)

        assert "caches" not in result
        assert result["device"] == "cuda"
        assert result["version"] == "0.1.0"
        assert result["workspace"] == DEFAULT_WORKSPACE


class TestPluginBlock:
    """get_server_info's `plugin` block (#1535): the oldest plugin release
    that counts as current against this server, and the update commands."""

    @pytest.mark.parametrize(
        "version, floor",
        [
            ("0.22.0", "0.22.0"),
            ("0.22.3", "0.22.0"),
            ("1.4.2", "1.4.0"),
            # A pre-release's own minor hasn't shipped: the last one that could
            ("0.23.0-alpha.1", "0.22.0"),
            ("0.23.1-rc.2", "0.22.0"),
            ("2.5.0b1", "2.4.0"),
            # ... except on a .0 minor, where there is no earlier one to name
            ("1.0.0-alpha", "1.0.0"),
            ("0.0.1-alpha", "0.0.0"),
        ],
    )
    def test_the_floor_rule(self, version, floor):
        assert plugin_current_from(version) == floor

    @pytest.mark.parametrize("version", ["", "not-a-version", "dev", None, 23])
    def test_an_unparseable_version_has_no_floor(self, version):
        assert plugin_current_from(version) is None

    @staticmethod
    def client_at(version):
        server = {"device": "mps", "directories": {"workflows": "/w"}}
        if version is not None:
            server["version"] = version

        def handler(request):
            if request.url.path == "/api/server":
                return httpx.Response(200, json=server)
            if request.url.path == "/api/caches":
                return httpx.Response(200, json={"caches": []})
            raise AssertionError(f"unexpected request {request.url.path}")

        return DwClient(transport=httpx.MockTransport(handler))

    def test_the_block_is_merged_beside_workspace_and_caches(self):
        result = server_info(self.client_at("0.23.0-alpha.1"))

        assert result["plugin"] == {
            "current_from": "0.22.0",
            "update": list(PLUGIN_UPDATE_COMMANDS),
        }
        assert result["version"] == "0.23.0-alpha.1"
        assert result["device"] == "mps"
        assert result["directories"] == {"workflows": "/w"}
        assert result["workspace"] == DEFAULT_WORKSPACE
        assert result["caches"] == []

    def test_the_commands_are_a_copy(self):
        """A caller mutating one answer can't change the next one's."""
        first = server_info(self.client_at("0.22.0"))
        first["plugin"]["update"].clear()

        second = server_info(self.client_at("0.22.0"))

        assert second["plugin"]["update"] == list(PLUGIN_UPDATE_COMMANDS)

    def test_each_published_plugin_has_its_own_pair_under_its_name(self):
        """#1940: a `dw-remote` user must not be told to install `dw`, so
        every plugin the marketplace publishes gets a reinstall pair that
        follows the line naming it."""
        marketplace = Path(__file__).parents[1] / ".claude-plugin/marketplace.json"
        names = [p["name"] for p in json.loads(marketplace.read_text())["plugins"]]
        update = server_info(self.client_at("0.22.0"))["plugin"]["update"]

        for name in names:
            start = update.index(f"If you have {name}:")
            assert update[start + 1 : start + 3] == [
                f"/plugin uninstall {name}@diffusers-workflow",
                f"/plugin install {name}@diffusers-workflow",
            ]
        commands = [line for line in update if line.startswith("/")]
        assert len(commands) == 1 + 2 * len(names)

    @pytest.mark.parametrize("version", ["nightly", None])
    def test_no_block_when_the_version_will_not_parse(self, version):
        result = server_info(self.client_at(version))

        assert "plugin" not in result
        assert result["workspace"] == DEFAULT_WORKSPACE
        assert result["caches"] == []


class TestPerCallPin:
    """`workspace=` on an output-side tool: for this one call, without
    switching the session (#99). A job pinned there with
    `run_workflow(workspace=...)` is otherwise unreachable - its files
    resolve against the session's workspace and answer "does not exist"."""

    def pinned(self, call):
        client, seen = recording()
        call(client)
        return seen[-1].url

    def test_every_output_side_tool_carries_the_pin(self):
        from dw_mcp import assets, catalog, media

        calls = (
            lambda client: catalog.list_gallery(client, workspace="qa"),
            lambda client: catalog.get_gallery_metadata(
                client, "run/out.mp4", workspace="qa"
            ),
            lambda client: media.delete_output(client, "run/out.mp4", workspace="qa"),
            lambda client: assets.keep_output(
                client, "run/out.mp4", asset_name="shot.mp4", workspace="qa"
            ),
        )
        for call in calls:
            assert self.pinned(call).params.get("workspace") == "qa"

    def test_the_pin_reaches_the_outputs_route_too(self):
        """/outputs is a route, not an /api one, and streams rather than
        returning JSON - the two places a query parameter is easiest to
        drop."""
        from dw_mcp import media

        client, seen = recording()

        def handler(request):
            seen.append(request)
            return httpx.Response(
                200, content=b"hello", headers={"content-type": "text/plain"}
            )

        client = DwClient(transport=httpx.MockTransport(handler))
        media.get_output_text(client, "run/out.txt", workspace="qa")
        assert seen[-1].url.params.get("workspace") == "qa"

    def test_the_pin_does_not_switch_the_session(self):
        from dw_mcp import catalog

        client, seen = recording()
        catalog.list_gallery(client, workspace="qa")
        assert client.workspace == DEFAULT_WORKSPACE
        catalog.list_gallery(client)
        assert seen[-1].url.params.get("workspace") is None

    def test_the_pin_wins_over_the_session_s_own(self):
        from dw_mcp import catalog

        client, seen = recording()
        client.workspace = "shots"
        catalog.list_gallery(client, workspace="qa")
        assert seen[-1].url.params.get("workspace") == "qa"

    def test_naming_the_default_reaches_it_from_a_named_session(self):
        """The one spelling that cannot be a missing selector: a session in
        'shots' asking for the default sends none, which is what the server
        reads as its default."""
        from dw_mcp import catalog

        client, seen = recording()
        client.workspace = "shots"
        catalog.list_gallery(client, workspace=DEFAULT_WORKSPACE)
        assert seen[-1].url.params.get("workspace") is None


class TestMountedPinWarning:
    """dw.serve --mcp shares one DwClient across every connected agent
    (#298) - there is no per-session pin there. use_workspace and
    create_workspace(use=True) cannot stop another client's call from
    landing between this session's calls, but they can say so when a pin
    that was not the default is about to move."""

    def test_switching_away_from_a_named_pin_warns_when_mounted(self):
        client, _seen = recording(listing("default", "shots", "qa"))
        client.mounted = True
        use_workspace(client, "shots")
        result = use_workspace(client, "qa")
        assert "warning" in result
        assert "shots" in result["warning"]
        assert "qa" in result["warning"]

    def test_switching_from_the_default_does_not_warn(self):
        client, _seen = recording(listing("default", "shots"))
        client.mounted = True
        result = use_workspace(client, "shots")
        assert "warning" not in result

    def test_unmounted_clients_never_warn(self):
        """The local stdio server is one process per session - the pin is
        already session-scoped there, so the warning would be noise."""
        client, _seen = recording(listing("default", "shots", "qa"))
        use_workspace(client, "shots")
        result = use_workspace(client, "qa")
        assert "warning" not in result

    def test_switching_to_the_same_workspace_does_not_warn(self):
        client, _seen = recording(listing("default", "shots"))
        client.mounted = True
        use_workspace(client, "shots")
        result = use_workspace(client, "shots")
        assert "warning" not in result

    def test_create_with_use_warns_the_same_way(self):
        client, _seen = recording({"name": "qa"})
        client.mounted = True
        client.workspace = "shots"
        result = create_workspace(client, "qa", use=True)
        assert client.workspace == "qa"
        assert result["current"] == "qa"
        assert "warning" in result
        assert "shots" in result["warning"]

    def test_create_without_use_never_warns(self):
        client, _seen = recording({"name": "qa"})
        client.mounted = True
        client.workspace = "shots"
        result = create_workspace(client, "qa")
        assert "warning" not in result


def test_workspace_listing_clips_notes():
    body = {
        "workspaces": [{"name": "w", "default": True, "usage": {}, "note": "x" * 500}]
    }
    client = DwClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    )
    entry = list_workspaces(client)["workspaces"][0]
    assert len(entry["note"]) == 201 and entry["note_truncated"] is True
