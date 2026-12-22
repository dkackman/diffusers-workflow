"""#2047: get_workflow pins one call to a workspace."""

from dw_mcp import catalog


class FakeClient:
    def __init__(self):
        self.calls = []

    def get_json(self, path, params=None, workspace=None, headers=None):
        self.calls.append((path, workspace))
        return {"observed": None, "name": "x"}


def test_workspace_reaches_every_request():
    client = FakeClient()
    catalog.get_workflow(client, "bench/probe", workspace="bench")
    assert len(client.calls) == 2
    assert all(ws == "bench" for _, ws in client.calls)


def test_variables_only_workspace():
    client = FakeClient()
    catalog.get_workflow(client, "bench/probe", variables_only=True, workspace="bench")
    assert client.calls[0][1] == "bench"
