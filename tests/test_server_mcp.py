"""MCP over Streamable HTTP, mounted inside dw.serve at /mcp."""

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("mcp", reason="the mcp extra is not installed")

from dw.server.app import create_app  # noqa: E402
from dw.server.jobs import JobManager  # noqa: E402

from tests.test_mcp_server import EXPECTED_TOOLS  # noqa: E402
from tests.test_server import ScriptedWorkerManager, success_script  # noqa: E402

INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}
MCP_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}


def sse_messages(text):
    """The JSON-RPC messages of a text/event-stream reply, in order."""
    import json

    return [
        json.loads(line[len("data:") :])
        for line in text.splitlines()
        if line.startswith("data:") and line[len("data:") :].strip()
    ]


def make_app(tmp_path, token=None, mcp=True):
    workflow_dir = tmp_path / "workflows"
    workflow_dir.mkdir(exist_ok=True)
    manager = JobManager(
        str(tmp_path / "outputs"),
        worker_manager=ScriptedWorkerManager(success_script),
        history_path=str(tmp_path / "jobs.sqlite"),
    )
    return create_app(
        workflow_dir=str(workflow_dir),
        output_dir=str(tmp_path / "outputs"),
        job_manager=manager,
        prompt_dir=str(tmp_path / "prompts"),
        host="0.0.0.0",
        token=token,
        mcp=mcp,
        port=8765,
    )


@pytest.mark.parametrize(
    "host,expected",
    [
        ("0.0.0.0", "http://127.0.0.1:8765"),
        ("::", "http://127.0.0.1:8765"),
        ("localhost", "http://127.0.0.1:8765"),
        ("10.0.0.5", "http://10.0.0.5:8765"),
        ("fd00::5", "http://[fd00::5]:8765"),
        ("gpu-box.local", "http://gpu-box.local:8765"),
    ],
)
def test_the_mounted_tools_reach_the_address_the_server_is_bound_to(host, expected):
    """uvicorn on `--host 100.x.y.z` listens on that address alone, so a
    loopback client would get connection refused there - only a wildcard or
    loopback bind is reachable at 127.0.0.1. An IPv6 literal is bracketed."""
    from dw.server.mcp_mount import build_mcp_app

    _asgi, _server, client = build_mcp_app(host=host, port=8765, token=None)
    try:
        assert client.base_url == expected
    finally:
        client.close()


def test_mcp_is_not_mounted_by_default(tmp_path):
    app = make_app(tmp_path, mcp=False)
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/api/health").json()["mcp"] is False
        assert "mcp" not in {route.name for route in app.routes}
        # nothing under /mcp: the request falls through to whatever else
        # claims the path - the SPA catch-all answers a POST with 405, and
        # a build without the SPA has nothing there at all
        assert client.post(
            "/mcp", json=INITIALIZE, headers=MCP_HEADERS
        ).status_code in (404, 405)


def test_mcp_mount_answers_initialize(tmp_path):
    app = make_app(tmp_path)
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/api/health").json()["mcp"] is True
        response = client.post(
            "/mcp", json=INITIALIZE, headers=MCP_HEADERS, follow_redirects=False
        )
        assert response.status_code == 200, response.text
        # The mount answers in SSE (json_response=False): a long wait's
        # progress heartbeat rides the stream ahead of the result
        assert response.headers["content-type"].startswith("text/event-stream")
        body = sse_messages(response.text)[-1]
        assert body["result"]["serverInfo"]["name"] == "diffusers-workflow"


def test_mcp_mount_answers_the_trailing_slash_spelling_too(tmp_path):
    """`/mcp` is what the docs configure; `/mcp/` is what a client that
    normalizes the URL may send. Both must answer without a redirect."""
    app = make_app(tmp_path)
    with TestClient(app, base_url="http://localhost") as client:
        response = client.post(
            "/mcp/", json=INITIALIZE, headers=MCP_HEADERS, follow_redirects=False
        )
        assert response.status_code == 200, response.text


def test_mcp_mount_is_gated_by_the_bearer_token(tmp_path):
    app = make_app(tmp_path, token="s3cr3t")
    with TestClient(app, base_url="http://localhost") as client:
        assert (
            client.post("/mcp", json=INITIALIZE, headers=MCP_HEADERS).status_code == 401
        )
        assert (
            client.post("/mcp/", json=INITIALIZE, headers=MCP_HEADERS).status_code
            == 401
        )
        wrong = {**MCP_HEADERS, "Authorization": "Bearer nope"}
        assert client.post("/mcp", json=INITIALIZE, headers=wrong).status_code == 401
        # never as a query parameter - that allowance is for <img>/<a> only
        assert (
            client.post(
                "/mcp?token=s3cr3t", json=INITIALIZE, headers=MCP_HEADERS
            ).status_code
            == 401
        )
        right = {**MCP_HEADERS, "Authorization": "Bearer s3cr3t"}
        assert client.post("/mcp", json=INITIALIZE, headers=right).status_code == 200
        # a lookalike path must not reach the tool surface behind the gate,
        # which covers "/mcp" and "/mcp/..." only
        assert client.post("/mcpfoo", json=INITIALIZE, headers=right).status_code != 200


@pytest.mark.asyncio
async def test_a_real_mcp_client_lists_every_tool_over_http(tmp_path):
    """The SDK's own client, speaking Streamable HTTP into the mounted app
    in-process, sees the same tool surface the stdio server exposes."""
    import httpx2
    from mcp.client.session import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    app = make_app(tmp_path, token="s3cr3t")
    # TestClient drives the lifespan (the MCP session manager); the SDK
    # client rides an ASGI transport straight into the same app object.
    with TestClient(app, base_url="http://localhost"):
        http = httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app),
            base_url="http://localhost",
            headers={"Authorization": "Bearer s3cr3t"},
        )
        async with http:
            async with streamable_http_client(
                "http://localhost/mcp", http_client=http
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    tools = await session.list_tools()
    assert {t.name for t in tools.tools} == EXPECTED_TOOLS


def test_the_first_progress_event_crosses_the_middleware_before_the_result(
    tmp_path, monkeypatch
):
    """The streaming pin (#1930): a heartbeat is only worth sending if it
    reaches the client while the wait is still waiting. dw.server.app's bearer
    and Origin middleware are BaseHTTPMiddleware, which could hold the SSE
    reply until the tool returns. Here the job only completes once the test
    has *received* a progress chunk through that middleware, so a buffered
    reply never sees completion: the wait times out still running."""
    import json
    import threading

    import anyio
    import httpx

    import dw_mcp.client
    from dw_mcp import diagnose

    released = threading.Event()

    def jobs(request):
        if request.url.path != "/api/jobs/job-1":
            return httpx.Response(404, json={"detail": "unrouted"})
        status = "succeeded" if released.is_set() else "running"
        return httpx.Response(200, json={"id": "job-1", "status": status})

    real_client = dw_mcp.client.DwClient

    def fake_client(**kwargs):
        return real_client(**kwargs, transport=httpx.MockTransport(jobs))

    monkeypatch.setattr(dw_mcp.client, "DwClient", fake_client)
    monkeypatch.setattr(diagnose, "WAIT_POLL_SECONDS", 0.05)
    app = make_app(tmp_path, token="s3cr3t")

    call = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {
            "name": "wait_for_job",
            "arguments": {"job_id": "job-1", "timeout_seconds": 5},
            "_meta": {"progressToken": "pin"},
        },
    }
    headers = {
        **MCP_HEADERS,
        "Authorization": "Bearer s3cr3t",
        "mcp-protocol-version": "2025-06-18",
    }
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/mcp",
        "raw_path": b"/mcp",
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"host", b"localhost"),
            *((k.lower().encode(), v.encode()) for k, v in headers.items()),
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("localhost", 8765),
    }
    body = json.dumps(call).encode()
    chunks = []
    status = []

    async def drive():
        delivered = False

        async def receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            await anyio.sleep_forever()

        async def send(message):
            if message["type"] == "http.response.start":
                status.append(message["status"])
            elif message["type"] == "http.response.body":
                chunk = message.get("body", b"")
                chunks.append(chunk)
                if b"notifications/progress" in chunk:
                    released.set()

        with anyio.fail_after(15):
            await app(scope, receive, send)

    with TestClient(app, base_url="http://localhost") as client:
        client.portal.call(drive)

    assert status == [200]
    messages = [m for c in chunks for m in sse_messages(c.decode())]
    methods = [m.get("method") or "result" for m in messages]
    assert methods[0] == "notifications/progress", methods
    assert methods[-1] == "result", methods
    first = messages[0]["params"]
    assert first["progressToken"] == "pin" and first["total"] == 5
    result = json.loads(messages[-1]["result"]["content"][0]["text"])
    # completion only follows a progress chunk the client already holds
    assert result["status"] == "succeeded", result


def test_download_output_says_it_writes_on_the_server_side():
    """Over /mcp the tool runs on the GPU box; the description has to say so
    or an agent on another machine will look for the file locally."""
    import asyncio

    from dw_mcp.client import DwClient
    from dw_mcp.server import build_server

    server = build_server(DwClient())
    tools = asyncio.run(server.list_tools())
    description = next(t.description for t in tools if t.name == "download_output")
    assert "machine running the MCP server" in description
