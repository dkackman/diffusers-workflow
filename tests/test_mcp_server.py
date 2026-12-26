"""The assembled MCP server: what a client actually sees when it connects."""

import base64
import inspect
import json
import os
import tempfile

import httpx
import pytest

pytest.importorskip("mcp", reason="the mcp extra is not installed")

from dw.ledger import MAX_WHY_LENGTH  # noqa: E402
from dw_mcp import authoring, catalog, diagnose, media, models, prompts  # noqa: E402
from dw_mcp.client import DwClient  # noqa: E402
from dw_mcp.server import build_server  # noqa: E402

EXPECTED_TOOLS = {
    "list_guides",
    "list_loras",
    "save_lora",
    "recommend_loras",
    "get_guide",
    "list_workflows",
    "get_workflow",
    "get_schema",
    "list_pipelines",
    "get_pipeline_signature",
    "list_classes",
    "get_class",
    "list_tasks",
    "get_task",
    "list_models",
    "get_memory",
    "clear_memory",
    "get_health",
    "get_server_info",
    "get_preferences",
    "list_jobs",
    "list_gallery",
    "get_gallery_metadata",
    "get_output_image",
    "get_output_audio",
    "get_output_frames",
    "validate_workflow",
    "save_workflow",
    "delete_workflow",
    "run_workflow",
    "get_job",
    "get_job_workflow",
    "get_job_events",
    "wait_for_job",
    "cancel_job",
    "rerun_job",
    "move_job",
    "export_job",
    "download_model",
    "list_downloads",
    "cancel_download",
    "delete_model",
    "get_diffusers_state",
    "update_diffusers",
    "list_prompts",
    "get_prompt",
    "get_prompt_schema",
    "save_prompt",
    "delete_prompt",
    "list_enhancers",
    "enhance_prompt",
    "get_output_text",
    "assess_output",
    "compare_outputs",
    "download_output",
    "delete_output",
    "list_assets",
    "upload_asset",
    "keep_output",
    "set_note",
    "delete_asset",
    "list_workspaces",
    "use_workspace",
    "copy_to_workspace",
    "create_workspace",
    "delete_workspace",
    "get_request",
    "set_request",
    "delete_request",
}

READ_ONLY_TOOLS = EXPECTED_TOOLS - {
    "set_request",
    "delete_request",
    "clear_memory",
    "save_workflow",
    "delete_workflow",
    "run_workflow",
    "cancel_job",
    "rerun_job",
    "move_job",
    "export_job",
    "download_model",
    "cancel_download",
    "delete_model",
    "update_diffusers",
    "save_prompt",
    "save_lora",
    "delete_prompt",
    "enhance_prompt",
    "download_output",
    "delete_output",
    "upload_asset",
    "keep_output",
    "set_note",
    "delete_asset",
    "use_workspace",
    "copy_to_workspace",
    "create_workspace",
    "delete_workspace",
}

DESTRUCTIVE_TOOLS = {
    "save_workflow",
    "delete_workflow",
    "delete_model",
    "save_prompt",
    "delete_prompt",
    "download_output",
    "delete_output",
    "delete_asset",
    "delete_request",
}

# Tools that refuse until the caller passes acknowledged_cost=true. The
# annotations are a hint a client may or may not surface; this flag is the
# floor that holds on every client, so which tools carry it is pinned here.
GATED_TOOLS = {
    "run_workflow",
    "rerun_job",
    "download_model",
    "delete_model",
    "update_diffusers",
    "enhance_prompt",
}

# a real 1x1 PNG, so the image handler can actually decode it
PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
    b"\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01"
    b"\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


def server_over(handler):
    client = DwClient(transport=httpx.MockTransport(handler))
    return build_server(client)


def ok(body):
    def handler(request):
        return httpx.Response(200, json=body)

    return handler


async def tools_of(server):
    return {tool.name: tool for tool in await server.list_tools()}


def _text_of(result):
    """2.x call_tool returns a CallToolResult; the payload is its content."""
    return [getattr(item, "text", "") for item in result.content]


@pytest.mark.asyncio
async def test_every_designed_tool_is_registered():
    tools = await tools_of(server_over(ok({})))

    assert set(tools) == EXPECTED_TOOLS


@pytest.mark.asyncio
async def test_every_tool_has_a_description():
    tools = await tools_of(server_over(ok({})))

    missing = [
        name for name, tool in tools.items() if not (tool.description or "").strip()
    ]
    assert missing == []


@pytest.mark.asyncio
async def test_descriptions_carry_no_docstring_indentation():
    """The SDK ships `fn.__doc__` verbatim. Python 3.13+ strips a docstring's
    common indentation at compile time; 3.12 keeps it, so every continuation
    line reached the agent with eight leading spaces - about 1_100 tokens of
    the resident surface on the interpreter most servers run, invisible to a
    test run on a newer one."""
    tools = await tools_of(server_over(ok({})))

    indented = {
        name: line
        for name, tool in tools.items()
        for line in (tool.description or "").splitlines()
        if line[:1].isspace()
    }
    assert indented == {}


@pytest.mark.asyncio
async def test_read_only_tools_are_annotated_read_only():
    tools = await tools_of(server_over(ok({})))

    for name in READ_ONLY_TOOLS:
        assert tools[name].annotations is not None, name
        assert tools[name].annotations.read_only_hint is True, name


@pytest.mark.asyncio
async def test_writing_tools_are_not_annotated_read_only():
    tools = await tools_of(server_over(ok({})))

    for name in EXPECTED_TOOLS - READ_ONLY_TOOLS:
        assert tools[name].annotations.read_only_hint is not True, name


@pytest.mark.asyncio
async def test_overwriting_tools_are_annotated_destructive():
    tools = await tools_of(server_over(ok({})))

    for name in DESTRUCTIVE_TOOLS:
        assert tools[name].annotations.destructive_hint is True, name


@pytest.mark.asyncio
async def test_no_tool_claims_an_open_world():
    """Every tool talks to one known local server and nothing else."""
    tools = await tools_of(server_over(ok({})))

    for name, tool in tools.items():
        # recommend_loras queries the Hugging Face Hub, and says so.
        assert tool.annotations.open_world_hint is (name == "recommend_loras"), name


@pytest.mark.asyncio
async def test_no_tool_exposes_base_dir():
    tools = await tools_of(server_over(ok({})))

    for name, tool in tools.items():
        assert "base_dir" not in json.dumps(tool.input_schema), name


@pytest.mark.asyncio
async def test_run_workflow_and_delete_output_take_the_turn_saving_parameters():
    """Almost every run is followed by a wait, and most deletes are of the
    run a job just wrote; each is a whole tool turn for an unattended agent.
    `wait_seconds` folds the first wait into the run, `job_id` deletes the
    run without a gallery listing to find its name, and neither is required
    - a caller from before either existed sees the same defaults."""
    tools = await tools_of(server_over(ok({})))

    run = tools["run_workflow"].input_schema
    assert run["properties"]["wait_seconds"]["default"] == 0
    assert "wait_seconds" not in run.get("required", [])
    assert "wait_for_job" in tools["run_workflow"].description

    delete = tools["delete_output"].input_schema
    assert "job_id" in delete["properties"]
    assert "name" not in delete.get("required", [])
    assert "job_id" in tools["delete_output"].description


@pytest.mark.asyncio
async def test_run_workflow_advertises_its_cost():
    """The description is what an agent reads before spending GPU minutes."""
    tools = await tools_of(server_over(ok({})))

    description = tools["run_workflow"].description
    assert "costs gpu time" in description.lower()
    assert "acknowledged_cost" in description


@pytest.mark.asyncio
async def test_an_unreachable_server_reports_how_to_start_it():
    def refusing(request):
        raise httpx.ConnectError("refused", request=request)

    server = server_over(refusing)

    with pytest.raises(Exception) as caught:
        await server.call_tool("get_health", {})

    assert "dw-serve" in str(caught.value)


@pytest.mark.asyncio
async def test_a_crop_is_cut_and_reported():
    import io
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (2048, 1024), (1, 2, 3)).save(buffer, format="PNG")
    body = buffer.getvalue()

    def serving_png(request):
        # What the server's image route answers for this crop
        assert request.url.params["crop"] == "1000,500,300,200"
        return httpx.Response(
            200,
            content=body,
            headers={
                "content-type": "image/png",
                "x-dw-original-size": "2048,1024",
                "x-dw-crop": "1000,500,300,200",
                "x-dw-returned-size": "300,200",
            },
        )

    server = server_over(serving_png)

    result = await server.call_tool(
        "get_output_image", {"name": "out.png", "crop": [1000, 500, 300, 200]}
    )

    text = result.content[1].text
    assert "crop: [1000, 500, 300, 200]" in text
    assert "returned_size: [300, 200]" in text


@pytest.mark.asyncio
async def test_an_image_comes_back_as_an_image_block():
    def serving_png(request):
        return httpx.Response(
            200, content=PNG_1X1, headers={"content-type": "image/png"}
        )

    server = server_over(serving_png)

    result = await server.call_tool("get_output_image", {"name": "out.png"})

    image_block = result.content[0]
    assert image_block.type == "image"
    assert image_block.mime_type.startswith("image/")
    assert image_block.data

    text_block = result.content[1]
    assert text_block.type == "text"
    assert "out.png" in text_block.text
    assert "original_size" in text_block.text
    assert "returned_size" in text_block.text
    assert "bytes" in text_block.text


@pytest.mark.asyncio
async def test_a_seam_tile_text_part_names_its_frame_and_time():
    """A seam tile's label ("seam 1: a | b") carries no frame or time on its
    own - unlike an `at`/`count` tile, whose label embeds them - so the text
    part has to add them itself or an agent reading it cannot tell which
    frames it is looking at (#193)."""

    def serving_seam(request):
        return httpx.Response(
            200,
            json={
                "name": "cut.mp4",
                "frame_count": 48,
                "fps": 24.0,
                "width": 64,
                "height": 32,
                "tiles": [
                    {
                        "label": "seam 1: a | b",
                        "frame": 24,
                        "seconds": 1.0,
                        "difference": 12.5,
                        "data": base64.b64encode(PNG_1X1).decode("ascii"),
                        "mime_type": "image/png",
                        "width": 64,
                        "height": 32,
                    }
                ],
            },
        )

    server = server_over(serving_seam)

    result = await server.call_tool(
        "get_output_frames", {"name": "cut.mp4", "seams": [1]}
    )

    text_block = result.content[-1]
    assert text_block.type == "text"
    assert "seam 1: a | b" in text_block.text
    assert "frame 24" in text_block.text
    assert "1.00s" in text_block.text
    assert "difference: 12.5" in text_block.text


@pytest.mark.asyncio
async def test_a_contact_sheet_text_part_locates_every_cell():
    """A contact sheet's tile carries `frames` - the index of every cell -
    but the text part printed only the first ("frame 0 @ 0.00s"), so an
    agent could not name the moment a cell showed. Each cell is listed
    with its frame and its time from the clip's fps (#193 review)."""

    def serving_sheet(request):
        return httpx.Response(
            200,
            json={
                "name": "shot.mp4",
                "frame_count": 48,
                "fps": 6.0,
                "width": 64,
                "height": 32,
                "tiles": [
                    {
                        "label": "contact sheet, 3 frames",
                        "frame": 0,
                        "seconds": 0.0,
                        "frames": [0, 23, 47],
                        "data": base64.b64encode(PNG_1X1).decode("ascii"),
                        "mime_type": "image/png",
                        "width": 64,
                        "height": 32,
                    }
                ],
            },
        )

    server = server_over(serving_sheet)

    result = await server.call_tool(
        "get_output_frames", {"name": "shot.mp4", "count": 3}
    )

    text = result.content[-1].text
    assert "contact sheet, 3 frames" in text
    assert "frames: 0 (0.00s), 23 (3.83s), 47 (7.83s)" in text


@pytest.mark.asyncio
async def test_hear_adds_audio_content_after_each_tiles_image():
    def handler(request):
        if request.url.path.endswith("/frames"):
            return httpx.Response(
                200,
                json={
                    "name": "shot.mp4",
                    "frame_count": 48,
                    "fps": 24.0,
                    "tiles": [
                        {
                            "label": "00:01.0 (frame 24)",
                            "frame": 24,
                            "seconds": 1.0,
                            "data": base64.b64encode(PNG_1X1).decode("ascii"),
                            "mime_type": "image/png",
                            "width": 64,
                            "height": 32,
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            content=b"RIFF" + b"\0" * 64,
            headers={
                "content-type": "audio/wav",
                "x-dw-duration": "2.0",
                "x-dw-excerpt-start": "0.0",
                "x-dw-excerpt-duration": "2.0",
            },
        )

    server = server_over(handler)

    result = await server.call_tool(
        "get_output_frames", {"name": "shot.mp4", "at": [1.0], "hear": 2.0}
    )

    assert [part.type for part in result.content] == ["image", "audio", "text"]
    assert "hear: 2.0s around each moment" in result.content[-1].text


@pytest.mark.asyncio
async def test_the_media_tool_descriptions_say_what_they_hand_back():
    """`boundaries` is each later shot's start frame - the route refuses 0 -
    and audio arrives in its own encoding only when an audio file is served
    whole, WAV otherwise."""
    server = server_over(ok({}))
    tools = await tools_of(server)

    frames = tools["get_output_frames"].description
    assert "later shot" in frames
    assert "each shot's start frame" not in frames
    audio = tools["get_output_audio"].description
    assert "WAV" in audio and "own encoding" in audio
    assert "`spectrogram=true`" in audio


@pytest.mark.asyncio
async def test_get_output_audio_points_at_the_loop_for_transcription():
    """#376: the transcription walkthrough lives in WORKFLOW_GUIDE's "The
    loop", step 6; the resident description keeps one sentence and a pointer,
    so the procedure does not creep back in as a third copy."""
    tools = await tools_of(server_over(ok({})))
    audio = tools["get_output_audio"].description
    assert '"The loop"' in audio
    assert "transcrib" in audio
    assert "transcribe-audio" not in audio


async def audio_reply(headers, **arguments):
    """The content blocks of one get_output_audio call, and the path it asked."""
    asked = []

    def handler(request):
        asked.append(request.url.path)
        return httpx.Response(200, content=b"bytes", headers=headers)

    result = await server_over(handler).call_tool(
        "get_output_audio", {"name": "clip.wav", **arguments}
    )
    return result.content, asked


@pytest.mark.asyncio
async def test_a_spectrogram_reply_is_a_picture_and_its_text_alone():
    """#2215: for a client that cannot play audio, so no audio block; the text
    says what the picture shows and what it cannot."""
    from tests.test_mcp_media import SPECTROGRAM_HEADERS

    blocks, asked = await audio_reply(SPECTROGRAM_HEADERS, spectrogram=True)

    assert asked == ["/api/gallery/clip.wav/spectrogram"]
    assert [block.type for block in blocks] == ["image", "text"]
    assert blocks[0].mime_type == "image/png"
    text = blocks[1].text
    assert "span: 3.0s from 5.0s of 10.0s" in text
    assert "30 to 20000 Hz" in text and "-90 to -10 dB" in text
    assert "channels: 2" in text
    assert "it does not identify them" in text and "ask the user to listen" in text
    assert "silent" not in text

    blocks, _ = await audio_reply(
        {**SPECTROGRAM_HEADERS, "x-dw-silent": "true"}, spectrogram=True
    )
    assert "silent: this span holds no signal" in blocks[1].text


@pytest.mark.asyncio
async def test_the_audio_reply_is_the_same_without_a_spectrogram():
    headers = {"content-type": "audio/wav", "x-dw-duration": "2.0"}
    default, asked = await audio_reply(headers)
    explicit, _ = await audio_reply(headers, spectrogram=False)

    assert asked == ["/api/gallery/clip.wav/audio"]
    assert [block.type for block in default] == ["audio", "text"]
    assert default == explicit
    assert "Shows sustained tones" not in default[1].text


def test_the_loop_carries_the_transcription_procedure():
    """The other half of #376's move: the pointer from get_output_audio
    resolves to a section that names the template and the read tool. Since
    #609 that template is check-script, which compares the take to its
    script, in place of transcribing and reading by eye."""
    from dw.server import guides

    # "The loop" is a ### subsection; get_guide resolves ## sections.
    section = guides.get_guide(
        "workflows", section="Authoring a workflow from an agent"
    )["content"]
    loop = section.split("### The loop", 1)[1].split("\n### ", 1)[0]
    content = loop.split("\n6. ", 1)[1].split("\n7. ", 1)[0]
    assert "templates/check-script" in content
    assert "templates/transcribe-audio" not in content
    assert "get_output_text" in content
    assert "delete_output(job_id=" in content


@pytest.mark.asyncio
async def test_the_frames_tool_says_where_boundaries_come_from():
    """A joined output's seams come from the shots its run recorded (#385);
    the tool has to say so, and say what to pass for a file with none, or
    `seams` is a parameter nobody can fill in."""
    server = server_over(ok({}))
    tools = await tools_of(server)
    text = tools["get_output_frames"].description
    assert "media.shots" in text
    assert "boundaries" in text


# Every tool, the arguments a client would send, and the one API call it is
# expected to make. This is the wiring: a tool bound to the wrong handler or
# handed its arguments in the wrong order shows up here and nowhere else.
def _a_file_to_upload():
    """A real file on disk: upload_asset reads it before it calls out, so
    the wiring test needs one that exists."""
    path = os.path.join(tempfile.mkdtemp(), "iris.png")
    with open(path, "wb") as handle:
        handle.write(b"png-bytes")
    return path


# What POST /api/gallery/compare answers for two outputs, one measured
COMPARE_BODY = {
    "image": {
        "data": base64.b64encode(PNG_1X1).decode("ascii"),
        "mime_type": "image/png",
        "width": 1,
        "height": 1,
    },
    "downscaled_to": None,
    "baseline": "a.mp4",
    "region": "full frame",
    "fps_differs": False,
    "columns": [{"moment": "frame:0", "frame": 0}],
    "rows": [],
    "metrics": [
        {
            "name": "b.mp4",
            "row": 1,
            "reason": None,
            "cells": [
                {"psnr_db": 31.2, "ssim": 0.91, "mean_abs_diff": 2.5, "reason": None}
            ],
            "psnr_db": {"mean": 31.2, "min": 31.2, "max": 31.2},
            "ssim": {"mean": 0.91, "min": 0.91, "max": 0.91},
            "mean_abs_diff": {"mean": 2.5, "min": 2.5, "max": 2.5},
        }
    ],
    "notes": [],
}


TOOL_WIRING = [
    ("list_guides", {}, "GET", "/api/guides"),
    (
        "get_guide",
        {"name": "tasks", "section": "Speech Generation"},
        "GET",
        "/api/guides/tasks",
    ),
    ("list_workflows", {}, "GET", "/api/workflows"),
    ("get_workflow", {"name": "w"}, "GET", "/api/workflows/w"),
    ("get_schema", {}, "GET", "/api/schema"),
    ("list_pipelines", {}, "GET", "/api/pipelines"),
    (
        "get_pipeline_signature",
        {"name": "FluxPipeline"},
        "GET",
        "/api/pipelines/FluxPipeline",
    ),
    ("list_classes", {"kind": "models"}, "GET", "/api/classes"),
    (
        "get_class",
        {"name": "FluxTransformer2DModel"},
        "GET",
        "/api/classes/FluxTransformer2DModel",
    ),
    ("list_tasks", {}, "GET", "/api/tasks"),
    ("get_task", {"command": "resize"}, "GET", "/api/tasks/resize"),
    ("list_models", {}, "GET", "/api/models"),
    ("get_memory", {}, "GET", "/api/memory"),
    ("clear_memory", {}, "POST", "/api/memory/clear"),
    ("get_health", {}, "GET", "/api/health"),
    ("get_server_info", {}, "GET", "/api/server"),
    ("get_preferences", {}, "GET", "/api/preferences"),
    ("list_jobs", {}, "GET", "/api/jobs"),
    ("list_gallery", {"limit": 5}, "GET", "/api/gallery"),
    (
        "get_gallery_metadata",
        {"name": "out.png"},
        "GET",
        "/api/gallery/out.png/metadata",
    ),
    ("get_output_image", {"name": "out.png"}, "GET", "/api/gallery/out.png/image"),
    ("get_output_audio", {"name": "out.wav"}, "GET", "/api/gallery/out.wav/audio"),
    (
        "get_output_frames",
        {"name": "out.mp4", "count": 2},
        "GET",
        "/api/gallery/out.mp4/frames",
    ),
    ("validate_workflow", {"workflow": {"id": "w"}}, "POST", "/api/validate"),
    (
        "save_workflow",
        {"name": "w", "workflow": {"id": "w"}},
        "PUT",
        "/api/workflows/w",
    ),
    ("delete_workflow", {"name": "w"}, "DELETE", "/api/workflows/w"),
    (
        "run_workflow",
        {"workflow_path": "w.json", "acknowledged_cost": True},
        "POST",
        "/api/jobs",
    ),
    ("get_job", {"job_id": "j1"}, "GET", "/api/jobs/j1"),
    ("get_job_workflow", {"job_id": "j1"}, "GET", "/api/jobs/j1/workflow"),
    ("get_job_events", {"job_id": "j1"}, "GET", "/api/jobs/j1/event-log"),
    (
        # timeout_seconds=0 keeps this to the single poll the wiring test
        # expects: wait_for_job has no route of its own, it reuses get_job's.
        # Its polling loop across several calls is exercised separately in
        # test_mcp_diagnose.py, with WAIT_POLL_SECONDS shrunk so the tests
        # stay fast.
        "wait_for_job",
        {"job_id": "j1", "timeout_seconds": 0},
        "GET",
        "/api/jobs/j1",
    ),
    ("cancel_job", {"job_id": "j1"}, "POST", "/api/jobs/j1/cancel"),
    (
        "rerun_job",
        {"job_id": "j1", "acknowledged_cost": True},
        "POST",
        "/api/jobs/j1/rerun",
    ),
    ("move_job", {"job_id": "j1", "direction": "up"}, "POST", "/api/jobs/j1/move"),
    ("export_job", {"job_id": "j1"}, "POST", "/api/jobs/j1/export"),
    (
        "download_model",
        {"repo_id": "org/model", "acknowledged_cost": True},
        "POST",
        "/api/models/download",
    ),
    ("list_downloads", {}, "GET", "/api/models/downloads"),
    (
        "cancel_download",
        {"download_id": "d1"},
        "POST",
        "/api/models/downloads/d1/cancel",
    ),
    (
        "delete_model",
        {"repo": "org/model", "acknowledged_cost": True},
        "DELETE",
        "/api/models",
    ),
    ("get_diffusers_state", {}, "GET", "/api/system/diffusers"),
    (
        "update_diffusers",
        {"acknowledged_cost": True},
        "POST",
        "/api/system/diffusers/update",
    ),
    ("list_prompts", {}, "GET", "/api/prompts"),
    ("get_prompt", {"name": "duke"}, "GET", "/api/prompts/duke"),
    ("get_prompt_schema", {}, "GET", "/api/prompt-schema"),
    (
        "save_prompt",
        {"name": "duke", "prompt": {"text": "a duke"}},
        "PUT",
        "/api/prompts/duke",
    ),
    ("delete_prompt", {"name": "duke"}, "DELETE", "/api/prompts/duke"),
    ("list_loras", {}, "GET", "/api/loras"),
    (
        "save_lora",
        {"name": "qwen-image/voxel", "entry": {"model_name": "a/b"}},
        "PUT",
        "/api/loras/qwen-image/voxel",
    ),
    (
        "recommend_loras",
        {"model": "a/b", "query": "voxel"},
        "GET",
        "/api/loras/recommend",
    ),
    ("list_enhancers", {}, "GET", "/api/enhancers"),
    (
        "enhance_prompt",
        {"idea": "a duke", "acknowledged_cost": True},
        "POST",
        "/api/enhance",
    ),
    ("get_output_text", {"name": "enhanced.txt"}, "GET", "/outputs/enhanced.txt"),
    ("assess_output", {"name": "cut.mp4"}, "GET", "/api/gallery/cut.mp4/assess"),
    (
        "compare_outputs",
        {"names": ["a.mp4", "b.mp4"]},
        "POST",
        "/api/gallery/compare",
    ),
    (
        "download_output",
        {
            "name": "out.png",
            "destination": os.path.join(tempfile.mkdtemp(), "out.png"),
        },
        "GET",
        "/outputs/out.png",
    ),
    ("delete_output", {"name": "out.png"}, "DELETE", "/api/gallery/out.png"),
    ("list_assets", {}, "GET", "/api/assets"),
    (
        "keep_output",
        {"name": "ltx2/Gyre/latest/still.png", "asset_name": "hero.png"},
        "POST",
        "/api/assets/keep",
    ),
    ("set_note", {"target": "wf/run", "note": "keeper"}, "PUT", "/api/notes"),
    ("delete_asset", {"name": "hero.png"}, "DELETE", "/api/assets/hero.png"),
    ("list_workspaces", {}, "GET", "/api/workspaces"),
    ("use_workspace", {"name": "default"}, "GET", "/api/workspaces"),
    ("create_workspace", {"name": "shots"}, "POST", "/api/workspaces"),
    (
        "copy_to_workspace",
        {"destination": "shots", "runs": ["wf/20261013-120000-0123abcd"]},
        "POST",
        "/api/workspaces/shots/copy",
    ),
    (
        "delete_workspace",
        {"name": "shots", "acknowledged_cost": True},
        "DELETE",
        "/api/workspaces/shots",
    ),
    ("get_request", {}, "GET", "/api/workspaces/default/requests"),
    (
        "get_request",
        {"request": "cats", "workspace": "shots"},
        "GET",
        "/api/workspaces/shots/requests/cats",
    ),
    (
        "set_request",
        {
            "request": "cats",
            "title": "Cats",
            "goal": "three cats",
            "items": [{"key": "a", "title": "one cat"}],
            "revision": 0,
            "why": "first plan",
        },
        "PUT",
        "/api/workspaces/default/requests/cats",
    ),
    (
        "delete_request",
        {"request": "cats", "revision": 3, "workspace": "shots"},
        "DELETE",
        "/api/workspaces/shots/requests/cats",
    ),
    (
        "upload_asset",
        {"file_path": _a_file_to_upload()},
        "POST",
        "/api/uploads",
    ),
]


@pytest.mark.asyncio
async def test_set_note_sends_no_precondition():
    """PUT /api/notes refuses a stale If-Match (#1597), but only a caller
    that sends one: set_note sends none, so an agent's write is
    last-writer-wins exactly as before."""
    seen = []

    def handler(request):
        seen.append(request.headers)
        return httpx.Response(
            200, json={"target": "wf/run", "note": "keeper", "note_source": "run"}
        )

    await server_over(handler).call_tool(
        "set_note", {"target": "wf/run", "note": "keeper"}
    )
    assert len(seen) == 1
    assert "if-match" not in seen[0]
    assert "if-none-match" not in seen[0]


def test_the_wiring_table_covers_every_registered_tool():
    assert {name for name, _, _, _ in TOOL_WIRING} == EXPECTED_TOOLS


@pytest.mark.asyncio
@pytest.mark.parametrize("name,arguments,method,path", TOOL_WIRING)
async def test_each_tool_calls_its_endpoint(name, arguments, method, path):
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path))
        if request.url.path.endswith(".txt"):
            return httpx.Response(
                200, content=b"a duke", headers={"content-type": "text/plain"}
            )
        if request.url.path.endswith("/audio"):
            return httpx.Response(
                200, content=b"riff", headers={"content-type": "audio/wav"}
            )
        if request.url.path.endswith("/frames"):
            return httpx.Response(
                200,
                json={
                    "name": "out.mp4",
                    "frame_count": 2,
                    "fps": 6.0,
                    "width": 1,
                    "height": 1,
                    "tiles": [
                        {
                            "label": "contact sheet, 2 frames",
                            "frame": 0,
                            "seconds": 0.0,
                            "data": base64.b64encode(PNG_1X1).decode("ascii"),
                            "mime_type": "image/png",
                            "width": 1,
                            "height": 1,
                        }
                    ],
                },
            )
        if request.url.path.endswith("/compare"):
            return httpx.Response(200, json=COMPARE_BODY)
        if request.url.path.startswith("/outputs/"):
            return httpx.Response(
                200, content=PNG_1X1, headers={"content-type": "image/png"}
            )
        return httpx.Response(200, json={"id": "j1", "status": "queued"})

    result = await server_over(handler).call_tool(name, arguments)

    # The full get_workflow also reads the variables route for `observed` (#786)
    if name == "get_workflow":
        seen = seen[-1:]
    # get_server_info also reads /api/caches for `caches` (#828)
    if name == "get_server_info":
        seen = seen[:1]
    assert seen == [(method, path)]
    assert result.content


def test_compare_summary_names_the_region_and_the_row_means():
    """The reply beside the grid carries the region measured and each
    output's mean PSNR and SSIM."""
    text = media.compare_summary(COMPARE_BODY)

    assert "region: full frame" in text
    assert "- row 2 b.mp4:" in text
    assert "psnr_db mean 31.2" in text and "ssim mean 0.91" in text


def test_compare_summary_says_why_an_output_has_no_metrics():
    """An output the baseline could not be measured against says why."""
    body = {
        **COMPARE_BODY,
        "metrics": [
            {
                "name": "b.mp4",
                "row": 1,
                "reason": "size differs from baseline: 32x16 vs 64x32",
                "cells": [],
                "psnr_db": None,
                "ssim": None,
                "mean_abs_diff": None,
            }
        ],
    }

    assert (
        "- row 2 b.mp4: no metrics - size differs from baseline: 32x16 vs 64x32"
        in media.compare_summary(body)
    )


def test_compare_outputs_posts_the_budget_and_omits_what_is_unset():
    """The handler holds the grid to MAX_RETURNED_BYTES and sends only the
    optional fields the caller set."""
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=COMPARE_BODY)

    client = DwClient(transport=httpx.MockTransport(handler))

    media.compare_outputs(client, ["a.mp4", "b.mp4"])
    media.compare_outputs(
        client, ["a.mp4", "b.mp4"], at=[0, "frame:3"], baseline="b.mp4"
    )

    assert sent[0] == {
        "names": ["a.mp4", "b.mp4"],
        "max_dimension": 384,
        "max_total_bytes": media.MAX_RETURNED_BYTES,
    }
    assert sent[1]["at"] == [0, "frame:3"] and sent[1]["baseline"] == "b.mp4"
    assert "crop" not in sent[1]


BANDS = {"fine": 1.5, "mid": 0.5, "coarse": None}
TEXTURE = {"luma": BANDS, "chroma_rg": BANDS, "chroma_bg": BANDS}
TEXTURE_BODY = {
    **COMPARE_BODY,
    "texture_bands": {"fine": "2-8 px", "mid": "8-32 px", "coarse": "32-128 px"},
    "texture": [
        {
            "name": "a.mp4",
            "row": 0,
            "baseline": True,
            "cells": [{"texture": TEXTURE, "reason": None}],
        },
        {
            "name": "b.mp4",
            "row": 1,
            "baseline": False,
            "cells": [{"texture": TEXTURE, "texture_ratio": TEXTURE, "reason": None}],
        },
    ],
}


def test_compare_outputs_sends_texture_bands_only_when_true():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=COMPARE_BODY)

    client = DwClient(transport=httpx.MockTransport(handler))

    media.compare_outputs(client, ["a.mp4", "b.mp4"], texture_bands=False)
    media.compare_outputs(client, ["a.mp4"], texture_bands=True)

    assert "texture_bands" not in sent[0]
    assert sent[1]["texture_bands"] is True


def test_compare_summary_prints_the_bands_lines():
    text = media.compare_summary(TEXTURE_BODY)

    assert "texture bands" in text and "fine 2-8 px" in text
    assert "- row 1 a.mp4  (baseline) @ frame:0:  Y 1.5/0.5/-" in text
    assert "- row 2 b.mp4 @ frame:0:  Y 1.5/0.5/-  R-G" in text
    assert "B-G 1.5/0.5/-  ratio Y 1.5/0.5/-" in text
    assert "psnr_db mean 31.2" in text


def test_compare_summary_keeps_no_metrics_for_an_old_shape_body_only():
    no_ssim = {
        "name": "b.mp4",
        "row": 1,
        "reason": "size differs",
        "cells": [],
        "psnr_db": None,
        "ssim": None,
        "mean_abs_diff": None,
    }
    old = media.compare_summary({**COMPARE_BODY, "metrics": [no_ssim]})
    new = media.compare_summary({**TEXTURE_BODY, "metrics": [no_ssim]})

    assert "no metrics - size differs" in old and "texture" not in old
    assert "no pairwise metrics - size differs" in new
    assert "no metrics" not in new


def test_compare_summary_for_one_name_prints_bands_and_no_metrics_line():
    body = {**TEXTURE_BODY, "metrics": [], "texture": TEXTURE_BODY["texture"][:1]}

    text = media.compare_summary(body)

    assert "no metrics" not in text
    assert "- row 1 a.mp4  (baseline) @ frame:0:" in text


class RecordingServer:
    def __init__(self):
        self.transport = None
        self.raises = None

    def run(self, transport=None):
        self.transport = transport
        if self.raises is not None:
            raise self.raises


def entry_point_over(monkeypatch, server):
    """`main` with the real client construction but a stub server."""
    from dw_mcp import __main__ as entry

    built = {}

    def build(client):
        built["client"] = client
        return server

    monkeypatch.setattr(entry, "build_server", build)
    return entry, built


def test_the_entry_point_serves_over_stdio(monkeypatch):
    monkeypatch.delenv("DW_MCP_URL", raising=False)
    server = RecordingServer()
    entry, built = entry_point_over(monkeypatch, server)

    assert entry.main([]) == 0

    assert server.transport == "stdio"
    assert built["client"].base_url == "http://127.0.0.1:8765"
    assert built["client"].timeout == 30.0


def test_the_entry_point_takes_a_url_and_a_timeout(monkeypatch):
    server = RecordingServer()
    entry, built = entry_point_over(monkeypatch, server)

    entry.main(["--url", "http://127.0.0.1:9000/", "--timeout", "5"])

    assert built["client"].base_url == "http://127.0.0.1:9000"
    assert built["client"].timeout == 5.0


def test_the_entry_point_closes_the_client_when_serving_fails(monkeypatch):
    """The connection is released on the way out, however the loop ends."""
    server = RecordingServer()
    server.raises = KeyboardInterrupt()
    entry, built = entry_point_over(monkeypatch, server)

    with pytest.raises(KeyboardInterrupt):
        entry.main([])

    assert built["client"]._http.is_closed


@pytest.mark.asyncio
async def test_validate_workflow_accepts_explicit_nulls_and_says_pick_one():
    """A model filling in every declared property with null is routine, and
    for a 'give exactly one of' tool it is the likely call. A non-optional
    annotation with a None default makes the schema reject it before the
    handler runs, replacing the written message with a validation dump."""
    server = server_over(ok({}))

    with pytest.raises(Exception) as caught:
        await server.call_tool("validate_workflow", {"workflow": None, "name": None})

    assert "exactly one" in str(caught.value)


@pytest.mark.asyncio
async def test_validate_workflow_reaches_the_handler_past_an_explicit_null():
    """A null filled in beside a real value must not be a schema error - the
    handler is what decides whether the combination makes sense."""
    server = server_over(ok({"valid": True, "errors": []}))

    result = await server.call_tool(
        "validate_workflow", {"workflow": None, "name": "w"}
    )

    assert "valid" in json.dumps(_text_of(result))


@pytest.mark.asyncio
async def test_run_workflow_accepts_explicit_nulls_and_says_pick_one():
    server = server_over(ok({"id": "job-1", "status": "queued"}))

    with pytest.raises(Exception) as caught:
        await server.call_tool(
            "run_workflow",
            {
                "workflow_path": "w.json",
                "inline_workflow": None,
                "arguments": None,
                "acknowledged_cost": False,
            },
        )

    assert "acknowledged_cost" in str(caught.value)


@pytest.mark.asyncio
async def test_validate_workflow_accepts_the_run_workflow_spelling():
    """A document validated under `workflow`/`name` should be runnable under
    `inline_workflow`/`workflow_path` without renaming a key, and vice versa -
    the two tools describe the same two concepts under different names (#179)."""
    server = server_over(ok({"valid": True, "errors": []}))

    result = await server.call_tool(
        "validate_workflow", {"inline_workflow": {"id": "w"}}
    )

    assert "valid" in json.dumps(_text_of(result))


@pytest.mark.asyncio
async def test_validate_workflow_refuses_both_spellings_of_the_same_concept():
    server = server_over(ok({}))

    with pytest.raises(Exception) as caught:
        await server.call_tool(
            "validate_workflow",
            {"workflow": {"id": "w"}, "inline_workflow": {"id": "w"}},
        )

    assert "same thing" in str(caught.value)

    with pytest.raises(Exception) as caught:
        await server.call_tool(
            "validate_workflow", {"name": "w.json", "workflow_path": "w.json"}
        )

    assert "same thing" in str(caught.value)


@pytest.mark.asyncio
async def test_run_workflow_accepts_the_validate_workflow_spelling():
    """The other direction of #179: a workflow just checked with
    `validate_workflow`'s `workflow`/`name` should run without renaming."""
    server = server_over(ok({"id": "job-1", "status": "queued"}))

    result = await server.call_tool(
        "run_workflow",
        {"workflow": {"id": "w"}, "acknowledged_cost": True},
    )

    assert "job-1" in json.dumps(_text_of(result))

    result = await server.call_tool(
        "run_workflow", {"name": "w.json", "acknowledged_cost": True}
    )

    assert "job-1" in json.dumps(_text_of(result))


@pytest.mark.asyncio
async def test_run_workflow_refuses_both_spellings_of_the_same_concept():
    server = server_over(ok({}))

    with pytest.raises(Exception) as caught:
        await server.call_tool(
            "run_workflow",
            {
                "workflow_path": "w.json",
                "name": "w.json",
                "acknowledged_cost": True,
            },
        )

    assert "same thing" in str(caught.value)

    with pytest.raises(Exception) as caught:
        await server.call_tool(
            "run_workflow",
            {
                "inline_workflow": {"id": "w"},
                "workflow": {"id": "w"},
                "acknowledged_cost": True,
            },
        )

    assert "same thing" in str(caught.value)


@pytest.mark.asyncio
async def test_optional_parameters_are_declared_nullable():
    """A `{"type": "object", "default": null}` schema contradicts itself."""
    tools = await tools_of(server_over(ok({})))

    for name, tool in tools.items():
        for parameter, schema in tool.input_schema["properties"].items():
            if schema.get("default", "missing") is None:
                assert "anyOf" in schema or schema.get("type") == "null", (
                    f"{name}.{parameter} defaults to null but is not nullable"
                )


@pytest.mark.asyncio
async def test_rerun_job_advertises_its_cost():
    tools = await tools_of(server_over(ok({})))

    description = tools["rerun_job"].description
    assert "costs gpu time" in description.lower()
    assert "acknowledged_cost" in description


@pytest.mark.asyncio
async def test_wait_for_job_names_the_cap_it_applies():
    """A caller paces its polling against a number, so the description
    carries the real one rather than "well under a generation's runtime"."""
    tools = await tools_of(server_over(ok({})))

    description = tools["wait_for_job"].description
    assert str(diagnose.MAX_WAIT_SECONDS) in description
    assert "{cap}" not in description, "the placeholder must be formatted away"
    assert "timeout_capped" in description


@pytest.mark.asyncio
async def test_wait_for_job_says_silence_is_not_a_hang():
    """#95: the description is the documented way to tell a slow run from a
    hung one, and a consumer that reads the reference encode's silence as a
    stall cancels a healthy run. The *rules* stay here - a video reference
    makes the lead-in long, the denoise gaps are uneven, judge by whether
    `denoise_step` moved - while the family's measured figures moved to the
    model skill, which loads exactly when that model is in play (#101)."""
    tools = await tools_of(server_over(ok({})))

    description = tools["wait_for_job"].description
    assert "video" in description and "minutes" in description
    assert "uneven" in description
    assert "denoise_step` has moved" in description


def test_the_h3_skill_carries_the_measured_lead_in():
    """The other half of that move: the numbers are not lost, they are in
    the skill that loads when H3 is in play (#101; re-measured in #1089)."""
    import os

    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "plugins",
        "dw",
        "skills",
        "minimax-h3",
        "SKILL.md",
    )
    with open(path) as handle:
        text = handle.read()

    assert "629 s" not in text
    assert "165-508 s" in text and "~50 s video" in text


@pytest.mark.asyncio
async def test_get_memory_points_at_the_guide_for_the_pinned_cache():
    """The pinned-host-cache explanation moved to the `acceleration` guide;
    the field names stay in the description, so a reader still knows what
    they are looking at (#101)."""
    tools = await tools_of(server_over(ok({})))

    description = tools["get_memory"].description
    assert "host_pinned_reserved_mb" in description
    assert "acceleration" in description


@pytest.mark.asyncio
async def test_export_job_warns_the_copy_costs_disk_and_names_total_bytes():
    tools = await tools_of(server_over(ok({})))

    description = tools["export_job"].description
    assert "copies every output and input" in description
    assert "total_bytes" in description


@pytest.mark.asyncio
async def test_export_job_sends_the_zip_to_the_working_directory():
    tools = await tools_of(server_over(ok({})))

    description = tools["export_job"].description
    assert "working directory" in description
    assert "do not create that folder first" in description


@pytest.mark.asyncio
async def test_export_job_description_says_to_fetch_the_ungated_zip():
    """#592: the zip route is ungated, so the served description - what the
    agent plans from before it sees `next` - tells it to fetch open_url,
    no longer the #353 "do NOT fetch it", and keeps auth_required's hand-over
    as the forward guard for a gated zip."""
    tools = await tools_of(server_over(ok({})))

    description = tools["export_job"].description
    assert "needs no token" in description
    assert "fetch it with any HTTP" in description
    assert "do NOT fetch it" not in description
    assert "auth_required" in description


@pytest.mark.asyncio
async def test_download_output_description_says_a_mounted_endpoint_requires_destination():
    """#353: on a dw.serve --mcp endpoint an omitted destination used to
    silently land in the workspace root; the tool description has to say
    it's refused there instead, not just the stdio default."""
    tools = await tools_of(server_over(ok({})))

    description = tools["download_output"].description
    assert "destination is required there" in description
    assert "keep_output" in description


@pytest.mark.asyncio
async def test_rerun_job_refuses_without_acknowledgement_and_sends_nothing():
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path))
        return httpx.Response(201, json={"id": "job-2", "status": "queued"})

    server = server_over(handler)

    with pytest.raises(Exception) as caught:
        await server.call_tool("rerun_job", {"job_id": "job-1"})

    assert "acknowledged_cost" in str(caught.value)
    assert seen == []


class TestStartupWeight:
    def test_the_server_starts_without_importing_the_engine(self):
        """`dw_mcp` is a top-level package rather than `dw.mcp` precisely so
        that starting it does not drag in torch and diffusers: it is an HTTP
        client of a server that owns the models, and needs none of them.

        Importing any `dw.*` submodule runs `dw/__init__.py`, which imports
        torch - so a single convenience import from the engine would quietly
        put ~1s of model-framework startup back into every client session.
        This asserts the boundary rather than the timing, which is the part
        a future edit can actually break. Pillow is held out too: images
        are fitted on the server (GET /api/gallery/<name>/image), so the
        client has nothing to decode.
        """
        import subprocess
        import sys

        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import dw_mcp.server; "
                "print(','.join(m for m in ('torch', 'diffusers', 'dw', 'PIL') "
                "if m in sys.modules))",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        assert probe.stdout.strip() == ""


# The arguments each gated tool needs apart from the acknowledgement itself
GATED_ARGUMENTS = {
    "run_workflow": {"workflow_path": "w.json"},
    "rerun_job": {"job_id": "j1"},
    "download_model": {"repo_id": "org/model"},
    "delete_model": {"repo": "org/model"},
    "update_diffusers": {},
    "enhance_prompt": {"idea": "a duke"},
}


def test_every_gated_tool_has_arguments_to_test_with():
    assert set(GATED_ARGUMENTS) == GATED_TOOLS


@pytest.mark.asyncio
@pytest.mark.parametrize("name", sorted(GATED_TOOLS))
async def test_a_gated_tool_refuses_through_the_session(name):
    """The gate has to survive the trip through the SDK.

    A refusal is raised as a DwApiError and only becomes a ToolError at the
    tool boundary; anything else the SDK treats as a crash and replaces the
    text with "Error executing tool <name>". That would leave the model with
    no idea a flag exists, so this asserts the message a client really sees.
    """

    def refusing(request):
        raise AssertionError(f"gate let {request.method} {request.url.path} through")

    server = server_over(refusing)

    with pytest.raises(Exception) as caught:
        await server.call_tool(name, dict(GATED_ARGUMENTS[name]))

    assert "acknowledged_cost=true" in str(caught.value)


# Explicit mapping of wrapper tool name -> (handler_module, handler_function_name)
# Only includes tools whose handlers declare parameter defaults (beyond the client arg).
WRAPPER_HANDLER_MAP = {
    "list_workflows": (catalog, "list_workflows"),
    "get_job_events": (diagnose, "get_job_events"),
    "wait_for_job": (diagnose, "wait_for_job"),
    "get_output_image": (media, "get_output_image"),
    "get_output_audio": (media, "get_output_audio"),
    "get_output_frames": (media, "get_output_frames"),
    "get_class": (catalog, "get_class"),
    "list_gallery": (catalog, "list_gallery"),
    "list_jobs": (catalog, "list_jobs"),
    "get_preferences": (catalog, "get_preferences"),
    "download_model": (models, "download_model"),
    "delete_model": (models, "delete_model"),
    "update_diffusers": (models, "update_diffusers"),
    "validate_workflow": (authoring, "validate_workflow"),
    "save_workflow": (authoring, "save_workflow"),
    "delete_workflow": (authoring, "delete_workflow"),
    "run_workflow": (diagnose, "run_workflow"),
    "rerun_job": (diagnose, "rerun_job"),
    "get_output_text": (media, "get_output_text"),
    "assess_output": (media, "assess_output"),
    "compare_outputs": (media, "compare_outputs"),
    "enhance_prompt": (prompts, "enhance_prompt"),
    "download_output": (media, "download_output"),
    "get_gallery_metadata": (catalog, "get_gallery_metadata"),
    "get_workflow": (catalog, "get_workflow"),
    "get_schema": (catalog, "get_schema"),
    "get_memory": (catalog, "get_memory"),
    "clear_memory": (catalog, "clear_memory"),
    "delete_output": (media, "delete_output"),
    "list_prompts": (prompts, "list_prompts"),
}


@pytest.mark.asyncio
async def test_wrapper_and_handler_defaults_match():
    """Wrapper functions always pass every argument, so handler defaults
    should never be reached. This test pinpoints any drift: if a developer
    changes a handler default, the wrapper must be updated to match, or the
    change is silently lost.

    Compares inspect.signature defaults for identically named parameters
    between wrapper (from MCP schema) and handler (from inspect.signature).
    """
    server = server_over(ok({}))
    tools = await tools_of(server)

    mismatches = []

    for tool_name, (handler_module, handler_fn_name) in WRAPPER_HANDLER_MAP.items():
        if tool_name not in tools:
            mismatches.append(
                f"{tool_name}: mapped in WRAPPER_HANDLER_MAP but not a registered tool"
            )
            continue

        tool = tools[tool_name]
        handler_fn = getattr(handler_module, handler_fn_name)
        handler_sig = inspect.signature(handler_fn)

        # Extract defaults from handler signature, skipping plumbing the wrapper
        # fills itself rather than exposes: 'client', and 'report' (the wait's
        # progress heartbeat, built from the tool's Context by tools_jobs.reporter_for)
        handler_defaults = {
            param_name: param.default
            for param_name, param in handler_sig.parameters.items()
            if param_name not in ("client", "report")
            and param.default is not inspect.Parameter.empty
        }

        # Extract defaults from wrapper tool schema
        tool_schema_defaults = {
            param_name: schema.get("default", inspect.Parameter.empty)
            for param_name, schema in tool.input_schema.get("properties", {}).items()
            if "default" in schema
        }

        # Compare: every handler default must match the tool schema default
        for param_name, handler_default in handler_defaults.items():
            if param_name not in tool_schema_defaults:
                mismatches.append(
                    f"{tool_name}.{param_name}: handler has default {handler_default!r} "
                    f"but wrapper schema has no default"
                )
            elif tool_schema_defaults[param_name] != handler_default:
                mismatches.append(
                    f"{tool_name}.{param_name}: handler default {handler_default!r} "
                    f"does not match wrapper schema default {tool_schema_defaults[param_name]!r}"
                )

    assert not mismatches, "\n".join(mismatches)


def test_wrapper_handler_map_covers_every_defaulted_handler():
    """WRAPPER_HANDLER_MAP is hand-maintained, so a handler gaining a default
    parameter and never being added to the map would go unnoticed - the
    comparison above only checks tools that are already listed. Walk every
    handler module and require any registered-tool handler with a default on
    a non-client parameter to be a mapped key."""
    modules = [catalog, diagnose, media, models, authoring, prompts]

    missing = []
    for module in modules:
        for fn_name, fn in inspect.getmembers(module, inspect.isfunction):
            if fn_name not in EXPECTED_TOOLS:
                continue
            sig = inspect.signature(fn)
            has_default = any(
                param_name != "client" and param.default is not inspect.Parameter.empty
                for param_name, param in sig.parameters.items()
            )
            if has_default and fn_name not in WRAPPER_HANDLER_MAP:
                missing.append(f"{module.__name__}.{fn_name}")

    assert not missing, (
        "handlers with defaulted parameters missing from WRAPPER_HANDLER_MAP: "
        + ", ".join(missing)
    )


def test_the_instructions_explain_how_a_workflow_reaches_a_prompt():
    """The prompt tools are only useful to a model that knows a workflow
    argument reaches the library by `prompt:name` - nothing else in the tool
    surface connects the two halves of authoring."""
    server = server_over(ok({}))

    assert "prompt:" in server.instructions


def test_the_instructions_send_an_agent_to_the_catalog_before_authoring():
    """An agent asked to "run a zimage workflow" should reach for the
    hundred workflows already on disk rather than write a new one. Only
    run_workflow's own docstring says so today, and a model that has
    decided to author never reads it."""
    server = server_over(ok({}))

    assert "list_workflows" in server.instructions


def test_the_instructions_send_an_agent_to_the_authoring_guide_before_it_writes():
    """A cold session repairing a schema error wrote `$steps` for a variable
    and only found `variable:steps` once told to read the authoring guide.
    The instructions have to name the section, so the read happens before
    the first draft rather than after the first failed run."""
    server = server_over(ok({}))

    assert "Authoring a workflow from an agent" in server.instructions
    assert server.instructions.index(
        "Authoring a workflow from an agent"
    ) < server.instructions.index("`validate_workflow`")


def test_the_instructions_say_where_a_copied_workflow_gets_its_cost_from():
    """A cold session copied an image-set workflow, saw only null costs in
    the listing it fetched, and told the user "a few minutes". The figures
    live on the models/ entries, which the compact listing omits unless
    asked, so the instructions have to say to look there."""
    server = server_over(ok({}))

    assert "include_models=true" in server.instructions
    assert "times the number of images" in server.instructions


def test_the_instructions_say_a_hand_built_workflow_inherits_a_warning_ceiling():
    """#502: a workflow with no `vram_estimate` is projected against the
    catalog template that loads the same pipeline, and only warned. Without
    naming the template, "its VRAM ceiling" read as the `models/` entry's."""
    server = server_over(ok({}))

    for words in ("warns (never refuses)", "catalog template", "may differ"):
        assert words in server.instructions


def test_the_instructions_name_the_card_capacity_exception():
    """#1343: "never refuses" is the inherited ceiling only. A catalog
    template's own `vram_estimate` past the card is refused at validate (the
    #900 queue gate), and the line has to say so."""
    server = server_over(ok({}))

    assert "refuses templates past the card" in server.instructions


@pytest.mark.asyncio
async def test_list_workflows_takes_shape_and_traits():
    tools = await tools_of(server_over(ok({})))
    schema = tools["list_workflows"].input_schema
    assert {"shape", "traits", "configures", "include_models"} <= set(
        schema["properties"]
    )
    assert "shape" in tools["list_workflows"].description


@pytest.mark.asyncio
async def test_a_spaced_trait_list_is_trimmed():
    """`traits` arrives as one string an agent typed. "a, b" names the same
    two traits as "a,b"; sent as " b" the server would 400 on it."""
    seen = {}

    def handler(request):
        seen["params"] = dict(request.url.params)
        return httpx.Response(200, json={"workflows": [], "details": {}})

    server = server_over(handler)

    await server.call_tool("list_workflows", {"traits": "has-audio, chained"})

    assert seen["params"]["traits"] == "has-audio,chained"


@pytest.mark.asyncio
async def test_the_instructions_name_the_vocabulary():
    server = server_over(ok({}))
    for word in ("image-set", "sequence", "has-audio", "list_workflows(shape="):
        assert word in server.instructions


# Claude Code shows an MCP server's instructions and each tool description
# only up to this many characters and appends "[truncated]"; everything past
# it never reaches the agent, however carefully it was written.
CLIENT_TEXT_LIMIT = 2048


@pytest.mark.asyncio
async def test_no_text_the_agent_reads_is_cut_off_by_the_client():
    server = server_over(ok({}))
    tools = await tools_of(server)

    assert len(server.instructions) <= CLIENT_TEXT_LIMIT
    too_long = {
        name: len(tool.description or "")
        for name, tool in tools.items()
        if len(tool.description or "") > CLIENT_TEXT_LIMIT
    }
    assert not too_long, too_long


@pytest.mark.asyncio
async def test_validate_workflow_teaches_quoting_from_the_plan():
    """The number an agent says out loud is the plan's - priced for the
    arguments it will run with, naming the weights this box lacks - not the
    listing's defaults-only cost (#85)."""
    tools = await tools_of(server_over(ok({})))
    doc = tools["validate_workflow"].description[:CLIENT_TEXT_LIMIT]
    assert "plan" in doc
    assert "downloads_required" in doc
    assert "estimate" in doc
    assert "basis" in doc


def test_the_stated_tool_count_is_the_registered_one():
    """Three documents state the size of the surface: the README, where it is
    the first claim made about it, get_guide's docstring, where it carries
    the argument that a whole guide costs more than connecting does, and
    docs/MCP.md's tool reference. README and get_guide both said 55 while 57
    were registered, and nothing was checking either; docs/MCP.md drifted to
    55 on its own and nothing was checking it either (#193)."""
    import re

    from tests.test_examples import REPO_ROOT

    stated = {}
    with open(os.path.join(REPO_ROOT, "README.md")) as file:
        stated["README.md"] = re.search(r"The agent has (\d+) tools", file.read())
    with open(os.path.join(REPO_ROOT, "dw", "server", "guides.py")) as file:
        stated["dw/server/guides.py"] = re.search(
            r"(\d+)-tool MCP surface", file.read()
        )
    with open(os.path.join(REPO_ROOT, "docs", "MCP.md")) as file:
        stated["docs/MCP.md"] = re.search(r"(\d+) tools in six groups", file.read())

    for where, found in stated.items():
        assert found, f"{where} no longer states a tool count in the expected form"
        assert int(found.group(1)) == len(EXPECTED_TOOLS), (
            f"{where} says {found.group(1)} tools; {len(EXPECTED_TOOLS)} are registered"
        )


# Chars / 4, the way COMPACT_BUDGET in tests/test_catalog_structure.py is
# measured: the descriptions, input schemas and instructions a client can hold
# resident for the whole session before a single call. A client that defers
# tool schemas (Claude Code loads only the names until a tool is searched for)
# pays far less than this, but not every client does, so the ceiling stays.
#
# A fixed ceiling with headroom, not a ratchet. Until 2026-10-19 it was raised
# to each new measurement plus a token or less, so every docstring change paid
# for itself by trimming another tool's sentences - about twenty rounds of it
# (this file's history has each one) - and at least once the trim took the
# pointer an agent needed (#574 re-broke #282). Measured 2026-10-19 at
# 15_051.75 (65 tools), and the ledger's two tools (#1481) fit
# under it unraised; the ceiling is set at 16_000, about one large tool's
# worth of room.
#
# What a description holds: what the tool does, when to use it, the pinned
# words other tests check for, and a pointer to the guide section with the
# rest - never a second copy of that section. Pointers are checked to resolve
# in tests/test_guide_pointers.py. When this fails, move narrative to a guide
# and leave a pointer before raising the ceiling; raise it in a step of the
# same size when a new tool genuinely needs the room, and say why here.
SURFACE_BUDGET = 16_000


@pytest.mark.asyncio
async def test_recommend_loras_says_it_reaches_the_hub():
    tools = await tools_of(server_over(ok({})))
    assert tools["recommend_loras"].annotations.open_world_hint is True
    assert tools["list_loras"].annotations.open_world_hint is False


@pytest.mark.asyncio
async def test_the_tool_surface_fits_the_budget():
    server = server_over(ok({}))
    tools = await tools_of(server)

    descriptions = sum(len(tool.description or "") for tool in tools.values())
    schemas = sum(len(json.dumps(tool.input_schema or {})) for tool in tools.values())
    instructions = len(getattr(server, "instructions", "") or "")
    total = (descriptions + schemas + instructions) / 4

    assert total <= SURFACE_BUDGET, (
        f"the surface is {total:.0f} tokens resident before any call "
        f"(descriptions {descriptions / 4:.0f}, schemas {schemas / 4:.0f}, "
        f"instructions {instructions / 4:.0f})"
    )


@pytest.mark.asyncio
async def test_get_gallery_metadata_says_what_pcm_sha256_compares():
    """A hash compared across differing descriptors reads as "the samples
    differ", so the rule sits on the tool, not only in the guide (#2180)."""
    tools = await tools_of(server_over(ok({})))
    doc = " ".join(tools["get_gallery_metadata"].description.split())
    assert "`media.pcm_sha256` hashes the decoded samples" in doc
    assert (
        "compare only when `sample_format`, `frames`, `sample_rate` and "
        "`channels` agree" in doc
    )


@pytest.mark.asyncio
async def test_run_workflow_request_is_an_optional_nullable_string():
    tools = await tools_of(server_over(ok({})))
    run = tools["run_workflow"].input_schema

    assert "request" not in run.get("required", [])
    assert run["properties"]["request"]["default"] is None
    assert {"type": "string"} in run["properties"]["request"]["anyOf"]
    assert {"type": "null"} in run["properties"]["request"]["anyOf"]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["demo", "a/b/c", "demo//cat"])
async def test_run_workflow_refuses_a_malformed_request_before_any_call(bad):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"id": "job-1"})

    server = server_over(handler)
    with pytest.raises(Exception) as caught:
        await server.call_tool(
            "run_workflow",
            {"workflow_path": "w.json", "acknowledged_cost": True, "request": bad},
        )

    assert "<request-id>/<item-key>" in str(caught.value)
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["Demo/cat", "demo/", "/cat"])
async def test_run_workflow_leaves_the_key_rule_to_the_server(key):
    # one owner of the key rule (dw.security.validate_ledger_key): the
    # client splits on the one '/', and the server's 422 refuses the key
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(
            422, json={"detail": [{"msg": "Request must be a ledger key"}]}
        )

    with pytest.raises(Exception):
        await server_over(handler).call_tool(
            "run_workflow",
            {"workflow_path": "w.json", "acknowledged_cost": True, "request": key},
        )

    request_id, item = key.split("/")
    assert [(body["request"], body["item"]) for body in sent] == [(request_id, item)]


@pytest.mark.asyncio
async def test_run_workflow_sends_the_request_and_item_split():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "job-1", "status": "queued"})

    await server_over(handler).call_tool(
        "run_workflow",
        {
            "workflow_path": "w.json",
            "acknowledged_cost": True,
            "request": "demo-1/cat",
        },
    )
    await server_over(handler).call_tool(
        "run_workflow", {"workflow_path": "w.json", "acknowledged_cost": True}
    )

    assert sent[0]["request"] == "demo-1" and sent[0]["item"] == "cat"
    assert "request" not in sent[1] and "item" not in sent[1]


@pytest.mark.asyncio
async def test_run_workflow_shows_the_servers_ledger_refusal():
    def handler(request):
        return httpx.Response(
            422,
            json={
                "detail": {
                    "code": "request_closed",
                    "message": "request 'demo' is done",
                }
            },
        )

    with pytest.raises(Exception) as caught:
        await server_over(handler).call_tool(
            "run_workflow",
            {
                "workflow_path": "w.json",
                "acknowledged_cost": True,
                "request": "demo/cat",
            },
        )

    assert "request 'demo' is done" in str(caught.value)


# --- the requests ledger from the agent's side ------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool,path", [("list_jobs", "/api/jobs"), ("list_gallery", "/api/gallery")]
)
@pytest.mark.parametrize(
    "request_filter,sent",
    [
        ("demo-1", {"request": "demo-1"}),
        ("demo-1/cat", {"request": "demo-1", "item": "cat"}),
        (None, {}),
    ],
)
async def test_the_listings_filter_by_request_and_item(
    tool, path, request_filter, sent
):
    """REST's `?request=&item=` filter, spelled the way `run_workflow` links
    a job: the request id, or "<request-id>/<item-key>" for one item."""
    seen = []

    def handler(request):
        seen.append((request.url.path, dict(request.url.params)))
        return httpx.Response(200, json={"jobs": [], "files": [], "total": 0})

    await server_over(handler).call_tool(tool, {"request": request_filter})

    assert [p for p, _ in seen] == [path]
    params = seen[0][1]
    assert {k: params.get(k) for k in ("request", "item") if k in params} == sent


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["list_jobs", "list_gallery"])
async def test_a_malformed_request_filter_is_refused_before_any_call(tool):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={})

    with pytest.raises(Exception) as caught:
        await server_over(handler).call_tool(tool, {"request": "a/b/c"})

    assert "<request-id>/<item-key>" in str(caught.value)
    assert calls == []


@pytest.mark.asyncio
async def test_set_request_purges_and_never_writes_the_users_notes():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "cats", "revision": 1})

    server = server_over(handler)
    plan = {
        "request": "cats",
        "title": "Cats",
        "goal": "three cats",
        "items": [],
        "revision": 0,
        "why": "first plan",
    }
    await server.call_tool("set_request", plan)
    await server.call_tool("set_request", {**plan, "purge": ["a", "b"]})

    assert "purge" not in sent[0] and sent[1]["purge"] == ["a", "b"]
    assert all("notes" not in body and body["by"] == "agent" for body in sent)
    tools = await tools_of(server)
    assert "notes" not in tools["set_request"].input_schema["properties"]
    assert "comment" not in tools["set_request"].input_schema["properties"]


@pytest.mark.asyncio
async def test_set_request_names_what_an_agent_reads_and_writes_on_an_item():
    """`accepted` is how a keeper is recorded and the notes are what the
    user said: an agent that reads neither in the description never looks."""
    tools = await tools_of(server_over(ok({})))
    doc = tools["set_request"].description
    for word in ("accepted", "notes", "purge", "revision"):
        assert word in doc, word
    cap = f"why: one line, at most {MAX_WHY_LENGTH} characters"
    assert cap in " ".join(doc.split())
    assert 'get_guide("workspaces", section="Requests")' in doc


@pytest.mark.asyncio
async def test_set_request_item_sends_only_item_revision_and_why():
    """#1977: `item` appends one new item; title, goal and items stay out."""
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "cats", "revision": 2})

    server = server_over(handler)
    new = {"key": "sfx", "title": "sfx bed"}
    await server.call_tool(
        "set_request",
        {"request": "cats", "item": new, "revision": 1, "why": "add sfx"},
    )
    assert sent == [{"item": new, "revision": 1, "why": "add sfx", "by": "agent"}]


@pytest.mark.asyncio
async def test_set_request_schema_has_item_and_optional_plan_fields():
    tools = await tools_of(server_over(ok({})))
    tool = tools["set_request"]
    schema = tool.input_schema
    assert "item" in schema["properties"]
    required = schema.get("required", [])
    for field in ("item", "title", "goal", "items"):
        assert field not in required, field
    assert {"request", "revision", "why"} <= set(required)
    assert "`item`: append one new item, the rest kept" in " ".join(
        tool.description.split()
    )


@pytest.mark.asyncio
async def test_set_request_item_takes_a_list_and_sends_it_through():
    """#2084: `item` may be a list of new items, appended at one revision."""
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "cats", "revision": 2})

    server = server_over(handler)
    new = [{"key": "x", "title": "x"}, {"key": "y", "title": "y"}]
    await server.call_tool(
        "set_request",
        {"request": "cats", "item": new, "revision": 1, "why": "add two"},
    )
    assert sent == [{"item": new, "revision": 1, "why": "add two", "by": "agent"}]
    tools = await tools_of(server)
    item = tools["set_request"].input_schema["properties"]["item"]
    assert "array" in item["type"] and "object" in item["type"]
    assert "list" in tools["set_request"].description


@pytest.mark.asyncio
async def test_get_request_names_spent_and_remaining_as_wall_minutes():
    """#2084: the totals are on the read, and they are wall time, not GPU."""
    tools = await tools_of(server_over(ok({})))
    doc = " ".join(tools["get_request"].description.split())
    for words in ("spent_minutes", "remaining_minutes", "wall minutes"):
        assert words in doc, words


def test_the_instructions_say_requests_exist_and_where_the_keeper_goes():
    """An agent that never reads the workspaces guide still has to learn
    that a multi-job ask gets a request, and that its keeper is the item's
    `accepted` - the skills say so, and "`set_note` marks the keeper" with
    nothing beside it said otherwise."""
    server = server_over(ok({}))
    text = server.instructions
    for words in ("`set_request`", 'run_workflow(request="<id>/<item>")', "`accepted`"):
        assert words in text, words
    assert text.index("`accepted`") < text.index("`set_note`")
    assert "`set_note` marks the keeper" not in text
