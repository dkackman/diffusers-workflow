"""The record `embed_metadata` writes into a file meant to be shared names
its inputs by reference, never by the server path they resolved to (#1880,
#1899): `asset:a.mp4`, not `/Users/<name>/diffusers-workspace/.../a.mp4`."""

import json
import os

import av
import pytest
from PIL import Image

from dw import step as step_module
from dw import writers
from dw.result import Result
from dw.workflow import Workflow

IDENTITY_CUBE = "LUT_3D_SIZE 2\n" + "".join(
    f"{r} {g} {b}\n" for b in (0, 1) for g in (0, 1) for r in (0, 1)
)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    root = tmp_path / "ws"
    for folder in ("assets", "outputs", "workflows", "prompts"):
        (root / folder).mkdir(parents=True)
    monkeypatch.setenv("DW_WORKSPACE", str(root))
    for name in ("DW_ASSET_DIR", "DW_ASSET_PATH", "DW_WORKSPACE_SOURCE"):
        monkeypatch.delenv(name, raising=False)
    frames = [Image.new("RGB", (32, 32), (i * 40, 0, 0)) for i in range(4)]
    for name in ("a", "b"):
        clip = Result({"content_type": "video/mp4", "fps": 4})
        clip.add_result({"videos": [frames]})
        clip.save(str(root / "assets"), name)
    for saved in list((root / "assets").iterdir()):
        saved.rename(saved.with_name(saved.name[0] + ".mp4"))
    Image.new("RGB", (32, 32), (10, 20, 30)).save(root / "assets" / "s.png")
    (root / "assets" / "grade.cube").write_text(IDENTITY_CUBE)
    return root


def _private(root):
    """Every spelling of the workspace's path a resolved reference could carry."""
    return {str(root), os.path.realpath(root), str(root.parent)}


def _saved(root, suffix):
    return [str(p) for p in (root / "outputs").rglob(f"*{suffix}")]


def _container_tags(path):
    with av.open(path) as container:
        return dict(container.metadata)


def _join_then_grade():
    return {
        "id": "shared",
        "seed": 7,
        "steps": [
            {
                "name": "join",
                "task": {
                    "command": "concat_videos",
                    "arguments": {"videos": ["asset:a.mp4", "asset:b.mp4"]},
                },
                "result": {"content_type": "video/mp4", "embed_metadata": True},
            },
            {
                "name": "grade",
                "task": {
                    "command": "apply_lut",
                    "arguments": {
                        "media": "asset:s.png",
                        "lut": "asset:grade.cube",
                        "strength": 0.5,
                    },
                },
                "result": {"content_type": "image/png", "embed_metadata": True},
            },
        ],
    }


def test_a_joined_video_embeds_its_inputs_by_reference(workspace):
    Workflow(_join_then_grade(), str(workspace / "outputs"), "").run({})

    [video] = _saved(workspace, ".mp4")
    tags = _container_tags(video)
    for private in _private(workspace):
        assert private not in tags["dw"]
        assert private not in tags.get("comment", "")
    record = json.loads(tags["dw"])
    assert record["arguments"] == {"videos": ["asset:a.mp4", "asset:b.mp4"]}
    assert record["seed"] == 7
    assert record["task_command"] == "concat_videos"


def test_a_graded_image_embeds_its_lut_by_reference(workspace):
    Workflow(_join_then_grade(), str(workspace / "outputs"), "").run({})

    [image] = _saved(workspace, ".png")
    with Image.open(image) as opened:
        text = opened.info["parameters"]
    for private in _private(workspace):
        assert private not in text
    arguments = json.loads(text)["arguments"]
    assert arguments["lut"] == "asset:grade.cube"
    assert arguments["strength"] == 0.5


def test_an_earlier_runs_file_is_named_by_its_output_reference(workspace):
    Workflow(_join_then_grade(), str(workspace / "outputs"), "").run({})
    [joined] = _saved(workspace, ".mp4")
    relative = os.path.relpath(joined, workspace / "outputs").replace(os.sep, "/")
    again = {
        "id": "again",
        "steps": [
            {
                "name": "rejoin",
                "task": {
                    "command": "concat_videos",
                    "arguments": {"videos": [f"output:{relative}", "asset:a.mp4"]},
                },
                "result": {"content_type": "video/mp4", "embed_metadata": True},
            }
        ],
    }

    Workflow(again, str(workspace / "outputs"), "").run({})

    [rejoined] = [p for p in _saved(workspace, ".mp4") if "again" in p]
    record = writers.read_embedded_metadata(rejoined)
    assert record["arguments"]["videos"] == [f"output:{relative}", "asset:a.mp4"]


def test_scalars_and_prompts_are_kept_as_they_are(workspace):
    arguments = {
        "prompt": "/imagine a cat, 4k",
        "negative_prompt": "blurry",
        "num_inference_steps": 8,
        "guidance_scale": 3.5,
        "flag": True,
        "nothing": None,
        "sizes": [512, 768],
        "url": "https://example.com/a.png",
    }

    assert step_module.shareable_arguments(dict(arguments)) == arguments


def test_a_private_path_with_no_reference_keeps_only_its_name(workspace, monkeypatch):
    home = workspace.parent / "home"
    (home / "clips").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    loose = str(workspace / "notes" / "loose.mp4")

    shared = step_module.shareable_arguments(
        {
            "source": str(home / "clips" / "mine.mov"),
            "nested": {"clips": [loose, {"location": loose}]},
            "elsewhere": "/opt/models/weights.safetensors",
        }
    )

    assert shared == {
        "source": "mine.mov",
        "nested": {"clips": ["loose.mp4", {"location": "loose.mp4"}]},
        "elsewhere": "/opt/models/weights.safetensors",
    }


def test_an_object_that_prints_a_private_path_does_not_leak_it(workspace):
    class Loaded:
        def __str__(self):
            return f"Loaded({workspace / 'assets' / 'a.mp4'})"

    shared = step_module.shareable_arguments({"video": Loaded()})

    for private in _private(workspace):
        assert private not in json.dumps(shared, default=str)
    assert "a.mp4" in shared["video"]
