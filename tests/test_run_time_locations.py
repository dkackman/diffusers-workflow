"""A location that only exists once the run computes it is confined too.

Validation reads the document. A path a parent's step composes and hands to a
child workflow, or a `previous_result:` a task reads, is in no document, so
the refusal has to come from the run (dw/location_checks.py).
"""

import json
import os

import pytest
from PIL import Image

from dw.argument_objects import build_objects
from dw.location_checks import (
    location_errors,
    refuse_computed_arguments,
    refuse_computed_names,
)
from dw.security import InvalidInputError, PathTraversalError
from dw.tasks.task import Task
from dw.trust import (
    TRUST_WORKFLOWS_ENV_VAR,
    UntrustedWorkflowError,
    require_trusted_block,
    require_trusted_from_pretrained_arguments,
)
from dw.workflow import workflow_from_definition

REFERENCE = "diffusers.modular_pipelines.minimax_h3.MiniMaxH3ImageReference"
MODEL = {"model_name": "nobody/none"}


@pytest.fixture(autouse=True)
def untrusted(monkeypatch):
    """The posture a server runs on: workflow files are untrusted input."""
    monkeypatch.setenv(TRUST_WORKFLOWS_ENV_VAR, "0")


@pytest.fixture
def folders(tmp_path):
    """(workflow directory, a directory no workflow may read)"""
    inside, outside = tmp_path / "workflows", tmp_path / "private"
    inside.mkdir()
    outside.mkdir()
    for folder in (inside, outside):
        Image.new("RGB", (8, 8)).save(folder / "p.png")
        (folder / "m.pth").write_bytes(b"x")
    return inside, outside


def pipeline_step(loading, **arguments):
    return {
        "name": "s",
        "pipeline": {
            "configuration": {"component_type": "diffusers.StableDiffusionPipeline"},
            "from_pretrained_arguments": loading,
            "arguments": {"prompt": "x", **arguments},
        },
        "result": {"content_type": "image/png"},
    }


def task_step(command, **arguments):
    return {
        "name": "s",
        "task": {"command": command, "arguments": arguments},
        "result": {"content_type": "image/png"},
    }


def compose(value):
    return {
        "name": "t",
        "task": {"command": "compose_text", "arguments": {"parts": [str(value)]}},
        "result": {"content_type": "text/plain"},
    }


def run(folders, steps):
    """Run the steps after checking that validation has nothing to say."""
    inside, _ = folders
    workflow = workflow_from_definition(
        {"id": "parent", "steps": steps},
        str(inside.parent / "out"),
        base_dir=str(inside),
        workflow_dir=str(inside),
    )
    assert workflow.validation_errors() == []
    workflow.run({})


def run_through_a_child(folders, step, value, default):
    """`step` in a child workflow, whose `p` a parent's step computes."""
    child = {"id": "child", "variables": {"p": default}, "steps": [step]}
    (folders[0] / "child.json").write_text(json.dumps(child))
    handed = {"path": "child.json", "arguments": {"p": "previous_result:t"}}
    work = {
        "name": "w",
        "workflow": handed,
        "result": {"content_type": "image/png"},
    }
    run(folders, [compose(value), work])


class TestFromFile:
    STEP = pipeline_step(
        MODEL, references=[{"reference_type": REFERENCE, "from_file": "variable:p"}]
    )

    def test_a_computed_path_outside_the_roots_is_refused(self, folders):
        with pytest.raises(PathTraversalError, match="from_file"):
            run_through_a_child(folders, self.STEP, folders[1] / "p.png", "p.png")

    def test_the_refusal_does_not_say_whether_the_file_exists(self, folders):
        messages = []
        for name in ("p.png", "q.png"):
            with pytest.raises(PathTraversalError) as refused:
                run_through_a_child(folders, self.STEP, folders[1] / name, "p.png")
            messages.append(str(refused.value).replace(name, "NAME"))

        assert messages[0] == messages[1]

    def test_a_link_out_of_the_workflow_directory_is_refused(self, folders):
        os.symlink(folders[1] / "p.png", folders[0] / "link.png")

        with pytest.raises(PathTraversalError, match="from_file"):
            run_through_a_child(folders, self.STEP, "link.png", "p.png")

    def test_a_computed_path_inside_the_workflow_directory_is_read(
        self, folders, monkeypatch
    ):
        built = []
        monkeypatch.setattr(
            "dw.pipeline_processors.pipeline.Pipeline.load",
            lambda self, *a, **k: built.append(self.argument_template["references"][0]),
        )

        with pytest.raises(Exception):
            # Nothing was loaded, so the run stops there
            run_through_a_child(folders, self.STEP, folders[0] / "p.png", "p.png")

        assert type(built[0]).__name__ == "MiniMaxH3ImageReference"


class TestNames:
    """Names no loader confines by itself."""

    @pytest.mark.parametrize("command", ["upscale", "restore_faces", "segment"])
    def test_a_task_s_computed_model_is_refused(self, folders, command):
        extra = {"prompt": "face"} if command == "segment" else {}
        step = task_step(
            command, image="p.png", model_name="previous_result:t", **extra
        )

        with pytest.raises(PathTraversalError, match="model_name"):
            run(folders, [compose(folders[1] / "m.pth"), step])

    @pytest.mark.parametrize(
        "step",
        [
            pipeline_step({"model_name": "variable:p"}),
            task_step("upscale", image="p.png", model_name="variable:p"),
            task_step("restore_faces", image="p.png", model_name="variable:p"),
            task_step("segment", image="p.png", prompt="a", model_name="variable:p"),
        ],
        ids=["pipeline", "upscale", "restore_faces", "segment"],
    )
    def test_a_child_s_computed_model_is_refused(self, folders, step):
        with pytest.raises(PathTraversalError, match="model_name"):
            run_through_a_child(folders, step, folders[1] / "m.pth", "some/repo")

    @pytest.mark.parametrize("kind", ["pipeline", "task"])
    def test_a_model_named_by_a_saved_prompt_is_refused(
        self, folders, monkeypatch, kind
    ):
        prompts = folders[0].parent / "prompts"
        prompts.mkdir()
        (prompts / "m.json").write_text(json.dumps({"text": str(folders[1] / "m.pth")}))
        monkeypatch.setenv("DW_PROMPT_DIR", str(prompts))
        step = (
            pipeline_step({"model_name": "prompt:m"})
            if kind == "pipeline"
            else task_step("upscale", image="p.png", model_name="prompt:m")
        )

        with pytest.raises(PathTraversalError, match="model_name"):
            run(folders, [step])

    def test_a_lora_file_that_climbs_out_of_its_repo_is_refused(self, folders):
        step = pipeline_step(MODEL)
        step["pipeline"]["loras"] = [
            {"model_name": "some/repo", "weight_name": "../../x.safetensors"}
        ]

        with pytest.raises((PathTraversalError, InvalidInputError)):
            refuse_computed_names(step, str(folders[0]))

    def test_a_repo_id_and_a_model_beside_the_workflow_pass(self, folders):
        inside = str(folders[0])
        for name in ("some/repo", os.path.join(inside, "m.pth"), "previous_result:t"):
            refuse_computed_names(task_step("upscale", model_name=name), inside)

    def test_a_trusted_workflow_may_name_any_model(self, folders, monkeypatch):
        monkeypatch.setenv(TRUST_WORKFLOWS_ENV_VAR, "1")

        step = pipeline_step({"model_name": str(folders[1])})
        refuse_computed_names(step, str(folders[0]))


class TestMediaStrings:
    """transformers opens a string's path or URL itself."""

    @pytest.fixture
    def opened(self, monkeypatch):
        seen = []

        def run_task(task, arguments, previous_pipelines=None):
            if task.command != "compose_text":
                seen.append(arguments)
                return Image.new("RGB", (8, 8))
            return real(task, arguments, previous_pipelines)

        real = Task.run
        monkeypatch.setattr(Task, "run", run_task)
        return seen

    @pytest.mark.parametrize("command", ["image_to_text", "depth_estimator"])
    @pytest.mark.parametrize("where", ["file", "url"])
    def test_a_computed_image_string_is_refused(self, folders, opened, command, where):
        outside = folders[1] / "p.png" if where == "file" else "http://127.0.0.1:9/x"
        step = task_step(command, image="previous_result:t")

        with pytest.raises((PathTraversalError, InvalidInputError), match="image"):
            run(folders, [compose(outside), step])

        assert opened == []

    def test_a_computed_image_beside_the_workflow_is_passed_on(self, folders, opened):
        beside = str(folders[0] / "p.png")
        step = task_step("image_to_text", image="previous_result:t")

        run(folders, [compose(beside), step])

        assert opened[0]["image"] == beside

    PUBLIC = "https://93.184.216.34/x.png"

    @pytest.fixture
    def fetched(self, monkeypatch):
        """dw's own fetch, which re-checks each redirect (test_outbound.py)."""
        import io

        seen, data = [], io.BytesIO()
        Image.new("RGB", (8, 8)).save(data, "PNG")

        def safe_get(url, *args, **kwargs):
            seen.append(url)
            return type("Response", (), {"content": data.getvalue()})

        monkeypatch.setattr("dw.argument_media.safe_get", safe_get)
        return seen

    def test_a_computed_url_is_fetched_by_dw_not_the_library(
        self, folders, opened, fetched
    ):
        step = task_step("image_to_text", image="previous_result:t")

        run(folders, [compose(self.PUBLIC), step])

        assert fetched == [self.PUBLIC]
        assert isinstance(opened[0]["image"], Image.Image)

    def test_a_trusted_workflow_s_computed_url_is_left_alone(
        self, folders, opened, fetched, monkeypatch
    ):
        monkeypatch.setenv(TRUST_WORKFLOWS_ENV_VAR, "1")
        step = task_step("image_to_text", image="previous_result:t")

        run(folders, [compose(self.PUBLIC), step])

        assert fetched == [] and opened[0]["image"] == self.PUBLIC

    def test_a_guide_s_computed_video_keeps_the_sound_it_asks_for(self, monkeypatch):
        from dw.argument_media import fetch_computed_urls

        monkeypatch.setattr(
            "dw.argument_media._fetch_audio_video", lambda url, base_dir: "with sound"
        )
        monkeypatch.setattr(
            "dw.argument_media.fetch_video", lambda url, base_dir: "frames"
        )
        for audio, expected in ((True, "with sound"), (False, "frames")):
            guide = {"video": self.PUBLIC, "frame": 0, "audio": audio}
            built = fetch_computed_urls({"guides": [guide]}, videos=True)
            assert built["guides"][0]["video"] == expected

    def test_a_constructor_is_given_media_not_a_url(self, folders, fetched):
        described = {"x_type": dict, "from_arguments": {"image": self.PUBLIC}}

        built = build_objects({"x": described}, str(folders[0]))

        assert isinstance(built["x"]["image"], Image.Image)
        described["from_arguments"] = {"voice_audio": self.PUBLIC}
        with pytest.raises(PathTraversalError, match="voice_audio"):
            build_objects({"x": described}, str(folders[0]))

    def test_an_upper_case_url_and_a_tuple_are_fetched_too(self, fetched):
        from dw.argument_media import fetch_computed_urls

        shouted = self.PUBLIC.replace("https", "HTTPS")
        built = fetch_computed_urls({"image": (shouted,)})
        assert fetched == [self.PUBLIC]
        assert isinstance(built["image"][0], Image.Image)

    def test_fetching_changes_no_argument_another_iteration_shares(self, fetched):
        from dw.argument_media import fetch_computed_urls

        plain = {"image": "p.png", "prompt": self.PUBLIC, "video": self.PUBLIC}
        assert fetch_computed_urls(plain) is plain
        shared = [{"mask_image": self.PUBLIC}]
        built = fetch_computed_urls({"references": shared}, videos=True)
        assert isinstance(built["references"][0]["mask_image"], Image.Image)
        assert shared == [{"mask_image": self.PUBLIC}]

    @pytest.mark.parametrize("command", ["upscale", "restore_faces"])
    def test_a_model_beside_the_workflow_reaches_its_task(
        self, folders, opened, command
    ):
        beside = str(folders[0] / "m.pth")

        run(folders, [task_step(command, image="p.png", model_name=beside)])

        assert opened[0]["model_name"] == beside

    def test_a_pipeline_s_input_images_are_media(self, folders):
        step = pipeline_step(MODEL, input_images=[str(folders[1] / "p.png")])

        errors = location_errors({"steps": [step]}, base_dir=str(folders[0]))

        assert [e["path"].rsplit(".", 1)[1] for e in errors] == ["input_images[0]"]

        step["pipeline"]["arguments"]["input_images"] = [[str(folders[1] / "p.png")]]
        errors = location_errors({"steps": [step]}, base_dir=str(folders[0]))
        assert [e["path"].rsplit(".", 1)[1] for e in errors] == ["input_images[0][0]"]


class TestLoaderPaths:
    """A loader's other keywords, whatever they are called."""

    @staticmethod
    def errors(folders, **loading):
        steps = [pipeline_step({**MODEL, **loading})]
        return location_errors({"steps": steps}, base_dir=str(folders[0]))

    @pytest.mark.parametrize("key", ["vocab_file", "gguf_file", "config", "anything"])
    def test_a_path_outside_the_roots_is_refused(self, folders, key):
        assert self.errors(folders, **{key: str(folders[1] / "m.pth")})
        assert self.errors(folders, **{key: {"nested": [str(folders[1])]}})
        assert self.errors(folders, **{key: str(folders[0] / "m.pth")}) == []
        assert self.errors(folders, **{key: "plain"}) == []

    def test_a_subfolder_may_not_climb(self, folders):
        for climbing in ("../private", "a/../../private", str(folders[1])):
            assert self.errors(folders, subfolder=climbing), climbing
        for plain in ("text_encoder", "a/b", ""):
            assert self.errors(folders, subfolder=plain) == []

    def test_a_computed_subfolder_is_refused(self, folders):
        step = pipeline_step({**MODEL, "subfolder": "variable:p"})

        with pytest.raises(PathTraversalError, match="subfolder"):
            run_through_a_child(folders, step, "../private", "vae")

    def test_a_constructor_never_opens_a_path_outside(self, folders):
        """The answer is the same whether or not the file exists."""
        tokenizer = {
            "tokenizer_type": "transformers.PreTrainedTokenizerFast",
            "from_arguments": {"tokenizer_file": "variable:p"},
        }
        step = pipeline_step(MODEL, tokenizer=tokenizer)
        messages = []
        for name in ("m.pth", "absent"):
            with pytest.raises(PathTraversalError, match="tokenizer_file") as refused:
                run_through_a_child(folders, step, folders[1] / name, "t.json")
            messages.append(str(refused.value).replace(name, "NAME"))

        assert messages[0] == messages[1]

    def test_an_object_built_once_a_step_has_run_is_checked_too(self, folders):
        def described(name):
            return {"x": {"x_type": dict, "from_arguments": {"file": str(name)}}}

        with pytest.raises(PathTraversalError, match="file"):
            build_objects(described(folders[1] / "m.pth"), str(folders[0]))

        for key in ("image", "model_name", "pretrained_model_name_or_path"):
            named = {"x_type": dict, "from_arguments": {key: str(folders[1])}}
            with pytest.raises(PathTraversalError):
                build_objects({"x": named}, str(folders[0]))

        inside = str(folders[0] / "m.pth")
        assert build_objects(described(inside), str(folders[0])) == {
            "x": {"file": inside}
        }

    def test_a_trusted_workflow_may_name_any_path(self, folders, monkeypatch):
        monkeypatch.setenv(TRUST_WORKFLOWS_ENV_VAR, "1")
        assert self.errors(folders, vocab_file=str(folders[1]), subfolder="../x") == []


@pytest.mark.parametrize("key", ["original_config", "original_config_file"])
@pytest.mark.parametrize("value", ["http://127.0.0.1:9/x.yaml", "/etc/hosts"])
def test_a_checkpoint_s_original_config_needs_trust(monkeypatch, key, value):
    """diffusers fetches or opens it itself, past the host and path policy."""
    arguments = {
        "from_single_file": "https://huggingface.co/a/b/blob/main/m.safetensors"
    }
    require_trusted_from_pretrained_arguments(arguments, "the pipeline")

    with pytest.raises(UntrustedWorkflowError, match=key):
        require_trusted_from_pretrained_arguments(
            {**arguments, key: value}, "the pipeline"
        )

    monkeypatch.setenv(TRUST_WORKFLOWS_ENV_VAR, "1")
    require_trusted_from_pretrained_arguments({**arguments, key: value}, "the pipeline")


class TestSingleFile:
    HUB = "https://huggingface.co/some/repo/blob/main/m.safetensors"

    @staticmethod
    def errors(folders, **loading):
        steps = [pipeline_step(loading)]
        return location_errors({"steps": steps}, base_dir=str(folders[0]))

    def test_a_literal_checkpoint_outside_the_roots_is_an_error(self, folders):
        outside = str(folders[1] / "m.safetensors")

        errors = self.errors(folders, from_single_file=outside)

        assert "Move the file into" in errors[0]["message"]
        assert "--trust-workflows" in errors[0]["message"]
        assert [e["path"] for e in errors] == [
            "steps[0].pipeline.from_pretrained_arguments.from_single_file"
        ]

    def test_a_computed_checkpoint_outside_the_roots_is_refused(self, folders):
        step = pipeline_step({"from_single_file": "variable:p"})

        with pytest.raises(PathTraversalError, match="from_single_file"):
            run_through_a_child(folders, step, folders[1] / "m.safetensors", self.HUB)

    def test_a_relative_checkpoint_is_judged_where_diffusers_opens_it(
        self, folders, monkeypatch
    ):
        monkeypatch.chdir(folders[1])
        assert self.errors(folders, from_single_file="m.safetensors")

        monkeypatch.chdir(folders[0])
        assert self.errors(folders, from_single_file="m.safetensors") == []

    def test_a_checkpoint_in_the_asset_library_reaches_the_loader(
        self, folders, monkeypatch
    ):
        """What the refusal tells people to do works."""
        library = folders[0].parent / "assets"
        library.mkdir()
        (library / "m.safetensors").write_bytes(b"x")
        monkeypatch.setenv("DW_ASSET_DIR", str(library))
        loaded = []
        monkeypatch.setattr(
            "diffusers.StableDiffusionPipeline.from_single_file",
            lambda name, **k: loaded.append(name),
        )

        with pytest.raises(Exception):
            # Nothing was loaded, so the run stops there
            run(folders, [pipeline_step({"from_single_file": "asset:m.safetensors"})])

        assert loaded == [str(library / "m.safetensors")]

    def test_a_config_directory_outside_the_roots_is_an_error(self, folders):
        errors = self.errors(folders, from_single_file=self.HUB, config=str(folders[1]))

        assert [e["path"].rsplit(".", 1)[1] for e in errors] == ["config"]

    def test_a_hub_file_and_one_beside_the_workflow_pass(self, folders):
        beside = str(folders[0] / "m.safetensors")
        for name in (self.HUB, beside, "asset:m.safetensors", "variable:checkpoint"):
            assert self.errors(folders, from_single_file=name, config="a/b") == []

    @pytest.mark.parametrize(
        "name",
        [
            "https://huggingface.co/././{outside}/m.pth",
            "https://huggingface.co/../..{outside}/m.pth",
            "https://hf.co/a/b/../../..{outside}/m.pth",
            "https://huggingface.co/a/b/.hf.co/./m.pth",
            "https://huggingface.co/hf.co/../..{outside}/m.pth",
            "http://huggingface.co/a/b/m.safetensors",
            "http://127.0.0.1:9/a/b/m.safetensors",
            "https://huggingface.co.evil.example/a/b/m.safetensors",
            "../private/m.pth",
        ],
    )
    def test_a_url_diffusers_would_read_as_a_path_is_an_error(self, folders, name):
        name = name.format(outside=folders[1])

        assert self.errors(folders, from_single_file=name)

    def test_a_computed_url_that_is_a_path_is_refused(self, folders):
        step = pipeline_step({"from_single_file": "variable:p"})
        value = f"https://huggingface.co/././{folders[1]}/m.pth"

        with pytest.raises(PathTraversalError, match="from_single_file"):
            run_through_a_child(folders, step, value, self.HUB)

    def test_a_hub_url_whose_repo_is_a_folder_here_is_an_error(
        self, folders, monkeypatch
    ):
        """diffusers tries owner/name as a local folder before the Hub."""
        monkeypatch.chdir(folders[1])
        (folders[1] / "some" / "repo").mkdir(parents=True)

        assert self.errors(folders, from_single_file=self.HUB)
        assert (
            self.errors(folders, from_single_file=self.HUB.replace("some", "a")) == []
        )

    def test_diffusers_other_name_for_the_checkpoint_is_an_error(self, folders):
        for key in (
            "pretrained_model_link_or_path",
            "pretrained_model_link_or_path_or_dict",
        ):
            assert self.errors(folders, from_single_file=self.HUB, **{key: self.HUB})

    def test_the_short_hub_host_is_an_error_diffusers_would_hit_later(self, folders):
        """It strips `hf.co/` before `https://hf.co/`, and then finds no repo."""
        from diffusers.loaders.single_file_utils import (
            _extract_repo_id_and_weights_name as parts,
        )

        short = "https://hf.co/a/b/m.gguf"
        assert parts(short)[1] is None
        assert (
            "huggingface.co/owner"
            in (self.errors(folders, from_single_file=short)[0]["message"])
        )
        nested = "https://huggingface.co/a/b/blob/main/x/m.gguf"
        assert self.errors(folders, from_single_file=nested) == []

    def test_a_trusted_workflow_may_name_any_checkpoint(self, folders, monkeypatch):
        monkeypatch.setenv(TRUST_WORKFLOWS_ENV_VAR, "1")
        outside = str(folders[1] / "m.pth")

        assert self.errors(folders, from_single_file=outside, config="../x") == []


class TestCallArguments:
    """What a pipeline is called with is judged by shape, not by a name list."""

    @staticmethod
    def errors(folders, **arguments):
        steps = [pipeline_step(MODEL, **arguments)]
        return location_errors({"steps": steps}, base_dir=str(folders[0]))

    @pytest.mark.parametrize("key", ["images", "videos", "audios", "anything"])
    def test_a_path_or_internal_url_is_refused_whatever_its_key(self, folders, key):
        for value in (str(folders[1] / "p.png"), "http://127.0.0.1:9/x.png"):
            assert self.errors(folders, **{key: value})
            assert self.errors(folders, **{key: [[value]]})
            assert self.errors(folders, **{key: [{"content": [{"url": value}]}]})

    def test_written_text_and_files_beside_the_workflow_pass(self, folders):
        beside = str(folders[0] / "p.png")
        for text in ("/imagine a cat", "http://127.0.0.1:9/ on a sign", "a/../b"):
            errors = self.errors(
                folders, prompt=text, negative_prompt=[text], images=beside
            )
            assert errors == []

    def test_a_computed_image_is_refused_before_a_processor_opens_it(self, folders):
        step = pipeline_step({}, images="previous_result:t")
        kind = {"component_type": "transformers.CLIPImageProcessor"}
        step["pipeline"]["configuration"] = kind

        with pytest.raises(PathTraversalError, match="images"):
            run(folders, [compose(folders[1] / "p.png"), step])

    def test_computed_text_under_a_media_name_is_passed_on(self, folders):
        action = {"command": "gather_inputs", "arguments": {"image": "INT. KITCHEN"}}

        refuse_computed_arguments({"task": action}, str(folders[0]))

    def test_a_computed_name_of_a_file_in_the_server_s_directory_is_refused(
        self, folders, monkeypatch
    ):
        monkeypatch.chdir(folders[1])
        (folders[1] / "only_here.png").write_bytes(b"x")
        action = {"arguments": {"image": "only_here.png"}}

        with pytest.raises(PathTraversalError):
            refuse_computed_arguments({"pipeline": action}, str(folders[0]))

    def test_a_name_the_library_would_open_elsewhere_is_refused(
        self, folders, monkeypatch
    ):
        """The same name beside the workflow does not make the other one safe."""
        monkeypatch.chdir(folders[1])
        (folders[1] / "org").mkdir()
        (folders[1] / "org" / "model").mkdir()

        assert self.errors(folders, images="p.png")
        step = pipeline_step({"model_name": "org/model"})
        assert location_errors({"steps": [step]}, base_dir=str(folders[0]))
        for arguments in ({"image": "p.png"}, {"images": ["p.png"]}):
            with pytest.raises(PathTraversalError):
                refuse_computed_arguments(
                    {"pipeline": {"arguments": arguments}}, str(folders[0])
                )

        monkeypatch.chdir(folders[0])
        assert self.errors(folders, images="p.png") == []

    def test_a_loader_s_name_the_library_would_open_elsewhere_is_refused(
        self, folders, monkeypatch
    ):
        monkeypatch.chdir(folders[1])
        (folders[1] / "vae").mkdir()

        def errors(**loading):
            steps = [pipeline_step({**MODEL, **loading})]
            return location_errors({"steps": steps}, base_dir=str(folders[0]))

        assert errors(vocab_file="m.pth")
        assert errors(pretrained_model_name_or_path={"unet": "vae"})
        # Joined onto the repo's files, so the folder here is never looked at
        assert errors(subfolder="vae", variant="vae") == []
        assert errors(vocab_file="absent.json") == []

    def test_media_dw_loads_itself_is_not_judged_by_the_server_s_directory(
        self, folders, monkeypatch
    ):
        """`image` and `from_file` open beside the workflow, so the same name
        in the server's directory is nothing to do with them."""
        monkeypatch.chdir(folders[1])
        reference = {"reference_type": REFERENCE, "from_file": "p.png"}

        assert self.errors(folders, image="p.png", references=[reference]) == []
        step = {"steps": [task_step("upscale", image="p.png", model_name="a/b")]}
        assert location_errors(step, base_dir=str(folders[0])) == []

    def test_a_name_that_opens_inside_a_root_passes(self, folders, monkeypatch):
        monkeypatch.chdir(folders[0])
        (folders[0] / "org" / "model").mkdir(parents=True)
        action = {"arguments": {"image": "p.png", "images": ["p.png"]}}

        refuse_computed_arguments({"pipeline": action}, str(folders[0]))
        refuse_computed_names(pipeline_step({"model_name": "org/model"}), folders[0])

    def test_a_trusted_workflow_may_use_the_server_s_directory(
        self, folders, monkeypatch
    ):
        monkeypatch.setenv(TRUST_WORKFLOWS_ENV_VAR, "1")
        monkeypatch.chdir(folders[1])
        (folders[1] / "org" / "model").mkdir(parents=True)

        step = pipeline_step({"model_name": "org/model"}, images="p.png")
        assert location_errors({"steps": [step]}, base_dir=str(folders[0])) == []

    @pytest.mark.parametrize(
        "url",
        [
            "file:///etc/hosts",
            "file:/etc/hosts",
            "FILE:///etc/hosts",
            "HTTP://127.0.0.1:9/x.png",
            "rtsp://127.0.0.1/x",
            "s3://bucket/x",
        ],
    )
    def test_a_url_in_any_spelling_is_judged(self, folders, url):
        assert self.errors(folders, anything=url)
        assert self.errors(folders, anything=[{"url": url}])

    def test_an_object_under_a_media_name_is_judged_inside(self, folders):
        outside, internal = str(folders[1] / "p.png"), "http://127.0.0.1:9/x"
        for value in ({"path": outside}, [{"url": internal}], [[{"path": outside}]]):
            assert self.errors(folders, audio=value), value
        for value in ({"path": outside}, [{"url": internal}], "file:/etc/hosts"):
            action = {"arguments": {"audio": value}}
            with pytest.raises(PathTraversalError):
                refuse_computed_arguments({"pipeline": action}, str(folders[0]))

    def test_a_list_of_names_is_judged_one_by_one(self, folders):
        def errors(**keys):
            step = pipeline_step(MODEL)
            step["pipeline"]["ip_adapter"] = {"model_name": "a/b", **keys}
            return location_errors({"steps": [step]}, base_dir=str(folders[0]))

        assert errors(model_name=["a/b", str(folders[1])])
        assert errors(weight_name=["x.safetensors", "../../x.safetensors"])
        assert errors(model_name=["a/b"], weight_name=["x.safetensors"]) == []

    def test_text_under_any_prompt_name_passes(self, folders):
        for key in ("prompt_2", "negative_prompt", "system_prompt", "instructions"):
            assert self.errors(folders, **{key: "/imagine a cat"}) == [], key
        assert self.errors(folders, audio_prompt=str(folders[1] / "p.png"))

    def test_a_relative_input_image_is_refused_where_the_model_opens_it(
        self, folders, monkeypatch
    ):
        monkeypatch.chdir(folders[1])
        action = {"arguments": {"input_images": [["p.png"]]}}

        with pytest.raises(PathTraversalError, match="input_images"):
            refuse_computed_arguments({"pipeline": action}, str(folders[0]))

    @pytest.mark.parametrize("trusted", ["0", "1"])
    def test_an_input_image_beside_the_server_is_not_looked_for_elsewhere(
        self, folders, monkeypatch, trusted
    ):
        """OmniGen opens it from the server's directory, here one it may read."""
        monkeypatch.setenv(TRUST_WORKFLOWS_ENV_VAR, trusted)
        output = folders[0] / "sub"
        output.mkdir()
        (output / "only.png").write_bytes(b"x")
        monkeypatch.chdir(output)

        assert self.errors(folders, input_images=["only.png"]) == []

    def test_a_voice_preset_is_a_name_or_a_file_it_may_read(self, folders, monkeypatch):
        (folders[1] / "voice.npz").write_bytes(b"x")
        monkeypatch.chdir(folders[1])

        def check(preset):
            arguments = {"text": "/hi", "model_name": "a/b", "voice_preset": preset}
            action = {"command": "generate_speech", "arguments": arguments}
            errors = location_errors(
                {"steps": [{"name": "s", "task": action}]}, base_dir=str(folders[0])
            )
            try:
                refuse_computed_arguments({"task": action}, str(folders[0]))
            except PathTraversalError:
                return bool(errors)
            assert errors == []
            return False

        outside = str(folders[1] / "voice")
        for preset in (outside, outside + ".npz", "voice", "voice.npz", "../voice"):
            assert check(preset), preset
        for preset in ("v2/en_speaker_6", str(folders[0] / "voice.npz")):
            assert not check(preset), preset

    def test_settings_that_are_text_pass(self, folders, monkeypatch):
        monkeypatch.chdir(folders[1])
        (folders[1] / "docs").mkdir()
        step = task_step(
            "text_generation", generate_kwargs={"stop_strings": ["/", "..", "docs"]}
        )
        assert location_errors({"steps": [step]}, base_dir=str(folders[0])) == []
        plain = {"stop_strings": ["/", "docs"], "output_type": "docs", "style": "/x"}
        assert self.errors(folders, **plain) == []

    @pytest.mark.parametrize("trusted", [False, True])
    def test_text_shaped_like_a_chat_reaches_no_model(self, monkeypatch, trusted):
        """transformers opens the file an audio or image part names."""
        from dw.tasks.speech_generation import generate_speech
        from dw.tasks.text_generation import generate_text

        class Loaded(Exception):
            pass

        def load(*args, **kwargs):
            raise Loaded

        monkeypatch.setenv(TRUST_WORKFLOWS_ENV_VAR, "1" if trusted else "0")
        monkeypatch.setattr("dw.tasks.speech_generation.cached_model", load)
        monkeypatch.setattr("dw.tasks.text_generation.cached_model", load)
        part = {"type": "audio", "path": "/outside/a.wav"}
        chat = [{"role": "user", "content": [part]}]
        for task in (generate_speech, generate_text):
            with pytest.raises(Loaded if trusted else UntrustedWorkflowError):
                task(chat)
            with pytest.raises(Loaded):
                task("/plain text")

    def test_a_task_s_revision_may_not_leave_the_cache(self, folders):
        def errors(revision):
            step = task_step("text_generation", prompt="x", revision=revision)
            return location_errors({"steps": [step]}, base_dir=str(folders[0]))

        assert errors("/etc/hosts") and errors("../../x")
        assert errors("main") == [] and errors("refs/pr/3") == []

    @pytest.mark.parametrize("block", ["loras", "ip_adapter", "loader"])
    def test_a_revision_in_a_pipeline_may_not_either(self, folders, block):
        def errors(revision):
            named = {"model_name": "a/b", "revision": revision}
            step = pipeline_step(named if block == "loader" else MODEL)
            if block != "loader":
                step["pipeline"][block] = [named] if block == "loras" else named
            return location_errors({"steps": [step]}, base_dir=str(folders[0]))

        assert len(errors("/etc/hosts")) == len(errors("../../x")) == 1
        assert errors("main") == []

    def test_a_url_a_library_would_fetch_is_refused(self, folders):
        """Even a public one: it would follow that host's redirect anywhere."""
        public = "https://93.184.216.34/x.png"
        for key in ("images", "audio", "prompt_audio", "anything"):
            errors = self.errors(folders, **{key: public})
            assert "follow a redirect" in errors[0]["message"], key
        assert self.errors(folders, hold_audio=public) == []  # dw loads that one
        described = {"media_type": "image", "location": public}
        assert self.errors(folders, images=[described], image=public) == []

    def test_a_quantization_config_s_file_is_judged(self, folders):
        step = pipeline_step(MODEL)
        step["pipeline"]["quantization_config"] = {
            "configuration": {"config_type": "transformers.GgufConfig"},
            "arguments": {"gguf_file": str(folders[1] / "m.pth")},
        }

        assert location_errors({"steps": [step]}, base_dir=str(folders[0]))

    def test_a_field_beside_an_object_s_media_is_judged(self, folders):
        image, outside = Image.new("RGB", (8, 8)), str(folders[1] / "m.pth")
        from dw.type_helpers import load_type_from_name

        kind = load_type_from_name(REFERENCE)
        described = {"reference_type": kind, "from_previous_result": image}

        assert build_objects({"x": described}, str(folders[0]))["x"].image is image
        with pytest.raises(PathTraversalError, match="extra"):
            build_objects({"x": {**described, "extra": outside}}, str(folders[0]))

    def test_an_ip_adapter_takes_only_its_own_keys(self, folders):
        def refused(**keys):
            step = pipeline_step(MODEL)
            step["pipeline"]["ip_adapter"] = {"model_name": "a/b", **keys}
            try:
                require_trusted_block(step["pipeline"], "pipeline")
            except UntrustedWorkflowError:
                return True
            return bool(location_errors({"steps": [step]}, base_dir=str(folders[0])))

        assert refused(image_encoder_folder="../../x")
        assert refused(use_safetensors=False)
        assert refused(cache_dir="x")
        assert not refused(image_encoder_folder="models/image_encoder", scale=0.5)

    def test_a_constructor_may_not_redirect_a_download(self):
        with pytest.raises(UntrustedWorkflowError, match="cache_dir"):
            build_objects({"x": {"x_type": dict, "from_arguments": {"cache_dir": "x"}}})
