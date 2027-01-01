"""`transformer_build` on the reference-to-video template (#2340) and the chained
and composed ones (#2341), and the refusal of a quantization config this server
can't load (#2340)."""

import json
import re
from pathlib import Path

import diffusers
import pytest

from dw import plan_downloads, validation
from dw.host_ram_declared import declared_mb
from dw.presets import effective_variables, preset_errors
from dw.quantizer_requirements import REQUIREMENTS
from dw.server.host_ram_need import memory_key
from dw.server.observed_cost import _bucket_key
from dw.workflow import Workflow

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "workflows" / "templates" / "minimax" / "reference-to-video.json"
CLASS = "ComfyQuantizationConfig"
COMFY = {"transformer_build": "comfy_int8"}
CONFIG_TYPE = (
    "steps[0].pipeline.transformer_ref.quantization_config.configuration.config_type"
)


def template():
    return json.loads(TEMPLATE.read_text(encoding="utf-8"))


def errors(arguments, definition=None):
    workflow = Workflow(definition or template(), ".", str(TEMPLATE))
    return workflow.validation_errors(arguments)


def pipeline_for(arguments):
    workflow = Workflow(template(), ".", str(TEMPLATE))
    return workflow.expanded_definition(arguments)["steps"][0]["pipeline"]


@pytest.fixture
def server(monkeypatch):
    """A server of `device`, whose diffusers has the class or not."""

    def build(device, has_class):
        monkeypatch.setattr(validation, "get_device_type", lambda *a: device)
        if has_class:
            monkeypatch.setattr(diffusers, CLASS, type(CLASS, (), {}), raising=False)
        elif hasattr(diffusers, CLASS):
            # diffusers imports a name again when it is next asked for, unless
            # the name is out of its lazy index too
            monkeypatch.delitem(diffusers._class_to_module, CLASS)
            monkeypatch.delattr(diffusers, CLASS)
            assert not hasattr(diffusers, CLASS)

    return build


class TestTheTemplate:
    def test_the_default_is_the_run_without_the_selector(self):
        plain = template()
        del plain["steps"][0]["pipeline"]["transformer_ref"]
        default = pipeline_for({})
        assert default == pipeline_for({"transformer_build": "sdnq"})
        assert (
            default
            == Workflow(plain, ".", str(TEMPLATE)).expanded_definition({})["steps"][0][
                "pipeline"
            ]
        )
        assert memory_key(template(), {}) == memory_key(plain, {})
        assert declared_mb(template(), {}) is None

    def test_the_comfy_build_declares_the_pinned_file_and_config(self):
        block = pipeline_for(COMFY)["transformer_ref"]
        source = block["from_pretrained_arguments"]
        assert "enabled" not in block
        assert source["revision"] == "3f57e8291d2ef846f9a074b1b76d2767db434abe"
        assert re.fullmatch(r"[0-9a-f]{40}", source["config_revision"])
        # the file the loader and the plan read out of the URL, at the commit
        files = plan_downloads._walk(
            Workflow(template(), ".", str(TEMPLATE)).expanded_definition(COMFY),
            None,
            None,
        )[3]
        assert (
            "Comfy-Org/MiniMax-H3",
            "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors",
            source["revision"],
        ) in files

    def test_the_comfy_build_declares_its_own_host_ram(self):
        assert declared_mb(template(), COMFY) == 50 * 1024
        assert declared_mb(template(), {**COMFY, "host_ram_gb": 60}) == 60 * 1024

    def test_weights_dtype_reaches_only_the_text_encoder(self):
        def changed(dtype):
            return pipeline_for({**COMFY, "weights_dtype": dtype})

        four, eight = changed("{int4}"), changed("{int8}")
        assert four["transformer_ref"] == eight["transformer_ref"]
        assert four != eight

    def test_each_build_keeps_its_own_history(self):
        assert memory_key(template(), {}) != memory_key(template(), COMFY)
        assert _bucket_key(template(), {}) != _bucket_key(template(), COMFY)
        assert _bucket_key(template(), {}) == _bucket_key(
            template(), {"transformer_build": "sdnq"}
        )

    def test_the_text_names_the_source_the_license_and_the_seed(self):
        text = template()["description"]
        for phrase in (
            "`transformer_build`",
            "Comfy-Org/MiniMax-H3",
            "minimax_h3_ref2va_int8_convrot.safetensors",
            "MiniMax H3 Community License",
            "same seed gives a different clip on each build",
        ):
            assert phrase in text, phrase


class TestTheChainedAndComposedTemplates:
    """The same selector, with the same settings, on six more templates (#2341)."""

    TIERED = (
        "chain-matched-and-aligned",
        "chain-matched-to-audio",
        "chain-video-continuity",
        "dialogue-short",
        "music-video",
    )
    ALL = (*TIERED, "composable-references")
    # `every` runs a check on all six, `tiered` on the five with a `tier`
    every = pytest.mark.parametrize("name", ALL)
    tiered = pytest.mark.parametrize("name", TIERED)

    @staticmethod
    def path(name):
        return TEMPLATE.with_name(f"{name}.json")

    def definition(self, name):
        return json.loads(self.path(name).read_text(encoding="utf-8"))

    def workflow(self, name, definition=None, output_dir="."):
        definition = definition or self.definition(name)
        return Workflow(definition, str(output_dir), str(self.path(name)))

    @staticmethod
    def ref2va(definition):
        """The pipeline block of each step that loads the Ref2VA model."""
        found = []
        for step in definition["steps"]:
            source = step.get("pipeline", {}).get("from_pretrained_arguments", {})
            if source.get("workflow") == "ref2va":
                found.append(step["pipeline"])
        return found

    def without_the_selector(self, name):
        definition = self.definition(name)
        for pipeline in self.ref2va(definition):
            del pipeline["transformer_ref"]
        del definition["presets"]["transformer_build"]
        for variable in ("transformer_build", "use_comfy_transformer"):
            del definition["variables"][variable]
        definition["cost_drivers"].remove("transformer_build")
        return definition

    def test_these_are_all_the_templates_that_offer_it(self):
        offering = {
            path.stem
            for path in (ROOT / "workflows").rglob("*.json")
            if "transformer_build"
            in json.loads(path.read_text(encoding="utf-8")).get("variables", {})
        }
        assert offering == {TEMPLATE.stem, *self.ALL}

    @every
    def test_the_settings_are_reference_to_videos(self, name):
        definition, reference = self.definition(name), template()
        assert preset_errors(definition) == []
        assert (
            definition["presets"]["transformer_build"]
            == reference["presets"]["transformer_build"]
        )
        for variable in ("transformer_build", "use_comfy_transformer"):
            assert definition["variables"][variable] == reference["variables"][variable]
        (pipeline,) = self.ref2va(definition)
        (expected,) = self.ref2va(reference)
        assert pipeline["transformer_ref"] == expected["transformer_ref"]
        assert "transformer_build" in definition["cost_drivers"]

    @every
    def test_the_default_run_is_unchanged(self, name):
        plain = self.without_the_selector(name)
        steps = self.workflow(name).expanded_definition({})["steps"]
        assert steps == self.workflow(name, plain).expanded_definition({})["steps"]
        assert memory_key(self.definition(name), {}) == memory_key(plain, {})
        assert declared_mb(self.definition(name), {}) == declared_mb(plain, {})

    @every
    def test_the_comfy_build_reaches_every_ref2va_step(self, name):
        expanded = self.workflow(name).expanded_definition(COMFY)
        blocks = [p["transformer_ref"] for p in self.ref2va(expanded)]
        assert blocks
        for block in blocks:
            assert block == pipeline_for(COMFY)["transformer_ref"]

    @every
    def test_both_builds_validate(self, name, server, tmp_path):
        server("cuda", True)
        for arguments in ({}, {"transformer_build": "sdnq"}, COMFY):
            workflow = self.workflow(name, output_dir=tmp_path)
            assert workflow.validation_errors(arguments) == [], arguments

    @every
    def test_no_cuda_refuses_the_comfy_build_only(self, name, server, tmp_path):
        server("mps", True)

        def refusals(arguments):
            found = self.workflow(name, output_dir=tmp_path).validation_errors(
                arguments
            )
            return [e["message"] for e in found if CLASS in e["message"]]

        assert refusals({}) == []
        assert refusals(COMFY)
        for message in refusals(COMFY):
            assert 'use transformer_build="sdnq"' in message

    @tiered
    def test_the_build_decides_the_host_ram_over_the_tier(self, name):
        definition = self.definition(name)
        assert list(definition["presets"]) == ["tier", "transformer_build"]
        best = {"tier": "best"}
        assert declared_mb(definition, {}) == 51 * 1024
        assert declared_mb(definition, best) == 69 * 1024
        assert (
            declared_mb(definition, {**best, "transformer_build": "sdnq"}) == 69 * 1024
        )
        for tier in ("draft", "standard", "best"):
            assert declared_mb(definition, {**COMFY, "tier": tier}) == 50 * 1024
        explicit = {**best, **COMFY, "host_ram_gb": 60}
        assert declared_mb(definition, explicit) == 60 * 1024

    @tiered
    def test_the_build_leaves_the_rest_of_the_tier_alone(self, name):
        definition = self.definition(name)
        sdnq = effective_variables(definition, {"tier": "best"})
        comfy = effective_variables(definition, {"tier": "best", **COMFY})
        assert {key for key in sdnq if sdnq[key] != comfy[key]} == {
            "transformer_build",
            "use_comfy_transformer",
            "host_ram_gb",
        }

    def test_without_a_tier_only_the_comfy_build_declares_host_ram(self):
        definition = self.definition("composable-references")
        assert declared_mb(definition, {}) is None
        assert declared_mb(definition, COMFY) == 50 * 1024
        assert declared_mb(definition, {**COMFY, "host_ram_gb": 60}) == 60 * 1024

    @every
    def test_each_build_keeps_its_own_history(self, name):
        definition = self.definition(name)
        assert memory_key(definition, {}) != memory_key(definition, COMFY)
        assert _bucket_key(definition, {}) != _bucket_key(definition, COMFY)

    @every
    def test_the_text_is_reference_to_videos(self, name):
        def said(text):
            start = text.index("`transformer_build` picks")
            end = "different clip on each build."
            return text[start : text.index(end) + len(end)]

        assert said(self.definition(name)["description"]) == said(
            template()["description"]
        )


class TestTheRefusals:
    def test_a_server_with_cuda_and_the_class_takes_both_builds(self, server):
        server("cuda", True)
        assert errors({}) == []
        assert errors(COMFY) == []

    @pytest.mark.parametrize("has_class", [True, False])
    @pytest.mark.parametrize("device", ["mps", "cpu"])
    def test_no_cuda_refuses_it_and_names_the_way_out(self, server, device, has_class):
        server(device, has_class)
        (error,) = [e for e in errors(COMFY) if CLASS in e["message"]]
        assert error["path"] == CONFIG_TYPE
        assert "needs CUDA" in error["message"] and device in error["message"]
        assert 'use transformer_build="sdnq"' in error["message"]
        assert ("0.44.0" in error["message"]) is not has_class

    @pytest.mark.parametrize("device", ["mps", "cpu", "cuda"])
    def test_the_default_draws_no_refusal_anywhere(self, server, device):
        server(device, False)
        assert [e for e in errors({}) if CLASS in e["message"]] == []

    def test_a_mac_validates_the_default(self, server):
        server("mps", False)
        assert errors({}) == []

    def test_an_old_diffusers_is_refused_once_with_the_release(self, server):
        server("cuda", False)
        (error,) = errors(COMFY)
        assert error["path"] == CONFIG_TYPE
        assert "diffusers 0.44.0 or newer" in error["message"]
        assert diffusers.__version__ in error["message"]
        assert "sdnq" in error["message"]

    def test_an_unknown_build_is_refused_naming_the_choices(self, server):
        server("cuda", True)
        (error,) = errors({"transformer_build": "gguf"})
        assert error["path"] == "arguments.transformer_build"
        assert "comfy_int8" in error["message"] and "sdnq" in error["message"]

    def test_a_config_no_preset_switched_on_gets_no_advice(self, server):
        server("mps", True)
        definition = template()
        definition["steps"][0]["pipeline"]["transformer_ref"]["enabled"] = True
        (error,) = [e for e in errors({}, definition) if CLASS in e["message"]]
        assert "; use " not in error["message"]

    def test_the_requirement_names_the_first_release_with_the_class(self):
        from packaging.version import Version

        installed = Version(Version(diffusers.__version__).base_version)
        for name, needs in REQUIREMENTS.items():
            if installed >= Version(needs.diffusers):
                assert hasattr(diffusers, name)
            elif installed.release[:2] != Version(needs.diffusers).release[:2]:
                assert not hasattr(diffusers, name)


class TestTheOneAllowedOverlap:
    """Two selectors may both set `host_ram_gb`: the later one wins, so a
    template lists `transformer_build` after `tier` (docs/WORKFLOW_GUIDE.md)."""

    TIER = {
        "standard": {"host_ram_gb": 51},
        "best": {"host_ram_gb": 69},
    }

    def tiered(self, after=True):
        definition = template()
        definition["variables"]["tier"] = "standard"
        definition["variables"]["host_ram_gb"] = 51
        build = definition["presets"]["transformer_build"]
        ordered = [("tier", self.TIER), ("transformer_build", build)]
        definition["presets"] = dict(ordered if after else reversed(ordered))
        return definition

    def test_the_build_listed_after_the_tier_wins(self):
        definition = self.tiered()
        assert preset_errors(definition) == []
        assert declared_mb(definition, {**COMFY, "tier": "best"}) == 50 * 1024
        # whatever order the caller passed them in
        assert declared_mb(definition, {"tier": "best", **COMFY}) == 50 * 1024
        assert declared_mb(definition, {"tier": "best"}) == 69 * 1024
        assert declared_mb(definition, {}) == 51 * 1024

    def test_listed_before_the_tier_it_would_lose(self):
        definition = self.tiered(after=False)
        assert effective_variables(definition, COMFY)["host_ram_gb"] == 51

    @pytest.mark.parametrize(
        "path",
        sorted((ROOT / "workflows").rglob("*.json")),
        ids=lambda path: str(path.relative_to(ROOT)),
    )
    def test_no_catalog_workflow_overlaps_on_anything_else(self, path):
        presets = json.loads(path.read_text(encoding="utf-8")).get("presets") or {}
        sets = {
            selector: {name for bundle in bundles.values() for name in bundle}
            for selector, bundles in presets.items()
        }
        order = list(sets)
        for index, first in enumerate(order):
            for second in order[index + 1 :]:
                shared = sets[first] & sets[second]
                assert shared <= {"host_ram_gb"}, (first, second, shared)
                if shared:
                    assert second == "transformer_build"
