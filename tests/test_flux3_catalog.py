"""The FLUX 3 Image Klein catalog: the upsampler builtins, the templates' settings
and their placement. The vendor values here are the ones the design states."""

import json
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILTINS = os.path.join(ROOT, "dw", "workflows")
PUP = "black-forest-labs/flux-3-image-klein-pup"
PUP_PIN = "3f3edb52b2c55de0d49feab28598b68f7f8e4830"


def load(path):
    with open(path) as f:
        return json.load(f)


def generation_steps(definition):
    return [
        s
        for s in definition["steps"]
        if s.get("task", {}).get("command") == "text_generation"
    ]


@pytest.mark.parametrize(
    "name,key",
    [
        ("flux3_klein_upsample.json", "t2i"),
        ("flux3_klein_upsample_edit.json", "i2i"),
    ],
)
def test_each_upsampler_runs_the_pinned_pup_as_bfl_does(name, key):
    definition = load(os.path.join(BUILTINS, name))
    (step,) = generation_steps(definition)
    args = step["task"]["arguments"]
    # The pin is declared once, as the builtin's variables (#1642), so a
    # composing parent can pass it; both revision sites read the same one.
    declared = definition["variables"]
    assert declared["model_name"] == PUP
    assert declared["revision"] == PUP_PIN
    assert declared["max_new_tokens"] == 3584
    assert args["model_name"] == "variable:model_name"
    assert args["revision"] == "variable:revision"
    assert args["system_prompt"] == {
        "from_hub": {
            "repo": "variable:model_name",
            "file": "system_prompts.json",
            "revision": "variable:revision",
            "key": key,
        }
    }
    assert args["chat_template_kwargs"] == {"enable_thinking": False}
    assert args["max_new_tokens"] == "variable:max_new_tokens"


def test_the_edit_upsampler_wraps_the_instruction_in_bfl_s_scaffold():
    definition = load(os.path.join(BUILTINS, "flux3_klein_upsample_edit.json"))
    compose = next(
        s for s in definition["steps"] if s["task"]["command"] == "compose_text"
    )
    parts = compose["task"]["arguments"]["parts"]
    assert parts == [
        "Reference images follow in order (the first image, the second image, ...).\nUser request: ",
        "variable:instruction",
        "\nOutput the caption.",
    ]
    assert compose["task"]["arguments"]["separator"] == ""
    (step,) = generation_steps(definition)
    assert step["task"]["arguments"]["image"] == "variable:images"
    assert step["task"]["arguments"]["repetition_penalty"] == 1.0
    assert "bbfe317d" in definition["description"]


TEMPLATES = os.path.join(ROOT, "workflows", "templates", "flux3")
KLEIN = "black-forest-labs/flux-3-image-klein"


def klein_steps(definition):
    return [
        s
        for s in definition["steps"]
        if s.get("pipeline", {}).get("from_pretrained_arguments", {}).get("model_name")
        == KLEIN
    ]


def flux3_definitions():
    paths = [
        os.path.join(TEMPLATES, n)
        for n in sorted(os.listdir(TEMPLATES))
        if n.endswith(".json")
    ]
    paths.append(os.path.join(ROOT, "workflows", "models", "flux3-klein.json"))
    return paths


@pytest.mark.parametrize("path", flux3_definitions())
def test_every_flux3_pipeline_step_places_every_component(path):
    steps = klein_steps(load(path))
    assert steps, f"{path} runs no Klein step"
    for step in steps:
        components = step["pipeline"]["configuration"]["components"]
        for name in ("transformer", "text_encoder", "vae"):
            assert components.get(name, {}).get("device") == "cuda", (path, name)
        assert components["text_encoder"].get("residency") is None


@pytest.mark.parametrize("path", flux3_definitions())
def test_every_klein_step_runs_the_distilled_schedule_without_guidance(path):
    for step in klein_steps(load(path)):
        args = step["pipeline"]["arguments"]
        assert args["num_inference_steps"] == 16
        assert "guidance_scale" not in args and "negative_prompt" not in args
        assert args["output"] == "images"


@pytest.mark.parametrize("path", flux3_definitions())
def test_size_variables_are_held_to_the_16_pixel_grid(path):
    definition = load(path)
    constraints = definition.get("variable_constraints", {})
    for name in ("width", "height"):
        if name in definition.get("variables", {}):
            assert (
                constraints[name]["modulus"] == 16
                and constraints[name].get("remainder", 0) == 0
            )


def test_the_16_step_default_is_the_distilled_pipeline_s():
    from diffusers.modular_pipelines.flux3.modular_blocks_flux3_distilled import (
        Flux3DistilledCoreDenoiseStep,
    )

    defaults = {p.name: p.default for p in Flux3DistilledCoreDenoiseStep().inputs}
    assert defaults["num_inference_steps"] == 16


def test_the_16_pixel_grid_is_the_vae_scale_times_the_2x2_packing():
    import inspect

    from diffusers.modular_pipelines.flux3 import before_denoise

    # Source check: the multiple is derived from the loaded VAE, so it cannot
    # be read without weights; 8 (VAE) * 2 (packing) = 16 is the vendor's.
    assert "vae_scale_factor * 2" in inspect.getsource(before_denoise)


def test_upsample_then_generate_feeds_the_builtin_caption_to_klein():
    definition = load(os.path.join(TEMPLATES, "upsample-then-generate.json"))
    first, second = definition["steps"]
    assert first["workflow"]["path"] == "builtin:flux3_klein_upsample.json"
    assert first["release_models"] is True
    assert first["result"]["subfolder"] == "intermediate"
    assert (
        second["pipeline"]["arguments"]["prompt"] == f"previous_result:{first['name']}"
    )


@pytest.mark.parametrize("name", ["image-edit.json", "multi-reference.json"])
def test_the_edit_templates_show_the_upsampler_the_pipeline_s_references(name):
    definition = load(os.path.join(TEMPLATES, name))
    upsample = next(s for s in definition["steps"] if "workflow" in s)
    assert upsample["workflow"]["path"] == "builtin:flux3_klein_upsample_edit.json"
    (klein,) = klein_steps(definition)
    assert (
        upsample["workflow"]["arguments"]["images"]
        == klein["pipeline"]["arguments"]["image"]
    )
    assert (
        klein["pipeline"]["arguments"]["prompt"]
        == f"previous_result:{upsample['name']}"
    )


def test_multi_reference_states_the_ten_reference_cap_and_the_naming():
    description = load(os.path.join(TEMPLATES, "multi-reference.json"))["description"]
    assert "10 references" in description
    assert "<ref_image_0>" in description


def test_the_layout_caption_carries_tags_and_a_0_to_1000_box_table():
    with open(os.path.join(ROOT, "prompts", "flux3", "balloons_layout.json")) as f:
        text = json.load(f)["text"]
    table = json.loads(text[text.index("[") :])
    assert table and all({"id", "bbox", "desc"} <= set(row) for row in table)
    for row in table:
        assert f"<{row['id']}>" in text
        top, left, bottom, right = row["bbox"]
        assert 0 <= top < bottom <= 1000 and 0 <= left < right <= 1000
    assert klein_steps(load(os.path.join(TEMPLATES, "layout-boxes.json")))


@pytest.mark.parametrize("path", flux3_definitions())
def test_every_klein_step_skips_the_repo_s_prompt_upsampler(path):
    # The repo's modular index also names an 18.8 GB prompt_upsampler (from the -pup
    # repo); load_components() with no names pulls it too, and with Klein's ~19 GB
    # that overflows a 24 GB card while loading (#1168)
    for step in klein_steps(load(path)):
        load_arguments = step["pipeline"]["configuration"]["load_components"]
        assert load_arguments["names"] == [
            "text_encoder",
            "tokenizer",
            "transformer",
            "vae",
        ], path


KLEIN_DEFINITIONS = [
    "workflows/templates/flux3/text-to-image.json",
    "workflows/templates/flux3/image-edit.json",
    "workflows/templates/flux3/multi-reference.json",
    "workflows/templates/flux3/layout-boxes.json",
    "workflows/templates/flux3/upsample-then-generate.json",
    "workflows/templates/flux3/typography.json",
    "workflows/models/flux3-klein.json",
]


@pytest.mark.parametrize("path", KLEIN_DEFINITIONS)
def test_every_klein_definition_removes_the_in_pipeline_upsampler(path):
    """#1168: the block always runs and needs the 18.8 GB upsampler loaded"""
    definition = load(os.path.join(ROOT, path))
    klein = [
        s["pipeline"]["configuration"]
        for s in definition["steps"]
        if "pipeline" in s
        and s["pipeline"]["configuration"].get("component_type") == "ModularPipeline"
    ]
    assert klein
    for configuration in klein:
        assert configuration["remove_blocks"] == ["prompt_upsampler"]


def test_the_typography_suffix_is_the_one_the_lettering_a_b_measured():
    """#1960: the suffix is the record's arm (b), verbatim; a reworded one is unmeasured"""
    with open(os.path.join(ROOT, "bench", "records", "ideogram4.md")) as f:
        record = f.read()
    heading = record.index("### Prompts: Klein typography arm (b)")
    measured = re.search(r"`([^`]+)`", record[heading:]).group(1)
    definition = load(os.path.join(TEMPLATES, "typography.json"))
    typeset, klein = definition["steps"]
    assert typeset["task"]["command"] == "compose_text"
    arguments = typeset["task"]["arguments"]
    assert arguments["parts"] == ["variable:prompt", measured]
    assert arguments["separator"] == " "
    assert klein["pipeline"]["arguments"]["prompt"] == "previous_result:typeset"
    # The 2048x2048 run fits a 24 GB card only with the tiled decode (#1960)
    vae = klein["pipeline"]["configuration"]["components"]["vae"]
    assert vae["enable_tiling"] is True


@pytest.mark.parametrize("name", ["image-edit.json", "multi-reference.json"])
def test_reference_edit_tiles_the_vae_encode(name):
    # A 4.2 MP reference OOMs Klein's VAE encode on a 24 GB card untiled (#1996)
    definition = load(os.path.join(TEMPLATES, name))
    edit = definition["steps"][-1]
    vae = edit["pipeline"]["configuration"]["components"]["vae"]
    assert vae["enable_tiling"] is True
