"""#1899: a template's declared variables are read by a step.

`templates/image-to-image` declared `width` and `height`, and
`templates/community-pipeline` `num_images_per_prompt`, that no step read, so
a caller who set one got the "nothing in this workflow reads" warning (#1839)
from a template's own variable list."""

import json
from pathlib import Path

import pytest

from dw.argument_warnings import _read_variable_names, workflow_argument_warnings

TEMPLATES = Path(__file__).resolve().parent.parent / "workflows" / "templates"


def load(name):
    return json.loads((TEMPLATES / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["image-to-image.json", "community-pipeline.json"])
def test_every_declared_variable_is_read(name):
    definition = load(name)
    declared = definition["variables"]
    assert set(declared) - _read_variable_names(definition, declared) == set()


def test_image_to_image_passes_its_canvas_to_the_pipeline():
    definition = load("image-to-image.json")
    arguments = definition["steps"][0]["pipeline"]["arguments"]
    assert arguments["width"] == "variable:width"
    assert arguments["height"] == "variable:height"
    # FluxImg2ImgPipeline's own default canvas, so wiring them changes no
    # default run
    assert (definition["variables"]["width"], definition["variables"]["height"]) == (
        1024,
        1024,
    )
    warnings = workflow_argument_warnings(definition, {"width": 768, "height": 512})
    assert not any("nothing in this workflow reads" in w for w in warnings), warnings


def test_community_pipeline_declares_no_image_count():
    """The edit step denoises the one image's inverted latents, so there is
    no count to pass: the variable is gone rather than wired."""
    definition = load("community-pipeline.json")
    assert "num_images_per_prompt" not in definition["variables"]
    assert "num_images_per_prompt" not in json.dumps(definition["steps"])
