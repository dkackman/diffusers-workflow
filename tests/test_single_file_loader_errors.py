"""A from_single_file block on a class with no single-file loader (#2046):
refused at validate, naming the class, not a raw AttributeError mid-run."""

from dw.type_references import single_file_loader_errors


def definition(component_type, block_key="transformer"):
    block = {
        "configuration": {"component_type": component_type},
        "from_pretrained_arguments": {"from_single_file": "https://x/y.gguf"},
    }
    return {
        "id": "sf",
        "steps": [
            {
                "name": "s",
                "pipeline": {
                    "configuration": {"component_type": "StableDiffusionPipeline"},
                    block_key: block,
                },
            }
        ],
    }


def test_unresolvable_class_is_left_to_component_type_errors():
    assert single_file_loader_errors(definition("NoSuchClassAnywhere")) == []


def test_real_class_with_no_loader_is_refused():
    from diffusers import MiniMaxH3ImageTransformer2DModel as cls

    assert not hasattr(cls, "from_single_file")
    errors = single_file_loader_errors(definition(cls.__name__))
    assert len(errors) == 1
    assert cls.__name__ in errors[0]["message"]
    assert "transformer" in errors[0]["path"]


def test_class_with_loader_passes():
    assert single_file_loader_errors(definition("AutoencoderKL")) == []
