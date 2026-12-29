"""The default `pil` output path: NaN is refused as diffusers postprocesses it
(#2018 stage 2), before it becomes a black PNG."""

from types import SimpleNamespace

import pytest
import torch
from diffusers.image_processor import VaeImageProcessor
from diffusers.video_processor import VideoProcessor
from PIL import Image

from dw.output_integrity import NonFiniteOutputError, guard_postprocess
from dw.pipeline_processors.pipeline import Pipeline

CONTEXT = {"source": "generate", "pipeline_dtype": "float16", "device": "cpu"}


def nan_image():
    image = torch.zeros((1, 3, 8, 8))
    image[0, 0, 0, 0] = float("nan")
    return image


def nan_video():
    video = torch.zeros((1, 3, 2, 8, 8))
    video[0, 1, 1, 2, 2] = float("inf")
    return video


class FakePipeline:
    """A pipeline that decodes to float and postprocesses through its own
    processors, as every stock diffusers pipeline does."""

    def __init__(self, decoded, video=False):
        self.decoded = decoded
        if video:
            self.video_processor = VideoProcessor(vae_scale_factor=8)
        else:
            self.image_processor = VaeImageProcessor(vae_scale_factor=8)

    def __call__(self, output_type="pil"):
        if hasattr(self, "video_processor"):
            return self.video_processor.postprocess_video(
                self.decoded, output_type=output_type
            )
        return self.image_processor.postprocess(self.decoded, output_type=output_type)


class TestImageProcessor:
    def test_nan_with_pil_output_raises(self):
        pipeline = FakePipeline(nan_image())
        with pytest.raises(NonFiniteOutputError) as raised:
            with guard_postprocess(pipeline, CONTEXT):
                pipeline(output_type="pil")
        details = raised.value.details
        assert details["component"] == "image"
        assert details["nan"] == 1
        assert details["source"] == "generate"

    # The cast warning is the point of the test: NaN reaches diffusers on purpose
    @pytest.mark.filterwarnings(
        "ignore:invalid value encountered in cast:RuntimeWarning"
    )
    def test_without_the_guard_nan_becomes_a_picture(self):
        """What the guard exists for: diffusers casts NaN to a PIL image."""
        images = FakePipeline(nan_image())(output_type="pil")
        assert isinstance(images[0], Image.Image)

    def test_finite_output_is_unchanged(self):
        image = torch.rand((1, 3, 8, 8))
        expected = FakePipeline(image)(output_type="np")
        pipeline = FakePipeline(image)
        with guard_postprocess(pipeline, CONTEXT):
            got = pipeline(output_type="np")
        assert (got == expected).all()

    def test_latent_output_type_is_not_checked(self):
        pipeline = FakePipeline(nan_image())
        with guard_postprocess(pipeline, CONTEXT):
            assert torch.isnan(pipeline(output_type="latent")).any()

    def test_restored_after_success(self):
        pipeline = FakePipeline(torch.rand((1, 3, 8, 8)))
        processor = pipeline.image_processor
        with guard_postprocess(pipeline, CONTEXT):
            assert "postprocess" in processor.__dict__
            pipeline()
        assert "postprocess" not in processor.__dict__
        assert processor.postprocess.__func__ is VaeImageProcessor.postprocess

    def test_restored_after_failure(self):
        pipeline = FakePipeline(nan_image())
        processor = pipeline.image_processor
        with pytest.raises(NonFiniteOutputError):
            with guard_postprocess(pipeline, CONTEXT):
                pipeline()
        assert "postprocess" not in processor.__dict__
        assert processor.postprocess.__func__ is VaeImageProcessor.postprocess

    def test_an_instance_override_is_put_back(self):
        pipeline = FakePipeline(nan_image())
        own = pipeline.image_processor.postprocess
        pipeline.image_processor.postprocess = own
        with pytest.raises(NonFiniteOutputError):
            with guard_postprocess(pipeline, CONTEXT):
                pipeline()
        assert pipeline.image_processor.__dict__["postprocess"] is own

    def test_restored_when_the_call_raises_something_else(self):
        pipeline = FakePipeline(torch.rand((1, 3, 8, 8)))
        with pytest.raises(RuntimeError):
            with guard_postprocess(pipeline, CONTEXT):
                raise RuntimeError("out of memory")
        assert "postprocess" not in pipeline.image_processor.__dict__


class TestVideoProcessor:
    def test_inf_with_pil_output_raises(self):
        pipeline = FakePipeline(nan_video(), video=True)
        with pytest.raises(NonFiniteOutputError) as raised:
            with guard_postprocess(pipeline, CONTEXT):
                pipeline(output_type="pil")
        assert raised.value.details["component"] == "video frames"
        assert raised.value.details["inf"] == 1

    def test_restored_after_success_and_failure(self):
        good = FakePipeline(torch.rand((1, 3, 2, 8, 8)), video=True)
        with guard_postprocess(good, CONTEXT):
            good()
        assert "postprocess_video" not in good.video_processor.__dict__

        bad = FakePipeline(nan_video(), video=True)
        with pytest.raises(NonFiniteOutputError):
            with guard_postprocess(bad, CONTEXT):
                bad()
        assert "postprocess_video" not in bad.video_processor.__dict__
        assert (
            bad.video_processor.postprocess_video.__func__
            is VideoProcessor.postprocess_video
        )

    def test_finite_video_passes(self):
        pipeline = FakePipeline(torch.rand((1, 3, 2, 8, 8)), video=True)
        with guard_postprocess(pipeline, CONTEXT):
            frames = pipeline(output_type="pil")
        assert isinstance(frames[0][0], Image.Image)


class TestPipelineWithoutProcessors:
    def test_is_unaffected(self):
        pipeline = SimpleNamespace(dtype=torch.float16)
        with guard_postprocess(pipeline, CONTEXT):
            pass
        assert vars(pipeline) == {"dtype": torch.float16}

    def test_a_raising_component_lookup_is_skipped(self):
        class Modular:
            def __getattr__(self, name):
                raise ValueError(f"no component {name}")

        with guard_postprocess(Modular(), CONTEXT):
            pass


def step_around(pipeline):
    step = Pipeline.__new__(Pipeline)
    step.pipeline_definition = {
        "configuration": {},
        "from_pretrained_arguments": {"model_name": "generate"},
    }
    step.device = "cpu"
    step.segment_label = None
    step.pipeline = pipeline
    step._execute_pipeline = lambda arguments: pipeline(**arguments)
    return step


class TestRunOnce:
    def test_default_pil_output_with_nan_fails_the_call(self):
        pipeline = FakePipeline(nan_image())
        with pytest.raises(NonFiniteOutputError) as raised:
            step_around(pipeline)._run_once({})
        assert raised.value.details["source"] == "generate"
        assert not str(raised.value).startswith("Step '")
        assert "postprocess" not in pipeline.image_processor.__dict__

    def test_default_pil_output_finite_passes(self):
        output = step_around(FakePipeline(torch.rand((1, 3, 8, 8))))._run_once({})
        assert isinstance(output[0], Image.Image)


class TestStockDiffusers:
    """A diffusers rename of these attributes would silently drop the `pil`
    path back to float-only coverage; pin them on the installed version."""

    def test_image_processor_on_a_stock_pipeline(self):
        from diffusers import StableDiffusionPipeline

        pipeline = StableDiffusionPipeline(
            vae=None,
            text_encoder=None,
            tokenizer=None,
            unet=None,
            scheduler=None,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        )
        assert callable(pipeline.image_processor.postprocess)

    def test_video_processor_on_a_stock_pipeline(self):
        from diffusers import WanPipeline

        pipeline = WanPipeline(
            tokenizer=None,
            text_encoder=None,
            transformer=None,
            vae=None,
            scheduler=None,
        )
        assert callable(pipeline.video_processor.postprocess_video)

    def test_the_guard_wraps_a_stock_pipeline(self):
        from diffusers import StableDiffusionPipeline

        pipeline = StableDiffusionPipeline(
            vae=None,
            text_encoder=None,
            tokenizer=None,
            unet=None,
            scheduler=None,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        )
        with pytest.raises(NonFiniteOutputError):
            with guard_postprocess(pipeline, CONTEXT):
                pipeline.image_processor.postprocess(nan_image(), output_type="pil")
