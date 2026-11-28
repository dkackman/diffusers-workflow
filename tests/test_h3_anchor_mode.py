"""The experimental `anchor_mode` / `latent_anchor_mode` of MiniMax-H3's latent
anchor (#1814 S1, #1823): `contrast` keeps the mean, only shrinks std and damps
high-frequency energy down to the anchor's; `full` (and unset) is today's
mean-and-std match. The arithmetic, the refusals at validate and at run, the
chain's wiring and the step."""

import numpy as np
import pytest
import torch

from dw.guides import anchor_errors
from dw.pipeline_processors.chain import ChainConfig, run_chain
from dw.pipeline_processors.h3_anchor_stats import (
    anchor_hf_energy,
    channel_statistics,
    match_channel_contrast,
    match_channel_statistics,
)
from dw.pipeline_processors.h3_rules import (
    ANCHOR_MODE_CONTRAST,
    ANCHOR_MODE_FULL,
    ANCHOR_MODES,
    LATENT_ANCHOR_INPUT,
    LATENT_ANCHOR_MODE_INPUT,
    anchor_mode_problem,
)
from tests.test_chain import FakePipeline, video_output


def synthetic_latent(channels=4, dtype=torch.float32, seed=0, scale=1.0):
    generator = torch.Generator().manual_seed(seed)
    scales = torch.arange(1, channels + 1, dtype=torch.float32).reshape(1, -1, 1, 1, 1)
    values = torch.randn((1, channels, 5, 8, 10), generator=generator) * scales
    return (values * scale + 3.0).to(dtype)


def definition(workflow="fl2va", chain=None, **arguments):
    pipeline = {
        "configuration": {"component_type": "ModularPipeline"},
        "from_pretrained_arguments": {
            "model_name": "MiniMaxAI/MiniMax-H3",
            "workflow": workflow,
        },
        "arguments": arguments,
    }
    if chain is not None:
        pipeline["chain"] = chain
    return {"steps": [{"name": "video", "pipeline": pipeline}]}


def contrast_against(anchor, latents, strength=1.0):
    _, anchor_std = channel_statistics(anchor)
    return match_channel_contrast(
        latents, anchor_std, anchor_hf_energy(anchor), strength
    )


class TestMatchChannelContrast:
    def test_the_per_channel_mean_is_unchanged(self):
        latents = synthetic_latent(scale=3.0)
        result = contrast_against(synthetic_latent(seed=5), latents)
        before, _ = channel_statistics(latents)
        after, _ = channel_statistics(result)
        assert torch.allclose(before, after, atol=1e-5)

    def test_an_over_anchor_std_shrinks_to_the_anchors(self):
        anchor = synthetic_latent(seed=5)
        result = contrast_against(anchor, synthetic_latent(scale=3.0))
        _, std = channel_statistics(result)
        _, anchor_std = channel_statistics(anchor)
        # The damping after the std step can only lower it further
        assert torch.all(std <= anchor_std + 1e-5)

    def test_the_std_step_alone_lands_on_the_anchors_std(self):
        # With no damping (anchor energy huge) the shrink lands exactly
        anchor = synthetic_latent(seed=5)
        _, anchor_std = channel_statistics(anchor)
        result = match_channel_contrast(
            synthetic_latent(scale=3.0), anchor_std, torch.full((1, 4, 1, 1, 1), 1e9)
        )
        _, std = channel_statistics(result)
        assert torch.allclose(std, anchor_std, atol=1e-4)

    @pytest.mark.parametrize("scale", [0.3, 1.0, 3.0])
    def test_std_never_rises(self, scale):
        latents = synthetic_latent(scale=scale)
        result = contrast_against(synthetic_latent(seed=5), latents)
        _, before = channel_statistics(latents)
        _, after = channel_statistics(result)
        assert torch.all(after <= before + 1e-5)

    @pytest.mark.parametrize("scale", [0.3, 1.0, 3.0])
    def test_hf_energy_never_rises(self, scale):
        latents = synthetic_latent(scale=scale)
        result = contrast_against(synthetic_latent(seed=5), latents)
        assert torch.all(
            anchor_hf_energy(result) <= anchor_hf_energy(latents) * (1 + 1e-5)
        )

    def test_an_over_anchor_hf_energy_is_damped_to_the_anchors(self):
        anchor = synthetic_latent(seed=5)
        result = contrast_against(anchor, synthetic_latent(scale=3.0))
        assert torch.all(
            anchor_hf_energy(result) < anchor_hf_energy(synthetic_latent(scale=3.0))
        )

    def test_a_render_at_or_below_the_anchor_is_unchanged(self):
        # Std and HF energy both below the anchor's: nothing moves, exactly
        latents = synthetic_latent(scale=0.3)
        result = contrast_against(synthetic_latent(seed=5, scale=3.0), latents)
        assert torch.equal(result, latents)

    def test_a_render_equal_to_its_anchor_is_unchanged(self):
        latents = synthetic_latent()
        assert torch.allclose(contrast_against(latents, latents), latents, atol=1e-5)

    def test_strength_0_returns_the_input(self):
        latents = synthetic_latent(scale=3.0)
        assert contrast_against(synthetic_latent(seed=5), latents, 0) is latents

    def test_strength_blends(self):
        anchor, latents = synthetic_latent(seed=5), synthetic_latent(scale=3.0)
        full = contrast_against(anchor, latents)
        half = contrast_against(anchor, latents, 0.5)
        assert torch.allclose(half, latents + 0.5 * (full - latents), atol=1e-5)

    def test_returns_the_inputs_dtype(self):
        latents = synthetic_latent(dtype=torch.bfloat16, scale=3.0)
        result = contrast_against(synthetic_latent(seed=5), latents)
        assert result.dtype == torch.bfloat16

    def test_refuses_a_non_video_latent(self):
        with pytest.raises(ValueError, match="video latent"):
            match_channel_contrast(
                torch.zeros(1, 4, 8, 8), torch.ones(4), torch.ones(4)
            )

    def test_refuses_a_channel_count_mismatch(self):
        with pytest.raises(ValueError, match="latent channels"):
            match_channel_contrast(synthetic_latent(), torch.ones(3), torch.ones(3))


def test_anchor_hf_energy_is_per_channel():
    energy = anchor_hf_energy(synthetic_latent())
    assert energy.shape == (1, 4, 1, 1, 1) and torch.all(energy > 0)
    flat = torch.full((1, 2, 3, 4, 4), 7.0)
    assert torch.all(anchor_hf_energy(flat) == 0)


def test_anchor_mode_problem():
    assert ANCHOR_MODES == (ANCHOR_MODE_FULL, ANCHOR_MODE_CONTRAST)
    assert anchor_mode_problem("full") is None
    assert anchor_mode_problem("contrast") is None
    assert anchor_mode_problem("variable:mode") is None
    for value in ("hf", "", 1, True):
        problem = anchor_mode_problem(value)
        assert "'full'" in problem and "'contrast'" in problem


class TestChainAnchorMode:
    def test_a_mode_without_an_anchor_is_refused_naming_anchor(self):
        chain = {"segments": 2, "anchor_mode": "contrast"}
        (error,) = anchor_errors(definition(chain=chain))
        assert "anchor" in error["message"] and "segment_1" in error["message"]
        with pytest.raises(ValueError, match="anchor_mode needs anchor"):
            ChainConfig(chain, {})

    def test_an_unknown_mode_is_refused_naming_both(self):
        chain = {"segments": 2, "anchor": "segment_1", "anchor_mode": "hf"}
        (error,) = anchor_errors(definition(chain=chain))
        assert error["path"] == "steps[0].pipeline.chain.anchor_mode"
        assert "'full'" in error["message"] and "'contrast'" in error["message"]
        with pytest.raises(ValueError, match="'full' or 'contrast'"):
            ChainConfig(chain, {})

    @pytest.mark.parametrize("mode", ANCHOR_MODES)
    def test_a_known_mode_with_an_anchor_is_clean(self, mode):
        chain = {"segments": 2, "anchor": "segment_1", "anchor_mode": mode}
        assert anchor_errors(definition(chain=chain)) == []
        assert ChainConfig(chain, {}).anchor_mode == mode

    def test_ref2va_is_still_refused(self):
        chain = {"segments": 2, "anchor": "segment_1", "anchor_mode": "contrast"}
        (error,) = anchor_errors(definition("ref2va", chain=chain))
        assert "ref2va / references" in error["message"]

    def test_the_mode_reaches_segments_after_the_first(self):
        pipeline = FakePipeline(video_output)
        chain = {"segments": 3, "anchor": "segment_1", "anchor_mode": "contrast"}
        run_chain(pipeline, chain, {"prompt": "p"})
        assert LATENT_ANCHOR_MODE_INPUT not in pipeline.calls[0]
        assert pipeline.calls[1][LATENT_ANCHOR_MODE_INPUT] == "contrast"
        assert pipeline.calls[2][LATENT_ANCHOR_MODE_INPUT] == "contrast"

    def test_no_mode_key_when_the_chain_sets_none(self):
        pipeline = FakePipeline(video_output)
        run_chain(pipeline, {"segments": 2, "anchor": "segment_1"}, {"prompt": "p"})
        assert all(LATENT_ANCHOR_MODE_INPUT not in call for call in pipeline.calls)


class TestStepArgumentMode:
    def test_a_mode_without_latent_anchor_is_refused(self):
        (error,) = anchor_errors(definition(latent_anchor_mode="contrast"))
        assert error["path"] == "steps[0].pipeline.arguments.latent_anchor_mode"
        assert "latent_anchor" in error["message"]

    def test_an_unknown_mode_is_refused(self):
        (error,) = anchor_errors(
            definition(latent_anchor="c.mp4", latent_anchor_mode="detail")
        )
        assert "'full'" in error["message"] and "'contrast'" in error["message"]

    @pytest.mark.parametrize("mode", ANCHOR_MODES)
    def test_a_known_mode_with_an_anchor_is_clean(self, mode):
        assert (
            anchor_errors(definition(latent_anchor="c.mp4", latent_anchor_mode=mode))
            == []
        )


def test_the_schema_takes_anchor_mode():
    import json
    from pathlib import Path

    schema = json.loads(
        (Path(__file__).parent.parent / "dw" / "workflow_schema.json").read_text()
    )
    text = json.dumps(schema)
    assert '"anchor_mode"' in text


minimax = pytest.importorskip("diffusers.modular_pipelines.minimax_h3")
from diffusers.modular_pipelines.modular_pipeline import PipelineState  # noqa: E402
from dw.pipeline_processors import h3_anchor_steps  # noqa: E402
from dw.pipeline_processors.h3_anchor import insert_latent_anchor  # noqa: E402
from dw.pipeline_processors.h3_anchor_steps import DwH3LatentAnchorStep  # noqa: E402
from dw.pipeline_processors.h3_hold import insert_audio_hold  # noqa: E402


class TestStepMode:
    ANCHOR = synthetic_latent(seed=5)

    def run(self, monkeypatch, latents, mode=None):
        # The anchor's VAE encode is the one part faked: the stats and the
        # match are the real path
        monkeypatch.setattr(
            h3_anchor_steps,
            "encode_anchor",
            lambda components, frames, height, width: self.ANCHOR,
        )
        state = PipelineState()
        state.set("latents", latents)
        state.set(LATENT_ANCHOR_INPUT, np.zeros((5, 32, 32, 3), dtype=np.uint8))
        state.set("height", 32)
        state.set("width", 32)
        if mode is not None:
            state.set(LATENT_ANCHOR_MODE_INPUT, mode)
        _, state = DwH3LatentAnchorStep()(None, state)
        return state.get("latents")

    def test_takes_the_mode_as_an_input(self):
        inputs = {param.name for param in DwH3LatentAnchorStep().inputs}
        assert LATENT_ANCHOR_MODE_INPUT in inputs

    def test_full_and_unset_are_bit_identical_to_todays_match(self, monkeypatch):
        latents = synthetic_latent(scale=3.0)
        today = match_channel_statistics(latents, *channel_statistics(self.ANCHOR))
        assert torch.equal(self.run(monkeypatch, latents), today)
        assert torch.equal(self.run(monkeypatch, latents, "full"), today)

    def test_contrast_runs_the_contrast_match(self, monkeypatch):
        latents = synthetic_latent(scale=3.0)
        result = self.run(monkeypatch, latents, "contrast")
        assert torch.equal(result, contrast_against(self.ANCHOR, latents))
        before, _ = channel_statistics(latents)
        after, _ = channel_statistics(result)
        assert torch.allclose(before, after, atol=1e-5)


@pytest.fixture(scope="module")
def anchored():
    pipeline = minimax.MiniMaxH3Blocks().get_workflow("fl2va").init_pipeline()
    insert_audio_hold(pipeline)
    assert insert_latent_anchor(pipeline)
    return pipeline


class TestWithLatentAnchorMode:
    def step(self, pipeline):
        from types import SimpleNamespace

        return SimpleNamespace(name="video", pipeline=pipeline, base_dir=None)

    def frames(self):
        return np.zeros((5, 4, 6, 3), dtype=np.uint8)

    def test_a_mode_without_an_anchor_is_refused(self, anchored):
        from dw.pipeline_processors.pipeline import Pipeline

        with pytest.raises(ValueError, match="no latent_anchor"):
            Pipeline._with_latent_anchor(
                self.step(anchored), {LATENT_ANCHOR_MODE_INPUT: "contrast"}
            )

    def test_an_unknown_mode_is_refused(self, anchored):
        from dw.pipeline_processors.pipeline import Pipeline

        with pytest.raises(ValueError, match="'full' or 'contrast'"):
            Pipeline._with_latent_anchor(
                self.step(anchored),
                {LATENT_ANCHOR_INPUT: self.frames(), LATENT_ANCHOR_MODE_INPUT: "hf"},
            )

    def test_the_log_names_a_set_mode(self, anchored):
        from dw.events import RunContext, activate_context, deactivate_context
        from dw.pipeline_processors.pipeline import Pipeline

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            Pipeline._with_latent_anchor(
                self.step(anchored),
                {
                    LATENT_ANCHOR_INPUT: self.frames(),
                    LATENT_ANCHOR_MODE_INPUT: "contrast",
                },
            )
        finally:
            deactivate_context(token)
        (message,) = [e["message"] for e in events if e["event"] == "log"]
        assert "mode contrast" in message
