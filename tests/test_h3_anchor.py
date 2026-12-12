"""MiniMax-H3's latent statistics anchor (#1166, #1173): the per-channel
rescale, the step dw inserts after `after_denoise`, the chain's
`anchor: "segment_1"`, and the pre-run checks of both."""

import numpy as np
import pytest
import torch

from dw.guides import anchor_errors
from dw.pipeline_processors.chain import ChainConfig, run_chain
from dw.pipeline_processors.h3_anchor import (
    channel_statistics,
    insert_latent_anchor,
    match_channel_statistics,
    prepared_anchor,
)
from dw.pipeline_processors.h3_chain_rules import chain_anchor_problem
from dw.pipeline_processors.h3_rules import (
    ANCHOR_AFTER,
    ANCHOR_BLOCK,
    LATENT_ANCHOR_INPUT,
    LATENT_ANCHOR_STRENGTH_INPUT,
    TILE_CONFLICTS,
    anchor_strength_problem,
)
from tests.test_chain import FakePipeline, video_output


def synthetic_latent(channels=4, dtype=torch.float32, seed=0):
    generator = torch.Generator().manual_seed(seed)
    scales = torch.arange(1, channels + 1, dtype=torch.float32).reshape(1, -1, 1, 1, 1)
    values = torch.randn((1, channels, 5, 4, 6), generator=generator) * scales + 3.0
    return values.to(dtype)


class TestMatchChannelStatistics:
    def test_each_channel_ends_at_the_anchors_statistics(self):
        latents = synthetic_latent()
        anchor_mean = torch.tensor([0.5, -1.0, 2.0, 0.0])
        anchor_std = torch.tensor([0.25, 1.5, 0.75, 2.0])

        matched = match_channel_statistics(latents, anchor_mean, anchor_std)
        mean, std = channel_statistics(matched)

        assert torch.allclose(mean.flatten(), anchor_mean, atol=1e-5)
        assert torch.allclose(std.flatten(), anchor_std, atol=1e-5)

    def test_matching_onto_an_encoded_anchors_own_statistics(self):
        anchor = synthetic_latent(seed=1)
        mean, std = channel_statistics(anchor)
        matched = match_channel_statistics(synthetic_latent(), mean, std)
        new_mean, new_std = channel_statistics(matched)
        assert torch.allclose(new_mean, mean, atol=1e-5)
        assert torch.allclose(new_std, std, atol=1e-5)

    def test_keeps_the_latents_dtype_and_shape(self):
        latents = synthetic_latent(dtype=torch.bfloat16)
        matched = match_channel_statistics(latents, torch.zeros(4), torch.ones(4))
        assert matched.dtype == torch.bfloat16
        assert matched.shape == latents.shape

    def test_strength_one_is_todays_full_match(self):
        x = synthetic_latent()
        mean_a, std_a = (
            torch.tensor([0.5, -1.0, 2.0, 0.0]),
            torch.tensor([1.0, 2.0, 3.0, 4.0]),
        )
        out = match_channel_statistics(x, mean_a, std_a, strength=1.0)
        assert torch.equal(out, match_channel_statistics(x, mean_a, std_a))

    def test_strength_zero_returns_the_latent_unchanged(self):
        x = synthetic_latent()
        out = match_channel_statistics(x, torch.zeros(4), torch.ones(4), strength=0.0)
        assert out is x

    def test_half_strength_moves_each_channel_halfway(self):
        x = synthetic_latent()
        mean_a, std_a = (
            torch.tensor([0.5, -1.0, 2.0, 0.0]),
            torch.tensor([1.0, 2.0, 3.0, 4.0]),
        )
        full = match_channel_statistics(x, mean_a, std_a)
        half = match_channel_statistics(x, mean_a, std_a, strength=0.5)
        assert torch.allclose(half, x + 0.5 * (full - x), atol=1e-5)

    def test_partial_strength_keeps_the_latents_dtype(self):
        x = synthetic_latent(dtype=torch.bfloat16)
        out = match_channel_statistics(x, torch.zeros(4), torch.ones(4), strength=0.5)
        assert out.dtype == torch.bfloat16

    def test_a_flat_channel_lands_on_the_anchors_mean(self):
        latents = synthetic_latent()
        latents[:, 0] = 7.0
        matched = match_channel_statistics(
            latents, torch.full((4,), 2.0), torch.ones(4)
        )
        assert torch.isfinite(matched).all()
        assert torch.allclose(matched[:, 0], torch.tensor(2.0))

    def test_refuses_a_packed_latent(self):
        with pytest.raises(ValueError, match="video latent"):
            match_channel_statistics(torch.zeros(12, 3), torch.zeros(3), torch.ones(3))

    def test_refuses_a_channel_mismatch(self):
        with pytest.raises(ValueError, match="latent channels"):
            match_channel_statistics(synthetic_latent(), torch.zeros(3), torch.ones(3))


class TestPreparedAnchor:
    def test_frames_are_cut_to_a_whole_latent_length(self):
        frames = np.zeros((9, 4, 6, 3), dtype=np.uint8)
        assert prepared_anchor("anchor", frames, None).shape[0] == 5

    def test_refuses_what_is_not_frames(self):
        with pytest.raises(ValueError, match="anchor"):
            prepared_anchor("anchor", 42, None)

    def test_the_location_policy_checks_it_as_media(self):
        """validate's location pass names the argument itself, since its key
        is not named like a video (SE-F061)."""
        from dw.locations import PIPELINE_MEDIA_ARGUMENTS

        assert LATENT_ANCHOR_INPUT in PIPELINE_MEDIA_ARGUMENTS

    def test_an_out_of_root_path_is_refused_at_run_time(self, monkeypatch, tmp_path):
        from dw.security import SecurityError
        from dw.trust import TRUST_WORKFLOWS_ENV_VAR

        monkeypatch.setenv(TRUST_WORKFLOWS_ENV_VAR, "0")
        with pytest.raises(SecurityError):
            prepared_anchor("anchor", "/usr/share/videos/x.mp4", str(tmp_path))


def test_anchor_strength_problem_refuses_out_of_range_and_non_numbers():
    assert anchor_strength_problem(1.5) and anchor_strength_problem(-0.1)
    assert anchor_strength_problem("a") and anchor_strength_problem(True)
    assert anchor_strength_problem(float("nan"))
    assert "[0, 1]" in anchor_strength_problem(1.5)
    assert anchor_strength_problem(0.0) is None and anchor_strength_problem(1) is None
    assert anchor_strength_problem("variable:s") is None


def test_chain_anchor_strength_needs_anchor_segment_1():
    chain = {"segments": 2, "anchor_strength": 0.5}
    (error,) = anchor_errors(definition(chain=chain))
    assert "anchor_strength" in error["message"] and "segment_1" in error["message"]
    with pytest.raises(ValueError, match="anchor_strength.*segment_1"):
        ChainConfig(chain, {})


def test_chain_anchor_strength_out_of_range_is_refused_at_validate_and_run():
    chain = {"segments": 2, "anchor": "segment_1", "anchor_strength": 1.5}
    (error,) = anchor_errors(definition(chain=chain))
    assert error["path"] == "steps[0].pipeline.chain.anchor_strength"
    assert "[0, 1]" in error["message"]
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        ChainConfig(chain, {})


def test_chain_anchor_strength_in_range_is_clean():
    chain = {"segments": 2, "anchor": "segment_1", "anchor_strength": 0.5}
    assert anchor_errors(definition(chain=chain)) == []


def test_a_strength_argument_without_an_anchor_is_refused():
    (error,) = anchor_errors(definition(latent_anchor_strength=0.5))
    assert error["path"] == "steps[0].pipeline.arguments.latent_anchor_strength"
    assert "latent_anchor" in error["message"]


def test_a_strength_argument_out_of_range_is_refused():
    (error,) = anchor_errors(
        definition(latent_anchor="c.mp4", latent_anchor_strength=2)
    )
    assert "[0, 1]" in error["message"]


def test_chain_sets_strength_on_segments_after_the_first():
    pipeline = FakePipeline(video_output)
    chain = {"segments": 3, "anchor": "segment_1", "anchor_strength": 0.5}
    run_chain(pipeline, chain, {"prompt": "p"})
    assert LATENT_ANCHOR_STRENGTH_INPUT not in pipeline.calls[0]
    assert pipeline.calls[1][LATENT_ANCHOR_STRENGTH_INPUT] == 0.5
    assert pipeline.calls[2][LATENT_ANCHOR_STRENGTH_INPUT] == 0.5


def test_no_strength_key_when_the_chain_sets_none():
    pipeline = FakePipeline(video_output)
    run_chain(pipeline, {"segments": 2, "anchor": "segment_1"}, {"prompt": "p"})
    assert all(LATENT_ANCHOR_STRENGTH_INPUT not in call for call in pipeline.calls)


class TestChainAnchor:
    def test_segments_after_the_first_get_segment_ones_frames(self):
        pipeline = FakePipeline(video_output)

        run_chain(pipeline, {"segments": 3, "anchor": "segment_1"}, {"prompt": "p"})

        assert LATENT_ANCHOR_INPUT not in pipeline.calls[0]
        first = pipeline.calls[1][LATENT_ANCHOR_INPUT]
        assert pipeline.calls[2][LATENT_ANCHOR_INPUT] is first
        # Segment 1's colour (index 0), every one of its frames
        assert len(first) == 4
        assert first[1].getpixel((0, 0)) == (0, 100, 150)

    def test_segments_after_the_first_name_segment_1_as_the_source(self):
        # #1181: the job log names where a chain's anchor came from
        pipeline = FakePipeline(video_output)
        sources = []
        run_once = pipeline._run_once

        def recording(arguments):
            sources.append(pipeline.latent_anchor_source)
            return run_once(arguments)

        pipeline._run_once = recording
        run_chain(pipeline, {"segments": 3, "anchor": "segment_1"}, {"prompt": "p"})

        assert sources == [None, "segment 1", "segment 1"]
        assert pipeline.latent_anchor_source is None

    def test_no_anchor_by_default(self):
        pipeline = FakePipeline(video_output)
        run_chain(pipeline, {"segments": 3}, {})
        assert all(LATENT_ANCHOR_INPUT not in call for call in pipeline.calls)
        assert pipeline.latent_anchor_source is None

    def test_an_explicit_none(self):
        pipeline = FakePipeline(video_output)
        run_chain(pipeline, {"segments": 2, "anchor": "none"}, {})
        assert all(LATENT_ANCHOR_INPUT not in call for call in pipeline.calls)

    def test_config_refuses_an_unknown_anchor(self):
        with pytest.raises(ValueError, match="none, segment_1"):
            ChainConfig({"segments": 2, "anchor": "segment_2"}, {})

    def test_config_refuses_another_continuity(self):
        with pytest.raises(ValueError, match="last_frame' or 'guide"):
            ChainConfig(
                {"segments": 2, "anchor": "segment_1", "continuity": "last_segment"}, {}
            )

    def test_config_refuses_a_carry_into_references(self):
        with pytest.raises(ValueError, match="'references'"):
            ChainConfig(
                {
                    "segments": 2,
                    "anchor": "segment_1",
                    "segment_argument": "references",
                },
                {},
            )

    def test_run_refuses_references_before_segment_1(self):
        pipeline = FakePipeline(video_output)
        with pytest.raises(ValueError, match="references"):
            run_chain(
                pipeline,
                {"segments": 2, "anchor": "segment_1"},
                {"prompt": "p", "references": ["a.png"]},
            )
        assert pipeline.calls == []

    @pytest.mark.parametrize("continuity", ["last_frame", "guide"])
    def test_rule_accepts_the_anchor_continuities(self, continuity):
        chain = {"anchor": "segment_1", "continuity": continuity}
        assert chain_anchor_problem(chain) is None

    def test_none_with_both_survivors_names_both_in_one_message(self):
        """#1899: one refusal names every key that survives `anchor: none`,
        and says what to do with them - not one key per round trip."""
        problem = chain_anchor_problem(
            {"anchor": "none", "anchor_strength": 0.7, "anchor_mode": "contrast"}
        )
        assert problem.startswith(
            "anchor_strength and anchor_mode need anchor 'segment_1'"
        )
        assert "set anchor_strength and anchor_mode to null" in problem
        # the engine names no template and no template's number
        assert "0.7" not in problem and "narrated" not in problem

    @pytest.mark.parametrize(
        "survivor, value", [("anchor_strength", 0.25), ("anchor_mode", "contrast")]
    )
    def test_none_with_one_survivor_names_it_and_the_fix(self, survivor, value):
        problem = chain_anchor_problem({"anchor": "none", survivor: value})
        assert problem.startswith(f"{survivor} needs anchor 'segment_1'")
        assert f"set {survivor} to null" in problem
        other = ({"anchor_strength", "anchor_mode"} - {survivor}).pop()
        assert other not in problem

    def test_none_with_both_null_is_clean(self):
        chain = {"anchor": "none", "anchor_strength": None, "anchor_mode": None}
        assert chain_anchor_problem(chain) is None

    def test_latent_anchor_conflicts_with_tiles(self):
        assert LATENT_ANCHOR_INPUT in TILE_CONFLICTS


def definition(workflow="fl2va", chain=None, pipeline_class=None, **arguments):
    pipeline = {
        "configuration": {"component_type": "ModularPipeline"},
        "from_pretrained_arguments": {
            "model_name": "MiniMaxAI/MiniMax-H3",
            "workflow": workflow,
        },
        "arguments": arguments,
    }
    if pipeline_class:
        pipeline["configuration"] = {"component_type": pipeline_class}
        pipeline["from_pretrained_arguments"] = {"model_name": "some/model"}
    if chain is not None:
        pipeline["chain"] = chain
    return {"steps": [{"name": "video", "pipeline": pipeline}]}


class TestAnchorErrors:
    @pytest.mark.parametrize("workflow", ["t2va", "fl2va"])
    @pytest.mark.parametrize("continuity", ["last_frame", "guide"])
    def test_a_segment_1_chain_on_h3(self, workflow, continuity):
        chain = {"segments": 3, "anchor": "segment_1", "continuity": continuity}
        assert anchor_errors(definition(workflow, chain)) == []

    @pytest.mark.parametrize("workflow", ["t2va", "fl2va"])
    def test_a_latent_anchor_argument_on_h3(self, workflow):
        assert anchor_errors(definition(workflow, latent_anchor="clip.mp4")) == []

    def test_no_anchor_is_clean(self):
        assert anchor_errors(definition(chain={"segments": 2})) == []
        assert anchor_errors(definition(chain={"segments": 2, "anchor": "none"})) == []

    def test_a_variable_anchor_is_left_to_the_run(self):
        chain = {"segments": 2, "anchor": "variable:anchor"}
        assert anchor_errors(definition(chain=chain)) == []

    def test_an_unknown_anchor_names_the_values(self):
        chain = {"segments": 2, "anchor": "first"}
        (error,) = anchor_errors(definition(chain=chain))
        assert error["path"] == "steps[0].pipeline.chain.anchor"
        assert "none, segment_1" in error["message"]

    @pytest.mark.parametrize("anchor", [1, "", True, None, ["segment_1"]])
    def test_any_other_value_names_the_values(self, anchor):
        # The schema leaves the anchor's type to this rule, so a non-string is
        # refused with the values named rather than as a JSON type error (#1173)
        from dw.schema import load_schema, validate_data_all

        step = definition(chain={"segments": 2, "anchor": anchor})
        assert validate_data_all({"id": "a", **step}, load_schema("workflow")) == []
        (error,) = anchor_errors(step)
        assert error["path"] == "steps[0].pipeline.chain.anchor"
        assert "expected one of none, segment_1" in error["message"]

    @pytest.mark.parametrize("anchor", [1, ""])
    def test_config_refuses_a_non_string_naming_the_values(self, anchor):
        with pytest.raises(ValueError, match="none, segment_1"):
            ChainConfig({"segments": 2, "anchor": anchor}, {})

    @pytest.mark.parametrize(
        "chain, arguments",
        [({"segments": 2, "anchor": "segment_1"}, {}), (None, {"latent_anchor": "c"})],
    )
    def test_off_h3_names_only_the_workflows_that_take_it(self, chain, arguments):
        # ref2va refuses the anchor, so the refusal must not send the author there
        step = definition(chain=chain, pipeline_class="WanPipeline", **arguments)
        (error,) = anchor_errors(step)
        assert "taken by its fl2va, t2va workflows" in error["message"]
        assert "ref2va" not in error["message"]

    def test_segment_1_with_another_continuity(self):
        chain = {"segments": 2, "anchor": "segment_1", "continuity": "last_segment"}
        (error,) = anchor_errors(definition(chain=chain))
        assert "last_frame' or 'guide" in error["message"]

    def test_segment_1_off_h3(self):
        chain = {"segments": 2, "anchor": "segment_1"}
        (error,) = anchor_errors(definition(chain=chain, pipeline_class="WanPipeline"))
        assert error["path"] == "steps[0].pipeline.chain.anchor"

    def test_segment_1_on_ref2va(self):
        chain = {"segments": 2, "anchor": "segment_1"}
        (error,) = anchor_errors(definition("ref2va", chain=chain))
        assert "ref2va / references" in error["message"]

    def test_latent_anchor_off_h3(self):
        workflow = definition(pipeline_class="WanPipeline", latent_anchor="clip.mp4")
        (error,) = anchor_errors(workflow)
        assert error["path"] == "steps[0].pipeline.arguments.latent_anchor"

    def test_latent_anchor_on_ref2va(self):
        (error,) = anchor_errors(definition("ref2va", latent_anchor="clip.mp4"))
        assert "ref2va / references" in error["message"]

    @pytest.mark.parametrize("workflow", [None, "t2va", "fl2va"])
    def test_latent_anchor_with_references(self, workflow):
        # A call that passes references runs ref2va, which has no anchor step
        step = definition(workflow, latent_anchor="clip.mp4", references=["a.png"])
        (error,) = anchor_errors(step)
        assert error["path"] == "steps[0].pipeline.arguments.latent_anchor"
        assert "references" in error["message"]

    def test_segment_1_with_references(self):
        chain = {"segments": 2, "anchor": "segment_1"}
        (error,) = anchor_errors(definition(None, chain, references=["a.png"]))
        assert error["path"] == "steps[0].pipeline.chain.anchor"
        assert "references" in error["message"]

    def test_segment_1_carrying_into_references(self):
        chain = {
            "segments": 2,
            "anchor": "segment_1",
            "continuity": "last_frame",
            "segment_argument": "references",
        }
        (error,) = anchor_errors(definition(chain=chain))
        assert error["path"] == "steps[0].pipeline.chain.anchor"
        assert "'references'" in error["message"]

    @pytest.mark.parametrize("workflow", ["ref2va", "fl2va"])
    def test_the_step_rule_is_the_t2va_fl2va_rule(self, workflow):
        # One owner: the anchor's refusal is `_takes_guides_problem`'s reason,
        # the rule for the t2va/fl2va-only arguments, asked for the anchor's
        # argument name
        from dw.guides import _takes_guides_problem

        arguments = {"latent_anchor": "clip.mp4"}
        if workflow == "fl2va":
            arguments["references"] = ["a.png"]
        step = definition(workflow, **arguments)
        pipeline = step["steps"][0]["pipeline"]
        (error,) = anchor_errors(step)

        expected = _takes_guides_problem(pipeline, arguments, LATENT_ANCHOR_INPUT)
        assert expected and error["message"].startswith(expected)
        guides_reason = _takes_guides_problem(pipeline, arguments)
        assert expected == guides_reason.replace("guides", LATENT_ANCHOR_INPUT, 1)


minimax = pytest.importorskip("diffusers.modular_pipelines.minimax_h3")
from diffusers.modular_pipelines.modular_pipeline import PipelineState  # noqa: E402
from dw.pipeline_processors import h3_hold  # noqa: E402
from dw.pipeline_processors.h3_anchor_steps import DwH3LatentAnchorStep  # noqa: E402
from dw.pipeline_processors.h3_hold import insert_audio_hold  # noqa: E402


def fresh(workflow=None):
    blocks = minimax.MiniMaxH3Blocks()
    if workflow:
        blocks = blocks.get_workflow(workflow)
    pipeline = blocks.init_pipeline()
    insert_audio_hold(pipeline)
    return pipeline


def names(pipeline):
    return [
        (prefix, list(sequence.sub_blocks))
        for prefix, sequence in h3_hold.core_denoise_sequences(pipeline)
    ]


class TestInsert:
    @pytest.mark.parametrize("workflow", ["t2va", "fl2va"])
    def test_follows_after_denoise(self, workflow):
        pipeline = fresh(workflow)
        assert insert_latent_anchor(pipeline) is True
        ((prefix, order),) = names(pipeline)
        after = order.index(prefix + ANCHOR_AFTER)
        assert order[after + 1] == prefix + ANCHOR_BLOCK

    def test_idempotent(self):
        pipeline = fresh()
        insert_latent_anchor(pipeline)
        once = names(pipeline)
        insert_latent_anchor(pipeline)
        assert names(pipeline) == once

    def test_ref2va_gets_no_anchor(self):
        pipeline = fresh("ref2va")
        before = names(pipeline)
        assert insert_latent_anchor(pipeline) is False
        assert names(pipeline) == before

    def test_takes_latent_anchor_as_an_input(self):
        inputs = {param.name for param in DwH3LatentAnchorStep().inputs}
        assert LATENT_ANCHOR_INPUT in inputs


class TestStrengthStep:
    def test_takes_the_strength_as_an_input(self):
        inputs = {param.name for param in DwH3LatentAnchorStep().inputs}
        assert LATENT_ANCHOR_STRENGTH_INPUT in inputs

    def test_the_step_blends_by_strength(self, monkeypatch):
        from dw.pipeline_processors import h3_anchor_steps

        anchor_latent = synthetic_latent(seed=3)
        monkeypatch.setattr(
            h3_anchor_steps,
            "anchor_statistics",
            lambda components, frames, height, width: channel_statistics(anchor_latent),
        )
        latents = synthetic_latent()
        state = PipelineState()
        state.set("latents", latents)
        state.set(LATENT_ANCHOR_INPUT, np.zeros((5, 32, 32, 3), dtype=np.uint8))
        state.set(LATENT_ANCHOR_STRENGTH_INPUT, 0.5)
        state.set("height", 32)
        state.set("width", 32)
        _, state = DwH3LatentAnchorStep()(None, state)
        full = match_channel_statistics(latents, *channel_statistics(anchor_latent))
        assert torch.allclose(
            state.get("latents"), latents + 0.5 * (full - latents), atol=1e-5
        )


class TestStep:
    def state(self, latents, anchor=None):
        state = PipelineState()
        state.set("latents", latents)
        state.set(LATENT_ANCHOR_INPUT, anchor)
        state.set("height", 32)
        state.set("width", 32)
        return state

    def test_without_an_anchor_the_latents_are_untouched(self):
        latents = synthetic_latent()
        state = self.state(latents)
        _, state = DwH3LatentAnchorStep()(None, state)
        assert state.get("latents") is latents

    def test_with_an_anchor_the_latents_take_its_statistics(self, monkeypatch):
        from dw.pipeline_processors import h3_anchor_steps

        anchor_latent = synthetic_latent(seed=3)
        monkeypatch.setattr(
            h3_anchor_steps,
            "anchor_statistics",
            lambda components, frames, height, width: channel_statistics(anchor_latent),
        )
        frames = np.zeros((5, 32, 32, 3), dtype=np.uint8)
        state = self.state(synthetic_latent(), frames)
        _, state = DwH3LatentAnchorStep()(None, state)
        mean, std = channel_statistics(state.get("latents"))
        anchor_mean, anchor_std = channel_statistics(anchor_latent)
        assert torch.allclose(mean, anchor_mean, atol=1e-5)
        assert torch.allclose(std, anchor_std, atol=1e-5)


@pytest.fixture(scope="module")
def anchored():
    pipeline = fresh("fl2va")
    assert insert_latent_anchor(pipeline)
    return pipeline


class TestWithLatentAnchor:
    """The run-time refusal, as `Pipeline._with_guides` refuses guides."""

    def step(self, pipeline):
        from types import SimpleNamespace

        return SimpleNamespace(name="video", pipeline=pipeline, base_dir=None)

    def frames(self):
        return np.zeros((5, 4, 6, 3), dtype=np.uint8)

    def test_none_passes_through(self, anchored):
        from dw.pipeline_processors.pipeline import Pipeline

        arguments = {"prompt": "x"}
        assert Pipeline._with_latent_anchor(self.step(anchored), arguments) is arguments

    def test_frames_are_prepared(self, anchored):
        from dw.pipeline_processors.pipeline import Pipeline

        result = Pipeline._with_latent_anchor(
            self.step(anchored), {LATENT_ANCHOR_INPUT: self.frames()}
        )
        assert result[LATENT_ANCHOR_INPUT].shape == (5, 4, 6, 3)

    def logged(self, step, arguments):
        from dw.events import RunContext, activate_context, deactivate_context
        from dw.pipeline_processors.pipeline import Pipeline

        events = []
        token = activate_context(RunContext(on_event=events.append))
        try:
            Pipeline._with_latent_anchor(step, arguments)
        finally:
            deactivate_context(token)
        return [event["message"] for event in events if event["event"] == "log"]

    def test_no_anchor_logs_nothing(self, anchored):
        # #1181: a call that never asked for an anchor says nothing about one
        assert self.logged(self.step(anchored), {"prompt": "x"}) == []

    def test_frames_log_one_line_naming_the_source(self, anchored):
        (message,) = self.logged(
            self.step(anchored), {LATENT_ANCHOR_INPUT: self.frames()}
        )
        assert message == (
            "video: latent anchor applied - latent statistics from the frames "
            "given in the step's arguments"
        )

    def test_a_chain_segment_logs_its_label_and_segment_1(self, anchored):
        step = self.step(anchored)
        step.segment_label = "segment 2/3"
        step.latent_anchor_source = "segment 1"
        (message,) = self.logged(step, {LATENT_ANCHOR_INPUT: self.frames()})
        assert message == (
            "segment 2/3: latent anchor applied - latent statistics from segment 1"
        )

    def test_a_reference_is_named(self, anchored, monkeypatch):
        from dw import argument_media

        monkeypatch.setattr(
            argument_media, "fetch_video", lambda value, base_dir: self.frames()
        )
        (message,) = self.logged(
            self.step(anchored), {LATENT_ANCHOR_INPUT: "asset:clip.mp4"}
        )
        assert message.endswith("latent statistics from 'asset:clip.mp4'")

    def test_references_are_refused(self, anchored):
        # With references the call runs ref2va, which has no anchor step: the
        # anchor would otherwise be dropped without a word
        from dw.pipeline_processors.pipeline import Pipeline

        with pytest.raises(ValueError, match="references"):
            Pipeline._with_latent_anchor(
                self.step(anchored),
                {LATENT_ANCHOR_INPUT: self.frames(), "references": [object()]},
            )


class TestRef2VAGuideDoesNotLiftAnchors:
    """ref2va takes one whole-render guide (#1411), and still refuses an anchor."""

    GUIDE = [{"video": "clip.mp4", "frame": 0}]

    def test_latent_anchor_with_a_valid_ref2va_guide(self):
        step = definition("ref2va", latent_anchor="clip.mp4", guides=self.GUIDE)
        (error,) = anchor_errors(step)
        assert "ref2va / references" in error["message"]

    def test_segment_1_with_a_valid_ref2va_guide(self):
        chain = {"segments": 2, "anchor": "segment_1"}
        (error,) = anchor_errors(definition("ref2va", chain=chain, guides=self.GUIDE))
        assert "ref2va / references" in error["message"]
