"""Experimental keyframe pins on MiniMax-H3 ref2va (#2017 stage B, #2033):
the rules and refusals (h3_keyframes), the pack block's positions and noise
(h3_keyframe_steps), the release in the windowed denoiser (h3_windows), and an
end-to-end run on the tiny real pipeline."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dw.pipeline_processors import h3_keyframes
from dw.pipeline_processors.h3_keyframes import (
    REMAKE_KEYFRAMES_ENV_VAR,
    keyframe_errors,
    keyframe_refusal,
    released_rows,
)

pytest.importorskip("diffusers.modular_pipelines.minimax_h3")
from diffusers.modular_pipelines.minimax_h3 import before_denoise  # noqa: E402

from dw.pipeline_processors.h3_keyframe_steps import (  # noqa: E402
    KEYFRAME_PACK_BLOCK,
    DwH3KeyframePackStep,
    insert_keyframe_pack,
    keyframe_noise,
    keyframe_positions,
    takes_keyframes,
)
from dw.pipeline_processors.h3_windows import DwH3WindowedLoopDenoiser  # noqa: E402

RESCALE = before_denoise._ROPE_FRAME_RESCALE
# the pack block's own call: a render's recorder wraps this, never an earlier recorder
PACK_CALL = DwH3KeyframePackStep.__call__


@pytest.fixture
def flag_on(monkeypatch):
    monkeypatch.setenv(REMAKE_KEYFRAMES_ENV_VAR, "1")


@pytest.fixture
def flag_off(monkeypatch):
    monkeypatch.delenv(REMAKE_KEYFRAMES_ENV_VAR, raising=False)


# 1. Release on the swap grid


# The plan's swap grid: sigma at each of six steps; the loop sees t = 1 - sigma
SWAP_SIGMAS = [1.0, 0.990, 0.965, 0.923, 0.8, 0.632]


def held_steps(until):
    entries = [(3, 2, until)]
    return sum(
        released_rows(entries, 1.0 - sigma, "cpu") is None for sigma in SWAP_SIGMAS
    )


@pytest.mark.parametrize("until, held", [(0.9, 4), (0.0, 6), (1.0, 0)])
def test_the_rows_are_held_while_sigma_is_over_until(until, held):
    assert held_steps(until) == held


def test_released_rows_are_the_entrys_rows():
    rows = released_rows([(3, 2, 0.9), (10, 1, 0.5)], 1.0 - 0.6, "cpu")
    assert rows.tolist() == [3, 4]
    assert released_rows([(3, 2, 0.9)], 1.0 - 0.95, "cpu") is None
    assert released_rows(None, 0.5, "cpu") is None


def test_the_hold_is_strict_at_until():
    # Viggle holds at sigma == until; dw releases there (deviation 2)
    assert released_rows([(0, 1, 0.5)], 0.5, "cpu").tolist() == [0]


# 2. The released step: rows out of the forward, zero velocity, latents kept


def test_a_released_step_is_the_forward_without_the_rows():
    from tests.test_h3_capstone import _with_condition_rows
    from tests.test_h3_windows import tiny_transformer

    count = 2
    full, small, scheduler = _with_condition_rows(count)
    full.dw_gated_guide_rows = None
    full.dw_keyframe_release_rows = [(0, count, 0.9)]
    before = full.latents.clone()
    components = SimpleNamespace(transformer=tiny_transformer())
    denoiser = DwH3WindowedLoopDenoiser()
    t = torch.tensor(0.5)  # sigma 0.5 <= 0.9: released
    denoiser(components, full, 0, t)
    denoiser(components, small, 0, t)
    assert torch.all(full.noise_pred[0, :count] == 0)
    assert torch.allclose(full.noise_pred[0, count:], small.noise_pred[0], atol=1e-6)
    assert torch.equal(full.latents, before)


def test_a_held_step_keeps_the_rows_in_the_forward():
    from tests.test_h3_capstone import _with_condition_rows
    from tests.test_h3_windows import tiny_transformer

    full, _, _ = _with_condition_rows(2)
    full.dw_gated_guide_rows = None
    full.dw_keyframe_release_rows = [(0, 2, 0.9)]
    components = SimpleNamespace(transformer=tiny_transformer())
    denoiser = DwH3WindowedLoopDenoiser()
    t = torch.tensor(0.05)  # sigma 0.95 > 0.9: held
    denoiser(components, full, 0, t)
    held = full.noise_pred.clone()
    full.dw_keyframe_release_rows = None
    denoiser(components, full, 0, t)
    assert torch.equal(held, full.noise_pred)


# 3. Layout positions


def test_positions_are_the_targets_first_frame_at_the_keyframes_time():
    # A hand-built packed sequence: 2 text rows, 2 condition rows, then a
    # 3-latent-frame target of 2 rows a frame at times 10, 10+5/3*4 ...
    rows_per_frame = 2
    position_ids = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [50.0, 0.0, 0.0],  # condition
            [50.0, 0.0, 1.0],  # condition
            [10.0, 0.0, 0.0],
            [10.0, 0.0, 1.0],
            [16.0, 0.0, 0.0],
            [16.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    video_indices = torch.arange(2, 8)
    got = keyframe_positions(position_ids, video_indices, 2, rows_per_frame, 30)
    expected = torch.tensor(
        [[10.0 + RESCALE * 30, 0.0, 0.0], [10.0 + RESCALE * 30, 0.0, 1.0]],
        dtype=torch.float64,
    )
    assert torch.equal(got, expected)
    # the layout is not touched
    assert position_ids[4, 0] == 10.0


def test_keyframe_noise_is_its_own_seeded_draw():
    assert torch.equal(keyframe_noise((2, 3), 7), keyframe_noise((2, 3), 7))
    assert not torch.equal(keyframe_noise((2, 3), 7), keyframe_noise((2, 3), 8))
    torch.manual_seed(0)
    first = torch.randn(3)
    torch.manual_seed(0)
    keyframe_noise((2, 3), 7)
    assert torch.equal(torch.randn(3), first)


def test_no_keyframes_is_a_no_op():
    from diffusers.modular_pipelines.modular_pipeline import PipelineState

    state = PipelineState()
    latents = torch.randn(4, 3)
    state.set("latents", latents)
    _, state = DwH3KeyframePackStep()(SimpleNamespace(), state)
    assert state.get("latents") is latents


# 4. Refusals: before the run


def h3_step(**arguments):
    base = {"prompt": "p", "references": ["asset:r.png"], "num_frames": 124}
    return {
        "steps": [
            {
                "name": "s",
                "pipeline": {
                    "configuration": {"component_type": "ModularPipeline"},
                    "from_pretrained_arguments": {"pretrained_model_name_or_path": "m"},
                    "arguments": base | arguments,
                },
            }
        ]
    }


def keyframes(*frames):
    return [{"image": "asset:k.png", "frame": frame} for frame in frames]


def messages(definition):
    return [f"{e['path']}: {e['message']}" for e in keyframe_errors(definition)]


def test_a_good_ref2va_step_passes(flag_on):
    assert messages(h3_step(keyframes=keyframes(0, 60, 123), keyframe_until=0.5)) == []


def test_no_keyframes_is_never_refused(flag_off):
    assert messages(h3_step()) == []


def test_the_flag_off_is_refused_not_ignored(flag_off):
    (error,) = messages(h3_step(keyframes=keyframes(0)))
    assert REMAKE_KEYFRAMES_ENV_VAR in error and "arguments.keyframes" in error


@pytest.mark.parametrize(
    "arguments, field, match",
    [
        ({"keyframes": keyframes(0, 1, 2, 3, 4)}, "keyframes", "at most 4"),
        ({"keyframes": keyframes(124)}, "keyframes[0].frame", r"\[0, 124\)"),
        ({"keyframes": keyframes(-1)}, "keyframes[0].frame", r"\[0, 124\)"),
        (
            {"keyframes": keyframes(0), "keyframe_until": 1.5},
            "keyframe_until",
            r"\[0, 1\]",
        ),
        (
            {"keyframes": keyframes(0), "keyframe_until": -0.1},
            "keyframe_until",
            r"\[0, 1\]",
        ),
        (
            {"keyframes": keyframes(0), "refine_windows": {}},
            "keyframes",
            "refine_windows",
        ),
        (
            {"keyframes": keyframes(0), "experimental_hybrid_windows": {}},
            "keyframes",
            "experimental_hybrid_windows",
        ),
        ({"keyframes": [{"image": "asset:k.png"}]}, "keyframes[0]", "frame"),
    ],
)
def test_a_bad_keyframe_is_refused_naming_the_field(flag_on, arguments, field, match):
    errors = [e for e in messages(h3_step(**arguments)) if f"arguments.{field}:" in e]
    assert errors, messages(h3_step(**arguments))
    assert any(__import__("re").search(match, e) for e in errors)


@pytest.mark.parametrize("workflow", ["t2va", "fl2va"])
def test_t2va_and_fl2va_are_refused(flag_on, workflow):
    definition = h3_step(keyframes=keyframes(0), references=None)
    pipeline = definition["steps"][0]["pipeline"]
    del pipeline["arguments"]["references"]
    if workflow == "fl2va":
        pipeline["arguments"]["image"] = "asset:a.png"
    (error,) = messages(definition)
    assert "ref2va only" in error and "arguments.keyframes" in error


def test_a_pipeline_that_is_not_h3_is_refused(flag_on):
    definition = h3_step(keyframes=keyframes(0))
    definition["steps"][0]["pipeline"]["configuration"]["component_type"] = (
        "FluxPipeline"
    )
    assert any("arguments.keyframes" in e for e in messages(definition))


def test_the_ref2va_step_check_has_one_owner():
    """The guides and keyframes rules ask h3_rules.is_ref2va, never a copy."""
    from dw import guides
    from dw.pipeline_processors import h3_rules

    assert guides.is_ref2va is h3_rules.is_ref2va
    assert h3_keyframes.is_ref2va is h3_rules.is_ref2va
    assert not hasattr(guides, "_is_ref2va")
    assert not hasattr(h3_keyframes, "_is_ref2va")
    ref2va = {"from_pretrained_arguments": {"workflow": "ref2va"}}
    t2va = {"from_pretrained_arguments": {"workflow": "t2va"}}
    assert h3_rules.is_ref2va(ref2va, {})
    assert h3_rules.is_ref2va(t2va, {"references": ["asset:a.png"]})
    assert not h3_rules.is_ref2va(t2va, {})
    # Arguments that are not a dict (an unresolved reference) are not ref2va
    assert not h3_rules.is_ref2va(t2va, "variable:args")


def test_validate_workflow_runs_the_check(flag_off, tmp_path):
    from dw.validation import workflow_errors
    from dw.workflow import Workflow

    definition = {"id": "kf"} | h3_step(keyframes=keyframes(0))
    workflow = Workflow(definition, str(tmp_path), "")
    errors = workflow_errors(workflow)
    assert any(REMAKE_KEYFRAMES_ENV_VAR in e["message"] for e in errors), errors


# 5. Refusals: at the call


@pytest.mark.parametrize(
    "arguments, ref2va, match",
    [
        ({"keyframes": keyframes(0)}, False, "ref2va only"),
        ({"keyframes": keyframes(0, 1, 2, 3, 4)}, True, "at most 4"),
        ({"keyframes": keyframes(200)}, True, r"keyframes\[0\]\.frame"),
        ({"keyframes": keyframes(0), "keyframe_until": 2}, True, "keyframe_until"),
        ({"keyframes": keyframes(0), "refine_windows": {}}, True, "refine_windows"),
    ],
)
def test_the_call_refuses_too(flag_on, arguments, ref2va, match):
    assert __import__("re").search(
        match, keyframe_refusal(arguments, ref2va, num_frames=124)
    )


def test_the_call_refuses_with_the_flag_off(flag_off):
    assert REMAKE_KEYFRAMES_ENV_VAR in keyframe_refusal(
        {"keyframes": keyframes(0)}, True, 124
    )
    assert keyframe_refusal({}, True, 124) is None


def test_the_pack_block_refuses_with_the_flag_off(flag_off):
    from diffusers.modular_pipelines.modular_pipeline import PipelineState

    state = PipelineState()
    state.set("keyframes", keyframes(0))
    with pytest.raises(ValueError, match=REMAKE_KEYFRAMES_ENV_VAR):
        DwH3KeyframePackStep()(SimpleNamespace(), state)


# 6. End to end on the tiny real pipeline


@pytest.fixture(scope="module")
def keyframe_h3():
    from dw.pipeline_processors.h3_guides import insert_guides
    from dw.pipeline_processors.h3_hold import insert_audio_hold
    from dw.pipeline_processors.h3_windows import insert_refine_windows
    from tests.test_chain_h3_native import _tiny_h3

    from transformers import (
        Qwen2VLImageProcessor,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )

    pipeline = _tiny_h3()
    # ref2va shows the reference to the vision tower: the processor's patch
    # must be the tiny Qwen3-VL's (16), not the image processor's default
    pipeline.update_components(
        processor=Qwen3VLProcessor(
            image_processor=Qwen2VLImageProcessor(patch_size=16),
            video_processor=Qwen3VLVideoProcessor(patch_size=16),
            tokenizer=pipeline.processor.tokenizer,
        ),
        # ref2va denoises with its own transformer; the tiny one stands in
        transformer_ref=pipeline.transformer,
    )
    assert insert_guides(pipeline)
    insert_audio_hold(pipeline)
    assert insert_refine_windows(pipeline)
    assert insert_keyframe_pack(pipeline)
    return pipeline


def test_the_block_goes_after_the_ref2va_latents_once(keyframe_h3):
    from dw.pipeline_processors.h3_hold import core_denoise_sequences

    assert insert_keyframe_pack(keyframe_h3)
    assert takes_keyframes(keyframe_h3)
    found = 0
    for prefix, sequence in core_denoise_sequences(keyframe_h3):
        names = list(sequence.sub_blocks)
        if prefix + KEYFRAME_PACK_BLOCK in names:
            found += 1
            at = names.index(prefix + KEYFRAME_PACK_BLOCK)
            assert names[at - 1] == prefix + "prepare_latents_ref2va"
            assert names.count(prefix + KEYFRAME_PACK_BLOCK) == 1
    assert found


def _render(pipeline, monkeypatch, keyframes=None, until=None):
    """A ref2va render to latents, recording the latents and condition row
    count the pack block sees and leaves."""
    from diffusers.modular_pipelines.minimax_h3 import references

    seen = {}
    call = PACK_CALL

    def recording(self, components, state):
        seen["before"] = state.get("latents").clone()
        seen["rows_before"] = state.get("num_condition_video_rows")
        components, state = call(self, components, state)
        seen["after"] = state.get("latents").clone()
        seen["rows_after"] = state.get("num_condition_video_rows")
        seen["release"] = state.get(h3_keyframes.KEYFRAME_RELEASE_ROWS)
        return components, state

    monkeypatch.setattr(DwH3KeyframePackStep, "__call__", recording)
    # The tiny tokenizer has no image tokens to show the reference with: the
    # prompt is encoded text-only, same outputs, which this test does not judge
    from diffusers.modular_pipelines.minimax_h3 import encoders

    monkeypatch.setattr(
        encoders.MiniMaxH3Ref2VATextEncoderStep,
        "__call__",
        encoders.MiniMaxH3TextEncoderStep.__call__,
    )
    rng = np.random.default_rng(3)
    arguments = {
        "prompt": "a cat sat",
        "height": 32,
        "width": 32,
        "num_frames": 124,
        "num_inference_steps": 2,
        "references": [
            references.MiniMaxH3ImageReference(
                image=rng.integers(0, 255, (32, 32, 3), "uint8")
            )
        ],
        "generator": torch.Generator("cpu").manual_seed(1234),
        "output": "latents",
    }
    if keyframes is not None:
        arguments["keyframes"] = keyframes
    if until is not None:
        arguments["keyframe_until"] = until
    result = pipeline(**arguments)
    return seen, result


def still(seed):
    from PIL import Image

    pixels = np.random.default_rng(seed).integers(0, 255, (32, 32, 3), "uint8")
    return Image.fromarray(pixels)


def test_end_to_end_the_target_noise_is_unchanged(keyframe_h3, monkeypatch, flag_on):
    plain, _ = _render(keyframe_h3, monkeypatch)
    pinned, _ = _render(
        keyframe_h3,
        monkeypatch,
        keyframes=[{"image": still(1), "frame": 0}, {"image": still(2), "frame": 100}],
        until=0.5,
    )
    assert torch.equal(plain["before"], pinned["before"])
    start = pinned["rows_before"]
    added = pinned["rows_after"] - start
    assert added > 0 and added % 2 == 0
    assert pinned["release"] == [(start, added, 0.5)]
    # the target rows - everything after the condition rows - are untouched
    assert torch.equal(pinned["after"][start + added :], plain["after"][start:])
    assert torch.equal(pinned["after"][:start], plain["after"][:start])
    assert pinned["after"].shape[0] == plain["after"].shape[0] + added


def test_end_to_end_keyframes_change_the_render(keyframe_h3, monkeypatch, flag_on):
    _, plain = _render(keyframe_h3, monkeypatch)
    _, pinned = _render(
        keyframe_h3, monkeypatch, keyframes=[{"image": still(1), "frame": 60}]
    )
    plain_latents = plain.get("latents") if hasattr(plain, "get") else plain
    pinned_latents = pinned.get("latents") if hasattr(pinned, "get") else pinned
    assert plain_latents.shape == pinned_latents.shape
    assert not torch.equal(plain_latents, pinned_latents)
