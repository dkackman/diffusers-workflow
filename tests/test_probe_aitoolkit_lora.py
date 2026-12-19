"""#2042 (stage 1 of #2040): the ai-toolkit LoRA key-diff, pinned on synthetic headers.

`classify` sorts converted keys against a module list; `rewrite_ltx` is
ai-toolkit 012d09f's LTX save map. The converters are diffusers' own
(`lora_state_dict` on an in-memory dict), so a diffusers upgrade that starts
dropping or renaming an ai-toolkit key shows here before a GPU job does.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "scripts"
    / "probes"
    / "aitoolkit_lora"
    / "keydiff.py"
)


@pytest.fixture(scope="module")
def kd():
    spec = importlib.util.spec_from_file_location("aitoolkit_keydiff", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _lora(*modules, prefix="diffusion_model."):
    sd = {}
    for m in modules:
        sd[f"{prefix}{m}.lora_A.weight"] = torch.zeros(4, 8)
        sd[f"{prefix}{m}.lora_B.weight"] = torch.zeros(8, 4)
    return sd


def test_classify_sorts_every_kind(kd):
    modules = {"transformer": {"blocks.0.attn.to_q"}, "connectors": None}
    keys = [
        "transformer.blocks.0.attn.to_q.lora_A.weight",
        "transformer.blocks.0.attn.to_q.lora_B.bias",
        "transformer.blocks.9.attn.to_q.lora_B.weight",
        "transformer.blocks.0.norm.diff",
        "transformer.blocks.0.norm.diff_b",
        "transformer.blocks.0.attn.to_q.alpha",
        "transformer.blocks.0.attn.to_q.lora_down.weight",
        "connectors.x.lora_A.weight",
        "text_encoder.x.lora_A.weight",
    ]
    got = {k: len(v) for k, v in kd.classify(keys, modules).items()}
    assert got == {
        "matched": 2,
        "unmatched": 1,
        "diff": 2,
        "alpha": 1,
        "other": 2,
        "unchecked": 1,
    }


def test_summarize_folds_block_indices(kd):
    report = kd.summarize(
        ["diffusion_model.a"],
        ["transformer.blocks.3.x.diff", "transformer.blocks.4.x.diff"],
        {"transformer": set()},
    )
    assert report["not_loaded"] == ["transformer.blocks.N.x.diff"]
    assert report["counts"]["diff"] == 2


def test_klein_aitoolkit_keys_convert_to_real_module_names(kd):
    sd = _lora(
        "content_mode_blocks.image.0.attn_out",
        "single_blocks.3.mlp_in",
        "txt_mode_blocks.1.q_proj",
    )
    sd["diffusion_model.single_blocks.3.norm.key_norm.diff"] = torch.zeros(8)
    keys, raised = kd.convert("klein", sd)
    assert raised is None
    modules = {
        "transformer": {
            "mode_blocks.image.0.attn.to_out.0",
            "single_transformer_blocks.3.ff.linear_in",
            "txt_mode_blocks.1.attn.to_q",
        }
    }
    kinds = kd.classify(keys, modules)
    assert len(kinds["matched"]) == 6
    # diffusers keeps a `.diff` key through the Flux3 converter; peft never loads it
    assert kinds["diff"] == [
        "transformer.single_transformer_blocks.3.norm.key_norm.diff"
    ]


def test_ltx_save_map_matches_aitoolkit(kd):
    assert kd.aitoolkit_ltx_save_key("transformer.time_embed.linear.lora_A.weight") == (
        "diffusion_model.adaln_single.linear.lora_A.weight"
    )
    assert kd.aitoolkit_ltx_save_key(
        "transformer.transformer_blocks.0.attn1.norm_q.lora_A.weight"
    ) == ("diffusion_model.transformer_blocks.0.attn1.q_norm.lora_A.weight")
    assert kd.aitoolkit_ltx_save_key("transformer.audio_proj_in.lora_B.weight") == (
        "diffusion_model.audio_patchify_proj.lora_B.weight"
    )


def test_ltx_rewrite_round_trips_through_the_diffusers_converter(kd):
    original = _lora(
        "transformer_blocks.0.attn1.to_q",
        "transformer_blocks.0.attn2.to_out.0",
        "proj_in",
        "audio_proj_in",
        "time_embed.linear",
        "audio_time_embed.linear",
        "prompt_adaln.linear",
        "audio_prompt_adaln.linear",
        "av_cross_attn_video_scale_shift.linear",
        prefix="transformer.",
    )
    rewritten = kd.rewrite_ltx(original)
    assert all(k.startswith("diffusion_model.") for k in rewritten)
    keys, raised = kd.convert("ltx", rewritten)
    assert raised is None
    assert keys == sorted(original)


def test_ltx_converter_drops_keys_without_the_prefix(kd):
    sd = _lora("transformer_blocks.0.attn1.to_q")
    sd["stray.lora_A.weight"] = torch.zeros(4, 8)
    keys, _ = kd.convert("ltx", sd)
    report = kd.summarize(
        sorted(sd),
        keys,
        {"transformer": {"transformer_blocks.0.attn1.to_q"}, "connectors": None},
    )
    assert report["input_keys"] == 3
    assert report["converted_keys"] == 2
    assert report["counts"]["matched"] == 2
