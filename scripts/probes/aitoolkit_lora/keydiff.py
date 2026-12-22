"""#2040 stage 1 (#2042): does diffusers keep every key of an ai-toolkit LoRA?

Reads a LoRA's safetensors header (names and shapes only: a Hub range read,
or a local file), runs it through the family's real diffusers converter
(`<Mixin>.lora_state_dict(dict)`), and sorts every converted key against the
module names of the family's transformer, built on the meta device from its
config. Run with `venv/bin/python scripts/probes/aitoolkit_lora/keydiff.py
<command>`; the README in this folder gives the whole probe.

A converted key is one of:
    matched    `<comp>.<module>.lora_A/lora_B.weight` (or `lora_B.bias`) on a
               module that exists - peft loads it
    unmatched  the same suffix on a module that does not exist - peft drops it
    diff       `.diff` / `.diff_b` (full-weight / bias deltas) - not a peft key
    alpha      `.alpha` the converter left behind
    other      anything else (`lora_down`/`lora_up` left unconverted, ...)
    unchecked  a component with no module list (LTX `connectors.`)

`rewrite-ltx` makes an ai-toolkit-layout LTX-2.5 file from a diffusers-layout
one, with ai-toolkit's own save mapping (ported below, commit 012d09f).
Nothing here is part of dw's surface.

Commands:
    check <family> <repo::file | path> [--config CFG] [--rewrite-ltx] [--json]
    rewrite-ltx <src.safetensors> <dst.safetensors>
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

FAMILIES = {
    "klein": {
        "mixin": "Flux3LoraLoaderMixin",
        "model": "Flux3Transformer2DModel",
        "base": "black-forest-labs/flux-3-image-klein",
        "components": {"transformer": "transformer"},
    },
    "ltx": {
        "mixin": "LTX2LoraLoaderMixin",
        "model": "LTX2VideoTransformer3DModel",
        "base": "Lightricks/LTX-2.5-Diffusers",
        "components": {"transformer": "transformer"},
    },
    "h3": {
        "mixin": "MiniMaxH3LoraLoaderMixin",
        "model": "MiniMaxH3Transformer3DModel",
        "base": "MiniMaxAI/MiniMax-H3",
        # Both H3 partitions share module names (the mixin's docstring).
        "components": {"transformer": "transformer", "transformer_ref": "transformer"},
    },
}

LORA_SUFFIXES = (".lora_A.weight", ".lora_B.weight", ".lora_B.bias")


# ------------------------------------------------ ai-toolkit LTX save map
# Ported from ostris/ai-toolkit at 012d09f68c139275d40f347c97ecabcd4770ce6d:
#   extensions_built_in/diffusion_models/ltx2/convert_ltx2_to_diffusers.py
#     :26-44   LTX_2_0_TRANSFORMER_KEYS_RENAME_DICT
#     :46-50   LTX_2_3_TRANSFORMER_KEYS_RENAME_DICT (used for 2.3 and 2.5)
#     :1102-1135 convert_lora_diffusers_to_original
#   toolkit/models/base_model.py:1810-1817 convert_lora_weights_before_save
#     (`lora_keys_use_comfy_prefix`, set True on LTX2Model: ltx2.py:1135)
#   extensions_built_in/diffusion_models/ltx2/ltx2.py:1137-1139 (base save,
#     then convert_lora_diffusers_to_original with ltx_version "2.5", :1173)

LTX_2_0_RENAME = {
    "patchify_proj": "proj_in",
    "audio_patchify_proj": "audio_proj_in",
    "av_ca_video_scale_shift_adaln_single": "av_cross_attn_video_scale_shift",
    "av_ca_a2v_gate_adaln_single": "av_cross_attn_video_a2v_gate",
    "av_ca_audio_scale_shift_adaln_single": "av_cross_attn_audio_scale_shift",
    "av_ca_v2a_gate_adaln_single": "av_cross_attn_audio_v2a_gate",
    "scale_shift_table_a2v_ca_video": "video_a2v_cross_attn_scale_shift_table",
    "scale_shift_table_a2v_ca_audio": "audio_a2v_cross_attn_scale_shift_table",
    "q_norm": "norm_q",
    "k_norm": "norm_k",
}
LTX_2_3_RENAME = {
    **LTX_2_0_RENAME,
    "audio_prompt_adaln_single": "audio_prompt_adaln",
    "prompt_adaln_single": "prompt_adaln",
}


def aitoolkit_ltx_save_key(key):
    """One diffusers-layout LTX LoRA key as ai-toolkit 012d09f saves it."""
    # base_model.py:1814 - str.replace, every occurrence, as ai-toolkit does
    key = key.replace("transformer.", "diffusion_model.")
    prefix, rest = "", key
    if rest.startswith("diffusion_model."):
        prefix, rest = "diffusion_model.", rest[len("diffusion_model.") :]
    if rest.startswith("time_embed."):
        rest = rest.replace("time_embed.", "adaln_single.", 1)
    elif rest.startswith("audio_time_embed."):
        rest = rest.replace("audio_time_embed.", "audio_adaln_single.", 1)
    inverse = sorted(
        ((v, k) for k, v in LTX_2_3_RENAME.items()),
        key=lambda kv: len(kv[0]),
        reverse=True,
    )
    for diffusers_name, original_name in inverse:
        rest = rest.replace(diffusers_name, original_name)
    return prefix + rest


def rewrite_ltx(state_dict):
    return {aitoolkit_ltx_save_key(k): v for k, v in state_dict.items()}


# ------------------------------------------------------------ the diff


def classify(converted_keys, modules):
    """Sort converted keys. `modules` maps component -> set of module names,
    or None for a component with no list. Returns {kind: [keys]}."""
    out = {
        k: [] for k in ("matched", "unmatched", "diff", "alpha", "other", "unchecked")
    }
    for key in converted_keys:
        comp, _, rest = key.partition(".")
        if comp not in modules:
            out["other"].append(key)
            continue
        if key.endswith((".diff", ".diff_b")):
            out["diff"].append(key)
            continue
        if key.endswith(".alpha"):
            out["alpha"].append(key)
            continue
        suffix = next((s for s in LORA_SUFFIXES if rest.endswith(s)), None)
        if suffix is None:
            out["other"].append(key)
        elif modules[comp] is None:
            out["unchecked"].append(key)
        elif rest[: -len(suffix)] in modules[comp]:
            out["matched"].append(key)
        else:
            out["unmatched"].append(key)
    return out


def shape_key(key):
    """A key with its block indices folded, for a short summary."""
    return re.sub(r"\.\d+\.", ".N.", key)


def summarize(input_keys, converted_keys, modules, raised=None):
    kinds = classify(converted_keys, modules) if raised is None else {}
    return {
        "input_keys": len(input_keys),
        "input_prefixes": dict(Counter(k.split(".", 1)[0] for k in input_keys)),
        "converted_keys": len(converted_keys),
        "raised": raised,
        "counts": {k: len(v) for k, v in kinds.items()},
        "not_loaded": sorted(
            {
                shape_key(k)
                for kind in ("unmatched", "diff", "alpha", "other")
                for k in kinds.get(kind, [])
            }
        ),
        "unchecked": sorted({shape_key(k) for k in kinds.get("unchecked", [])}),
    }


# ----------------------------------------------------------- real paths


def read_header(source):
    """{name: (shape, dtype)} from `repo::file` (Hub range read) or a path."""
    if "::" in source:
        from huggingface_hub import HfApi

        repo, fn = source.split("::", 1)
        meta = HfApi().parse_safetensors_file_metadata(repo, fn)
        return {
            k: (tuple(t.shape), t.dtype) for k, t in meta.tensors.items()
        }, meta.metadata or {}
    raw = Path(source).read_bytes()[:8]
    size = int.from_bytes(raw, "little")
    with open(source, "rb") as f:
        f.seek(8)
        header = json.loads(f.read(size))
    meta = header.pop("__metadata__", {}) or {}
    return {k: (tuple(v["shape"]), v["dtype"]) for k, v in header.items()}, meta


def zeros_dict(header):
    import torch

    dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    return {
        k: torch.zeros(shape, dtype=dtypes.get(dt, torch.float32))
        for k, (shape, dt) in header.items()
    }


def convert(family, state_dict):
    """The family mixin's own `lora_state_dict` on an in-memory dict.
    Returns (converted keys, None) or ([], 'ExcType: message')."""
    import diffusers

    mixin = getattr(diffusers.loaders.lora_pipeline, FAMILIES[family]["mixin"])
    try:
        out = mixin.lora_state_dict(dict(state_dict))
    except Exception as exc:  # the H3 converter raises on keys it can't map
        return [], f"{type(exc).__name__}: {exc}"
    if isinstance(out, tuple):
        out = out[0]
    return sorted(out), None


def module_names(family, config_path=None):
    """Module names of the family's transformer, built on meta from its config:
    `--config` if given, else the Hub (gated bases need a token), else the
    class defaults. Returns (names, config source)."""
    import diffusers
    from accelerate import init_empty_weights

    spec = FAMILIES[family]
    cls = getattr(diffusers, spec["model"])
    if config_path:
        config, source = json.loads(Path(config_path).read_text()), str(config_path)
    else:
        try:
            config = cls.load_config(spec["base"], subfolder="transformer")
            source = f"{spec['base']}/transformer/config.json"
        except Exception as exc:
            config, source = (
                {},
                f"class defaults ({type(exc).__name__} reading {spec['base']})",
            )
    with init_empty_weights():
        model = cls.from_config(config)
    return {name for name, _ in model.named_modules() if name}, source


def check(family, source, config_path=None, rewrite=False):
    header, meta = read_header(source)
    if rewrite:
        header = rewrite_ltx(header)
    converted, raised = convert(family, zeros_dict(header))
    names, config_source = module_names(family, config_path)
    modules = {comp: names for comp in FAMILIES[family]["components"]}
    if family == "ltx":
        modules["connectors"] = None
    report = summarize(sorted(header), converted, modules, raised)
    report.update(
        family=family,
        source=source
        + (" (rewritten with ai-toolkit's LTX save map)" if rewrite else ""),
        config=config_source,
        software=meta.get("software"),
        base_version=meta.get("ss_base_model_version"),
    )
    return report


# ----------------------------------------------------------------- cli


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("family", choices=sorted(FAMILIES))
    c.add_argument("source", help="repo::file on the Hub, or a local .safetensors")
    c.add_argument("--config", help="the base transformer's config.json")
    c.add_argument("--json", action="store_true")
    c.add_argument(
        "--rewrite-ltx",
        action="store_true",
        help="apply ai-toolkit's LTX save map to the header first",
    )
    r = sub.add_parser("rewrite-ltx")
    r.add_argument("src")
    r.add_argument("dst")
    args = ap.parse_args(argv)

    if args.cmd == "rewrite-ltx":
        from safetensors.torch import load_file, save_file

        sd = rewrite_ltx(load_file(args.src))
        save_file(
            sd,
            args.dst,
            metadata={
                "format": "pt",
                "probe": "dw#2042 rewrite of a diffusers-layout file",
            },
        )
        print(f"{len(sd)} keys -> {args.dst}")
        return 0

    report = check(args.family, args.source, args.config, args.rewrite_ltx)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        for k in (
            "family",
            "source",
            "software",
            "base_version",
            "config",
            "input_keys",
            "input_prefixes",
            "converted_keys",
            "raised",
            "counts",
        ):
            print(f"{k}: {report[k]}")
        for k in ("not_loaded", "unchecked"):
            print(f"{k}:")
            for line in report[k]:
                print(f"  {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
