"""pi-H3 (LakonLab's 4-step DWD adapter) on dw's MiniMax-H3 snapshot, for #1874 (stage A of #1871; outside dw).

A measurement probe, not engine code. It asks one question: does the pi-H3 1.5 4-step
DWD adapter load on dw's own MiniMax-H3 snapshot and make a clip on a 24 GB RTX 3090,
and at what cost. It follows LakonLab's `demo/` pipeline at the pinned commit:

- base: dw's MiniMax-H3 snapshot (`--base`, a local diffusers directory), loaded through
  LakonLab's `MiniMaxH3DWDBlocks` modular pipeline in bfloat16;
- adapter: `load_lakonlab_adapter(pipe, 'Lakonik/pi-H3', subfolder=
  'pi_h3_1_5_4step_dwd_adapter')`, the adapter fetched first with `snapshot_download`
  so its revision and every file's sha256 go in the record;
- schedulers: `FlowEulerODEScheduler`, video shift 12, audio shift 3, both
  `num_train_timesteps=1`, `max_raw_t=1.0`, `final_step_size_scale=0.5`; 4 steps;
- attention: dense (SM86 has no Sol-Attn), varlen for the DWD pixel refiner, as the demo;
- quantization: LakonLab `quantize_frozen_linears(type=--quant)` on the transformer and
  the text encoder (no FP8 on SM86, so int8);
- offload: `--offload none` (all resident), `text` (the text encoder to the CPU between
  prompts, the gradio demo's `--offload`) or `group` (diffusers group offload with a CUDA
  stream: block level, one block at a time, on the transformer, its DWD heads moved to
  the card and the video VAE off it at decode; leaf level on the text encoder: each
  is about 31 GB in int8, more than a 3090's 24 GB);
- load order: the transformer is loaded, given the adapter and quantized before the
  text encoder is loaded, so host RAM never holds both bf16 copies (about 125 GB);
- `image=` the first frame, fitted to the canvas (LANCZOS, as the demo).

It writes `<out>/<label>.mp4` (video with audio, 24 fps) and `<out>/<label>.json`: load
time, wall time of the generation, peak `torch.cuda.max_memory_allocated` (load and
generation), every setting, the torch / diffusers / LakonLab versions and the adapter
pin. A failure (load, adapter, OOM) is written to the same JSON with its error and the
peak so far, so a stop path is still recorded. RECORD lines are printed as it goes.

LakonLab and the adapter are third-party: LakonLab lives in its own clone and side venv
(`~/pih3-probe`), never dw's venv, and this runs with `python -I`.

usage: CUDA_VISIBLE_DEVICES=1 ~/pih3-probe/venv/bin/python -I pih3_probe.py
           --base ~/.cache/huggingface/hub/models--MiniMaxAI--MiniMax-H3/snapshots/<rev>
           --image face.png --prompt-file prompt3.txt
           --height 544 --width 960 --frames 124 --seed 1
           --label 960x544 --out ~/pih3-probe/out
"""

import argparse
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

ADAPTER_REPO = "Lakonik/pi-H3"
ADAPTER_SUBFOLDER = "pi_h3_1_5_4step_dwd_adapter"
FPS = 24
# LakonLab's demo excludes these from quantization: the LoRA and the output heads stay bf16.
TRANSFORMER_EXCLUDE = ["lora", "norm_out", "proj_out", "dwd_linear_head"]
TEXT_ENCODER_EXCLUDE = ["lm_head"]
# The demo's RGB colour encoder for the DWD pixel head.
COLOR_MEAN = (-0.03, -0.088, -0.188)
COLOR_STD = (0.458, 0.448, 0.45)


def log(*parts):
    print(*parts, flush=True)


def record(label, stage, **fields):
    log("RECORD", json.dumps({"label": label, "stage": stage, **fields}))


def gib(n):
    return round(n / 2**30, 3)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_sha(path):
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base", required=True, help="dw's MiniMax-H3 snapshot directory")
    p.add_argument(
        "--transformer-base",
        default=None,
        help="the transformer's repo root (multimodalart/MiniMax-H3-Pruned snapshot); "
        "default: --base",
    )
    p.add_argument("--image", required=True, help="first frame (image=)")
    p.add_argument("--prompt-file", required=True, help="the prompt, UTF-8 text")
    p.add_argument("--height", type=int, default=544)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--frames", type=int, default=124, help="17n+5")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--video-shift", type=float, default=12.0)
    p.add_argument("--audio-shift", type=float, default=3.0)
    p.add_argument(
        "--quant", default="int8_convrot", choices=["int8", "int8_convrot", "none"]
    )
    p.add_argument(
        "--text-quant",
        default=None,
        choices=["int8", "int8_convrot", "none"],
        help="the text encoder's quantization (default: --quant)",
    )
    p.add_argument(
        "--offload",
        default="none",
        choices=["none", "text", "group"],
        help="text: text encoder to CPU between prompts; group: block-level group offload",
    )
    p.add_argument(
        "--adapter-revision", default=None, help="pin the adapter (default: main)"
    )
    p.add_argument(
        "--lakonlab", default=None, help="the LakonLab clone, for its commit SHA"
    )
    p.add_argument(
        "--debug",
        action="store_true",
        help="log finite/std of the text encoder and transformer outputs, save frame 0",
    )
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    return p.parse_args()


def fetch_adapter(revision):
    """Download the adapter subfolder; return (local dir, resolved commit, {file: sha256})."""
    from huggingface_hub import snapshot_download

    local = Path(
        snapshot_download(
            ADAPTER_REPO, revision=revision, allow_patterns=[f"{ADAPTER_SUBFOLDER}/*"]
        )
    )
    files = {
        str(f.relative_to(local)): sha256(f)
        for f in sorted((local / ADAPTER_SUBFOLDER).rglob("*"))
        if f.is_file()
    }
    return local, local.name, files


def _load_folded_biases(transformer, transformer_dir):
    """Load the pruned checkpoint's `*.folded_bias` tensors as the AdaLN `linear.bias`.

    LakonLab renames them in `_fix_state_dict_keys_on_load`, a hook this diffusers'
    `from_pretrained` never calls, so the biases are left uninitialized (on meta) and the
    adapter loader's `.to(device)` fails. Refuse if any parameter or buffer stays on meta.
    """
    import torch
    from safetensors import safe_open

    index = json.loads(
        (transformer_dir / "diffusion_pytorch_model.safetensors.index.json").read_text()
    )["weight_map"]
    by_shard = {}
    for key, shard in index.items():
        if key.endswith(".folded_bias"):
            by_shard.setdefault(shard, []).append(key)
    fixed = {}
    for shard, keys in by_shard.items():
        with safe_open(str(transformer_dir / shard), framework="pt") as f:
            for key in keys:
                fixed[key.removesuffix("folded_bias") + "linear.bias"] = f.get_tensor(
                    key
                ).to(torch.bfloat16)
    result = transformer.load_state_dict(fixed, strict=False, assign=True)
    if result.unexpected_keys:
        raise RuntimeError(f"unexpected folded-bias keys: {result.unexpected_keys[:5]}")
    on_meta = [
        name
        for name, t in [*transformer.named_parameters(), *transformer.named_buffers()]
        if t.is_meta
    ]
    if on_meta:
        raise RuntimeError(f"{len(on_meta)} tensors still on meta: {on_meta[:5]}")
    return len(fixed)


def load(args, entry):
    import torch
    from diffusers.modular_pipelines import ComponentsManager
    from lakonlab.models.architectures.diffusers.attention import (
        default_attention_backend,
        set_attention_backends,
    )
    from lakonlab.models.diffusions.schedulers import FlowEulerODEScheduler
    from lakonlab.ops import quantize_frozen_linears
    from lakonlab.pipelines.pipeline_minimax_h3 import MiniMaxH3DWDBlocks
    from lakonlab.pipelines.utils import load_lakonlab_adapter

    adapter_dir, adapter_rev, adapter_files = fetch_adapter(args.adapter_revision)
    entry["adapter"] = {
        "repo": ADAPTER_REPO,
        "subfolder": ADAPTER_SUBFOLDER,
        "revision": adapter_rev,
        "sha256": adapter_files,
    }
    record(args.label, "adapter", **entry["adapter"])

    pipe = MiniMaxH3DWDBlocks().init_pipeline(
        args.base, components_manager=ComponentsManager()
    )
    pipe.load_components(
        names=["tokenizer", "processor", "vae", "audio_vae"],
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    # the adapter is trained on the AdaLN-pruned transformer: its time table and folded
    # biases live only in H3-Pruned's `transformer/`, so --transformer-base points there;
    # dw's released transformer loads but leaves the table zero (a timestep-blind model).
    # The spec's type hint is diffusers' stock class, which can't take the pruned shapes,
    # so the pruned weights load into LakonLab's own H3 class (the one the adapter loader
    # maps H3 to), never the repo's remote code.
    if args.transformer_base:
        from lakonlab.pipelines.utils import LOCAL_CLASS_MAPPING

        transformer_cls = LOCAL_CLASS_MAPPING["MiniMaxH3Transformer3DModel"]
        transformer = transformer_cls.from_pretrained(
            args.transformer_base,
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
        )
        _load_folded_biases(transformer, Path(args.transformer_base) / "transformer")
        pipe.update_components(transformer=transformer)
    else:
        pipe.load_components(
            names=["transformer"], dtype=torch.bfloat16, trust_remote_code=True
        )
    record(
        args.label,
        "base-loaded",
        transformer_class=type(pipe.transformer).__name__,
        adaln_rank=pipe.transformer.config.get("adaln_rank"),
    )

    load_lakonlab_adapter(pipe, str(adapter_dir), subfolder=ADAPTER_SUBFOLDER)
    table = getattr(pipe.transformer.time_embedder, "table", None)
    entry["time_table_abs_mean"] = (
        None if table is None else round(table.float().abs().mean().item(), 6)
    )
    record(
        args.label, "adapter-loaded", time_table_abs_mean=entry["time_table_abs_mean"]
    )
    if entry["time_table_abs_mean"] == 0:
        raise RuntimeError(
            "time_embedder.table is all zeros after the adapter: the transformer is not "
            "the AdaLN-pruned base (pass --transformer-base <H3-Pruned snapshot>)"
        )

    pipe.transformer.requires_grad_(False)
    if args.quant != "none":
        quantize_frozen_linears(
            pipe.transformer, exclude_keys=TRANSFORMER_EXCLUDE, type=args.quant
        )
    gc.collect()
    pipe.load_components(
        names=["text_encoder"], dtype=torch.bfloat16, trust_remote_code=True
    )
    pipe.text_encoder.requires_grad_(False)
    text_quant = args.text_quant or args.quant
    if text_quant != "none":
        quantize_frozen_linears(
            pipe.text_encoder, exclude_keys=TEXT_ENCODER_EXCLUDE, type=text_quant
        )
    gc.collect()
    torch.cuda.empty_cache()
    record(args.label, "quantized", type=args.quant, text_type=text_quant)

    set_attention_backends(
        pipe.transformer,
        backend=default_attention_backend("dense"),
        overrides={"self.dwd_pixel_refiner": default_attention_backend("varlen")},
    )

    pipe.update_components(
        scheduler=FlowEulerODEScheduler(
            num_train_timesteps=1,
            shift=args.video_shift,
            max_raw_t=1.0,
            final_step_size_scale=0.5,
        ),
        audio_scheduler=FlowEulerODEScheduler(
            num_train_timesteps=1,
            shift=args.audio_shift,
            max_raw_t=1.0,
            final_step_size_scale=0.5,
        ),
    )

    if args.offload == "text":
        from accelerate import cpu_offload_with_hook

        for name in ("transformer", "vae", "audio_vae"):
            getattr(pipe, name).to("cuda")
        _, hook = cpu_offload_with_hook(pipe.text_encoder, execution_device="cuda")
        pipe.transformer.register_forward_pre_hook(lambda *_: hook.offload())
    elif args.offload == "group":
        from diffusers.hooks import apply_group_offloading

        for name in ("vae", "audio_vae"):
            getattr(pipe, name).to("cuda")
        apply_group_offloading(
            pipe.transformer,
            onload_device=torch.device("cuda"),
            offload_device=torch.device("cpu"),
            offload_type="block_level",
            num_blocks_per_group=1,
            use_stream=True,
        )
        # leaf level: the pipeline calls the Qwen3-VL encoder's inner `.model` directly,
        # past a block-level root hook, so every leaf module carries its own onload
        apply_group_offloading(
            pipe.text_encoder,
            onload_device=torch.device("cuda"),
            offload_device=torch.device("cpu"),
            offload_type="leaf_level",
            use_stream=True,
        )
        # the decode step calls the bound `transformer.forward_dwd_head` directly, past
        # the root hook that onloads the transformer's non-block modules, so its heads
        # and pixel refiner are moved to the card before it runs
        dwd_head = pipe.transformer.forward_dwd_head

        def onloaded_dwd_head(*a, **kw):
            # the video VAE only encodes the first frame (DWD decodes pixels itself), so
            # it leaves the card before the pixel refiner's full-canvas pass
            before = torch.cuda.memory_allocated() / 2**30
            pipe.vae.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
            after = torch.cuda.memory_allocated() / 2**30
            print(f"pre-decode allocated {before:.2f} -> {after:.2f} GiB (vae to cpu)")
            for name in (
                "dwd_linear_head",
                "first_frame_dwd_linear_head",
                "dwd_pixel_refiner",
            ):
                head = getattr(pipe.transformer, name, None)
                if head is not None:
                    head.to("cuda")
            if args.debug:
                debug_dwd_head(args, pipe.transformer, dwd_head, *a, **kw)
            return dwd_head(*a, **kw)

        pipe.transformer.forward_dwd_head = onloaded_dwd_head
    else:
        pipe.to("cuda")
    return pipe


def tensor_stats(x):
    """finite fraction, mean and std of a tensor, for the --debug trace."""
    x = x.detach().float()
    finite = x.isfinite()
    y = x[finite]
    return {
        "shape": list(x.shape),
        "finite": round(finite.float().mean().item(), 4),
        "mean": round(y.mean().item(), 4) if y.numel() else None,
        "std": round(y.std().item(), 4) if y.numel() > 1 else None,
    }


def first_tensor(out):
    import torch

    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, dict):
        out = list(out.values())
    if isinstance(out, (list, tuple)):
        for item in out:
            found = first_tensor(item)
            if found is not None:
                return found
    for name in ("last_hidden_state", "sample"):
        if hasattr(out, name):
            return getattr(out, name)
    return None


def add_debug_hooks(args, pipe):
    """Log each text encoder and transformer call's output: a NaN or a collapsed std
    there says the grey field comes from conditioning or denoise, not the decode."""

    def hook(name):
        def run(_module, _inputs, out):
            t = first_tensor(out)
            if t is not None:
                record(args.label, "debug", module=name, **tensor_stats(t))

        return run

    pipe.text_encoder.model.register_forward_hook(hook("text_encoder.model"))
    pipe.transformer.register_forward_hook(hook("transformer"))


def debug_dwd_head(args, transformer, dwd_head, features, token_grid_size):
    """Log the DWD decode's inputs and save them, so the pixel refiner (the 4-step DWD
    adapter has no linear head) can be rerun offline on the same features."""
    import torch

    record(args.label, "debug", module="dwd.features", **tensor_stats(features))
    record(args.label, "debug", module="dwd.grid", grid=list(token_grid_size))
    for name, p in transformer.named_parameters():
        if name.startswith(("dwd_linear_head", "first_frame_dwd_linear_head")):
            record(
                args.label,
                "debug",
                module=f"param.{name}",
                device=str(p.device),
                dtype=str(p.dtype),
                **tensor_stats(p),
            )
    torch.save(
        {"features": features.cpu(), "grid": list(token_grid_size)},
        Path(args.out) / f"{args.label}-features.pt",
    )
    torch.cuda.empty_cache()


def generate(args, pipe):
    import torch
    from diffusers.utils import encode_video, load_image
    from lakonlab.models.architectures import RGBColorEncoder
    from PIL import Image, ImageOps

    prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip()
    image = ImageOps.fit(
        load_image(args.image).convert("RGB"),
        (args.width, args.height),
        Image.Resampling.LANCZOS,
    )
    if args.debug:
        add_debug_hooks(args, pipe)
    color_encoder = RGBColorEncoder(
        use_affine_norm=True, mean=COLOR_MEAN, std=COLOR_STD
    ).cuda()

    out = pipe(
        prompt=prompt,
        image=image,
        height=args.height,
        width=args.width,
        num_frames=args.frames,
        num_inference_steps=args.steps,
        generator=torch.Generator().manual_seed(args.seed),
        output=["dwd_pixels", "audio", "sampling_rate"],
    )
    pixels = out.pop("dwd_pixels")
    if args.debug:
        record(args.label, "debug", module="dwd_pixels", **tensor_stats(pixels))
    video = color_encoder.decode(pixels).add_(1).mul_(0.5)
    mp4 = Path(args.out) / f"{args.label}.mp4"
    if args.debug:
        record(args.label, "debug", module="video", **tensor_stats(video))
        frame0 = video[0, :, 0].permute(1, 2, 0).float().clamp(0, 1).mul(255).byte()
        Image.fromarray(frame0.cpu().numpy()).save(
            Path(args.out) / f"{args.label}-frame0.png"
        )
    encode_video(
        video[0].permute(1, 2, 3, 0).float().clamp(0, 1).cpu().numpy(),
        fps=FPS,
        output_path=str(mp4),
        audio=out["audio"][0],
        audio_sample_rate=out["sampling_rate"],
    )
    return prompt, mp4


def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{args.label}.json"

    from lakonlab.utils.env import apply_default_env

    apply_default_env()

    import diffusers
    import torch

    entry = {
        "label": args.label,
        "settings": {
            k: v for k, v in vars(args).items() if k not in ("out", "label", "lakonlab")
        },
        "fixed": {
            "dtype": "bfloat16",
            "attention": "dense (dwd_pixel_refiner: varlen)",
            "scheduler": "FlowEulerODEScheduler num_train_timesteps=1 max_raw_t=1.0 final_step_size_scale=0.5",
            "transformer_quant_exclude": TRANSFORMER_EXCLUDE,
            "text_encoder_quant_exclude": TEXT_ENCODER_EXCLUDE,
            "fps": FPS,
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "diffusers": diffusers.__version__,
            "lakonlab": git_sha(args.lakonlab) if args.lakonlab else None,
        },
        "device": torch.cuda.get_device_name(0),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    record(args.label, "start", **entry["versions"], device=entry["device"])

    def finish(status, **fields):
        entry.update(status=status, **fields)
        json_path.write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
        record(
            args.label, status, **{k: v for k, v in fields.items() if k != "traceback"}
        )

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        pipe = load(args, entry)
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001 - a stop path is recorded, not raised
        finish(
            "load-failed",
            error=f"{type(e).__name__}: {e}",
            traceback=traceback.format_exc(),
            load_s=round(time.perf_counter() - t0, 1),
            peak_load_gib=gib(torch.cuda.max_memory_allocated()),
        )
        return 1
    entry["load_s"] = round(time.perf_counter() - t0, 1)
    entry["peak_load_gib"] = gib(torch.cuda.max_memory_allocated())
    entry["resident_gib"] = gib(torch.cuda.memory_allocated())
    record(
        args.label,
        "loaded",
        load_s=entry["load_s"],
        peak_load_gib=entry["peak_load_gib"],
    )

    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        prompt, mp4 = generate(args, pipe)
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001 - an OOM is the "doesn't fit" verdict, recorded
        finish(
            "generate-failed",
            error=f"{type(e).__name__}: {e}",
            traceback=traceback.format_exc(),
            wall_s=round(time.perf_counter() - t0, 1),
            peak_generate_gib=gib(torch.cuda.max_memory_allocated()),
        )
        return 1
    finish(
        "ok",
        prompt=prompt,
        mp4=str(mp4),
        wall_s=round(time.perf_counter() - t0, 1),
        peak_generate_gib=gib(torch.cuda.max_memory_allocated()),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
