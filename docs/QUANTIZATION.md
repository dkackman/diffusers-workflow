# Quantization

Quantization stores a component's weights at lower precision to cut its memory. The catalog has examples for BitsAndBytes, TorchAO, GGUF and SDNQ, applied per component. Any other backend with a config class (optimum-quanto, for example) works through the same dynamic `config_type` import ([Custom Quantization](#custom-quantization)). Which combinations fit a 24 GB card is in [RECIPES_24GB.md](RECIPES_24GB.md).

## Per-Component Quantization

Each component block (transformer, text encoder, ...) takes its own `quantization_config`:

```json
{
    "pipeline": {
        "transformer": {
            "configuration": { "component_type": "FluxTransformer2DModel" },
            "quantization_config": {
                "configuration": { "config_type": "..." },
                "arguments": { ... }
            },
            "from_pretrained_arguments": {
                "model_name": "...",
                "subfolder": "transformer",
                "torch_dtype": "torch.bfloat16"
            }
        },
        "configuration": { "component_type": "FluxPipeline" },
        "from_pretrained_arguments": {
            "model_name": "...",
            "torch_dtype": "torch.bfloat16"
        }
    }
}
```

The component loads on its own, quantized, and the rest of the pipeline loads around it. A modular pipeline declares it differently - see [Modular Pipelines](#modular-pipelines).

## BitsAndBytes (CUDA only)

4-bit and 8-bit quantization. bitsandbytes is installed on Linux only:

```json
"quantization_config": {
    "configuration": { "config_type": "BitsAndBytesConfig" },
    "arguments": {
        "load_in_4bit": true,
        "bnb_4bit_quant_type": "{nf4}",
        "bnb_4bit_compute_dtype": "torch.bfloat16"
    }
}
```

`"{nf4}"` is brace-escaped so it stays a string: a `*_type` key unbraced is loaded as a Python type and fails at load time, after validation has passed ([WORKFLOW_GUIDE.md](WORKFLOW_GUIDE.md#types-and-escaping)).

For 8-bit:

```json
"arguments": { "load_in_8bit": true }
```

**Example:** [flux2-dev.json](../workflows/models/flux2-dev.json) (a pre-quantized 4-bit checkpoint)

## TorchAO

`quant_type` must be an `AOBaseConfig` instance; diffusers no longer accepts string
shorthands like `"int4wo"`. Name the class as a dotted `quant_type` and dw instantiates
it with no arguments before passing it to `TorchAoConfig`:

```json
"quantization_config": {
    "configuration": { "config_type": "TorchAoConfig" },
    "arguments": {
        "quant_type": "torchao.quantization.Int8WeightOnlyConfig",
        "modules_to_not_convert": ["proj_in", "proj_out"]
    }
}
```

Common choices: `Int8WeightOnlyConfig` (any CUDA card), `Int4WeightOnlyConfig` (smallest),
`Float8DynamicActivationFloat8WeightConfig` (fastest, requires compute capability 8.9+ -
RTX 40-series/Ada or newer).

**Example:** [flux-torchao.json](../workflows/models/flux-torchao.json)

**Pair TorchAO with `torch.compile`.** Int8 weight-only and float8 dynamic-activation
quant types get their fused-kernel speedups only under compilation; uncompiled they are
a memory win and often a speed loss. Compiled is no guarantee: int8 weight-only on an
RTX 3090 measured over a minute per denoising step for Flux dev, compiled, against two
seconds for bf16 ([RECIPES_24GB.md](RECIPES_24GB.md#flux-dev-12b)). Measure on the card
before recording a TorchAO recipe as fast. (W8A8, `Int8DynamicActivationInt8WeightConfig`, is a different case on the same card: `bench/records/klein-int8.md`.) Add a `compile` block to the quantized
component ([ACCELERATION.md](ACCELERATION.md#torchcompile)):

```json
"configuration": {
    "components": {
        "transformer": {
            "compile": { "repeated_blocks": true, "fullgraph": true }
        }
    }
}
```

## GGUF

Loads a GGUF-format checkpoint file:

```json
"quantization_config": {
    "configuration": { "config_type": "GGUFQuantizationConfig" },
    "arguments": {
        "compute_dtype": "torch.bfloat16"
    }
}
```

The component's `from_pretrained_arguments` names the file with `from_single_file`:

```json
"from_pretrained_arguments": {
    "from_single_file": "https://huggingface.co/city96/FLUX.1-dev-gguf/blob/main/flux1-dev-Q2_K.gguf",
    "torch_dtype": "torch.bfloat16"
}
```

A single-file load behaves as any other: its download shows progress in the job's events,
cancelling the job stops it, and when the Hub can't be reached the load uses the cached
file.

**Example:** [flux-gguf.json](../workflows/models/flux-gguf.json)

## ComfyUI int8

Loads a transformer that ComfyUI has already quantized to int8, from its single file:

```json
"transformer_ref": {
    "configuration": { "component_type": "MiniMaxH3Transformer3DModel" },
    "quantization_config": {
        "configuration": { "config_type": "ComfyQuantizationConfig" },
        "arguments": { "compute_dtype": "torch.bfloat16" }
    },
    "from_pretrained_arguments": {
        "from_single_file": "https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors",
        "revision": "<commit of the file's repo>",
        "config": "MiniMaxAI/MiniMax-H3",
        "config_revision": "<commit of the config's repo>",
        "subfolder": "transformer",
        "torch_dtype": "torch.bfloat16"
    }
}
```

- It needs CUDA, diffusers 0.44.0 or newer, and `comfy-kitchen`, which dw installs.
  `validate_workflow` refuses it on a server without CUDA or with an older diffusers, and
  names the preset value to use instead when a preset switched the component on.
- Keep `blob/main/` in the URL and pin the file with `revision`: diffusers doesn't read a
  commit out of the URL. The file holds weights only, so `config` names the repo with the
  model's configuration, and `config_revision` pins that.
- There is no dtype to choose, since the file is already int8. A `weights_dtype` in the same
  workflow reaches only the components SDNQ quantizes.
- The same seed gives a different result than the SDNQ build of the same model.

**Example:** [reference-to-video.json](../workflows/templates/minimax/reference-to-video.json)
with `transformer_build=comfy_int8`. Measurements against SDNQ are in
`bench/records/h3-comfy-int8.md`.

## SDNQ (SD.Next Quantization)

SDNQ quantizes a component on the fly as it loads, or loads a pre-quantized model as a
complete pipeline.

### On-the-fly (`sdnq.SDNQConfig`)

The pattern the LTX-2.5 and MiniMax-H3 templates use for their transformers and text
encoders (H3 declares it under `load_components`, see [Modular Pipelines](#modular-pipelines)):

```json
"quantization_config": {
    "configuration": { "config_type": "sdnq.SDNQConfig" },
    "arguments": {
        "weights_dtype": "{uint4}",
        "quantization_device": "cuda",
        "return_device": "cuda",
        "use_quantized_matmul": true,
        "dequantize_fp32": false
    }
}
```

- `weights_dtype`: the storage dtype (`uint4`, `int4`, `int8`, ...), brace-escaped so it stays a string
- `quantization_device` / `return_device`: where the quantization pass runs and where the finished component lands. Quantizing on `cuda` is much faster than on CPU. A `cuda` here becomes the server's device on a Mac
- `use_quantized_matmul`: quantized matmul kernels (CUDA/XPU). Turned off on MPS with a warning, where it runs through `torch._int_mm` far slower than dequantizing
- On MPS this also covers a checkpoint saved pre-quantized with the flag on (a local folder or a Hub repo, no `quantization_config` passed): its linear layers are switched off after loading, with a run warning. sdnq cannot switch off saved conv matmul (`use_quantized_matmul_conv`); the warning counts the layers that keep it

**Examples:** [text-to-video.json](../workflows/templates/ltx2/text-to-video.json), [video-with-audio.json](../workflows/templates/minimax/video-with-audio.json)

### Cached on-the-fly (`DW_QUANTIZED_CACHE`)

An on-the-fly load reads the bf16 weights and quantizes them on every cold load. With `DW_QUANTIZED_CACHE=1` the server keeps the result: the first cold load saves each quantized component to disk with sdnq's `save_sdnq_model` (safetensors plus JSON, no pickle), and a later load of the same key reads it back with `load_sdnq_model`, skipping the bf16 read and the quantize. Any other value leaves it off, with no events. It covers both ways a component is quantized with a `sdnq.SDNQConfig` `quantization_config`: a modular pipeline's `load_components`, one config per component (MiniMax H3), and a component loaded on its own through its class's `from_pretrained` (LTX-2.5's transformer and Gemma text encoder). A hit is placed on the config's `return_device` (LTX's transformer goes straight to `cuda`) and loads with no download.

The variables are read by the server and inherited by its workers, so set them in the server's environment (e.g. `.env`) and restart.

- **Where**: `DW_QUANTIZED_CACHE_DIR`, default `<HF_HOME>/dw-quantized`. `dw.serve` resolves it to an absolute path at start and pins it for the workers. Each entry is `<root>/<sha256 key>/` with an `entry.json` (the key's inputs, size, created and last-hit times), written to a `.tmp-*` sibling and renamed into place
- **Read-ahead**: a hit's safetensors are memory-mapped, so the load reads them into the page cache in order on a background thread. Without that, an offloaded component's first denoise pass faults them in from disk a page at a time (on a 3090 with a 32 GiB int8 transformer, 95 s against 17 s with the files already cached)
- **The key**: repo, subfolder, snapshot commit, quantizer class and config (minus the devices, the quantized-matmul switches and `non_blocking`, which don't change the stored weights), `torch_dtype`, the sdnq, diffusers, transformers and torch versions, and `KEY_VERSION`. A key that can't pin the weights isn't cached
- **Not cached** (a `skipped` event with the reason):

  | Reason | When |
  | ------ | ---- |
  | `local_path` | the model is a local path |
  | `unsupported` | a `variant`, no type hint, a single-file checkpoint, or a per-component load with a `from_pretrained` argument the key doesn't cover |
  | `unpinned_snapshot` | the snapshot isn't complete on disk, or the recorded commit disagrees with the one the hub refs name - a save is only ever made under the commit an identical later lookup reads |
  | `low_disk` | the save would leave free space below `min(50 GiB, 10% of the volume)` |
  | `save_failed: <ENOSPC or exception type>` | the save failed |

- **Why a `miss`** (its `reason`): `no_entry` (nothing saved under the key yet), `incomplete_snapshot` (the snapshot isn't all on disk, so no lookup was made), or `load_failed: <exception type>: <first line of its message>` (the entry didn't load and was deleted; the save that follows replaces it)
- **Concurrent workers**: two workers saving the same key leave one entry; the other reports `saved` ("already saved by another worker"). A corrupt entry is deleted and quantized fresh
- **What a hit holds**: the whole component as quantized. The save comes before pruning (`truncate_layers`, `remove_modules`), `sdnq_optimize`, LoRAs and offload, which all still apply after a hit
- **At server start** (only when on): a sweep deletes leftover `*.tmp-*` directories and entries built against other package versions, keyed under another `KEY_VERSION` (how the key's inputs are derived; one made before the field records none), or with an unreadable `entry.json`, and logs the count and bytes freed. It then logs the root, bytes in use and free space, warning when free space is below the floor plus the largest entry already cached
- **Clearing**: there is no other eviction. Use the server page's Caches panel (the whole cache, or one entry from its expandable table), or `DELETE /api/caches/quantized` / `DELETE /api/caches/quantized/entries/{id}`. `GET /api/caches` lists the entries (model, subfolder, size, created, last hit) and `low_disk` (free space under the floor). Clearing is refused while a job is running or queued, and while a model download is active; an off cache still lists and clears what is on disk
- **Event**: a `quantized_cache` job event, `{component, result: hit|miss|saved|skipped, reason?, seconds, bytes}`. A `miss`'s `seconds` is the time of the whole `load_components` batch, shared by the components it loaded; on the per-component path it is that one component's load

The cache never fails a job; one that can't help steps aside.

A cold SDNQ quantize peaks host RAM well above the warm footprint (MiniMax-H3-Image measured ~117 GB peak RSS cold against ~64 GB warm), so the first run needs the larger host; changing the quantizer arguments changes the key, invalidates the entry and repeats the cold pass.

On Apple silicon that cold pass can take the machine down (the unquantized weights sit in the memory the GPU shares), so validate and submit refuse it when the largest component to be quantized, plus margin, exceeds total RAM and the cache holds no entry for it ([Declaring host RAM](WORKFLOW_GUIDE.md#declaring-host-ram)).

### Pre-quantized models

Pre-quantized SDNQ repos load as complete pipelines. The `sdnq` module must be imported before loading so it can register with diffusers:

```json
{
    "pipeline": {
        "configuration": {
            "component_type": "ZImagePipeline",
            "pre_load_modules": ["sdnq"],
            "sdnq_optimize": ["transformer", "text_encoder"]
        },
        "from_pretrained_arguments": {
            "model_name": "Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32",
            "torch_dtype": "torch.bfloat16"
        }
    }
}
```

- `pre_load_modules`: imports sdnq before the pipeline loads, which registers its quantization method. `sdnq` is one of the packages an untrusted workflow may import; any other module needs a trusted workflow ([SECURITY.md](SECURITY.md))
- `sdnq_optimize`: applies quantized matmul to the listed components. CUDA/XPU with Triton only; skipped elsewhere with a log line

**Example:** [z-image-sdnq.json](../workflows/models/z-image-sdnq.json)

## Modular Pipelines

A modular pipeline loads its components itself through `load_components()`, so
quantization is keyed by component name under `load_components.quantization_config`
instead of living on a component block:

```json
"configuration": {
    "component_type": "MiniMaxMusic3ModularPipeline",
    "load_components": {
        "dtype": "torch.bfloat16",
        "quantization_config": {
            "transformer": {
                "configuration": { "config_type": "TorchAoConfig" },
                "arguments": { "quant_type": "torchao.quantization.Int8WeightOnlyConfig" }
            },
            "language_model": {
                "configuration": { "config_type": "transformers.TorchAoConfig" },
                "arguments": { "quant_type": "torchao.quantization.Int8WeightOnlyConfig" }
            }
        }
    }
}
```

A component the map does not name loads unquantized. A transformers-based component
(a text encoder or language model) takes `transformers.TorchAoConfig`, not the diffusers
class. The MiniMax-H3 templates quantize `transformer` (or `transformer_ref`),
`text_encoder` and `vae` this way with `sdnq.SDNQConfig`.

A modular pipeline also takes a top-level component block, the way a standard one
does: a `transformer` block with its own `from_pretrained_arguments` (a different
checkpoint, or a backend `load_components` doesn't offer, such as bitsandbytes 4-bit)
is loaded first and registered on the pipeline through `update_components` before
`load_components()` runs. `load_components()` then skips that component instead of
loading the stock one, and leaves it out of an explicit `names` list too. The block's
name has to be one of the pipeline's components: one it has no spec for fails the run,
naming it, before any block's weights load. For a generic `ModularPipeline` the names come
from the pipeline and blocks its repository's `modular_model_index.json` names (config
files only); a repository with remote code or blocks of its own is checked once the
pipeline is built instead. The step's `components.<name>` settings
still apply to the declared component, since it is this step's own load. When they give it
`group_offload`, `residency: "on_demand"` or `device: "cpu"`, or the pipeline sets
`offload`, `group_offload` or `components_manager.enable_auto_cpu_offload`, the component
loads in system memory instead of whole on the device; it needs no
`preserve_device_placement`. The same holds for a component declared on a standard
pipeline. The block's
`subfolder` is the repository's folder, not the component name: a modular repository's
`modular_model_index.json` can map a name elsewhere (MiniMax-H3-Image's `transformer`
lives in `transformer_diffusers`, its `vae` in `vae_diffusers`).

## Custom Quantization

Any backend that provides a config class works through `config_type` with a dotted module path:

```json
"quantization_config": {
    "configuration": { "config_type": "some_package.SomeQuantConfig" },
    "arguments": { ... }
}
```

The class is imported dynamically (`dw/trust.py` gates it). A config class outside the packages dw already depends on (diffusers, transformers, torchao, sdnq, optimum, gguf, bitsandbytes, ...) needs a trusted workflow ([SECURITY.md](SECURITY.md)).

## Platform Notes

| Framework | CUDA | MPS | CPU |
| --------- | ---- | --- | --- |
| BitsAndBytes | Yes | No | No |
| TorchAO | Yes | Partial | No |
| GGUF | Yes | Yes | Yes |
| ComfyUI int8 | Yes | No | No |
| SDNQ (load) | Yes | Yes | Yes |
| SDNQ (optimize) | Yes | No | No |
