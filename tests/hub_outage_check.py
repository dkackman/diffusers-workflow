"""The Hub-outage load, run for real (#1877): `test_hub_outage.py` runs this
in a child process, so `HF_ENDPOINT` and `HF_HUB_CACHE` are set before
huggingface_hub reads them at import.

It saves a tiny sharded AutoencoderKL into a fresh Hugging Face cache as
`dwtest/tiny` (pinned commit `aaaa...`), points the Hub at a closed local
port, and loads `dwtest/tiny` and the never-cached `dwtest/missing` through
each of dw's load paths - `from_pretrained` (standard), a modular block's
`load_components` (`component_load.load_checked`) and `from_single_file`, whose
checkpoint and `config` are both in the repo. Nothing is mocked but the
waits between huggingface_hub's retries (46 s of sleep). It prints
one JSON object: per path and repo, whether it loaded or the error it raised,
and the warnings the run emitted.

    venv/bin/python tests/hub_outage_check.py
"""

import json
import os
import pathlib
import socket
import sys
import tempfile
import time
import types

COMMIT = "a" * 40


def _closed_port():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _seed_cache(cache, model):
    root = pathlib.Path(cache) / "models--dwtest--tiny"
    # Sharded on purpose: diffusers' sharded path is the one that calls the
    # Hub unguarded (hub_utils `model_info()`)
    snapshot = root / "snapshots" / COMMIT
    model.save_pretrained(snapshot / "vae", max_shard_size="20KB")
    model.save_pretrained(snapshot / "whole")
    (root / "refs").mkdir()
    (root / "refs" / "main").write_text(COMMIT)


def _outcome(load):
    try:
        component = load()
    except Exception as error:
        return {"loaded": False, "error": f"{type(error).__name__}: {error}"}
    return {"loaded": component is not None, "error": None}


def main():
    cache = tempfile.mkdtemp(prefix="dw-hub-outage-")
    os.environ["HF_ENDPOINT"] = f"http://127.0.0.1:{_closed_port()}"
    os.environ["HF_HUB_CACHE"] = cache
    os.environ.pop("HF_HUB_OFFLINE", None)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

    from huggingface_hub.utils import _http

    # The retries still run; only the waits between them go
    _http.time = types.SimpleNamespace(**{**vars(time), "sleep": lambda seconds: None})

    from diffusers import AutoencoderKL
    from diffusers.modular_pipelines import ComponentSpec, ModularPipelineBlocks

    from dw import component_load, hub_outage
    from dw.events import RunContext, activate_context

    _seed_cache(
        cache,
        AutoencoderKL(
            block_out_channels=(8,),
            norm_num_groups=8,
            latent_channels=4,
            layers_per_block=1,
        ),
    )
    events = []
    activate_context(RunContext(on_event=events.append))

    def modular(repo):
        class Block(ModularPipelineBlocks):
            @property
            def expected_components(self):
                return [
                    ComponentSpec(
                        "vae",
                        AutoencoderKL,
                        pretrained_model_name_or_path=repo,
                        subfolder="vae",
                    )
                ]

            def __call__(self, components, state):
                return components, state

        def load():
            pipeline = Block().init_pipeline()
            component_load.load_checked(pipeline, {})
            return pipeline.vae

        return load

    result = {}
    for repo in ("dwtest/tiny", "dwtest/missing"):
        result[f"standard {repo}"] = _outcome(
            lambda: hub_outage.from_pretrained_or_cached(
                "vae", AutoencoderKL, repo, {"subfolder": "vae"}
            )
        )
        result[f"modular {repo}"] = _outcome(modular(repo))
        result[f"single-file {repo}"] = _outcome(
            lambda: hub_outage.from_single_file_or_cached(
                "vae",
                AutoencoderKL,
                f"https://huggingface.co/{repo}/blob/main/whole/"
                "diffusion_pytorch_model.safetensors",
                {"config": repo, "subfolder": "vae"},
            )
        )
    result["warnings"] = [
        {key: event.get(key) for key in ("kind", "component", "repo", "commit")}
        for event in events
        if event.get("event") == "warning"
    ]
    print(json.dumps(result))


if __name__ == "__main__":
    main()
