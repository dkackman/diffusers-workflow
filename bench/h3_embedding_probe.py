"""H3 effect embeddings spliced into the text encoder, for #1987 (stage 1 of #1983; outside dw).

A measurement probe, not engine code. It asks one question: do three of the community
"effect" embeddings for MiniMax-H3 (`Comfy-Org/MiniMax-H3`, `embeddings/*.safetensors`)
produce their effect on T2VA where a sentence of plain words does not. The record is
`bench/records/h3-effect-embeddings.md`.

What it runs:

- dw's own `workflows/templates/minimax/video-with-audio-768p.json`, in this process, at
  960x544 (the template's int4 SDNQ text encoder, 768p turbo LoRA, 124 frames, 5 steps,
  video shift 6 / audio shift 3, as the template declares them). The pipeline loads once
  and every clip reuses it, as the worker does (`previous_pipelines`);
- before any offload hook goes on, it adds N placeholder tokens per embedding
  (`<minimaxh3_<id>_<k>>`) to the pipeline's tokenizer and writes the file's N rows into
  `embed_tokens`: into spare rows past `len(tokenizer)` when the table has them, else into
  a resized table. The write sits right after dw's `load_loras`, which is before
  `configure_components` installs the text encoder's leaf-level group offload;
- pre-flight, before any video: RECORD lines for the table's class and dtype (not
  quantized), the spare-row count, N per file, that each placeholder string tokenizes to
  exactly its N ids, that the rows the encoder actually reads at the span are the file's,
  and that `hidden_states[text_encoder_layer]` over the span differs from the same prompt
  with the span filled by the tokenizer's pad id. Any failure stops the script, with the
  reason recorded and no video made;
- arms, seeds 1001 and 2002: `plain` (the base prompt), `embed` (base prompt + " " + the
  placeholders, per effect) and `words` (base prompt + one sentence, per effect): 14 clips.

Only `embeddings/minimaxh3_{bullet_time,spiral_ascent,four_seasons}.safetensors` are fetched from
`Comfy-Org/MiniMax-H3`, one `hf_hub_download` each, and read with `safetensors` (no
pickle). Nothing else from that repo.

Idle-only (Don's ruling on #1983): immediately before loading the model it asks the main
server (`--server`, default http://localhost:8765) for running jobs and stops, making no
video, if any job is running or the answer can't be read. It never stops, restarts or
signals any server. A clip that fails (host RAM, a job arriving mid-run) is recorded with
its error and not retried.

It writes `<out>/<effect>-<arm>-s<seed>.mp4` (plain: `plain-plain-s<seed>.mp4`), one
12-frame contact sheet `<same name>.png` per clip, and `<out>/probe.json` (pre-flight,
idle check, every clip's wall time or error). RECORD lines are printed as it goes.

usage: CUDA_VISIBLE_DEVICES=1 DW_API_TOKEN=... python bench/h3_embedding_probe.py
           --out ~/probe-1983/out [--server http://localhost:8765] [--seeds 1001,2002]
           [--only plain,embed,words]
       run from the repo root of a dw checkout, with its venv's python.
"""

import argparse
import json
import os
import shutil
import sys
import time
import traceback
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TEMPLATE = REPO / "workflows" / "templates" / "minimax" / "video-with-audio-768p.json"
EMBEDDING_REPO = "Comfy-Org/MiniMax-H3"
WIDTH, HEIGHT = 960, 544
SEEDS = (1001, 2002)
BASE_PROMPT = (
    "a woman in a red coat standing under a large oak tree in a park, late afternoon"
)
# effect id -> the words arm's sentence
EFFECTS = {
    "bullet_time": "Time freezes mid-motion while the camera orbits around her in bullet time.",
    "spiral_ascent": "The camera spirals upward around her, rising above the tree canopy.",
    "four_seasons": "The scene cycles through spring, summer, autumn and winter.",
}
SHEET_FRAMES = 12


def log(*parts):
    print(*parts, flush=True)


def record(stage, **fields):
    log("RECORD", json.dumps({"stage": stage, **fields}, default=str))


class Probe:
    """The state the load hooks fill and the script reads back."""

    def __init__(self, embedding_files):
        self.embedding_files = embedding_files  # effect -> local path
        self.rows = {}  # effect -> (N, D) tensor from the file
        self.ids = {}  # effect -> list of N token ids
        self.names = {}  # effect -> the N placeholder token strings
        self.placeholders = {}  # effect -> those joined, as the prompt carries them
        self.preflight = []  # (check, ok, detail)
        self.pipeline = None
        self.spliced = False
        self.checked = False

    def check(self, name, ok, **detail):
        self.preflight.append({"check": name, "ok": bool(ok), **detail})
        record("preflight", check=name, ok=bool(ok), **detail)
        if not ok:
            raise PreflightFailed(f"{name}: {detail}")


class PreflightFailed(RuntimeError):
    pass


def prepare(probe):
    """Read every file and name its placeholders, before the model loads."""
    for effect, path in probe.embedding_files.items():
        rows, shapes = read_embedding(path)
        n = rows.shape[0]
        record(
            "preflight",
            check="embedding_file",
            ok=True,
            effect=effect,
            file=path.name,
            tensors=shapes,
            n=n,
            dtype=str(rows.dtype),
        )
        probe.rows[effect] = rows
        probe.names[effect] = [f"<minimaxh3_{effect}_{k}>" for k in range(n)]
        probe.placeholders[effect] = "".join(probe.names[effect])


def read_embedding(path):
    """The (N, D) rows of one embedding file: its only 2-D tensor."""
    from safetensors.torch import load_file

    tensors = load_file(str(path))
    shapes = {k: tuple(v.shape) for k, v in tensors.items()}
    two_d = [v for v in tensors.values() if v.dim() == 2]
    if len(two_d) != 1:
        raise PreflightFailed(f"{path.name}: expected one 2-D tensor, got {shapes}")
    return two_d[0], shapes


def splice(probe, pipeline):
    """Add the placeholder tokens and write the rows. Runs before any offload hook."""
    import torch
    from tokenizers import AddedToken

    tokenizer = pipeline.tokenizer
    encoder = pipeline.text_encoder
    table = encoder.get_input_embeddings()
    hidden = encoder.config.text_config.hidden_size
    weight = table.weight
    quant_attrs = sorted(
        a for a in ("scale", "zero_point", "svd_up", "quant_type") if hasattr(table, a)
    )
    probe.check(
        "embed_tokens_unquantized",
        type(table) is torch.nn.Embedding
        and weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and not quant_attrs,
        cls=f"{type(table).__module__}.{type(table).__name__}",
        dtype=str(weight.dtype),
        shape=list(weight.shape),
        device=str(weight.device),
        quant_attrs=quant_attrs,
    )

    for effect, rows in probe.rows.items():
        probe.check(
            "embedding_width",
            rows.shape[1] == hidden,
            effect=effect,
            n=rows.shape[0],
            width=rows.shape[1],
            encoder_hidden=hidden,
        )

    vocab_before = len(tokenizer)
    spare = table.num_embeddings - vocab_before
    need = sum(r.shape[0] for r in probe.rows.values())
    record(
        "preflight",
        check="spare_rows",
        ok=True,
        table_rows=table.num_embeddings,
        tokenizer_len=vocab_before,
        spare=spare,
        needed=need,
    )

    for effect, names in probe.names.items():
        tokenizer.add_tokens(
            [AddedToken(n, special=False, normalized=False) for n in names]
        )
        probe.ids[effect] = tokenizer.convert_tokens_to_ids(names)

    top = max(i for ids in probe.ids.values() for i in ids)
    if top >= table.num_embeddings:
        grown = torch.nn.Embedding(
            top + 1, hidden, padding_idx=table.padding_idx, dtype=weight.dtype
        )
        with torch.no_grad():
            grown.weight[: table.num_embeddings] = weight
        encoder.set_input_embeddings(grown)
        table = encoder.get_input_embeddings()
        record("preflight", check="resized", ok=True, rows=table.num_embeddings)

    with torch.no_grad():
        for effect, rows in probe.rows.items():
            index = torch.tensor(probe.ids[effect], device=table.weight.device)
            table.weight.index_copy_(
                0, index, rows.to(table.weight.device, table.weight.dtype)
            )
    probe.spliced = True


def tokenize(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def find_span(ids, span):
    hits = [
        i for i in range(len(ids) - len(span) + 1) if ids[i : i + len(span)] == span
    ]
    return hits


def preflight_encode(probe, pipeline):
    """After offload hooks: tokenization and what the encoder reads and returns."""
    import torch
    from diffusers.modular_pipelines.minimax_h3.encoders import (
        get_qwen3vl_prompt_embeds,
    )

    tokenizer = pipeline.tokenizer
    encoder = pipeline.text_encoder
    layer = getattr(pipeline, "text_encoder_layer", 50)
    device = pipeline._execution_device
    table = encoder.get_input_embeddings()
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id

    def encode(ids):
        captured = {}

        def keep(_module, _inputs, output):
            captured["rows"] = output.detach().float().cpu()

        handle = table.register_forward_hook(keep)
        try:
            out = get_qwen3vl_prompt_embeds(
                encoder,
                pipeline.processor,
                ids,
                {},
                text_encoder_layer=layer,
                device=device,
                dtype=torch.float32,
            )
        finally:
            handle.remove()
        return out[0].float().cpu(), captured["rows"][0]

    for effect, expected in probe.ids.items():
        alone = tokenize(tokenizer, probe.placeholders[effect])
        probe.check(
            "placeholder_tokenizes",
            alone == expected,
            effect=effect,
            n=len(expected),
            ids=alone,
            expected=expected,
        )
        prompt_ids = tokenize(tokenizer, embed_prompt(probe, effect))
        hits = find_span(prompt_ids, expected)
        probe.check(
            "span_in_prompt",
            len(hits) == 1,
            effect=effect,
            prompt_tokens=len(prompt_ids),
            span_at=hits,
        )
        start, end = hits[0], hits[0] + len(expected)

        states, read_rows = encode(prompt_ids)
        file_rows = probe.rows[effect].float()
        read_delta = (read_rows[start:end] - file_rows).abs().max().item()
        probe.check(
            "encoder_reads_file_rows",
            read_delta <= 1e-2 * max(1.0, file_rows.abs().max().item()),
            effect=effect,
            max_abs_delta=read_delta,
        )

        filled = list(prompt_ids)
        filled[start:end] = [pad] * len(expected)
        plain_states, _ = encode(filled)
        prefix = (states[:start] - plain_states[:start]).abs().max().item()
        span = states[start:end] - plain_states[start:end]
        rel = (span.norm() / plain_states[start:end].norm()).item()
        probe.check(
            f"hidden_states_{layer}_span_differs",
            rel > 1e-3,
            effect=effect,
            span_rel_delta=round(rel, 5),
            prefix_max_abs_delta=prefix,
            against="the same prompt, span filled with the pad id",
        )
    probe.checked = True


def embed_prompt(probe, effect):
    return BASE_PROMPT + " " + probe.placeholders[effect]


def install_hooks(probe):
    """Wrap the two names dw's Pipeline.load calls, in the module that calls them."""
    from dw.pipeline_processors import pipeline as dw_pipeline

    original_loras = dw_pipeline.load_loras
    original_configure = dw_pipeline.configure_components

    def load_loras(loras, pipeline):
        result = original_loras(loras, pipeline)
        if not probe.spliced:
            probe.pipeline = pipeline
            splice(probe, pipeline)
        return result

    def configure_components(pipeline, *args, **kwargs):
        result = original_configure(pipeline, *args, **kwargs)
        if probe.spliced and not probe.checked:
            preflight_encode(probe, pipeline)
        return result

    dw_pipeline.load_loras = load_loras
    dw_pipeline.configure_components = configure_components


def idle_check(server, token):
    """None when the main server has no running job, else why not to start."""
    request = urllib.request.Request(f"{server}/api/jobs?status=running")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            body = json.loads(response.read().decode("utf-8"))
    except Exception as e:  # unreachable, refused token: not proven idle
        return {"idle": False, "error": f"{type(e).__name__}: {e}"}
    if not isinstance(body, dict) or not isinstance(body.get("jobs"), list):
        return {"idle": False, "error": f"unexpected answer: {str(body)[:200]}"}
    running = [j.get("id") for j in body["jobs"]]
    return {"idle": not running, "running": running, "total": body.get("total")}


def fetch_embeddings(scratch):
    from huggingface_hub import hf_hub_download

    files = {}
    for effect in EFFECTS:
        path = hf_hub_download(
            EMBEDDING_REPO,
            f"embeddings/minimaxh3_{effect}.safetensors",
            local_dir=str(scratch),
        )
        files[effect] = Path(path)
        record("fetch", effect=effect, file=str(path), bytes=Path(path).stat().st_size)
    return files


def contact_sheet(video, png):
    """SHEET_FRAMES evenly spaced frames, 4 x 3, each labelled with its index."""
    import imageio.v3 as iio
    from PIL import Image, ImageDraw

    frames = iio.imread(str(video), plugin="pyav")
    count = frames.shape[0]
    picks = [round(i * (count - 1) / (SHEET_FRAMES - 1)) for i in range(SHEET_FRAMES)]
    h, w = frames.shape[1] // 2, frames.shape[2] // 2
    sheet = Image.new("RGB", (w * 4, h * 3))
    for slot, index in enumerate(picks):
        tile = Image.fromarray(frames[index]).resize((w, h))
        ImageDraw.Draw(tile).text((6, 4), f"f{index}", fill=(255, 255, 0))
        sheet.paste(tile, ((slot % 4) * w, (slot // 4) * h))
    sheet.save(png)


def arms(probe, seeds, only):
    for seed in seeds:
        if "plain" in only:
            yield "plain", "plain", seed, BASE_PROMPT
        for effect, sentence in EFFECTS.items():
            if "embed" in only:
                yield "embed", effect, seed, embed_prompt(probe, effect)
            if "words" in only:
                yield "words", effect, seed, BASE_PROMPT + " " + sentence


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--server", default="http://localhost:8765")
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    parser.add_argument("--only", default="plain,embed,words")
    args = parser.parse_args()

    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    only = set(args.only.split(","))
    state = {
        "template": str(TEMPLATE.relative_to(REPO)),
        "size": [WIDTH, HEIGHT],
        "seeds": seeds,
        "base_prompt": BASE_PROMPT,
        "effects": EFFECTS,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "clips": [],
    }

    def save():
        (out / "probe.json").write_text(json.dumps(state, indent=2, default=str))

    files = fetch_embeddings(out / "embeddings")
    probe = Probe(files)
    state["embedding_files"] = {k: str(v) for k, v in files.items()}
    try:
        prepare(probe)
    except PreflightFailed as e:
        state["stopped"] = str(e)
        record("stopped", reason=str(e))
        save()
        return 3
    state["placeholders"] = probe.placeholders

    # Immediately before the model loads: the main server must have no running job
    idle = idle_check(args.server, os.environ.get("DW_API_TOKEN"))
    idle["at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    state["idle_check"] = idle
    record("idle_check", **idle)
    save()
    if not idle["idle"]:
        log("main server is not idle (or could not be asked): no video made")
        return 2

    from dw import startup
    from dw.workflow import workflow_from_file

    startup("INFO")
    install_hooks(probe)
    workflow = workflow_from_file(str(TEMPLATE), str(out / "dw-outputs"))
    pipelines = {}

    def run(prompt, seed):
        workflow.run(
            {"prompt": prompt, "seed": seed, "width": WIDTH, "height": HEIGHT},
            pipelines,
        )

    # The pre-flight runs inside the first clip's load, before it denoises
    first = True
    for arm, effect, seed, prompt in arms(probe, seeds, only):
        name = f"{effect}-{arm}-s{seed}"
        before = set((out / "dw-outputs").rglob("*.mp4"))
        started = time.monotonic()
        row = {"arm": arm, "effect": effect, "seed": seed, "prompt": prompt}
        try:
            run(prompt, seed)
            made = sorted(set((out / "dw-outputs").rglob("*.mp4")) - before)
            if len(made) != 1:
                raise RuntimeError(f"expected one new mp4, found {made}")
            clip = out / f"{name}.mp4"
            shutil.copyfile(made[0], clip)
            contact_sheet(clip, out / f"{name}.png")
            row.update(clip=clip.name, sheet=f"{name}.png", source=str(made[0]))
        except PreflightFailed as e:
            state["preflight"] = probe.preflight
            state["stopped"] = str(e)
            record("stopped", reason=str(e))
            save()
            return 3
        except Exception as e:
            if first and not probe.checked:
                state["preflight"] = probe.preflight
                state["stopped"] = f"load failed: {type(e).__name__}: {e}"
                record("stopped", reason=state["stopped"])
                save()
                traceback.print_exc()
                return 3
            row["error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        row["wall_s"] = round(time.monotonic() - started, 1)
        first = False
        state["preflight"] = probe.preflight
        state["clips"].append(row)
        record("clip", **{k: v for k, v in row.items() if k != "prompt"})
        save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
