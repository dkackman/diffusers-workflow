"""H3 reference token-drop probe, for #1990 and #2264 (#1989; outside dw).

A measurement probe, not engine code. It asks one question: can H3 ref2va drop half of a
motion reference's tokens before the transformer, keeping the ones that move, and save
real wall time without losing the beats it transfers or the subject's face. The record
is `bench/records/h3-reference-token-drop.md`. This is v2: v1 cached the first step's
whole call and replayed its timestep, audio and text on every later step, so its dropped
clips measured that bug. Only the layout is cached now, and every forward is checked.

What it runs:

- dw's own `bench/workflows/motion-transfer-ref-size.json`, in this process (ref2va, the turbo
  ref2v LoRA, int4 SDNQ, 9 steps, 124 frames, 960x544, 24 fps, sparse attention as the
  workflow declares it). The pipeline loads once per reference size: every clip of a
  size reuses it, and it is released before the next size loads;
- a drop hook on `transformer_ref`: a forward pre-hook, prepended so it runs before dw's
  sparse-attention hook sees the layout, that removes the dropped `<Video 1>` rows from
  `hidden_states`, `position_ids`, `token_tags` and `timestep_indices` and renumbers
  `video_indices`/`audio_indices`/`text_indices` onto the shorter sequence. The kept rows
  keep their own `position_ids`; latent frame 0 is always kept. Dropping input rows is the
  same as gathering after the embedding (every projection in H3's forward is per row). A
  forward hook puts the transformer's video output back at the full row count (dropped
  reference rows as zeros; the scheduler reads only the target rows). The `<Video 1>`
  block is found from `video_indices` and `position_ids`, never a hard-coded count: the
  reference rows are the video rows before the first gap in `video_indices` (the target
  audio sits between them and the target video), the image reference is their first
  rotary time, and `<Video 1>` is every reference row after it. The row choice and the
  layout tensors are cached for the clip; `hidden_states` and `timestep_indices` are cut
  afresh from each step's call, and everything else is that call's own;
- a check on every forward, at every drop share, from a second pre-hook that sees what the
  transformer is about to receive: the timestep, the audio latents and the text must be the
  very tensors diffusers passed to this step, `timestep_indices` this step's kept rows, and
  the timestep one no earlier step of the clip had. Each timestep is logged and recorded. A
  failed check stops the run;
- the score that picks the kept tokens is this script's own (TARA-H3 is GPL: concepts
  only). The reference pixels are the exact ones H3's VAE encodes (captured by wrapping
  `encode_vae_condition`). Per 16x16 luma block, an exhaustive block match against the
  previous pixel frame within +-8 px gives a motion length and the mean absolute residual
  at the best offset. A token (its pixel footprint over its latent frame's pixel frames;
  pixel frame p maps to latent floor(p * L / F), a proportional approximation of the VAE's
  17n+5 -> 5n+2 chunking) takes the max of each over its blocks. The kept share is the top
  of `rank(residual) * (1 + rank(motion))`, ranks normalised to [0, 1] over the tokens of
  latent frames 1..L-1;
- pre-flight, on each reference size's first forward and before any frame is decoded: RECORD lines for the
  layout found, the row counts before and after each drop share, that every kept row's
  position and tag equal the original's, that latent frame 0 is fully kept, that a 0 % drop
  leaves every tensor byte-identical, and whether sparse attention can tile each shortened
  layout. Any failure stops the script, with the reason recorded and no video made. If
  sparse refuses a shortened layout, every clip of that size runs dense (never a mix);
- ten clips, the #1947 A2 setup verbatim (`<Picture 1>` asset:cast/mara-body.png,
  `<Video 1>` asset:bench/1946/performer.mp4, A2's prompt read from `bench/records/
  motion-transfer-ref2va.md`), seeds 1946 and 1947: the references at 768 px, drop
  0/50/70 %, then at 384 px, drop 0/50 %. dw's step cache is cleared before each, and a
  clip whose transformer never ran is an error, not a result;
- face drift, once every clip is made: `templates/face-drift-check` (SFace) against
  asset:cast/mara-body.png as ordinary jobs on `--server`, reading the clips from the
  asset library, so anyone can read them over MCP;
- the record as one text job on `--server`, because the asset listing shows no JSON.

Per clip it records each forward's timestep, the denoise time (the sum of the
transformer's forwards, synchronised), the wall time, the time to the first forward (a
size's first clip carries the load), peak reserved VRAM, the sparse/dense decision each call
ran with, its frame count, size and SHA-256, and a 12-frame contact sheet. The wall saving
is computed with and without the time to the first forward. Beat landing (performer
f62/f92) and noise are read by eye from the clips afterwards, as #1947 read them.

Idle-only: immediately before loading the model it asks the main server (`--server`) for
running jobs and stops, making no video, if any job is running or the answer can't be
read. It never stops, restarts or signals any server. A clip that fails is recorded with
its error and not retried. It stops starting clips once `--cap-min` (120) minutes have
passed. No third-party files are fetched.

It writes `c<size>-d<share>-s<seed>.mp4` and its contact sheet `.png` per clip, and
`probe.json` (pre-flight, idle check, every clip's numbers or error, the gate), to `<out>`
and to `<asset-dir>/probe-1989/`. It won't replace clips already in that folder: move it
aside to run again. If only the face drift failed, `--faces-only` repeats that part.
RECORD lines are printed as it goes. Exit codes: 0 complete, 1 a clip or a face check is
missing, 2 the server is not idle, 3 stopped.

usage: CUDA_VISIBLE_DEVICES=0 DW_API_TOKEN=... python bench/h3_reference_token_drop_probe.py
           --out ~/probe-1989/out-v2 --asset-dir <workspace dir>/bench/assets
           [--workspace bench] [--server http://localhost:8765] [--cap-min 120]
           [--faces-only]
       run from the repo root of a dw checkout, with its venv's python. The card it is
       given must not be one dw.serve schedules jobs on (`--devices`, docs/SERVER.md):
       the idle check only sees jobs that are already running.
"""

import argparse
import gc
import hashlib
import json
import os
import re
import shutil
import sys
import time
import traceback
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TEMPLATE = REPO / "bench" / "workflows" / "motion-transfer-ref-size.json"
FACE_CHECK = REPO / "workflows" / "templates" / "face-drift-check.json"
A2_RECORD = REPO / "bench" / "records" / "motion-transfer-ref2va.md"
SUBJECT = "asset:cast/mara-body.png"
A_VIDEO = "asset:bench/1946/performer.mp4"
SHARES = (0.0, 0.5, 0.7)
SEEDS = (1946, 1947)
# (canvas_short_edge, drop shares), in run order
ARMS = ((768, (0.0, 0.5, 0.7)), (384, (0.0, 0.5)))
ASSET_FOLDER = "probe-1989"
# #2089's no-video controls (bench/records/reference-size-ref2va.md), job wall in s
CONTROL_WALL_S = {1946: 273.9, 1947: 262.3}
FACE_JOB_TIMEOUT_S = 900
LAYOUT_NAMES = (
    "position_ids",
    "token_tags",
    "video_indices",
    "audio_indices",
    "text_indices",
)
# What a step must receive exactly as diffusers passed it to that step
STEP_NAMES = ("timestep", "audio_hidden_states", "encoder_hidden_states")
BLOCK = 16
RADIUS = 8
SHEET_FRAMES = 12
DENSE_REASON = "probe: every clip runs dense (sparse refused a shortened layout)"


def log(*parts):
    print(*parts, flush=True)


def record(stage, **fields):
    log("RECORD", json.dumps({"stage": stage, **fields}, default=str))


class PreflightFailed(RuntimeError):
    pass


class StaleInput(RuntimeError):
    """The transformer was about to receive something other than this step's inputs."""


def a2_prompt():
    """#1947's A2 prompt, verbatim: the text block under its `### A2` heading."""
    text = A2_RECORD.read_text()
    found = re.search(r"^### A2 .*?```text\n(.*?)\n```", text, re.S | re.M)
    if not found:
        raise PreflightFailed(f"no A2 prompt block in {A2_RECORD.name}")
    return found.group(1)


# ---------------------------------------------------------------- scoring


def average_ranks(values):
    """Ranks of a 1-D tensor in [0, 1], ties sharing their average rank."""
    import torch

    n = values.numel()
    if n < 2:
        return torch.zeros_like(values, dtype=torch.float32)
    _, inverse, counts = torch.unique(values, return_inverse=True, return_counts=True)
    ends = counts.cumsum(0)
    mean_rank = (ends - counts + ends - 1).float() / 2
    return mean_rank[inverse] / (n - 1)


def block_match(luma):
    """Per 16x16 block of frames 1..F-1, the best match in the previous frame within
    +-8 px: (F, bh, bw) motion length in px and mean absolute residual (frame 0 zeros).
    Offsets are tried shortest first, so a tie keeps the smaller motion."""
    import torch
    import torch.nn.functional as fn

    frames, height, width = luma.shape
    hc, wc = height // BLOCK * BLOCK, width // BLOCK * BLOCK
    shape = (frames, hc // BLOCK, wc // BLOCK)
    motion = torch.zeros(shape, device=luma.device)
    residual = torch.zeros(shape, device=luma.device)
    if frames < 2:
        return motion, residual
    cur = luma[1:, :hc, :wc]
    prev = fn.pad(luma[:-1, None], (RADIUS,) * 4, mode="replicate")[:, 0]
    offsets = sorted(
        (
            (dy, dx)
            for dy in range(-RADIUS, RADIUS + 1)
            for dx in range(-RADIUS, RADIUS + 1)
        ),
        key=lambda o: (o[0] ** 2 + o[1] ** 2, o),
    )
    best = torch.full(cur.shape[:1] + shape[1:], float("inf"), device=luma.device)
    length = torch.zeros_like(best)
    for dy, dx in offsets:
        shifted = prev[
            :, RADIUS + dy : RADIUS + dy + hc, RADIUS + dx : RADIUS + dx + wc
        ]
        sad = fn.avg_pool2d((cur - shifted).abs()[:, None], BLOCK)[:, 0]
        better = sad < best
        best = torch.where(better, sad, best)
        length = torch.where(
            better, torch.full_like(length, (dy * dy + dx * dx) ** 0.5), length
        )
    motion[1:], residual[1:] = length, best
    return motion, residual


def token_scores(pixels, latent_frames, grid_h, grid_w):
    """(L, gh, gw) keep scores for the reference's tokens from its (3, F, H, W) uint8
    pixels, plus the facts the record needs."""
    import torch
    import torch.nn.functional as fn

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rgb = pixels.to(device, torch.float32)
    luma = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    motion, residual = block_match(luma)
    frames = luma.shape[0]
    owner = [p * latent_frames // frames for p in range(frames)]
    per_token = []
    for blocks in (motion, residual):
        latent = torch.stack(
            [
                blocks[[p for p in range(frames) if owner[p] == k] or [0]].amax(0)
                for k in range(latent_frames)
            ]
        )
        per_token.append(
            fn.adaptive_max_pool2d(latent[:, None], (grid_h, grid_w))[:, 0]
        )
    tok_motion, tok_residual = per_token
    score = torch.zeros(latent_frames, grid_h, grid_w, device=device)
    rest_m, rest_r = tok_motion[1:].flatten(), tok_residual[1:].flatten()
    score[1:] = (average_ranks(rest_r) * (1 + average_ranks(rest_m))).view(
        latent_frames - 1, grid_h, grid_w
    )
    facts = {
        "pixel_frames": frames,
        "pixel_size": [luma.shape[1], luma.shape[2]],
        "token_px": [luma.shape[1] / grid_h, luma.shape[2] / grid_w],
        "motion_px_mean": round(motion[1:].mean().item(), 3) if frames > 1 else 0.0,
        "residual_mean": round(residual[1:].mean().item(), 3) if frames > 1 else 0.0,
    }
    return score.cpu(), facts


# ---------------------------------------------------------------- layout and drop


def find_reference_video(position_ids, video_indices):
    """The `<Video 1>` rows of a ref2va layout ([image, video] references), from the
    layout alone: rows, latent frame of each row, its (i, j) token, L, gh, gw."""
    import torch

    pos = position_ids.detach().cpu()
    vid = video_indices.detach().cpu()
    gaps = torch.nonzero(vid[1:] - vid[:-1] != 1).flatten()
    if gaps.numel() == 0:
        raise PreflightFailed(
            "video_indices has no gap: no reference block before the target"
        )
    reference = vid[: gaps[0] + 1]
    times = pos[reference, 0]
    image_time = times.min()
    rows = reference[times > image_time]
    if rows.numel() == 0:
        raise PreflightFailed(
            "no reference rows after the image reference's rotary time"
        )
    row_times = pos[rows, 0]
    frame_times = torch.unique(row_times)
    frame = torch.searchsorted(frame_times, row_times)
    first = rows[frame == 0]
    hs, ws = torch.unique(pos[first, 1]), torch.unique(pos[first, 2])
    i = torch.searchsorted(hs, pos[rows, 1])
    j = torch.searchsorted(ws, pos[rows, 2])
    return {
        "rows": rows,
        "frame": frame,
        "i": i,
        "j": j,
        "latent_frames": frame_times.numel(),
        "grid": (hs.numel(), ws.numel()),
        "image_rows": int((times == image_time).sum()),
    }


def keep_rows(found, score, share):
    """The `<Video 1>` rows kept at a drop share: frame 0 always, then the top scores."""
    import torch

    rows, frame = found["rows"], found["frame"]
    total = rows.numel()
    n_keep = total - round(share * total)
    token_score = score[frame, found["i"], found["j"]]
    token_score = torch.where(
        frame == 0, torch.full_like(token_score, float("inf")), token_score
    )
    order = torch.argsort(token_score, descending=True, stable=True)
    n_keep = max(n_keep, int((frame == 0).sum()))
    return rows[order[:n_keep]]


def layout_only(kwargs, dropped_ref_rows):
    """What a drop fixes for the whole clip: the kept rows and the shorter layout, indices
    renumbered. Nothing that changes from step to step belongs in here."""
    import torch

    seq = kwargs["position_ids"].shape[0]
    keep = torch.ones(seq, dtype=torch.bool)
    keep[dropped_ref_rows] = False
    new_index = torch.cumsum(keep.long(), 0) - 1
    video = kwargs["video_indices"]
    vid_cpu = video.detach().cpu()
    vkeep = keep[vid_cpu]
    layout = {
        name: kept_rows(kwargs[name], keep) for name in ("position_ids", "token_tags")
    }
    layout["video_indices"] = new_index[vid_cpu[vkeep]].to(video.device)
    for name in ("audio_indices", "text_indices"):
        index = kwargs[name]
        layout[name] = new_index[index.detach().cpu()].to(index.device)
    return {
        "source": kwargs["position_ids"],
        "keep": keep,
        "vkeep": vkeep,
        "layout": layout,
    }


def kept_rows(value, keep):
    """A per-row tensor's kept rows; anything not per row as it is."""
    if value.dim() and value.shape[0] == keep.shape[0]:
        return value[keep.to(value.device)]
    return value


def shorten(kwargs, plan):
    """This step's kwargs without the dropped rows: the layout from the plan, everything
    else from the call itself."""
    hidden = kwargs["hidden_states"]
    return {
        **kwargs,
        **plan["layout"],
        "timestep_indices": kept_rows(kwargs["timestep_indices"], plan["keep"]),
        "hidden_states": hidden[:, plan["vkeep"].to(hidden.device)],
    }


def restore_rows(video, plan):
    """The transformer's video output at the full row count, dropped rows as zeros."""
    vkeep = plan["vkeep"]
    restored = video.new_zeros(video.shape[0], vkeep.shape[0], video.shape[2])
    restored[:, vkeep.to(video.device)] = video
    return restored


def stale_inputs(passed, received, plan):
    """The names of what the transformer would receive that isn't this step's own."""
    import torch

    stale = [n for n in STEP_NAMES if received.get(n) is not passed.get(n)]
    expected = passed["timestep_indices"]
    hidden = passed["hidden_states"]
    if plan is not None:
        expected = kept_rows(expected, plan["keep"])
        hidden = hidden[:, plan["vkeep"].to(hidden.device)]
    if not torch.equal(received["timestep_indices"], expected):
        stale.append("timestep_indices")
    if not torch.equal(received["hidden_states"], hidden):
        stale.append("hidden_states")
    return stale


class Probe:
    """The drop state the hooks read and the numbers they write back."""

    def __init__(self):
        self.share = 0.0
        self.clip = None  # the running clip's counters
        self.passed = None  # the kwargs diffusers passed to the current forward
        self.stale = None  # why the run must stop: a forward got the wrong inputs
        self.new_pipeline()

    def new_pipeline(self):
        """Forget what belongs to one loaded pipeline and one reference size."""
        self.dense = False  # every clip dense: sparse refused a shortened layout
        self.pixels = None  # (3, F, H, W) uint8: the video reference last encoded
        self.plan = None  # the clip's kept rows and layout (`layout_only`)
        self.scores = {}
        self.preflight = []
        self.checked = False

    def check(self, name, ok, **detail):
        self.preflight.append({"check": name, "ok": bool(ok), **detail})
        record("preflight", check=name, ok=bool(ok), **detail)
        if not ok:
            raise PreflightFailed(f"{name}: {detail}")


def capture_pixels(probe):
    """Wrap H3's reference VAE encode to keep the frames of a video reference."""
    from diffusers.modular_pipelines.minimax_h3 import encoders

    original = encoders.encode_vae_condition

    def encode_vae_condition(vae, pixels, *args, **kwargs):
        if pixels.dim() == 5 and pixels.shape[2] > 1:
            probe.pixels = pixels[0].detach().cpu()
        return original(vae, pixels, *args, **kwargs)

    encoders.encode_vae_condition = encode_vae_condition


def layout_plan(probe, kwargs, share):
    """Score once per reference, choose the kept rows and plan the shorter layout."""
    import torch

    found = find_reference_video(kwargs["position_ids"], kwargs["video_indices"])
    if probe.pixels is None:
        raise PreflightFailed("the video reference's pixels were not captured")
    key = (tuple(probe.pixels.shape), int(probe.pixels[:, :, ::7, ::7].sum()))
    if key not in probe.scores:
        gh, gw = found["grid"]
        probe.scores[key] = token_scores(probe.pixels, found["latent_frames"], gh, gw)
    score, facts = probe.scores[key]
    kept = keep_rows(found, score, share)
    kept_set = torch.zeros(kwargs["position_ids"].shape[0], dtype=torch.bool)
    kept_set[kept] = True
    dropped = found["rows"][~kept_set[found["rows"]]]
    return found, facts, layout_only(kwargs, dropped)


def run_preflight(probe, module, kwargs):
    """Everything the record needs to trust the drop, before any frame is decoded."""
    import torch

    from dw.sparse_attention import build_tile_map

    names = ("hidden_states", "timestep_indices", *LAYOUT_NAMES)
    missing = [n for n in (*names, *STEP_NAMES) if n not in kwargs]
    probe.check("inputs_in_kwargs", not missing, missing=missing)
    probe.check(
        "return_dict_false",
        kwargs.get("return_dict") is False,
        return_dict=kwargs.get("return_dict"),
    )
    pos = kwargs["position_ids"]
    seq = pos.shape[0]
    found = find_reference_video(pos, kwargs["video_indices"])
    frames = probe.pixels.shape[1] if probe.pixels is not None else None
    expected_latents = None if frames is None else 5 * ((frames - 5) // 17) + 2
    gh, gw = found["grid"]
    rows = found["rows"].numel()
    probe.check(
        "video_1_found",
        rows == found["latent_frames"] * gh * gw
        and found["latent_frames"] == expected_latents,
        rows=rows,
        latent_frames=found["latent_frames"],
        grid=[gh, gw],
        pixel_frames=frames,
        latent_frames_from_17n5=expected_latents,
        image_rows=found["image_rows"],
        sequence=seq,
        video_rows=kwargs["video_indices"].numel(),
        hidden_rows=kwargs["hidden_states"].shape[1],
    )
    device = kwargs["hidden_states"].device
    try:
        build_tile_map(pos, kwargs["token_tags"], device)
        full_tiles = None
    except Exception as e:
        full_tiles = f"{type(e).__name__}: {e}"
    record(
        "preflight",
        check="sparse_tiles_full_layout",
        ok=full_tiles is None,
        reason=full_tiles,
    )

    for share in SHARES:
        _, facts, plan = layout_plan(probe, kwargs, share)
        short, keep, vkeep = shorten(kwargs, plan), plan["keep"], plan["vkeep"]
        new_vid = short["video_indices"].cpu()
        orig_vid = kwargs["video_indices"].cpu()[vkeep]
        same_pos = torch.equal(
            short["position_ids"].cpu()[new_vid], pos.cpu()[orig_vid]
        )
        same_tags = torch.equal(
            short["token_tags"].cpu()[new_vid], kwargs["token_tags"].cpu()[orig_vid]
        )
        same_rows = torch.equal(
            short["hidden_states"].cpu(), kwargs["hidden_states"].cpu()[:, vkeep]
        )
        frame0 = found["rows"][found["frame"] == 0]
        probe.check(
            "drop_rows",
            same_pos and same_tags and same_rows and bool(keep[frame0].all()),
            share=share,
            sequence_before=seq,
            sequence_after=int(keep.sum()),
            video_1_rows_before=rows,
            video_1_rows_after=int(keep[found["rows"]].sum()),
            kept_positions_equal=same_pos,
            kept_tags_equal=same_tags,
            kept_hidden_equal=same_rows,
            frame0_kept=bool(keep[frame0].all()),
            scoring=facts,
        )
        if share == 0.0:
            identical = {
                n: (
                    short[n].dtype == kwargs[n].dtype
                    and short[n].shape == kwargs[n].shape
                    and torch.equal(short[n], kwargs[n])
                )
                for n in names
            }
            probe.check(
                "zero_drop_byte_identical", all(identical.values()), tensors=identical
            )
        elif full_tiles is None:
            try:
                build_tile_map(short["position_ids"], short["token_tags"], device)
                reason = None
            except Exception as e:
                reason = f"{type(e).__name__}: {e}"
            record(
                "preflight",
                check="sparse_tiles_shortened",
                ok=reason is None,
                share=share,
                reason=reason,
            )
            if reason is not None:
                probe.dense = True
    record(
        "preflight",
        check="attention_mode",
        ok=True,
        mode="dense" if probe.dense or full_tiles else "sparse",
    )
    probe.checked = True


def install_drop(probe, module):
    """The drop pre-hook (first in line) and the hook that restores the row count."""
    import torch

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.monotonic()

    def pre(mod, args, kwargs):
        clip = probe.clip
        state = getattr(mod, "_dw_sparse_state", None)
        if probe.dense and state is not None and not state.decided:
            state.decided, state.reason = True, DENSE_REASON
        if not probe.checked:
            run_preflight(probe, mod, kwargs)
        if probe.dense and state is not None and not state.decided:
            state.decided, state.reason = True, DENSE_REASON
        source = kwargs["position_ids"]
        if probe.share == 0.0:
            probe.plan = None
        elif probe.plan is None or probe.plan["source"] is not source:
            _, _, probe.plan = layout_plan(probe, kwargs, probe.share)
        received = kwargs if probe.plan is None else shorten(kwargs, probe.plan)
        probe.passed = kwargs
        if clip is not None:
            clip.setdefault("sequence", int(received["position_ids"].shape[0]))
            clip.setdefault(
                "first_forward_s", round(time.monotonic() - clip["_start"], 1)
            )
        return None if probe.plan is None else (args, received)

    def confirm(mod, args, kwargs):
        passed, probe.passed = probe.passed, None
        stale = stale_inputs(passed, kwargs, probe.plan)
        step = [round(t, 6) for t in kwargs["timestep"].detach().flatten().tolist()]
        clip = probe.clip
        if clip is not None:
            seen = clip.setdefault("timesteps", [])
            if step in seen:
                stale.append("timestep (one an earlier step had)")
            seen.append(step)
            record("forward", clip=clip["_name"], n=len(seen), timestep=step)
        if stale:
            probe.stale = f"not this step's own input: {', '.join(stale)}"
            raise StaleInput(probe.stale)
        if clip is not None:
            clip["_t"] = sync()

    def post(mod, args, kwargs, output):
        clip = probe.clip
        if clip is not None:
            clip["denoise_s"] = (
                clip.get("denoise_s", 0.0) + sync() - clip.pop("_t", sync())
            )
            clip["forwards"] = clip.get("forwards", 0) + 1
            state = getattr(mod, "_dw_sparse_state", None)
            mode = (
                "none"
                if state is None
                else ("sparse" if state.reason is None else "dense")
            )
            clip.setdefault("attention", set()).add(mode)
            if state is not None and state.reason:
                clip.setdefault("dense_reasons", set()).add(state.reason)
        if probe.plan is None:
            return None
        video, *rest = output
        return (restore_rows(video, probe.plan), *rest)

    # `pre` is prepended last so it runs first; `confirm` then sees what it forwarded
    return [
        module.register_forward_pre_hook(confirm, with_kwargs=True, prepend=True),
        module.register_forward_pre_hook(pre, with_kwargs=True, prepend=True),
        module.register_forward_hook(post, with_kwargs=True, prepend=True),
    ]


def install_hooks(probe):
    """Put the drop hooks on transformer_ref once dw has configured it (after sparse)."""
    from dw.pipeline_processors import pipeline as dw_pipeline

    original_configure = dw_pipeline.configure_components
    installed = []

    def configure_components(pipeline, *args, **kwargs):
        result = original_configure(pipeline, *args, **kwargs)
        module = getattr(pipeline, "transformer_ref", None)
        if module is not None and module not in installed:
            install_drop(probe, module)
            installed.append(module)
            record(
                "hooks",
                component=type(module).__name__,
                sparse_installed=hasattr(module, "_dw_sparse_state"),
            )
        return result

    dw_pipeline.configure_components = configure_components
    capture_pixels(probe)
    return installed


# ---------------------------------------------------------------- the run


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


def new_file(root, before, suffix):
    made = sorted(set(root.rglob(f"*{suffix}")) - before)
    if len(made) != 1:
        raise RuntimeError(f"expected one new {suffix}, found {made}")
    return made[0]


def sface(clip, out_json, outputs):
    """dw's face-drift-check on a clip against the cast still: (median, min, found)."""
    from dw.workflow import workflow_from_file

    before = set(outputs.rglob("*.json"))
    workflow_from_file(str(FACE_CHECK), str(outputs)).run(
        {"video": str(clip), "reference": SUBJECT}, {}
    )
    made = new_file(outputs, before, ".json")
    shutil.copyfile(made, out_json)
    shots = json.loads(made.read_text()).get("measurements") or [{}]
    shot = shots[0]
    return {
        "sface_median": shot.get("similarity_median"),
        "sface_min": shot.get("similarity_min"),
        "faces_found": f"{shot.get('faces_found')}/{shot.get('frames_sampled')}",
    }


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clip_list():
    """The ten clips, one reference size after the other: (canvas, share, seed, name)."""
    for canvas, shares in ARMS:
        for share in shares:
            for seed in SEEDS:
                name = f"c{canvas}-d{round(share * 100)}-s{seed}"
                yield canvas, share, seed, name


def release(probe, pipelines, installed):
    """Drop the loaded pipeline, as the worker's own eviction does, so a new reference
    size loads into an empty card."""
    import torch

    from dw.host_memory import release_host_caches

    pipelines.clear()
    installed.clear()
    probe.new_pipeline()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        held = round(torch.cuda.memory_allocated() / 2**30, 2)
        record("released", still_allocated_gib=held)
    release_host_caches()


def make_clip(probe, workflow, pipelines, prompt, row, out):
    """Run one clip and fill in its row. A failure is recorded in the row, not raised."""
    import imageio.v3 as iio
    import torch

    from dw.step_cache import step_cache

    name = row["name"]
    outputs = out / "dw-outputs"
    step_cache.clear()  # the drop share is not part of a step's fingerprint
    probe.share, probe.plan = row["share"], None
    probe.clip = {"_start": time.monotonic(), "_name": name}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    before = set(outputs.rglob("*.mp4")) if outputs.exists() else set()
    try:
        workflow.run(
            {
                "prompt": prompt,
                "subject": SUBJECT,
                "motion": A_VIDEO,
                "seed": row["seed"],
                "canvas_short_edge": row["canvas"],
                "attention_backend": "sparse",
            },
            pipelines,
        )
        row["wall_s"] = round(time.monotonic() - probe.clip["_start"], 1)
        if not probe.clip.get("forwards"):
            raise RuntimeError("the transformer never ran: a cached result")
        clip = out / f"{name}.mp4"
        shutil.copyfile(new_file(outputs, before, ".mp4"), clip)
        contact_sheet(clip, out / f"{name}.png")
        frames, height, width = iio.imread(str(clip), plugin="pyav").shape[:3]
        row.update(
            clip=clip.name,
            sheet=f"{name}.png",
            sha256=digest(clip),
            frames=frames,
            size=[width, height],
        )
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        row["wall_s"] = round(time.monotonic() - probe.clip["_start"], 1)
        traceback.print_exc()
    counters = {k: v for k, v in probe.clip.items() if not k.startswith("_")}
    probe.clip = None
    row["cached"] = not counters.get("forwards")
    row["denoise_s"] = round(counters.pop("denoise_s", 0.0), 1)
    row.update({k: sorted(v) if isinstance(v, set) else v for k, v in counters.items()})
    if torch.cuda.is_available():
        row["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    row["mode_ok"] = row.get("attention") == ["dense" if probe.dense else "sparse"]


def run_job(client, payload):
    """Submit a job and wait for it: (job id, final detail)."""
    from dw_mcp.client import api_path

    job_id = client.post_json(api_path("api", "jobs"), payload)["id"]
    deadline = time.monotonic() + FACE_JOB_TIMEOUT_S
    while True:
        detail = client.get_json(api_path("api", "jobs", job_id))
        if detail.get("status") in ("succeeded", "failed", "cancelled"):
            return job_id, detail
        if time.monotonic() > deadline:
            raise RuntimeError(f"job {job_id} is still {detail.get('status')}")
        time.sleep(5)


def face_drift_job(client, row):
    """dw's face-drift-check, as a job, on one clip in the asset library."""
    from dw_mcp.client import api_path

    row.pop("sface_error", None)
    job_id, detail = run_job(
        client,
        {
            "workflow_path": "templates/face-drift-check",
            "arguments": {
                "video": f"asset:{ASSET_FOLDER}/{row['clip']}",
                "reference": SUBJECT,
            },
            "note": f"#2264 token drop v2: face drift of {row['name']}",
        },
    )
    row["sface_job"] = job_id
    if detail["status"] != "succeeded":
        raise RuntimeError(f"job {job_id} {detail['status']}: {detail.get('error')}")
    entries = detail.get("manifest") or []
    names = [f for e in entries for f in e.get("files", []) if f.endswith(".json")]
    if len(names) != 1:
        raise RuntimeError(f"job {job_id} wrote {names}, expected one JSON")
    row["sface_reused"] = any(e.get("reused") for e in entries)
    body, _ = client.get_bytes_if(api_path("outputs", names[0]), lambda kind: True)
    shot = (json.loads(body).get("measurements") or [{}])[0]
    row["sface_median"] = shot.get("similarity_median")
    row["sface_min"] = shot.get("similarity_min")
    row["faces_found"] = f"{shot.get('faces_found')}/{shot.get('frames_sampled')}"


def record_workflow(state):
    """The record as a text workflow: the gate, then one labelled line per clip."""
    facts = {k: v for k, v in state.items() if k not in ("clips", "preflight")}
    parts = [f"record {json.dumps(facts, default=str)}"]
    parts += [f"{r['name']} {json.dumps(r, default=str)}" for r in state["clips"]]
    return {
        "id": "token-drop-v2-record",
        "steps": [
            {
                "name": "record",
                "task": {"command": "compose_text", "arguments": {"parts": parts}},
                "result": {"content_type": "text/plain", "subfolder": "final"},
            }
        ],
    }


def saving(base, short):
    return None if not base or not short else round(1 - short / base, 3)


def gate(clips):
    """The gate's numbers: each dropped clip against the same size and seed at 0 %.
    Beats and noise are read by eye, so this never says the gate as a whole passed."""
    done = {(r["canvas"], r["share"], r["seed"]): r for r in clips if "clip" in r}
    rows = []
    for canvas, share, seed, name in clip_list():
        base, drop = done.get((canvas, 0.0, seed)), done.get((canvas, share, seed))
        if share == 0.0:
            continue
        line = {"clip": name, "gated": canvas == 768 and share == 0.5}
        rows.append(line)
        if base is None or drop is None:
            line["missing"] = "a clip"
            continue
        line["files_differ"] = base["sha256"] != drop["sha256"]
        line["wall_saving"] = saving(base["wall_s"], drop["wall_s"])
        line["wall_saving_after_first_forward"] = saving(
            base["wall_s"] - base["first_forward_s"],
            drop["wall_s"] - drop["first_forward_s"],
        )
        faces = (base.get("sface_median"), drop.get("sface_median"))
        if None in faces:
            line["missing"] = "face drift"
        else:
            line["sface_change"] = round(faces[1] - faces[0], 3)
        if line["gated"]:
            savings = (
                line["wall_saving"],
                line["wall_saving_after_first_forward"],
            )
            line["wall_ok"] = None not in savings and min(savings) >= 0.2
            if "sface_change" in line:
                line["sface_ok"] = abs(line["sface_change"]) <= 0.05
        if canvas == 384:
            ratio = round(drop["wall_s"] / CONTROL_WALL_S[seed], 2)
            line["wall_over_no_video_control"] = ratio
            line["under_1_5x"] = ratio < 1.5
    return {
        "lines": rows,
        "by_eye": "beats equal and no visible noise, both seeds, 50 % against 0 %",
        "control": "#2089's no-video clips, job wall on the other card",
    }


def measure_faces(state, client, save):
    """Face drift for every clip still without it, then the gate and the text record."""
    for row in state["clips"]:
        if "clip" not in row or row.get("sface_median") is not None:
            continue
        try:
            face_drift_job(client, row)
            if row["sface_reused"]:
                # The server caches by asset name: this may be an earlier file's number
                row["sface_median"] = None
                raise RuntimeError(
                    "the server reused an earlier result for this file name: "
                    "restart dw.serve, then --faces-only"
                )
        except Exception as e:
            row["sface_error"] = f"{type(e).__name__}: {e}"
        fields = {k: v for k, v in row.items() if k.startswith(("sface", "faces"))}
        record("face_drift", clip=row["name"], **fields)
        save()
    state["gate"] = gate(state["clips"])
    record("gate", **state["gate"])
    try:
        note = "#2264 token drop v2: the probe's record"
        job_id, detail = run_job(
            client, {"workflow": record_workflow(state), "note": note}
        )
        state["record_job"] = {"id": job_id, "status": detail["status"]}
    except Exception as e:
        state["record_job"] = {"error": f"{type(e).__name__}: {e}"}
    record("record_job", **state["record_job"])
    save()


def complete(state):
    clips = state["clips"]
    return len(clips) == len(list(clip_list())) and all(
        "clip" in r and r.get("sface_median") is not None for r in clips
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--asset-dir", required=True, type=Path)
    parser.add_argument("--workspace", default="bench")
    parser.add_argument("--server", default="http://localhost:8765")
    parser.add_argument("--cap-min", type=float, default=120.0)
    parser.add_argument("--faces-only", action="store_true")
    args = parser.parse_args()

    from dw_mcp.client import DwClient

    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    asset_dir = args.asset_dir.expanduser().resolve()
    published = asset_dir / ASSET_FOLDER
    client = DwClient(
        base_url=args.server,
        token=os.environ.get("DW_API_TOKEN"),
        workspace=args.workspace,
    )
    state = {
        "issue": "#2264",
        "template": str(TEMPLATE.relative_to(REPO)),
        "subject": SUBJECT,
        "video": A_VIDEO,
        "arms": ARMS,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "preflight": {},
        "clips": [],
    }

    def save():
        text = json.dumps(state, indent=2, default=str)
        (out / "probe.json").write_text(text)
        (published / "probe.json").write_text(text)

    if args.faces_only:
        state = json.loads((out / "probe.json").read_text())
        measure_faces(state, client, save)
        return 0 if complete(state) else 1

    def stop(reason):
        state["stopped"] = reason
        record("stopped", reason=reason)
        save()
        return 3

    existing = [n for *_, n in clip_list() if (published / f"{n}.mp4").exists()]
    if existing:
        log(f"{published} already holds {existing}: move it aside first")
        return 3
    published.mkdir(parents=True, exist_ok=True)

    from dw.assets import activate_asset_dir, resolve_asset_reference

    activate_asset_dir(str(asset_dir))
    try:
        prompt = state["prompt"] = a2_prompt()
        for ref in (SUBJECT, A_VIDEO):
            resolve_asset_reference(ref)
    except Exception as e:
        return stop(f"{type(e).__name__}: {e}")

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
    began = time.monotonic()
    probe = Probe()
    installed = install_hooks(probe)
    pipelines = {}
    workflow = loaded = None

    for canvas, share, seed, name in clip_list():
        if time.monotonic() - began > args.cap_min * 60:
            state["capped"] = f"stopped before {name}: {args.cap_min:.0f} min passed"
            record("capped", reason=state["capped"])
            break
        if canvas != loaded:
            workflow = None
            release(probe, pipelines, installed)
            workflow = workflow_from_file(str(TEMPLATE), str(out / "dw-outputs"))
            loaded = canvas
        row = {"name": name, "canvas": canvas, "share": share, "seed": seed}
        make_clip(probe, workflow, pipelines, prompt, row, out)
        state["preflight"][str(canvas)] = probe.preflight
        state["clips"].append(row)
        record("clip", **row)
        if probe.stale:
            return stop(f"{name}: {probe.stale}")
        if not probe.checked or any(not c["ok"] for c in probe.preflight):
            return stop(f"pre-flight or load failed: {row.get('error')}")
        for made in (row.get("clip"), row.get("sheet")):
            if made:
                shutil.copyfile(out / made, published / made)
        save()
    state["elapsed_min"] = round((time.monotonic() - began) / 60, 1)
    workflow = None
    release(probe, pipelines, installed)
    measure_faces(state, client, save)
    return 0 if complete(state) else 1


if __name__ == "__main__":
    sys.exit(main())
